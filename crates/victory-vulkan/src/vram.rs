//! Block-based `DEVICE_LOCAL` VRAM sub-allocator with sorted free-list coalescing.
//!
//! Avoids hitting Vulkan's `maxMemoryAllocationCount` (typically 4,096 per `VkDevice`
//! on desktop GPUs) by carving aligned image/buffer ranges out of `64 MiB` `VkDeviceMemory`
//! blocks and recycling freed ranges immediately with zero extra driver allocations.

use std::collections::HashMap;
use std::sync::Mutex;

use anyhow::{Context, Result};
use ash::vk;

/// Default block size for pooled `DEVICE_LOCAL` allocations (`64 MiB`).
pub const DEFAULT_BLOCK_SIZE: u64 = 64 << 20;

/// A sub-allocated range inside a `VramAllocator` `VkDeviceMemory` block.
#[derive(Clone, Copy, Debug)]
pub struct VramAllocation {
    pub block_id: u64,
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    pub size: u64,
    pub mem_type_index: u32,
}

/// Live summary statistics for `VramAllocator`.
#[derive(Clone, Copy, Debug, Default)]
pub struct VramStats {
    pub block_count: usize,
    pub total_block_bytes: u64,
    pub used_bytes: u64,
    pub live_allocations: u64,
}

struct VramBlock {
    id: u64,
    memory: vk::DeviceMemory,
    size: u64,
    dedicated: bool,
    /// Disjoint, sorted free intervals `(offset, len)`.
    free_ranges: Vec<(u64, u64)>,
    live_count: u64,
}

impl VramBlock {
    fn try_alloc(&mut self, size: u64, alignment: u64) -> Option<u64> {
        let align = alignment.max(1);
        for idx in 0..self.free_ranges.len() {
            let (start, len) = self.free_ranges[idx];
            let end = start + len;
            let aligned = start.next_multiple_of(align);
            if aligned.saturating_add(size) <= end {
                let tail_start = aligned + size;
                let tail_len = end - tail_start;
                let head_len = aligned - start;
                match (head_len > 0, tail_len > 0) {
                    (true, true) => {
                        self.free_ranges[idx] = (start, head_len);
                        self.free_ranges.insert(idx + 1, (tail_start, tail_len));
                    }
                    (true, false) => {
                        self.free_ranges[idx] = (start, head_len);
                    }
                    (false, true) => {
                        self.free_ranges[idx] = (tail_start, tail_len);
                    }
                    (false, false) => {
                        self.free_ranges.remove(idx);
                    }
                }
                self.live_count += 1;
                return Some(aligned);
            }
        }
        None
    }

    fn free(&mut self, offset: u64, size: u64) {
        self.live_count = self.live_count.saturating_sub(1);
        let pos = self
            .free_ranges
            .binary_search_by_key(&offset, |&(s, _)| s)
            .unwrap_or_else(|e| e);
        self.free_ranges.insert(pos, (offset, size));

        // Coalesce with next range.
        if pos + 1 < self.free_ranges.len() {
            let (s0, l0) = self.free_ranges[pos];
            let (s1, l1) = self.free_ranges[pos + 1];
            if s0 + l0 == s1 {
                self.free_ranges[pos] = (s0, l0 + l1);
                self.free_ranges.remove(pos + 1);
            }
        }
        // Coalesce with previous range.
        if pos > 0 {
            let (sp, lp) = self.free_ranges[pos - 1];
            let (sc, lc) = self.free_ranges[pos];
            if sp + lp == sc {
                self.free_ranges[pos - 1] = (sp, lp + lc);
                self.free_ranges.remove(pos);
            }
        }
    }
}

struct PoolInner {
    next_block_id: u64,
    pools: HashMap<u32, Vec<VramBlock>>,
    total_block_bytes: u64,
    used_bytes: u64,
    live_allocations: u64,
}

/// Thread-safe `DEVICE_LOCAL` VRAM block sub-allocator.
pub struct VramAllocator {
    block_size: u64,
    granularity: u64,
    inner: Mutex<PoolInner>,
}

impl VramAllocator {
    pub fn new(block_size: u64, buffer_image_granularity: u64) -> Self {
        Self {
            block_size: block_size.max(4 << 20),
            granularity: buffer_image_granularity.max(4096),
            inner: Mutex::new(PoolInner {
                next_block_id: 1,
                pools: HashMap::new(),
                total_block_bytes: 0,
                used_bytes: 0,
                live_allocations: 0,
            }),
        }
    }

    /// Sub-allocates `size` bytes with at least `alignment` from a pooled `64 MiB`
    /// `VkDeviceMemory` block of type `mem_type_index` (allocating a fresh block only
    /// when no existing block has a fitting free range).
    pub fn allocate(
        &self,
        device: &ash::Device,
        mem_type_index: u32,
        size: u64,
        alignment: u64,
    ) -> Result<VramAllocation> {
        let req_size = size.max(1);
        let align = alignment.max(self.granularity).max(4096);

        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(blocks) = inner.pools.get_mut(&mem_type_index) {
            for blk in blocks.iter_mut() {
                if !blk.dedicated
                    && let Some(offset) = blk.try_alloc(req_size, align)
                {
                    let alloc = VramAllocation {
                        block_id: blk.id,
                        memory: blk.memory,
                        offset,
                        size: req_size,
                        mem_type_index,
                    };
                    inner.used_bytes += req_size;
                    inner.live_allocations += 1;
                    return Ok(alloc);
                }
            }
        }

        // No existing block had room: allocate a new block (dedicated if larger than block_size / 2).
        // Under tight VRAM pressure, step down to 16 MiB or exact-fit dedicated block before failing.
        let mut dedicated = req_size > self.block_size / 2;
        let exact_size = req_size.next_multiple_of(align);
        let candidates: Vec<(u64, bool)> = if dedicated {
            vec![(exact_size, true)]
        } else {
            let mut list = vec![(self.block_size, false)];
            let quarter = (self.block_size / 4).max(16 << 20);
            if quarter < self.block_size && quarter >= exact_size {
                list.push((quarter, false));
            }
            if exact_size < quarter {
                list.push((exact_size, true));
            }
            list
        };
        // Linux nvidia.ko can transiently return `ERROR_OUT_OF_HOST_MEMORY` to concurrent
        // `vkAllocateMemory` calls while an unrelated `HOST_ALLOCATION_EXT` import fails on
        // another thread; retry with brief backoff (releasing `inner` while sleeping) so a
        // render target or texture never fails permanently from a transient host hiccup.
        let mut allocated = None;
        let mut last_err = None;
        for attempt in 0..32 {
            if attempt > 0 {
                drop(inner);
                let delay_ms = if attempt < 8 {
                    15
                } else if attempt < 24 {
                    50
                } else {
                    100
                };
                std::thread::sleep(std::time::Duration::from_millis(delay_ms));
                inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(blocks) = inner.pools.get_mut(&mem_type_index) {
                    for blk in blocks.iter_mut() {
                        if !blk.dedicated
                            && let Some(offset) = blk.try_alloc(req_size, align)
                        {
                            let alloc = VramAllocation {
                                block_id: blk.id,
                                memory: blk.memory,
                                offset,
                                size: req_size,
                                mem_type_index,
                            };
                            inner.used_bytes += req_size;
                            inner.live_allocations += 1;
                            return Ok(alloc);
                        }
                    }
                }
            }
            for &(try_size, is_ded) in &candidates {
                // Under host-commit pressure (`attempt >= 2`), skip full-size pooled blocks and
                // request only the smaller stepped-down / exact-fit backing sizes.
                if attempt >= 2 && !is_ded && try_size == self.block_size && candidates.len() > 1 {
                    continue;
                }
                let alloc_info = vk::MemoryAllocateInfo::default()
                    .allocation_size(try_size)
                    .memory_type_index(mem_type_index);
                match unsafe { device.allocate_memory(&alloc_info, None) } {
                    Ok(mem) => {
                        allocated = Some((mem, try_size, is_ded));
                        break;
                    }
                    Err(e) => {
                        last_err = Some(e);
                    }
                }
            }
            if allocated.is_some() || last_err != Some(vk::Result::ERROR_OUT_OF_HOST_MEMORY) {
                break;
            }
        }
        let (memory, alloc_size, is_ded) = match allocated {
            Some(v) => v,
            None => {
                return Err(last_err.unwrap_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY))
                    .context("vkAllocateMemory(VramAllocator block) failed");
            }
        };
        dedicated = is_ded;
        let block_id = inner.next_block_id;
        inner.next_block_id += 1;

        let mut blk = VramBlock {
            id: block_id,
            memory,
            size: alloc_size,
            dedicated,
            free_ranges: vec![(0, alloc_size)],
            live_count: 0,
        };
        let offset = blk
            .try_alloc(req_size, align)
            .expect("fresh VRAM block must satisfy request");
        inner.total_block_bytes += alloc_size;
        inner.used_bytes += req_size;
        inner.live_allocations += 1;
        inner.pools.entry(mem_type_index).or_default().push(blk);

        Ok(VramAllocation {
            block_id,
            memory,
            offset,
            size: req_size,
            mem_type_index,
        })
    }

    /// Returns a sub-allocated range to its owning block (coalescing free space and
    /// releasing empty dedicated blocks or excess empty pooled blocks back to Vulkan).
    pub fn free(&self, device: &ash::Device, alloc: VramAllocation) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut found = false;
        let mut freed_bytes = 0u64;
        if let Some(blocks) = inner.pools.get_mut(&alloc.mem_type_index)
            && let Some(pos) = blocks.iter().position(|b| b.id == alloc.block_id)
        {
            blocks[pos].free(alloc.offset, alloc.size);
            found = true;

            let empty_pooled_count = blocks
                .iter()
                .filter(|b| !b.dedicated && b.live_count == 0)
                .count();
            let should_release = blocks[pos].live_count == 0
                && (blocks[pos].dedicated || empty_pooled_count > 2);
            if should_release {
                let removed = blocks.remove(pos);
                freed_bytes = removed.size;
                unsafe { device.free_memory(removed.memory, None) };
            }
        }
        if found {
            inner.used_bytes = inner.used_bytes.saturating_sub(alloc.size);
            inner.live_allocations = inner.live_allocations.saturating_sub(1);
        }
        if freed_bytes > 0 {
            inner.total_block_bytes = inner.total_block_bytes.saturating_sub(freed_bytes);
        }
    }

    /// Returns live block count, total reserved VRAM, active used bytes, and live allocation count.
    pub fn stats(&self) -> VramStats {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let block_count = inner.pools.values().map(Vec::len).sum();
        VramStats {
            block_count,
            total_block_bytes: inner.total_block_bytes,
            used_bytes: inner.used_bytes,
            live_allocations: inner.live_allocations,
        }
    }

    /// Frees every remaining `VkDeviceMemory` block. Must be called only during device teardown
    /// after `vkDeviceWaitIdle`.
    pub(crate) unsafe fn destroy_all(&self, device: &ash::Device) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        for (_, blocks) in inner.pools.drain() {
            for blk in blocks {
                unsafe { device.free_memory(blk.memory, None) };
            }
        }
        inner.total_block_bytes = 0;
        inner.used_bytes = 0;
        inner.live_allocations = 0;
    }
}
