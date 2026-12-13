//! Block-based `DEVICE_LOCAL` VRAM sub-allocator with sorted free-list coalescing.
//!
//! Avoids hitting Vulkan's `maxMemoryAllocationCount` (typically 4,096 per `VkDevice`
//! on desktop GPUs) by carving aligned image/buffer ranges out of `64 MiB` `VkDeviceMemory`
//! blocks and recycling freed ranges immediately with zero extra driver allocations.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use ash::vk;

/// Default block size for pooled `DEVICE_LOCAL` allocations (`64 MiB`).
pub const DEFAULT_BLOCK_SIZE: u64 = 64 << 20;

/// Minimum allocation size (`4 MiB`) eligible for an exact-fit dedicated fallback block
/// when pooled `vkAllocateMemory` fails under VRAM pressure.
const MIN_DEDICATED_FALLBACK_BYTES: u64 = 4 << 20;

/// Duration to skip `vkAllocateMemory` retries for a memory type after OOM (`2 s`).
const OOM_COOLDOWN_DURATION: Duration = Duration::from_secs(2);

/// A sub-allocated range inside a `VramAllocator` `VkDeviceMemory` block.
#[derive(Clone, Copy, Debug)]
pub struct VramAllocation {
    pub block_id: u64,
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    pub size: u64,
    pub mem_type_index: u32,
    pub pool_class: u8,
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
    free_bytes: u64,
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
                self.free_bytes = self.free_bytes.saturating_sub(size);
                self.live_count += 1;
                return Some(aligned);
            }
        }
        None
    }

    fn free(&mut self, offset: u64, size: u64) {
        self.live_count = self.live_count.saturating_sub(1);
        self.free_bytes = self.free_bytes.saturating_add(size).min(self.size);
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

fn build_block_candidates(block_size: u64, req_size: u64, align: u64) -> Vec<(u64, bool)> {
    let exact_size = req_size.next_multiple_of(align);
    let dedicated = req_size > block_size / 2 || exact_size > block_size;
    if dedicated {
        vec![(exact_size, true)]
    } else {
        let mut list = vec![(block_size, false)];
        let quarter = (block_size / 4).max(16 << 20);
        if quarter < block_size && quarter >= exact_size {
            list.push((quarter, false));
        }
        if exact_size < block_size
            && exact_size != quarter
            && exact_size >= MIN_DEDICATED_FALLBACK_BYTES
        {
            list.push((exact_size, true));
        }
        list
    }
}

struct PoolInner {
    next_block_id: u64,
    pools: HashMap<(u32, u8), Vec<VramBlock>>,
    oom_cooldown: HashMap<u32, Instant>,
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
                oom_cooldown: HashMap::new(),
                total_block_bytes: 0,
                used_bytes: 0,
                live_allocations: 0,
            }),
        }
    }

    /// Sub-allocates `size` bytes with at least `alignment` from a pooled `64 MiB`
    /// `VkDeviceMemory` block of type `mem_type_index` in the default permanent pool (`pool_class = 0`).
    pub fn allocate(
        &self,
        device: &ash::Device,
        mem_type_index: u32,
        size: u64,
        alignment: u64,
    ) -> Result<VramAllocation> {
        self.allocate_in_pool(device, size, alignment, mem_type_index, 0)
    }

    /// Sub-allocates `req_size` bytes with at least `align` from a pooled `64 MiB`
    /// `VkDeviceMemory` block of `(mem_type_index, pool_class)` (`0 = permanent / gpu_target / default`,
    /// `1 = transient non-RT streamed textures`), allocating a fresh block only when no
    /// existing block in that pool class has a fitting free range.
    pub fn allocate_in_pool(
        &self,
        device: &ash::Device,
        req_size: u64,
        align: u64,
        mem_type_index: u32,
        pool_class: u8,
    ) -> Result<VramAllocation> {
        let req_size = req_size.max(1);
        let align = align.max(self.granularity).max(4096);
        let pool_key = (mem_type_index, pool_class);

        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(blocks) = inner.pools.get_mut(&pool_key) {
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
                        pool_class,
                    };
                    inner.used_bytes += req_size;
                    inner.live_allocations += 1;
                    return Ok(alloc);
                }
            }
        }

        // Skip `vkAllocateMemory` retries while this memory type is in OOM cooldown;
        // existing pooled free ranges were already checked in O(1) above.
        if let Some(&until) = inner.oom_cooldown.get(&mem_type_index) {
            if Instant::now() < until {
                return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
                    .context("vkAllocateMemory(VramAllocator block) skipped during OOM cooldown");
            }
            inner.oom_cooldown.remove(&mem_type_index);
        }

        // No existing block had room: allocate a new block (dedicated if larger than block_size / 2).
        // Under tight VRAM pressure, step down to 16 MiB or an exact-fit dedicated block (>= 4 MiB)
        // before failing, never carving tiny (< 4 MiB) dedicated VkDeviceMemory fragments.
        let candidates = build_block_candidates(self.block_size, req_size, align);
        // Linux nvidia.ko can transiently return `ERROR_OUT_OF_HOST_MEMORY` to concurrent
        // `vkAllocateMemory` calls while an unrelated `HOST_ALLOCATION_EXT` import fails on
        // another thread; retry briefly (5 ms, 10 ms -> 15 ms max total, releasing `inner`
        // while sleeping) before entering a 2 s per-memory-type OOM cooldown.
        let mut allocated = None;
        let mut last_err = None;
        for attempt in 0..3 {
            if attempt > 0 {
                drop(inner);
                let delay_ms = if attempt == 1 { 5 } else { 10 };
                std::thread::sleep(Duration::from_millis(delay_ms));
                inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(blocks) = inner.pools.get_mut(&pool_key) {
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
                                pool_class,
                            };
                            inner.used_bytes += req_size;
                            inner.live_allocations += 1;
                            return Ok(alloc);
                        }
                    }
                }
                if let Some(&until) = inner.oom_cooldown.get(&mem_type_index) {
                    if Instant::now() < until {
                        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY).context(
                            "vkAllocateMemory(VramAllocator block) skipped during OOM cooldown",
                        );
                    }
                    inner.oom_cooldown.remove(&mem_type_index);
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
        let (memory, alloc_size, dedicated) = match allocated {
            Some(v) => {
                inner.oom_cooldown.remove(&mem_type_index);
                v
            }
            None => {
                let err = last_err.unwrap_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
                if matches!(
                    err,
                    vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                ) {
                    inner
                        .oom_cooldown
                        .insert(mem_type_index, Instant::now() + OOM_COOLDOWN_DURATION);
                }
                return Err(err).context("vkAllocateMemory(VramAllocator block) failed");
            }
        };
        let block_id = inner.next_block_id;
        inner.next_block_id += 1;

        let mut blk = VramBlock {
            id: block_id,
            memory,
            size: alloc_size,
            dedicated,
            free_ranges: vec![(0, alloc_size)],
            free_bytes: alloc_size,
            live_count: 0,
        };
        let offset = blk
            .try_alloc(req_size, align)
            .expect("fresh VRAM block must satisfy request");
        inner.total_block_bytes += alloc_size;
        inner.used_bytes += req_size;
        inner.live_allocations += 1;
        inner.pools.entry(pool_key).or_default().push(blk);

        Ok(VramAllocation {
            block_id,
            memory,
            offset,
            size: req_size,
            mem_type_index,
            pool_class,
        })
    }

    /// Returns a sub-allocated range to its owning block (coalescing free space and
    /// releasing empty dedicated blocks or excess empty pooled blocks back to Vulkan,
    /// keeping at most 1 spare empty pooled block per `(mem_type_index, pool_class)`).
    pub fn free(&self, device: &ash::Device, alloc: VramAllocation) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut found = false;
        let mut freed_bytes = 0u64;
        if let Some(blocks) = inner.pools.get_mut(&(alloc.mem_type_index, alloc.pool_class))
            && let Some(pos) = blocks.iter().position(|b| b.id == alloc.block_id)
        {
            blocks[pos].free(alloc.offset, alloc.size);
            found = true;

            let empty_pooled_count = blocks
                .iter()
                .filter(|b| !b.dedicated && b.live_count == 0)
                .count();
            let should_release = blocks[pos].live_count == 0
                && (blocks[pos].dedicated || empty_pooled_count > 1);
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
            inner.oom_cooldown.remove(&alloc.mem_type_index);
        }
    }

    /// Returns the total free bytes inside pooled (non-dedicated) blocks belonging to `pool_class`.
    pub fn free_bytes_in_pool(&self, pool_class: u8) -> u64 {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut total = 0u64;
        for (&(_, pc), blocks) in &inner.pools {
            if pc == pool_class {
                for blk in blocks {
                    if !blk.dedicated {
                        total = total.saturating_add(blk.free_bytes);
                    }
                }
            }
        }
        total
    }

    /// Returns the total free bytes inside pooled (non-dedicated) blocks matching
    /// `mem_type_index` across all pool classes.
    pub fn free_bytes_for_mem_type(&self, mem_type_index: u32) -> u64 {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut total = 0u64;
        for (&(mt, _), blocks) in &inner.pools {
            if mt == mem_type_index {
                for blk in blocks {
                    if !blk.dedicated {
                        total = total.saturating_add(blk.free_bytes);
                    }
                }
            }
        }
        total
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
        inner.oom_cooldown.clear();
        inner.total_block_bytes = 0;
        inner.used_bytes = 0;
        inner.live_allocations = 0;
    }

    #[cfg(test)]
    pub(crate) fn set_oom_cooldown_for_test(&self, mem_type_index: u32, duration: Duration) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .oom_cooldown
            .insert(mem_type_index, Instant::now() + duration);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::VulkanDevice;
    use crate::texture::{TextureDesc, VulkanTexture};

    #[test]
    fn vram_allocator_pool_class_separation_free_bytes_and_release() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let Some(mem_type) = dev.find_device_local_memory_type(u32::MAX) else {
            return;
        };

        // Use 4 MiB pooled blocks so we can span multiple blocks quickly without heavy VRAM use.
        let block_sz = 4u64 << 20;
        let alloc = VramAllocator::new(block_sz, 4096);
        assert_eq!(alloc.free_bytes_in_pool(0), 0);
        assert_eq!(alloc.free_bytes_in_pool(1), 0);
        assert_eq!(alloc.free_bytes_for_mem_type(mem_type), 0);

        // Allocate 1 permanent chunk (pool 0) and 1 transient chunk (pool 1).
        let perm = alloc
            .allocate(&dev.device, mem_type, 1 << 20, 4096)
            .expect("permanent pool 0 alloc");
        let trans_a = alloc
            .allocate_in_pool(&dev.device, 1 << 20, 4096, mem_type, 1)
            .expect("transient pool 1 alloc A");

        assert_eq!(perm.pool_class, 0);
        assert_eq!(trans_a.pool_class, 1);
        assert_ne!(
            perm.block_id, trans_a.block_id,
            "pool 0 and pool 1 must never share a VkDeviceMemory block"
        );
        assert_eq!(alloc.free_bytes_in_pool(0), block_sz - (1 << 20));
        assert_eq!(alloc.free_bytes_in_pool(1), block_sz - (1 << 20));
        assert_eq!(alloc.free_bytes_in_pool(2), 0);
        assert_eq!(
            alloc.free_bytes_for_mem_type(mem_type),
            2 * (block_sz - (1 << 20)),
            "free_bytes_for_mem_type must sum non-dedicated blocks across all pool classes"
        );

        // Fill 3 separate 4 MiB blocks in pool 1 (each 2 MiB chunk fits 2 per 4 MiB block).
        let mut transient = vec![trans_a];
        for _ in 0..5 {
            transient.push(
                alloc
                    .allocate_in_pool(&dev.device, 2 << 20, 4096, mem_type, 1)
                    .expect("transient pool 1 multi-block alloc"),
            );
        }
        let stats_peak = alloc.stats();
        assert_eq!(stats_peak.block_count, 4, "1 block in pool 0 + 3 blocks in pool 1");

        // Free ALL transient pool 1 allocations while permanent pool 0 stays pinned.
        // Because excess empty pooled blocks are released when `empty_pooled_count > 1`,
        // pool 1 must shrink from 3 blocks down to 1 spare 4 MiB block!
        for a in transient {
            alloc.free(&dev.device, a);
        }
        let stats_after_evict = alloc.stats();
        assert_eq!(
            stats_after_evict.block_count, 2,
            "pool 1 must release empty blocks down to at most 1 spare block"
        );
        assert_eq!(alloc.free_bytes_in_pool(1), block_sz);
        assert_eq!(alloc.free_bytes_in_pool(0), block_sz - (1 << 20));

        // Cleanup remaining allocations and allocator blocks before device drops.
        alloc.free(&dev.device, perm);
        assert_eq!(alloc.stats().live_allocations, 0);
        assert_eq!(alloc.free_bytes_in_pool(0), block_sz);
        unsafe { alloc.destroy_all(&dev.device) };
        assert_eq!(alloc.stats().block_count, 0);
        assert_eq!(alloc.free_bytes_in_pool(0), 0);
        assert_eq!(alloc.free_bytes_in_pool(1), 0);
        assert_eq!(alloc.free_bytes_for_mem_type(mem_type), 0);

        // Verify VulkanTexture::new routes ALL texture usages (RT, STORAGE, and sampled-only)
        // through unified pool 0 so late RTs/DSVs/UAVs reuse evicted sampled-texture holes.
        let before_0 = dev.vram.free_bytes_in_pool(0);
        let before_1 = dev.vram.free_bytes_in_pool(1);
        let rt = VulkanTexture::new(
            dev.clone(),
            &TextureDesc::tex_2d(
                64,
                64,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            ),
        )
        .expect("RT texture");
        let blocks_after_rt = dev.vram.stats().block_count;
        assert!(dev.vram.free_bytes_in_pool(0) > before_0, "RT must allocate a pool 0 block");
        assert_eq!(dev.vram.free_bytes_in_pool(1), before_1, "RT must not touch pool 1");

        let storage = VulkanTexture::new(
            dev.clone(),
            &TextureDesc::tex_2d(
                64,
                64,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            ),
        )
        .expect("STORAGE texture");
        assert_eq!(dev.vram.free_bytes_in_pool(1), before_1, "STORAGE must stay in pool 0");
        assert_eq!(
            dev.vram.stats().block_count,
            blocks_after_rt,
            "STORAGE must share pool 0 block"
        );

        let sampled = VulkanTexture::new(
            dev.clone(),
            &TextureDesc::tex_2d(
                64,
                64,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            ),
        )
        .expect("sampled-only texture");
        assert_eq!(
            dev.vram.free_bytes_in_pool(1),
            before_1,
            "sampled-only texture must route to unified pool 0 (never pool 1)"
        );
        assert_eq!(
            dev.vram.stats().block_count,
            blocks_after_rt,
            "sampled-only texture must share the existing pool 0 block with RT/STORAGE"
        );

        drop(sampled);
        drop(storage);
        drop(rt);
    }

    #[test]
    fn vram_block_candidates_filters_sub_4mib_dedicated_blocks() {
        let block_sz = DEFAULT_BLOCK_SIZE; // 64 MiB
        let align = 4096;

        // Tiny (< 4 MiB) allocations must NEVER get a dedicated fallback candidate.
        assert_eq!(
            build_block_candidates(block_sz, 64 << 10, align),
            vec![(64 << 20, false), (16 << 20, false)]
        );
        assert_eq!(
            build_block_candidates(block_sz, 450 << 10, align),
            vec![(64 << 20, false), (16 << 20, false)]
        );
        assert_eq!(
            build_block_candidates(block_sz, (4 << 20) - 4096, align),
            vec![(64 << 20, false), (16 << 20, false)]
        );

        // >= 4 MiB (and < 16 MiB) gets exact-fit dedicated fallback after 64 MiB and 16 MiB.
        assert_eq!(
            build_block_candidates(block_sz, 4 << 20, align),
            vec![(64 << 20, false), (16 << 20, false), (4 << 20, true)]
        );
        assert_eq!(
            build_block_candidates(block_sz, 8 << 20, align),
            vec![(64 << 20, false), (16 << 20, false), (8 << 20, true)]
        );

        // Exact 16 MiB matches the quarter pooled block (no duplicate entry).
        assert_eq!(
            build_block_candidates(block_sz, 16 << 20, align),
            vec![(64 << 20, false), (16 << 20, false)]
        );

        // Between 16 MiB and 32 MiB gets 64 MiB pooled + exact-fit dedicated fallback.
        assert_eq!(
            build_block_candidates(block_sz, 24 << 20, align),
            vec![(64 << 20, false), (24 << 20, true)]
        );

        // Strictly dedicated (> block_size / 2) always gets [(exact_size, true)],
        // even when `block_size` is small (e.g. 4 MiB -> 3 MiB dedicated).
        assert_eq!(
            build_block_candidates(block_sz, 40 << 20, align),
            vec![(40 << 20, true)]
        );
        assert_eq!(
            build_block_candidates(4 << 20, 3 << 20, align),
            vec![(3 << 20, true)]
        );
        assert_eq!(
            build_block_candidates(4 << 20, 1 << 20, align),
            vec![(4 << 20, false)]
        );
    }

    #[test]
    fn vram_free_bytes_for_mem_type_excludes_dedicated_and_isolates_mem_types() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let Some(dev_mt) = dev.find_device_local_memory_type(u32::MAX) else {
            return;
        };
        let host_mt = (0..dev.memory_properties.memory_type_count).find(|&i| {
            let flags = dev.memory_properties.memory_types[i as usize].property_flags;
            flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                && !flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        });

        let block_sz = 4u64 << 20;
        let alloc = VramAllocator::new(block_sz, 4096);

        let p0 = alloc
            .allocate_in_pool(&dev.device, 1 << 20, 4096, dev_mt, 0)
            .expect("pool 0 alloc");
        let p1 = alloc
            .allocate_in_pool(&dev.device, 1 << 20, 4096, dev_mt, 1)
            .expect("pool 1 alloc");
        // Dedicated block (> block_sz = 4 MiB, cannot fit in p0's 3 MiB free range):
        // must NOT contribute to free_bytes_for_mem_type.
        let ded = alloc
            .allocate(&dev.device, dev_mt, 5 << 20, 4096)
            .expect("dedicated alloc");
        assert_ne!(ded.block_id, p0.block_id);
        assert_ne!(ded.block_id, p1.block_id);

        let expected_dev_free = 2 * (block_sz - (1 << 20));
        assert_eq!(alloc.free_bytes_for_mem_type(dev_mt), expected_dev_free);

        if let Some(hmt) = host_mt {
            let h0 = alloc
                .allocate(&dev.device, hmt, 1 << 20, 4096)
                .expect("host spill alloc");
            assert_eq!(
                alloc.free_bytes_for_mem_type(dev_mt),
                expected_dev_free,
                "HOST_VISIBLE block must not affect DEVICE_LOCAL mem_type free bytes"
            );
            assert_eq!(alloc.free_bytes_for_mem_type(hmt), block_sz - (1 << 20));
            alloc.free(&dev.device, h0);
        }

        alloc.free(&dev.device, ded);
        alloc.free(&dev.device, p1);
        alloc.free(&dev.device, p0);
        unsafe { alloc.destroy_all(&dev.device) };
    }

    #[test]
    fn vram_oom_cooldown_allows_existing_free_ranges_and_clears_on_block_release() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let Some(dev_mt) = dev.find_device_local_memory_type(u32::MAX) else {
            return;
        };
        let host_mt = (0..dev.memory_properties.memory_type_count).find(|&i| {
            let flags = dev.memory_properties.memory_types[i as usize].property_flags;
            flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                && !flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        });

        let block_sz = 4u64 << 20;
        let alloc = VramAllocator::new(block_sz, 4096);

        // Seed 1 pooled 4 MiB block (1 MiB used -> 3 MiB free) and 1 dedicated 5 MiB block.
        let pooled_a = alloc
            .allocate(&dev.device, dev_mt, 1 << 20, 4096)
            .expect("pooled A");
        let ded = alloc
            .allocate(&dev.device, dev_mt, 5 << 20, 4096)
            .expect("dedicated block");
        assert_ne!(ded.block_id, pooled_a.block_id);

        // Activate OOM cooldown for `dev_mt`.
        alloc.set_oom_cooldown_for_test(dev_mt, OOM_COOLDOWN_DURATION);

        // 1. Sub-allocation fitting in existing pooled free space MUST succeed in O(1) during cooldown.
        let pooled_b = alloc
            .allocate(&dev.device, dev_mt, 1 << 20, 4096)
            .expect("existing free range must still satisfy allocations during OOM cooldown");
        assert_eq!(pooled_b.block_id, pooled_a.block_id);

        // 2. Allocation requiring a NEW VkDeviceMemory block must fail IMMEDIATELY (no 15 ms retry).
        let t0 = Instant::now();
        let err = alloc.allocate(&dev.device, dev_mt, 3 << 20, 4096);
        assert!(err.is_err(), "new block allocation must be skipped during OOM cooldown");
        assert!(
            t0.elapsed() < Duration::from_millis(5),
            "OOM cooldown skip must be immediate, took {:?}",
            t0.elapsed()
        );

        // 3. Cooldown on `dev_mt` must NOT block fallback allocations on a different memory type.
        if let Some(hmt) = host_mt {
            let host_alloc = alloc
                .allocate(&dev.device, hmt, 1 << 20, 4096)
                .expect("HOST_VISIBLE fallback must not be blocked by DEVICE_LOCAL cooldown");
            alloc.free(&dev.device, host_alloc);
        }

        // 4. Freeing a sub-allocation without releasing a VkDeviceMemory block keeps cooldown active.
        alloc.free(&dev.device, pooled_b);
        assert!(
            alloc.inner.lock().unwrap().oom_cooldown.contains_key(&dev_mt),
            "sub-allocation free without block release must not clear OOM cooldown"
        );

        // 5. Releasing a block of `dev_mt` clears OOM cooldown so new blocks can allocate immediately.
        alloc.free(&dev.device, ded);
        assert!(
            !alloc.inner.lock().unwrap().oom_cooldown.contains_key(&dev_mt),
            "releasing a block must clear OOM cooldown for its mem_type_index"
        );
        let ded2 = alloc
            .allocate(&dev.device, dev_mt, 5 << 20, 4096)
            .expect("new block allocation must succeed immediately after block release clears cooldown");

        // 6. An expired cooldown entry must auto-clear and allow allocation.
        alloc
            .inner
            .lock()
            .unwrap()
            .oom_cooldown
            .insert(dev_mt, Instant::now() - Duration::from_millis(1));
        let ded3 = alloc
            .allocate(&dev.device, dev_mt, 5 << 20, 4096)
            .expect("expired OOM cooldown must allow new block allocation");
        assert!(!alloc.inner.lock().unwrap().oom_cooldown.contains_key(&dev_mt));

        alloc.free(&dev.device, ded3);
        alloc.free(&dev.device, ded2);
        alloc.free(&dev.device, pooled_a);
        unsafe { alloc.destroy_all(&dev.device) };
    }
}
