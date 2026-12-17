//! Demand-paged sparse `DEVICE_LOCAL` BDA buffers (`VK_BUFFER_CREATE_SPARSE_BINDING_BIT |
//! VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT`).
//!
//! Allows large contiguous guest heaps (such as GTA 6's ~956 MiB `MEM_PRIVATE` write-combined
//! rendering heap) to expose a **single** contiguous 64-bit `VkDeviceAddress` (`BDA`) with zero
//! artificial 64 MiB splits, while committing physical 256 KiB tiles on demand from a capped
//! `DEVICE_LOCAL` VRAM pool (608 GB/s GDDR6X) with seamless `HOST_VISIBLE` overflow on the
//! exact same BDA if active tiles exceed the VRAM cap.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::device::VulkanDevice;

/// Default physical tile granularity for sparse buffer bindings (`256 KiB`, exact 4x multiple of
/// standard 64 KiB sparse alignment — keeps active 16 GiB sparse arenas compact inside GDDR6X VRAM).
pub const SPARSE_TILE_BYTES: usize = 256 << 10;

/// Physical backing block size allocated from Vulkan (`32 MiB` = 128 tiles per `VkDeviceMemory`).
const SPARSE_BLOCK_BYTES: usize = 32 << 20;

/// Tile state stored lock-free per tile in [`SparseVramBuffer`].
pub const TILE_UNBOUND: u8 = 0;
pub const TILE_VRAM: u8 = 1;
pub const TILE_HOST: u8 = 2;

/// Snapshot of physical memory committed by a [`SparseMemoryPool`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SparsePoolStats {
    pub vram_allocated_bytes: usize,
    pub vram_bound_bytes: usize,
    pub host_allocated_bytes: usize,
    pub host_bound_bytes: usize,
    pub vram_tiles: u64,
    pub host_tiles: u64,
    pub bind_submits: u64,
}

struct SparseMemBlock {
    memory: vk::DeviceMemory,
    memory_type_index: u32,
    capacity: usize,
    used: usize,
}

struct SparsePoolInner {
    vram_blocks: Vec<SparseMemBlock>,
    host_blocks: Vec<SparseMemBlock>,
    vram_allocated_bytes: usize,
    vram_bound_bytes: usize,
    host_allocated_bytes: usize,
    host_bound_bytes: usize,
    vram_tiles: u64,
    host_tiles: u64,
    bind_submits: u64,
    pending_binds: Vec<(vk::Buffer, vk::SparseMemoryBind)>,
}

/// Shared physical backing pool and `vkQueueBindSparse` timeline batcher for sparse BDA buffers.
pub struct SparseMemoryPool {
    dev: Arc<VulkanDevice>,
    timeline: vk::Semaphore,
    timeline_next: AtomicU64,
    last_signaled_val: AtomicU64,
    last_completed_val: AtomicU64,
    has_pending: AtomicBool,
    vram_budget_bytes: usize,
    vram_uav_reserve_bytes: usize,
    bind_submit_lock: Mutex<()>,
    inner: Mutex<SparsePoolInner>,
}

// SAFETY: `vk::Semaphore` and `vk::DeviceMemory` handles are immutable after creation and all
// mutable block/pending-bind state is guarded by `Mutex<SparsePoolInner>`.
unsafe impl Send for SparseMemoryPool {}
unsafe impl Sync for SparseMemoryPool {}

impl SparseMemoryPool {
    /// Creates a new sparse memory pool with a hard `DEVICE_LOCAL` VRAM cap (`vram_budget_bytes`)
    /// and a portion (`vram_uav_reserve_bytes`, clamped to `vram_budget_bytes`) reserved strictly
    /// for `prefer_vram = true` (UAV/hot-write) tiles.
    pub fn new(
        dev: Arc<VulkanDevice>,
        vram_budget_bytes: usize,
        vram_uav_reserve_bytes: usize,
    ) -> Result<Self> {
        if !dev.caps.has_sparse_buffer {
            bail!("Vulkan device does not support sparseBinding + sparseResidencyBuffer");
        }
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        let timeline = unsafe {
            dev.device
                .create_semaphore(&sem_info, None)
                .context("vkCreateSemaphore(sparse timeline) failed")?
        };
        Ok(Self {
            dev,
            timeline,
            timeline_next: AtomicU64::new(1),
            last_signaled_val: AtomicU64::new(0),
            last_completed_val: AtomicU64::new(0),
            has_pending: AtomicBool::new(false),
            vram_budget_bytes,
            vram_uav_reserve_bytes: vram_uav_reserve_bytes.min(vram_budget_bytes),
            bind_submit_lock: Mutex::new(()),
            inner: Mutex::new(SparsePoolInner {
                vram_blocks: Vec::new(),
                host_blocks: Vec::new(),
                vram_allocated_bytes: 0,
                vram_bound_bytes: 0,
                host_allocated_bytes: 0,
                host_bound_bytes: 0,
                vram_tiles: 0,
                host_tiles: 0,
                bind_submits: 0,
                pending_binds: Vec::with_capacity(64),
            }),
        })
    }

    pub fn timeline_semaphore(&self) -> vk::Semaphore {
        self.timeline
    }

    pub fn stats(&self) -> SparsePoolStats {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        SparsePoolStats {
            vram_allocated_bytes: g.vram_allocated_bytes,
            vram_bound_bytes: g.vram_bound_bytes,
            host_allocated_bytes: g.host_allocated_bytes,
            host_bound_bytes: g.host_bound_bytes,
            vram_tiles: g.vram_tiles,
            host_tiles: g.host_tiles,
            bind_submits: g.bind_submits,
        }
    }

    fn alloc_raw_block(
        dev: &VulkanDevice,
        size: usize,
        mem_type: u32,
    ) -> Result<vk::DeviceMemory> {
        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(size as u64)
            .memory_type_index(mem_type)
            .push_next(&mut flags_info);
        let mut attempt = 0u32;
        loop {
            match unsafe { dev.device.allocate_memory(&alloc_info, None) } {
                Ok(mem) => return Ok(mem),
                Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY) if attempt < 8 => {
                    attempt += 1;
                    std::thread::sleep(std::time::Duration::from_millis(15));
                }
                Err(e) => {
                    return Err(e).with_context(|| {
                        format!(
                            "SparseMemoryPool vkAllocateMemory failed (size={} MiB, type={mem_type})",
                            size >> 20
                        )
                    });
                }
            }
        }
    }

    fn alloc_slice_from(
        dev: &VulkanDevice,
        blocks: &mut Vec<SparseMemBlock>,
        allocated_bytes: &mut usize,
        budget_bytes: usize,
        req_bytes: usize,
        align: usize,
        mem_type: u32,
    ) -> Option<(vk::DeviceMemory, u64)> {
        let align = align.max(64 << 10);
        for blk in blocks.iter_mut().rev() {
            if blk.memory_type_index != mem_type {
                continue;
            }
            let off = blk.used.next_multiple_of(align);
            if off.saturating_add(req_bytes) <= blk.capacity {
                blk.used = off + req_bytes;
                return Some((blk.memory, off as u64));
            }
        }
        let avail = budget_bytes.saturating_sub(*allocated_bytes);
        if req_bytes > avail {
            return None;
        }
        let block_cap = req_bytes
            .max(SPARSE_BLOCK_BYTES.min(avail))
            .next_multiple_of(align);
        let block_cap = block_cap.min(avail);
        if block_cap < req_bytes {
            return None;
        }
        let mem = Self::alloc_raw_block(dev, block_cap, mem_type).ok()?;
        *allocated_bytes += block_cap;
        blocks.push(SparseMemBlock {
            memory: mem,
            memory_type_index: mem_type,
            capacity: block_cap,
            used: req_bytes,
        });
        Some((mem, 0))
    }

    /// Allocates backing memory for a single sparse tile and enqueues its `vk::SparseMemoryBind`.
    /// Returns `Some(TILE_VRAM)` or `Some(TILE_HOST)` on success.
    fn queue_tile_bind(
        &self,
        buffer: vk::Buffer,
        resource_offset: usize,
        tile_len: usize,
        align: usize,
        memory_type_bits: u32,
        prefer_vram: bool,
    ) -> Option<u8> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *guard;
        let vram_limit = if prefer_vram {
            self.vram_budget_bytes
        } else {
            self.vram_budget_bytes
                .saturating_sub(self.vram_uav_reserve_bytes)
        };

        // Where sparse buffers take `DEVICE_LOCAL` memory alone (e.g. NVIDIA 620: type bits 0b10),
        // `find_host_visible_coherent_memory_type` falls back to that same `DEVICE_LOCAL` type.
        // Never allow host overflow to bypass `vram_budget_bytes` with card memory: warn once and
        // return `None` when the VRAM budget is exhausted.
        let host_type = self
            .dev
            .find_host_visible_coherent_memory_type(memory_type_bits);
        let host_is_card = host_type.is_none_or(|t| {
            self.dev.memory_properties.memory_types[t as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        });
        if host_is_card {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    memory_type_bits = format_args!("{memory_type_bits:#b}"),
                    vram_budget_mb = self.vram_budget_bytes >> 20,
                    "sparse buffers take card memory alone here: host overflow disabled to enforce vram_budget_bytes"
                );
            });
        }
        let mut bound: Option<(vk::DeviceMemory, u64, u8)> = None;
        if g.vram_bound_bytes.saturating_add(tile_len) <= vram_limit
            && let Some(vram_type) = self.dev.find_device_local_memory_type(memory_type_bits)
            && let Some((mem, off)) = Self::alloc_slice_from(
                &self.dev,
                &mut g.vram_blocks,
                &mut g.vram_allocated_bytes,
                self.vram_budget_bytes,
                tile_len,
                align,
                vram_type,
            )
        {
            g.vram_bound_bytes += tile_len;
            g.vram_tiles += 1;
            bound = Some((mem, off, TILE_VRAM));
        }

        if bound.is_none()
            && !host_is_card
            && let Some(host_type) = host_type
            && let Some((mem, off)) = Self::alloc_slice_from(
                &self.dev,
                &mut g.host_blocks,
                &mut g.host_allocated_bytes,
                usize::MAX,
                tile_len,
                align,
                host_type,
            )
        {
            g.host_bound_bytes += tile_len;
            g.host_tiles += 1;
            bound = Some((mem, off, TILE_HOST));
        }

        let (mem, mem_off, kind) = bound?;
        g.pending_binds.push((
            buffer,
            vk::SparseMemoryBind {
                resource_offset: resource_offset as u64,
                size: tile_len as u64,
                memory: mem,
                memory_offset: mem_off,
                flags: vk::SparseMemoryBindFlags::empty(),
            },
        ));
        self.has_pending.store(true, Ordering::Release);
        Some(kind)
    }

    fn pending_timeline_wait(&self) -> Option<(vk::Semaphore, u64)> {
        let sig = self.last_signaled_val.load(Ordering::Acquire);
        if sig == 0 || sig <= self.last_completed_val.load(Ordering::Acquire) {
            return None;
        }
        let done = unsafe {
            self.dev
                .device
                .get_semaphore_counter_value(self.timeline)
                .unwrap_or(0)
        };
        self.last_completed_val.fetch_max(done, Ordering::Release);
        (sig > done).then_some((self.timeline, sig))
    }

    /// Submits all queued `vk::SparseMemoryBind` operations on `graphics_queue` in a single
    /// `vkQueueBindSparse` call signaling this pool's timeline semaphore, OR returns the latest
    /// still-in-flight bind signal `(timeline, val)` so subsequent `vkQueueSubmit2` calls NEVER
    /// race ahead of GPU MMU page-table updates.
    pub fn flush_pending_binds(&self) -> Result<Option<(vk::Semaphore, u64)>> {
        if !self.has_pending.load(Ordering::Acquire) {
            return Ok(self.pending_timeline_wait());
        }
        let _submit_guard = self
            .bind_submit_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let binds = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let g = &mut *guard;
            if g.pending_binds.is_empty() {
                self.has_pending.store(false, Ordering::Release);
                Vec::new()
            } else {
                // Keep `has_pending` set until `bind_sparse_graphics_queue` succeeds and
                // `last_signaled_val` is updated so concurrent callers synchronize via
                // `bind_submit_lock` instead of taking the fast path with a stale timeline value.
                std::mem::take(&mut g.pending_binds)
            }
        };
        if binds.is_empty() {
            return Ok(self.pending_timeline_wait());
        }

        let mut by_buf: HashMap<vk::Buffer, Vec<vk::SparseMemoryBind>> = HashMap::new();
        for (buf, bind) in binds {
            by_buf.entry(buf).or_default().push(bind);
        }
        let buf_vecs: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)> = by_buf.into_iter().collect();
        let buffer_binds: Vec<vk::SparseBufferMemoryBindInfo<'_>> = buf_vecs
            .iter()
            .map(|(buf, list)| {
                vk::SparseBufferMemoryBindInfo::default()
                    .buffer(*buf)
                    .binds(list)
            })
            .collect();

        let sig_val = self.timeline_next.fetch_add(1, Ordering::AcqRel);
        let sig_vals = [sig_val];
        let sig_sems = [self.timeline];
        let mut tl_info = vk::TimelineSemaphoreSubmitInfo::default()
            .signal_semaphore_values(&sig_vals);
        let bind_info = vk::BindSparseInfo::default()
            .buffer_binds(&buffer_binds)
            .signal_semaphores(&sig_sems)
            .push_next(&mut tl_info);

        let bind_res = self
            .dev
            .bind_sparse_graphics_queue(&[bind_info], vk::Fence::null());
        drop(buffer_binds);
        if let Err(err) = bind_res {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let mut restored: Vec<(vk::Buffer, vk::SparseMemoryBind)> = buf_vecs
                .into_iter()
                .flat_map(|(buf, list)| list.into_iter().map(move |b| (buf, b)))
                .collect();
            restored.append(&mut guard.pending_binds);
            guard.pending_binds = restored;
            self.has_pending.store(true, Ordering::Release);
            return Err(err);
        }

        self.last_signaled_val.fetch_max(sig_val, Ordering::Release);
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.bind_submits += 1;
            if guard.pending_binds.is_empty() {
                self.has_pending.store(false, Ordering::Release);
            }
        }
        Ok(Some((self.timeline, sig_val)))
    }
}

impl Drop for SparseMemoryPool {
    fn drop(&mut self) {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let _ = self.dev.device.device_wait_idle();
            for blk in &g.vram_blocks {
                self.dev.device.free_memory(blk.memory, None);
            }
            for blk in &g.host_blocks {
                self.dev.device.free_memory(blk.memory, None);
            }
            self.dev.device.destroy_semaphore(self.timeline, None);
        }
    }
}

/// One contiguous virtual `VkBuffer` + 64-bit `VkDeviceAddress` (`BDA`) backed on demand by
/// 256 KiB tiles from a [`SparseMemoryPool`].
pub struct SparseVramBuffer {
    dev: Arc<VulkanDevice>,
    pub buffer: vk::Buffer,
    pub bda: vk::DeviceAddress,
    pub capacity: usize,
    pub tile_bytes: usize,
    align: usize,
    memory_type_bits: u32,
    tile_states: Box<[AtomicU8]>,
    bind_lock: Mutex<()>,
}

// SAFETY: `vk::Buffer` and `bda` are immutable after creation; `tile_states` uses atomics and
// tile-binding transitions are serialized by `bind_lock`.
unsafe impl Send for SparseVramBuffer {}
unsafe impl Sync for SparseVramBuffer {}

impl SparseVramBuffer {
    /// Creates a contiguous sparse BDA buffer covering `size_bytes` (rounded up to sparse
    /// alignment) with full compute/graphics/texel-buffer/indirect/RT usage flags.
    pub fn new(dev: Arc<VulkanDevice>, size_bytes: usize) -> Result<Self> {
        if !dev.caps.has_sparse_buffer {
            bail!("Vulkan device lacks sparseBinding + sparseResidencyBuffer");
        }
        let req_size = size_bytes.max(SPARSE_TILE_BYTES);
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        if dev.caps.has_acceleration_structure {
            usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        }
        let buf_info = vk::BufferCreateInfo::default()
            .flags(
                vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY,
            )
            .size(req_size as u64)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe {
            dev.device
                .create_buffer(&buf_info, None)
                .context("vkCreateBuffer(SPARSE_BINDING|SPARSE_RESIDENCY) failed")?
        };
        let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
        let align = (req.alignment as usize).max(64 << 10);
        let tile_bytes = SPARSE_TILE_BYTES.next_multiple_of(align);
        let capacity = req_size;
        let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let bda = unsafe { dev.device.get_buffer_device_address(&bda_info) };
        if bda == 0 {
            unsafe { dev.device.destroy_buffer(buffer, None) };
            bail!("vkGetBufferDeviceAddress returned 0 for sparse buffer");
        }
        crate::addresses::note(bda, capacity as u64, "sparse-vram");
        let tile_count = capacity.div_ceil(tile_bytes);
        let tile_states: Box<[AtomicU8]> = (0..tile_count)
            .map(|_| AtomicU8::new(TILE_UNBOUND))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Ok(Self {
            dev,
            buffer,
            bda,
            capacity,
            tile_bytes,
            align,
            memory_type_bits: req.memory_type_bits,
            tile_states,
            bind_lock: Mutex::new(()),
        })
    }

    /// Lock-free check of the backing state (`TILE_UNBOUND`, `TILE_VRAM`, `TILE_HOST`) of the tile
    /// containing byte `offset`.
    #[inline]
    pub fn tile_state_at(&self, offset: usize) -> u8 {
        let idx = offset / self.tile_bytes;
        self.tile_states
            .get(idx)
            .map_or(TILE_UNBOUND, |a| a.load(Ordering::Acquire))
    }

    /// Lock-free check whether every sparse tile overlapping `[offset, offset + len)` is already
    /// physically backed (`!= TILE_UNBOUND`).
    #[inline]
    pub fn is_range_bound(&self, offset: usize, len: usize) -> bool {
        if len == 0 || offset >= self.capacity {
            return true;
        }
        let end = offset.saturating_add(len).min(self.capacity);
        let t_lo = offset / self.tile_bytes;
        let t_hi = (end - 1) / self.tile_bytes;
        for t in t_lo..=t_hi {
            if self.tile_states[t].load(Ordering::Acquire) == TILE_UNBOUND {
                return false;
            }
        }
        true
    }

    /// Lock-free check whether EVERY sparse tile overlapping `[offset, offset + len)` is still
    /// `TILE_UNBOUND` (used to safely skip CPU all-zero writes without dropping zeroes on a
    /// dirty run that straddles an already-bound tile).
    #[inline]
    pub fn is_range_unbound(&self, offset: usize, len: usize) -> bool {
        if len == 0 || offset >= self.capacity {
            return true;
        }
        let end = offset.saturating_add(len).min(self.capacity);
        let t_lo = offset / self.tile_bytes;
        let t_hi = (end - 1) / self.tile_bytes;
        for t in t_lo..=t_hi {
            if self.tile_states[t].load(Ordering::Acquire) != TILE_UNBOUND {
                return false;
            }
        }
        true
    }

    /// Ensures every sparse tile overlapping `[offset, offset + len)` is physically backed in
    /// `pool`. Fast-path is completely lock-free once tiles are bound.
    ///
    /// Returns the list of `(tile_offset, tile_len)` byte spans that transitioned from
    /// `TILE_UNBOUND` -> bound during this call (so the caller can upload initial guest bytes).
    pub fn ensure_range(
        &self,
        pool: &SparseMemoryPool,
        offset: usize,
        len: usize,
        prefer_vram: bool,
    ) -> Vec<(usize, usize)> {
        if len == 0 || offset >= self.capacity {
            return Vec::new();
        }
        let end = offset.saturating_add(len).min(self.capacity);
        let t_lo = offset / self.tile_bytes;
        let t_hi = (end - 1) / self.tile_bytes;

        // Lock-free fast path when every tile in range is already bound.
        let mut any_unbound = false;
        for t in t_lo..=t_hi {
            if self.tile_states[t].load(Ordering::Acquire) == TILE_UNBOUND {
                any_unbound = true;
                break;
            }
        }
        if !any_unbound {
            return Vec::new();
        }

        let _guard = self.bind_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut newly_bound = Vec::new();
        for t in t_lo..=t_hi {
            if self.tile_states[t].load(Ordering::Acquire) != TILE_UNBOUND {
                continue;
            }
            let tile_off = t * self.tile_bytes;
            let raw_len = (self.capacity - tile_off).min(self.tile_bytes);
            // Last partial tile must still be aligned to `self.align` (Vulkan sparse requirement:
            // `resource_offset + size == buffer.size` or `size` is a multiple of `req.alignment`).
            let bind_len = if tile_off + raw_len == self.capacity {
                raw_len
            } else {
                raw_len.next_multiple_of(self.align).min(self.capacity - tile_off)
            };
            if let Some(kind) = pool.queue_tile_bind(
                self.buffer,
                tile_off,
                bind_len,
                self.align,
                self.memory_type_bits,
                prefer_vram,
            ) {
                self.tile_states[t].store(kind, Ordering::Release);
                newly_bound.push((tile_off, raw_len));
            }
        }
        newly_bound
    }
}

impl Drop for SparseVramBuffer {
    fn drop(&mut self) {
        crate::addresses::gone(self.bda);
        unsafe {
            self.dev.device.destroy_buffer(self.buffer, None);
        }
    }
}
