//! Phase I3: 100% Zero-Copy Vulkan 1.3 GPU Texture Detiling (`HostImportRegion` BDA ->
//! Compute SPIR-V -> `DEVICE_LOCAL` linear scratch buffer -> `vkCmdCopyBufferToImage`).
//!
//! Eliminates CPU LUT detiling and staging `memcpy` for eligible large (>= 64x64) 2D
//! textures whose guest VA already resides in a zero-copy `HostImportRegion` BDA.
//!
//! Toggle: `VICTORY_VK_GPU_DETILE` (default `1` = enabled; `0` = force CPU LUT detile).
//! Small (< 64x64), 3D, MSAA, or non-BDA (`mapped_shadow`) textures automatically fall
//! back to the existing CPU LUT detile path.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_formats::texture::{Dimension, Layout, Swizzle};

/// Embedded Vulkan 1.3 compute SPIR-V compiled from `detile/vk_gpu_detile.comp`
/// and validated with `spirv-val --target-env vulkan1.3`.
pub const VK_GPU_DETILE_SPV: &[u8] = include_bytes!("detile/vk_gpu_detile.spv");

/// Minimum width & height in texels for zero-copy GPU detiling (small textures stay
/// fast on CPU LUT without compute dispatch overhead).
pub const MIN_GPU_DETILE_DIM: u32 = 64;

/// Returns whether `VICTORY_VK_GPU_DETILE` is enabled (opt-in `"1"`; default `false`
/// while live `HostImportRegion` streaming snapshot isolation is hardened).
#[inline]
pub fn is_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_VK_GPU_DETILE")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Converts little-endian SPIR-V bytes into aligned `u32` words.
pub fn spv_bytes_to_words(bytes: &[u8]) -> Vec<u32> {
    assert!(
        bytes.len() >= 20 && bytes.len().is_multiple_of(4),
        "invalid SPIR-V byte length: {}",
        bytes.len()
    );
    let mut words = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    words
}

/// Packed 16-entry pattern table layout matching `PatternTable` in `vk_gpu_detile.comp`:
/// `entry[i] = [px | (py << 16), pz]`.
pub type PackedPattern = [[u32; 2]; 16];

/// Packs a `victory_formats::texture::Layout::gpu_detile_pattern` row into the GPU
/// `uvec2[16]` format read by `vk_gpu_detile.comp`.
#[inline]
pub fn pack_pattern(pat: &[[u16; 3]; 16]) -> PackedPattern {
    let mut out = [[0u32; 2]; 16];
    for i in 0..16 {
        let [px, py, pz] = pat[i];
        out[i] = [u32::from(px) | (u32::from(py) << 16), u32::from(pz)];
    }
    out
}

/// 96-byte push constant block matching `PushConstants` in `detile/vk_gpu_detile.comp`
/// byte-for-byte (`std430`, strictly <= 128-byte Vulkan 1.3 guaranteed minimum).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuDetilePushConstants {
    pub src_bda: u64,
    pub dst_bda: u64,
    pub pat_bda: u64,
    pub slice_mip_offset: u64,
    pub src_limit: u32,
    pub width: u32,
    pub height: u32,
    pub dst_row_pitch: u32,
    pub elem_bytes: u32,
    pub elem_log2: u32,
    pub pitch_blocks: u32,
    pub bw_log2: u32,
    pub bh_log2: u32,
    pub block_log2: u32,
    pub tail_x: u32,
    pub tail_y: u32,
    pub slice_z: u32,
    pub words_per_row: u32,
    pub flags: u32,
    pub _pad0: u32,
}

const _: () = assert!(std::mem::size_of::<GpuDetilePushConstants>() == 96);

impl GpuDetilePushConstants {
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `GpuDetilePushConstants` is `#[repr(C)]` plain old data with no padding.
        unsafe {
            std::slice::from_raw_parts(
                (self as *const Self).cast::<u8>(),
                std::mem::size_of::<Self>(),
            )
        }
    }
}

/// Returns `true` if `layout` is eligible for zero-copy GPU compute detiling:
/// large (>= 64x64) single-sampled 2D addressable texture with 1/2/4/8/16-byte elements.
#[inline]
pub fn is_eligible_layout(layout: &Layout) -> bool {
    let d = &layout.desc;
    if d.dimension != Dimension::Tex2d
        || d.samples != 1
        || d.width < MIN_GPU_DETILE_DIM
        || d.height < MIN_GPU_DETILE_DIM
        || !layout.addressable()
        || !matches!(d.element_bytes, 1 | 2 | 4 | 8 | 16)
        || layout.size == 0
        || layout.size > u64::from(u32::MAX)
    {
        return false;
    }
    if d.swizzle != Swizzle::LINEAR && layout.gpu_detile_pattern().is_none() {
        return false;
    }
    true
}

/// Computes the 256-byte-aligned linear destination row pitch (guaranteed multiple of 4
/// and multiple of `elem_bytes`) for one mip level.
#[inline]
pub fn linear_row_pitch(width_elements: u32, elem_bytes: u32) -> Option<u32> {
    let raw = width_elements.checked_mul(elem_bytes)?;
    if raw == 0 {
        return None;
    }
    raw.checked_next_multiple_of(256)
}

/// Builds the 96-byte push constants and `(groups_x, groups_y, 1)` dispatch counts for
/// one 2D subresource (`mip`, `slice`). Returns `None` if parameters are invalid or
/// out of range for the compute shader.
#[allow(clippy::too_many_arguments)]
pub fn build_subresource_dispatch(
    layout: &Layout,
    mip: u32,
    slice: u32,
    src_bda: u64,
    src_limit: u32,
    dst_bda: u64,
    pat_bda: u64,
    dst_row_pitch: u32,
) -> Option<(GpuDetilePushConstants, [u32; 3])> {
    if !is_eligible_layout(layout) || slice >= layout.slices {
        return None;
    }
    if (src_bda & 3) != 0 || (dst_bda & 3) != 0 || (dst_row_pitch & 3) != 0 {
        return None;
    }
    let m = layout.mips.get(mip as usize)?;
    if m.width == 0 || m.height == 0 {
        return None;
    }
    let elem_bytes = layout.desc.element_bytes;
    let row_bytes = m.width.checked_mul(elem_bytes)?;
    if dst_row_pitch < row_bytes {
        return None;
    }
    let linear = layout.desc.swizzle == Swizzle::LINEAR;
    if !linear && pat_bda == 0 {
        return None;
    }
    let slice_mip_offset = u64::from(slice)
        .checked_mul(layout.slice_size)?
        .checked_add(m.offset)?;
    let words_per_row = row_bytes.div_ceil(4);
    let pitch_blocks = if linear {
        m.pitch
    } else {
        m.pitch / layout.block[0]
    };
    let (tail_x, tail_y) = m.tail.map_or((0, 0), |t| (t.x, t.y));
    let pc = GpuDetilePushConstants {
        src_bda,
        dst_bda,
        pat_bda,
        slice_mip_offset,
        src_limit,
        width: m.width,
        height: m.height,
        dst_row_pitch,
        elem_bytes,
        elem_log2: elem_bytes.trailing_zeros(),
        pitch_blocks,
        bw_log2: layout.block[0].trailing_zeros(),
        bh_log2: layout.block[1].trailing_zeros(),
        block_log2: layout.alignment.trailing_zeros(),
        tail_x,
        tail_y,
        slice_z: slice,
        words_per_row,
        flags: u32::from(linear),
        _pad0: 0,
    };
    let groups = [words_per_row.div_ceil(16), m.height.div_ceil(16), 1];
    Some((pc, groups))
}

/// Exact CPU mirror of `tiled_byte_offset(x, y)` in `detile/vk_gpu_detile.comp`,
/// used by unit tests to verify 100% bit-exact address equivalence against
/// `victory_formats::texture::Layout::offset`.
pub fn sim_shader_byte_offset(pc: &GpuDetilePushConstants, pat: &PackedPattern, x: u32, y: u32) -> u64 {
    if (pc.flags & 1) != 0 {
        return pc.slice_mip_offset
            + (u64::from(y) * u64::from(pc.pitch_blocks) + u64::from(x)) * u64::from(pc.elem_bytes);
    }
    let tx = x + pc.tail_x;
    let ty = y + pc.tail_y;
    let bx = tx >> pc.bw_log2;
    let by = ty >> pc.bh_log2;
    let block_idx = u64::from(by) * u64::from(pc.pitch_blocks) + u64::from(bx);
    let mut intra = 0u32;
    for i in pc.elem_log2..pc.block_log2 {
        let [pxy, pz] = pat[i as usize];
        let px = pxy & 0xFFFF;
        let py = pxy >> 16;
        let parity = (tx & px) ^ (ty & py) ^ (pc.slice_z & pz);
        intra |= (parity.count_ones() & 1) << i;
    }
    pc.slice_mip_offset + (block_idx << pc.block_log2) + u64::from(intra)
}

/// Exact CPU simulation of `vk_gpu_detile.comp::main()` across every dispatch thread,
/// verifying both word-packing (1/2/4/8/16 BPP) and address arithmetic end-to-end.
pub fn sim_shader_detile(
    pc: &GpuDetilePushConstants,
    pat: &PackedPattern,
    src_tiled: &[u8],
    dst_linear: &mut [u8],
) {
    let read_u32 = |byte_off: u64| -> u32 {
        let idx = (byte_off & !3) as usize;
        if idx + 4 <= src_tiled.len() {
            u32::from_le_bytes([
                src_tiled[idx],
                src_tiled[idx + 1],
                src_tiled[idx + 2],
                src_tiled[idx + 3],
            ])
        } else {
            0
        }
    };
    let limit64 = u64::from(pc.src_limit).min(src_tiled.len() as u64);
    for gy in 0..pc.height {
        for gx in 0..pc.words_per_row {
            let mut val = 0u32;
            if pc.elem_bytes >= 4 {
                let words_per_elem = pc.elem_bytes >> 2;
                let elem_x = gx / words_per_elem;
                let word_in_elem = gx - elem_x * words_per_elem;
                if elem_x < pc.width {
                    let a = sim_shader_byte_offset(pc, pat, elem_x, gy)
                        + u64::from(word_in_elem << 2);
                    if a + 4 <= limit64 {
                        val = read_u32(a);
                    }
                }
            } else {
                let elems_per_word = 4u32 >> pc.elem_log2;
                let mask = if pc.elem_bytes == 1 { 0xFFu32 } else { 0xFFFFu32 };
                let bits_per_elem = pc.elem_bytes * 8;
                for k in 0..elems_per_word {
                    let elem_x = gx * elems_per_word + k;
                    if elem_x < pc.width {
                        let a = sim_shader_byte_offset(pc, pat, elem_x, gy);
                        if a + u64::from(pc.elem_bytes) <= limit64 {
                            let w = read_u32(a);
                            let byte_shift = ((a & 3) as u32) * 8;
                            val |= ((w >> byte_shift) & mask) << (k * bits_per_elem);
                        }
                    }
                }
            }
            let dst_off = (gy * pc.dst_row_pitch + gx * 4) as usize;
            if dst_off + 4 <= dst_linear.len() {
                dst_linear[dst_off..dst_off + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Global Telemetry Counters
// ---------------------------------------------------------------------------

static DETILE_TEX_COUNT: AtomicU64 = AtomicU64::new(0);
static DETILE_DISPATCH_COUNT: AtomicU64 = AtomicU64::new(0);
static DETILE_BYTES: AtomicU64 = AtomicU64::new(0);
static DETILE_FALLBACKS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Default)]
pub struct GpuDetileTelemetry {
    pub textures: u64,
    pub dispatches: u64,
    pub bytes_kb: u64,
    pub fallbacks: u64,
}

pub fn telemetry_snapshot() -> GpuDetileTelemetry {
    GpuDetileTelemetry {
        textures: DETILE_TEX_COUNT.load(Ordering::Relaxed),
        dispatches: DETILE_DISPATCH_COUNT.load(Ordering::Relaxed),
        bytes_kb: DETILE_BYTES.load(Ordering::Relaxed) >> 10,
        fallbacks: DETILE_FALLBACKS.load(Ordering::Relaxed),
    }
}

#[inline]
pub fn note_fallback() {
    DETILE_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// Vulkan 1.3 Runtime (`#[cfg(all(windows, feature = "vulkan"))]`)
// ---------------------------------------------------------------------------

#[cfg(all(windows, feature = "vulkan"))]
mod vk_impl {
    use std::collections::{HashMap, VecDeque};
    use std::sync::{Arc, Mutex};

    use victory_vulkan::{VulkanDevice, vk};

    use super::*;

    /// `DEVICE_LOCAL` linear scratch buffer chunk (`STORAGE_BUFFER | TRANSFER_SRC | BDA`)
    /// recycled strictly after GPU timeline semaphore completion.
    pub struct DetileScratchChunk {
        dev: Arc<VulkanDevice>,
        pub buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        pub bda: u64,
        pub capacity: usize,
    }

    impl Drop for DetileScratchChunk {
        fn drop(&mut self) {
            unsafe {
                self.dev.device.destroy_buffer(self.buffer, None);
                self.dev.device.free_memory(self.memory, None);
            }
        }
    }

    fn alloc_device_local_scratch(
        dev: Arc<VulkanDevice>,
        capacity: usize,
    ) -> Option<Arc<DetileScratchChunk>> {
        let buf_info = vk::BufferCreateInfo::default()
            .size(capacity as u64)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { dev.device.create_buffer(&buf_info, None) }.ok()?;
        let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
        let count = dev.memory_properties.memory_type_count;
        let mem_type = (0..count).find(|&i| {
            let flags = dev.memory_properties.memory_types[i as usize].property_flags;
            (req.memory_type_bits & (1u32 << i)) != 0
                && flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                && !flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        })?;
        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type)
            .push_next(&mut flags_info);
        let memory = match unsafe { dev.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(_) => {
                unsafe { dev.device.destroy_buffer(buffer, None) };
                return None;
            }
        };
        if unsafe { dev.device.bind_buffer_memory(buffer, memory, 0) }.is_err() {
            unsafe {
                dev.device.destroy_buffer(buffer, None);
                dev.device.free_memory(memory, None);
            }
            return None;
        }
        let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let bda = unsafe { dev.device.get_buffer_device_address(&bda_info) };
        Some(Arc::new(DetileScratchChunk {
            dev,
            buffer,
            memory,
            bda,
            capacity,
        }))
    }

    struct DetileScratchPool {
        active: Option<Arc<DetileScratchChunk>>,
        cursor: usize,
        free: Vec<Arc<DetileScratchChunk>>,
        in_flight: VecDeque<(u64, Arc<DetileScratchChunk>)>,
    }

    impl DetileScratchPool {
        const CHUNK_BYTES: usize = 32 << 20;
        const MAX_SINGLE_BYTES: usize = 64 << 20;
        const MAX_FREE_CHUNKS: usize = 4;

        fn new() -> Self {
            Self {
                active: None,
                cursor: 0,
                free: Vec::new(),
                in_flight: VecDeque::new(),
            }
        }

        fn recycle(&mut self, done_seq: u64) {
            while let Some((seq, _)) = self.in_flight.front() {
                if *seq > done_seq {
                    break;
                }
                if let Some((_, chunk)) = self.in_flight.pop_front() {
                    if Arc::strong_count(&chunk) == 1
                        && chunk.capacity <= Self::CHUNK_BYTES
                        && self.free.len() < Self::MAX_FREE_CHUNKS
                    {
                        self.free.push(chunk);
                    }
                }
            }
        }

        fn reserve(
            &mut self,
            dev: &Arc<VulkanDevice>,
            bytes: usize,
            done_seq: u64,
        ) -> Option<(Arc<DetileScratchChunk>, u64, u64)> {
            if bytes == 0 || bytes > Self::MAX_SINGLE_BYTES {
                return None;
            }
            self.recycle(done_seq);
            let aligned = self.cursor.next_multiple_of(256);
            if let Some(a) = self.active.as_ref()
                && aligned.saturating_add(bytes) <= a.capacity
            {
                self.cursor = aligned + bytes;
                let off = aligned as u64;
                return Some((Arc::clone(a), off, a.bda + off));
            }
            if let Some(old) = self.active.take() {
                self.cursor = 0;
                if Arc::strong_count(&old) == 1
                    && old.capacity <= Self::CHUNK_BYTES
                    && self.free.len() < Self::MAX_FREE_CHUNKS
                {
                    self.free.push(old);
                }
            }
            if let Some(pos) = self.free.iter().rposition(|c| c.capacity >= bytes) {
                let chunk = self.free.swap_remove(pos);
                let out = Arc::clone(&chunk);
                let bda = out.bda;
                self.active = Some(chunk);
                self.cursor = bytes;
                return Some((out, 0, bda));
            }
            let cap = bytes.next_multiple_of(65_536).max(Self::CHUNK_BYTES);
            let chunk = alloc_device_local_scratch(Arc::clone(dev), cap)?;
            let out = Arc::clone(&chunk);
            let bda = out.bda;
            if cap <= Self::CHUNK_BYTES {
                self.active = Some(chunk);
                self.cursor = bytes;
            }
            Some((out, 0, bda))
        }

        fn track_submitted(&mut self, seq: u64, chunks: Vec<Arc<DetileScratchChunk>>) {
            for c in chunks {
                self.in_flight.push_back((seq, c));
            }
        }
    }

    /// Tiny persistently mapped `HOST_COHERENT | SHADER_DEVICE_ADDRESS` buffer (32 KiB =
    /// 256 unique 128-byte swizzle patterns) written once per distinct swizzle pattern.
    struct PatternTablePool {
        dev: Arc<VulkanDevice>,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        mapped: *mut u8,
        bda: u64,
        next_slot: usize,
        max_slots: usize,
        cache: HashMap<PackedPattern, u64>,
    }

    // SAFETY: `mapped` is persistently mapped HOST_COHERENT memory synchronized under Mutex.
    unsafe impl Send for PatternTablePool {}

    impl Drop for PatternTablePool {
        fn drop(&mut self) {
            unsafe {
                self.dev.device.unmap_memory(self.memory);
                self.dev.device.destroy_buffer(self.buffer, None);
                self.dev.device.free_memory(self.memory, None);
            }
        }
    }

    impl PatternTablePool {
        const SLOT_BYTES: usize = 128; // 16 * sizeof(uvec2)
        const MAX_SLOTS: usize = 256; // 32 KiB total (covers all 165 console patterns + headroom)

        fn new(dev: Arc<VulkanDevice>) -> Option<Self> {
            let cap = Self::SLOT_BYTES * Self::MAX_SLOTS;
            let buf_info = vk::BufferCreateInfo::default()
                .size(cap as u64)
                .usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = unsafe { dev.device.create_buffer(&buf_info, None) }.ok()?;
            let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
            let mem_type = dev.find_host_visible_cached_coherent_memory_type(req.memory_type_bits)
                .or_else(|| {
                    (0..dev.memory_properties.memory_type_count).find(|&i| {
                        let f = dev.memory_properties.memory_types[i as usize].property_flags;
                        (req.memory_type_bits & (1u32 << i)) != 0
                            && f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                            && f.contains(vk::MemoryPropertyFlags::HOST_COHERENT)
                    })
                })?;
            let mut flags_info = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type)
                .push_next(&mut flags_info);
            let memory = match unsafe { dev.device.allocate_memory(&alloc_info, None) } {
                Ok(m) => m,
                Err(_) => {
                    unsafe { dev.device.destroy_buffer(buffer, None) };
                    return None;
                }
            };
            if unsafe { dev.device.bind_buffer_memory(buffer, memory, 0) }.is_err() {
                unsafe {
                    dev.device.destroy_buffer(buffer, None);
                    dev.device.free_memory(memory, None);
                }
                return None;
            }
            let mapped = match unsafe {
                dev.device
                    .map_memory(memory, 0, cap as u64, vk::MemoryMapFlags::empty())
            } {
                Ok(p) => p.cast::<u8>(),
                Err(_) => {
                    unsafe {
                        dev.device.destroy_buffer(buffer, None);
                        dev.device.free_memory(memory, None);
                    }
                    return None;
                }
            };
            let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            let bda = unsafe { dev.device.get_buffer_device_address(&bda_info) };
            Some(Self {
                dev,
                buffer,
                memory,
                mapped,
                bda,
                next_slot: 0,
                max_slots: Self::MAX_SLOTS,
                cache: HashMap::with_capacity(64),
            })
        }

        fn intern(&mut self, pat: PackedPattern) -> Option<u64> {
            if let Some(&bda) = self.cache.get(&pat) {
                return Some(bda);
            }
            if self.next_slot >= self.max_slots {
                return None;
            }
            let off = self.next_slot * Self::SLOT_BYTES;
            self.next_slot += 1;
            // SAFETY: `off + SLOT_BYTES <= cap`, `mapped` is persistently mapped HOST_COHERENT.
            unsafe {
                let dst = self.mapped.add(off).cast::<u32>();
                for i in 0..16 {
                    dst.add(i * 2).write(pat[i][0]);
                    dst.add(i * 2 + 1).write(pat[i][1]);
                }
            }
            let bda = self.bda + off as u64;
            self.cache.insert(pat, bda);
            Some(bda)
        }
    }

    /// One prepared GPU detile dispatch targeting a single mip/layer of a `VkImage`.
    pub struct PreparedDetileSubresource {
        pub pc: GpuDetilePushConstants,
        pub groups: [u32; 3],
        pub scratch: Arc<DetileScratchChunk>,
        pub scratch_offset: u64,
        pub row_texels: u32,
        pub mip_level: u32,
        pub array_layer: u32,
        pub copy_w: u32,
        pub copy_h: u32,
        pub dst_bytes: usize,
    }

    /// Vulkan 1.3 zero-copy compute detiler (0 descriptor sets, 96-byte push constants,
    /// BDA source + `DEVICE_LOCAL` linear scratch ring).
    pub struct VkGpuDetiler {
        dev: Arc<VulkanDevice>,
        pipeline_layout: vk::PipelineLayout,
        pipeline: vk::Pipeline,
        patterns: Mutex<PatternTablePool>,
        scratch: Mutex<DetileScratchPool>,
    }

    // SAFETY: Vulkan pipeline/layout handles are immutable; mutable pools are Mutex-guarded.
    unsafe impl Send for VkGpuDetiler {}
    unsafe impl Sync for VkGpuDetiler {}

    impl Drop for VkGpuDetiler {
        fn drop(&mut self) {
            unsafe {
                self.dev.device.destroy_pipeline(self.pipeline, None);
                self.dev
                    .device
                    .destroy_pipeline_layout(self.pipeline_layout, None);
            }
        }
    }

    impl VkGpuDetiler {
        pub fn new(dev: Arc<VulkanDevice>) -> Option<Self> {
            let patterns = PatternTablePool::new(Arc::clone(&dev))?;
            let words = spv_bytes_to_words(VK_GPU_DETILE_SPV);
            let shader_info = vk::ShaderModuleCreateInfo::default().code(&words);
            let module = unsafe { dev.device.create_shader_module(&shader_info, None) }.ok()?;
            let pc_range = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: std::mem::size_of::<GpuDetilePushConstants>() as u32,
            }];
            let layout_info =
                vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc_range);
            let pipeline_layout =
                match unsafe { dev.device.create_pipeline_layout(&layout_info, None) } {
                    Ok(l) => l,
                    Err(_) => {
                        unsafe { dev.device.destroy_shader_module(module, None) };
                        return None;
                    }
                };
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let cp_info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(pipeline_layout);
            let pipeline = match unsafe {
                dev.device
                    .create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None)
            } {
                Ok(mut list) => list.pop(),
                Err(_) => None,
            };
            unsafe { dev.device.destroy_shader_module(module, None) };
            let Some(pipeline) = pipeline else {
                unsafe { dev.device.destroy_pipeline_layout(pipeline_layout, None) };
                return None;
            };
            tracing::info!(
                spv_bytes = VK_GPU_DETILE_SPV.len(),
                min_dim = MIN_GPU_DETILE_DIM,
                "[victory-vulkan] initialized zero-copy GPU texture detiler (VICTORY_VK_GPU_DETILE=1)"
            );
            Some(Self {
                dev,
                pipeline_layout,
                pipeline,
                patterns: Mutex::new(patterns),
                scratch: Mutex::new(DetileScratchPool::new()),
            })
        }

        pub fn intern_pattern(&self, pat: &[[u16; 3]; 16]) -> Option<u64> {
            let packed = pack_pattern(pat);
            self.patterns.lock().ok()?.intern(packed)
        }

        pub fn alloc_scratch(
            &self,
            bytes: usize,
            done_seq: u64,
        ) -> Option<(Arc<DetileScratchChunk>, u64, u64)> {
            self.scratch
                .lock()
                .ok()?
                .reserve(&self.dev, bytes, done_seq)
        }

        pub fn track_submitted(&self, seq: u64, chunks: Vec<Arc<DetileScratchChunk>>) {
            if chunks.is_empty() {
                return;
            }
            if let Ok(mut pool) = self.scratch.lock() {
                pool.track_submitted(seq, chunks);
            }
        }

        /// Records compute detile dispatches for all `subs` into `cmd` and emits a single
        /// `COMPUTE_SHADER (SHADER_WRITE) -> TRANSFER (TRANSFER_READ)` barrier afterwards.
        pub fn record_dispatches(
            &self,
            cmd: vk::CommandBuffer,
            subs: &[&PreparedDetileSubresource],
            used_chunks: &mut Vec<Arc<DetileScratchChunk>>,
            tex_count: u64,
        ) {
            if subs.is_empty() {
                return;
            }
            unsafe {
                self.dev.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline,
                );
            }
            let mut total_bytes = 0u64;
            for sub in subs {
                unsafe {
                    self.dev.device.cmd_push_constants(
                        cmd,
                        self.pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        sub.pc.as_bytes(),
                    );
                    self.dev.device.cmd_dispatch(
                        cmd,
                        sub.groups[0],
                        sub.groups[1],
                        sub.groups[2],
                    );
                }
                if !used_chunks.iter().any(|c| c.buffer == sub.scratch.buffer) {
                    used_chunks.push(Arc::clone(&sub.scratch));
                }
                total_bytes += sub.dst_bytes as u64;
            }
            let bar = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            let dep = vk::DependencyInfo::default().memory_barriers(&bar);
            unsafe { self.dev.device.cmd_pipeline_barrier2(cmd, &dep) };

            DETILE_TEX_COUNT.fetch_add(tex_count, Ordering::Relaxed);
            DETILE_DISPATCH_COUNT.fetch_add(subs.len() as u64, Ordering::Relaxed);
            DETILE_BYTES.fetch_add(total_bytes, Ordering::Relaxed);
        }
    }
}

#[cfg(all(windows, feature = "vulkan"))]
pub use vk_impl::{DetileScratchChunk, PreparedDetileSubresource, VkGpuDetiler};

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests (Bit-Exact Address & Detile Equivalence vs victory-formats)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use victory_formats::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle};

    use super::*;

    fn desc_2d(
        width: u32,
        height: u32,
        depth: u32,
        mips: u32,
        element_bytes: u32,
        block: u32,
        swizzle: Swizzle,
    ) -> Desc {
        Desc {
            dimension: Dimension::Tex2d,
            width,
            height,
            depth,
            mips,
            element_bytes,
            block,
            samples: 1,
            swizzle,
        }
    }

    #[test]
    fn embedded_spirv_has_valid_magic_and_word_alignment() {
        let words = spv_bytes_to_words(VK_GPU_DETILE_SPV);
        assert!(words.len() >= 16);
        assert_eq!(words[0], 0x0723_0203, "SPIR-V magic number mismatch");
        assert_eq!(std::mem::size_of::<GpuDetilePushConstants>(), 96);
    }

    #[test]
    fn eligibility_gates_large_2d_and_rejects_small_3d_msaa() {
        let mut ok = Layout::new(&desc_2d(256, 256, 1, 9, 16, 4, Swizzle::SW_64KB_R_X)).unwrap();
        ok.configure_xor(PipeConfig::Pipes32Packers8);
        assert!(is_eligible_layout(&ok));

        // Too small (< 64x64) -> falls back to CPU LUT
        let mut small = Layout::new(&desc_2d(32, 64, 1, 1, 4, 1, Swizzle::SW_64KB_R_X)).unwrap();
        small.configure_xor(PipeConfig::Pipes32Packers8);
        assert!(!is_eligible_layout(&small));

        // 3D texture -> falls back to CPU LUT
        let tex3d = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            width: 64,
            height: 64,
            depth: 16,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap();
        assert!(!is_eligible_layout(&tex3d));

        // Unconfigured XOR mode -> not addressable -> falls back to CPU LUT
        let unconf = Layout::new(&desc_2d(128, 128, 1, 1, 8, 4, Swizzle::SW_64KB_R_X)).unwrap();
        assert!(!is_eligible_layout(&unconf));
    }

    #[test]
    fn bit_exact_address_equivalence_all_swizzles_and_bpps_including_sw_64kb_r_x() {
        // Exhaustively verify EVERY element across ALL 5 BPP sizes (1, 2, 4, 8, 16),
        // BOTH consoles (Series S 8p/4pkr and Series X 32p/8pkr), ALL Xbox Scarlett 2D
        // swizzle modes including `SW_64KB_R_X`, standard mips, mip tails, non-POT sizes,
        // and 2D array slices against `victory_formats::texture::Layout::offset`!
        let swizzles = [
            Swizzle::SW_64KB_R_X,
            Swizzle::SW_64KB_S_X,
            Swizzle::SW_64KB_D_X,
            Swizzle::SW_64KB_Z_X,
            Swizzle::SW_64KB_S_T,
            Swizzle::SW_64KB_D_T,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_4KB_S_X,
            Swizzle::SW_4KB_D_X,
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::LINEAR,
        ];
        let formats = [
            (1u32, 1u32),  // R8_UNORM (1 BPP)
            (2, 1),        // R16_FLOAT / R8G8_UNORM (2 BPP)
            (4, 1),        // RGBA8_UNORM / R32_FLOAT (4 BPP)
            (8, 4),        // BC1 / BC4 (8 B/block)
            (8, 1),        // RGBA16F (8 BPP)
            (16, 4),       // BC2 / BC3 / BC5 / BC6H / BC7 (16 B/block)
            (16, 1),       // RGBA32F (16 BPP)
        ];
        let pipes = [PipeConfig::Pipes8Packers4, PipeConfig::Pipes32Packers8];

        for &sw in &swizzles {
            for &(elem_bytes, block) in &formats {
                for &pipe in &pipes {
                    if !sw.xor() && pipe != PipeConfig::Pipes32Packers8 {
                        continue;
                    }
                    // Non-power-of-two + full mip chain (covers macro-tiles + mip tail) + 2 array slices
                    let d = desc_2d(192, 132, 2, 7, elem_bytes, block, sw);
                    let mut layout = Layout::new(&d).unwrap();
                    layout.configure_xor(pipe);
                    assert!(is_eligible_layout(&layout), "expected eligible: {sw:?} {elem_bytes}B");

                    let packed = layout
                        .gpu_detile_pattern()
                        .map(|p| pack_pattern(&p))
                        .unwrap_or([[0; 2]; 16]);
                    let pat_bda = if sw == Swizzle::LINEAR { 0 } else { 0x2000_0000 };

                    for slice in 0..layout.slices {
                        for mip in 0..layout.mips.len() as u32 {
                            let m = &layout.mips[mip as usize];
                            let pitch = linear_row_pitch(m.width, elem_bytes).unwrap();
                            let (pc, _groups) = build_subresource_dispatch(
                                &layout,
                                mip,
                                slice,
                                0x1000_0000,
                                layout.size as u32,
                                0x3000_0000,
                                pat_bda,
                                pitch,
                            )
                            .expect("dispatch params");

                            for y in 0..m.height {
                                for x in 0..m.width {
                                    let expected = layout.offset(mip, x, y, slice).unwrap();
                                    let got = sim_shader_byte_offset(&pc, &packed, x, y);
                                    assert_eq!(
                                        got, expected,
                                        "address mismatch for {sw:?} pipe={pipe:?} bpp={elem_bytes} block={block} slice={slice} mip={mip} ({x},{y})"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn full_buffer_detile_matches_victory_formats_byte_for_byte() {
        // Verify full shader execution (including sub-32-bit 1B/2B packing and multi-word
        // 8B/16B reads) matches `Layout::detile` byte-for-byte on BC1, BC7, RGBA8, R16, R8
        // in `SW_64KB_R_X` (both Series S and Series X) and `SW_64KB_S`!
        let cases = [
            (Swizzle::SW_64KB_R_X, PipeConfig::Pipes32Packers8, 128, 128, 2, 5, 16, 4), // BC7
            (Swizzle::SW_64KB_R_X, PipeConfig::Pipes8Packers4, 128, 96, 1, 4, 8, 4),   // BC1
            (Swizzle::SW_64KB_R_X, PipeConfig::Pipes32Packers8, 96, 80, 2, 5, 4, 1),   // RGBA8
            (Swizzle::SW_64KB_R_X, PipeConfig::Pipes32Packers8, 70, 66, 1, 4, 2, 1),   // R16 (odd row!)
            (Swizzle::SW_64KB_R_X, PipeConfig::Pipes8Packers4, 73, 65, 1, 4, 1, 1),    // R8 (odd row!)
            (Swizzle::SW_64KB_S, PipeConfig::Pipes32Packers8, 128, 128, 1, 6, 16, 4),  // BC7 _S
            (Swizzle::SW_64KB_D, PipeConfig::Pipes32Packers8, 96, 64, 1, 4, 8, 1),     // RGBA16F _D
            (Swizzle::LINEAR, PipeConfig::Pipes32Packers8, 77, 65, 1, 3, 1, 1),        // LINEAR R8
        ];
        for (sw, pipe, w, h, layers, mips, elem_bytes, block) in cases {
            let mut layout = Layout::new(&desc_2d(w, h, layers, mips, elem_bytes, block, sw)).unwrap();
            layout.configure_xor(pipe);
            let packed = layout
                .gpu_detile_pattern()
                .map(|p| pack_pattern(&p))
                .unwrap_or([[0; 2]; 16]);
            let pat_bda = if sw == Swizzle::LINEAR { 0 } else { 0x2000_0000 };

            // Deterministic pseudo-random tiled memory buffer
            let mut tiled = vec![0u8; layout.size as usize];
            for (i, b) in tiled.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(2654435761) >> 16) ^ i) as u8;
            }

            for slice in 0..layout.slices {
                for mip in 0..layout.mips.len() as u32 {
                    let m = &layout.mips[mip as usize];
                    let pitch = linear_row_pitch(m.width, elem_bytes).unwrap() as usize;
                    let total = pitch * m.height as usize;

                    let mut ref_lin = vec![0u8; total];
                    layout
                        .detile(&tiled, mip, slice, &mut ref_lin, pitch, total)
                        .unwrap();

                    let (pc, _) = build_subresource_dispatch(
                        &layout,
                        mip,
                        slice,
                        0x1000_0000,
                        tiled.len() as u32,
                        0x3000_0000,
                        pat_bda,
                        pitch as u32,
                    )
                    .unwrap();
                    let mut gpu_lin = vec![0u8; total];
                    sim_shader_detile(&pc, &packed, &tiled, &mut gpu_lin);

                    // Compare every active byte of every row
                    let row_bytes = (m.width * elem_bytes) as usize;
                    for y in 0..m.height as usize {
                        let lo = y * pitch;
                        let hi = lo + row_bytes;
                        assert_eq!(
                            &gpu_lin[lo..hi],
                            &ref_lin[lo..hi],
                            "detile byte mismatch for {sw:?} pipe={pipe:?} {w}x{h} bpp={elem_bytes} slice={slice} mip={mip} row={y}"
                        );
                    }
                }
            }
        }
    }
}
