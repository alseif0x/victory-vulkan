//! Native Vulkan 1.3/1.4 backend bridge (`VICTORY_BACKEND=d3d12|shadow|vulkan`).
//!
//! - `d3d12` (default): inactive, zero Vulkan objects created.
//! - `shadow`: initializes `victory_vulkan::VulkanBackend`, `DescriptorBufferHeap`
//!   (Set 0 `MUTABLE_EXT` + Set 1 `SAMPLER`), and `PipelineCache` alongside host D3D12
//!   to validate 100% of live shaders (`dxil-spirv` -> `VkShaderModule`), full
//!   `victory-shader`-ABI Compute/Mesh/Graphics `VkPipeline` compilation on the GPU
//!   driver, zero-copy `VK_EXT_external_memory_host` guest memory imports, and
//!   `VK_EXT_descriptor_buffer` writes against real 3D runtime traffic.
//! - `vulkan`: native Vulkan backend mode (incremental M4+ cutover).

#[cfg(feature = "vulkan")]
mod imp {
    use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
    use std::ffi::c_void;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
    use std::sync::mpsc::{SyncSender, sync_channel};
    use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
    use std::time::Instant;

    use victory_shader::emit::{HostShader, RayTracing, StaticSampler};
    use victory_vulkan::{
        ColorAttachment, CommandRecorder, CommandRing, ComputePipelineCreate, DepthAttachment,
        DepthPlaneBlitter, DescriptorBufferHeap, DxilConverter, GeometryStage, GpuBackend,
        GraphicsPipelineCreate, GraphicsPipelineState, HostImportRegion, IndirectClamper,
        IndirectKind, IndirectLightFilter, PipelineCache, PlaneCompositor, ResourceClass,
        SparseMemoryPool, SparseVramBuffer, StageIoLinkage, StageIoSlot, StaticSamplerDesc,
        TextureDesc, TextureKind, VictoryAbiSpec, VictoryRootDescriptor, VulkanBackend,
        VulkanPipeline, VulkanSwapchain, VulkanTexture, dxgi_to_vk_format, has_stencil_aspect,
        is_depth_format, rewrite_ssbo_descriptor_indices, shader::create_shader_module, vk,
    };
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;

    use crate::descriptor::View;
    use crate::pipeline::host::GraphicsState;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Mode {
        D3d12,
        Shadow,
        Vulkan,
    }

    pub(crate) fn mode() -> Mode {
        static MODE: OnceLock<Mode> = OnceLock::new();
        *MODE.get_or_init(|| match std::env::var("VICTORY_BACKEND") {
            Ok(v) if v.eq_ignore_ascii_case("shadow") => Mode::Shadow,
            Ok(v) if v.eq_ignore_ascii_case("vulkan") => Mode::Vulkan,
            _ => Mode::D3d12,
        })
    }

    struct PsoSlowGuard(Arc<AtomicUsize>);

    impl Drop for PsoSlowGuard {
        fn drop(&mut self) {
            let prev = self.0.fetch_sub(1, Ordering::AcqRel);
            if prev == 1 {
                notify_pipeline_cache_save(false);
            }
        }
    }

    #[derive(Default)]
    struct CacheSaveReq {
        wake: bool,
        force_now: bool,
    }

    enum PsoJob {
        Compute {
            pso_id: usize,
            key: String,
            dxil: Vec<u8>,
            spec: VictoryAbiSpec,
            samplers: Vec<StaticSamplerDesc>,
            uses_rt: bool,
            slow_guard: Option<PsoSlowGuard>,
        },
        Graphics {
            pso_id: usize,
            key: String,
            is_mesh: bool,
            first_dxil: Vec<u8>,
            first_spec: VictoryAbiSpec,
            gs_dxil: Option<Vec<u8>>,
            ps: Option<(Vec<u8>, VictoryAbiSpec)>,
            samplers: Vec<StaticSamplerDesc>,
            vertex_inputs: Vec<(String, u32)>,
            state: GraphicsPipelineState,
            uses_rt: bool,
        },
    }

    #[derive(Debug, Clone, Copy)]
    struct RawTexMeta {
        dimension: u32,
        width: u32,
        height: u32,
        depth_or_array: u32,
        mip_levels: u32,
        dxgi_format: u32,
        sample_count: u32,
        flags: u32,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    struct ViewKey {
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: u32,
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
        swizzle: u32,
    }

    struct AltViews {
        dev: Arc<victory_vulkan::VulkanDevice>,
        views: Mutex<HashMap<ViewKey, vk::ImageView>>,
        default_srv_desc: OnceLock<[u8; 64]>,
        desc_cache: RwLock<HashMap<(u64, i32, bool), [u8; 64]>>,
    }

    impl Drop for AltViews {
        fn drop(&mut self) {
            if let Ok(mut map) = self.views.lock() {
                for (_, view) in map.drain() {
                    unsafe { self.dev.device.destroy_image_view(view, None) };
                }
            }
        }
    }

    struct MirroredTex {
        tex: Arc<VulkanTexture>,
        alt_views: Arc<AltViews>,
        min_uploaded_mip: Arc<AtomicU32>,
        last_used_frame: Arc<AtomicU64>,
        evicted: Arc<AtomicBool>,
        bytes: u64,
        base_mip: u32,
        full_mip_levels: u32,
        is_gpu_target: bool,
        is_a8_unorm: bool,
        can_sample: bool,
        can_storage: bool,
        can_rt: bool,
        can_ds: bool,
        has_stencil: bool,
        mutable_format: bool,
    }

    #[derive(Default)]
    struct TexSlotIndex {
        slot_to_tex: HashMap<u32, (usize, Option<[u32; 10]>)>,
        tex_to_slots: HashMap<usize, Vec<u32>>,
    }

    impl TexSlotIndex {
        fn link(
            &mut self,
            slot: u32,
            res_id: usize,
            desc: Option<[u32; 10]>,
            bits: &[AtomicU64],
        ) {
            if let Some((old_res, _)) = self.slot_to_tex.insert(slot, (res_id, desc)) {
                if old_res != res_id {
                    if let Some(v) = self.tex_to_slots.get_mut(&old_res) {
                        if let Some(pos) = v.iter().position(|&s| s == slot) {
                            v.swap_remove(pos);
                        }
                        if v.is_empty() {
                            self.tex_to_slots.remove(&old_res);
                        }
                    }
                    let entry = self.tex_to_slots.entry(res_id).or_default();
                    if !entry.contains(&slot) {
                        entry.push(slot);
                    }
                }
            } else {
                let entry = self.tex_to_slots.entry(res_id).or_default();
                if !entry.contains(&slot) {
                    entry.push(slot);
                }
            }
            let idx = (slot as usize) >> 6;
            if let Some(w) = bits.get(idx) {
                w.fetch_or(1u64 << (slot & 63), Ordering::Release);
            }
        }

        fn unlink(&mut self, slot: u32, bits: &[AtomicU64]) {
            if let Some((old_res, _)) = self.slot_to_tex.remove(&slot)
                && let Some(v) = self.tex_to_slots.get_mut(&old_res)
            {
                if let Some(pos) = v.iter().position(|&s| s == slot) {
                    v.swap_remove(pos);
                }
                if v.is_empty() {
                    self.tex_to_slots.remove(&old_res);
                }
            }
            let idx = (slot as usize) >> 6;
            if let Some(w) = bits.get(idx) {
                w.fetch_and(!(1u64 << (slot & 63)), Ordering::Release);
            }
        }

        fn take_tex_slots(&mut self, res_id: usize, bits: &[AtomicU64]) -> Vec<u32> {
            let Some(slots) = self.tex_to_slots.remove(&res_id) else {
                return Vec::new();
            };
            for &slot in &slots {
                self.slot_to_tex.remove(&slot);
                let idx = (slot as usize) >> 6;
                if let Some(w) = bits.get(idx) {
                    w.fetch_and(!(1u64 << (slot & 63)), Ordering::Release);
                }
            }
            slots
        }
    }

    struct CachedPipeline {
        pso: Arc<VulkanPipeline>,
        key: String,
        color_formats: Vec<vk::Format>,
        depth_format: vk::Format,
        depth_write: bool,
        stencil_write: bool,
        topology_class: u8, // 1=point, 2=line, 3=triangle
        vertex_binding_slots: Vec<u32>,
        root_desc_count: usize,
        has_root_uav: bool,
        has_ray_queries: bool,
        uses_raw_memory: bool,
        uses_rt_table: bool,
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) enum VkDrawKind {
        Instanced {
            vertices: u32,
            instances: u32,
            first_vertex: u32,
            first_instance: u32,
        },
        Indexed {
            indices: u32,
            instances: u32,
            first_index: u32,
            vertex_offset: i32,
            first_instance: u32,
        },
        Mesh {
            groups: [u32; 3],
        },
        Indirect {
            args_va: u64,
            stride: u32,
            max_count: u32,
            count_va: Option<u64>,
        },
        IndexedIndirect {
            args_va: u64,
            stride: u32,
            max_count: u32,
            count_va: Option<u64>,
        },
        MeshIndirect {
            args_va: u64,
            stride: u32,
            max_count: u32,
            count_va: Option<u64>,
        },
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) enum VkRootSource {
        GuestVa(u64),
        GuestUav(u64),
        StridesTable,
        ViewAddressesTable,
        MemoryDirectory,
        RtTable,
        RtCounts,
        MemoryFaults,
        CodeTable(u64),
        ScratchNull,
    }

    /// Fixed non-colliding Set 0 descriptor slots for native Vulkan HW RT & zero-copy `SLOT_MEMORY`:
    /// - `VK_RT_VIEWS_BASE + 0..16`: 16 TLAS `ACCELERATION_STRUCTURE_KHR` descriptors (no twin).
    /// - `VK_RT_VIEWS_BASE + 16`: `RT_LEAF_VIEW` (64-67 MiB leaves+seal+places raw buffer + twin).
    /// - `VK_MEMORY_VIEWS_BASE + 0`: null/zero sentinel raw buffer (+ twin).
    /// - `VK_MEMORY_VIEWS_BASE + 1..=4095`: zero-copy `HostImportRegion` & `mapped_slabs` views (+ twins).
    /// All stay strictly below `VK_RAW_TWIN_BASE = 1_048_576`.
    pub(crate) const VK_RT_VIEWS_BASE: u32 = 1_000_000;
    pub(crate) const VK_MEMORY_VIEWS_BASE: u32 = 1_000_032;
    const VK_MEMORY_COPIES_MAX: u32 = 4095;

    /// Zero-copy Vulkan buffer slice backing a contiguous guest memory range (for RT builds/helpers).
    #[derive(Clone, Debug)]
    pub(crate) struct VkCopyRef {
        pub(crate) id: u64,
        pub(crate) base_bda: u64,
        pub(crate) buf_len: u64,
        pub(crate) guest_base: u64,
        pub(crate) base_off: u64,
        pub(crate) slice_len: u64,
    }

    impl VkCopyRef {
        #[inline]
        pub(crate) fn bda_of(&self, guest_va: u64) -> Option<u64> {
            let rel = guest_va.checked_sub(self.guest_base)?;
            if rel >= self.slice_len {
                return None;
            }
            Some(self.base_bda + self.base_off + rel)
        }

        #[inline]
        pub(crate) fn offset_of(&self, guest_va: u64) -> Option<u64> {
            let rel = guest_va.checked_sub(self.guest_base)?;
            if rel >= self.slice_len {
                return None;
            }
            Some(self.base_off + rel)
        }

        #[inline]
        pub(crate) fn left(&self, guest_va: u64) -> u64 {
            let end = self.guest_base.saturating_add(self.slice_len);
            end.saturating_sub(guest_va)
        }
    }

    /// Pure-leaf bookkeeper assigning `copy_id`s (`1..=4095`) in `aux_memory_dir`
    /// and Set 0 `desc_heap[VK_MEMORY_VIEWS_BASE + copy_id]` (+ raw twin).
    struct VkMemDir {
        slab_copy_ids: Vec<u32>,
        region_copy_ids: HashMap<usize, u32>,
        copy_info: Vec<Option<(u64, u64)>>,
        next_copy_id: u32,
        free_copy_ids: VecDeque<(u64, u32)>,
    }

    impl Default for VkMemDir {
        fn default() -> Self {
            Self {
                slab_copy_ids: Vec::new(),
                region_copy_ids: HashMap::new(),
                copy_info: vec![None; (VK_MEMORY_COPIES_MAX as usize) + 1],
                next_copy_id: 1,
                free_copy_ids: VecDeque::new(),
            }
        }
    }

    pub(crate) struct VkDrawRecord<'a> {
        pub(crate) pso_id: usize,
        pub(crate) pso_key: &'a str,
        pub(crate) is_mesh: bool,
        pub(crate) topology: u32,
        pub(crate) targets: &'a [usize],
        pub(crate) target_subs: &'a [(u32, u32)],
        pub(crate) depth: usize,
        pub(crate) depth_sub: (u32, u32),
        pub(crate) viewport: Option<[f32; 6]>,
        pub(crate) scissor: Option<[i32; 4]>,
        pub(crate) blend: Option<[f32; 4]>,
        pub(crate) stencil: Option<u32>,
        pub(crate) depth_bounds: Option<[f32; 2]>,
        pub(crate) root_sources: &'a [VkRootSource],
        pub(crate) user_data: &'a [u32],
        pub(crate) uav_textures: &'a [usize],
        pub(crate) shader_writes: bool,
        pub(crate) vertex_vas: &'a [(u32, u64, u32, u32)],
        pub(crate) index_va: Option<(u64, u32, bool)>,
        pub(crate) kind: VkDrawKind,
    }

    #[derive(Clone, Copy, Default)]
    struct ArenaSpan {
        start: u32,
        len: u16,
    }

    impl ArenaSpan {
        #[inline]
        fn slice<'a, T>(&self, buf: &'a [T]) -> &'a [T] {
            let s = self.start as usize;
            let e = s + self.len as usize;
            buf.get(s..e).unwrap_or(&[])
        }

        #[inline]
        fn str<'a>(&self, buf: &'a str) -> &'a str {
            let s = self.start as usize;
            let e = s + self.len as usize;
            buf.get(s..e).unwrap_or("")
        }

        #[inline]
        fn is_empty(&self) -> bool {
            self.len == 0
        }
    }

    #[derive(Default)]
    struct VkCmdArena {
        targets: Vec<(usize, (u32, u32))>,
        root_sources: Vec<VkRootSource>,
        user_data: Vec<u32>,
        uav_textures: Vec<usize>,
        vertex_vas: Vec<(u32, u64, u32, u32)>,
        pso_keys: String,
    }

    impl VkCmdArena {
        fn clear(&mut self) {
            self.targets.clear();
            self.root_sources.clear();
            self.user_data.clear();
            self.uav_textures.clear();
            self.vertex_vas.clear();
            self.pso_keys.clear();
        }

        fn push_slice<T: Copy>(dst: &mut Vec<T>, src: &[T]) -> ArenaSpan {
            if src.is_empty() {
                return ArenaSpan::default();
            }
            let start = dst.len();
            let count = src.len().min(u16::MAX as usize);
            let Ok(start_u32) = u32::try_from(start) else {
                return ArenaSpan::default();
            };
            dst.extend_from_slice(&src[..count]);
            ArenaSpan {
                start: start_u32,
                len: count as u16,
            }
        }

        fn push_targets(&mut self, targets: &[usize], target_subs: &[(u32, u32)]) -> ArenaSpan {
            if targets.is_empty() {
                return ArenaSpan::default();
            }
            let start = self.targets.len();
            let count = targets.len().min(u16::MAX as usize);
            let Ok(start_u32) = u32::try_from(start) else {
                return ArenaSpan::default();
            };
            for (i, &tid) in targets[..count].iter().enumerate() {
                let sub = target_subs.get(i).copied().unwrap_or((0, 0));
                self.targets.push((tid, sub));
            }
            ArenaSpan {
                start: start_u32,
                len: count as u16,
            }
        }

        fn push_str(&mut self, s: &str, keep_str: bool) -> ArenaSpan {
            if !keep_str || s.is_empty() {
                return ArenaSpan::default();
            }
            let start = self.pso_keys.len();
            let len = s.len().min(u16::MAX as usize);
            let Ok(start_u32) = u32::try_from(start) else {
                return ArenaSpan::default();
            };
            let mut end = len;
            while !s.is_char_boundary(end) {
                end -= 1;
            }
            self.pso_keys.push_str(&s[..end]);
            ArenaSpan {
                start: start_u32,
                len: end as u16,
            }
        }
    }

    #[derive(Default)]
    struct VkCmdList {
        cmds: Vec<VkCmd>,
        arena: VkCmdArena,
    }

    impl VkCmdList {
        fn clear(&mut self) {
            self.cmds.clear();
            self.arena.clear();
        }
    }

    #[derive(Default)]
    struct CmdListPool {
        active: HashMap<usize, VkCmdList>,
        free: Vec<VkCmdList>,
    }

    impl CmdListPool {
        fn entry_mut(&mut self, list_id: usize) -> &mut VkCmdList {
            let free = &mut self.free;
            self.active.entry(list_id).or_insert_with(|| {
                free.pop().unwrap_or_else(|| VkCmdList {
                    cmds: Vec::with_capacity(256),
                    arena: VkCmdArena::default(),
                })
            })
        }

        fn take(&mut self, list_id: usize) -> Option<VkCmdList> {
            self.active.remove(&list_id)
        }

        fn reset_list(&mut self, list_id: usize) {
            if let Some(list) = self.active.remove(&list_id) {
                self.recycle(list);
            }
        }

        fn recycle(&mut self, mut list: VkCmdList) {
            list.clear();
            if self.free.len() < 16
                && list.cmds.capacity() <= 32_768
                && list.arena.root_sources.capacity() <= 131_072
            {
                self.free.push(list);
            }
        }
    }

    struct VkDrawCmd {
        pso_id: usize,
        pso_key: ArenaSpan,
        is_mesh: bool,
        topology: u32,
        targets: ArenaSpan,
        depth: usize,
        depth_sub: (u32, u32),
        viewport: Option<[f32; 6]>,
        scissor: Option<[i32; 4]>,
        blend: Option<[f32; 4]>,
        stencil: Option<u32>,
        depth_bounds: Option<[f32; 2]>,
        root_sources: ArenaSpan,
        user_data: ArenaSpan,
        uav_textures: ArenaSpan,
        shader_writes: bool,
        vertex_vas: ArenaSpan,
        index_va: Option<(u64, u32, bool)>,
        kind: VkDrawKind,
    }

    enum VkCmd {
        ClearColor {
            res_id: usize,
            sub: (u32, u32),
            color: [f32; 4],
            rects: Vec<[i32; 4]>,
        },
        ClearUavUint {
            res_id: usize,
            desc: Option<[u32; 10]>,
            values: [u32; 4],
        },
        ClearUavFloat {
            res_id: usize,
            desc: Option<[u32; 10]>,
            values: [f32; 4],
        },
        ClearDepth {
            res_id: usize,
            sub: (u32, u32),
            depth: f32,
            stencil: u32,
            clear_depth: bool,
            clear_stencil: bool,
            rects: Vec<[i32; 4]>,
        },
        ClearTextureZeros {
            res_id: usize,
        },
        CopyResource {
            src_res: usize,
            dst_res: usize,
        },
        CopyTextureRegion {
            src_res: usize,
            src_sub: u32,
            src_box: Option<[u32; 6]>,
            dst_res: usize,
            dst_sub: u32,
            dst_xyz: [u32; 3],
        },
        CopyBufferToTexture {
            src_va: u64,
            src_bytes: u64,
            width: u32,
            height: u32,
            depth: u32,
            row_pitch: u32,
            src_box: Option<[u32; 6]>,
            dst_res: usize,
            dst_sub: u32,
            dst_xyz: [u32; 3],
        },
        ReadBackTexture {
            src_res: usize,
            src_sub: u32,
            src_box: Option<[u32; 6]>,
            dst_va: usize,
            row_bytes: usize,
            rows: usize,
            dst_pitch: usize,
        },
        CopyBuffer {
            src_va: u64,
            dst_va: u64,
            size: u64,
        },
        Dispatch {
            pso_id: usize,
            pso_key: ArenaSpan,
            root_sources: ArenaSpan,
            user_data: ArenaSpan,
            uav_textures: ArenaSpan,
            has_buf_uav: bool,
            shader_stores: bool,
            groups: [u32; 3],
        },
        DispatchIndirect {
            pso_id: usize,
            pso_key: ArenaSpan,
            root_sources: ArenaSpan,
            user_data: ArenaSpan,
            uav_textures: ArenaSpan,
            has_buf_uav: bool,
            shader_stores: bool,
            args_va: u64,
        },
        Draw(VkDrawCmd),
        AmbientRadiance {
            rad_res: usize,
        },
        AmbientResolve {
            light_res: usize,
            depth_res: usize,
            level: f32,
            most: f32,
            strength: f32,
            radius: f32,
        },
        AmbientAir {
            air_res: usize,
            air_mult: f32,
        },
        AmbientSpecular {
            refl_res: usize,
            depth_res: usize,
            level: f32,
            sky_keep: f32,
        },
        RtBatch(Box<crate::vk_rt::VkRtBatchCmd>),
        RtCopyAs {
            src_as: Arc<victory_vulkan::PooledAccelerationStructure>,
            dst_as: Arc<victory_vulkan::PooledAccelerationStructure>,
            mode: vk::CopyAccelerationStructureModeKHR,
        },
        RtLeaves(Box<crate::vk_rt::VkRtLeavesCmd>),
        RtSeal(Box<crate::vk_rt::VkRtSealCmd>),
        Barrier,
    }

    const TEX_STAGE_CHUNK: usize = 32 << 20;
    const TEX_STAGE_MAX_CHUNKS: usize = 8;
    const TEX_STAGE_MAX_SINGLE: usize = 128 << 20;

    struct TexStagingChunk {
        dev: Arc<victory_vulkan::VulkanDevice>,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        mapped: *mut u8,
        capacity: usize,
        pool_counter: Option<Arc<AtomicUsize>>,
    }
    // SAFETY: persistently mapped HOST_VISIBLE | HOST_COHERENT | TRANSFER_SRC buffer;
    // disjoint bump-allocated subranges are filled lock-free by workers before being
    // pushed to `pending_uploads`, and chunks are recycled only after GPU completion
    // when `Arc::strong_count == 1`.
    unsafe impl Send for TexStagingChunk {}
    unsafe impl Sync for TexStagingChunk {}
    impl Drop for TexStagingChunk {
        fn drop(&mut self) {
            unsafe {
                if !self.mapped.is_null() {
                    self.dev.device.unmap_memory(self.memory);
                }
                self.dev.device.destroy_buffer(self.buffer, None);
                self.dev.device.free_memory(self.memory, None);
            }
            if let Some(counter) = &self.pool_counter {
                counter.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }

    struct TexStagingPool {
        active: Option<Arc<TexStagingChunk>>,
        cursor: usize,
        free: Vec<Arc<TexStagingChunk>>,
        in_flight: Vec<(u64, Arc<TexStagingChunk>)>,
        pending_uploads: Vec<PendingTexUpload>,
        allocated_chunks: Arc<AtomicUsize>,
    }

    impl TexStagingPool {
        fn new() -> Self {
            Self {
                active: None,
                cursor: 0,
                free: Vec::with_capacity(TEX_STAGE_MAX_CHUNKS),
                in_flight: Vec::with_capacity(16),
                pending_uploads: Vec::with_capacity(64),
                allocated_chunks: Arc::new(AtomicUsize::new(0)),
            }
        }
    }

    struct PendingTexUpload {
        res_id: usize,
        tex: Arc<VulkanTexture>,
        chunk: Arc<TexStagingChunk>,
        buffer_offset: u64,
        full_mip: u32,
        row_texels: u32,
        img_height: u32,
        mip_level: u32,
        array_layer: u32,
        copy_w: u32,
        copy_h: u32,
        copy_d: u32,
    }

    struct StagingBuffer {
        buffer: vk::Buffer,
        _memory: vk::DeviceMemory,
        mapped: *mut u8,
        capacity: usize,
    }
    // SAFETY: protected by `BridgeState::cmd_ring` mutex; readback ring slots are disjoint
    // and synchronized by `VK_KHR_timeline_semaphore`.
    unsafe impl Send for StagingBuffer {}
    unsafe impl Sync for StagingBuffer {}

    enum ReadbackStorage {
        Ring(Arc<StagingBuffer>),
        OneShot(Arc<MappedBdaBuffer>),
    }

    impl ReadbackStorage {
        #[inline]
        fn mapped(&self) -> *mut u8 {
            match self {
                Self::Ring(b) => b.mapped,
                Self::OneShot(b) => b.mapped,
            }
        }

        #[inline]
        fn capacity(&self) -> usize {
            match self {
                Self::Ring(b) => b.capacity,
                Self::OneShot(b) => b.capacity,
            }
        }
    }

    enum VkCompletionAction {
        ReadBack {
            rb: ReadbackStorage,
            rb_off: usize,
            dst_va: usize,
            row_bytes: usize,
            rows: usize,
            dst_pitch: usize,
        },
        MemoryWrite {
            at: usize,
            what: crate::queue::Written,
            bytes: usize,
        },
        FenceSignal {
            fence: crate::fence::FenceRef,
            value: u64,
        },
        SubmissionFinished(u64),
        Callback(Box<dyn FnOnce() + Send>),
    }

    struct PendingVkCompletion {
        seq: u64,
        action: VkCompletionAction,
    }

    struct CompletionQueueState {
        queue: VecDeque<PendingVkCompletion>,
        executing: bool,
    }

    struct CompletionHub {
        dev: Arc<victory_vulkan::VulkanDevice>,
        timeline: vk::Semaphore,
        state: Mutex<CompletionQueueState>,
        wake: Condvar,
        drained: Condvar,
        completed_seq: AtomicU64,
        async_rb_count: AtomicU64,
        async_fence_count: AtomicU64,
    }

    impl CompletionHub {
        fn new(dev: Arc<victory_vulkan::VulkanDevice>, timeline: vk::Semaphore) -> Self {
            Self {
                dev,
                timeline,
                state: Mutex::new(CompletionQueueState {
                    queue: VecDeque::with_capacity(256),
                    executing: false,
                }),
                wake: Condvar::new(),
                drained: Condvar::new(),
                completed_seq: AtomicU64::new(0),
                async_rb_count: AtomicU64::new(0),
                async_fence_count: AtomicU64::new(0),
            }
        }

        #[inline]
        fn semaphore_value(&self) -> u64 {
            // SAFETY: `self.timeline` lives for the entire `BRIDGE` lifetime.
            unsafe {
                self.dev
                    .device
                    .get_semaphore_counter_value(self.timeline)
                    .unwrap_or(0)
            }
        }

        fn wait_semaphore(&self, target: u64) {
            if target == 0 || self.semaphore_value() >= target {
                return;
            }
            let sems = [self.timeline];
            let vals = [target];
            let wait_info = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&vals);
            // SAFETY: valid device and live timeline semaphore handle.
            let _ = unsafe { self.dev.device.wait_semaphores(&wait_info, 20_000_000_000) };
        }

        fn start_worker(hub: &Arc<Self>) {
            let worker_hub = Arc::clone(hub);
            let _ = std::thread::Builder::new()
                .name("vk-complete".into())
                .spawn(move || {
                    let mut ready: Vec<PendingVkCompletion> = Vec::with_capacity(64);
                    loop {
                        let target_seq = {
                            let mut st = worker_hub.state.lock().unwrap_or_else(|e| e.into_inner());
                            while st.queue.is_empty() {
                                st = worker_hub.wake.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                            st.queue.front().expect("checked non-empty").seq
                        };
                        worker_hub.wait_semaphore(target_seq);
                        let done = worker_hub.semaphore_value().max(target_seq);
                        {
                            let mut st = worker_hub.state.lock().unwrap_or_else(|e| e.into_inner());
                            while st.queue.front().is_some_and(|c| c.seq <= done) {
                                if let Some(item) = st.queue.pop_front() {
                                    ready.push(item);
                                }
                            }
                            if !ready.is_empty() {
                                st.executing = true;
                            }
                        }
                        if ready.is_empty() {
                            continue;
                        }
                        let mut woke_queues = false;
                        for item in ready.drain(..) {
                            match item.action {
                                VkCompletionAction::ReadBack {
                                    rb,
                                    rb_off,
                                    dst_va,
                                    row_bytes,
                                    rows,
                                    dst_pitch,
                                } => {
                                    let need = row_bytes.saturating_mul(rows);
                                    if rb_off + need <= rb.capacity() {
                                        // SAFETY: GPU copy completed (`seq <= done`) and `dst_va` is validated.
                                        unsafe {
                                            let src_base = rb.mapped().add(rb_off);
                                            for r in 0..rows {
                                                std::ptr::copy_nonoverlapping(
                                                    src_base.add(r * row_bytes),
                                                    (dst_va + r * dst_pitch) as *mut u8,
                                                    row_bytes,
                                                );
                                            }
                                        }
                                        worker_hub.async_rb_count.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                                VkCompletionAction::MemoryWrite { at, what, bytes } => {
                                    what.write(at as *mut u8, bytes);
                                    woke_queues = true;
                                }
                                VkCompletionAction::FenceSignal { fence, value } => {
                                    #[cfg(windows)]
                                    crate::fence::set(fence.as_this(), value);
                                    #[cfg(not(windows))]
                                    let _ = (fence, value);
                                    worker_hub.async_fence_count.fetch_add(1, Ordering::Relaxed);
                                    woke_queues = true;
                                }
                                VkCompletionAction::SubmissionFinished(sub) => {
                                    crate::host::advance_finished(sub);
                                }
                                VkCompletionAction::Callback(cb) => {
                                    cb();
                                }
                            }
                        }
                        worker_hub.completed_seq.fetch_max(done, Ordering::Release);
                        {
                            let mut st = worker_hub.state.lock().unwrap_or_else(|e| e.into_inner());
                            st.executing = false;
                        }
                        worker_hub.drained.notify_all();
                        if woke_queues {
                            #[cfg(windows)]
                            crate::queue::release_held(false);
                        }
                    }
                });
        }

        fn enqueue_batch<I>(&self, items: I)
        where
            I: IntoIterator<Item = PendingVkCompletion>,
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut pushed = false;
            for mut item in items {
                if let Some(back) = st.queue.back()
                    && item.seq < back.seq
                {
                    item.seq = back.seq;
                }
                st.queue.push_back(item);
                pushed = true;
            }
            if pushed {
                self.wake.notify_one();
            }
        }

        fn drain_up_to(&self, target: u64) {
            if target == 0 {
                return;
            }
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.executing || st.queue.front().is_some_and(|c| c.seq <= target) {
                let (next, timed_out) = self
                    .drained
                    .wait_timeout(st, std::time::Duration::from_secs(20))
                    .unwrap_or_else(|e| e.into_inner());
                st = next;
                if timed_out.timed_out() {
                    break;
                }
            }
        }
    }

    /// Persistently-mapped `HOST_VISIBLE | HOST_COHERENT | SHADER_DEVICE_ADDRESS` buffer
    /// used to back `victory-shader` synthetic root SRVs (`SLOT_STRIDES`, `SLOT_VIEW_ADDRESSES`,
    /// `SLOT_MEMORY`, and diagnostic/null scratch tables) with direct 64-bit GPU BDA visibility.
    struct MappedBdaBuffer {
        dev: Arc<victory_vulkan::VulkanDevice>,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        mapped: *mut u8,
        bda: vk::DeviceAddress,
        capacity: usize,
        is_device_local: bool,
        sparse: Option<Arc<SparseVramBuffer>>,
    }
    // SAFETY: persistently mapped coherent host memory, device-local GPU buffer, or sparse BDA
    // buffer; host writes use aligned volatile stores and device uploads go via `SlabUploadQueue`.
    unsafe impl Send for MappedBdaBuffer {}
    unsafe impl Sync for MappedBdaBuffer {}
    impl Drop for MappedBdaBuffer {
        fn drop(&mut self) {
            if self.sparse.is_some() {
                // `SparseVramBuffer::drop` owns destroying `self.buffer`; `self.memory` is null.
                return;
            }
            unsafe {
                if !self.mapped.is_null() {
                    self.dev.device.unmap_memory(self.memory);
                }
                self.dev.device.destroy_buffer(self.buffer, None);
                self.dev.device.free_memory(self.memory, None);
            }
        }
    }

    /// Host copies of translated shaders' constant tables (`SLOT_CODE_TABLE` /
    /// `SLOT_CODE_TABLE_PS`) deduplicated by content into persistently mapped
    /// 4 MiB `HOST_VISIBLE | HOST_COHERENT | BDA` system-RAM chunks (0 VRAM).
    struct CodeTablePool {
        chunks: Vec<MappedBdaBuffer>,
        offset: usize,
        by: HashMap<Vec<u32>, vk::DeviceAddress>,
        total_bytes: usize,
    }

    impl CodeTablePool {
        fn new() -> Self {
            Self {
                chunks: Vec::new(),
                offset: 0,
                by: HashMap::new(),
                total_bytes: 0,
            }
        }
    }

    #[derive(Clone)]
    struct DepthUavTwins {
        depth_twin: TexHandle,
        stencil_twin: Option<TexHandle>,
        depth_uav_bound: Arc<AtomicBool>,
        stencil_uav_bound: Arc<AtomicBool>,
    }

    struct GpuProfiler {
        dev: Arc<victory_vulkan::VulkanDevice>,
        pool: vk::QueryPool,
        capacity: u32,
        armed: bool,
        active: bool,
        needs_reset: bool,
        next_q: u32,
        profile_seq: u64,
        profile_frame: u64,
        last_profile_ms: u64,
        spans: Vec<(u32, u32, &'static str, String)>,
    }

    impl Drop for GpuProfiler {
        fn drop(&mut self) {
            if self.pool != vk::QueryPool::null() {
                unsafe { self.dev.device.destroy_query_pool(self.pool, None) };
            }
        }
    }

    impl GpuProfiler {
        fn new_if_enabled(dev: Arc<victory_vulkan::VulkanDevice>) -> Option<Self> {
            if !std::env::var_os("VICTORY_VK_PROFILE").is_some_and(|v| v == "1") {
                return None;
            }
            const CAP: u32 = 8192;
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(CAP);
            let pool = unsafe { dev.device.create_query_pool(&info, None) }.ok()?;
            Some(Self {
                dev,
                pool,
                capacity: CAP,
                armed: false,
                active: false,
                needs_reset: false,
                next_q: 0,
                profile_seq: 0,
                profile_frame: 0,
                last_profile_ms: 0,
                spans: Vec::with_capacity(2048),
            })
        }

        #[inline]
        fn arm_if_due(&mut self, in_3d: bool, now_ms: u64) {
            if in_3d
                && !self.armed
                && self.profile_seq == 0
                && now_ms.saturating_sub(self.last_profile_ms) >= 5_000
            {
                self.armed = true;
                self.active = true;
                self.needs_reset = true;
                self.next_q = 0;
                self.profile_frame = 0;
                self.spans.clear();
            }
        }

        #[inline]
        fn maybe_reset(&mut self, rec: &mut CommandRecorder<'_>, done: u64) {
            if self.active && self.needs_reset && self.profile_seq <= done {
                rec.reset_query_pool(self.pool, 0, self.capacity);
                self.needs_reset = false;
            }
        }

        #[inline]
        fn mark_submitted(&mut self, seq: u64, frame: u64) {
            if self.active {
                self.active = false;
                self.needs_reset = false;
                self.profile_seq = seq;
                self.profile_frame = frame;
            }
        }

        #[inline]
        fn begin_span(&mut self, rec: &mut CommandRecorder<'_>) -> Option<u32> {
            if !self.active || self.needs_reset || self.next_q + 2 > self.capacity {
                return None;
            }
            let q = self.next_q;
            self.next_q += 1;
            // Use BOTTOM_OF_PIPE for both start and end timestamps so prior commands
            // (including unprofiled barriers/transfers/RT passes) never bleed into this span.
            rec.write_timestamp(vk::PipelineStageFlags2::BOTTOM_OF_PIPE, self.pool, q);
            Some(q)
        }

        #[inline]
        fn end_span(
            &mut self,
            rec: &mut CommandRecorder<'_>,
            start_q: Option<u32>,
            kind: &'static str,
            label: impl Into<String>,
        ) {
            let Some(sq) = start_q else {
                return;
            };
            if !self.active || self.needs_reset || self.next_q >= self.capacity {
                return;
            }
            let q = self.next_q;
            self.next_q += 1;
            rec.write_timestamp(vk::PipelineStageFlags2::BOTTOM_OF_PIPE, self.pool, q);
            self.spans.push((sq, q, kind, label.into()));
        }

        fn flush_report(&mut self, done: u64, now_ms: u64) {
            if self.profile_seq == 0 || done < self.profile_seq {
                return;
            }
            let frame = self.profile_frame;
            let count = self.next_q;
            if count > 0 && !self.spans.is_empty() {
                let mut raw = vec![[0u64; 2]; count as usize];
                let res = unsafe {
                    self.dev.device.get_query_pool_results(
                        self.pool,
                        0,
                        &mut raw,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
                    )
                };
                if matches!(res, Ok(()) | Err(vk::Result::NOT_READY)) {
                    let tick_ms = (self.dev.caps.timestamp_period_ns as f64) / 1e6;
                    let spans_total = self.spans.len();
                    let mut spans_ok = 0usize;
                    let mut min_t = u64::MAX;
                    let mut max_t = 0u64;
                    let mut gpu_sum_ms = 0.0f64;
                    let mut by_cat: HashMap<&'static str, (f64, u32)> = HashMap::new();
                    let mut by_label: HashMap<(&'static str, String), (f64, u32)> = HashMap::new();
                    for (sq, eq, kind, label) in self.spans.drain(..) {
                        if let (Some(&[ts0, avail0]), Some(&[ts1, avail1])) =
                            (raw.get(sq as usize), raw.get(eq as usize))
                            && avail0 != 0
                            && avail1 != 0
                            && ts0 > 0
                            && ts1 >= ts0
                        {
                            spans_ok += 1;
                            let dur_ms = ((ts1 - ts0) as f64) * tick_ms;
                            min_t = min_t.min(ts0);
                            max_t = max_t.max(ts1);
                            gpu_sum_ms += dur_ms;
                            let ce = by_cat.entry(kind).or_insert((0.0, 0));
                            ce.0 += dur_ms;
                            ce.1 += 1;
                            let le = by_label.entry((kind, label)).or_insert((0.0, 0));
                            le.0 += dur_ms;
                            le.1 += 1;
                        }
                    }
                    let gpu_wall_ms = if min_t < max_t {
                        ((max_t - min_t) as f64) * tick_ms
                    } else {
                        0.0
                    };
                    let mut cats: Vec<_> = by_cat.into_iter().collect();
                    cats.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
                    let cat_summary: Vec<String> = cats
                        .into_iter()
                        .map(|(k, (ms, n))| format!("{k}={ms:.2}ms/{n}"))
                        .collect();
                    let mut top: Vec<_> = by_label.into_iter().collect();
                    top.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
                    let top15: Vec<String> = top
                        .into_iter()
                        .take(15)
                        .map(|((k, lbl), (ms, n))| {
                            format!("{k}:{lbl}={ms:.2}ms ({n} calls, avg {:.2}ms)", ms / (n.max(1) as f64))
                        })
                        .collect();
                    tracing::info!(
                        frame,
                        queries = count,
                        spans = %format_args!("{spans_ok}/{spans_total}"),
                        gpu_wall_ms = format_args!("{gpu_wall_ms:.2}"),
                        gpu_sum_ms = format_args!("{gpu_sum_ms:.2}"),
                        cats = %cat_summary.join(" "),
                        top15 = %top15.join(" | "),
                        "[victory-vulkan] GPU PROFILE"
                    );
                } else {
                    self.spans.clear();
                }
            } else {
                self.spans.clear();
            }
            self.armed = false;
            self.active = false;
            self.needs_reset = false;
            self.next_q = 0;
            self.profile_seq = 0;
            self.profile_frame = 0;
            self.last_profile_ms = now_ms;
        }
    }

    #[derive(Clone, Default)]
    struct BreadcrumbEntry {
        id: u32,
        frame: u64,
        kind: &'static str,
        pso: String,
        detail: String,
        args_va: u64,
        count_va: u64,
        draw_count: u32,
    }

    /// Lightweight GPU execution breadcrumb tracker (`VICTORY_VK_BREADCRUMBS=1`):
    /// emits `cmd_fill_buffer` writes to host-coherent `buf[0]` (started) and `buf[4]`
    /// (finished) around every GPU command / render pass so `dump_on_hang` reveals the
    /// exact command, PSO hash, and indirect buffer contents on `DEVICE_LOST` / `Xid 109`.
    struct GpuBreadcrumbs {
        dev: Arc<victory_vulkan::VulkanDevice>,
        buf: MappedBdaBuffer,
        ring: Vec<BreadcrumbEntry>,
        next_id: u32,
        per_draw: bool,
        dumped: bool,
    }

    impl GpuBreadcrumbs {
        const CAP: usize = 4096;

        fn new_if_enabled(dev: Arc<victory_vulkan::VulkanDevice>) -> Option<Self> {
            let per_draw = match std::env::var("VICTORY_VK_BREADCRUMBS").ok().as_deref() {
                Some("1") => false,
                Some("2") => true,
                _ => return None,
            };
            let buf = create_mapped_bda_buffer(dev.clone(), 4096)?;
            unsafe {
                std::ptr::write_bytes(buf.mapped, 0, 64);
            }
            tracing::info!(
                per_draw,
                "[victory-vulkan] GPU breadcrumbs enabled (VICTORY_VK_BREADCRUMBS={})",
                if per_draw { 2 } else { 1 }
            );
            Some(Self {
                dev,
                buf,
                ring: vec![BreadcrumbEntry::default(); Self::CAP],
                next_id: 1,
                per_draw,
                dumped: false,
            })
        }

        fn begin(
            &mut self,
            rec: &mut CommandRecorder<'_>,
            frame: u64,
            kind: &'static str,
            pso: String,
            detail: String,
            args_va: u64,
            count_va: u64,
        ) -> u32 {
            let mut id = self.next_id;
            if id == 0 {
                id = 1;
            }
            self.next_id = id.wrapping_add(1).max(1);
            let slot = &mut self.ring[(id as usize) & (Self::CAP - 1)];
            *slot = BreadcrumbEntry {
                id,
                frame,
                kind,
                pso,
                detail,
                args_va,
                count_va,
                draw_count: 0,
            };
            unsafe {
                self.dev
                    .device
                    .cmd_fill_buffer(rec.raw(), self.buf.buffer, 0, 4, id);
            }
            rec.memory_barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::MEMORY_READ
                    | vk::AccessFlags2::MEMORY_WRITE
                    | vk::AccessFlags2::HOST_READ,
            );
            id
        }

        fn append_pass_draw(
            &mut self,
            id: u32,
            pso: &str,
            draw_desc: &str,
            args_va: u64,
            count_va: u64,
        ) {
            let e = &mut self.ring[(id as usize) & (Self::CAP - 1)];
            if e.id != id {
                return;
            }
            e.draw_count = e.draw_count.saturating_add(1);
            if args_va != 0 {
                e.args_va = args_va;
            }
            if count_va != 0 {
                e.count_va = count_va;
            }
            if e.draw_count <= 16 {
                e.detail.push_str(" | ");
                e.detail.push_str(pso);
                e.detail.push(' ');
                e.detail.push_str(draw_desc);
            }
        }

        fn end(&mut self, rec: &mut CommandRecorder<'_>, id: u32) {
            rec.memory_barrier(
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            unsafe {
                self.dev
                    .device
                    .cmd_fill_buffer(rec.raw(), self.buf.buffer, 4, 4, id);
            }
            rec.memory_barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            );
        }

        fn read_va_words(st: &BridgeState, va: u64) -> String {
            if va < 0x10000 {
                return "-".to_string();
            }
            let mut host = [0u32; 4];
            unsafe {
                safe_copy_committed(va as usize, host.as_mut_ptr() as *mut u8, 16);
            }
            let slab_str = if let Some((slab_idx, off)) =
                lookup_mapped_shadow_loc(st, va as usize, 16)
                && let Ok(slabs) = st.mapped_slabs.read()
                && let Some(slab) = slabs.get(slab_idx)
                && off + 16 <= slab.capacity
            {
                if slab.mapped.is_null() {
                    format!(" vram_slab=chunk[{slab_idx}]+{off:#x}")
                } else {
                    let mut sl = [0u32; 4];
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            slab.mapped.add(off),
                            sl.as_mut_ptr() as *mut u8,
                            16,
                        );
                    }
                    format!(" slab={sl:?}")
                }
            } else {
                String::new()
            };
            format!("host={host:?}{slab_str}")
        }

        fn dump_on_hang(&mut self, st: &BridgeState, reason: &str) {
            if self.dumped {
                return;
            }
            self.dumped = true;
            let started_id = unsafe { std::ptr::read_volatile(self.buf.mapped as *const u32) };
            let finished_id =
                unsafe { std::ptr::read_volatile(self.buf.mapped.add(4) as *const u32) };
            let last_rec = self.next_id.saturating_sub(1);
            tracing::warn!(
                reason,
                started_id,
                finished_id,
                last_rec,
                "[victory-vulkan] GPU BREADCRUMB HANG DUMP"
            );
            let lo = started_id.saturating_sub(3).max(1);
            let hi = started_id.saturating_add(3).min(last_rec);
            for id in lo..=hi {
                let e = &self.ring[(id as usize) & (Self::CAP - 1)];
                if e.id != id {
                    continue;
                }
                let marker = if id == started_id && id == finished_id {
                    "<<< STARTED+FINISHED"
                } else if id == started_id {
                    "<<< STARTED (HUNG?)"
                } else if id == finished_id {
                    "<<< FINISHED"
                } else {
                    ""
                };
                let args_dump = Self::read_va_words(st, e.args_va);
                let count_dump = Self::read_va_words(st, e.count_va);
                tracing::warn!(
                    id = e.id,
                    marker,
                    frame = e.frame,
                    kind = e.kind,
                    pso = %e.pso,
                    draws = e.draw_count,
                    detail = %e.detail,
                    args_va = format_args!("{:#x}", e.args_va),
                    count_va = format_args!("{:#x}", e.count_va),
                    args_dump = %args_dump,
                    count_dump = %count_dump,
                    "[victory-vulkan] GPU BREADCRUMB ENTRY"
                );
            }
        }
    }

    #[derive(Clone)]
    struct MappedShadow {
        cap: usize,
        slab_idx: usize,
        slab_off: usize,
        dirty_ranges: Vec<(usize, usize)>,
        asking: u64,
        is_private_ww: bool,
        alloc_base: usize,
    }

    #[derive(Clone)]
    struct WideShadow {
        base: usize,
        cap: usize,
        slab_idx: usize,
        slab_off: usize,
        dirty_ranges: Vec<(usize, usize)>,
        asking: u64,
    }

    #[inline]
    fn merge_dirty_ranges(ranges: &mut Vec<(usize, usize)>) {
        if ranges.len() <= 1 {
            return;
        }
        ranges.sort_unstable_by_key(|&(lo, _)| lo);
        let mut out = 0usize;
        for i in 1..ranges.len() {
            let (lo, hi) = ranges[i];
            if lo <= ranges[out].1 {
                if hi > ranges[out].1 {
                    ranges[out].1 = hi;
                }
            } else {
                out += 1;
                ranges[out] = (lo, hi);
            }
        }
        ranges.truncate(out + 1);
    }

    #[inline]
    fn add_dirty_range(ranges: &mut Vec<(usize, usize)>, lo: usize, hi: usize) {
        if lo >= hi {
            return;
        }
        if let Some(last) = ranges.last_mut()
            && lo <= last.1
            && hi >= last.0
        {
            if lo < last.0 {
                last.0 = lo;
            }
            if hi > last.1 {
                last.1 = hi;
            }
            return;
        }
        ranges.push((lo, hi));
        if ranges.len() >= 32 {
            merge_dirty_ranges(ranges);
        }
    }

    #[inline]
    fn ranges_overlap(ranges: &[(usize, usize)], lo: usize, hi: usize) -> bool {
        ranges.iter().any(|&(a, b)| a < hi && lo < b)
    }

    #[inline]
    fn page_in_sorted_ranges(ranges: &[(usize, usize)], pg: usize) -> bool {
        let idx = ranges.partition_point(|&(_, hi)| hi <= pg);
        ranges.get(idx).is_some_and(|&(lo, _)| pg >= lo)
    }

    struct MappedSlabAlloc {
        vram_chunks: Vec<(usize, usize)>,
        vram_used: usize,
        vram_max_bytes: usize,
        vram_chunk_bytes: usize,
        host_chunks: Vec<(usize, usize)>,
        host_used: usize,
        max_bytes: usize,
        chunk_bytes: usize,
    }

    static VK_DEVICE_LOST: AtomicBool = AtomicBool::new(false);

    fn mark_device_lost(st: &BridgeState, err: &str) {
        if err.contains("device has been lost") || err.contains("DEVICE_LOST") {
            if !VK_DEVICE_LOST.swap(true, Ordering::AcqRel) {
                if let Ok(mut q) = st.slab_uploads.lock() {
                    q.pending_host.clear();
                    q.pending_dev.clear();
                    q.active = None;
                    q.free.clear();
                }
                st.slab_uploads_pending.store(false, Ordering::Release);
                if let Ok(mut pool) = st.tex_staging.lock() {
                    pool.pending_uploads.clear();
                    pool.active = None;
                    pool.free.clear();
                    pool.in_flight.clear();
                }
                st.tex_uploads_pending.store(false, Ordering::Release);
                st.sync_tex_uploads_pending.store(false, Ordering::Release);
                st.tex_promotes_pending.store(false, Ordering::Release);
            }
        }
    }

    type SlabHostCopy = (Arc<MappedBdaBuffer>, u64, vk::Buffer, u64, u64);

    #[derive(Default)]
    struct SlabUploadQueue {
        active: Option<Arc<MappedBdaBuffer>>,
        free: Vec<Arc<MappedBdaBuffer>>,
        in_flight: Vec<(u64, Arc<MappedBdaBuffer>)>,
        cursor: usize,
        pending_zero_fills: Vec<(vk::Buffer, u64, u64)>,
        pending_host: Vec<SlabHostCopy>,
        pending_dev: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)>,
    }

    thread_local! {
        /// True on `texture::ahead` background upload worker threads so their staged mips
        /// do not trigger `sync_tex_uploads_pending` flushes on unrelated empty command lists.
        static AHEAD_WORKER_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// True while the current thread holds `st.cmd_ring.lock()` so nested helpers never
        /// self-deadlock by re-entering `vk_submit_init_cmd`.
        static IN_CMD_RING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    struct CmdRingThreadGuard(bool);
    impl CmdRingThreadGuard {
        fn enter() -> Self {
            Self(IN_CMD_RING.with(|c| c.replace(true)))
        }
    }
    impl Drop for CmdRingThreadGuard {
        fn drop(&mut self) {
            IN_CMD_RING.with(|c| c.set(self.0));
        }
    }

    pub(crate) fn mark_thread_ahead_worker() {
        AHEAD_WORKER_THREAD.with(|c| c.set(true));
    }

    #[derive(Copy, Clone, PartialEq, Eq)]
    enum ImportStatus {
        HostZeroCopy,
        MappedWatched,
        MappedUnwatched,
        Unmapped,
        Failed,
    }

    #[inline]
    fn is_pipelined() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_VK_PIPELINED").is_some_and(|v| v == "1"))
    }

    #[derive(Default)]
    struct WsyncScratch {
        initialized: bool,
        last_unpub_seq: u64,
        last_written_max: u64,
        dirty_ranges_list: Vec<(usize, usize, usize, usize, Vec<(usize, usize)>)>,
        clean_list: Vec<(usize, usize, usize, usize, u64)>,
        dirty_priv_ranges_list: Vec<(usize, usize, usize, usize, usize, Vec<(usize, usize)>)>,
        private_list: Vec<(usize, usize, usize, usize, usize, u64)>,
        private_query: Vec<(usize, usize, usize, u64)>,
        pending_need_watch: Vec<usize>,
        pending_wide_need_watch: Vec<usize>,
        dirty_pages_buf: Vec<usize>,
        dirty_pages_work: Vec<(usize, usize, usize, usize, usize, usize, u64)>,
        dirty_copied_pages: Vec<(usize, usize)>,
        slab_pending_tmp: Vec<SlabHostCopy>,
        unpub_blocks_buf: Vec<usize>,
        dirty_bases_tmp: Vec<usize>,
        query: Vec<(usize, usize, u64)>,
        gpu_clear_pages: Vec<usize>,
        asking_updates: Vec<(usize, usize, usize, u64)>,
        prof_region_pages: HashMap<usize, (u64, usize, bool)>,
        prof_last_log_ms: u64,
    }

    struct PendingPromoteCopy {
        res_id: usize,
        src_tex: Arc<VulkanTexture>,
        dst_tex: Arc<VulkanTexture>,
        src_layout: vk::ImageLayout,
        old_base: u32,
        new_base: u32,
        start_full_mip: u32,
        full_mips: u32,
    }

    const ZERO_BUF_SIZE: u64 = 16 << 20;

    struct DeviceZeroBuffer {
        dev: Arc<victory_vulkan::VulkanDevice>,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        size: u64,
        initialized: bool,
    }
    impl Drop for DeviceZeroBuffer {
        fn drop(&mut self) {
            unsafe {
                self.dev.device.destroy_buffer(self.buffer, None);
                self.dev.device.free_memory(self.memory, None);
            }
        }
    }

    fn create_device_zero_buffer(
        dev: Arc<victory_vulkan::VulkanDevice>,
        size: u64,
    ) -> Option<DeviceZeroBuffer> {
        let buf_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { dev.device.create_buffer(&buf_info, None) }.ok()?;
        let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
        let mem_type = dev
            .find_device_local_memory_type(req.memory_type_bits)
            .or_else(|| dev.find_host_visible_coherent_memory_type(req.memory_type_bits));
        let Some(mem_type) = mem_type else {
            unsafe { dev.device.destroy_buffer(buffer, None) };
            return None;
        };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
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
        Some(DeviceZeroBuffer {
            dev,
            buffer,
            memory,
            size,
            initialized: false,
        })
    }

    struct RingState {
        ring: CommandRing,
        tex_layouts: HashMap<usize, vk::ImageLayout>,
        vb_staging: Option<StagingBuffer>,
        vb_overflow_active: Option<(Arc<MappedBdaBuffer>, usize)>,
        in_flight_vb_overflow: Vec<(u64, Arc<MappedBdaBuffer>)>,
        readback: Option<Arc<StagingBuffer>>,
        stencil_scratch: Option<StagingBuffer>,
        zero_buf: Option<DeviceZeroBuffer>,
        indirect_scratch: Option<MappedBdaBuffer>,
        indirect_cursor: usize,
        indirect_half: usize,
        rb_cursor: usize,
        rb_half: usize,
        vb_cursor: usize,
        vb_half: usize,
        prev_present_seq: u64,
        pending_promotes: Vec<PendingPromoteCopy>,
        in_flight_upload_texs: Vec<(u64, Arc<VulkanTexture>)>,
        dirty_gpu_write: bool,
        dirty_compute_sync: bool,
        profiler: Option<GpuProfiler>,
        breadcrumbs: Option<GpuBreadcrumbs>,
        mem_bars: Vec<vk::MemoryBarrier2<'static>>,
        img_bars: Vec<vk::ImageMemoryBarrier2<'static>>,
        batch_bda_cache: HashMap<(u64, bool), Option<vk::DeviceAddress>>,
        batch_buf_cache: HashMap<(usize, usize), Option<(vk::Buffer, u64)>>,
        batch_tex_cache: HashMap<usize, TexHandle>,
    }

    struct DiagSnap {
        seq: u64,
        label: String,
        res_id: usize,
        fmt: vk::Format,
        w: u32,
        h: u32,
        d: u32,
        bpp: u32,
        offset: usize,
        bytes: usize,
    }

    struct DiagBatchCtx {
        rb: StagingBuffer,
        cursor: usize,
        snaps: Vec<DiagSnap>,
        seen_counts: HashMap<(String, usize), u32>,
    }

    struct DiagState {
        dir: PathBuf,
        active_flag: AtomicBool,
        active_tag: Mutex<Option<String>>,
        seq: AtomicU64,
        pass_log: Mutex<Vec<String>>,
        frame_targets: Mutex<Vec<(usize, String)>>,
        bake_targets: Mutex<Vec<(usize, String)>>,
        logged_keys: Mutex<HashSet<String>>,
    }

    impl DiagState {
        fn new(dir: PathBuf) -> Self {
            let _ = std::fs::create_dir_all(&dir);
            Self {
                dir,
                active_flag: AtomicBool::new(false),
                active_tag: Mutex::new(None),
                seq: AtomicU64::new(0),
                pass_log: Mutex::new(Vec::new()),
                frame_targets: Mutex::new(Vec::new()),
                bake_targets: Mutex::new(Vec::new()),
                logged_keys: Mutex::new(HashSet::new()),
            }
        }

        fn log_once(&self, key: String, msg: &str) {
            let allow = self
                .logged_keys
                .lock()
                .ok()
                .is_some_and(|mut s| s.len() < 512 && s.insert(key));
            if allow {
                tracing::info!("[vk-diag] {msg}");
            }
        }

        fn note_bake_target(&self, res_id: usize, label: String) {
            if let Ok(mut v) = self.bake_targets.lock()
                && v.len() < 64
                && !v.iter().any(|(id, _)| *id == res_id)
            {
                v.push((res_id, label));
            }
        }

        fn note_frame_target(&self, res_id: usize, label: String) {
            if let Ok(mut v) = self.frame_targets.lock()
                && v.len() < 48
                && !v.iter().any(|(id, _)| *id == res_id)
            {
                v.push((res_id, label));
            }
        }

        fn push_line(&self, line: String) {
            if let Ok(mut log) = self.pass_log.lock()
                && log.len() < 4096
            {
                log.push(line);
            }
        }
    }

    fn diag_f16_to_f32(bits: u16) -> f32 {
        let sign = (u32::from(bits) >> 15) & 1;
        let exp = (u32::from(bits) >> 10) & 0x1f;
        let frac = u32::from(bits) & 0x3ff;
        if exp == 0 {
            if frac == 0 {
                f32::from_bits(sign << 31)
            } else {
                let v = (frac as f32) * 2.0f32.powi(-24);
                if sign != 0 { -v } else { v }
            }
        } else if exp == 31 {
            f32::from_bits((sign << 31) | 0x7f80_0000 | (frac << 13))
        } else {
            f32::from_bits((sign << 31) | ((exp + 112) << 23) | (frac << 13))
        }
    }

    fn diag_ufloat_to_f32(bits: u32, mant_bits: u32) -> f32 {
        let mant_mask = (1u32 << mant_bits) - 1;
        let exp = (bits >> mant_bits) & 0x1f;
        let mant = bits & mant_mask;
        if exp == 0 {
            (mant as f32) * 2.0f32.powi(-14 - mant_bits as i32)
        } else if exp == 31 {
            if mant == 0 { f32::INFINITY } else { f32::NAN }
        } else {
            (1.0 + (mant as f32) / ((1u32 << mant_bits) as f32)) * 2.0f32.powi(exp as i32 - 15)
        }
    }

    fn diag_fmt_bpp(fmt: vk::Format) -> Option<u32> {
        match fmt {
            vk::Format::R8_UNORM => Some(1),
            vk::Format::R16_SFLOAT => Some(2),
            vk::Format::B10G11R11_UFLOAT_PACK32
            | vk::Format::R32_UINT
            | vk::Format::R32_SFLOAT
            | vk::Format::R16G16_SFLOAT
            | vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::A2B10G10R10_UNORM_PACK32 => Some(4),
            vk::Format::R16G16B16A16_SFLOAT
            | vk::Format::R16G16B16A16_UNORM
            | vk::Format::R32G32_SFLOAT => Some(8),
            vk::Format::R32G32B32A32_SFLOAT => Some(16),
            _ => None,
        }
    }

    fn diag_decode_pixel(fmt: vk::Format, px: &[u8]) -> [f32; 3] {
        match fmt {
            vk::Format::R8_UNORM => {
                let v = px[0] as f32 / 255.0;
                [v, v, v]
            }
            vk::Format::R16_SFLOAT => {
                let v = diag_f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
                [v, v, v]
            }
            vk::Format::R32G32_SFLOAT => [
                f32::from_le_bytes([px[0], px[1], px[2], px[3]]),
                f32::from_le_bytes([px[4], px[5], px[6], px[7]]),
                0.0,
            ],
            vk::Format::B10G11R11_UFLOAT_PACK32 => {
                let u = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                [
                    diag_ufloat_to_f32(u & 0x7ff, 6),
                    diag_ufloat_to_f32((u >> 11) & 0x7ff, 6),
                    diag_ufloat_to_f32((u >> 22) & 0x3ff, 5),
                ]
            }
            vk::Format::R32_UINT => {
                // Unpack RGB9E5 (used by diffuse indirect lighting buffer).
                let v = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                let scale = 2.0f32.powi((v >> 27) as i32 - 24);
                [
                    ((v & 511) as f32) * scale,
                    (((v >> 9) & 511) as f32) * scale,
                    (((v >> 18) & 511) as f32) * scale,
                ]
            }
            vk::Format::R32_SFLOAT => {
                let v = f32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                [v, v, v]
            }
            vk::Format::R16G16_SFLOAT => {
                let r = diag_f16_to_f32(u16::from_le_bytes([px[0], px[1]]));
                let g = diag_f16_to_f32(u16::from_le_bytes([px[2], px[3]]));
                [r, g, 0.0]
            }
            vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB => {
                [px[0] as f32 / 255.0, px[1] as f32 / 255.0, px[2] as f32 / 255.0]
            }
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => {
                [px[2] as f32 / 255.0, px[1] as f32 / 255.0, px[0] as f32 / 255.0]
            }
            vk::Format::A2B10G10R10_UNORM_PACK32 => {
                let u = u32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                [
                    (u & 0x3ff) as f32 / 1023.0,
                    ((u >> 10) & 0x3ff) as f32 / 1023.0,
                    ((u >> 20) & 0x3ff) as f32 / 1023.0,
                ]
            }
            vk::Format::R16G16B16A16_SFLOAT => [
                diag_f16_to_f32(u16::from_le_bytes([px[0], px[1]])),
                diag_f16_to_f32(u16::from_le_bytes([px[2], px[3]])),
                diag_f16_to_f32(u16::from_le_bytes([px[4], px[5]])),
            ],
            vk::Format::R16G16B16A16_UNORM => [
                u16::from_le_bytes([px[0], px[1]]) as f32 / 65535.0,
                u16::from_le_bytes([px[2], px[3]]) as f32 / 65535.0,
                u16::from_le_bytes([px[4], px[5]]) as f32 / 65535.0,
            ],
            vk::Format::R32G32B32A32_SFLOAT => [
                f32::from_le_bytes([px[0], px[1], px[2], px[3]]),
                f32::from_le_bytes([px[4], px[5], px[6], px[7]]),
                f32::from_le_bytes([px[8], px[9], px[10], px[11]]),
            ],
            _ => [0.0; 3],
        }
    }

    fn diag_analyze_buf(fmt: vk::Format, w: u32, h: u32, bpp: u32, data: &[u8]) -> String {
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut max_xy = (0u32, 0u32);
        let mut max_rgb = [0.0f32; 3];
        let mut sum = [0.0f64; 3];
        let mut finite_n = 0u64;
        let mut nz = 0u64;
        let mut nans = 0u64;
        let mut infs = 0u64;
        let mut gt50 = 0u64;
        let mut gt500 = 0u64;
        let bpp_u = bpp as usize;
        let stride = (w as usize) * bpp_u;
        let step = if w >= 1280 { 2usize } else { 1usize };
        let mut sampled = 0u64;
        for y in (0..h as usize).step_by(step) {
            let row = &data[y * stride..][..stride];
            for x in (0..w as usize).step_by(step) {
                let rgb = diag_decode_pixel(fmt, &row[x * bpp_u..][..bpp_u]);
                sampled += 1;
                if rgb.iter().any(|v| v.is_nan()) {
                    nans += 1;
                    continue;
                }
                if rgb.iter().any(|v| v.is_infinite()) {
                    infs += 1;
                    continue;
                }
                finite_n += 1;
                let hi = rgb[0].max(rgb[1]).max(rgb[2]);
                let lo = rgb[0].min(rgb[1]).min(rgb[2]);
                if hi > 1e-6 {
                    nz += 1;
                }
                if hi > 50.0 {
                    gt50 += 1;
                }
                if hi > 500.0 {
                    gt500 += 1;
                }
                if lo < min_v {
                    min_v = lo;
                }
                if hi > max_v {
                    max_v = hi;
                    max_xy = (x as u32, y as u32);
                    max_rgb = rgb;
                }
                sum[0] += f64::from(rgb[0]);
                sum[1] += f64::from(rgb[1]);
                sum[2] += f64::from(rgb[2]);
            }
        }
        let inv = if finite_n > 0 { 1.0 / (finite_n as f64) } else { 0.0 };
        let nz_pct = if sampled > 0 { (nz as f64) * 100.0 / (sampled as f64) } else { 0.0 };
        let extra = if w <= 8 && h <= 8 && data.len() >= bpp_u {
            let p0 = diag_decode_pixel(fmt, &data[..bpp_u]);
            format!(" px0=({:.6},{:.6},{:.6})", p0[0], p0[1], p0[2])
        } else {
            String::new()
        };
        format!(
            "mean=({:.4},{:.4},{:.4}) min={:.4} max={:.3}@({},{})=({:.2},{:.2},{:.2}) nz={:.1}% nan={} inf={} >50={} >500={}{}",
            sum[0] * inv,
            sum[1] * inv,
            sum[2] * inv,
            if min_v.is_finite() { min_v } else { 0.0 },
            if max_v.is_finite() { max_v } else { 0.0 },
            max_xy.0,
            max_xy.1,
            max_rgb[0],
            max_rgb[1],
            max_rgb[2],
            nz_pct,
            nans,
            infs,
            gt50,
            gt500,
            extra,
        )
    }

    fn diag_save_tex_png(
        path: &std::path::Path,
        fmt: vk::Format,
        w: u32,
        h: u32,
        bpp: u32,
        data: &[u8],
    ) {
        let is_hdr = matches!(
            fmt,
            vk::Format::B10G11R11_UFLOAT_PACK32
                | vk::Format::R16G16B16A16_SFLOAT
                | vk::Format::R32G32B32A32_SFLOAT
                | vk::Format::R32_UINT
                | vk::Format::R32_SFLOAT
                | vk::Format::R16G16_SFLOAT
        );
        let ds = if w > 1024 || h > 1024 { 2u32 } else { 1u32 };
        let ow = (w / ds).max(1);
        let oh = (h / ds).max(1);
        let bpp_u = bpp as usize;
        let stride = (w as usize) * bpp_u;
        let mut raw = Vec::with_capacity(((ow as usize) * 3 + 1) * (oh as usize));
        for oy in 0..oh {
            raw.push(0);
            let sy = (oy * ds).min(h - 1) as usize;
            let row = &data[sy * stride..][..stride];
            for ox in 0..ow {
                let sx = (ox * ds).min(w - 1) as usize;
                let rgb = diag_decode_pixel(fmt, &row[sx * bpp_u..][..bpp_u]);
                for c in rgb {
                    let v = if !c.is_finite() {
                        1.0
                    } else if is_hdr {
                        let c = c.max(0.0);
                        let tm = c / (1.0 + c);
                        tm.powf(1.0 / 2.2)
                    } else {
                        c.clamp(0.0, 1.0)
                    };
                    raw.push((v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                }
            }
        }
        let png = crate::screenshot::encode_png(ow, oh, &raw);
        let _ = std::fs::write(path, png);
    }

    #[allow(clippy::too_many_arguments)]
    fn diag_queue_snap(
        st: &BridgeState,
        diag: &DiagState,
        ctx: &mut DiagBatchCtx,
        rec: &mut CommandRecorder<'_>,
        layouts: &mut HashMap<usize, vk::ImageLayout>,
        mem_bars: &mut Vec<vk::MemoryBarrier2<'static>>,
        img_bars: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
        label: String,
        res_id: usize,
        th: &TexHandle,
    ) {
        diag_queue_snap_forced(
            st, diag, ctx, rec, layouts, mem_bars, img_bars, label, res_id, th, false,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn diag_queue_snap_forced(
        st: &BridgeState,
        diag: &DiagState,
        ctx: &mut DiagBatchCtx,
        rec: &mut CommandRecorder<'_>,
        layouts: &mut HashMap<usize, vk::ImageLayout>,
        mem_bars: &mut Vec<vk::MemoryBarrier2<'static>>,
        img_bars: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
        label: String,
        res_id: usize,
        th: &TexHandle,
        force: bool,
    ) {
        if is_depth_format(th.tex.format) {
            return;
        }
        let depth = th.tex.depth.max(1);
        let is_3d_vol = depth > 1 && th.tex.width <= 160 && th.tex.height <= 128 && depth <= 128;
        if depth > 1 && !is_3d_vol && !force {
            return;
        }
        let is_hdr_scene = depth == 1
            && th.tex.format == vk::Format::R16G16B16A16_SFLOAT
            && th.tex.width == 1280
            && th.tex.height == 720;
        let is_refl_rad = depth == 1
            && th.tex.format == vk::Format::B10G11R11_UFLOAT_PACK32
            && th.tex.width == 640
            && th.tex.height == 360;
        let is_ambient_light = depth == 1
            && th.tex.format == vk::Format::R32_UINT
            && th.tex.width == 1280
            && th.tex.height == 720;
        let is_preintro_rt = depth == 1
            && st.buf_srv_writes_ok.load(Ordering::Relaxed) == 0
            && th.tex.width == 1920
            && th.tex.height == 1080;
        let is_postfx_1080 = depth == 1
            && th.tex.width == 1920
            && th.tex.height == 1080
            && matches!(
                th.tex.format,
                vk::Format::R16G16B16A16_SFLOAT
                    | vk::Format::A2B10G10R10_UNORM_PACK32
                    | vk::Format::R8G8B8A8_UNORM
            );
        let is_postfx_540 = depth == 1
            && th.tex.width == 960
            && th.tex.height == 540
            && th.tex.format == vk::Format::B10G11R11_UFLOAT_PACK32;
        let is_tiny = depth == 1 && th.tex.width <= 64 && th.tex.height <= 64;
        if !force
            && !is_3d_vol
            && !is_hdr_scene
            && !is_refl_rad
            && !is_ambient_light
            && !is_preintro_rt
            && !is_postfx_1080
            && !is_postfx_540
            && !is_tiny
        {
            diag.note_frame_target(res_id, label);
            return;
        }
        if !force {
            let max_dups = if is_hdr_scene {
                12
            } else if is_3d_vol {
                8
            } else if is_refl_rad || is_preintro_rt || is_postfx_1080 || is_postfx_540 {
                4
            } else {
                2
            };
            let dup_n = ctx
                .seen_counts
                .entry((label.clone(), res_id))
                .and_modify(|c| *c += 1)
                .or_insert(1);
            if *dup_n > max_dups {
                return;
            }
        }
        let Some(bpp) = diag_fmt_bpp(th.tex.format) else {
            return;
        };
        let bytes = (th.tex.width as usize)
            .saturating_mul(th.tex.height as usize)
            .saturating_mul(depth as usize)
            .saturating_mul(bpp as usize);
        let off = ctx.cursor.next_multiple_of(16);
        if bytes == 0 || (depth > 1 && bytes > (8 << 20)) || off + bytes > ctx.rb.capacity {
            let seq = diag.seq.fetch_add(1, Ordering::Relaxed);
            diag.push_line(format!(
                "#{seq:04} DROPPED(cap) res={res_id:#x} {}x{}x{} {:?} {label}",
                th.tex.width, th.tex.height, depth, th.tex.format
            ));
            return;
        }
        let prev = layouts
            .get(&res_id)
            .copied()
            .unwrap_or(vk::ImageLayout::UNDEFINED);
        queue_tex_transition(
            rec,
            layouts,
            mem_bars,
            img_bars,
            res_id,
            &th.tex,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            st,
        );
        flush_barriers(rec, mem_bars, img_bars, st);
        let region = vk::BufferImageCopy::default()
            .buffer_offset(off as u64)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: th.tex.width,
                height: th.tex.height,
                depth,
            });
        rec.copy_image_to_buffer(
            th.tex.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            ctx.rb.buffer,
            &[region],
        );
        push_mem_barrier(
            mem_bars,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
        let restore = if prev != vk::ImageLayout::UNDEFINED {
            prev
        } else if th.can_sample {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::GENERAL
        };
        queue_tex_transition(rec, layouts, mem_bars, img_bars, res_id, &th.tex, restore, st);
        flush_barriers(rec, mem_bars, img_bars, st);
        ctx.cursor = off + bytes;
        let seq = diag.seq.fetch_add(1, Ordering::Relaxed);
        if depth == 1 {
            diag.note_frame_target(res_id, label.clone());
        }
        ctx.snaps.push(DiagSnap {
            seq,
            label,
            res_id,
            fmt: th.tex.format,
            w: th.tex.width,
            h: th.tex.height,
            d: depth,
            bpp,
            offset: off,
            bytes,
        });
    }

    fn diag_is_bake_pso(pso_key: &str) -> bool {
        const HASHES: [&str; 9] = [
            "c0a7fe77b1862e10",
            "0d1575a396dfe513",
            "b7cfd8dda91ebb6b",
            "280967ad158cee0b",
            "fa455c8a3c32577b",
            "d126bcae5d5d8d26",
            "fcee612943c008e0",
            "089d6271be6650ef",
            "d4111a6e6ea49d91",
        ];
        HASHES.iter().any(|h| pso_key.contains(h))
    }

    fn diag_dump_end_of_frame(
        st: &BridgeState,
        rs: &mut RingState,
        diag: &DiagState,
        tag: &str,
        frame: u64,
    ) {
        let passes = diag
            .pass_log
            .lock()
            .map(|v| v.join("\n"))
            .unwrap_or_default();
        let _ = std::fs::write(diag.dir.join(format!("{tag}_passes.txt")), passes);

        let mut list: Vec<(usize, String, bool)> = Vec::new();
        if let Ok(ft) = diag.frame_targets.lock() {
            for (id, lbl) in ft.iter() {
                list.push((*id, lbl.clone(), false));
            }
        }
        if let Ok(bt) = diag.bake_targets.lock() {
            for (id, lbl) in bt.iter() {
                if !list.iter().any(|(x, _, _)| *x == *id) {
                    list.push((*id, lbl.clone(), true));
                }
            }
        }
        let mut summary = vec![format!("frame={frame} tag={tag} targets={}", list.len())];
        let Some(sb) = create_staging_buffer(
            &st.backend.device,
            32 << 20,
            vk::BufferUsageFlags::TRANSFER_DST,
        ) else {
            return;
        };
        for (idx, (res_id, lbl, is_bake)) in list.into_iter().enumerate() {
            let th_opt = st.textures.read().ok().and_then(|m| {
                m.get(&res_id).map(TexHandle::from_mirrored)
            });
            let Some(th) = th_opt else {
                summary.push(format!("[{idx}] res={res_id:#x} bake={is_bake} {lbl} -> NOT_LIVE"));
                continue;
            };
            if th.tex.depth != 1 || is_depth_format(th.tex.format) {
                continue;
            }
            let (block, bpe) = format_block_dim(th.tex.format);
            let bytes = (th.tex.width.div_ceil(block) as usize)
                .saturating_mul(th.tex.height.div_ceil(block) as usize)
                .saturating_mul(bpe as usize);
            if bytes == 0 || bytes > sb.capacity {
                continue;
            }
            let Ok(mut rec) = rs.ring.begin() else { break };
            rs.mem_bars.clear();
            rs.img_bars.clear();
            let prev = rs
                .tex_layouts
                .get(&res_id)
                .copied()
                .unwrap_or(vk::ImageLayout::UNDEFINED);
            queue_tex_transition(
                &mut rec,
                &mut rs.tex_layouts,
                &mut rs.mem_bars,
                &mut rs.img_bars,
                res_id,
                &th.tex,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                st,
            );
            flush_barriers(&mut rec, &mut rs.mem_bars, &mut rs.img_bars, st);
            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(0)
                        .base_array_layer(0)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: th.tex.width,
                    height: th.tex.height,
                    depth: 1,
                });
            rec.copy_image_to_buffer(
                th.tex.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                sb.buffer,
                &[region],
            );
            push_mem_barrier(
                &mut rs.mem_bars,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            );
            let restore = if prev != vk::ImageLayout::UNDEFINED {
                prev
            } else if th.can_sample {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::GENERAL
            };
            queue_tex_transition(
                &mut rec,
                &mut rs.tex_layouts,
                &mut rs.mem_bars,
                &mut rs.img_bars,
                res_id,
                &th.tex,
                restore,
                st,
            );
            flush_barriers(&mut rec, &mut rs.mem_bars, &mut rs.img_bars, st);
            if rec.submit_and_wait_timeout(10_000_000_000).is_ok() && !sb.mapped.is_null() {
                let data = unsafe { std::slice::from_raw_parts(sb.mapped, bytes) };
                if let Some(bpp) = diag_fmt_bpp(th.tex.format) {
                    let stats = diag_analyze_buf(th.tex.format, th.tex.width, th.tex.height, bpp, data);
                    let kind = if is_bake { "bake" } else { "rt" };
                    let png_name = format!(
                        "{tag}_{kind}{idx:02}_{res_id:x}_{}x{}_{:?}.png",
                        th.tex.width, th.tex.height, th.tex.format
                    );
                    diag_save_tex_png(&diag.dir.join(&png_name), th.tex.format, th.tex.width, th.tex.height, bpp, data);
                    summary.push(format!(
                        "[{idx:02}] {kind} res={res_id:#x} {}x{} {:?} ({lbl}) -> {stats} png={png_name}",
                        th.tex.width, th.tex.height, th.tex.format
                    ));
                    if is_bake && th.tex.width == 2048 && th.tex.mip_levels >= 5 {
                        for mip in 1u32..=4 {
                            let mw = (th.tex.width >> mip).max(1);
                            let mh = (th.tex.height >> mip).max(1);
                            let mbytes = (mw as usize) * (mh as usize) * (bpp as usize);
                            if mbytes == 0 || mbytes > sb.capacity {
                                continue;
                            }
                            let Ok(mut mrec) = rs.ring.begin() else { break };
                            rs.mem_bars.clear();
                            rs.img_bars.clear();
                            queue_tex_transition(
                                &mut mrec,
                                &mut rs.tex_layouts,
                                &mut rs.mem_bars,
                                &mut rs.img_bars,
                                res_id,
                                &th.tex,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                st,
                            );
                            flush_barriers(&mut mrec, &mut rs.mem_bars, &mut rs.img_bars, st);
                            let mreg = vk::BufferImageCopy::default()
                                .buffer_offset(0)
                                .image_subresource(
                                    vk::ImageSubresourceLayers::default()
                                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                                        .mip_level(mip)
                                        .base_array_layer(0)
                                        .layer_count(1),
                                )
                                .image_extent(vk::Extent3D {
                                    width: mw,
                                    height: mh,
                                    depth: 1,
                                });
                            mrec.copy_image_to_buffer(
                                th.tex.image,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                sb.buffer,
                                &[mreg],
                            );
                            push_mem_barrier(
                                &mut rs.mem_bars,
                                vk::PipelineStageFlags2::TRANSFER,
                                vk::AccessFlags2::TRANSFER_WRITE,
                                vk::PipelineStageFlags2::HOST,
                                vk::AccessFlags2::HOST_READ,
                            );
                            queue_tex_transition(
                                &mut mrec,
                                &mut rs.tex_layouts,
                                &mut rs.mem_bars,
                                &mut rs.img_bars,
                                res_id,
                                &th.tex,
                                restore,
                                st,
                            );
                            flush_barriers(&mut mrec, &mut rs.mem_bars, &mut rs.img_bars, st);
                            if mrec.submit_and_wait_timeout(10_000_000_000).is_ok()
                                && !sb.mapped.is_null()
                            {
                                let mdata =
                                    unsafe { std::slice::from_raw_parts(sb.mapped, mbytes) };
                                let mstats =
                                    diag_analyze_buf(th.tex.format, mw, mh, bpp, mdata);
                                let mpng = format!(
                                    "{tag}_bake{idx:02}_{res_id:x}_m{mip}_{mw}x{mh}.png"
                                );
                                diag_save_tex_png(
                                    &diag.dir.join(&mpng),
                                    th.tex.format,
                                    mw,
                                    mh,
                                    bpp,
                                    mdata,
                                );
                                summary.push(format!(
                                    "[{idx:02}.m{mip}] bake res={res_id:#x} {mw}x{mh} {:?} ({lbl}) -> {mstats} png={mpng}",
                                    th.tex.format
                                ));
                            }
                        }
                    }
                } else {
                    let nz_bytes = data.iter().filter(|&&b| b != 0).count();
                    let pct = (nz_bytes as f64) * 100.0 / (bytes as f64);
                    let kind = if is_bake { "bake" } else { "rt" };
                    summary.push(format!(
                        "[{idx:02}] {kind} res={res_id:#x} {}x{} {:?} ({lbl}) -> raw_nz_bytes={nz_bytes}/{bytes} ({pct:.1}%)",
                        th.tex.width, th.tex.height, th.tex.format
                    ));
                }
            }
        }
        destroy_staging_buffer(&st.backend.device, sb);
        let _ = std::fs::write(diag.dir.join(format!("{tag}_targets.txt")), summary.join("\n"));
        tracing::info!(tag, frame, "[vk-diag] frame forensics written");
    }

    struct NeutralGreyTex {
        dev: Arc<victory_vulkan::VulkanDevice>,
        _tex: VulkanTexture,
        array_view: vk::ImageView,
        desc_2d: [u8; 64],
        desc_2d_array: [u8; 64],
    }
    impl Drop for NeutralGreyTex {
        fn drop(&mut self) {
            unsafe {
                self.dev.device.destroy_image_view(self.array_view, None);
            }
        }
    }

    fn create_neutral_grey_tex(
        dev: Arc<victory_vulkan::VulkanDevice>,
        heap: &DescriptorBufferHeap,
        ring: &mut CommandRing,
    ) -> Option<NeutralGreyTex> {
        let tex = VulkanTexture::new_2d(
            dev.clone(),
            1,
            1,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        )
        .ok()?;
        let sub = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let array_view = tex
            .create_subresource_view(
                vk::ImageViewType::TYPE_2D_ARRAY,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageAspectFlags::COLOR,
                sub,
            )
            .ok()?;
        let init_ok = (|| -> Option<()> {
            let mut rec = ring.begin().ok()?;
            rec.image_barrier(
                tex.image,
                sub,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            let grey = vk::ClearColorValue {
                float32: [128.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0, 1.0],
            };
            // SAFETY: `tex.image` is a live 1x1 R8G8B8A8_UNORM image in TRANSFER_DST_OPTIMAL.
            unsafe {
                dev.device.cmd_clear_color_image(
                    rec.raw(),
                    tex.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &grey,
                    &[sub],
                );
            }
            rec.image_barrier(
                tex.image,
                sub,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
            rec.submit_and_wait_timeout(5_000_000_000).ok()?;
            Some(())
        })()
        .is_some();
        if !init_ok {
            unsafe { dev.device.destroy_image_view(array_view, None) };
            return None;
        }
        let Ok(desc_2d) = heap.encode_image_descriptor(
            vk::DescriptorType::SAMPLED_IMAGE,
            tex.view,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        ) else {
            unsafe { dev.device.destroy_image_view(array_view, None) };
            return None;
        };
        let Ok(desc_2d_array) = heap.encode_image_descriptor(
            vk::DescriptorType::SAMPLED_IMAGE,
            array_view,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        ) else {
            unsafe { dev.device.destroy_image_view(array_view, None) };
            return None;
        };
        Some(NeutralGreyTex {
            dev,
            _tex: tex,
            array_view,
            desc_2d,
            desc_2d_array,
        })
    }

    struct BridgeState {
        backend: VulkanBackend,
        desc_heap: Option<DescriptorBufferHeap>,
        samp_heap: Option<DescriptorBufferHeap>,
        neutral_grey: Option<NeutralGreyTex>,
        /// Main merge/save `VkPipelineCache` (externally synchronized; ONLY touched by saver/shutdown).
        pipeline_cache: Option<Mutex<PipelineCache>>,
        /// Shared `VkPipelineCache` for fast `<96 KB` CS, graphics, and RT helper builds (never `dstCache`).
        fast_pipeline_cache: Option<PipelineCache>,
        /// Per-worker `VkPipelineCache` handles for `pso_slow` threads (eliminates driver lock contention).
        pso_slow_caches: Vec<Arc<Mutex<PipelineCache>>>,
        cache_save_lock: Mutex<()>,
        cache_save_signal: Option<Arc<(Mutex<CacheSaveReq>, std::sync::Condvar)>>,
        cmd_ring: Mutex<Option<RingState>>,
        completions: Option<Arc<CompletionHub>>,
        swapchain: Mutex<Option<VulkanSwapchain>>,
        compositor: Mutex<Option<PlaneCompositor>>,
        depth_blitter: Mutex<Option<DepthPlaneBlitter>>,
        ambient_filter: Mutex<Option<IndirectLightFilter>>,
        indirect_clamper: Option<IndirectClamper>,
        aux_strides: Option<MappedBdaBuffer>,
        aux_memory_dir: Option<MappedBdaBuffer>,
        aux_faults: Option<MappedBdaBuffer>,
        aux_rt_table: Option<MappedBdaBuffer>,
        aux_rt_counts: Option<MappedBdaBuffer>,
        aux_scratch: Option<MappedBdaBuffer>,
        mem_dir: Mutex<VkMemDir>,
        mem_dir_writable: Box<[AtomicU64]>,
        pending_structure_extents: Mutex<Vec<(u64, u64)>>,
        code_table_pool: Mutex<CodeTablePool>,
        cbv_ring: Option<MappedBdaBuffer>,
        cbv_half: AtomicUsize,
        cbv_cursors: [AtomicU64; 2],
        pso_fast_tx: Option<SyncSender<PsoJob>>,
        pso_gfx_tx: Option<SyncSender<PsoJob>>,
        pso_slow_tx: Option<SyncSender<PsoJob>>,
        pso_slow_pending: Arc<AtomicUsize>,
        gate_rt_on_pso: bool,
        cache_dir: Option<PathBuf>,
        max_host_bytes: u64,
        max_tex_bytes: u64,
        exec_shadow_compute: bool,
        bypass_d3d12: bool,
        sync_every_batch: bool,
        skip_3d_compute: bool,
        skip_3d_draw: bool,
        skip_3d_all: bool,
        skip_draw_uav: bool,
        validate_shaders_in_bypass: bool,
        needs_pso_key: bool,
        diag: Option<DiagState>,
        seen_shaders: Mutex<HashSet<String>>,
        seen_psos: Mutex<HashSet<usize>>,
        /// Live retained `VulkanPipeline` registry ready for `CommandRecorder` execution.
        pipelines: RwLock<HashMap<usize, Arc<CachedPipeline>>>,
        /// Retired pipelines kept alive until their last-submitted GPU timeline value completes.
        retire_psos: Mutex<Vec<(u64, Arc<CachedPipeline>)>>,
        /// Per-HostList pooled Vulkan command IR + flat arenas (cleared on reset, recycled on submit).
        cmd_lists: Mutex<CmdListPool>,
        /// Live zero-copy `VK_EXT_external_memory_host` regions keyed by aligned guest base (O(log N) range lookup).
        regions: RwLock<BTreeMap<usize, (usize, Arc<HostImportRegion>)>>,
        /// Bounded negative cache of 64 KiB pages whose `register_host_memory` failed (evicted per-range on `VirtualFree`).
        failed_host_imports: RwLock<HashSet<usize>>,
        /// Bounded generation-scoped negative cache of `SLOT_FAULTS` 64 KiB pages proved unmapped/failed.
        fault_neg_cache: Mutex<(u64, HashSet<u32>)>,
        /// Append-only pool of `HOST_VISIBLE | HOST_COHERENT | BDA` chunks (system RAM, 0 VRAM,
        /// never shrunk/relocated) backing `MEM_MAPPED` (`xmem`) shadow slices.
        mapped_slabs: RwLock<Vec<Arc<MappedBdaBuffer>>>,
        mapped_slab_alloc: Mutex<MappedSlabAlloc>,
        sparse_pool: Option<Arc<SparseMemoryPool>>,
        sparse_wc_mb: usize,
        has_sparse_wc: AtomicBool,
        sparse_init_in_flight: AtomicUsize,
        slab_uploads: Mutex<SlabUploadQueue>,
        slab_uploads_pending: AtomicBool,
        /// Leaf-locked chunked staging pool for asynchronous texture uploads (0 VRAM).
        tex_staging: Mutex<TexStagingPool>,
        tex_uploads_pending: AtomicBool,
        sync_tex_uploads_pending: AtomicBool,
        tex_promotes_pending: AtomicBool,
        last_tex_upload_seq: AtomicU64,
        /// Guest base -> non-overlapping slice inside `mapped_slabs`.
        mapped_shadows: RwLock<BTreeMap<usize, MappedShadow>>,
        has_private_shadows: AtomicBool,
        new_or_dirty_shadows: Mutex<Vec<usize>>,
        new_or_dirty_pending: AtomicBool,
        freeing_gen: AtomicU64,
        /// Cross-boundary / wider slices inside `mapped_slabs`
        /// (allocated on exact requested bounds without merging neighbors, preventing O(N^2) slab growth).
        wide_shadows: RwLock<Vec<WideShadow>>,
        wide_shadows_len: AtomicUsize,
        wide_shadows_dirty: AtomicBool,
        wsync_scratch: Mutex<WsyncScratch>,
        /// 64 KiB page indices (`va >> 16`) written by the GPU (UAV / CopyBuffer dst) inside
        /// `mapped_slab` so CPU-to-slab refreshes never clobber GPU outputs.
        gpu_written_mapped: RwLock<HashSet<usize>>,
        mapped_shadow_bytes: AtomicU64,
        vram_shadow_bytes: AtomicU64,
        /// Deduplicated `VkSampler` cache keyed by raw D3D12 sampler words (avoids 4K sampler limit).
        sampler_cache: Mutex<HashMap<[u32; 13], vk::Sampler>>,
        /// Lightweight texture metadata registered on `hand_out_resource` (zero VRAM until bound).
        tex_meta: RwLock<HashMap<usize, RawTexMeta>>,
        /// Lazily materialized real `VulkanTexture`s keyed by guest resource pointer.
        textures: RwLock<HashMap<usize, MirroredTex>>,
        /// Lock-free bitset indicating whether descriptor `slot` is tracked in `tex_slot_index`.
        tex_slot_bits: Box<[AtomicU64]>,
        /// Bidirectional index of `slot <-> (res_id, srv_desc)` for partial-mip refresh and safe LRU eviction.
        tex_slot_index: Mutex<TexSlotIndex>,
        /// Colour UAV twins for depth/depth-stencil textures written by compute shaders.
        depth_twins: RwLock<HashMap<usize, DepthUavTwins>>,
        /// Texture IDs that have ever had a `STORAGE_IMAGE` descriptor written (for bindless UAV init).
        uav_desc_seen: RwLock<HashSet<usize>>,
        /// Newly UAV-bound texture IDs awaiting initial `UNDEFINED -> GENERAL` layout transition.
        pending_uav_inits: Mutex<Vec<usize>>,
        pending_uav_inits_flag: AtomicBool,
        /// Retired textures kept alive until their last-submitted GPU timeline value completes.
        retire_texs: Mutex<Vec<(u64, MirroredTex)>>,
        /// Retired depth UAV twins kept alive until their last-submitted GPU timeline value completes.
        retire_depth_twins: Mutex<Vec<(u64, DepthUavTwins)>>,
        /// Retired zero-copy host import regions kept alive until their last-submitted GPU work completes.
        retire_regions: Mutex<Vec<(u64, Arc<HostImportRegion>)>>,
        last_submit_seq: AtomicU64,
        last_completed_seq: AtomicU64,
        hwnd_surface_ok: AtomicBool,
        last_rendered_rt: std::sync::atomic::AtomicUsize,
        last_air_trans: std::sync::atomic::AtomicUsize,
        last_present_base: std::sync::atomic::AtomicUsize,
        prev_present_base: std::sync::atomic::AtomicUsize,
        // Live telemetry counters
        shaders_ok: AtomicU64,
        shaders_err: AtomicU64,
        modules_ok: AtomicU64,
        modules_err: AtomicU64,
        cache_hits: AtomicU64,
        compile_us: AtomicU64,
        pso_compute_queued: AtomicU64,
        pso_compute_ok: AtomicU64,
        pso_compute_err: AtomicU64,
        pso_mesh_ok: AtomicU64,
        pso_mesh_err: AtomicU64,
        pso_graphics_ok: AtomicU64,
        pso_graphics_err: AtomicU64,
        pso_cache_dirty: AtomicU64,
        pso_build_us: AtomicU64,
        mem_regions_ok: AtomicU64,
        mem_regions_err: AtomicU64,
        mem_bytes_live: AtomicU64,
        mem_bytes_total: AtomicU64,
        mem_import_us: AtomicU64,
        mem_freed: AtomicU64,
        tex_created_ok: AtomicU64,
        tex_created_err: AtomicU64,
        tex_cap_drops: AtomicU64,
        tex_evictions: AtomicU64,
        tex_mip_refreshes: AtomicU64,
        tex_bytes_live: AtomicU64,
        non_rt_tex_bytes_live: AtomicU64,
        cbv_writes_ok: AtomicU64,
        sampler_writes_ok: AtomicU64,
        tex_srv_writes_ok: AtomicU64,
        tex_uav_writes_ok: AtomicU64,
        buf_srv_writes_ok: AtomicU64,
        buf_uav_writes_ok: AtomicU64,
        uav_loc_vram: AtomicU64,
        uav_loc_host: AtomicU64,
        uav_loc_reg: AtomicU64,
        cmd_submits_ok: AtomicU64,
        vk_cmds_recorded: AtomicU64,
        vk_clears_ok: AtomicU64,
        vk_copies_ok: AtomicU64,
        vk_draws_ok: AtomicU64,
        vk_mesh_draws_ok: AtomicU64,
        vk_dispatches_ready: AtomicU64,
        vk_dispatches_exec: AtomicU64,
        vk_presents_ok: AtomicU64,
        tex_uploads_ok: AtomicU64,
        skip_draw_pso: AtomicU64,
        skip_draw_rt: AtomicU64,
        skip_draw_bda: AtomicU64,
        skip_draw_vb: AtomicU64,
        skip_disp_pso: AtomicU64,
        skip_disp_bda: AtomicU64,
        vk_pass_merges: AtomicU64,
        vk_ambient_ok: AtomicU64,
        vk_rec_us: AtomicU64,
        vk_submit_us: AtomicU64,
        vk_upload_us: AtomicU64,
        vk_upload_flushes: AtomicU64,
        vk_present_us: AtomicU64,
        vk_wait_us: AtomicU64,
        vk_wait_present_us: AtomicU64,
        vk_wait_readback_us: AtomicU64,
        vk_wait_upload_us: AtomicU64,
        vk_wait_comp_us: AtomicU64,
        vk_wait_comp_calls: AtomicU64,
        vk_hub_drain_us: AtomicU64,
        vk_barriers_emitted: AtomicU64,
        vk_barriers_saved: AtomicU64,
        vk_img_barriers_emitted: AtomicU64,
        vk_barrier_calls: AtomicU64,
        vk_preimport_us: AtomicU64,
        vk_submit_prep_us: AtomicU64,
        vk_watch_sync_us: AtomicU64,
        vk_wsync_regions: AtomicU64,
        vk_wsync_need_watch: AtomicU64,
        vk_wsync_unwatched: AtomicU64,
        vk_wsync_pages: AtomicU64,
        vk_wsync_copy_us: AtomicU64,
        vk_wsync_stage_wait_us: AtomicU64,
        vk_readback_waits: AtomicU64,
        last_report_frame: AtomicU64,
        last_report_ms: AtomicU64,
        last_cache_save_ms: AtomicU64,
        last_saved_pso_count: AtomicU64,
        last_saved_cache_bytes: AtomicU64,
    }

    static BRIDGE: OnceLock<Option<BridgeState>> = OnceLock::new();

    fn get() -> Option<&'static BridgeState> {
        if mode() == Mode::D3d12 {
            return None;
        }
        BRIDGE
            .get_or_init(|| {
                let m = mode();
                match VulkanBackend::new(65_536) {
                    Ok(backend) => {
                        let c = &backend.device.caps;
                        let (maj, min, pat) = DxilConverter::api_version();
                        let desc_heap = if c.has_descriptor_buffer {
                            let ty = if c.has_mutable_descriptor_type {
                                vk::DescriptorType::MUTABLE_EXT
                            } else {
                                vk::DescriptorType::STORAGE_BUFFER
                            };
                            let mut made = None;
                            for slots in [2_097_152u32, 1_048_576, 524_288, 262_144, 65_536] {
                                match DescriptorBufferHeap::new(backend.device.clone(), ty, slots) {
                                    Ok(h) => {
                                        made = Some(h);
                                        break;
                                    }
                                    Err(e) if slots == 65_536 => {
                                        tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan] Resource DescriptorBufferHeap init failed");
                                    }
                                    Err(_) => {}
                                }
                            }
                            made
                        } else {
                            None
                        };
                        let samp_heap = if c.has_descriptor_buffer {
                            match DescriptorBufferHeap::new(
                                backend.device.clone(),
                                vk::DescriptorType::SAMPLER,
                                2048,
                            ) {
                                Ok(h) => Some(h),
                                Err(e) => {
                                    tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan] Sampler DescriptorBufferHeap init failed");
                                    None
                                }
                            }
                        } else {
                            None
                        };
                        let cache_dir = std::env::var_os("VICTORY_VK_CACHE_DIR").map(PathBuf::from);
                        if let Some(dir) = &cache_dir {
                            let _ = std::fs::create_dir_all(dir);
                        }
                        let initial_cache_bytes = cache_dir
                            .as_ref()
                            .and_then(|dir| std::fs::read(dir.join("vk-pipeline-cache.bin")).ok());
                        let initial_cache_len =
                            initial_cache_bytes.as_ref().map_or(0u64, |b| b.len() as u64);
                        // When a warm driver cache (>= 64 MiB, e.g. GTA 6's ~307 MiB cache) is
                        // already on disk, avoid duplicating it across 10 separate VkPipelineCache
                        // instances (10 x 307 MiB = 3.07 GiB host commit): seed ONLY
                        // `fast_pipeline_cache`, share it safely across all PSO workers, and keep
                        // `pipeline_cache` empty until genuinely new binaries grow `data_size()`.
                        let warm_single_cache = initial_cache_len >= (64 << 20);
                        let pipeline_cache = PipelineCache::new(
                            backend.device.clone(),
                            if warm_single_cache {
                                None
                            } else {
                                initial_cache_bytes.as_deref()
                            },
                        )
                        .ok()
                        .map(Mutex::new);
                        let fast_pipeline_cache = PipelineCache::new(
                            backend.device.clone(),
                            initial_cache_bytes.as_deref(),
                        )
                        .ok();
                        let max_mb: u64 = std::env::var("VICTORY_VK_MAX_MEM_MB")
                            .ok()
                            .and_then(|s| s.trim().parse().ok())
                            .unwrap_or(8192);
                        let max_tex_mb: u64 = std::env::var("VICTORY_VK_MAX_TEX_MB")
                            .ok()
                            .and_then(|s| s.trim().parse().ok())
                            .unwrap_or(if m == Mode::Vulkan { 4096 } else { 256 });
                        let exec_shadow_compute = std::env::var("VICTORY_VK_EXEC_COMPUTE")
                            .is_ok_and(|v| v == "1");
                        let vb_staging = create_staging_buffer(
                            &backend.device,
                            64 << 20,
                            vk::BufferUsageFlags::VERTEX_BUFFER
                                | vk::BufferUsageFlags::INDEX_BUFFER
                                | vk::BufferUsageFlags::INDIRECT_BUFFER,
                        );
                        let readback = create_staging_buffer(
                            &backend.device,
                            8 << 20,
                            vk::BufferUsageFlags::TRANSFER_DST,
                        )
                        .map(Arc::new);
                        let stencil_scratch = if m == Mode::Vulkan {
                            create_staging_buffer(
                                &backend.device,
                                8 << 20,
                                vk::BufferUsageFlags::TRANSFER_SRC
                                    | vk::BufferUsageFlags::TRANSFER_DST,
                            )
                        } else {
                            None
                        };
                        let indirect_scratch = if m == Mode::Vulkan {
                            create_device_local_bda_buffer(backend.device.clone(), 8 << 20)
                                .or_else(|| create_mapped_bda_buffer(backend.device.clone(), 8 << 20))
                        } else {
                            None
                        };
                        let indirect_clamper = if m == Mode::Vulkan {
                            match IndirectClamper::new(backend.device.clone()) {
                                Ok(c) => Some(c),
                                Err(e) => {
                                    tracing::warn!(
                                        error = %format!("{e:#}"),
                                        "[victory-vulkan] IndirectClamper init failed; indirect draws unclamped"
                                    );
                                    None
                                }
                            }
                        } else {
                            None
                        };
                        let mut cmd_ring = CommandRing::with_slots(backend.device.clone(), 192).ok().map(
                            |ring| RingState {
                                ring,
                                tex_layouts: HashMap::new(),
                                vb_staging,
                                vb_overflow_active: None,
                                in_flight_vb_overflow: Vec::new(),
                                readback,
                                stencil_scratch,
                                zero_buf: None,
                                indirect_scratch,
                                indirect_cursor: 0,
                                indirect_half: 0,
                                rb_cursor: 0,
                                rb_half: 0,
                                vb_cursor: 0,
                                vb_half: 0,
                                prev_present_seq: 0,
                                pending_promotes: Vec::with_capacity(16),
                                in_flight_upload_texs: Vec::with_capacity(64),
                                dirty_gpu_write: false,
                                dirty_compute_sync: false,
                                profiler: GpuProfiler::new_if_enabled(backend.device.clone()),
                                breadcrumbs: GpuBreadcrumbs::new_if_enabled(backend.device.clone()),
                                mem_bars: Vec::with_capacity(16),
                                img_bars: Vec::with_capacity(64),
                                batch_bda_cache: HashMap::with_capacity(256),
                                batch_buf_cache: HashMap::with_capacity(128),
                                batch_tex_cache: HashMap::with_capacity(128),
                            },
                        );
                        let neutral_grey = if let (Some(heap), Some(rs)) =
                            (desc_heap.as_ref(), cmd_ring.as_mut())
                        {
                            create_neutral_grey_tex(backend.device.clone(), heap, &mut rs.ring)
                        } else {
                            None
                        };
                        let completions = cmd_ring.as_ref().map(|rs| {
                            let hub = Arc::new(CompletionHub::new(
                                backend.device.clone(),
                                rs.ring.timeline_semaphore(),
                            ));
                            CompletionHub::start_worker(&hub);
                            hub
                        });
                        // Synthetic victory-shader tables (zeroed HOST_VISIBLE | BDA):
                        // - aux_strides: 8 MiB SLOT_STRIDES + 8 MiB SLOT_VIEW_ADDRESSES (16 MiB)
                        // - aux_memory_dir: 16 MiB SLOT_MEMORY directory (MEMORY_PAGES * 8)
                        // - aux_faults: 16 KiB SLOT_FAULTS (MEMORY_FAULTS * 4)
                        // - aux_rt_table: 256 B SLOT_RT_TABLE (16 * 16 B, zeroed = no slots traced)
                        // - aux_rt_counts: ~92 KiB SLOT_RT_COUNTS (check modes)
                        // - aux_scratch: 1 MiB isolated scratch / null-view sentinel
                        let aux_strides = create_mapped_bda_buffer(backend.device.clone(), 16 << 20);
                        let aux_memory_dir = create_mapped_bda_buffer(
                            backend.device.clone(),
                            (victory_shader::emit::MEMORY_PAGES as usize) * 8,
                        );
                        let aux_faults = create_mapped_bda_buffer(
                            backend.device.clone(),
                            (victory_shader::emit::MEMORY_FAULTS as usize) * 4,
                        );
                        let aux_rt_table = create_mapped_bda_buffer(
                            backend.device.clone(),
                            (crate::rt::TOP_SLOTS * std::mem::size_of::<[u32; 4]>()).max(256),
                        );
                        let aux_rt_counts = create_mapped_bda_buffer(
                            backend.device.clone(),
                            (crate::rt::CHECK_BYTES as usize).max(4096),
                        );
                        let aux_scratch = create_mapped_bda_buffer(backend.device.clone(), 1 << 20);
                        // Reserve slot 999_999 (the top clamp index of victory-shader raw-memory
                        // page-table lookups) AND fixed slots `VK_MEMORY_VIEWS_BASE + 0` (missing/RO
                        // sentinel) and `VK_RT_VIEWS_BASE + 16` (`RT_LEAF_VIEW` fallback) as valid
                        // descriptors so unmapped raw accesses read zero without faulting.
                        if let (Some(heap), Some(scratch)) = (desc_heap.as_ref(), aux_scratch.as_ref())
                        {
                            if heap.slot_count > 999_999 {
                                let raw_sentinel = (heap.slot_count > (999_999 | VK_RAW_TWIN_BASE))
                                    .then_some(999_999 | VK_RAW_TWIN_BASE);
                                let _ = heap.write_storage_buffer_pair(
                                    999_999,
                                    raw_sentinel,
                                    scratch.bda,
                                    scratch.capacity as u64,
                                );
                            }
                            if heap.slot_count > VK_MEMORY_VIEWS_BASE {
                                let raw_zero = (heap.slot_count
                                    > (VK_MEMORY_VIEWS_BASE | VK_RAW_TWIN_BASE))
                                    .then_some(VK_MEMORY_VIEWS_BASE | VK_RAW_TWIN_BASE);
                                // Prefer true null descriptor (reads 0, drops stores via robustness2),
                                // falling back to zeroed scratch sentinel if unavailable.
                                if heap
                                    .write_storage_buffer_pair(
                                        VK_MEMORY_VIEWS_BASE,
                                        raw_zero,
                                        0,
                                        vk::WHOLE_SIZE,
                                    )
                                    .is_err()
                                {
                                    let _ = heap.write_storage_buffer_pair(
                                        VK_MEMORY_VIEWS_BASE,
                                        raw_zero,
                                        scratch.bda,
                                        scratch.capacity as u64,
                                    );
                                }
                            }
                            let leaf_slot = VK_RT_VIEWS_BASE + victory_shader::emit::RT_LEAF_VIEW;
                            if heap.slot_count > leaf_slot {
                                let raw_leaf = (heap.slot_count > (leaf_slot | VK_RAW_TWIN_BASE))
                                    .then_some(leaf_slot | VK_RAW_TWIN_BASE);
                                let _ = heap.write_storage_buffer_pair(
                                    leaf_slot,
                                    raw_leaf,
                                    scratch.bda,
                                    scratch.capacity as u64,
                                );
                            }
                        }
                        let cbv_ring =
                            create_mapped_bda_buffer_ex(backend.device.clone(), 256 << 20, false)
                                .or_else(|| {
                                    create_mapped_bda_buffer_ex(
                                        backend.device.clone(),
                                        128 << 20,
                                        false,
                                    )
                                });
                        let dev_local_bytes: u64 = (0..backend
                            .device
                            .memory_properties
                            .memory_heap_count as usize)
                            .filter_map(|i| {
                                let h = backend.device.memory_properties.memory_heaps[i];
                                (h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                                    && h.size >= (1 << 30))
                                    .then_some(h.size)
                            })
                            .sum();
                        let vram_slab_default_mb = if dev_local_bytes >= (7u64 << 30) {
                            256usize
                        } else {
                            0usize
                        };
                        let vram_slab_mb: usize = std::env::var("VICTORY_VK_VRAM_SLAB_MB")
                            .ok()
                            .and_then(|s| s.trim().parse().ok())
                            .unwrap_or(vram_slab_default_mb)
                            .min(4096);
                        // Sparse `DEVICE_LOCAL` WC promotion is opt-in via `VICTORY_VK_SPARSE_WC_MB`
                        // (default 0) because GTA 6's `WRITE_COMBINED` heaps include CPU-readback
                        // and placed-texture ranges that require GPU->CPU write-back for full
                        // visual coherence (`shadow.rs:4482`).
                        let sparse_wc_default_mb = 0usize;
                        let sparse_wc_mb: usize = std::env::var("VICTORY_VK_SPARSE_WC_MB")
                            .ok()
                            .and_then(|s| s.trim().parse().ok())
                            .unwrap_or(sparse_wc_default_mb)
                            .min(4096);
                        let sparse_pool = if m == Mode::Vulkan
                            && c.has_sparse_buffer
                            && sparse_wc_mb > 0
                        {
                            let vram_budget = sparse_wc_mb << 20;
                            let uav_reserve = 0usize;
                            match SparseMemoryPool::new(
                                backend.device.clone(),
                                vram_budget,
                                uav_reserve,
                            ) {
                                Ok(p) => {
                                    tracing::info!(
                                        sparse_wc_mb,
                                        uav_reserve_mb = uav_reserve >> 20,
                                        "[victory-vulkan] initialized sparse DEVICE_LOCAL VRAM pool for WC MEM_PRIVATE heaps"
                                    );
                                    Some(Arc::new(p))
                                }
                                Err(e) => {
                                    tracing::warn!(error = %e, "[victory-vulkan] SparseMemoryPool init failed; falling back to HostImportRegion");
                                    None
                                }
                            }
                        } else {
                            None
                        };
                        let vram_slab_chunk_mb: usize = std::env::var("VICTORY_VK_VRAM_SLAB_CHUNK_MB")
                            .ok()
                            .and_then(|s| s.trim().parse().ok())
                            .unwrap_or(132)
                            .clamp(64, 512);
                        let slab_chunk_mb: usize = std::env::var("VICTORY_VK_MAPPED_SLAB_CHUNK_MB")
                            .ok()
                            .and_then(|s| s.trim().parse().ok())
                            .unwrap_or(512)
                            .clamp(64, 2048);
                        let slab_max_mb: usize = std::env::var("VICTORY_VK_MAPPED_SLAB_MAX_MB")
                            .ok()
                            .and_then(|s| s.trim().parse().ok())
                            .unwrap_or(6144)
                            .clamp(slab_chunk_mb, 12288);
                        let mapped_slabs_init = Vec::with_capacity(16);
                        tracing::info!(
                            mode = ?m,
                            gpu = %c.device_name,
                            vulkan = %format!(
                                "{}.{}.{}",
                                vk::api_version_major(c.api_version),
                                vk::api_version_minor(c.api_version),
                                vk::api_version_patch(c.api_version)
                            ),
                            max_push_constants = c.max_push_constants_size,
                            host_align = c.min_imported_host_pointer_alignment,
                            desc_buf = c.has_descriptor_buffer,
                            desc_slots = desc_heap.as_ref().map_or(0, |h| h.slot_count),
                            desc_stride = c.max_resource_descriptor_size,
                            fast_ssbo = desc_heap.as_ref().map_or("none", |h| h.fast_ssbo_label()),
                            mesh_shader = c.has_mesh_shader,
                            accel_struct = c.has_acceleration_structure,
                            ray_query = c.has_ray_query,
                            as_desc_size = c.acceleration_structure_descriptor_size,
                            rt_scratch_align = c.min_acceleration_structure_scratch_offset_alignment,
                            dyn_render = c.has_dynamic_rendering,
                            win32_surf = c.has_win32_surface,
                            cmd_ring_slots = cmd_ring.as_ref().map_or(0, |r| r.ring.slot_count()),
                            dxil_spirv = %format!("{maj}.{min}.{pat}"),
                            max_host_mb = max_mb,
                            max_tex_mb,
                            bvh_no_hit = victory_shader::emit::bvh_no_hit(),
                            pipelined = is_pipelined(),
                            "[victory-vulkan] initialized native Vulkan bridge"
                        );
                        if m == Mode::Vulkan && !victory_shader::emit::bvh_no_hit() {
                            if c.has_acceleration_structure
                                && c.has_ray_query
                                && c.has_ray_traversal_primitive_culling
                            {
                                tracing::info!(
                                    rt_mode = ?crate::rt::mode(),
                                    "[victory-vulkan] VICTORY_BVH_NO_HIT=0: native Vulkan zero-copy SLOT_MEMORY + HW RT bridge enabled"
                                );
                            } else {
                                tracing::warn!(
                                    "[victory-vulkan] VICTORY_BVH_NO_HIT=0 without full Vulkan HW RT capabilities; only SLOT_MEMORY emulated walks can run"
                                );
                            }
                        }
                        let (pso_fast_tx, pso_fast_rx) = sync_channel::<PsoJob>(2048);
                        let (pso_gfx_tx, pso_gfx_rx) = sync_channel::<PsoJob>(4096);
                        let (pso_slow_tx, pso_slow_rx) = sync_channel::<PsoJob>(2048);
                        let worker_stack = std::env::var("VICTORY_WORKER_STACK_MB")
                            .ok()
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .unwrap_or(64)
                            .saturating_mul(1 << 20);
                        let pso_slow_default = if warm_single_cache { 3usize } else { 4usize };
                        let pso_slow_threads = std::env::var("VICTORY_VK_PSO_SLOW_THREADS")
                            .ok()
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .unwrap_or(pso_slow_default)
                            .clamp(1, 16);
                        let gate_rt_on_pso = std::env::var("VICTORY_VK_GATE_RT_ON_PSO")
                            .ok()
                            .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("false"));
                        let pso_slow_pending = Arc::new(AtomicUsize::new(0));
                        let pso_fast_rx = Arc::new(Mutex::new(pso_fast_rx));
                        for idx in 0..2 {
                            let rx = pso_fast_rx.clone();
                            let mut b = std::thread::Builder::new()
                                .name(format!("victory-vk-pso-cs-{idx}"));
                            if worker_stack > 0 {
                                b = b.stack_size(worker_stack);
                            }
                            let _ = b.spawn(move || {
                                loop {
                                    let job = rx.lock().ok().and_then(|r| r.recv().ok());
                                    let Some(job) = job else { break };
                                    run_pso_job(job, None);
                                }
                            });
                        }
                        let pso_gfx_rx = Arc::new(Mutex::new(pso_gfx_rx));
                        for idx in 0..3 {
                            let rx = pso_gfx_rx.clone();
                            let mut b = std::thread::Builder::new()
                                .name(format!("victory-vk-pso-gfx-{idx}"));
                            if worker_stack > 0 {
                                b = b.stack_size(worker_stack);
                            }
                            let _ = b.spawn(move || {
                                loop {
                                    let job = rx.lock().ok().and_then(|r| r.recv().ok());
                                    let Some(job) = job else { break };
                                    run_pso_job(job, None);
                                }
                            });
                        }
                        let pso_slow_rx = Arc::new(Mutex::new(pso_slow_rx));
                        let mut pso_slow_caches: Vec<Arc<Mutex<PipelineCache>>> =
                            Vec::with_capacity(if warm_single_cache { 0 } else { pso_slow_threads });
                        for idx in 0..pso_slow_threads {
                            let rx = pso_slow_rx.clone();
                            let worker_cache = if warm_single_cache {
                                None
                            } else {
                                PipelineCache::new(
                                    backend.device.clone(),
                                    initial_cache_bytes.as_deref(),
                                )
                                .ok()
                                .map(|c| Arc::new(Mutex::new(c)))
                            };
                            if let Some(ref wc) = worker_cache {
                                pso_slow_caches.push(Arc::clone(wc));
                            }
                            let mut b = std::thread::Builder::new()
                                .name(format!("victory-vk-pso-slow-{idx}"));
                            if worker_stack > 0 {
                                b = b.stack_size(worker_stack);
                            }
                            let _ = b.spawn(move || {
                                loop {
                                    let job = rx.lock().ok().and_then(|r| r.recv().ok());
                                    let Some(job) = job else { break };
                                    run_pso_job(job, worker_cache.as_deref());
                                }
                            });
                        }
                        drop(initial_cache_bytes);
                        let cache_save_signal = if cache_dir.is_some() && pipeline_cache.is_some() {
                            let sig = Arc::new((
                                Mutex::new(CacheSaveReq::default()),
                                std::sync::Condvar::new(),
                            ));
                            let sig_bg = Arc::clone(&sig);
                            let _ = std::thread::Builder::new()
                                .name("victory-vk-cache-save".into())
                                .spawn(move || {
                                    loop {
                                        let force = {
                                            let mut req = sig_bg
                                                .0
                                                .lock()
                                                .unwrap_or_else(|e| e.into_inner());
                                            if !req.wake {
                                                let (g, _) = sig_bg
                                                    .1
                                                    .wait_timeout(
                                                        req,
                                                        std::time::Duration::from_secs(10),
                                                    )
                                                    .unwrap_or_else(|e| e.into_inner());
                                                req = g;
                                            }
                                            req.wake = false;
                                            std::mem::take(&mut req.force_now)
                                        };
                                        let Some(st) = BRIDGE.get().and_then(|o| o.as_ref()) else {
                                            continue;
                                        };
                                        let dirty = st.pso_cache_dirty.load(Ordering::Acquire);
                                        let saved = st.last_saved_pso_count.load(Ordering::Acquire);
                                        if dirty <= saved {
                                            continue;
                                        }
                                        let now = crate::host::now_ms();
                                        let last = st.last_cache_save_ms.load(Ordering::Acquire);
                                        let slow_idle =
                                            st.pso_slow_pending.load(Ordering::Acquire) == 0;
                                        let should_save = force
                                            || (dirty.saturating_sub(saved) >= 16
                                                && now >= last.saturating_add(10_000))
                                            || (slow_idle && now >= last.saturating_add(2_000));
                                        if should_save {
                                            merge_and_save_pipeline_cache(st, false);
                                        }
                                    }
                                });
                            Some(sig)
                        } else {
                            None
                        };
                        let diag = std::env::var_os("VICTORY_VK_DIAG_DIR")
                            .filter(|v| !v.is_empty())
                            .map(|v| DiagState::new(PathBuf::from(v)));
                        let needs_pso_key = diag.is_some()
                            || cmd_ring
                                .as_ref()
                                .is_some_and(|rs| rs.profiler.is_some() || rs.breadcrumbs.is_some());
                        let tex_slot_words = desc_heap
                            .as_ref()
                            .map_or(0, |h| (h.slot_count as usize).div_ceil(64));
                        let tex_slot_bits: Box<[AtomicU64]> = (0..tex_slot_words)
                            .map(|_| AtomicU64::new(0))
                            .collect::<Vec<_>>()
                            .into_boxed_slice();
                        let mem_dir_words = (victory_shader::emit::MEMORY_PAGES as usize).div_ceil(64);
                        let mem_dir_writable: Box<[AtomicU64]> = (0..mem_dir_words)
                            .map(|_| AtomicU64::new(0))
                            .collect::<Vec<_>>()
                            .into_boxed_slice();
                        let mut slab_uploads_init = SlabUploadQueue::default();
                        if m == Mode::Vulkan {
                            for _ in 0..SLAB_STAGE_PREWARM {
                                if let Some(chunk) = create_mapped_bda_buffer_ex(
                                    backend.device.clone(),
                                    SLAB_STAGE_CHUNK,
                                    false,
                                ) {
                                    slab_uploads_init.free.push(Arc::new(chunk));
                                }
                            }
                        }
                        Some(BridgeState {
                            backend,
                            desc_heap,
                            samp_heap,
                            neutral_grey,
                            pipeline_cache,
                            fast_pipeline_cache,
                            pso_slow_caches,
                            cache_save_lock: Mutex::new(()),
                            cache_save_signal,
                            cmd_ring: Mutex::new(cmd_ring),
                            completions,
                            swapchain: Mutex::new(None),
                            compositor: Mutex::new(None),
                            depth_blitter: Mutex::new(None),
                            ambient_filter: Mutex::new(None),
                            indirect_clamper,
                            aux_strides,
                            aux_memory_dir,
                            aux_faults,
                            aux_rt_table,
                            aux_rt_counts,
                            aux_scratch,
                            mem_dir: Mutex::new(VkMemDir::default()),
                            mem_dir_writable,
                            pending_structure_extents: Mutex::new(Vec::new()),
                            code_table_pool: Mutex::new(CodeTablePool::new()),
                            cbv_ring,
                            cbv_half: AtomicUsize::new(0),
                            cbv_cursors: [AtomicU64::new(0), AtomicU64::new(0)],
                            pso_fast_tx: Some(pso_fast_tx),
                            pso_gfx_tx: Some(pso_gfx_tx),
                            pso_slow_tx: Some(pso_slow_tx),
                            pso_slow_pending,
                            gate_rt_on_pso,
                            cache_dir,
                            max_host_bytes: max_mb << 20,
                            max_tex_bytes: max_tex_mb << 20,
                            exec_shadow_compute,
                            bypass_d3d12: m == Mode::Vulkan
                                && std::env::var("VICTORY_VK_BYPASS_D3D12")
                                    .ok()
                                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
                            sync_every_batch: std::env::var("VICTORY_VK_SYNC_EVERY_BATCH")
                                .ok()
                                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
                            skip_3d_compute: std::env::var("VICTORY_VK_SKIP_3D_COMPUTE")
                                .ok()
                                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
                            skip_3d_draw: std::env::var("VICTORY_VK_SKIP_3D_DRAW")
                                .ok()
                                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
                            skip_3d_all: std::env::var("VICTORY_VK_EXEC_3D")
                                .ok()
                                .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false")),
                            skip_draw_uav: std::env::var("VICTORY_VK_SKIP_DRAW_UAV")
                                .ok()
                                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
                            validate_shaders_in_bypass: std::env::var("VICTORY_VK_VALIDATE_SHADERS")
                                .ok()
                                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
                            needs_pso_key,
                            diag,
                            seen_shaders: Mutex::new(HashSet::new()),
                            seen_psos: Mutex::new(HashSet::new()),
                            pipelines: RwLock::new(HashMap::new()),
                            retire_psos: Mutex::new(Vec::new()),
                            cmd_lists: Mutex::new(CmdListPool::default()),
                            regions: RwLock::new(BTreeMap::new()),
                            failed_host_imports: RwLock::new(HashSet::new()),
                            fault_neg_cache: Mutex::new((0, HashSet::new())),
                            mapped_slabs: RwLock::new(mapped_slabs_init),
                            mapped_slab_alloc: Mutex::new(MappedSlabAlloc {
                                vram_chunks: Vec::new(),
                                vram_used: 0,
                                vram_max_bytes: vram_slab_mb << 20,
                                vram_chunk_bytes: vram_slab_chunk_mb << 20,
                                host_chunks: Vec::new(),
                                host_used: 0,
                                max_bytes: slab_max_mb << 20,
                                chunk_bytes: slab_chunk_mb << 20,
                            }),
                            sparse_pool,
                            sparse_wc_mb,
                            has_sparse_wc: AtomicBool::new(false),
                            sparse_init_in_flight: AtomicUsize::new(0),
                            slab_uploads: Mutex::new(slab_uploads_init),
                            slab_uploads_pending: AtomicBool::new(false),
                            tex_staging: Mutex::new(TexStagingPool::new()),
                            tex_uploads_pending: AtomicBool::new(false),
                            sync_tex_uploads_pending: AtomicBool::new(false),
                            tex_promotes_pending: AtomicBool::new(false),
                            last_tex_upload_seq: AtomicU64::new(0),
                            mapped_shadows: RwLock::new(BTreeMap::new()),
                            has_private_shadows: AtomicBool::new(false),
                            new_or_dirty_shadows: Mutex::new(Vec::with_capacity(64)),
                            new_or_dirty_pending: AtomicBool::new(false),
                            freeing_gen: AtomicU64::new(0),
                            wide_shadows: RwLock::new(Vec::new()),
                            wide_shadows_len: AtomicUsize::new(0),
                            wide_shadows_dirty: AtomicBool::new(false),
                            wsync_scratch: Mutex::new(WsyncScratch::default()),
                            gpu_written_mapped: RwLock::new(HashSet::new()),
                            mapped_shadow_bytes: AtomicU64::new(0),
                            vram_shadow_bytes: AtomicU64::new(0),
                            sampler_cache: Mutex::new(HashMap::new()),
                            tex_meta: RwLock::new(HashMap::new()),
                            textures: RwLock::new(HashMap::new()),
                            tex_slot_bits,
                            tex_slot_index: Mutex::new(TexSlotIndex::default()),
                            depth_twins: RwLock::new(HashMap::new()),
                            uav_desc_seen: RwLock::new(HashSet::new()),
                            pending_uav_inits: Mutex::new(Vec::new()),
                            pending_uav_inits_flag: AtomicBool::new(false),
                            retire_texs: Mutex::new(Vec::new()),
                            retire_depth_twins: Mutex::new(Vec::new()),
                            retire_regions: Mutex::new(Vec::new()),
                            last_submit_seq: AtomicU64::new(0),
                            last_completed_seq: AtomicU64::new(0),
                            hwnd_surface_ok: AtomicBool::new(false),
                            last_rendered_rt: std::sync::atomic::AtomicUsize::new(0),
                            last_air_trans: std::sync::atomic::AtomicUsize::new(0),
                            last_present_base: std::sync::atomic::AtomicUsize::new(0),
                            prev_present_base: std::sync::atomic::AtomicUsize::new(0),
                            shaders_ok: AtomicU64::new(0),
                            shaders_err: AtomicU64::new(0),
                            modules_ok: AtomicU64::new(0),
                            modules_err: AtomicU64::new(0),
                            cache_hits: AtomicU64::new(0),
                            compile_us: AtomicU64::new(0),
                            pso_compute_queued: AtomicU64::new(0),
                            pso_compute_ok: AtomicU64::new(0),
                            pso_compute_err: AtomicU64::new(0),
                            pso_mesh_ok: AtomicU64::new(0),
                            pso_mesh_err: AtomicU64::new(0),
                            pso_graphics_ok: AtomicU64::new(0),
                            pso_graphics_err: AtomicU64::new(0),
                            pso_cache_dirty: AtomicU64::new(0),
                            pso_build_us: AtomicU64::new(0),
                            mem_regions_ok: AtomicU64::new(0),
                            mem_regions_err: AtomicU64::new(0),
                            mem_bytes_live: AtomicU64::new(0),
                            mem_bytes_total: AtomicU64::new(0),
                            mem_import_us: AtomicU64::new(0),
                            mem_freed: AtomicU64::new(0),
                            tex_created_ok: AtomicU64::new(0),
                            tex_created_err: AtomicU64::new(0),
                            tex_cap_drops: AtomicU64::new(0),
                            tex_evictions: AtomicU64::new(0),
                            tex_mip_refreshes: AtomicU64::new(0),
                            tex_bytes_live: AtomicU64::new(0),
                            non_rt_tex_bytes_live: AtomicU64::new(0),
                            cbv_writes_ok: AtomicU64::new(0),
                            sampler_writes_ok: AtomicU64::new(0),
                            tex_srv_writes_ok: AtomicU64::new(0),
                            tex_uav_writes_ok: AtomicU64::new(0),
                            buf_srv_writes_ok: AtomicU64::new(0),
                            buf_uav_writes_ok: AtomicU64::new(0),
                            uav_loc_vram: AtomicU64::new(0),
                            uav_loc_host: AtomicU64::new(0),
                            uav_loc_reg: AtomicU64::new(0),
                            cmd_submits_ok: AtomicU64::new(0),
                            vk_cmds_recorded: AtomicU64::new(0),
                            vk_clears_ok: AtomicU64::new(0),
                            vk_copies_ok: AtomicU64::new(0),
                            vk_draws_ok: AtomicU64::new(0),
                            vk_mesh_draws_ok: AtomicU64::new(0),
                            vk_dispatches_ready: AtomicU64::new(0),
                            vk_dispatches_exec: AtomicU64::new(0),
                            vk_presents_ok: AtomicU64::new(0),
                            tex_uploads_ok: AtomicU64::new(0),
                            skip_draw_pso: AtomicU64::new(0),
                            skip_draw_rt: AtomicU64::new(0),
                            skip_draw_bda: AtomicU64::new(0),
                            skip_draw_vb: AtomicU64::new(0),
                            skip_disp_pso: AtomicU64::new(0),
                            skip_disp_bda: AtomicU64::new(0),
                            vk_pass_merges: AtomicU64::new(0),
                            vk_ambient_ok: AtomicU64::new(0),
                            vk_rec_us: AtomicU64::new(0),
                            vk_submit_us: AtomicU64::new(0),
                            vk_upload_us: AtomicU64::new(0),
                            vk_upload_flushes: AtomicU64::new(0),
                            vk_present_us: AtomicU64::new(0),
                            vk_wait_us: AtomicU64::new(0),
                            vk_wait_present_us: AtomicU64::new(0),
                            vk_wait_readback_us: AtomicU64::new(0),
                            vk_wait_upload_us: AtomicU64::new(0),
                            vk_wait_comp_us: AtomicU64::new(0),
                            vk_wait_comp_calls: AtomicU64::new(0),
                            vk_hub_drain_us: AtomicU64::new(0),
                            vk_barriers_emitted: AtomicU64::new(0),
                            vk_barriers_saved: AtomicU64::new(0),
                            vk_img_barriers_emitted: AtomicU64::new(0),
                            vk_barrier_calls: AtomicU64::new(0),
                            vk_preimport_us: AtomicU64::new(0),
                            vk_submit_prep_us: AtomicU64::new(0),
                            vk_watch_sync_us: AtomicU64::new(0),
                            vk_wsync_regions: AtomicU64::new(0),
                            vk_wsync_need_watch: AtomicU64::new(0),
                            vk_wsync_unwatched: AtomicU64::new(0),
                            vk_wsync_pages: AtomicU64::new(0),
                            vk_wsync_copy_us: AtomicU64::new(0),
                            vk_wsync_stage_wait_us: AtomicU64::new(0),
                            vk_readback_waits: AtomicU64::new(0),
                            last_report_frame: AtomicU64::new(0),
                            last_report_ms: AtomicU64::new(0),
                            last_cache_save_ms: AtomicU64::new(0),
                            last_saved_pso_count: AtomicU64::new(0),
                            last_saved_cache_bytes: AtomicU64::new(initial_cache_len),
                        })
                    }
                    Err(e) => {
                        tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan] initialization failed; staying on D3D12");
                        None
                    }
                }
            })
            .as_ref()
    }

    fn create_staging_buffer(
        dev: &victory_vulkan::VulkanDevice,
        capacity: usize,
        usage: vk::BufferUsageFlags,
    ) -> Option<StagingBuffer> {
        let buf_info = vk::BufferCreateInfo::default()
            .size(capacity as u64)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { dev.device.create_buffer(&buf_info, None) }.ok()?;
        let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
        let mem_type = dev.find_host_visible_coherent_memory_type(req.memory_type_bits)?;
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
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
                .map_memory(memory, 0, capacity as u64, vk::MemoryMapFlags::empty())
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
        Some(StagingBuffer {
            buffer,
            _memory: memory,
            mapped,
            capacity,
        })
    }

    fn create_mapped_bda_buffer(
        dev: Arc<victory_vulkan::VulkanDevice>,
        capacity: usize,
    ) -> Option<MappedBdaBuffer> {
        create_mapped_bda_buffer_ex(dev, capacity, capacity <= (16 << 20))
    }

    fn create_mapped_bda_buffer_ex(
        dev: Arc<victory_vulkan::VulkanDevice>,
        capacity: usize,
        zero_init: bool,
    ) -> Option<MappedBdaBuffer> {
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
            .size(capacity as u64)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { dev.device.create_buffer(&buf_info, None) }.ok()?;
        let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
        let mem_type = dev.find_host_visible_coherent_memory_type(req.memory_type_bits)?;
        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type)
            .push_next(&mut flags_info);
        let memory = match unsafe { dev.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                tracing::warn!(
                    capacity_mb = capacity >> 20,
                    capacity_bytes = capacity,
                    error = ?e,
                    "[victory-vulkan] create_mapped_bda_buffer allocate_memory failed"
                );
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
                .map_memory(memory, 0, capacity as u64, vk::MemoryMapFlags::empty())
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
        // Only zero-initialize small auxiliary tables (`aux_strides`, `aux_memory_dir`, `aux_scratch`)
        // when explicitly requested. Large bump rings, staging chunks, and `mapped_slab` chunks rely
        // on OS demand-zeroing so they never eagerly fault hundreds of MiB of physical RAM.
        if zero_init {
            // SAFETY: persistently mapped buffer of size `capacity`.
            unsafe { std::ptr::write_bytes(mapped, 0, capacity) };
        }
        let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let bda = unsafe { dev.device.get_buffer_device_address(&bda_info) };
        Some(MappedBdaBuffer {
            dev,
            buffer,
            memory,
            mapped,
            bda,
            capacity,
            is_device_local: false,
            sparse: None,
        })
    }

    /// Creates a non-host-visible `DEVICE_LOCAL | SHADER_DEVICE_ADDRESS` buffer in discrete VRAM
    /// (`memoryHeaps[0]` on RTX GPUs), avoiding the 246 MiB PCIe BAR heap.
    fn create_device_local_bda_buffer(
        dev: Arc<victory_vulkan::VulkanDevice>,
        capacity: usize,
    ) -> Option<MappedBdaBuffer> {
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
            .size(capacity as u64)
            .usage(usage)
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
        let mut attempt = 0u32;
        let memory = loop {
            match unsafe { dev.device.allocate_memory(&alloc_info, None) } {
                Ok(m) => break m,
                Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
                    if attempt < 8 && !VK_DEVICE_LOST.load(Ordering::Acquire) =>
                {
                    attempt += 1;
                    std::thread::sleep(std::time::Duration::from_millis(15));
                }
                Err(_) => {
                    unsafe { dev.device.destroy_buffer(buffer, None) };
                    return None;
                }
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
        Some(MappedBdaBuffer {
            dev,
            buffer,
            memory,
            mapped: std::ptr::null_mut(),
            bda,
            capacity,
            is_device_local: true,
            sparse: None,
        })
    }

    const SLAB_STAGE_CHUNK: usize = 8 << 20;
    const SLAB_STAGE_PREWARM: usize = 8;
    const SLAB_STAGE_MAX_CHUNKS: usize = 16;

    fn recycle_slab_staging_locked(q: &mut SlabUploadQueue, done_seq: u64) {
        if q.in_flight.is_empty() || done_seq == 0 {
            return;
        }
        let mut idx = 0usize;
        while idx < q.in_flight.len() {
            if q.in_flight[idx].0 <= done_seq {
                let (_, chunk) = q.in_flight.swap_remove(idx);
                if Arc::strong_count(&chunk) == 1
                    && chunk.capacity >= (4 << 20)
                    && q.free.len() < SLAB_STAGE_MAX_CHUNKS
                    && q.active.as_ref().is_none_or(|a| a.buffer != chunk.buffer)
                    && !q.in_flight.iter().any(|(_, c)| c.buffer == chunk.buffer)
                    && !q.free.iter().any(|f| f.buffer == chunk.buffer)
                {
                    q.free.push(chunk);
                }
            } else {
                idx += 1;
            }
        }
    }

    fn recycle_slab_staging(st: &BridgeState, done_seq: u64) {
        if done_seq == 0 {
            return;
        }
        if let Ok(mut q) = st.slab_uploads.lock() {
            recycle_slab_staging_locked(&mut q, done_seq);
        }
    }

    fn track_in_flight_slab_staging(
        st: &BridgeState,
        submit_seq: u64,
        used_chunks: Vec<Arc<MappedBdaBuffer>>,
        done_seq: u64,
    ) {
        if let Ok(mut q) = st.slab_uploads.lock() {
            recycle_slab_staging_locked(&mut q, done_seq);
            for chunk in used_chunks {
                if submit_seq <= done_seq {
                    if Arc::strong_count(&chunk) == 1
                        && chunk.capacity >= (4 << 20)
                        && q.free.len() < SLAB_STAGE_MAX_CHUNKS
                        && q.active.as_ref().is_none_or(|a| a.buffer != chunk.buffer)
                        && !q.in_flight.iter().any(|(_, c)| c.buffer == chunk.buffer)
                        && !q.free.iter().any(|f| f.buffer == chunk.buffer)
                    {
                        q.free.push(chunk);
                    }
                } else {
                    q.in_flight.push((submit_seq, chunk));
                }
            }
        }
    }

    /// Pure-leaf reservation of `[off, off + piece)` inside a persistently mapped slab
    /// staging chunk. Holds `st.slab_uploads` ONLY for cursor bump / free-list pop and
    /// releases it BEFORE any `vkAllocateMemory`, semaphore wait, or guest memory copy so
    /// `st.slab_uploads` can NEVER deadlock with `xmem::PHYSICAL` via VEH soft-view faults.
    fn reserve_slab_staging_slice(
        st: &BridgeState,
        piece: usize,
    ) -> Option<(Arc<MappedBdaBuffer>, usize)> {
        if piece == 0 || VK_DEVICE_LOST.load(Ordering::Acquire) {
            return None;
        }
        let try_pop = |q: &mut SlabUploadQueue| -> Option<(Arc<MappedBdaBuffer>, usize)> {
            let need_align = q.cursor.next_multiple_of(16);
            if let Some(active) = q.active.as_ref()
                && need_align.saturating_add(piece) <= active.capacity
            {
                let out = Arc::clone(active);
                q.cursor = need_align + piece;
                return Some((out, need_align));
            }
            // Retire full `q.active` immediately so `Arc::strong_count` drops to 1 once its
            // GPU submit completes (or reuse it in-place right now if nobody else holds it).
            if let Some(old) = q.active.take() {
                q.cursor = 0;
                if Arc::strong_count(&old) == 1 {
                    if old.capacity >= piece {
                        let out = Arc::clone(&old);
                        q.active = Some(old);
                        q.cursor = piece;
                        return Some((out, 0));
                    }
                    if old.capacity >= (4 << 20)
                        && q.free.len() < SLAB_STAGE_MAX_CHUNKS
                        && !q.free.iter().any(|f| f.buffer == old.buffer)
                    {
                        q.free.push(old);
                    }
                }
            }
            if let Some(pos) = q.free.iter().rposition(|c| c.capacity >= piece) {
                let chunk = q.free.swap_remove(pos);
                let out = Arc::clone(&chunk);
                q.active = Some(chunk);
                q.cursor = piece;
                return Some((out, 0));
            }
            let done_seq = st
                .completions
                .as_ref()
                .map_or(0, |h| h.semaphore_value())
                .max(st.last_completed_seq.load(Ordering::Acquire));
            recycle_slab_staging_locked(q, done_seq);
            if let Some(pos) = q.free.iter().rposition(|c| c.capacity >= piece) {
                let chunk = q.free.swap_remove(pos);
                let out = Arc::clone(&chunk);
                q.active = Some(chunk);
                q.cursor = piece;
                return Some((out, 0));
            }
            None
        };
        let (pooled_chunks, oldest_seq) = {
            let mut q = st.slab_uploads.lock().ok()?;
            if let Some(hit) = try_pop(&mut q) {
                return Some(hit);
            }
            let mut uniq: Vec<vk::Buffer> = Vec::with_capacity(8);
            if let Some(a) = q.active.as_ref() {
                uniq.push(a.buffer);
            }
            for c in &q.free {
                if !uniq.contains(&c.buffer) {
                    uniq.push(c.buffer);
                }
            }
            let mut min_seq = u64::MAX;
            for (s, c) in &q.in_flight {
                if !uniq.contains(&c.buffer) {
                    uniq.push(c.buffer);
                }
                if c.capacity >= piece && *s < min_seq {
                    min_seq = *s;
                }
            }
            (uniq.len(), if min_seq == u64::MAX { 0 } else { min_seq })
        };
        let desired_cap = piece.max(SLAB_STAGE_CHUNK);
        let exact_cap = piece.next_multiple_of(64 << 10).max(piece);
        let mut fresh_opt = if pooled_chunks < SLAB_STAGE_MAX_CHUNKS || piece > SLAB_STAGE_CHUNK {
            create_mapped_bda_buffer_ex(st.backend.device.clone(), desired_cap, false)
        } else {
            None
        };
        // If we are at the pool cap OR host commit rejected a new 16 MiB chunk, wait on
        // in-flight staging submits (looping if a chunk is shared across consecutive batches)
        // to recycle an already-allocated chunk with ZERO `vkAllocateMemory` thrash.
        if fresh_opt.is_none() && oldest_seq > 0 && !VK_DEVICE_LOST.load(Ordering::Acquire) {
            if let Some(hub) = &st.completions {
                let mut wait_seq = oldest_seq;
                for _ in 0..8 {
                    if wait_seq == 0 || VK_DEVICE_LOST.load(Ordering::Acquire) {
                        break;
                    }
                    let sw_t0 = Instant::now();
                    hub.wait_semaphore(wait_seq);
                    st.vk_wsync_stage_wait_us
                        .fetch_add(sw_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                    if let Ok(mut q) = st.slab_uploads.lock() {
                        let done = hub.semaphore_value().max(wait_seq);
                        recycle_slab_staging_locked(&mut q, done);
                        if let Some(hit) = try_pop(&mut q) {
                            return Some(hit);
                        }
                        wait_seq = q
                            .in_flight
                            .iter()
                            .filter(|(_, c)| c.capacity >= piece)
                            .map(|(s, _)| *s)
                            .min()
                            .unwrap_or(0);
                    } else {
                        break;
                    }
                }
            }
        }
        if fresh_opt.is_none() && !VK_DEVICE_LOST.load(Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(10));
            if let Ok(mut q) = st.slab_uploads.lock()
                && let Some(hit) = try_pop(&mut q)
            {
                return Some(hit);
            }
            let mut try_caps: Vec<usize> = Vec::with_capacity(4);
            for &c in &[desired_cap, 8 << 20, 2 << 20, exact_cap] {
                if c >= piece && !try_caps.contains(&c) {
                    try_caps.push(c);
                }
            }
            for try_cap in try_caps {
                if let Some(buf) =
                    create_mapped_bda_buffer_ex(st.backend.device.clone(), try_cap, false)
                {
                    fresh_opt = Some(buf);
                    break;
                }
            }
        }
        let fresh = Arc::new(fresh_opt?);
        // Never replace `q.active` or pollute `q.free` with tiny `< 4 MiB` emergency fallback
        // chunks (which would immediately fill after a single copy and thrash `vkAllocateMemory`).
        if fresh.capacity < (4 << 20) {
            return Some((fresh, 0));
        }
        let mut q = st.slab_uploads.lock().ok()?;
        let need_align = q.cursor.next_multiple_of(16);
        if let Some(active) = q.active.as_ref()
            && need_align.saturating_add(piece) <= active.capacity
        {
            let out = Arc::clone(active);
            q.cursor = need_align + piece;
            if q.free.len() < SLAB_STAGE_MAX_CHUNKS {
                q.free.push(fresh);
            }
            return Some((out, need_align));
        }
        let out = Arc::clone(&fresh);
        q.active = Some(fresh);
        q.cursor = piece;
        Some((out, 0))
    }

    /// Commits a batch of already-copied `SlabHostCopy` entries into `st.slab_uploads`
    /// under a single brief leaf lock, coalescing adjacent ranges.
    fn commit_slab_pending_host(st: &BridgeState, pending_out: &mut Vec<SlabHostCopy>) {
        if pending_out.is_empty() {
            return;
        }
        let Ok(mut q) = st.slab_uploads.lock() else {
            pending_out.clear();
            return;
        };
        for (chunk, src_cur, slab_buf, dst_cur, len_u64) in pending_out.drain(..) {
            if let Some(last) = q.pending_host.last_mut()
                && last.0.buffer == chunk.buffer
                && last.2 == slab_buf
                && last.1 + last.4 == src_cur
                && last.3 + last.4 == dst_cur
            {
                last.4 += len_u64;
            } else {
                q.pending_host
                    .push((chunk, src_cur, slab_buf, dst_cur, len_u64));
            }
        }
        st.slab_uploads_pending.store(true, Ordering::Release);
    }

    /// Stages guest bytes into slab staging chunks with ZERO BridgeState locks held
    /// during guest memory reads (`safecopy::copy` / `copy_guest_or_zero`), appending
    /// completed copy descriptors into `pending_out`.
    fn stage_slab_guest_copy(
        st: &BridgeState,
        slab: &MappedBdaBuffer,
        dst_off: usize,
        src_va: usize,
        nbytes: usize,
        already_verified: bool,
        pending_out: &mut Vec<SlabHostCopy>,
    ) -> bool {
        if nbytes == 0 || dst_off.saturating_add(nbytes) > slab.capacity {
            return false;
        }
        if VK_DEVICE_LOST.load(Ordering::Acquire) {
            return false;
        }
        let mut queued = false;
        let mut done = 0usize;
        let slab_buf = slab.buffer;
        while done < nbytes {
            let mut piece = (nbytes - done).min(SLAB_STAGE_CHUNK);
            let mut slice = reserve_slab_staging_slice(st, piece);
            while slice.is_none() && piece > (64 << 10) && !VK_DEVICE_LOST.load(Ordering::Acquire) {
                piece = (piece / 2).max(64 << 10);
                slice = reserve_slab_staging_slice(st, piece);
            }
            if slice.is_none() {
                for _ in 0..20 {
                    if VK_DEVICE_LOST.load(Ordering::Acquire) {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    slice = reserve_slab_staging_slice(st, piece);
                    if slice.is_some() {
                        break;
                    }
                }
            }
            let Some((chunk, off)) = slice else {
                tracing::warn!(
                    remaining = nbytes - done,
                    piece,
                    "[victory-vulkan] stage_slab_guest_copy dropped upload after split/retry"
                );
                return queued;
            };
            // SAFETY: `chunk` is exclusively owned in `[off, off + piece)` and ZERO
            // BridgeState locks are held while touching guest memory (deadlock-free
            // even if `safecopy::copy` triggers a VEH `VICTORY_SOFT_VIEWS` fault).
            unsafe {
                if already_verified {
                    if crate::safecopy::on() {
                        if !crate::safecopy::copy(
                            chunk.mapped.add(off),
                            (src_va + done) as *const u8,
                            piece,
                        ) {
                            copy_guest_or_zero(src_va + done, chunk.mapped.add(off), piece);
                        }
                    } else {
                        std::ptr::copy_nonoverlapping(
                            (src_va + done) as *const u8,
                            chunk.mapped.add(off),
                            piece,
                        );
                    }
                } else {
                    copy_guest_or_zero(src_va + done, chunk.mapped.add(off), piece);
                }
            }
            let dst_cur = (dst_off + done) as u64;
            let src_cur = off as u64;
            let len_u64 = piece as u64;
            if let Some(last) = pending_out.last_mut()
                && last.0.buffer == chunk.buffer
                && last.2 == slab_buf
                && last.1 + last.4 == src_cur
                && last.3 + last.4 == dst_cur
            {
                last.4 += len_u64;
            } else {
                pending_out.push((chunk, src_cur, slab_buf, dst_cur, len_u64));
            }
            queued = true;
            done += piece;
        }
        queued
    }

    /// Stages pre-read bytes (from L1 scratch) into slab staging chunks, coalescing adjacent runs.
    fn stage_slab_bytes_copy(
        st: &BridgeState,
        slab: &MappedBdaBuffer,
        dst_off: usize,
        src: &[u8],
        pending_out: &mut Vec<SlabHostCopy>,
    ) -> bool {
        let nbytes = src.len();
        if nbytes == 0 || dst_off.saturating_add(nbytes) > slab.capacity {
            return false;
        }
        if VK_DEVICE_LOST.load(Ordering::Acquire) {
            return false;
        }
        let mut queued = false;
        let mut done = 0usize;
        let slab_buf = slab.buffer;
        while done < nbytes {
            let mut piece = (nbytes - done).min(SLAB_STAGE_CHUNK);
            let mut slice = reserve_slab_staging_slice(st, piece);
            while slice.is_none() && piece > (64 << 10) && !VK_DEVICE_LOST.load(Ordering::Acquire) {
                piece = (piece / 2).max(64 << 10);
                slice = reserve_slab_staging_slice(st, piece);
            }
            if slice.is_none() {
                for _ in 0..20 {
                    if VK_DEVICE_LOST.load(Ordering::Acquire) {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    slice = reserve_slab_staging_slice(st, piece);
                    if slice.is_some() {
                        break;
                    }
                }
            }
            let Some((chunk, off)) = slice else {
                static DROP_BYTES_LOG: AtomicU64 = AtomicU64::new(0);
                if DROP_BYTES_LOG.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        remaining = nbytes - done,
                        piece,
                        "[victory-vulkan] stage_slab_bytes_copy dropped upload after split/retry"
                    );
                }
                return queued;
            };
            // SAFETY: `chunk` is exclusively owned in `[off, off + piece)` and `src` is valid RAM.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr().add(done), chunk.mapped.add(off), piece);
            }
            let dst_cur = (dst_off + done) as u64;
            let src_cur = off as u64;
            let len_u64 = piece as u64;
            if let Some(last) = pending_out.last_mut()
                && last.0.buffer == chunk.buffer
                && last.2 == slab_buf
                && last.1 + last.4 == src_cur
                && last.3 + last.4 == dst_cur
            {
                last.4 += len_u64;
            } else {
                pending_out.push((chunk, src_cur, slab_buf, dst_cur, len_u64));
            }
            queued = true;
            done += piece;
        }
        queued
    }

    /// Writes guest bytes into recycled `32 MiB` staging chunks queued on `st.slab_uploads`
    /// for async `vkCmdCopyBuffer`. Holds ZERO BridgeState locks during guest memory reads.
    fn write_slab_from_guest(
        st: &BridgeState,
        slab: &MappedBdaBuffer,
        dst_off: usize,
        src_va: usize,
        nbytes: usize,
    ) {
        if nbytes == 0 || dst_off.saturating_add(nbytes) > slab.capacity {
            return;
        }
        // Plan A Fase 2: ALWAYS stage slab updates through `SlabUploadQueue` (`vkCmdCopyBuffer`
        // after an `ALL_COMMANDS -> TRANSFER` barrier) even on host-mapped slabs and when
        // `!is_pipelined()`. Within a frame, `on_lists_submitted` submits batches asynchronously
        // without waiting, so direct CPU `memcpy` into `slab.mapped` overwrites vertex/skinning/
        // bone buffers while an earlier batch in the same frame is still reading them on the GPU
        // (root cause of exploding vertices in `s03`).
        let mut pending = Vec::new();
        if stage_slab_guest_copy(st, slab, dst_off, src_va, nbytes, false, &mut pending) {
            commit_slab_pending_host(st, &mut pending);
        }
    }

    /// Uploads or deduplicates a shader constant table into the `CodeTablePool`
    /// and returns its 64-bit Vulkan `VkDeviceAddress` (0 if empty or inactive).
    pub(crate) fn register_code_table(words: &[u32]) -> u64 {
        const CHUNK_BYTES: usize = 4 << 20;
        if words.is_empty() {
            return 0;
        }
        let Some(st) = get() else {
            return 0;
        };
        let mut pool = st.code_table_pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&bda) = pool.by.get(words) {
            return bda;
        }
        let byte_len = words.len() * 4;
        let alloc_bytes = byte_len.next_multiple_of(256);
        let need_new = pool
            .chunks
            .last()
            .is_none_or(|c| pool.offset + alloc_bytes > c.capacity);
        if need_new {
            let cap = alloc_bytes.max(CHUNK_BYTES);
            let Some(chunk) = create_mapped_bda_buffer(st.backend.device.clone(), cap) else {
                tracing::warn!(alloc_bytes, "[victory-vulkan] failed to allocate CodeTablePool chunk");
                return 0;
            };
            pool.chunks.push(chunk);
            pool.offset = 0;
        }
        let (bda, dst) = {
            let chunk = pool.chunks.last().expect("chunk just ensured");
            let off = pool.offset;
            // SAFETY: `off + byte_len <= chunk.capacity` and `mapped` is persistently mapped.
            (chunk.bda + off as u64, unsafe { chunk.mapped.add(off) })
        };
        // SAFETY: aligned non-overlapping copy into `HOST_COHERENT` mapped buffer.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), dst, byte_len) };
        pool.offset += alloc_bytes;
        pool.total_bytes += byte_len;
        pool.by.insert(words.to_vec(), bda);
        bda
    }

    pub(crate) fn on_strides_heap_created(count: u32) {
        let Some(st) = get() else {
            return;
        };
        let Some(buf) = &st.aux_strides else {
            return;
        };
        let off = crate::descriptor::host::VIEW_ADDRESSES_OFFSET as usize;
        if off + 8 <= buf.capacity {
            // SAFETY: aligned u64 header inside persistently mapped coherent buffer.
            unsafe { buf.mapped.add(off).cast::<u64>().write_volatile(u64::from(count)) };
        }
    }

    #[inline]
    pub(crate) fn on_stride_written(index: u32, word: u32) {
        let Some(st) = get() else {
            return;
        };
        let Some(buf) = &st.aux_strides else {
            return;
        };
        let off = (index as usize) * 4;
        if index < victory_shader::emit::SLOT_STRIDES_COUNT && off + 4 <= buf.capacity {
            // SAFETY: aligned u32 inside persistently mapped coherent buffer.
            unsafe { buf.mapped.add(off).cast::<u32>().write_volatile(word) };
        }
    }

    #[inline]
    pub(crate) fn on_view_address_written(index: u32, address: u64) {
        let Some(st) = get() else {
            return;
        };
        let Some(buf) = &st.aux_strides else {
            return;
        };
        let off = crate::descriptor::host::VIEW_ADDRESSES_OFFSET as usize + (index as usize + 1) * 8;
        if off + 8 <= buf.capacity {
            // SAFETY: aligned u64 inside persistently mapped coherent buffer.
            unsafe { buf.mapped.add(off).cast::<u64>().write_volatile(address) };
        }
    }

    // -----------------------------------------------------------------------
    // Zero-copy `SLOT_MEMORY` (`aux_memory_dir`) & Vulkan RT bridge helpers
    // -----------------------------------------------------------------------

    #[inline]
    fn is_mem_dir_page_writable(st: &BridgeState, page: usize) -> bool {
        let word = page >> 6;
        let bit = 1u64 << (page & 63);
        st.mem_dir_writable
            .get(word)
            .is_some_and(|w| (w.load(Ordering::Acquire) & bit) != 0)
    }

    fn alloc_mem_dir_copy_id(st: &BridgeState, md: &mut VkMemDir, bda: u64, len: u64) -> Option<u32> {
        let heap = st.desc_heap.as_ref()?;
        let id = if md.next_copy_id <= VK_MEMORY_COPIES_MAX {
            let id = md.next_copy_id;
            md.next_copy_id += 1;
            id
        } else {
            let done = st
                .cmd_ring
                .try_lock()
                .ok()
                .and_then(|g| g.as_ref().and_then(|rs| rs.ring.completed_value().ok()))
                .unwrap_or(0);
            let pos = md.free_copy_ids.iter().position(|&(seq, _)| seq <= done)?;
            md.free_copy_ids.remove(pos)?.1
        };
        let slot = VK_MEMORY_VIEWS_BASE + id;
        let twin = (heap.slot_count > (slot | VK_RAW_TWIN_BASE)).then_some(slot | VK_RAW_TWIN_BASE);
        if slot >= heap.slot_count {
            return None;
        }
        let aligned_len = len.max(16).min(u64::from(u32::MAX));
        if heap
            .write_storage_buffer_pair(slot, twin, bda, aligned_len)
            .is_err()
        {
            return None;
        }
        if let Some(slot_info) = md.copy_info.get_mut(id as usize) {
            *slot_info = Some((bda, aligned_len));
        }
        Some(id)
    }

    fn stamp_mem_dir_pages(
        st: &BridgeState,
        lo: u64,
        len: u64,
        copy_id: u32,
        base_off: u64,
        buf_len: u64,
    ) {
        let Some(dir) = st.aux_memory_dir.as_ref() else {
            return;
        };
        if len == 0 || copy_id == 0 || copy_id > VK_MEMORY_COPIES_MAX {
            return;
        }
        let max_pages = (victory_shader::emit::MEMORY_PAGES as usize).saturating_sub(1);
        if max_pages == 0 {
            return;
        }
        let end = lo.saturating_add(len);
        // Only stamp FULL 64 KiB pages `[pg << 16, (pg + 1) << 16)` completely contained
        // inside `[lo, end)`. Stamping a partial leading or trailing 64 KiB page inside a
        // `mapped_slab` aliases the uncovered portion of the 64 KiB page onto unrelated
        // neighboring slab allocations and corrupts `SLOT_MEMORY` shaders (Xid 109).
        let first_pg_addr = lo.next_multiple_of(65_536);
        let last_pg_end = end & !65_535;
        if first_pg_addr >= last_pg_end {
            return;
        }
        let first_pg = (first_pg_addr >> 16) as usize;
        let last_pg = ((last_pg_end - 1) >> 16) as usize;
        let dir_u64 = dir.mapped.cast::<u64>();
        for pg in first_pg..=last_pg.min(max_pages.saturating_sub(1)) {
            let page_start = (pg as u64) << 16;
            let byte_off = base_off.saturating_add(page_start - lo);
            if byte_off > u64::from(u32::MAX) || byte_off >= buf_len {
                break;
            }
            let ro = if is_mem_dir_page_writable(st, pg) {
                0u32
            } else {
                victory_shader::emit::MEMORY_READ_ONLY
            };
            let pair = u64::from(copy_id | ro) | (u64::from(byte_off as u32) << 32);
            // SAFETY: 8-byte aligned volatile store into persistently mapped HOST_COHERENT directory.
            unsafe { dir_u64.add(pg).write_volatile(pair) };
        }
    }

    fn stamp_mem_dir_slab_range(
        st: &BridgeState,
        lo: usize,
        len: usize,
        slab_idx: usize,
        slab_off: usize,
        slab_bda: u64,
        slab_cap: usize,
    ) {
        let Ok(mut md) = st.mem_dir.lock() else {
            return;
        };
        if md.slab_copy_ids.len() <= slab_idx {
            md.slab_copy_ids.resize(slab_idx + 1, 0);
        }
        let copy_id = if md.slab_copy_ids[slab_idx] != 0 {
            md.slab_copy_ids[slab_idx]
        } else {
            let Some(id) = alloc_mem_dir_copy_id(st, &mut md, slab_bda, slab_cap as u64) else {
                return;
            };
            md.slab_copy_ids[slab_idx] = id;
            id
        };
        drop(md);
        stamp_mem_dir_pages(st, lo as u64, len as u64, copy_id, slab_off as u64, slab_cap as u64);
    }

    fn register_and_stamp_mem_dir_region(
        st: &BridgeState,
        host_ptr: usize,
        size: usize,
        device_address: u64,
    ) {
        let Ok(mut md) = st.mem_dir.lock() else {
            return;
        };
        let copy_id = if let Some(&existing) = md.region_copy_ids.get(&host_ptr)
            && md.copy_info.get(existing as usize).copied().flatten()
                == Some((device_address, (size as u64).max(16).min(u64::from(u32::MAX))))
        {
            existing
        } else {
            let Some(id) = alloc_mem_dir_copy_id(st, &mut md, device_address, size as u64) else {
                return;
            };
            md.region_copy_ids.insert(host_ptr, id);
            id
        };
        drop(md);
        stamp_mem_dir_pages(st, host_ptr as u64, size as u64, copy_id, 0, size as u64);
    }

    fn clear_mem_dir_region(st: &BridgeState, host_ptr: usize, size: usize, retire_seq: u64) {
        let copy_id = {
            let Ok(mut md) = st.mem_dir.lock() else {
                return;
            };
            let Some(id) = md.region_copy_ids.remove(&host_ptr) else {
                return;
            };
            md.free_copy_ids.push_back((retire_seq, id));
            id
        };
        let Some(dir) = st.aux_memory_dir.as_ref() else {
            return;
        };
        let max_pages = (victory_shader::emit::MEMORY_PAGES as usize).saturating_sub(1);
        let first_pg = host_ptr >> 16;
        let last_pg = host_ptr.saturating_add(size).saturating_sub(1) >> 16;
        let dir_u64 = dir.mapped.cast::<u64>();
        for pg in first_pg..=last_pg.min(max_pages.saturating_sub(1)) {
            // SAFETY: aligned volatile read/write inside persistently mapped coherent directory.
            let cur = unsafe { dir_u64.add(pg).read_volatile() };
            if ((cur as u32) & !victory_shader::emit::MEMORY_READ_ONLY) == copy_id {
                unsafe { dir_u64.add(pg).write_volatile(0) };
            }
        }
    }

    fn mark_mem_dir_writable(st: &BridgeState, start: u64, len: u64) {
        if len == 0 {
            return;
        }
        let max_pages = (victory_shader::emit::MEMORY_PAGES as usize).saturating_sub(1);
        let first_pg = (start >> 16) as usize;
        let last_pg = (start.saturating_add(len).saturating_sub(1) >> 16) as usize;
        let dir_u64 = st.aux_memory_dir.as_ref().map(|d| d.mapped.cast::<u64>());
        for pg in first_pg..=last_pg.min(max_pages.saturating_sub(1)) {
            let word = pg >> 6;
            let bit = 1u64 << (pg & 63);
            if let Some(slot) = st.mem_dir_writable.get(word) {
                let prev = slot.fetch_or(bit, Ordering::AcqRel);
                if (prev & bit) == 0
                    && let Some(ptr) = dir_u64
                {
                    // Clear MEMORY_READ_ONLY bit in-place if page is already stamped.
                    let cur = unsafe { ptr.add(pg).read_volatile() };
                    let w0 = cur as u32;
                    if (w0 & victory_shader::emit::MEMORY_READ_ONLY) != 0 {
                        let updated =
                            u64::from(w0 & !victory_shader::emit::MEMORY_READ_ONLY) | (cur & !0xFFFF_FFFFu64);
                        unsafe { ptr.add(pg).write_volatile(updated) };
                    }
                }
            }
        }
    }

    pub(crate) fn on_structure_extent(start: u64, len: u64) {
        let Some(st) = get() else {
            return;
        };
        if !st.bypass_d3d12 || len == 0 {
            return;
        }
        mark_mem_dir_writable(st, start, len);
        if let Ok(mut pending) = st.pending_structure_extents.lock()
            && pending.len() < 4096
        {
            pending.push((start, len));
        }
    }

    fn note_fault_page_failed(st: &BridgeState, pg: u32) {
        let cur_gen = st.freeing_gen.load(Ordering::Acquire);
        if let Ok(mut neg) = st.fault_neg_cache.lock() {
            if neg.0 != cur_gen {
                neg.0 = cur_gen;
                neg.1.clear();
            }
            if neg.1.len() < 65_536 {
                neg.1.insert(pg);
            }
        }
    }

    fn drain_aux_fault_pages(st: &BridgeState, out: &mut Vec<u32>) {
        const MAX_FAULT_PAGES_PER_SUBMIT: usize = 64;
        let Some(faults) = st.aux_faults.as_ref() else {
            return;
        };
        let count = (victory_shader::emit::MEMORY_FAULTS as usize).min(faults.capacity / 4);
        let ptr = faults.mapped.cast::<u32>();
        let dir_u64 = st.aux_memory_dir.as_ref().map(|d| d.mapped.cast::<u64>());
        let max_dir = (victory_shader::emit::MEMORY_PAGES as usize).saturating_sub(1);
        let cur_gen = st.freeing_gen.load(Ordering::Acquire);
        let mut neg_guard = st.fault_neg_cache.lock().ok();
        if let Some(neg) = neg_guard.as_mut()
            && neg.0 != cur_gen
        {
            neg.0 = cur_gen;
            neg.1.clear();
        }
        for i in 1..count {
            // SAFETY: persistently mapped HOST_COHERENT 16 KiB fault ring.
            let pg = unsafe { ptr.add(i).read_volatile() };
            if pg != 0 && (pg as usize) < max_dir {
                unsafe { ptr.add(i).write_volatile(0) };
                if out.len() >= MAX_FAULT_PAGES_PER_SUBMIT {
                    continue;
                }
                // Skip pages already populated in `aux_memory_dir` or negative-cached for this gen.
                if let Some(dir_ptr) = dir_u64
                    && unsafe { dir_ptr.add(pg as usize).read_volatile() } != 0
                {
                    continue;
                }
                if neg_guard
                    .as_ref()
                    .is_some_and(|neg| neg.1.contains(&pg))
                {
                    continue;
                }
                if !out.contains(&pg) {
                    out.push(pg);
                }
            }
        }
    }

    pub(crate) fn vk_memory_views_base() -> u32 {
        let Some(st) = get() else {
            return 999_999;
        };
        if st.desc_heap.as_ref().is_some_and(|h| {
            h.slot_count > ((VK_MEMORY_VIEWS_BASE + VK_MEMORY_COPIES_MAX) | VK_RAW_TWIN_BASE)
        }) {
            VK_MEMORY_VIEWS_BASE
        } else {
            999_999
        }
    }

    pub(crate) fn vk_rt_views_base() -> u32 {
        VK_RT_VIEWS_BASE
    }

    pub(crate) fn vk_rt_table_bda() -> u64 {
        get()
            .and_then(|st| st.aux_rt_table.as_ref().map(|b| b.bda))
            .unwrap_or(0)
    }

    pub(crate) fn vk_rt_counts_info() -> Option<(u64, usize)> {
        let st = get()?;
        let buf = st.aux_rt_counts.as_ref()?;
        Some((buf.bda, buf.mapped as usize))
    }

    pub(crate) fn rt_is_working() -> bool {
        crate::vk_rt::is_working()
    }

    pub(crate) fn vk_device() -> Option<Arc<victory_vulkan::VulkanDevice>> {
        Some(get()?.backend.device.clone())
    }

    pub(crate) fn vk_pipeline_cache() -> vk::PipelineCache {
        get()
            .and_then(|st| st.fast_pipeline_cache.as_ref().map(|c| c.handle))
            .unwrap_or(vk::PipelineCache::null())
    }

    fn notify_pipeline_cache_save(force_now: bool) {
        let Some(st) = BRIDGE.get().and_then(|o| o.as_ref()) else {
            return;
        };
        if let Some(sig) = &st.cache_save_signal {
            if let Ok(mut req) = sig.0.lock() {
                req.wake = true;
                if force_now {
                    req.force_now = true;
                }
            }
            sig.1.notify_one();
        }
    }

    fn merge_and_save_pipeline_cache(st: &BridgeState, is_shutdown: bool) -> bool {
        let (Some(dir), Some(main_mu)) = (&st.cache_dir, &st.pipeline_cache) else {
            return false;
        };
        let _save_guard = st.cache_save_lock.lock().unwrap_or_else(|e| e.into_inner());
        let dirty = st.pso_cache_dirty.load(Ordering::Acquire);
        let prev_saved = st.last_saved_pso_count.load(Ordering::Acquire);
        if !is_shutdown && dirty <= prev_saved {
            return false;
        }
        let path = dir.join("vk-pipeline-cache.bin");
        let prev_bytes = st.last_saved_cache_bytes.load(Ordering::Acquire);
        // Zero-allocation short-circuit: when running in warm single-cache mode (no slow worker
        // caches), query `vkGetPipelineCacheData(size)` first. If the serialized driver blob size
        // is unchanged (all PSOs were cache hits), skip the 307 MiB merge/Vec/disk write entirely
        // so we never trigger a transient host-commit spike (`VK_ERROR_OUT_OF_HOST_MEMORY`).
        if st.pso_slow_caches.is_empty()
            && let Some(fast) = &st.fast_pipeline_cache
            && prev_bytes > 0
            && let Ok(cur_bytes) = fast.data_size()
        {
            if cur_bytes as u64 == prev_bytes && path.exists() {
                st.last_saved_pso_count.store(dirty, Ordering::Release);
                st.last_cache_save_ms
                    .store(crate::host::now_ms(), Ordering::Release);
                return false;
            }
            // Defer saving an already-warm >= 64 MiB driver cache until clean shutdown so
            // mid-gameplay never incurs a ~600 MiB merge + Vec serialization commit spike.
            if !is_shutdown && prev_bytes >= (64 << 20) && path.exists() {
                st.last_saved_pso_count.store(dirty, Ordering::Release);
                st.last_cache_save_ms
                    .store(crate::host::now_ms(), Ordering::Release);
                return false;
            }
        }
        let main_cache = main_mu.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(fast) = &st.fast_pipeline_cache {
            let _ = unsafe {
                st.backend
                    .device
                    .device
                    .merge_pipeline_caches(main_cache.handle, &[fast.handle])
            };
        }
        let mut merged_slow = 0usize;
        for wc in &st.pso_slow_caches {
            if let Ok(guard) = wc.try_lock() {
                if unsafe {
                    st.backend
                        .device
                        .device
                        .merge_pipeline_caches(main_cache.handle, &[guard.handle])
                }
                .is_ok()
                {
                    merged_slow += 1;
                }
            }
        }
        if prev_bytes > 0
            && let Ok(cur_bytes) = main_cache.data_size()
            && cur_bytes as u64 == prev_bytes
            && path.exists()
        {
            let next_saved = if merged_slow == st.pso_slow_caches.len() {
                dirty
            } else {
                dirty.saturating_sub(1).max(prev_saved)
            };
            st.last_saved_pso_count.store(next_saved, Ordering::Release);
            st.last_cache_save_ms
                .store(crate::host::now_ms(), Ordering::Release);
            return false;
        }
        match main_cache.save_to_file(&path) {
            Ok(bytes) => {
                // Only advance saved watermark fully if every slow worker was idle and merged;
                // otherwise leave a 1-PSO delta so the next idle trigger merges any in-flight work.
                let next_saved = if merged_slow == st.pso_slow_caches.len() {
                    dirty
                } else {
                    dirty.saturating_sub(1).max(prev_saved)
                };
                st.last_saved_pso_count.store(next_saved, Ordering::Release);
                st.last_saved_cache_bytes
                    .store(bytes as u64, Ordering::Release);
                st.last_cache_save_ms
                    .store(crate::host::now_ms(), Ordering::Release);
                tracing::info!(
                    bytes,
                    psos = dirty,
                    merged_slow,
                    total_slow = st.pso_slow_caches.len(),
                    shutdown = is_shutdown,
                    "[victory-vulkan] saved vk-pipeline-cache.bin"
                );
                true
            }
            Err(e) => {
                tracing::warn!(
                    error = %format!("{e:#}"),
                    shutdown = is_shutdown,
                    "[victory-vulkan] failed to save vk-pipeline-cache.bin"
                );
                false
            }
        }
    }

    pub(crate) fn flush_pipeline_cache_sync() {
        let Some(st) = BRIDGE.get().and_then(|o| o.as_ref()) else {
            return;
        };
        if st.pso_cache_dirty.load(Ordering::Acquire) > 0 {
            let _ = merge_and_save_pipeline_cache(st, true);
        }
    }

    pub(crate) fn vk_desc_heap_write_tlas(slot: u32, as_bda: u64) -> bool {
        let Some(st) = get() else {
            return false;
        };
        let Some(heap) = st.desc_heap.as_ref() else {
            return false;
        };
        let target = VK_RT_VIEWS_BASE + slot;
        if target >= heap.slot_count {
            return false;
        }
        // TLAS `OpTypeAccelerationStructureKHR` is `UniformConstant` — NEVER rewrite twin!
        heap.write_acceleration_structure(target, as_bda).is_ok()
    }

    pub(crate) fn vk_desc_heap_write_leaf_view(bda: u64, size: u64) -> bool {
        let Some(st) = get() else {
            return false;
        };
        let Some(heap) = st.desc_heap.as_ref() else {
            return false;
        };
        let slot = VK_RT_VIEWS_BASE + victory_shader::emit::RT_LEAF_VIEW;
        if slot >= heap.slot_count {
            return false;
        }
        let twin = (heap.slot_count > (slot | VK_RAW_TWIN_BASE)).then_some(slot | VK_RAW_TWIN_BASE);
        heap.write_storage_buffer_pair(slot, twin, bda, size).is_ok()
    }

    pub(crate) fn vk_write_rt_table(rows: &[[u32; 4]; crate::rt::TOP_SLOTS]) -> bool {
        let Some(st) = get() else {
            return false;
        };
        let Some(buf) = st.aux_rt_table.as_ref() else {
            return false;
        };
        let bytes = crate::rt::TOP_SLOTS * std::mem::size_of::<[u32; 4]>();
        if bytes > buf.capacity {
            return false;
        }
        let dst = buf.mapped.cast::<[u32; 4]>();
        for (i, &row) in rows.iter().enumerate() {
            // SAFETY: aligned write into persistently mapped HOST_COHERENT 256 B table.
            unsafe { dst.add(i).write_volatile(row) };
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        true
    }

    pub(crate) fn vk_find_copy(guest_va: u64, len: u64) -> Option<VkCopyRef> {
        let st = get()?;
        let va = usize::try_from(guest_va).ok()?;
        let req = usize::try_from(len.max(1)).ok()?;
        let find_existing = || -> Option<VkCopyRef> {
            // 1. Check zero-copy HostImportRegion (O(log N) BTreeMap under shared read lock)
            if let Ok(map) = st.regions.read()
                && let Some((&r_at, &(r_len, ref reg))) = map.range(..=va).next_back()
                && va.saturating_add(req) <= r_at.saturating_add(r_len)
            {
                return Some(VkCopyRef {
                    id: reg.device_address,
                    base_bda: reg.device_address,
                    buf_len: r_len as u64,
                    guest_base: r_at as u64,
                    base_off: 0,
                    slice_len: r_len as u64,
                });
            }
            // 2. Check mapped_shadows (BTreeMap O(log N))
            let sparse_hit = if let Ok(smap) = st.mapped_shadows.read()
                && let Some((&base, e)) = smap.range(..=va).next_back()
                && va.saturating_add(req) <= base.saturating_add(e.cap)
                && let Ok(slabs) = st.mapped_slabs.read()
                && let Some(slab) = slabs.get(e.slab_idx)
            {
                let res = VkCopyRef {
                    id: slab.bda,
                    base_bda: slab.bda,
                    buf_len: slab.capacity as u64,
                    guest_base: base as u64,
                    base_off: e.slab_off as u64,
                    slice_len: e.cap as u64,
                };
                if let Some(sp) = slab.sparse.as_ref()
                    && !sp.is_range_bound(e.slab_off + (va - base), req)
                {
                    Some((
                        res,
                        Some((Arc::clone(slab), e.slab_idx, base, e.slab_off + (va - base))),
                    ))
                } else {
                    Some((res, None))
                }
            } else {
                None
            };
            if let Some((res, need_bind)) = sparse_hit {
                if let Some((slab_arc, slab_idx, base, off)) = need_bind {
                    ensure_sparse_slab_range(st, &slab_arc, slab_idx, base, off, req, false);
                }
                return Some(res);
            }
            // 3. Check wide_shadows
            if st.wide_shadows_len.load(Ordering::Relaxed) > 0
                && let Ok(wide) = st.wide_shadows.read()
                && let Ok(slabs) = st.mapped_slabs.read()
            {
                for e in wide.iter().rev() {
                    if va >= e.base
                        && va.saturating_add(req) <= e.base.saturating_add(e.cap)
                        && let Some(slab) = slabs.get(e.slab_idx)
                    {
                        return Some(VkCopyRef {
                            id: slab.bda,
                            base_bda: slab.bda,
                            buf_len: slab.capacity as u64,
                            guest_base: e.base as u64,
                            base_off: e.slab_off as u64,
                            slice_len: e.cap as u64,
                        });
                    }
                }
            }
            None
        };
        if let Some(found) = find_existing() {
            return Some(found);
        }
        let _ = ensure_host_range_imported_hint(st, va, req, true, false);
        find_existing()
    }

    /// Pure-read lookup of 64 KiB pages covering `[at, at + len)` directly from `aux_memory_dir`
    /// + leaf `mem_dir.copy_info` (zero `VirtualQuery` / `safecopy`, safe under `cmd_ring.lock()`!).
    pub(crate) fn vk_card_pages_readonly(
        at: u64,
        len: u64,
        max_pages: usize,
    ) -> Vec<Option<(VkCopyRef, u64)>> {
        let Some(st) = get() else {
            return Vec::new();
        };
        let Some(dir) = st.aux_memory_dir.as_ref() else {
            return Vec::new();
        };
        if len == 0 || max_pages == 0 {
            return Vec::new();
        }
        let first_pg = at >> 16;
        let end = at.saturating_add(len);
        let needed = (end.saturating_sub(1) >> 16)
            .saturating_sub(first_pg)
            .saturating_add(1)
            .min(max_pages as u64) as usize;
        let max_dir = (victory_shader::emit::MEMORY_PAGES as usize).saturating_sub(1);
        let dir_u64 = dir.mapped.cast::<u64>();
        let Ok(md) = st.mem_dir.lock() else {
            return vec![None; needed];
        };
        let mut out = Vec::with_capacity(needed);
        for n in 0..needed {
            let pg = (first_pg as usize).saturating_add(n);
            if pg >= max_dir {
                out.push(None);
                continue;
            }
            let pair = unsafe { dir_u64.add(pg).read_volatile() };
            let copy_id = (pair as u32) & !victory_shader::emit::MEMORY_READ_ONLY;
            let page_off = (pair >> 32) as u64;
            if copy_id == 0 {
                out.push(None);
                continue;
            }
            if let Some((base_bda, buf_len)) = md.copy_info.get(copy_id as usize).copied().flatten()
            {
                out.push(Some((
                    VkCopyRef {
                        id: base_bda,
                        base_bda,
                        buf_len,
                        guest_base: (pg as u64) << 16,
                        base_off: page_off,
                        slice_len: 65_536,
                    },
                    page_off,
                )));
            } else {
                out.push(None);
            }
        }
        out
    }

    pub(crate) fn vk_mark_gpu_written(at: u64, len: u64) {
        let Some(st) = get() else {
            return;
        };
        if len == 0 {
            return;
        }
        mark_mem_dir_writable(st, at, len);
        if let Ok(va) = usize::try_from(at)
            && let Ok(bytes) = usize::try_from(len)
        {
            mark_mapped_gpu_written_known(st, va, bytes);
        }
    }

    pub(crate) fn vk_completed_seq() -> u64 {
        let Some(st) = get() else {
            return 0;
        };
        if let Ok(g) = st.cmd_ring.try_lock()
            && let Some(rs) = g.as_ref()
            && let Ok(done) = rs.ring.completed_value()
        {
            st.last_completed_seq.fetch_max(done, Ordering::Release);
            return done;
        }
        st.last_completed_seq.load(Ordering::Acquire)
    }

    pub(crate) fn vk_submit_init_cmd(
        f: impl FnOnce(&mut CommandRecorder<'_>),
    ) -> anyhow::Result<()> {
        let st = get().ok_or_else(|| anyhow::anyhow!("Vulkan bridge not initialized"))?;
        let mut guard = st.cmd_ring.lock().unwrap_or_else(|e| e.into_inner());
        let _ring_guard_flag = CmdRingThreadGuard::enter();
        let rs = guard
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Vulkan command ring unavailable"))?;
        let mut rec = rs.ring.begin()?;
        f(&mut rec);
        let sparse_wait = st
            .sparse_pool
            .as_ref()
            .and_then(|p| p.flush_pending_binds().ok().flatten());
        let seq = if let Some((sem, val)) = sparse_wait {
            rec.submit_and_wait_timeout_waiting_timeline(20_000_000_000, sem, val)?
        } else {
            rec.submit_and_wait_timeout(20_000_000_000)?
        };
        st.last_submit_seq.store(seq, Ordering::Release);
        Ok(())
    }

    pub(crate) fn record_rt_batch(list_id: usize, batch: crate::vk_rt::VkRtBatchCmd) {
        let Some(st) = get() else {
            return;
        };
        if let Ok(mut pool) = st.cmd_lists.lock() {
            pool.entry_mut(list_id).cmds.push(VkCmd::RtBatch(Box::new(batch)));
            st.vk_cmds_recorded.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_rt_copy_as(
        list_id: usize,
        src_as: Arc<victory_vulkan::PooledAccelerationStructure>,
        dst_as: Arc<victory_vulkan::PooledAccelerationStructure>,
        mode: vk::CopyAccelerationStructureModeKHR,
    ) {
        let Some(st) = get() else {
            return;
        };
        if let Ok(mut pool) = st.cmd_lists.lock() {
            pool.entry_mut(list_id)
                .cmds
                .push(VkCmd::RtCopyAs { src_as, dst_as, mode });
            st.vk_cmds_recorded.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_rt_leaves(list_id: usize, cmd: crate::vk_rt::VkRtLeavesCmd) {
        let Some(st) = get() else {
            return;
        };
        if let Ok(mut pool) = st.cmd_lists.lock() {
            pool.entry_mut(list_id).cmds.push(VkCmd::RtLeaves(Box::new(cmd)));
            st.vk_cmds_recorded.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn record_rt_seal(list_id: usize, cmd: crate::vk_rt::VkRtSealCmd) {
        let Some(st) = get() else {
            return;
        };
        if let Ok(mut pool) = st.cmd_lists.lock() {
            pool.entry_mut(list_id).cmds.push(VkCmd::RtSeal(Box::new(cmd)));
            st.vk_cmds_recorded.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Copies committed, readable guest pages in `[src_va, src_va + len)` into `dst`,
    /// zero-filling uncommitted holes. Always validates `MEM_COMMIT` via `VirtualQuery`
    /// BEFORE reading so `VICTORY_SOFT_VIEWS` placeholders are never fault-materialized
    /// under `mapped_shadows` locks, and wraps each committed copy in `safecopy::copy`
    /// so a concurrent `xmem` decommit cannot AV.
    unsafe fn copy_guest_or_zero(src_va: usize, dst: *mut u8, len: usize) {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
            PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
        };
        const READABLE: u32 =
            PAGE_READONLY | PAGE_READWRITE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE;
        let is_readable = |info: &MEMORY_BASIC_INFORMATION| {
            info.State == MEM_COMMIT
                && (info.Protect & (PAGE_GUARD | PAGE_NOACCESS)) == 0
                && (info.Protect & READABLE) != 0
        };
        if len == 0 {
            return;
        }
        let safecopy_on = crate::safecopy::on();
        let mut off = 0usize;
        while off < len {
            let cur = src_va + off;
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let q = unsafe {
                VirtualQuery(
                    cur as *const c_void,
                    &mut info,
                    std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
            if q == 0 || info.RegionSize == 0 {
                unsafe { std::ptr::write_bytes(dst.add(off), 0, len - off) };
                break;
            }
            let reg_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
            let step = reg_end.saturating_sub(cur).min(len - off);
            if step == 0 {
                unsafe { std::ptr::write_bytes(dst.add(off), 0, len - off) };
                break;
            }
            if is_readable(&info) {
                if safecopy_on {
                    if !unsafe { crate::safecopy::copy(dst.add(off), cur as *const u8, step) } {
                        // Concurrent decommit raced VirtualQuery: zero and salvage remaining committed pages.
                        unsafe { std::ptr::write_bytes(dst.add(off), 0, step) };
                        let mut p = 0usize;
                        while p < step {
                            let p_va = cur + p;
                            let mut sub_info: MEMORY_BASIC_INFORMATION =
                                unsafe { std::mem::zeroed() };
                            let sq = unsafe {
                                VirtualQuery(
                                    p_va as *const c_void,
                                    &mut sub_info,
                                    std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                                )
                            };
                            if sq == 0 || sub_info.RegionSize == 0 {
                                break;
                            }
                            let sub_end =
                                (sub_info.BaseAddress as usize).saturating_add(sub_info.RegionSize);
                            let sub_step = sub_end.saturating_sub(p_va).min(step - p);
                            if sub_step == 0 {
                                break;
                            }
                            if is_readable(&sub_info) {
                                let _ = unsafe {
                                    crate::safecopy::copy(
                                        dst.add(off + p),
                                        p_va as *const u8,
                                        sub_step,
                                    )
                                };
                            }
                            p += sub_step;
                        }
                    }
                } else {
                    unsafe { std::ptr::copy_nonoverlapping(cur as *const u8, dst.add(off), step) };
                }
            } else {
                unsafe { std::ptr::write_bytes(dst.add(off), 0, step) };
            }
            off += step;
        }
    }

    unsafe fn safe_copy_committed(src_va: usize, dst: *mut u8, len: usize) {
        unsafe { copy_guest_or_zero(src_va, dst, len) };
    }

    fn alloc_mapped_slab_slice_ex(
        st: &BridgeState,
        alloc_bytes: usize,
        prefer_vram: bool,
        vram_only: bool,
    ) -> Option<(usize, usize, Arc<MappedBdaBuffer>)> {
        let mut alloc = st.mapped_slab_alloc.lock().unwrap_or_else(|e| e.into_inner());
        // Reserve 384 MiB for `prefer_vram=true` UAVs when `vram_max_bytes >= 768 MiB` (else half)
        // so large hot read/constant heaps (e.g. 174 MiB `0xd6c0000`) AND UAV buffers both fit in VRAM.
        let reserve_bytes = if alloc.vram_max_bytes >= (768 << 20) {
            384 << 20
        } else {
            alloc.vram_max_bytes / 2
        };
        let vram_budget = if prefer_vram {
            alloc.vram_max_bytes
        } else {
            alloc.vram_max_bytes.saturating_sub(reserve_bytes)
        };
        if vram_budget > 0 {
            // Check ALL existing VRAM slab chunks (newest first, then earlier slack) so a single
            // large slice forcing chunk 2 never permanently abandons tens of MiB of chunk 1 VRAM.
            if !alloc.vram_chunks.is_empty() {
                let slabs = st.mapped_slabs.read().unwrap_or_else(|e| e.into_inner());
                for &mut (vidx, ref mut vcur) in alloc.vram_chunks.iter_mut().rev() {
                    let Some(vbuf) = slabs.get(vidx) else {
                        continue;
                    };
                    let guard = if vbuf.capacity >= (64 << 20)
                        && alloc_bytes + (4 << 20) <= vbuf.capacity
                    {
                        4 << 20
                    } else {
                        0
                    };
                    let usable = vbuf.capacity.saturating_sub(guard);
                    if vcur.saturating_add(alloc_bytes) <= usable {
                        let off = *vcur;
                        *vcur = off + alloc_bytes;
                        let vbuf = Arc::clone(vbuf);
                        drop(slabs);
                        let new_vram_total = st
                            .vram_shadow_bytes
                            .fetch_add(alloc_bytes as u64, Ordering::Relaxed)
                            + alloc_bytes as u64;
                        st.mapped_shadow_bytes
                            .store(new_vram_total + alloc.host_used as u64, Ordering::Relaxed);
                        return Some((vidx, off, vbuf));
                    }
                }
            }
            if alloc.vram_used.saturating_add(alloc_bytes) <= vram_budget {
                let avail = vram_budget - alloc.vram_used;
                let new_cap = alloc_bytes.max(alloc.vram_chunk_bytes.min(avail));
                if let Some(new_chunk) =
                    create_device_local_bda_buffer(st.backend.device.clone(), new_cap)
                {
                    let new_arc = Arc::new(new_chunk);
                    let new_idx = {
                        let mut slabs = st.mapped_slabs.write().unwrap_or_else(|e| e.into_inner());
                        let idx = slabs.len();
                        slabs.push(Arc::clone(&new_arc));
                        idx
                    };
                    alloc.vram_chunks.push((new_idx, alloc_bytes));
                    alloc.vram_used += new_cap;
                    let new_vram_total = st
                        .vram_shadow_bytes
                        .fetch_add(alloc_bytes as u64, Ordering::Relaxed)
                        + alloc_bytes as u64;
                    st.mapped_shadow_bytes
                        .store(new_vram_total + alloc.host_used as u64, Ordering::Relaxed);
                    tracing::info!(
                        chunk_idx = new_idx,
                        chunk_mb = new_cap >> 20,
                        vram_alloc_mb = alloc.vram_used >> 20,
                        vram_used_mb = new_vram_total >> 20,
                        prefer_vram,
                        "[victory-vulkan] allocated DEVICE_LOCAL VRAM slab chunk"
                    );
                    return Some((new_idx, 0, new_arc));
                }
            }
        }
        if vram_only {
            return None;
        }
        // Check existing host slab chunks (newest first, then earlier slack) before growing.
        if !alloc.host_chunks.is_empty() {
            let slabs = st.mapped_slabs.read().unwrap_or_else(|e| e.into_inner());
            for &mut (hidx, ref mut hcur) in alloc.host_chunks.iter_mut().rev() {
                let Some(hbuf) = slabs.get(hidx) else {
                    continue;
                };
                let guard = if hbuf.capacity >= (64 << 20)
                    && alloc_bytes + (4 << 20) <= hbuf.capacity
                {
                    4 << 20
                } else {
                    0
                };
                let usable = hbuf.capacity.saturating_sub(guard);
                if hcur.saturating_add(alloc_bytes) <= usable {
                    let off = *hcur;
                    *hcur = off + alloc_bytes;
                    let hbuf = Arc::clone(hbuf);
                    drop(slabs);
                    alloc.host_used += alloc_bytes;
                    let vram_used = st.vram_shadow_bytes.load(Ordering::Relaxed);
                    st.mapped_shadow_bytes
                        .store(vram_used + alloc.host_used as u64, Ordering::Relaxed);
                    return Some((hidx, off, hbuf));
                }
            }
        }
        let total_host_and_vram =
            alloc.host_used + (st.vram_shadow_bytes.load(Ordering::Relaxed) as usize);
        let avail_budget = alloc.max_bytes.saturating_sub(total_host_and_vram);
        if alloc_bytes > avail_budget {
            static FULL_LOG: AtomicU64 = AtomicU64::new(0);
            if FULL_LOG.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::warn!(
                    used_mb = total_host_and_vram >> 20,
                    req_bytes = alloc_bytes,
                    max_mb = alloc.max_bytes >> 20,
                    "[victory-vulkan] mapped_slabs max budget reached; refusing unsafe wrap"
                );
            }
            return None;
        }
        // Step down chunk size (128 -> 64 -> 32 -> 16 -> 8 MiB) while ALWAYS preserving a >= 4 MiB
        // guard tail so unbounded bindless shader reads past a slice end can never trigger an
        // `Xid 13` GPU MMU fault.
        let min_guarded = alloc_bytes
            .saturating_add(4 << 20)
            .next_multiple_of(64 << 10);
        let desired_cap = min_guarded.max(alloc.chunk_bytes).min(avail_budget);
        let mut try_caps: Vec<usize> = Vec::with_capacity(7);
        let mut c = desired_cap;
        while c >= (8 << 20) && c >= min_guarded {
            try_caps.push(c);
            c /= 2;
        }
        let exact_cap = alloc_bytes.next_multiple_of(64 << 10).min(avail_budget);
        if try_caps.is_empty() && avail_budget >= alloc_bytes {
            try_caps.push(min_guarded.min(avail_budget).max(alloc_bytes));
        }
        if exact_cap >= alloc_bytes && !try_caps.contains(&exact_cap) {
            try_caps.push(exact_cap);
        }
        let mut allocated: Option<(usize, MappedBdaBuffer)> = None;
        'slab_retry: for attempt in 0..16 {
            if attempt > 0 {
                if VK_DEVICE_LOST.load(Ordering::Acquire) {
                    break;
                }
                // If concurrent PSO compiler workers are spiking host commit (`dxil-spirv` +
                // NVIDIA LLVM), pause briefly until compiler arenas drain instead of spamming
                // `vkAllocateMemory` and permanently dropping `MEM_MAPPED` buffers.
                if st.pso_slow_pending.load(Ordering::Acquire) > 0 {
                    for _ in 0..10 {
                        if VK_DEVICE_LOST.load(Ordering::Acquire)
                            || st.pso_slow_pending.load(Ordering::Acquire) == 0
                        {
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(50));
                    }
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(40));
                }
            }
            for &try_cap in &try_caps {
                if let Some(chunk) =
                    create_mapped_bda_buffer_ex(st.backend.device.clone(), try_cap, false)
                {
                    allocated = Some((try_cap, chunk));
                    break 'slab_retry;
                }
            }
        }
        let Some((new_cap, new_chunk)) = allocated else {
            tracing::warn!(
                new_mb = desired_cap >> 20,
                req_bytes = alloc_bytes,
                "[victory-vulkan] failed to allocate host mapped_slab chunk"
            );
            return None;
        };
        let new_arc = Arc::new(new_chunk);
        let new_idx = {
            let mut slabs = st.mapped_slabs.write().unwrap_or_else(|e| e.into_inner());
            let idx = slabs.len();
            slabs.push(Arc::clone(&new_arc));
            idx
        };
        alloc.host_chunks.push((new_idx, alloc_bytes));
        alloc.host_used += alloc_bytes;
        let vram_used = st.vram_shadow_bytes.load(Ordering::Relaxed);
        st.mapped_shadow_bytes
            .store(vram_used + alloc.host_used as u64, Ordering::Relaxed);
        tracing::info!(
            chunk_idx = new_idx,
            chunk_mb = new_cap >> 20,
            host_used_mb = alloc.host_used >> 20,
            "[victory-vulkan] allocated host mapped_slab chunk"
        );
        Some((new_idx, 0, new_arc))
    }

    #[inline]
    fn is_all_zero_bytes(data: &[u8]) -> bool {
        let mut chunks = data.chunks_exact(8);
        for c in &mut chunks {
            if u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) != 0 {
                return false;
            }
        }
        chunks.remainder().iter().all(|&b| b == 0)
    }

    #[inline]
    fn wait_sparse_init_idle(st: &BridgeState) {
        while st.sparse_init_in_flight.load(Ordering::Acquire) > 0 {
            std::thread::yield_now();
        }
    }

    /// Ensures physical sparse tiles covering `[off, off + len)` are bound in `st.sparse_pool`,
    /// queueing GPU `vkCmdFillBuffer(..., 0)` + initial non-zero guest RAM copies for any tiles
    /// that transitioned from `TILE_UNBOUND` -> bound. Holds `sparse_init_in_flight` across the
    /// entire `ensure_range` -> guest-copy -> `slab_uploads` enqueue window so `flush_slab_uploads`
    /// and `sparse_pool.flush_pending_binds()` can NEVER submit a newly bound tile before its
    /// zero-fill and initial guest pages are recorded in the same command buffer. Must be called
    /// with ZERO `mapped_slabs` / `mapped_shadows` locks held!
    fn ensure_sparse_slab_range(
        st: &BridgeState,
        slab: &MappedBdaBuffer,
        _slab_idx: usize,
        base: usize,
        off: usize,
        len: usize,
        prefer_vram: bool,
    ) {
        let Some(sp) = slab.sparse.as_ref() else {
            return;
        };
        let Some(pool) = st.sparse_pool.as_ref() else {
            return;
        };
        if sp.is_range_bound(off, len) {
            return;
        }
        struct SparseInitGuard<'a>(&'a AtomicUsize);
        impl Drop for SparseInitGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Release);
            }
        }
        st.sparse_init_in_flight.fetch_add(1, Ordering::AcqRel);
        let _init_guard = SparseInitGuard(&st.sparse_init_in_flight);
        let newly_bound = sp.ensure_range(pool, off, len, prefer_vram);
        if newly_bound.is_empty() {
            return;
        }
        let safecopy_on = crate::safecopy::on();
        let mut zero_fills: Vec<(vk::Buffer, u64, u64)> = Vec::with_capacity(newly_bound.len());
        let mut local_pending: Vec<SlabHostCopy> = Vec::new();
        let mut page_buf = vec![0u8; crate::watch::PAGE];
        for &(tile_off, tile_len) in &newly_bound {
            if tile_len >= 4 {
                zero_fills.push((slab.buffer, tile_off as u64, (tile_len & !3) as u64));
            }
            let mut cur = 0usize;
            while cur < tile_len {
                let nbytes = (tile_len - cur).min(crate::watch::PAGE);
                let gva = base.saturating_add(tile_off + cur);
                let dst = &mut page_buf[..nbytes];
                unsafe {
                    if safecopy_on {
                        if !crate::safecopy::copy(dst.as_mut_ptr(), gva as *const u8, nbytes) {
                            copy_guest_or_zero(gva, dst.as_mut_ptr(), nbytes);
                        }
                    } else {
                        copy_guest_or_zero(gva, dst.as_mut_ptr(), nbytes);
                    }
                }
                if !is_all_zero_bytes(dst) {
                    let _ = stage_slab_bytes_copy(
                        st,
                        slab,
                        tile_off + cur,
                        dst,
                        &mut local_pending,
                    );
                }
                cur += nbytes;
            }
        }
        if (!zero_fills.is_empty() || !local_pending.is_empty())
            && let Ok(mut q) = st.slab_uploads.lock()
        {
            q.pending_zero_fills.extend(zero_fills);
            q.pending_host.extend(local_pending);
            st.slab_uploads_pending.store(true, Ordering::Release);
        }
    }

    fn lookup_mapped_shadow_full(
        st: &BridgeState,
        va: usize,
        len: usize,
    ) -> Option<(usize, usize, usize, bool)> {
        let end = va.checked_add(len)?;
        if let Ok(map) = st.mapped_shadows.read()
            && let Some((&base, e)) = map.range(..=va).next_back()
            && end <= base.saturating_add(e.cap)
        {
            return Some((
                base,
                e.slab_idx,
                e.slab_off + (va - base),
                e.asking > 0 && e.asking != u64::MAX,
            ));
        }
        if st.wide_shadows_len.load(Ordering::Relaxed) > 0
            && let Ok(wide) = st.wide_shadows.read()
        {
            for e in wide.iter() {
                if va >= e.base && end <= e.base.saturating_add(e.cap) {
                    return Some((e.base, e.slab_idx, e.slab_off + (va - e.base), false));
                }
            }
        }
        None
    }

    fn lookup_mapped_shadow_loc(st: &BridgeState, va: usize, len: usize) -> Option<(usize, usize)> {
        lookup_mapped_shadow_full(st, va, len).map(|(_, slab_idx, off, _)| (slab_idx, off))
    }

    fn lookup_mapped_shadow_bda_loc_pref(
        st: &BridgeState,
        va: usize,
        len: usize,
        prefer_vram: bool,
    ) -> Option<(vk::DeviceAddress, u8)> {
        let (base, slab_idx, off, watched) = lookup_mapped_shadow_full(st, va, len)?;
        let (bda, loc, need_bind) = {
            let slabs = st.mapped_slabs.read().ok()?;
            let slab = slabs.get(slab_idx)?;
            let loc = match (slab.is_device_local, watched) {
                (false, true) => 1,
                (true, true) => 2,
                (false, false) => 3,
                (true, false) => 4,
            };
            let need_bind = if let Some(sp) = slab.sparse.as_ref()
                && !sp.is_range_bound(off, len)
            {
                Some(Arc::clone(slab))
            } else {
                None
            };
            (slab.bda + off as u64, loc, need_bind)
        };
        if let Some(slab_arc) = need_bind {
            ensure_sparse_slab_range(st, &slab_arc, slab_idx, base, off, len, prefer_vram);
        }
        Some((bda, loc))
    }

    fn lookup_mapped_shadow_buf(st: &BridgeState, va: usize, len: usize) -> Option<(vk::Buffer, u64)> {
        let (base, slab_idx, off, _) = lookup_mapped_shadow_full(st, va, len)?;
        let (buf, need_bind) = {
            let slabs = st.mapped_slabs.read().ok()?;
            let slab = slabs.get(slab_idx)?;
            let need_bind = if let Some(sp) = slab.sparse.as_ref()
                && !sp.is_range_bound(off, len)
            {
                Some(Arc::clone(slab))
            } else {
                None
            };
            (slab.buffer, need_bind)
        };
        if let Some(slab_arc) = need_bind {
            ensure_sparse_slab_range(st, &slab_arc, slab_idx, base, off, len, false);
        }
        Some((buf, off as u64))
    }

    fn mark_mapped_gpu_written_known(st: &BridgeState, va: usize, len: usize) {
        if va < 0x10000 || len == 0 || len > (128 << 20) {
            return;
        }
        let first_pg = va >> 16;
        let last_pg = va.saturating_add(len.saturating_sub(1)) >> 16;
        if let Ok(set) = st.gpu_written_mapped.read()
            && (first_pg..=last_pg).all(|pg| set.contains(&pg))
        {
            return;
        }
        if let Ok(mut set) = st.gpu_written_mapped.write()
            && set.len() < 65536
        {
            for pg in first_pg..=last_pg {
                set.insert(pg);
            }
        }
    }

    /// Pure-leaf snapshot of GPU-written 64 KiB page indices overlapping `[min_va, max_va)`,
    /// sorted for O(log N) binary search so `st.gpu_written_mapped` is NEVER held across
    /// guest memory reads or `st.slab_uploads` locks.
    fn snapshot_gpu_written_pages(st: &BridgeState, min_va: usize, max_va: usize) -> Vec<usize> {
        if max_va <= min_va {
            return Vec::new();
        }
        let Ok(gw) = st.gpu_written_mapped.read() else {
            return Vec::new();
        };
        if gw.is_empty() {
            return Vec::new();
        }
        let first_pg = min_va >> 16;
        let last_pg = max_va.saturating_sub(1) >> 16;
        let mut out = Vec::new();
        if last_pg.saturating_sub(first_pg) < gw.len() {
            for pg in first_pg..=last_pg {
                if gw.contains(&pg) {
                    out.push(pg);
                }
            }
        } else {
            for &pg in gw.iter() {
                if pg >= first_pg && pg <= last_pg {
                    out.push(pg);
                }
            }
            out.sort_unstable();
        }
        out
    }

    #[inline]
    fn gpu_written_has(gw_pages: &[usize], pg: usize) -> bool {
        !gw_pages.is_empty() && gw_pages.binary_search(&pg).is_ok()
    }

    fn sync_copy_private_run(
        st: &BridgeState,
        slab: &MappedBdaBuffer,
        slab_idx: usize,
        slab_off: usize,
        base: usize,
        run_lo: usize,
        run_hi: usize,
        use_queue: bool,
        safecopy_on: bool,
        pending_out: &mut Vec<SlabHostCopy>,
    ) {
        if run_hi <= run_lo {
            return;
        }
        let dst_off = slab_off + (run_lo - base);
        let nbytes = run_hi - run_lo;
        if dst_off.saturating_add(nbytes) > slab.capacity {
            return;
        }
        if let Some(sp) = slab.sparse.as_ref()
            && !sp.is_range_bound(dst_off, nbytes)
        {
            // Always bind sparse tiles touched by CPU writes (even all-zero initializations) so
            // subsequent raw `SLOT_MEMORY` shader writes/atomics never hit `TILE_UNBOUND` and drop.
            ensure_sparse_slab_range(st, slab, slab_idx, base, dst_off, nbytes, false);
        }
        if use_queue {
            let _ = stage_slab_guest_copy(
                st,
                slab,
                dst_off,
                run_lo,
                nbytes,
                true,
                pending_out,
            );
        } else if safecopy_on {
            let _ =
                unsafe { crate::safecopy::copy(slab.mapped.add(dst_off), run_lo as *const u8, nbytes) };
        } else {
            unsafe {
                std::ptr::copy_nonoverlapping(run_lo as *const u8, slab.mapped.add(dst_off), nbytes);
            }
        }
    }

    fn sync_refresh_dirty_range(
        st: &BridgeState,
        slab: &MappedBdaBuffer,
        base: usize,
        slab_off: usize,
        range_lo: usize,
        range_hi: usize,
        gw_pages: &[usize],
        updated_pages: &mut u64,
        pending_out: &mut Vec<SlabHostCopy>,
    ) {
        if range_hi <= range_lo || range_lo < base {
            return;
        }
        let end = range_hi;
        // Always stage via SlabUploadQueue (with ZERO locks held across guest reads) so live
        // GPU draws never observe mid-flight CPU overwrites and soft-view faults cannot deadlock.
        let mut p = range_lo;
        while p < end {
            if gpu_written_has(gw_pages, p >> 16) {
                p = end.min(((p >> 16) + 1) << 16);
                continue;
            }
            let span_lo = p;
            while p < end && !gpu_written_has(gw_pages, p >> 16) {
                p = end.min(((p >> 16) + 1) << 16);
            }
            let span_hi = p;
            let nbytes = span_hi - span_lo;
            let span_dst_off = slab_off + (span_lo - base);
            if nbytes > 0
                && span_dst_off.saturating_add(nbytes) <= slab.capacity
                && stage_slab_guest_copy(
                    st,
                    slab,
                    span_dst_off,
                    span_lo,
                    nbytes,
                    false,
                    pending_out,
                )
            {
                *updated_pages += span_hi
                    .div_ceil(crate::watch::PAGE)
                    .saturating_sub(span_lo / crate::watch::PAGE)
                    as u64;
            }
        }
    }

    /// Synchronizes all `watch`-tracked `mapped_slabs` regions with exact CPU-written pages
    /// reported by `crate::watch::scan_published_batch` / `writes_since_views_batch` (`MEM_MAPPED`)
    /// and direct 4 KiB `kernel_writes_batch_4k` (`MEM_PRIVATE | MEM_WRITE_WATCH`). Must only be
    /// called with ZERO BridgeState locks held.
    fn sync_mapped_shadows_from_watch(st: &BridgeState) {
        if st.mapped_shadow_bytes.load(Ordering::Relaxed) == 0 {
            return;
        }
        let ws_t0 = Instant::now();
        let Ok(mut scratch) = st.wsync_scratch.lock() else {
            return;
        };
        let written_max = crate::watch::written_max_w();
        let has_shadow_events = st.new_or_dirty_pending.load(Ordering::Acquire);
        let has_priv = st.has_private_shadows.load(Ordering::Acquire);
        let has_wide = st.wide_shadows_len.load(Ordering::Relaxed) > 0;
        let has_wide_dirty = st.wide_shadows_dirty.load(Ordering::Acquire);
        let (new_unpub_seq, unpub_ok) = crate::watch::drain_unpub_blocks_since(
            scratch.last_unpub_seq,
            &mut scratch.unpub_blocks_buf,
        );
        let fast_unchanged = scratch.initialized
            && !has_shadow_events
            && !has_priv
            && !has_wide_dirty
            && scratch.pending_need_watch.is_empty()
            && scratch.pending_wide_need_watch.is_empty()
            && unpub_ok
            && scratch.unpub_blocks_buf.is_empty()
            && written_max == scratch.last_written_max;
        if fast_unchanged {
            scratch.last_unpub_seq = new_unpub_seq;
            st.vk_watch_sync_us
                .fetch_add(ws_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            return;
        }

        let WsyncScratch {
            initialized,
            last_unpub_seq,
            last_written_max,
            dirty_ranges_list,
            clean_list,
            dirty_priv_ranges_list,
            private_list,
            private_query,
            pending_need_watch,
            pending_wide_need_watch,
            dirty_pages_buf,
            dirty_pages_work,
            dirty_copied_pages,
            slab_pending_tmp,
            unpub_blocks_buf,
            dirty_bases_tmp,
            query,
            gpu_clear_pages,
            asking_updates,
            prof_region_pages,
            prof_last_log_ms,
        } = &mut *scratch;
        dirty_ranges_list.clear();
        clean_list.clear();
        dirty_priv_ranges_list.clear();
        private_list.clear();
        private_query.clear();
        dirty_pages_work.clear();
        dirty_copied_pages.clear();
        slab_pending_tmp.clear();
        dirty_bases_tmp.clear();
        query.clear();
        gpu_clear_pages.clear();
        asking_updates.clear();

        if has_shadow_events
            && let Ok(mut v) = st.new_or_dirty_shadows.lock()
        {
            dirty_bases_tmp.append(&mut *v);
            st.new_or_dirty_pending.store(false, Ordering::Release);
        }
        if dirty_bases_tmp.len() > 1 {
            dirty_bases_tmp.sort_unstable();
            dirty_bases_tmp.dedup();
        }

        let incremental = *initialized && unpub_ok;
        let mut unwatched_cnt = 0u64;
        if incremental {
            *last_unpub_seq = new_unpub_seq;
            if !dirty_bases_tmp.is_empty() {
                match st.mapped_shadows.write() {
                    Ok(mut map) => {
                        for &base in dirty_bases_tmp.iter() {
                            if let Some(e) = map.get_mut(&base) {
                                if !e.dirty_ranges.is_empty() {
                                    let mut ranges = std::mem::take(&mut e.dirty_ranges);
                                    merge_dirty_ranges(&mut ranges);
                                    if e.is_private_ww {
                                        dirty_priv_ranges_list.push((
                                            base,
                                            e.cap,
                                            e.slab_idx,
                                            e.slab_off,
                                            e.alloc_base,
                                            ranges,
                                        ));
                                    } else {
                                        dirty_ranges_list.push((
                                            base,
                                            e.cap,
                                            e.slab_idx,
                                            e.slab_off,
                                            ranges,
                                        ));
                                        if e.asking == 0 {
                                            pending_need_watch.push(base);
                                        }
                                    }
                                } else if !e.is_private_ww && e.asking != u64::MAX {
                                    pending_need_watch.push(base);
                                }
                            }
                        }
                        for &block in unpub_blocks_buf.iter() {
                            let pg_va = block * crate::watch::PAGE;
                            if let Some((&base, e)) = map.range(..=pg_va).next_back()
                                && pg_va < base.saturating_add(e.cap)
                                && !e.is_private_ww
                                && e.asking != u64::MAX
                            {
                                pending_need_watch.push(base);
                            }
                        }
                        if !pending_need_watch.is_empty() {
                            pending_need_watch.sort_unstable();
                            pending_need_watch.dedup();
                            for &base in pending_need_watch.iter() {
                                if let Some(e) = map.get(&base)
                                    && !e.is_private_ww
                                    && e.asking != u64::MAX
                                {
                                    clean_list.push((
                                        base,
                                        e.cap,
                                        e.slab_idx,
                                        e.slab_off,
                                        e.asking,
                                    ));
                                }
                            }
                        }
                        if has_priv {
                            for (&base, e) in map.iter() {
                                if !e.is_private_ww {
                                    continue;
                                }
                                if e.asking == u64::MAX {
                                    unwatched_cnt += 1;
                                } else {
                                    private_list.push((
                                        base,
                                        e.cap,
                                        e.slab_idx,
                                        e.slab_off,
                                        e.alloc_base,
                                        e.asking,
                                    ));
                                }
                            }
                        }
                    }
                    Err(_) => return,
                }
            } else if has_priv || !unpub_blocks_buf.is_empty() || !pending_need_watch.is_empty() {
                match st.mapped_shadows.read() {
                    Ok(map) => {
                        for &block in unpub_blocks_buf.iter() {
                            let pg_va = block * crate::watch::PAGE;
                            if let Some((&base, e)) = map.range(..=pg_va).next_back()
                                && pg_va < base.saturating_add(e.cap)
                                && !e.is_private_ww
                                && e.asking != u64::MAX
                            {
                                pending_need_watch.push(base);
                            }
                        }
                        if !pending_need_watch.is_empty() {
                            pending_need_watch.sort_unstable();
                            pending_need_watch.dedup();
                            for &base in pending_need_watch.iter() {
                                if let Some(e) = map.get(&base)
                                    && !e.is_private_ww
                                    && e.asking != u64::MAX
                                {
                                    clean_list.push((
                                        base,
                                        e.cap,
                                        e.slab_idx,
                                        e.slab_off,
                                        e.asking,
                                    ));
                                }
                            }
                        }
                        if has_priv {
                            for (&base, e) in map.iter() {
                                if !e.is_private_ww {
                                    continue;
                                }
                                if e.asking == u64::MAX {
                                    unwatched_cnt += 1;
                                } else {
                                    private_list.push((
                                        base,
                                        e.cap,
                                        e.slab_idx,
                                        e.slab_off,
                                        e.alloc_base,
                                        e.asking,
                                    ));
                                }
                            }
                        }
                    }
                    Err(_) => return,
                }
            }
        } else {
            match st.mapped_shadows.write() {
                Ok(mut map) => {
                    for (&base, e) in map.iter_mut() {
                        if !e.dirty_ranges.is_empty() {
                            let mut ranges = std::mem::take(&mut e.dirty_ranges);
                            merge_dirty_ranges(&mut ranges);
                            if e.is_private_ww {
                                dirty_priv_ranges_list.push((
                                    base,
                                    e.cap,
                                    e.slab_idx,
                                    e.slab_off,
                                    e.alloc_base,
                                    ranges,
                                ));
                            } else {
                                dirty_ranges_list.push((
                                    base,
                                    e.cap,
                                    e.slab_idx,
                                    e.slab_off,
                                    ranges,
                                ));
                            }
                        }
                        if e.is_private_ww {
                            if e.asking == u64::MAX {
                                unwatched_cnt += 1;
                            } else {
                                private_list.push((
                                    base,
                                    e.cap,
                                    e.slab_idx,
                                    e.slab_off,
                                    e.alloc_base,
                                    e.asking,
                                ));
                            }
                        } else if e.asking == u64::MAX {
                            unwatched_cnt += 1;
                        } else {
                            clean_list.push((base, e.cap, e.slab_idx, e.slab_off, e.asking));
                        }
                    }
                }
                Err(_) => return,
            }
        }

        let slabs_snap: Vec<Arc<MappedBdaBuffer>> = match st.mapped_slabs.read() {
            Ok(s) if !s.is_empty() => s.clone(),
            _ => return,
        };
        let mut updated_pages = 0u64;
        let mut copy_us = 0u64;
        let mut dirty_unpub: Vec<usize> = Vec::new();
        // Step 1: Arm watch guards on remapped sub-ranges BEFORE sampling `dirty_pages_since`
        // so the journal writes produced by `writes_since_views_batch` fall into THIS batch's
        // `new_max` (and are skipped from `dirty_pages_buf` since Step 3 copies every byte of
        // `[r_lo, r_hi)` strictly AFTER `new_max` — eliminating 100% of cross-batch double copies).
        let dirty_watch_res = if !dirty_ranges_list.is_empty() {
            query.clear();
            for &(_, _, _, _, ref ranges) in dirty_ranges_list.iter() {
                for &(r_lo, r_hi) in ranges {
                    query.push((r_lo, r_hi, 0));
                }
            }
            let res = crate::watch::writes_since_views_batch(query);
            query.clear();
            res
        } else {
            Vec::new()
        };
        // Step 2: Sample `dirty_pages_since` NOW (strictly after Step 1's guard arm and strictly
        // before Step 3's guest copy) when running incrementally.
        let mut had_new_dirty_pages = false;
        let mut inc_new_max = *last_written_max;
        if incremental {
            let written_max_now = crate::watch::written_max_w();
            if written_max_now > *last_written_max {
                had_new_dirty_pages = true;
                inc_new_max =
                    crate::watch::dirty_pages_since(*last_written_max, dirty_pages_buf);
                *last_written_max = inc_new_max;
            }
        }
        // Step 3: Copy remapped `mapped_shadows` sub-ranges with ZERO locks held across guest reads.
        if !dirty_ranges_list.is_empty() {
            let cp_t0 = Instant::now();
            let mut wres_iter = dirty_watch_res.into_iter();
            for &(base, _cap, slab_idx, slab_off, ref ranges) in dirty_ranges_list.iter() {
                let mut any_unpub = false;
                let mut max_asking = 0u64;
                for _ in 0..ranges.len() {
                    if let Some(Some((a, _, unpub))) = wres_iter.next() {
                        if unpub {
                            any_unpub = true;
                        }
                        if a > max_asking {
                            max_asking = a;
                        }
                    }
                }
                if any_unpub {
                    dirty_unpub.push(base);
                }
                if max_asking > 0 {
                    asking_updates.push((base, slab_idx, slab_off, max_asking));
                }
                let Some(slab) = slabs_snap.get(slab_idx) else {
                    continue;
                };
                let min_va = ranges.first().map_or(0, |&(lo, _)| lo);
                let max_va = ranges.last().map_or(0, |&(_, hi)| hi);
                let gw_pages = snapshot_gpu_written_pages(st, min_va, max_va);
                for &(r_lo, r_hi) in ranges {
                    sync_refresh_dirty_range(
                        st,
                        slab,
                        base,
                        slab_off,
                        r_lo,
                        r_hi,
                        &gw_pages,
                        &mut updated_pages,
                        slab_pending_tmp,
                    );
                    let p_lo = r_lo / crate::watch::PAGE;
                    let p_hi = r_hi.div_ceil(crate::watch::PAGE);
                    if p_lo < p_hi {
                        add_dirty_range(dirty_copied_pages, p_lo, p_hi);
                    }
                }
            }
            merge_dirty_ranges(dirty_copied_pages);
            copy_us += cp_t0.elapsed().as_micros() as u64;
        }
        if !dirty_priv_ranges_list.is_empty() {
            private_query.clear();
            for &(_, _, _, _, alloc_base, ref ranges) in dirty_priv_ranges_list.iter() {
                for &(r_lo, r_hi) in ranges {
                    private_query.push((alloc_base, r_lo, r_hi, 0));
                }
            }
            let _dirty_priv_res = crate::watch::kernel_writes_batch_4k(private_query);
            private_query.clear();
            let cp_t0 = Instant::now();
            for &(base, _cap, slab_idx, slab_off, _, ref ranges) in dirty_priv_ranges_list.iter() {
                let Some(slab) = slabs_snap.get(slab_idx) else {
                    continue;
                };
                let min_va = ranges.first().map_or(0, |&(lo, _)| lo);
                let max_va = ranges.last().map_or(0, |&(_, hi)| hi);
                let gw_pages = snapshot_gpu_written_pages(st, min_va, max_va);
                for &(r_lo, r_hi) in ranges {
                    sync_refresh_dirty_range(
                        st,
                        slab,
                        base,
                        slab_off,
                        r_lo,
                        r_hi,
                        &gw_pages,
                        &mut updated_pages,
                        slab_pending_tmp,
                    );
                }
            }
            copy_us += cp_t0.elapsed().as_micros() as u64;
        }
        fn copy_pages_fn(
            st: &BridgeState,
            base: usize,
            end: usize,
            slab: &MappedBdaBuffer,
            slab_off: usize,
            pages: &[usize],
            copy_us: &mut u64,
            updated_pages: &mut u64,
            gpu_clear_pages: &mut Vec<usize>,
            pending_out: &mut Vec<SlabHostCopy>,
        ) {
            let cp_t0 = Instant::now();
            // Always stage via SlabUploadQueue (fixes host-slab CPU/GPU race on in-flight batches).
            let mut i = 0usize;
            while i < pages.len() {
                let first_pg = pages[i];
                let mut last_pg = first_pg;
                while i + 1 < pages.len() && pages[i + 1] == last_pg + 1 {
                    i += 1;
                    last_pg = pages[i];
                }
                let run_lo = (first_pg * crate::watch::PAGE).max(base);
                let run_hi = ((last_pg + 1) * crate::watch::PAGE).min(end);
                if run_hi > run_lo {
                    let dst_off = slab_off + (run_lo - base);
                    let nbytes = run_hi - run_lo;
                    let _ = stage_slab_guest_copy(
                        st,
                        slab,
                        dst_off,
                        run_lo,
                        nbytes,
                        true,
                        pending_out,
                    );
                    *updated_pages += (last_pg - first_pg + 1) as u64;
                }
                i += 1;
            }
            *copy_us += cp_t0.elapsed().as_micros() as u64;
            gpu_clear_pages.extend_from_slice(pages);
        }
        fn copy_pages_4k_fn(
            st: &BridgeState,
            base: usize,
            end: usize,
            slab: &MappedBdaBuffer,
            slab_idx: usize,
            slab_off: usize,
            pages: &[(usize, u16)],
            copy_us: &mut u64,
            updated_pages: &mut u64,
            gpu_clear_pages: &mut Vec<usize>,
            pending_out: &mut Vec<SlabHostCopy>,
        ) {
            let cp_t0 = Instant::now();
            // Always stage via SlabUploadQueue (fixes host-slab CPU/GPU race on in-flight batches).
            let use_queue = true;
            let safecopy_on = crate::safecopy::on();
            let mut cur_run: Option<(usize, usize)> = None;
            for &(pg, parts) in pages {
                let mut m = parts;
                while m != 0 {
                    let start_bit = m.trailing_zeros() as usize;
                    let run_bits = (m >> start_bit).trailing_ones() as usize;
                    if start_bit + run_bits >= 16 {
                        m = 0;
                    } else {
                        m &= !(((1u16 << run_bits) - 1) << start_bit);
                    }
                    let seg_lo = (pg * crate::watch::PAGE + start_bit * 4096).max(base);
                    let seg_hi =
                        (pg * crate::watch::PAGE + (start_bit + run_bits) * 4096).min(end);
                    if seg_hi > seg_lo {
                        match cur_run {
                            Some((r_lo, r_hi)) if seg_lo == r_hi => {
                                cur_run = Some((r_lo, seg_hi));
                            }
                            Some((r_lo, r_hi)) => {
                                sync_copy_private_run(
                                    st,
                                    slab,
                                    slab_idx,
                                    slab_off,
                                    base,
                                    r_lo,
                                    r_hi,
                                    use_queue,
                                    safecopy_on,
                                    pending_out,
                                );
                                cur_run = Some((seg_lo, seg_hi));
                            }
                            None => cur_run = Some((seg_lo, seg_hi)),
                        }
                    }
                }
            }
            if let Some((r_lo, r_hi)) = cur_run {
                sync_copy_private_run(
                    st,
                    slab,
                    slab_idx,
                    slab_off,
                    base,
                    r_lo,
                    r_hi,
                    use_queue,
                    safecopy_on,
                    pending_out,
                );
            }
            *copy_us += cp_t0.elapsed().as_micros() as u64;
            *updated_pages += pages.len() as u64;
            gpu_clear_pages.extend(pages.iter().map(|&(pg, _)| pg));
        }

        if incremental {
            let mut reg_checks =
                (dirty_ranges_list.len() + dirty_priv_ranges_list.len() + clean_list.len()) as u64;
            if had_new_dirty_pages && !dirty_pages_buf.is_empty() {
                dirty_pages_work.clear();
                if let Ok(map) = st.mapped_shadows.read() {
                    let mut i = 0usize;
                    while i < dirty_pages_buf.len() {
                        let first_pg = dirty_pages_buf[i];
                        let pg_va = first_pg * crate::watch::PAGE;
                        if let Some((&base, e)) = map.range(..=pg_va).next_back()
                            && pg_va < base.saturating_add(e.cap)
                            && !e.is_private_ww
                            && e.asking > 0
                            && e.asking != u64::MAX
                        {
                            let end = base.saturating_add(e.cap);
                            let mut j = i + 1;
                            while j < dirty_pages_buf.len()
                                && dirty_pages_buf[j] * crate::watch::PAGE < end
                            {
                                j += 1;
                            }
                            if pending_need_watch.binary_search(&base).is_err() {
                                dirty_pages_work.push((
                                    base,
                                    end,
                                    e.slab_idx,
                                    e.slab_off,
                                    i,
                                    j,
                                    e.asking,
                                ));
                            }
                            i = j;
                        } else {
                            i += 1;
                        }
                    }
                }
                // Copy outside `st.mapped_shadows.read()` with ZERO BridgeState locks held.
                let mut filtered_tmp: Vec<usize> = Vec::new();
                for &(base, end, slab_idx, slab_off, i, j, e_asking) in dirty_pages_work.iter() {
                    if let Some(slab) = slabs_snap.get(slab_idx) {
                        reg_checks += 1;
                        let slice = &dirty_pages_buf[i..j];
                        if dirty_copied_pages.is_empty() {
                            copy_pages_fn(
                                st,
                                base,
                                end,
                                slab,
                                slab_off,
                                slice,
                                &mut copy_us,
                                &mut updated_pages,
                                gpu_clear_pages,
                                slab_pending_tmp,
                            );
                        } else {
                            filtered_tmp.clear();
                            for &pg in slice {
                                if !page_in_sorted_ranges(dirty_copied_pages, pg) {
                                    filtered_tmp.push(pg);
                                }
                            }
                            if !filtered_tmp.is_empty() {
                                copy_pages_fn(
                                    st,
                                    base,
                                    end,
                                    slab,
                                    slab_off,
                                    &filtered_tmp,
                                    &mut copy_us,
                                    &mut updated_pages,
                                    gpu_clear_pages,
                                    slab_pending_tmp,
                                );
                            }
                        }
                        if inc_new_max > e_asking {
                            asking_updates.push((base, slab_idx, slab_off, inc_new_max));
                        }
                    }
                }
            }
            st.vk_wsync_regions.fetch_add(reg_checks, Ordering::Relaxed);
            if unwatched_cnt > 0 {
                st.vk_wsync_unwatched
                    .fetch_add(unwatched_cnt, Ordering::Relaxed);
            }
            pending_need_watch.clear();
            if !dirty_unpub.is_empty() {
                pending_need_watch.extend_from_slice(&dirty_unpub);
            }
            if !clean_list.is_empty() {
                query.extend(
                    clean_list
                        .iter()
                        .map(|&(base, cap, _, _, last_asking)| {
                            (base, base.saturating_add(cap), last_asking)
                        }),
                );
                let (updated, need_watch) = crate::watch::scan_published_batch(query);
                st.vk_wsync_need_watch
                    .fetch_add(need_watch.len() as u64, Ordering::Relaxed);
                for (idx, new_asking, pages) in updated {
                    let (base, cap, slab_idx, slab_off, last_asking) = clean_list[idx];
                    if let Some(slab) = slabs_snap.get(slab_idx) {
                        copy_pages_fn(
                            st,
                            base,
                            base.saturating_add(cap),
                            slab,
                            slab_off,
                            &pages,
                            &mut copy_us,
                            &mut updated_pages,
                            gpu_clear_pages,
                            slab_pending_tmp,
                        );
                    }
                    if new_asking > last_asking {
                        asking_updates.push((base, slab_idx, slab_off, new_asking));
                    }
                }
                if !need_watch.is_empty() {
                    query.clear();
                    for &idx in &need_watch {
                        let (base, cap, _, _, last_asking) = clean_list[idx];
                        query.push((base, base.saturating_add(cap), last_asking));
                    }
                    let batch_results = crate::watch::writes_since_views_batch(query);
                    for (idx, res) in need_watch.into_iter().zip(batch_results) {
                        let (base, cap, slab_idx, slab_off, last_asking) = clean_list[idx];
                        let Some(slab) = slabs_snap.get(slab_idx) else {
                            continue;
                        };
                        let end = base.saturating_add(cap);
                        if let Some((new_asking, pages, still_unpublished)) = res {
                            if !pages.is_empty() {
                                copy_pages_fn(
                                    st,
                                    base,
                                    end,
                                    slab,
                                    slab_off,
                                    &pages,
                                    &mut copy_us,
                                    &mut updated_pages,
                                    gpu_clear_pages,
                                    slab_pending_tmp,
                                );
                            }
                            if new_asking > last_asking {
                                asking_updates.push((base, slab_idx, slab_off, new_asking));
                            }
                            if still_unpublished {
                                pending_need_watch.push(base);
                            }
                        } else {
                            asking_updates.push((base, slab_idx, slab_off, u64::MAX));
                        }
                    }
                }
            }
        } else {
            let total_regs =
                (dirty_ranges_list.len() + dirty_priv_ranges_list.len() + clean_list.len()) as u64;
            st.vk_wsync_regions.fetch_add(total_regs, Ordering::Relaxed);
            st.vk_wsync_unwatched
                .fetch_add(unwatched_cnt, Ordering::Relaxed);
            pending_need_watch.clear();
            if !dirty_unpub.is_empty() {
                pending_need_watch.extend_from_slice(&dirty_unpub);
            }
            if !clean_list.is_empty() {
                query.extend(
                    clean_list
                        .iter()
                        .map(|&(base, cap, _, _, last_asking)| {
                            (base, base.saturating_add(cap), last_asking)
                        }),
                );
                let (updated, need_watch) = crate::watch::scan_published_batch(query);
                st.vk_wsync_need_watch
                    .fetch_add(need_watch.len() as u64, Ordering::Relaxed);
                for (idx, new_asking, pages) in updated {
                    let (base, cap, slab_idx, slab_off, last_asking) = clean_list[idx];
                    let Some(slab) = slabs_snap.get(slab_idx) else {
                        continue;
                    };
                    copy_pages_fn(
                        st,
                        base,
                        base.saturating_add(cap),
                        slab,
                        slab_off,
                        &pages,
                        &mut copy_us,
                        &mut updated_pages,
                        gpu_clear_pages,
                        slab_pending_tmp,
                    );
                    if new_asking > last_asking {
                        asking_updates.push((base, slab_idx, slab_off, new_asking));
                    }
                }
                if !need_watch.is_empty() {
                    query.clear();
                    for &idx in &need_watch {
                        let (base, cap, _, _, last_asking) = clean_list[idx];
                        query.push((base, base.saturating_add(cap), last_asking));
                    }
                    let batch_results = crate::watch::writes_since_views_batch(query);
                    for (idx, res) in need_watch.into_iter().zip(batch_results) {
                        let (base, cap, slab_idx, slab_off, last_asking) = clean_list[idx];
                        let Some(slab) = slabs_snap.get(slab_idx) else {
                            continue;
                        };
                        let end = base.saturating_add(cap);
                        if let Some((new_asking, pages, still_unpublished)) = res {
                            if !pages.is_empty() {
                                copy_pages_fn(
                                    st,
                                    base,
                                    end,
                                    slab,
                                    slab_off,
                                    &pages,
                                    &mut copy_us,
                                    &mut updated_pages,
                                    gpu_clear_pages,
                                    slab_pending_tmp,
                                );
                            }
                            if new_asking > last_asking {
                                asking_updates.push((base, slab_idx, slab_off, new_asking));
                            }
                            if still_unpublished {
                                pending_need_watch.push(base);
                            }
                        } else {
                            asking_updates.push((base, slab_idx, slab_off, u64::MAX));
                        }
                    }
                }
            }
            *initialized = true;
            *last_unpub_seq = new_unpub_seq;
            *last_written_max = crate::watch::written_max_w().max(written_max);
        }
        let mut demote_priv: Vec<(usize, usize, usize)> = Vec::new();
        if !private_list.is_empty() {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
                PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
                VirtualQuery,
            };
            const READABLE: u32 =
                PAGE_READONLY | PAGE_READWRITE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE;
            private_query.clear();
            let mut private_meta: Vec<(usize, bool)> = Vec::with_capacity(private_list.len() * 2);
            for (pidx, &(base, cap, slab_idx, _slab_off, alloc_base, last_asking)) in
                private_list.iter().enumerate()
            {
                let end = base.saturating_add(cap);
                let is_sparse = slabs_snap.get(slab_idx).is_some_and(|s| s.sparse.is_some());
                if !is_sparse {
                    private_query.push((alloc_base, base, end, last_asking));
                    private_meta.push((pidx, false));
                } else {
                    // Sparse WC slabs span an entire MEM_RESERVE write-combined heap whose pages
                    // commit dynamically (e.g. GTA 6 commits 0x99fd00000..0x9dfd00000 top-down).
                    // Walk VirtualQuery and only query currently committed 64 KiB-aligned runs so
                    // GetWriteWatch never sees uncommitted MEM_RESERVE holes.
                    let mut cur = base;
                    let mut steps = 0usize;
                    let mut run: Option<(usize, usize, usize)> = None;
                    let mut flush_committed_span = |r_ab: usize, r_lo: usize, r_hi: usize| {
                        let q_lo = r_lo.next_multiple_of(crate::watch::PAGE);
                        let q_hi = r_hi & !(crate::watch::PAGE - 1);
                        if q_hi > q_lo {
                            private_query.push((r_ab, q_lo, q_hi, last_asking));
                            private_meta.push((pidx, true));
                        }
                    };
                    while cur < end && steps < 4096 {
                        steps += 1;
                        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                        let q = unsafe {
                            VirtualQuery(
                                cur as *const c_void,
                                &mut m,
                                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                            )
                        };
                        if q == 0 || m.RegionSize == 0 {
                            break;
                        }
                        let seg_end = (m.BaseAddress as usize)
                            .saturating_add(m.RegionSize)
                            .min(end);
                        if seg_end <= cur {
                            break;
                        }
                        let committed = m.State == MEM_COMMIT
                            && m.Type == MEM_PRIVATE
                            && (m.Protect & (PAGE_GUARD | PAGE_NOACCESS)) == 0
                            && (m.Protect & READABLE) != 0;
                        if committed {
                            let seg_ab = m.AllocationBase as usize;
                            match run {
                                Some((r_ab, r_lo, r_hi)) if r_ab == seg_ab && r_hi == cur => {
                                    run = Some((r_ab, r_lo, seg_end));
                                }
                                Some((r_ab, r_lo, r_hi)) => {
                                    flush_committed_span(r_ab, r_lo, r_hi);
                                    run = Some((seg_ab, cur, seg_end));
                                }
                                None => run = Some((seg_ab, cur, seg_end)),
                            }
                        } else if let Some((r_ab, r_lo, r_hi)) = run.take() {
                            flush_committed_span(r_ab, r_lo, r_hi);
                        }
                        cur = seg_end;
                    }
                    if let Some((r_ab, r_lo, r_hi)) = run {
                        flush_committed_span(r_ab, r_lo, r_hi);
                    }
                }
            }
            let priv_results = crate::watch::kernel_writes_batch_4k(private_query);
            st.vk_wsync_regions
                .fetch_add(private_query.len() as u64, Ordering::Relaxed);
            let mut max_asking: Vec<u64> = private_list.iter().map(|e| e.5).collect();
            for (&(pidx, is_sparse), res) in private_meta.iter().zip(priv_results) {
                let (base, cap, slab_idx, slab_off, _ab, _last_asking) = private_list[pidx];
                let Some(slab) = slabs_snap.get(slab_idx) else {
                    continue;
                };
                match res {
                    Some((new_asking, pages_4k)) => {
                        if !pages_4k.is_empty() {
                            copy_pages_4k_fn(
                                st,
                                base,
                                base.saturating_add(cap),
                                slab,
                                slab_idx,
                                slab_off,
                                &pages_4k,
                                &mut copy_us,
                                &mut updated_pages,
                                gpu_clear_pages,
                                slab_pending_tmp,
                            );
                        }
                        if new_asking > max_asking[pidx] {
                            max_asking[pidx] = new_asking;
                        }
                    }
                    None if is_sparse => {
                        static SPARSE_WW_RACE: AtomicU64 = AtomicU64::new(0);
                        if SPARSE_WW_RACE.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::warn!(
                                base = format_args!("{base:#x}"),
                                cap,
                                "[victory-vulkan] transient kernel_writes_batch_4k miss on sparse WC sub-span"
                            );
                        }
                    }
                    None => {
                        static PRIV_DEMOTE_WARN: AtomicU64 = AtomicU64::new(0);
                        if PRIV_DEMOTE_WARN.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::warn!(
                                base = format_args!("{base:#x}"),
                                cap,
                                "[victory-vulkan] kernel_writes_batch_4k returned None; demoting slice from is_private_ww"
                            );
                        }
                        demote_priv.push((base, slab_idx, slab_off));
                    }
                }
            }
            for (pidx, &new_a) in max_asking.iter().enumerate() {
                let (base, _cap, slab_idx, slab_off, _ab, last_asking) = private_list[pidx];
                if new_a > last_asking {
                    asking_updates.push((base, slab_idx, slab_off, new_a));
                }
            }
        }

        if has_wide
            && (has_wide_dirty
                || !incremental
                || !unpub_blocks_buf.is_empty()
                || !pending_wide_need_watch.is_empty()
                || (had_new_dirty_pages && !dirty_pages_buf.is_empty()))
        {
            st.wide_shadows_dirty.store(false, Ordering::Release);
            let mut wide_dirty_ranges_list: Vec<(usize, usize, usize, usize, usize, Vec<(usize, usize)>)> =
                Vec::new();
            let wide_snap: Vec<(usize, usize, usize, usize, usize, u64)> =
                if has_wide_dirty || !incremental {
                    st.wide_shadows
                        .write()
                        .map(|mut w| {
                            w.iter_mut()
                                .enumerate()
                                .map(|(i, e)| {
                                    if !e.dirty_ranges.is_empty() {
                                        let mut ranges = std::mem::take(&mut e.dirty_ranges);
                                        merge_dirty_ranges(&mut ranges);
                                        wide_dirty_ranges_list.push((
                                            i, e.base, e.cap, e.slab_idx, e.slab_off, ranges,
                                        ));
                                    }
                                    (i, e.base, e.cap, e.slab_idx, e.slab_off, e.asking)
                                })
                                .collect()
                        })
                        .unwrap_or_default()
                } else {
                    st.wide_shadows
                        .read()
                        .map(|w| {
                            w.iter()
                                .enumerate()
                                .map(|(i, e)| (i, e.base, e.cap, e.slab_idx, e.slab_off, e.asking))
                                .collect()
                        })
                        .unwrap_or_default()
                };
            let mut wide_asking_updates: Vec<(usize, u64)> = Vec::new();
            let mut next_pending_wide: Vec<usize> = Vec::new();
            let mut wide_watch_list: Vec<(usize, usize, usize, usize, usize, u64)> = Vec::new();
            let mut wide_copied_pages: Vec<(usize, usize)> = Vec::new();
            if !wide_dirty_ranges_list.is_empty() {
                query.clear();
                for &(_, _, _, _, _, ref ranges) in &wide_dirty_ranges_list {
                    for &(r_lo, r_hi) in ranges {
                        query.push((r_lo, r_hi, 0));
                    }
                }
                let wres_list = crate::watch::writes_since_views_batch(query);
                query.clear();
                let cp_t0 = Instant::now();
                let mut wres_iter = wres_list.into_iter();
                for &(wi, base, _cap, slab_idx, slab_off, ref ranges) in &wide_dirty_ranges_list {
                    let mut any_unpub = false;
                    let mut max_asking = 0u64;
                    for _ in 0..ranges.len() {
                        if let Some(Some((a, _, unpub))) = wres_iter.next() {
                            if unpub {
                                any_unpub = true;
                            }
                            if a > max_asking {
                                max_asking = a;
                            }
                        }
                    }
                    if any_unpub {
                        next_pending_wide.push(wi);
                    }
                    if max_asking > 0 {
                        wide_asking_updates.push((wi, max_asking));
                    }
                    let Some(slab) = slabs_snap.get(slab_idx) else {
                        continue;
                    };
                    let min_va = ranges.first().map_or(0, |&(lo, _)| lo);
                    let max_va = ranges.last().map_or(0, |&(_, hi)| hi);
                    let gw_pages = snapshot_gpu_written_pages(st, min_va, max_va);
                    for &(r_lo, r_hi) in ranges {
                        sync_refresh_dirty_range(
                            st,
                            slab,
                            base,
                            slab_off,
                            r_lo,
                            r_hi,
                            &gw_pages,
                            &mut updated_pages,
                            slab_pending_tmp,
                        );
                        let p_lo = r_lo / crate::watch::PAGE;
                        let p_hi = r_hi.div_ceil(crate::watch::PAGE);
                        if p_lo < p_hi {
                            add_dirty_range(&mut wide_copied_pages, p_lo, p_hi);
                        }
                    }
                }
                merge_dirty_ranges(&mut wide_copied_pages);
                copy_us += cp_t0.elapsed().as_micros() as u64;
            }
            let mut wide_filtered_tmp: Vec<usize> = Vec::new();
            for &(wi, base, cap, slab_idx, slab_off, last_asking) in &wide_snap {
                if last_asking == u64::MAX {
                    continue;
                }
                let end = base.saturating_add(cap);
                let hit_unpub = unpub_blocks_buf.iter().any(|&blk| {
                    let pg_va = blk * crate::watch::PAGE;
                    pg_va >= base && pg_va < end
                });
                if !incremental
                    || last_asking == 0
                    || hit_unpub
                    || pending_wide_need_watch.binary_search(&wi).is_ok()
                {
                    wide_watch_list.push((wi, base, cap, slab_idx, slab_off, last_asking));
                } else if had_new_dirty_pages && !dirty_pages_buf.is_empty() {
                    let lo_pg = base / crate::watch::PAGE;
                    let hi_pg = end.div_ceil(crate::watch::PAGE);
                    let start_i = dirty_pages_buf.partition_point(|&pg| pg < lo_pg);
                    let end_i = dirty_pages_buf.partition_point(|&pg| pg < hi_pg);
                    if start_i < end_i
                        && let Some(slab) = slabs_snap.get(slab_idx)
                    {
                        let slice = &dirty_pages_buf[start_i..end_i];
                        if wide_copied_pages.is_empty() {
                            copy_pages_fn(
                                st,
                                base,
                                end,
                                slab,
                                slab_off,
                                slice,
                                &mut copy_us,
                                &mut updated_pages,
                                gpu_clear_pages,
                                slab_pending_tmp,
                            );
                        } else {
                            wide_filtered_tmp.clear();
                            for &pg in slice {
                                if !page_in_sorted_ranges(&wide_copied_pages, pg) {
                                    wide_filtered_tmp.push(pg);
                                }
                            }
                            if !wide_filtered_tmp.is_empty() {
                                copy_pages_fn(
                                    st,
                                    base,
                                    end,
                                    slab,
                                    slab_off,
                                    &wide_filtered_tmp,
                                    &mut copy_us,
                                    &mut updated_pages,
                                    gpu_clear_pages,
                                    slab_pending_tmp,
                                );
                            }
                        }
                        if *last_written_max > last_asking {
                            wide_asking_updates.push((wi, *last_written_max));
                        }
                    }
                }
            }
            if !wide_watch_list.is_empty() {
                query.clear();
                for &(_, base, cap, _, _, last_asking) in &wide_watch_list {
                    query.push((base, base.saturating_add(cap), last_asking));
                }
                let (updated, need_watch) = crate::watch::scan_published_batch(query);
                for (idx, new_asking, pages) in updated {
                    let (wi, base, cap, slab_idx, slab_off, last_asking) = wide_watch_list[idx];
                    if let Some(slab) = slabs_snap.get(slab_idx) {
                        copy_pages_fn(
                            st,
                            base,
                            base.saturating_add(cap),
                            slab,
                            slab_off,
                            &pages,
                            &mut copy_us,
                            &mut updated_pages,
                            gpu_clear_pages,
                            slab_pending_tmp,
                        );
                    }
                    if new_asking > last_asking {
                        wide_asking_updates.push((wi, new_asking));
                    }
                }
                if !need_watch.is_empty() {
                    query.clear();
                    for &idx in &need_watch {
                        let (_, base, cap, _, _, last_asking) = wide_watch_list[idx];
                        query.push((base, base.saturating_add(cap), last_asking));
                    }
                    let batch_results = crate::watch::writes_since_views_batch(query);
                    query.clear();
                    for (idx, res) in need_watch.into_iter().zip(batch_results) {
                        let (wi, base, cap, slab_idx, slab_off, last_asking) = wide_watch_list[idx];
                        let Some(slab) = slabs_snap.get(slab_idx) else {
                            continue;
                        };
                        let end = base.saturating_add(cap);
                        if let Some((new_asking, pages, still_unpublished)) = res {
                            if !pages.is_empty() {
                                copy_pages_fn(
                                    st,
                                    base,
                                    end,
                                    slab,
                                    slab_off,
                                    &pages,
                                    &mut copy_us,
                                    &mut updated_pages,
                                    gpu_clear_pages,
                                    slab_pending_tmp,
                                );
                            }
                            if new_asking > last_asking {
                                wide_asking_updates.push((wi, new_asking));
                            }
                            if still_unpublished {
                                next_pending_wide.push(wi);
                            }
                        } else {
                            wide_asking_updates.push((wi, u64::MAX));
                        }
                    }
                }
            }
            pending_wide_need_watch.clear();
            if !next_pending_wide.is_empty() {
                next_pending_wide.sort_unstable();
                next_pending_wide.dedup();
                pending_wide_need_watch.extend_from_slice(&next_pending_wide);
            }
            if !wide_asking_updates.is_empty()
                && let Ok(mut wide) = st.wide_shadows.write()
            {
                for (wi, new_asking) in wide_asking_updates {
                    if let Some(entry) = wide.get_mut(wi)
                        && (new_asking == u64::MAX || new_asking > entry.asking)
                    {
                        entry.asking = new_asking;
                    }
                }
            }
        }

        commit_slab_pending_host(st, slab_pending_tmp);

        if !gpu_clear_pages.is_empty()
            && let Ok(mut gw) = st.gpu_written_mapped.write()
        {
            for pg in gpu_clear_pages.iter() {
                gw.remove(pg);
            }
        }
        static WSYNC_PROF: OnceLock<bool> = OnceLock::new();
        if *WSYNC_PROF.get_or_init(|| {
            std::env::var_os("VICTORY_VK_PROFILE").is_some_and(|v| v == "1")
        }) {
            for &pg in gpu_clear_pages.iter() {
                let bkt = (pg << 16) & !((16 << 20) - 1);
                let ent = prof_region_pages.entry(bkt).or_insert((0, 0, false));
                ent.0 += 1;
            }
            static WSYNC_T0: OnceLock<Instant> = OnceLock::new();
            let now_ms = WSYNC_T0.get_or_init(Instant::now).elapsed().as_millis() as u64;
            if now_ms.saturating_sub(*prof_last_log_ms) >= 15_000 && !prof_region_pages.is_empty() {
                *prof_last_log_ms = now_ms;
                let mut top: Vec<(usize, u64)> = prof_region_pages
                    .drain()
                    .map(|(bkt, (pgs, _, _))| (bkt, pgs))
                    .collect();
                top.sort_by(|a, b| b.1.cmp(&a.1));
                let summary: Vec<String> = if let Ok(map) = st.mapped_shadows.read() {
                    let slabs_r = st.mapped_slabs.read().ok();
                    top.into_iter()
                        .take(6)
                        .map(|(bkt, pgs)| {
                            let meta = map
                                .range(..=bkt)
                                .next_back()
                                .filter(|&(&b, e)| bkt < b.saturating_add(e.cap))
                                .or_else(|| {
                                    map.range(bkt..bkt.saturating_add(16 << 20)).next()
                                })
                                .map(|(&b, e)| {
                                    let loc = slabs_r
                                        .as_ref()
                                        .and_then(|s| s.get(e.slab_idx))
                                        .map_or("?", |sb| if sb.is_device_local { "vram" } else { "host" });
                                    format!("base={b:#x}({}M,{loc},priv={})", e.cap >> 20, e.is_private_ww as u8)
                                })
                                .unwrap_or_else(|| "wide/other".to_owned());
                            format!("{bkt:#x}:{}pg({}M)[{meta}]", pgs, (pgs * 64) >> 10)
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                tracing::info!(
                    hot = %summary.join(" | "),
                    "[victory-vulkan] WSYNC HOT REGIONS (15s)"
                );
            }
        }
        if (!asking_updates.is_empty() || !demote_priv.is_empty())
            && let Ok(mut map) = st.mapped_shadows.write()
        {
            for &(base, slab_idx, slab_off, new_asking) in asking_updates.iter() {
                if let Some(entry) = map.get_mut(&base)
                    && entry.slab_idx == slab_idx
                    && entry.slab_off == slab_off
                    && (new_asking == u64::MAX || new_asking > entry.asking)
                {
                    entry.asking = new_asking;
                }
            }
            for &(base, slab_idx, slab_off) in demote_priv.iter() {
                if let Some(entry) = map.get_mut(&base)
                    && entry.slab_idx == slab_idx
                    && entry.slab_off == slab_off
                {
                    entry.is_private_ww = false;
                    add_dirty_range(&mut entry.dirty_ranges, base, base.saturating_add(entry.cap));
                    if entry.asking == u64::MAX {
                        entry.asking = 0;
                    }
                }
            }
        }
        if !demote_priv.is_empty()
            && let Ok(mut v) = st.new_or_dirty_shadows.lock()
        {
            for &(base, _, _) in demote_priv.iter() {
                v.push(base);
            }
            st.new_or_dirty_pending.store(true, Ordering::Release);
        }

        st.vk_watch_sync_us
            .fetch_add(ws_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        st.vk_wsync_pages
            .fetch_add(updated_pages, Ordering::Relaxed);
        st.vk_wsync_copy_us.fetch_add(copy_us, Ordering::Relaxed);
        if updated_pages > 0 {
            static WATCH_SYNC_LOG: AtomicU64 = AtomicU64::new(0);
            if WATCH_SYNC_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    updated_pages,
                    "[victory-vulkan] watch synced CPU-written 64K pages into mapped_slab"
                );
            }
        }
    }

    /// Refreshes a CPU-written slice inside `mapped_slabs` from live guest RAM unless already
    /// tracked by `watch::writes` or written by GPU shaders (`gpu_written_mapped`).
    fn refresh_mapped_shadow(st: &BridgeState, va: usize, len: usize) {
        if va < 0x10000 || len == 0 || len > (2 << 20) {
            return;
        }
        let mut targets: Vec<(usize, usize, usize, usize)> = Vec::new();
        if let Ok(map) = st.mapped_shadows.read()
            && let Some((&base, e)) = map.range(..=va).next_back()
            && va < base.saturating_add(e.cap)
        {
            // Entries with `asking > 0` (except `u64::MAX` unwatched sentinel) are
            // synchronized at 64 KiB page precision by `sync_mapped_shadows_from_watch`.
            if e.asking == 0 || e.asking == u64::MAX {
                targets.push((base, e.cap, e.slab_idx, e.slab_off));
            }
        }
        if st.wide_shadows_len.load(Ordering::Relaxed) > 0
            && let Ok(wide) = st.wide_shadows.read()
        {
            for e in wide.iter() {
                if va >= e.base
                    && va < e.base.saturating_add(e.cap)
                    && (e.asking == 0 || e.asking == u64::MAX)
                {
                    targets.push((e.base, e.cap, e.slab_idx, e.slab_off));
                }
            }
        }
        if targets.is_empty() {
            return;
        }
        let slabs_snap: Vec<Arc<MappedBdaBuffer>> = match st.mapped_slabs.read() {
            Ok(s) if !s.is_empty() => s.clone(),
            _ => return,
        };
        let gw_pages = snapshot_gpu_written_pages(st, va, va.saturating_add(len));
        let mut pending = Vec::new();
        for (base, cap, slab_idx, slab_off) in targets {
            let Some(slab) = slabs_snap.get(slab_idx) else {
                continue;
            };
            let avail = base.saturating_add(cap).saturating_sub(va);
            let copy_len = len.min(avail);
            if copy_len == 0 {
                continue;
            }
            let mut p = va;
            let end = va.saturating_add(copy_len);
            while p < end {
                let next_pg_end = ((p >> 16) + 1) << 16;
                let chunk_hi = end.min(next_pg_end);
                if !gpu_written_has(&gw_pages, p >> 16) {
                    let dst_off = slab_off + (p - base);
                    let nbytes = chunk_hi - p;
                    let _ = stage_slab_guest_copy(
                        st,
                        slab,
                        dst_off,
                        p,
                        nbytes,
                        false,
                        &mut pending,
                    );
                }
                p = chunk_hi;
            }
        }
        commit_slab_pending_host(st, &mut pending);
    }

    /// On-demand `VirtualQuery`-validated zero-copy `VK_EXT_external_memory_host` import
    /// for committed private guest RAM (`MEM_PRIVATE`, `MEM_IMAGE`), and persistent
    /// `HOST_VISIBLE | HOST_COHERENT | BDA` shadow cache for `MEM_MAPPED` (`xmem`) regions.
    ///
    /// Lock ordering invariant: `allow_watch == true` MUST only be passed when neither
    /// `st.cmd_ring` nor `st.regions` is held (avoiding AB-BA deadlock with `watch`/`xmem`
    /// calling `title_memory_freeing -> on_host_memory_freeing`).
    fn ensure_host_range_imported(st: &BridgeState, va: usize, len: usize) {
        let _ = ensure_host_range_imported_ex(st, va, len, false);
    }

    fn ensure_host_range_imported_ex(
        st: &BridgeState,
        va: usize,
        len: usize,
        allow_watch: bool,
    ) -> ImportStatus {
        ensure_host_range_imported_hint(st, va, len, allow_watch, false)
    }

    fn ensure_host_range_imported_hint(
        st: &BridgeState,
        va: usize,
        len: usize,
        allow_watch: bool,
        prefer_vram: bool,
    ) -> ImportStatus {
        if va < 0x10000 || len == 0 {
            return ImportStatus::Unmapped;
        }
        if st.backend.translate_gpu_address(va, len).is_some() {
            return ImportStatus::HostZeroCopy;
        }
        // Check if `va..va+len` is already backed by `mapped_slabs`; if clean, return immediately
        // (binding any newly touched sparse WC tiles first so `structure_extent`, `fault_pages`,
        // and root descriptors in `preimport_batch_host_ranges` always bind their tiles in VRAM).
        if let Some(end) = va.checked_add(len) {
            let mut sparse_fast_bind: Option<(Arc<MappedBdaBuffer>, usize, usize, usize, ImportStatus)> =
                None;
            if let Ok(smap) = st.mapped_shadows.read()
                && let Some((&base, e)) = smap.range(..=va).next_back()
                && end <= base.saturating_add(e.cap)
                && !ranges_overlap(&e.dirty_ranges, va, end)
            {
                let status = if e.asking > 0 && e.asking != u64::MAX {
                    ImportStatus::MappedWatched
                } else {
                    ImportStatus::MappedUnwatched
                };
                if e.is_private_ww
                    && len <= (16 << 20)
                    && st.has_sparse_wc.load(Ordering::Relaxed)
                    && let Ok(slabs) = st.mapped_slabs.read()
                    && let Some(slab) = slabs.get(e.slab_idx)
                    && let Some(sp) = slab.sparse.as_ref()
                    && !sp.is_range_bound(e.slab_off + (va - base), len)
                {
                    sparse_fast_bind = Some((
                        Arc::clone(slab),
                        e.slab_idx,
                        base,
                        e.slab_off + (va - base),
                        status,
                    ));
                } else {
                    return status;
                }
            }
            if let Some((slab_arc, slab_idx, base, off, status)) = sparse_fast_bind {
                ensure_sparse_slab_range(st, &slab_arc, slab_idx, base, off, len, prefer_vram);
                return status;
            }
            if st.wide_shadows_len.load(Ordering::Relaxed) > 0
                && let Ok(wide) = st.wide_shadows.read()
                && let Some(e) = wide.iter().find(|e| {
                    va >= e.base
                        && end <= e.base.saturating_add(e.cap)
                        && !ranges_overlap(&e.dirty_ranges, va, end)
                })
            {
                return if e.asking > 0 && e.asking != u64::MAX {
                    ImportStatus::MappedWatched
                } else {
                    ImportStatus::MappedUnwatched
                };
            }
        }
        if is_failed_host_import(st, va) {
            return ImportStatus::Failed;
        }
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEM_RESERVE, MEMORY_BASIC_INFORMATION,
            PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY,
            PAGE_READWRITE, VirtualQuery,
        };
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let mut queried = unsafe {
            VirtualQuery(
                va as *const c_void,
                &mut info,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if allow_watch
            && queried != 0
            && (info.State == MEM_RESERVE || (info.Protect & PAGE_NOACCESS) != 0)
            && crate::watch::materialize(va, len)
        {
            queried = unsafe {
                VirtualQuery(
                    va as *const c_void,
                    &mut info,
                    std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
        }
        const READABLE: u32 =
            PAGE_READONLY | PAGE_READWRITE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE;
        const WRITABLE: u32 = PAGE_READWRITE | PAGE_EXECUTE_READWRITE;
        static NO_IMPORT_MAPPED: OnceLock<bool> = OnceLock::new();
        let allow_mapped = !*NO_IMPORT_MAPPED.get_or_init(|| {
            std::env::var("VICTORY_VK_NO_IMPORT_MAPPED")
                .ok()
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        });
        static VRAM_PRIVATE: OnceLock<bool> = OnceLock::new();
        let vram_private = *VRAM_PRIVATE.get_or_init(|| {
            std::env::var_os("VICTORY_VK_VRAM_PRIVATE").is_some_and(|v| v == "1")
        });
        let is_valid_mbi = |m: &MEMORY_BASIC_INFORMATION| -> bool {
            // `MEM_MAPPED` (including low `< 4 GiB` `PAGE_READONLY` watch-protected title
            // graphics heaps) is safely copied into `mapped_slab` via `safe_copy_committed`,
            // never passed to `VK_EXT_external_memory_host`.
            let is_xmem_mapped = allow_mapped && m.Type == MEM_MAPPED;
            let type_ok = m.Type == MEM_PRIVATE || m.Type == MEM_IMAGE || is_xmem_mapped;
            m.State == MEM_COMMIT
                && type_ok
                && (m.Protect & (PAGE_GUARD | PAGE_NOACCESS)) == 0
                && (m.Protect & READABLE) != 0
        };
        if queried == 0 || !is_valid_mbi(&info) {
            static REJECTED: AtomicU64 = AtomicU64::new(0);
            if REJECTED.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    va = format_args!("{va:#x}"),
                    len,
                    queried,
                    state = format_args!("{:#x}", info.State),
                    ty = format_args!("{:#x}", info.Type),
                    protect = format_args!("{:#x}", info.Protect),
                    "[victory-vulkan] VirtualQuery rejected on-demand host import"
                );
            }
            return ImportStatus::Unmapped;
        }
        let first_type = info.Type;
        let info_writable = (info.Protect & WRITABLE) != 0;
        if first_type == MEM_PRIVATE && !info_writable {
            // NVIDIA `VK_EXT_external_memory_host` pins host pages with `FOLL_WRITE` and
            // always rejects `PAGE_READONLY` `MEM_PRIVATE` pages (e.g. `0x100000000`) with
            // `ERROR_OUT_OF_HOST_MEMORY`. Negative-cache ONLY this exact read-only sub-region
            // so adjacent `PAGE_READWRITE` pages (`0x100010000+`) import cleanly as zero-copy.
            note_failed_host_import_range(
                st,
                info.BaseAddress as usize,
                info.RegionSize.min(1 << 20),
            );
            return ImportStatus::Failed;
        }
        let align = (st.backend.device.caps.min_imported_host_pointer_alignment as usize).max(4096);
        let req_end = va.saturating_add(len);
        // For `MEM_MAPPED` title graphics heaps (e.g. a 185 MiB title buffer), map the ENTIRE
        // registered `shadow::widest_extent` ONCE as a single contiguous `mapped_slab` slice so
        // every pointer anywhere inside that heap maps to the exact same BDA (zero aliasing,
        // zero `wide_shadows` explosion, and exact 64 KiB CPU-write sync via `watch::writes`).
        // For `MEM_PRIVATE` buffers, walk the contiguous committed `MEM_PRIVATE` span inside
        // `info.AllocationBase` so sub-allocations sharing 4 KiB pages import as ONE contiguous
        // zero-copy `HostMemoryPool` region without 8 MiB splits or overlap demotions.
        let whole_ext = if allow_watch && first_type == MEM_MAPPED {
            crate::shadow::widest_extent(va as u64).and_then(|(s_start, s_len)| {
                let s_lo = (s_start as usize) & !(align - 1);
                let s_hi = usize::try_from(s_start.saturating_add(s_len))
                    .ok()
                    .and_then(|end| end.checked_next_multiple_of(align))?;
                let span = s_hi.saturating_sub(s_lo);
                (s_lo >= 0x10000
                    && s_lo <= va
                    && s_hi >= req_end
                    && span > 0
                    && span <= (256 << 20))
                    .then_some((s_lo, s_hi))
            })
        } else if first_type == MEM_PRIVATE {
            static MAX_PRIV_REGION_BYTES: OnceLock<usize> = OnceLock::new();
            let max_priv_cap = *MAX_PRIV_REGION_BYTES.get_or_init(|| {
                std::env::var("VICTORY_VK_MAX_PRIV_REGION_MB")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(1024)
                    .clamp(64, 2048)
                    << 20
            });
            // Keep contiguous MEM_PRIVATE heaps (e.g. GTA 6's ~956 MiB 0x9a48e0000 heap)
            // as ONE coherent zero-copy HostImportRegion (0 VRAM, 0 host RAM, 0 memcpy);
            // splitting at 64 MiB demotes straddling buffers into disconnected mapped_slabs
            // and breaks GPU coherence/atomics in XboxBvhBuilder (Xid 109).
            let max_priv_region: usize = if vram_private { 64 << 20 } else { max_priv_cap };
            let tile: usize = if vram_private { 64 << 20 } else { 128 << 20 };
            let alloc_base = info.AllocationBase;
            let mut lo = info.BaseAddress as usize;
            let mut hi = lo.saturating_add(info.RegionSize);
            let mut steps = 0usize;
            while lo > (alloc_base as usize) && lo > 0x10000 && steps < 4096 {
                steps += 1;
                let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                let q = unsafe {
                    VirtualQuery(
                        (lo - 1) as *const c_void,
                        &mut m,
                        std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                    )
                };
                if q == 0
                    || m.AllocationBase != alloc_base
                    || m.State != MEM_COMMIT
                    || m.Type != MEM_PRIVATE
                    || (m.Protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0
                    || (m.Protect & READABLE) == 0
                    || ((m.Protect & WRITABLE) != 0) != info_writable
                    || m.RegionSize == 0
                {
                    break;
                }
                let pbase = m.BaseAddress as usize;
                if pbase >= lo || hi.saturating_sub(pbase) > max_priv_region {
                    break;
                }
                lo = pbase;
            }
            let mut steps = 0usize;
            while hi.saturating_sub(lo) < max_priv_region && steps < 4096 {
                steps += 1;
                let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                let q = unsafe {
                    VirtualQuery(
                        hi as *const c_void,
                        &mut m,
                        std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                    )
                };
                if q == 0
                    || m.AllocationBase != alloc_base
                    || m.State != MEM_COMMIT
                    || m.Type != MEM_PRIVATE
                    || (m.Protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0
                    || (m.Protect & READABLE) == 0
                    || ((m.Protect & WRITABLE) != 0) != info_writable
                    || m.RegionSize == 0
                {
                    break;
                }
                let mend = (m.BaseAddress as usize).saturating_add(m.RegionSize);
                if mend <= hi || (mend.saturating_sub(lo) > max_priv_region && hi >= req_end) {
                    break;
                }
                hi = mend;
            }
            if hi.saturating_sub(lo) > max_priv_region {
                lo = (va & !(tile - 1)).max(lo);
                hi = req_end.checked_next_multiple_of(tile).unwrap_or(hi).min(hi);
            }
            lo.checked_next_multiple_of(align).and_then(|lo| {
                let hi = hi & !(align - 1);
                (lo >= 0x10000
                    && lo <= va
                    && hi >= req_end
                    && hi > lo
                    && (hi - lo) <= max_priv_region)
                    .then_some((lo, hi))
            })
        } else {
            None
        };
        let is_priv_shadow = first_type == MEM_PRIVATE
            && allow_watch
            && vram_private
            && whole_ext.is_some()
            && crate::shadow::widest_extent(va as u64).is_some();
        let window: usize = if first_type == MEM_MAPPED { 4 << 20 } else { 8 << 20 };
        let mut saw_ro_mapped =
            info.Type == MEM_MAPPED && (info.Protect & WRITABLE) == 0;
        let mut reg_base = info.BaseAddress as usize;
        let mut reg_end = reg_base.saturating_add(info.RegionSize);
        if whole_ext.is_none() {
            // Walk backwards down to `desired_start` so accessing the tail of a multi-chunk xmem
            // mesh resource first does not split the resource and truncate its earlier chunks.
            let desired_start = va & !(window - 1);
            let mut back_steps = 0usize;
            while reg_base > desired_start && reg_base > 0x10000 && back_steps < 256 {
                back_steps += 1;
                let probe = reg_base - 1;
                let mut prev_info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                let mut pq = unsafe {
                    VirtualQuery(
                        probe as *const c_void,
                        &mut prev_info,
                        std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                    )
                };
                if allow_watch
                    && pq != 0
                    && (prev_info.State == MEM_RESERVE || (prev_info.Protect & PAGE_NOACCESS) != 0)
                    && crate::watch::materialize(probe & !0xfff, 4096)
                {
                    pq = unsafe {
                        VirtualQuery(
                            probe as *const c_void,
                            &mut prev_info,
                            std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                        )
                    };
                }
                if pq == 0
                    || !is_valid_mbi(&prev_info)
                    || prev_info.RegionSize == 0
                    || (first_type == MEM_PRIVATE
                        && (prev_info.Type != MEM_PRIVATE
                            || prev_info.AllocationBase != info.AllocationBase
                            || ((prev_info.Protect & WRITABLE) != 0) != info_writable))
                {
                    break;
                }
                let pbase = prev_info.BaseAddress as usize;
                if pbase >= reg_base {
                    break;
                }
                if prev_info.Type == MEM_MAPPED && (prev_info.Protect & WRITABLE) == 0 {
                    saw_ro_mapped = true;
                }
                reg_base = pbase;
            }
            // Walk forward across consecutive committed readable regions (materializing any lazy xmem views)
            // up to at least `req_end.max(va + WINDOW)` so loose xmem buffers spanning adjacent
            // 64 KiB MapViewOfFile3 chunks (including watch.rs PAGE_READONLY guard blocks) import contiguously.
            let desired_end = req_end.max(va.saturating_add(window));
            let mut steps = 0usize;
            while reg_end < desired_end && steps < 4096 {
                steps += 1;
                let mut next_info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                let mut nq = unsafe {
                    VirtualQuery(
                        reg_end as *const c_void,
                        &mut next_info,
                        std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                    )
                };
                if allow_watch
                    && nq != 0
                    && (next_info.State == MEM_RESERVE || (next_info.Protect & PAGE_NOACCESS) != 0)
                    && crate::watch::materialize(reg_end, desired_end.saturating_sub(reg_end))
                {
                    nq = unsafe {
                        VirtualQuery(
                            reg_end as *const c_void,
                            &mut next_info,
                            std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                        )
                    };
                }
                if nq == 0
                    || !is_valid_mbi(&next_info)
                    || next_info.RegionSize == 0
                    || (first_type == MEM_PRIVATE
                        && (next_info.Type != MEM_PRIVATE
                            || next_info.AllocationBase != info.AllocationBase
                            || ((next_info.Protect & WRITABLE) != 0) != info_writable))
                {
                    break;
                }
                if next_info.Type == MEM_MAPPED && (next_info.Protect & WRITABLE) == 0 {
                    saw_ro_mapped = true;
                }
                reg_end = (next_info.BaseAddress as usize).saturating_add(next_info.RegionSize);
            }
        }
        let needs_slab = first_type == MEM_MAPPED || (whole_ext.is_none() && req_end > reg_end);
        let req_end_aligned = req_end.next_multiple_of(align);
        let (at, target_end) = if let Some((s_lo, s_hi)) = whole_ext {
            (s_lo, s_hi)
        } else {
            let win_start = (va & !(window - 1)).max(reg_base).next_multiple_of(align);
            let at = if win_start <= va {
                win_start
            } else {
                (va & !(align - 1)).max(reg_base)
            };
            let target_end = if needs_slab {
                req_end_aligned
                    .max(at.saturating_add(window).min(reg_end))
                    & !(align - 1)
            } else {
                req_end_aligned.min(reg_end).max(at.saturating_add(window)).min(reg_end) & !(align - 1)
            };
            (at, target_end)
        };
        if target_end < req_end || target_end <= at {
            return ImportStatus::Failed;
        }

        // Helper that caches `[req_lo, req_hi)` into append-only `mapped_slabs` (handling both
        // whole-extent single allocation for `MEM_MAPPED` title heaps and sparse/uncommitted
        // tails via zero-padded `safe_copy_committed`, never freeing previous slab offsets).
        let cache_in_slab = |req_lo: usize,
                             req_hi: usize,
                             is_whole_ext: bool,
                             vram_only: bool,
                             pre_asking: Option<u64>,
                             is_private_ww: bool,
                             alloc_base: usize|
         -> ImportStatus {
            let gen_before = st.freeing_gen.load(Ordering::Acquire);
            // Arm `watch::writes` BEFORE acquiring `smap` (lock ordering: never call into
            // `watch` while holding BridgeState locks) so `init_asking` precedes our copy.
            let init_asking = if let Some(a) = pre_asking {
                a
            } else if allow_watch {
                crate::watch::writes(req_lo, req_hi, true)
                    .map(|(a, _)| a)
                    .unwrap_or(0)
            } else {
                0
            };
            let refresh_dirty_subranges = |base: usize,
                                           slab_idx: usize,
                                           slab_off: usize,
                                           mut ranges: Vec<(usize, usize)>,
                                           rearm_watch: bool| {
                if ranges.is_empty() {
                    return;
                }
                merge_dirty_ranges(&mut ranges);
                if rearm_watch {
                    let q: Vec<(usize, usize, u64)> =
                        ranges.iter().map(|&(lo, hi)| (lo, hi, 0)).collect();
                    let _ = crate::watch::writes_since_views_batch(&q);
                }
                let slab = st
                    .mapped_slabs
                    .read()
                    .ok()
                    .and_then(|s| s.get(slab_idx).cloned());
                let Some(slab) = slab else {
                    return;
                };
                let min_va = ranges.first().map_or(0, |&(lo, _)| lo);
                let max_va = ranges.last().map_or(0, |&(_, hi)| hi);
                let gw_pages = snapshot_gpu_written_pages(st, min_va, max_va);
                let mut dummy_pages = 0u64;
                let mut pending = Vec::new();
                for (r_lo, r_hi) in ranges {
                    sync_refresh_dirty_range(
                        st,
                        &slab,
                        base,
                        slab_off,
                        r_lo,
                        r_hi,
                        &gw_pages,
                        &mut dummy_pages,
                        &mut pending,
                    );
                }
                commit_slab_pending_host(st, &mut pending);
            };

            // Fast check for an existing covering slice in `mapped_shadows` or `wide_shadows`
            // and plan `[lo, hi)` bounds under read lock — releasing ALL `mapped_shadows` /
            // `wide_shadows` locks BEFORE `vkAllocateMemory` and initial guest copy!
            let mut smap_need_dirty_refresh = false;
            let mut wide_need_dirty_refresh = false;
            let mut planned: Option<(usize, usize, bool, bool)> = None;
            {
                let smap = st.mapped_shadows.read().unwrap_or_else(|e| e.into_inner());
                if let Some((&base, entry)) = smap.range(..=va).next_back()
                    && req_end <= base.saturating_add(entry.cap)
                {
                    if !ranges_overlap(&entry.dirty_ranges, va, req_end) {
                        return if entry.asking > 0 && entry.asking != u64::MAX {
                            ImportStatus::MappedWatched
                        } else {
                            ImportStatus::MappedUnwatched
                        };
                    }
                    smap_need_dirty_refresh = true;
                }
                if !smap_need_dirty_refresh && st.wide_shadows_len.load(Ordering::Relaxed) > 0 {
                    let wide = st.wide_shadows.read().unwrap_or_else(|e| e.into_inner());
                    if let Some(entry) = wide
                        .iter()
                        .find(|e| va >= e.base && req_end <= e.base.saturating_add(e.cap))
                    {
                        if !ranges_overlap(&entry.dirty_ranges, va, req_end) {
                            return if entry.asking > 0 && entry.asking != u64::MAX {
                                ImportStatus::MappedWatched
                            } else {
                                ImportStatus::MappedUnwatched
                            };
                        }
                        wide_need_dirty_refresh = true;
                    }
                }
                if !smap_need_dirty_refresh && !wide_need_dirty_refresh {
                    let mut lo = req_lo.next_multiple_of(align);
                    if lo > va {
                        lo = va & !(align - 1);
                    }
                    let mut hi = req_hi.next_multiple_of(align);
                    let mut crosses = false;
                    let mut subsumed_vram = false;
                    if is_whole_ext {
                        let mut partial_overlap = false;
                        let mut subsumed_idxs: Vec<usize> = Vec::new();
                        let start_key = smap
                            .range(..lo)
                            .next_back()
                            .filter(|(o_at, e)| o_at.saturating_add(e.cap) > lo)
                            .map(|(&o_at, _)| o_at)
                            .unwrap_or(lo);
                        for (&o_at, e) in smap.range(start_key..hi) {
                            let o_end = o_at.saturating_add(e.cap);
                            if o_at >= hi || o_end <= lo {
                                continue;
                            }
                            if o_at >= lo && o_end <= hi {
                                subsumed_idxs.push(e.slab_idx);
                            } else {
                                partial_overlap = true;
                                break;
                            }
                        }
                        if partial_overlap {
                            crosses = true;
                            lo = va & !(align - 1);
                            hi = req_end.next_multiple_of(align);
                        } else if !subsumed_idxs.is_empty()
                            && let Ok(slabs) = st.mapped_slabs.read()
                        {
                            subsumed_vram = subsumed_idxs
                                .iter()
                                .any(|&o_idx| slabs.get(o_idx).is_some_and(|s| s.is_device_local));
                        }
                    } else {
                        if let Some((&p_at, p_e)) = smap.range(..=va).next_back() {
                            let p_end = p_at.saturating_add(p_e.cap);
                            if p_end <= va {
                                if p_end > lo {
                                    lo = p_end;
                                }
                            } else {
                                crosses = true;
                            }
                        }
                        if !crosses
                            && let Some((&n_at, _)) = smap.range(va..).next()
                        {
                            if n_at >= req_end {
                                if n_at < hi {
                                    hi = n_at;
                                }
                            } else {
                                crosses = true;
                            }
                        }
                        if crosses {
                            lo = va & !(align - 1);
                            hi = req_end.next_multiple_of(align);
                        } else {
                            lo = lo.next_multiple_of(align);
                            hi &= !(align - 1);
                        }
                    }
                    planned = Some((lo, hi, crosses, prefer_vram || subsumed_vram));
                }
            }

            if smap_need_dirty_refresh {
                let drained = {
                    let mut smap = st.mapped_shadows.write().unwrap_or_else(|e| e.into_inner());
                    if let Some((&base, entry)) = smap.range_mut(..=va).next_back()
                        && req_end <= base.saturating_add(entry.cap)
                    {
                        let ranges = if allow_watch {
                            if init_asking > entry.asking && entry.asking != u64::MAX {
                                entry.asking = init_asking;
                            }
                            std::mem::take(&mut entry.dirty_ranges)
                        } else {
                            entry
                                .dirty_ranges
                                .iter()
                                .copied()
                                .filter(|&(a, b)| a < req_end && va < b)
                                .collect()
                        };
                        let status = if entry.asking > 0 && entry.asking != u64::MAX {
                            ImportStatus::MappedWatched
                        } else {
                            ImportStatus::MappedUnwatched
                        };
                        Some((base, entry.slab_idx, entry.slab_off, ranges, status))
                    } else {
                        None
                    }
                };
                if let Some((base, slab_idx, slab_off, ranges, status)) = drained {
                    refresh_dirty_subranges(base, slab_idx, slab_off, ranges, allow_watch);
                    return status;
                }
            }
            if wide_need_dirty_refresh {
                let drained = {
                    let mut wide = st.wide_shadows.write().unwrap_or_else(|e| e.into_inner());
                    if let Some(entry) = wide
                        .iter_mut()
                        .find(|e| va >= e.base && req_end <= e.base.saturating_add(e.cap))
                    {
                        let ranges = if allow_watch {
                            if init_asking > entry.asking && entry.asking != u64::MAX {
                                entry.asking = init_asking;
                            }
                            std::mem::take(&mut entry.dirty_ranges)
                        } else {
                            entry
                                .dirty_ranges
                                .iter()
                                .copied()
                                .filter(|&(a, b)| a < req_end && va < b)
                                .collect()
                        };
                        let status = if entry.asking > 0 && entry.asking != u64::MAX {
                            ImportStatus::MappedWatched
                        } else {
                            ImportStatus::MappedUnwatched
                        };
                        Some((entry.base, entry.slab_idx, entry.slab_off, ranges, status))
                    } else {
                        None
                    }
                };
                if let Some((base, slab_idx, slab_off, ranges, status)) = drained {
                    refresh_dirty_subranges(base, slab_idx, slab_off, ranges, allow_watch);
                    return status;
                }
            }

            let Some((lo, hi, mut crosses, prefer_vram_final)) = planned else {
                return ImportStatus::Failed;
            };
            if lo > va || hi < req_end || hi <= lo {
                return ImportStatus::Failed;
            }
            let final_bytes = hi - lo;
            if final_bytes > (256 << 20) || (vram_only && crosses) {
                return ImportStatus::Failed;
            }
            let alloc_bytes = final_bytes.next_multiple_of(256);
            // Allocate slab memory (may call `vkAllocateMemory`) and copy guest data
            // COMPLETELY OUTSIDE `st.mapped_shadows.write()` so `wsync` and readers never stall.
            let Some((slab_idx, slab_off, slab)) =
                alloc_mapped_slab_slice_ex(st, alloc_bytes, prefer_vram_final || vram_only, vram_only)
            else {
                return ImportStatus::Failed;
            };
            let t0 = Instant::now();
            write_slab_from_guest(st, &slab, slab_off, lo, final_bytes);

            // Briefly acquire `st.mapped_shadows.write()` only to verify no concurrent insert
            // raced us, preserve any GPU-written pages via `copy_slab_to_slab`, and insert.
            let mut smap = st.mapped_shadows.write().unwrap_or_else(|e| e.into_inner());
            if let Some((&base, entry)) = smap.range(..=va).next_back()
                && req_end <= base.saturating_add(entry.cap)
            {
                let status = if entry.asking > 0 && entry.asking != u64::MAX {
                    ImportStatus::MappedWatched
                } else {
                    ImportStatus::MappedUnwatched
                };
                return status;
            }
            if st.wide_shadows_len.load(Ordering::Relaxed) > 0 {
                let wide = st.wide_shadows.read().unwrap_or_else(|e| e.into_inner());
                if let Some(entry) = wide
                    .iter()
                    .find(|e| va >= e.base && req_end <= e.base.saturating_add(e.cap))
                {
                    let status = if entry.asking > 0 && entry.asking != u64::MAX {
                        ImportStatus::MappedWatched
                    } else {
                        ImportStatus::MappedUnwatched
                    };
                    return status;
                }
            }
            // Re-validate overlap against current `smap` state (in case another thread inserted
            // a neighbor while locks were released).
            let mut subsumed: Vec<(usize, usize, usize, usize)> = Vec::new();
            let mut overlap_src: Vec<(usize, usize, usize, usize)> = Vec::new();
            {
                let start_key = smap
                    .range(..lo)
                    .next_back()
                    .filter(|(o_at, e)| o_at.saturating_add(e.cap) > lo)
                    .map(|(&o_at, _)| o_at)
                    .unwrap_or(lo);
                let mut partial_overlap = false;
                for (&o_at, e) in smap.range(start_key..hi) {
                    let o_end = o_at.saturating_add(e.cap);
                    if o_at >= hi || o_end <= lo {
                        continue;
                    }
                    overlap_src.push((o_at, e.cap, e.slab_idx, e.slab_off));
                    if !crosses && is_whole_ext && o_at >= lo && o_end <= hi {
                        subsumed.push((o_at, e.cap, e.slab_idx, e.slab_off));
                    } else {
                        partial_overlap = true;
                    }
                }
                if !crosses && partial_overlap {
                    subsumed.clear();
                    if vram_only {
                        return ImportStatus::Failed;
                    }
                    crosses = true;
                }
            }
            // Preserve any GPU-written 64 KiB pages from overlapping/subsumed `smap` slices.
            // Snapshot descriptors first, releasing `gpu_written_mapped` & `mapped_slabs`
            // before locking pure-leaf `st.slab_uploads`.
            let mut dev_copies: Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)> = Vec::new();
            if !overlap_src.is_empty()
                && let Ok(gw) = st.gpu_written_mapped.read()
                && !gw.is_empty()
                && let Ok(slabs_snap) = st.mapped_slabs.read()
            {
                for (o_at, o_len, o_slab_idx, o_off) in overlap_src {
                    let Some(o_slab) = slabs_snap.get(o_slab_idx) else {
                        continue;
                    };
                    let o_end = o_at.saturating_add(o_len);
                    let mut p = o_at.max(lo);
                    let end_p = o_end.min(hi);
                    while p < end_p {
                        let next_pg_end = ((p >> 16) + 1) << 16;
                        let chunk_hi = end_p.min(next_pg_end);
                        if gw.contains(&(p >> 16)) {
                            let src_off = o_off + (p - o_at);
                            let dst_off = slab_off + (p - lo);
                            let nbytes = chunk_hi - p;
                            if nbytes > 0
                                && src_off.saturating_add(nbytes) <= o_slab.capacity
                                && dst_off.saturating_add(nbytes) <= slab.capacity
                            {
                                dev_copies.push((
                                    o_slab.buffer,
                                    src_off as u64,
                                    slab.buffer,
                                    dst_off as u64,
                                    nbytes as u64,
                                ));
                            }
                        }
                        p = chunk_hi;
                    }
                }
            }
            if !dev_copies.is_empty()
                && let Ok(mut q) = st.slab_uploads.lock()
            {
                q.pending_dev.extend(dev_copies);
                st.slab_uploads_pending.store(true, Ordering::Release);
            }
            let init_dirty_ranges = if st.freeing_gen.load(Ordering::Acquire) != gen_before {
                vec![(lo, hi)]
            } else {
                Vec::new()
            };
            st.mem_import_us
                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            st.mem_regions_ok.fetch_add(1, Ordering::Relaxed);
            if crosses {
                let mut wide = st.wide_shadows.write().unwrap_or_else(|e| e.into_inner());
                wide.push(WideShadow {
                    base: lo,
                    cap: final_bytes,
                    slab_idx,
                    slab_off,
                    dirty_ranges: init_dirty_ranges,
                    asking: init_asking,
                });
                st.wide_shadows_len.fetch_add(1, Ordering::Relaxed);
                st.wide_shadows_dirty.store(true, Ordering::Release);
                drop(wide);
                drop(smap);
                stamp_mem_dir_slab_range(
                    st,
                    lo,
                    final_bytes,
                    slab_idx,
                    slab_off,
                    slab.bda,
                    slab.capacity,
                );
                static WIDE_LOG: AtomicU64 = AtomicU64::new(0);
                if WIDE_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::info!(
                        va = format_args!("{va:#x}"),
                        lo = format_args!("{lo:#x}"),
                        final_bytes,
                        init_asking,
                        slab_idx,
                        slab_used_mb = st.mapped_shadow_bytes.load(Ordering::Relaxed) >> 20,
                        "[victory-vulkan] wide MEM_MAPPED slice cached"
                    );
                }
                if init_asking > 0 {
                    ImportStatus::MappedWatched
                } else {
                    ImportStatus::MappedUnwatched
                }
            } else {
                for (o_at, _, _, _) in &subsumed {
                    smap.remove(o_at);
                }
                smap.insert(
                    lo,
                    MappedShadow {
                        cap: final_bytes,
                        slab_idx,
                        slab_off,
                        dirty_ranges: init_dirty_ranges,
                        asking: init_asking,
                        is_private_ww,
                        alloc_base,
                    },
                );
                drop(smap);
                stamp_mem_dir_slab_range(
                    st,
                    lo,
                    final_bytes,
                    slab_idx,
                    slab_off,
                    slab.bda,
                    slab.capacity,
                );
                if is_private_ww {
                    st.has_private_shadows.store(true, Ordering::Release);
                }
                if let Ok(mut v) = st.new_or_dirty_shadows.lock() {
                    v.push(lo);
                    st.new_or_dirty_pending.store(true, Ordering::Release);
                }
                static SHADOW_LOG: AtomicU64 = AtomicU64::new(0);
                if SHADOW_LOG.fetch_add(1, Ordering::Relaxed) < 12 {
                    tracing::info!(
                        va = format_args!("{va:#x}"),
                        lo = format_args!("{lo:#x}"),
                        final_bytes,
                        whole = is_whole_ext,
                        subsumed = subsumed.len(),
                        init_asking,
                        slab_idx,
                        slab_used_mb = st.mapped_shadow_bytes.load(Ordering::Relaxed) >> 20,
                        "[victory-vulkan] MEM_MAPPED slice cached in permanent slab"
                    );
                }
                if init_asking > 0 {
                    ImportStatus::MappedWatched
                } else {
                    ImportStatus::MappedUnwatched
                }
            }
        };

        if !needs_slab
            && first_type == MEM_PRIVATE
            && allow_watch
            && let Some((w_lo, w_hi)) = whole_ext
            && let Some(pool) = st.sparse_pool.as_ref()
            && !IN_CMD_RING.with(|c| c.get())
        {
            // For oversized multi-subheap `WRITE_COMBINED` (`0x400`) reservations (> 1 GiB, such as
            // GTA 6's `0x990000000..0x9dfd00000`, 1,277 MiB), promote ONLY the upper pure-GPU
            // top-down rendering window (`wc_hi - top_gpu_wc_bytes .. wc_hi`) sized strictly within
            // `VICTORY_VK_SPARSE_WC_MB` (capped at 528 MiB) so 100% of tiles are pre-bound into
            // `DEVICE_LOCAL` VRAM (`v = N, h = 0, unbound = 0`) and synchronously zero-filled +
            // initialized BEFORE publishing into `mapped_shadows` or `aux_memory_dir`. That
            // eliminates both `TILE_UNBOUND` dropped writes and `Xid 13` MMU fault races while
            // leaving `0x998000000..sp_lo` (`0x9a4000000` CPU-readback exposure per `shadow.rs:4482`)
            // on zero-copy `HostImportRegion`.
            let c_lo = w_lo.next_multiple_of(crate::watch::PAGE);
            let c_hi = w_hi & !(crate::watch::PAGE - 1);
            let alloc_base_ptr = info.AllocationBase;
            let raw_wc = crate::shadow::write_combined_bounds_at(va as u64);
            let top_gpu_wc_bytes = (st.sparse_wc_mb.min(528) & !1) << 20;
            let wc_bounds = raw_wc
                .and_then(|(from, to)| {
                    let wc_lo = (from as usize).next_multiple_of(crate::watch::PAGE);
                    let wc_hi = (to as usize) & !(crate::watch::PAGE - 1);
                    let wc_span = wc_hi.saturating_sub(wc_lo);
                    if wc_span > (1024 << 20) {
                        if c_hi == wc_hi && top_gpu_wc_bytes >= (32 << 20) {
                            Some((wc_hi - top_gpu_wc_bytes, wc_hi))
                        } else {
                            None
                        }
                    } else if wc_span <= top_gpu_wc_bytes {
                        Some((wc_lo, wc_hi))
                    } else {
                        None
                    }
                })
                .filter(|&(lo, hi)| {
                    let span = hi.saturating_sub(lo);
                    lo <= va && hi >= req_end && span >= (32 << 20) && span <= (2048 << 20)
                });
            static PROF_PRIV_ON: OnceLock<bool> = OnceLock::new();
            if *PROF_PRIV_ON.get_or_init(|| {
                std::env::var_os("VICTORY_VK_PROFILE").is_some_and(|v| v == "1")
            }) && (w_hi - w_lo) >= (32 << 20)
            {
                static BIG_PRIV_LOG: AtomicU64 = AtomicU64::new(0);
                if BIG_PRIV_LOG.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::info!(
                        alloc_base = format_args!("{:#x}", alloc_base_ptr as usize),
                        c_lo = format_args!("{c_lo:#x}"),
                        c_hi = format_args!("{c_hi:#x}"),
                        c_mb = c_hi.saturating_sub(c_lo) >> 20,
                        raw_wc = ?raw_wc.map(|(a, b)| format!("{a:#x}..{b:#x} ({}M)", (b - a) >> 20)),
                        sp = ?wc_bounds.map(|(a, b)| format!("{a:#x}..{b:#x} ({}M)", (b - a) >> 20)),
                        "[victory-vulkan] inspecting large MEM_PRIVATE heap for sparse WC VRAM"
                    );
                }
            }
            if let Some((sp_lo, sp_hi)) = wc_bounds
                && c_hi > c_lo
            {
                static SPARSE_WC_INIT_LOCK: Mutex<()> = Mutex::new(());
                let _sparse_init_lock = SPARSE_WC_INIT_LOCK
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let sp_span = sp_hi - sp_lo;
                if let Ok(smap) = st.mapped_shadows.read()
                    && let Some((&s_at, se)) = smap.range(..=va).next_back()
                    && req_end <= s_at.saturating_add(se.cap)
                {
                    return ImportStatus::MappedWatched;
                }
                let mut overlaps_existing = false;
                if let Ok(map) = st.regions.read() {
                    if let Some((&r_at, &(r_len, _))) = map.range(..sp_hi).next_back()
                        && r_at.saturating_add(r_len) > sp_lo
                    {
                        overlaps_existing = true;
                    }
                } else {
                    overlaps_existing = true;
                }
                if !overlaps_existing {
                    if let Ok(smap) = st.mapped_shadows.read() {
                        if let Some((&s_at, se)) = smap.range(..sp_hi).next_back()
                            && s_at.saturating_add(se.cap) > sp_lo
                        {
                            overlaps_existing = true;
                        }
                    } else {
                        overlaps_existing = true;
                    }
                }
                let watch_res = if overlaps_existing {
                    None
                } else {
                    crate::watch::writes(c_lo, c_hi, false)
                };
                if overlaps_existing || watch_res.is_none() {
                    tracing::info!(
                        lo = format_args!("{sp_lo:#x}"),
                        hi = format_args!("{sp_hi:#x}"),
                        mb = sp_span >> 20,
                        c_lo = format_args!("{c_lo:#x}"),
                        c_hi = format_args!("{c_hi:#x}"),
                        overlaps_existing,
                        watch_ok = watch_res.is_some(),
                        "[victory-vulkan] skipped sparse WC VRAM promotion"
                    );
                }
                if let Some((init_asking, _)) = watch_res
                    && let Ok(sp) = SparseVramBuffer::new(st.backend.device.clone(), sp_span)
                {
                    let sp_arc = Arc::new(sp);
                    let sp_bda = sp_arc.bda;
                    let sp_buf = sp_arc.buffer;
                    let sp_cap = sp_arc.capacity;
                    // Synchronously pre-bind 100% of tiles into `DEVICE_LOCAL` VRAM, zero-fill,
                    // and copy all initial non-zero guest pages BEFORE publishing into
                    // `mapped_shadows` or stamping `aux_memory_dir`.
                    let init_t0 = Instant::now();
                    let _ = sp_arc.ensure_range(pool, 0, sp_span, true);
                    let mut init_ok = sp_arc.is_range_bound(0, sp_span);
                    if init_ok {
                        let fill_bytes = (sp_span & !3) as u64;
                        let dev = st.backend.device.device.clone();
                        init_ok = vk_submit_init_cmd(|rec| {
                            if fill_bytes >= 4 {
                                unsafe { dev.cmd_fill_buffer(rec.raw(), sp_buf, 0, fill_bytes, 0) };
                                rec.memory_barrier(
                                    vk::PipelineStageFlags2::TRANSFER,
                                    vk::AccessFlags2::TRANSFER_WRITE,
                                    vk::PipelineStageFlags2::ALL_COMMANDS,
                                    vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                                );
                            }
                        })
                        .is_ok();
                    }
                    let mut nonzero_pages = 0usize;
                    if init_ok
                        && let Some(stage) = create_mapped_bda_buffer_ex(
                            st.backend.device.clone(),
                            8 << 20,
                            false,
                        )
                    {
                        let safecopy_on = crate::safecopy::on();
                        let mut page_buf = vec![0u8; crate::watch::PAGE];
                        let mut stage_used = 0usize;
                        let mut regions: Vec<vk::BufferCopy> = Vec::with_capacity(128);
                        let flush_stage =
                            |regions: &mut Vec<vk::BufferCopy>, stage_used: &mut usize| -> bool {
                                if regions.is_empty() {
                                    return true;
                                }
                                let dev = st.backend.device.device.clone();
                                let src_buf = stage.buffer;
                                let ok = vk_submit_init_cmd(|rec| {
                                    unsafe {
                                        dev.cmd_copy_buffer(rec.raw(), src_buf, sp_buf, regions);
                                    }
                                    rec.memory_barrier(
                                        vk::PipelineStageFlags2::TRANSFER,
                                        vk::AccessFlags2::TRANSFER_WRITE,
                                        vk::PipelineStageFlags2::ALL_COMMANDS,
                                        vk::AccessFlags2::MEMORY_READ
                                            | vk::AccessFlags2::MEMORY_WRITE,
                                    );
                                })
                                .is_ok();
                                regions.clear();
                                *stage_used = 0;
                                ok
                            };
                        let mut cur = 0usize;
                        while cur < sp_span && init_ok {
                            let nbytes = (sp_span - cur).min(crate::watch::PAGE);
                            let gva = sp_lo.saturating_add(cur);
                            let dst = &mut page_buf[..nbytes];
                            unsafe {
                                if safecopy_on {
                                    if !crate::safecopy::copy(
                                        dst.as_mut_ptr(),
                                        gva as *const u8,
                                        nbytes,
                                    ) {
                                        copy_guest_or_zero(gva, dst.as_mut_ptr(), nbytes);
                                    }
                                } else {
                                    copy_guest_or_zero(gva, dst.as_mut_ptr(), nbytes);
                                }
                            }
                            if !is_all_zero_bytes(dst) {
                                nonzero_pages += 1;
                                if stage_used + nbytes > stage.capacity {
                                    init_ok = flush_stage(&mut regions, &mut stage_used);
                                    if !init_ok {
                                        break;
                                    }
                                }
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        dst.as_ptr(),
                                        stage.mapped.add(stage_used),
                                        nbytes,
                                    );
                                }
                                regions.push(vk::BufferCopy {
                                    src_offset: stage_used as u64,
                                    dst_offset: cur as u64,
                                    size: nbytes as u64,
                                });
                                stage_used += nbytes;
                            }
                            cur += nbytes;
                        }
                        if init_ok {
                            init_ok = flush_stage(&mut regions, &mut stage_used);
                        }
                    } else if init_ok {
                        init_ok = false;
                    }
                    if init_ok {
                        let slab_arc = Arc::new(MappedBdaBuffer {
                            dev: st.backend.device.clone(),
                            buffer: sp_buf,
                            memory: vk::DeviceMemory::null(),
                            mapped: std::ptr::null_mut(),
                            bda: sp_bda,
                            capacity: sp_cap,
                            is_device_local: true,
                            sparse: Some(sp_arc),
                        });
                        let mut inserted_slab_idx: Option<usize> = None;
                        if let Ok(mut smap) = st.mapped_shadows.write() {
                            let race_overlap = smap
                                .range(..sp_hi)
                                .next_back()
                                .is_some_and(|(&s_at, se)| s_at.saturating_add(se.cap) > sp_lo);
                            if !race_overlap {
                                let slab_idx = {
                                    let mut slabs =
                                        st.mapped_slabs.write().unwrap_or_else(|e| e.into_inner());
                                    let idx = slabs.len();
                                    slabs.push(Arc::clone(&slab_arc));
                                    idx
                                };
                                smap.insert(
                                    sp_lo,
                                    MappedShadow {
                                        cap: sp_span,
                                        slab_idx,
                                        slab_off: 0,
                                        dirty_ranges: Vec::new(),
                                        asking: init_asking,
                                        is_private_ww: true,
                                        alloc_base: info.AllocationBase as usize,
                                    },
                                );
                                inserted_slab_idx = Some(slab_idx);
                            }
                        }
                        if let Some(slab_idx) = inserted_slab_idx {
                            st.has_private_shadows.store(true, Ordering::Release);
                            st.has_sparse_wc.store(true, Ordering::Release);
                            if let Ok(mut v) = st.new_or_dirty_shadows.lock() {
                                v.push(sp_lo);
                                st.new_or_dirty_pending.store(true, Ordering::Release);
                            }
                            // 100% of tiles are already bound, zero-filled, and initialized on GPU,
                            // so stamping the full range into `aux_memory_dir` is completely race-free.
                            stamp_mem_dir_slab_range(
                                st, sp_lo, sp_span, slab_idx, 0, sp_bda, sp_cap,
                            );
                            tracing::info!(
                                lo = format_args!("{sp_lo:#x}"),
                                hi = format_args!("{sp_hi:#x}"),
                                mb = sp_span >> 20,
                                alloc_base = format_args!("{:#x}", alloc_base_ptr as usize),
                                committed_mb = (c_hi - c_lo) >> 20,
                                bda = format_args!("{sp_bda:#x}"),
                                init_asking,
                                nonzero_pages,
                                init_ms = init_t0.elapsed().as_millis() as u64,
                                "[victory-vulkan] created pre-bound SPARSE WC VRAM region (100% bound, 0 splits)"
                            );
                            return ImportStatus::MappedWatched;
                        }
                    } else {
                        tracing::warn!(
                            lo = format_args!("{sp_lo:#x}"),
                            hi = format_args!("{sp_hi:#x}"),
                            mb = sp_span >> 20,
                            "[victory-vulkan] pre-bound SPARSE WC VRAM init failed; falling back to host import"
                        );
                    }
                }
            }
        }

        if !needs_slab
            && first_type == MEM_PRIVATE
            && allow_watch
            && vram_private
            && whole_ext.is_some()
            && (prefer_vram || is_priv_shadow)
        {
            let mut p_lo = at;
            let mut p_hi = target_end;
            let mut overlaps_req = false;
            if let Ok(map) = st.regions.read() {
                if let Some((&r_at, &(r_len, _))) = map.range(..=va).next_back() {
                    let r_end = r_at.saturating_add(r_len);
                    if r_end > va {
                        overlaps_req = true;
                    } else if r_end > p_lo {
                        p_lo = r_end;
                    }
                }
                if !overlaps_req
                    && let Some((&r_at, _)) = map.range(va..).next()
                {
                    if r_at < req_end {
                        overlaps_req = true;
                    } else if r_at < p_hi {
                        p_hi = r_at;
                    }
                }
            } else {
                overlaps_req = true;
            }
            p_lo = p_lo.next_multiple_of(align);
            p_hi &= !(align - 1);
            if !overlaps_req
                && p_lo <= va
                && p_hi >= req_end
                && p_hi > p_lo
                && (p_hi - p_lo) <= (64 << 20)
                && let Some((init_asking, _)) = crate::watch::writes(p_lo, p_hi, false)
            {
                let status = cache_in_slab(
                    p_lo,
                    p_hi,
                    false,
                    true,
                    Some(init_asking),
                    true,
                    info.AllocationBase as usize,
                );
                if status != ImportStatus::Failed {
                    static PROMO_LOG: AtomicU64 = AtomicU64::new(0);
                    if PROMO_LOG.fetch_add(1, Ordering::Relaxed) < 12 {
                        tracing::info!(
                            lo = format_args!("{p_lo:#x}"),
                            bytes = p_hi - p_lo,
                            prefer_vram,
                            vram_used_mb = st.vram_shadow_bytes.load(Ordering::Relaxed) >> 20,
                            "[victory-vulkan] promoted MEM_PRIVATE region to DEVICE_LOCAL VRAM slab"
                        );
                    }
                    return status;
                }
            }
        }

        if needs_slab {
            return cache_in_slab(at, target_end, whole_ext.is_some(), false, None, false, 0);
        }
        let _ = saw_ro_mapped;

        let mut lo = at;
        let mut hi = target_end;
        let mut smap_partial_overlap = false;
        if (vram_private || st.has_sparse_wc.load(Ordering::Acquire))
            && let Ok(smap) = st.mapped_shadows.read()
        {
            for (&s_at, entry) in smap.iter() {
                let s_end = s_at.saturating_add(entry.cap);
                if s_end <= va && s_end > lo {
                    lo = s_end;
                }
                if s_at >= req_end && s_at < hi {
                    hi = s_at;
                }
                if s_at <= va && req_end <= s_end && !ranges_overlap(&entry.dirty_ranges, va, req_end)
                {
                    return if entry.asking > 0 && entry.asking != u64::MAX {
                        ImportStatus::MappedWatched
                    } else {
                        ImportStatus::MappedUnwatched
                    };
                }
                if s_at < req_end && s_end > va {
                    smap_partial_overlap = true;
                    break;
                }
            }
        }
        if smap_partial_overlap {
            static SMAP_OV_WARN: AtomicU64 = AtomicU64::new(0);
            if SMAP_OV_WARN.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    va = format_args!("{va:#x}"),
                    len,
                    "[victory-vulkan] MEM_PRIVATE partial overlap with mapped_shadows routed to cache_in_slab"
                );
            }
            return cache_in_slab(
                va & !(align - 1),
                req_end_aligned,
                false,
                false,
                None,
                false,
                0,
            );
        }

        let mut map = st.regions.write().unwrap_or_else(|e| e.into_inner());
        if map.len() >= 8192 {
            drop(map);
            return cache_in_slab(at, target_end, false, false, None, false, 0);
        }
        if st.backend.translate_gpu_address(va, len).is_some() {
            return ImportStatus::HostZeroCopy;
        }
        // Clip against any adjacent imported region so there is never an overlap;
        // if a wider `MEM_PRIVATE` view overlaps one or more already-imported regions,
        // coalesce them into a SINGLE contiguous zero-copy `HostImportRegion` union (capped
        // at 64 MiB unless the explicit request itself is wider) and retire old handles.
        let mut overlaps: Vec<(usize, usize)> = Vec::new();
        if let Some((&r_at, &(r_len, _))) = map.range(..va).next_back() {
            let r_end = r_at.saturating_add(r_len);
            if r_end <= va {
                if r_end > lo {
                    lo = r_end;
                }
            } else {
                overlaps.push((r_at, r_len));
            }
        }
        for (&r_at, &(r_len, _)) in map.range(va..req_end) {
            overlaps.push((r_at, r_len));
        }
        if let Some((&r_at, _)) = map.range(req_end..).next()
            && r_at < hi
        {
            hi = r_at;
        }
        if !overlaps.is_empty() {
            if first_type == MEM_PRIVATE {
                let mut union_lo = (va & !(align - 1)).min(
                    overlaps
                        .iter()
                        .map(|&(a, _)| a)
                        .min()
                        .unwrap_or(va),
                ) & !(align - 1);
                let mut union_hi = req_end_aligned
                    .max(
                        overlaps
                            .iter()
                            .map(|&(a, l)| a.saturating_add(l))
                            .max()
                            .unwrap_or(req_end_aligned),
                    )
                    .next_multiple_of(align);
                // Expand union fixpoint using O(log N) BTreeMap range probes.
                loop {
                    let mut grew = false;
                    if let Some((&r_at, &(r_len, _))) = map.range(..union_lo).next_back() {
                        let r_end = r_at.saturating_add(r_len);
                        if r_end > union_lo {
                            let new_lo = union_lo.min(r_at) & !(align - 1);
                            let new_hi = union_hi.max(r_end).next_multiple_of(align);
                            if new_lo < union_lo || new_hi > union_hi {
                                union_lo = new_lo;
                                union_hi = new_hi;
                                grew = true;
                            }
                        }
                    }
                    for (&r_at, &(r_len, _)) in map.range(union_lo..union_hi) {
                        let r_end = r_at.saturating_add(r_len);
                        let new_hi = union_hi.max(r_end).next_multiple_of(align);
                        if new_hi > union_hi {
                            union_hi = new_hi;
                            grew = true;
                        }
                    }
                    if !grew {
                        break;
                    }
                }
                let start_key = map
                    .range(..union_lo)
                    .next_back()
                    .filter(|(r_at, (r_len, _))| r_at.saturating_add(*r_len) > union_lo)
                    .map(|(&r_at, _)| r_at)
                    .unwrap_or(union_lo);
                let subsumed_keys: Vec<(usize, usize)> = map
                    .range(start_key..union_hi)
                    .filter_map(|(&r_at, &(r_len, _))| {
                        let r_end = r_at.saturating_add(r_len);
                        (r_at < union_hi && r_end > union_lo).then_some((r_at, r_len))
                    })
                    .collect();
                let union_bytes = union_hi.saturating_sub(union_lo);
                let max_union = (1024usize << 20).max(req_end_aligned.saturating_sub(va & !(align - 1)));
                // Verify the entire contiguous union [union_lo, union_hi) is committed readable MEM_PRIVATE.
                let mut union_ok = union_bytes > 0 && union_bytes <= max_union;
                if union_ok {
                    let mut probe = union_lo;
                    let mut steps = 0usize;
                    while probe < union_hi && steps < 4096 {
                        steps += 1;
                        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                        let q = unsafe {
                            VirtualQuery(
                                probe as *const c_void,
                                &mut m,
                                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                            )
                        };
                        if q == 0
                            || m.State != MEM_COMMIT
                            || m.Type != MEM_PRIVATE
                            || (m.Protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0
                            || (m.Protect & READABLE) == 0
                            || m.RegionSize == 0
                        {
                            union_ok = false;
                            break;
                        }
                        let mend = (m.BaseAddress as usize).saturating_add(m.RegionSize);
                        if mend <= probe {
                            union_ok = false;
                            break;
                        }
                        probe = mend;
                    }
                    if probe < union_hi {
                        union_ok = false;
                    }
                }
                let subsumed_bytes: u64 = subsumed_keys.iter().map(|&(_, l)| l as u64).sum();
                let live = st.mem_bytes_live.load(Ordering::Relaxed);
                let net_live = live
                    .saturating_sub(subsumed_bytes)
                    .saturating_add(union_bytes as u64);
                if union_ok && net_live <= st.max_host_bytes {
                    let t0 = Instant::now();
                    // SAFETY: `VirtualQuery` verified `[union_lo, union_hi)` is committed private RAM,
                    // `st.regions` write lock is held, and old handles are retired until GPU completion.
                    match unsafe {
                        st.backend
                            .register_host_memory(union_lo as *mut c_void, union_bytes)
                    } {
                        Ok(region) => {
                            let mut retired_old: Vec<Arc<HostImportRegion>> =
                                Vec::with_capacity(subsumed_keys.len());
                            for (old_at, old_len) in subsumed_keys {
                                if let Some((_, old_reg)) = map.remove(&old_at) {
                                    if old_at != union_lo {
                                        let _ = st.backend.host_memory.forget(old_at);
                                    }
                                    st.mem_bytes_live
                                        .fetch_sub(old_len as u64, Ordering::Relaxed);
                                    retired_old.push(old_reg);
                                }
                            }
                            let union_bda = region.device_address;
                            map.insert(union_lo, (union_bytes, region));
                            st.mem_bytes_live
                                .fetch_add(union_bytes as u64, Ordering::Relaxed);
                            st.mem_bytes_total
                                .fetch_add(union_bytes as u64, Ordering::Relaxed);
                            st.mem_regions_ok.fetch_add(1, Ordering::Relaxed);
                            st.mem_import_us
                                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                            drop(map);
                            register_and_stamp_mem_dir_region(st, union_lo, union_bytes, union_bda);
                            if !retired_old.is_empty()
                                && let Ok(mut retire) = st.retire_regions.lock()
                            {
                                // Keep subsumed zero-copy aliases mapped (`seq = u64::MAX`) until
                                // `on_host_memory_freeing` actually frees the guest VA: existing
                                // bindless descriptors in `desc_heap` and `aux_memory_dir` still hold
                                // `old_reg.device_address` and dropping `old_reg` early causes an
                                // immediate GPU MMU fault (`Xid 13`). Costs 0 VRAM and 0 host RAM.
                                for old_reg in retired_old {
                                    retire.push((u64::MAX, old_reg));
                                }
                            }
                            static MERGE_LOG: AtomicU64 = AtomicU64::new(0);
                            if MERGE_LOG.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::info!(
                                    va = format_args!("{va:#x}"),
                                    len,
                                    union_lo = format_args!("{union_lo:#x}"),
                                    union_bytes,
                                    subsumed = overlaps.len(),
                                    "[victory-vulkan] coalesced overlapping MEM_PRIVATE regions into zero-copy union"
                                );
                            }
                            return ImportStatus::HostZeroCopy;
                        }
                        Err(e) => {
                            let err_us = t0.elapsed().as_micros() as u64;
                            VK_PREIMP_SPLIT[5].fetch_add(err_us, Ordering::Relaxed);
                            let errs = st.mem_regions_err.fetch_add(1, Ordering::Relaxed);
                            if errs < 12 {
                                tracing::warn!(
                                    va = format_args!("{va:#x}"),
                                    union_lo = format_args!("{union_lo:#x}"),
                                    union_bytes,
                                    err_ms = format_args!("{:.2}", err_us as f64 / 1000.0),
                                    error = %format!("{e:#}"),
                                    "[victory-vulkan] union register_host_memory failed; falling back to slab"
                                );
                            }
                        }
                    }
                }
            }
            let (r_at, r_len) = overlaps[0];
            static OVERLAP_WARN: AtomicU64 = AtomicU64::new(0);
            if first_type == MEM_PRIVATE && OVERLAP_WARN.fetch_add(1, Ordering::Relaxed) < 12 {
                tracing::warn!(
                    va = format_args!("{va:#x}"),
                    len,
                    r_at = format_args!("{r_at:#x}"),
                    r_len,
                    first_type = format_args!("{first_type:#x}"),
                    "[victory-vulkan] MEM_PRIVATE overlap promoted to mapped_slab"
                );
            }
            drop(map);
            let ov_lo = va & !(align - 1);
            let ov_hi = req_end_aligned;
            let status = if first_type == MEM_PRIVATE
                && allow_watch
                && let Some((init_asking, _)) = crate::watch::writes(ov_lo, ov_hi, false)
            {
                cache_in_slab(
                    ov_lo,
                    ov_hi,
                    false,
                    false,
                    Some(init_asking),
                    true,
                    info.AllocationBase as usize,
                )
            } else {
                cache_in_slab(ov_lo, ov_hi, false, false, None, false, 0)
            };
            if status == ImportStatus::Failed {
                note_failed_host_import(st, va);
            }
            return status;
        }
        lo = lo.next_multiple_of(align);
        hi &= !(align - 1);
        if lo > va || hi < req_end || hi <= lo {
            return ImportStatus::Failed;
        }
        let final_bytes = hi - lo;
        let live = st.mem_bytes_live.load(Ordering::Relaxed);
        if live.saturating_add(final_bytes as u64) > st.max_host_bytes {
            static CAP_WARN: AtomicU64 = AtomicU64::new(0);
            if CAP_WARN.fetch_add(1, Ordering::Relaxed) < 4 {
                tracing::warn!(
                    live_mb = live >> 20,
                    final_bytes,
                    max_mb = st.max_host_bytes >> 20,
                    "[victory-vulkan] host memory import rejected by max_host_bytes cap"
                );
            }
            note_failed_host_import(st, va);
            return ImportStatus::Failed;
        }
        let t0 = Instant::now();
        // SAFETY: `VirtualQuery` just verified `[lo, lo + final_bytes)` is committed private/image RAM,
        // and `on_host_memory_freeing` intercepts every `VirtualFree` before releasing pages.
        match unsafe { st.backend.register_host_memory(lo as *mut c_void, final_bytes) } {
            Ok(region) => {
                let reg_bda = region.device_address;
                st.mem_import_us
                    .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                st.mem_regions_ok.fetch_add(1, Ordering::Relaxed);
                st.mem_bytes_live
                    .fetch_add(final_bytes as u64, Ordering::Relaxed);
                st.mem_bytes_total
                    .fetch_add(final_bytes as u64, Ordering::Relaxed);
                map.insert(lo, (final_bytes, region));
                drop(map);
                register_and_stamp_mem_dir_region(st, lo, final_bytes, reg_bda);
                ImportStatus::HostZeroCopy
            }
            Err(e) => {
                let err_us = t0.elapsed().as_micros() as u64;
                drop(map);
                VK_PREIMP_SPLIT[5].fetch_add(err_us, Ordering::Relaxed);
                let errs = st.mem_regions_err.fetch_add(1, Ordering::Relaxed);
                if errs < 12 {
                    tracing::warn!(
                        va = format_args!("{va:#x}"),
                        lo = format_args!("{lo:#x}"),
                        final_bytes,
                        first_type = format_args!("{first_type:#x}"),
                        protect = format_args!("{:#x}", info.Protect),
                        err_ms = format_args!("{:.2}", err_us as f64 / 1000.0),
                        error = %format!("{e:#}"),
                        "[victory-vulkan] on-demand register_host_memory failed (negative-cached)"
                    );
                }
                if final_bytes <= (4 << 20) {
                    note_failed_host_import_range(st, lo, final_bytes);
                } else {
                    note_failed_host_import(st, va);
                }
                ImportStatus::Failed
            }
        }
    }

    fn translate_bda_or_import_kind(
        st: &BridgeState,
        va: usize,
        len: usize,
        allow_watch: bool,
        prefer_vram: bool,
    ) -> Option<(vk::DeviceAddress, u8)> {
        if let Some(bda) = st.backend.translate_gpu_address(va, len) {
            return Some((bda, 0));
        }
        if let Some((bda, loc)) = lookup_mapped_shadow_bda_loc_pref(st, va, len, prefer_vram) {
            return Some((bda, loc));
        }
        let _ = ensure_host_range_imported_hint(st, va, len, allow_watch, prefer_vram);
        if let Some(bda) = st.backend.translate_gpu_address(va, len) {
            return Some((bda, 0));
        }
        lookup_mapped_shadow_bda_loc_pref(st, va, len, prefer_vram)
    }

    fn translate_bda_or_import_ex(
        st: &BridgeState,
        va: usize,
        len: usize,
        allow_watch: bool,
    ) -> Option<vk::DeviceAddress> {
        translate_bda_or_import_kind(st, va, len, allow_watch, false).map(|(bda, _)| bda)
    }

    fn translate_bda_or_import(st: &BridgeState, va: usize, len: usize) -> Option<vk::DeviceAddress> {
        translate_bda_or_import_ex(st, va, len, false)
    }

    fn root_va_req_len(va: u64) -> usize {
        crate::shadow::extent(va)
            .map(|(start, blen)| (start + blen).saturating_sub(va).clamp(16, 64 << 20) as usize)
            .unwrap_or(16)
    }

    /// Pre-materializes and imports all host memory ranges referenced by `lists` BEFORE
    /// acquiring `st.cmd_ring` or `st.regions`, guaranteeing zero AB-BA lock inversion with
    /// `watch`/`xmem` -> `title_memory_freeing` -> `on_host_memory_freeing`.
    /// Returns the set of VAs whose `VirtualQuery` proved them uncommitted/unmapped so
    /// `execute_batch_chunk` does not re-probe them.
    fn preimport_batch_host_ranges(st: &BridgeState, lists: &[VkCmdList]) -> HashSet<usize> {
        thread_local! {
            static PREIMP_SCRATCH: std::cell::RefCell<(
                HashSet<(usize, usize, bool)>,
                HashSet<(u64, bool)>,
            )> = std::cell::RefCell::new((
                HashSet::with_capacity(128),
                HashSet::with_capacity(128),
            ));
        }
        let ws_t0 = Instant::now();
        sync_mapped_shadows_from_watch(st);
        VK_PREIMP_SPLIT[0].fetch_add(ws_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        let drained_extents: Vec<(u64, u64)> = st
            .pending_structure_extents
            .lock()
            .ok()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();
        let mut fault_pages: Vec<u32> = Vec::new();
        drain_aux_fault_pages(st, &mut fault_pages);
        let mut rt_ranges: Vec<(u64, u64, bool)> = Vec::new();
        PREIMP_SCRATCH.with_borrow_mut(|(seen, seen_root)| {
            seen.clear();
            seen_root.clear();
            let mut unmapped_vas: HashSet<usize> = HashSet::new();
            let mut ensure_range =
                |va: usize, req: usize, is_write: bool, sync_cap: usize| -> ImportStatus {
                    if !seen.insert((va, req, is_write)) {
                        return ImportStatus::HostZeroCopy;
                    }
                    let status = ensure_host_range_imported_hint(st, va, req, true, is_write);
                    match status {
                        ImportStatus::HostZeroCopy => {}
                        ImportStatus::MappedWatched => {
                            if is_write {
                                mark_mapped_gpu_written_known(st, va, sync_cap);
                            }
                        }
                        ImportStatus::MappedUnwatched => {
                            if is_write {
                                mark_mapped_gpu_written_known(st, va, sync_cap);
                            } else {
                                refresh_mapped_shadow(st, va, sync_cap);
                            }
                        }
                        ImportStatus::Unmapped => {
                            unmapped_vas.insert(va);
                        }
                        ImportStatus::Failed => {}
                    }
                    status
                };
            if !drained_extents.is_empty() {
                let ext_t0 = Instant::now();
                for (start, len) in drained_extents {
                    let req = (len as usize).max(16);
                    // `structure_extent` is called on BOTH GPU-written BVH dest/scratch AND
                    // CPU-written TLAS `inputs.descs` (`bvh_builder.rs:1510`): keep `is_write = false`
                    // so CPU-written descriptor pages are never suppressed from `wsync` refresh.
                    let _ = ensure_range(start as usize, req, false, req);
                }
                VK_PREIMP_SPLIT[1]
                    .fetch_add(ext_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if !fault_pages.is_empty() {
                let flt_t0 = Instant::now();
                for pg in fault_pages {
                    let pg_va = (pg as u64) << 16;
                    // Mirror D3D12 `memory.rs::hold()`: faulted pages in plain title memory
                    // (outside named read-only shadow buffers) must be writable in `aux_memory_dir`
                    // so `XboxBvhBuilder` & `SLOT_MEMORY` stores are not silently dropped.
                    if crate::shadow::in_buffer(pg_va, 65_536).is_none() {
                        mark_mem_dir_writable(st, pg_va, 65_536);
                    }
                    let st_res = ensure_range(pg_va as usize, 65_536, false, 65_536);
                    if matches!(st_res, ImportStatus::Unmapped | ImportStatus::Failed) {
                        note_fault_page_failed(st, pg);
                    }
                }
                VK_PREIMP_SPLIT[2]
                    .fetch_add(flt_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            let mut tex_us = 0u64;
            let mut rt_us = 0u64;
            for list in lists {
                let arena = &list.arena;
                for cmd in &list.cmds {
                    match cmd {
                        VkCmd::CopyBuffer {
                            src_va,
                            dst_va,
                            size,
                        } => {
                            let len = (*size as usize).max(16);
                            let _ = ensure_range(*src_va as usize, len, false, len);
                            let _ = ensure_range(*dst_va as usize, len, true, len);
                        }
                        VkCmd::ClearTextureZeros { res_id } => {
                            if *res_id != 0 {
                                let need_promote = st
                                    .textures
                                    .read()
                                    .ok()
                                    .and_then(|t| t.get(res_id).map(|m| m.base_mip > 0))
                                    .unwrap_or(true);
                                if need_promote {
                                    let tt = Instant::now();
                                    let _ = materialize_texture_at(st, *res_id, true, 0, true);
                                    tex_us += tt.elapsed().as_micros() as u64;
                                }
                            }
                        }
                        VkCmd::CopyBufferToTexture {
                            src_va,
                            src_bytes,
                            dst_res,
                            ..
                        } => {
                            let len = (*src_bytes as usize).max(16);
                            let _ = ensure_range(*src_va as usize, len, false, len);
                            if *dst_res != 0 {
                                let need_promote = st
                                    .textures
                                    .read()
                                    .ok()
                                    .and_then(|t| t.get(dst_res).map(|m| m.base_mip > 0))
                                    .unwrap_or(true);
                                if need_promote {
                                    let tt = Instant::now();
                                    let _ = materialize_texture_at(st, *dst_res, true, 0, true);
                                    tex_us += tt.elapsed().as_micros() as u64;
                                }
                            }
                        }
                        VkCmd::CopyTextureRegion { dst_res, .. } => {
                            // Promote coarse-mip copy destinations (e.g. baked ped head/skin BC7
                            // textures that were first seen via an SRV hint) to full `base_mip=0`
                            // with `priority_rt=true` BEFORE taking `st.cmd_ring` lock so VRAM
                            // `non_rt` cap never refuses promotion and mip 0 copies never drop.
                            if *dst_res != 0 {
                                let need_promote = st
                                    .textures
                                    .read()
                                    .ok()
                                    .and_then(|t| t.get(dst_res).map(|m| m.base_mip > 0))
                                    .unwrap_or(true);
                                if need_promote {
                                    let tt = Instant::now();
                                    let _ = materialize_texture_at(st, *dst_res, true, 0, true);
                                    tex_us += tt.elapsed().as_micros() as u64;
                                }
                            }
                        }
                        VkCmd::CopyResource { dst_res, .. } => {
                            // Always promote CopyResource destinations to `base_mip=0` with
                            // `priority_rt=true` so concurrent `src_res` promotions or `non_rt`
                            // caps can never cause `src.base_mip < dst.base_mip` drops.
                            if *dst_res != 0 {
                                let need_promote = st
                                    .textures
                                    .read()
                                    .ok()
                                    .and_then(|t| t.get(dst_res).map(|m| m.base_mip > 0))
                                    .unwrap_or(true);
                                if need_promote {
                                    let tt = Instant::now();
                                    let _ = materialize_texture_at(st, *dst_res, true, 0, true);
                                    tex_us += tt.elapsed().as_micros() as u64;
                                }
                            }
                        }
                        VkCmd::Dispatch {
                            root_sources,
                            user_data,
                            ..
                        }
                        | VkCmd::DispatchIndirect {
                            root_sources,
                            user_data,
                            ..
                        } => {
                            let srcs = root_sources.slice(&arena.root_sources);
                            let uses_raw_mem = srcs
                                .iter()
                                .any(|s| matches!(s, VkRootSource::MemoryDirectory));
                            for &src in srcs {
                                match src {
                                    VkRootSource::GuestVa(va) => {
                                        if seen_root.insert((va, false)) {
                                            if uses_raw_mem
                                                && va >= (1u64 << 32)
                                                && crate::shadow::extent(va).is_none()
                                            {
                                                let ext_or_packed = crate::memory::packed_structure_len(va)
                                                    .or_else(|| crate::memory::structure_extent_from(va));
                                                let wlen = ext_or_packed
                                                    .unwrap_or(256 << 10)
                                                    .clamp(65_536, 64 << 20);
                                                mark_mem_dir_writable(st, va, wlen);
                                                let want = ext_or_packed
                                                    .map_or(65_536, |l| (l as usize).clamp(65_536, 64 << 20));
                                                let r = ensure_range(va as usize, want, false, 65_536);
                                                if want > 65_536
                                                    && matches!(r, ImportStatus::Unmapped | ImportStatus::Failed)
                                                {
                                                    let _ = ensure_range(va as usize, 65_536, false, 65_536);
                                                }
                                            } else {
                                                let req = root_va_req_len(va);
                                                let _ = ensure_range(va as usize, req, false, req.min(65_536));
                                            }
                                        }
                                    }
                                    VkRootSource::GuestUav(va) => {
                                        if seen_root.insert((va, true)) {
                                            if let Some((start, blen)) = crate::shadow::extent(va) {
                                                // Mirror D3D12 `memory.rs::opens()`: once a buffer is
                                                // given as a UAV, open its entire range for `SLOT_MEMORY` writes.
                                                mark_mem_dir_writable(st, start, blen);
                                                let req = (start + blen)
                                                    .saturating_sub(va)
                                                    .clamp(16, 64 << 20)
                                                    as usize;
                                                let _ = ensure_range(va as usize, req, true, req.min(1 << 20));
                                            } else {
                                                // Plain title memory UAV (BVH dest, scratch, rehydration):
                                                // mirror D3D12 `memory.rs::ready()` (`structure_extent_from`
                                                // or `packed_structure_len` or `BUILT = 4 MiB`).
                                                let ext_or_packed = crate::memory::structure_extent_from(va)
                                                    .or_else(|| crate::memory::packed_structure_len(va));
                                                let wlen = ext_or_packed
                                                    .unwrap_or(4 << 20)
                                                    .clamp(65_536, 64 << 20);
                                                mark_mem_dir_writable(st, va, wlen);
                                                let want = ext_or_packed
                                                    .map_or(65_536, |l| (l as usize).clamp(65_536, 64 << 20));
                                                let r = ensure_range(va as usize, want, true, want.min(1 << 20));
                                                if want > 65_536
                                                    && matches!(r, ImportStatus::Unmapped | ImportStatus::Failed)
                                                {
                                                    let _ = ensure_range(va as usize, 65_536, true, 65_536);
                                                }
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            if uses_raw_mem {
                                // Mirror D3D12 `memory.rs::constant_addresses()`: unlock non-buffer
                                // pages referenced via 64-bit or 256B-unit root constants.
                                let ud = user_data.slice(&arena.user_data);
                                for (i, &c) in ud.iter().enumerate() {
                                    if let Some(&high) = ud.get(i + 1)
                                        && (1..=0x1F).contains(&high)
                                        && c >= 0x1_0000
                                    {
                                        let addr = u64::from(c) | (u64::from(high) << 32);
                                        if crate::shadow::in_buffer(addr, 1).is_none() {
                                            mark_mem_dir_writable(st, addr, 65_536);
                                        }
                                    }
                                    if (0x0100_0000..0x2000_0000).contains(&c) {
                                        let addr = u64::from(c) << 8;
                                        if crate::shadow::in_buffer(addr, 1).is_none() {
                                            mark_mem_dir_writable(st, addr, 65_536);
                                        }
                                    }
                                }
                            }
                            if let VkCmd::DispatchIndirect { args_va, .. } = cmd {
                                let _ = ensure_range(*args_va as usize, 12, false, 12);
                            }
                        }
                        VkCmd::Draw(d) => {
                            for &src in d.root_sources.slice(&arena.root_sources) {
                                match src {
                                    VkRootSource::GuestVa(va) => {
                                        if seen_root.insert((va, false)) {
                                            let req = root_va_req_len(va);
                                            let _ = ensure_range(va as usize, req, false, req.min(65_536));
                                        }
                                    }
                                    VkRootSource::GuestUav(va) => {
                                        if seen_root.insert((va, true)) {
                                            let req = root_va_req_len(va);
                                            let _ = ensure_range(va as usize, req, true, req.min(1 << 20));
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            for &(_, va, sz, _) in d.vertex_vas.slice(&arena.vertex_vas) {
                                let req = sz.max(16) as usize;
                                let _ = ensure_range(va as usize, req, false, req);
                            }
                            if let Some((va, sz, _)) = d.index_va {
                                let req = sz.max(4) as usize;
                                let _ = ensure_range(va as usize, req, false, req);
                            }
                            match d.kind {
                                VkDrawKind::Indirect {
                                    args_va,
                                    stride,
                                    max_count,
                                    count_va,
                                }
                                | VkDrawKind::IndexedIndirect {
                                    args_va,
                                    stride,
                                    max_count,
                                    count_va,
                                }
                                | VkDrawKind::MeshIndirect {
                                    args_va,
                                    stride,
                                    max_count,
                                    count_va,
                                } => {
                                    let req = (stride as usize)
                                        .saturating_mul(max_count.max(1) as usize)
                                        .max(16);
                                    let _ = ensure_range(args_va as usize, req, false, req);
                                    if let Some(cva) = count_va {
                                        let _ = ensure_range(cva as usize, 4, false, 4);
                                    }
                                }
                                _ => {}
                            }
                        }
                        VkCmd::RtBatch(batch) => {
                            let rt_t0 = Instant::now();
                            rt_ranges.clear();
                            crate::vk_rt::collect_preimport_ranges_batch(batch, &mut rt_ranges);
                            for &(va, len, is_write) in &rt_ranges {
                                let req = (len as usize).max(16);
                                if !is_write && is_va_already_imported_clean(st, va as usize, req) {
                                    continue;
                                }
                                let _ = ensure_range(va as usize, req, is_write, req);
                            }
                            rt_us += rt_t0.elapsed().as_micros() as u64;
                        }
                        VkCmd::RtLeaves(cmd) => {
                            let rt_t0 = Instant::now();
                            rt_ranges.clear();
                            crate::vk_rt::collect_preimport_ranges_leaves(cmd, &mut rt_ranges);
                            for &(va, len, is_write) in &rt_ranges {
                                let req = (len as usize).max(16);
                                let _ = ensure_range(va as usize, req, is_write, req);
                            }
                            rt_us += rt_t0.elapsed().as_micros() as u64;
                        }
                        _ => {}
                    }
                }
            }
            if rt_us != 0 {
                VK_PREIMP_SPLIT[3].fetch_add(rt_us, Ordering::Relaxed);
            }
            if tex_us != 0 {
                VK_PREIMP_SPLIT[4].fetch_add(tex_us, Ordering::Relaxed);
            }
            unmapped_vas
        })
    }

    fn translate_buffer_or_import(
        st: &BridgeState,
        va: usize,
        len: usize,
    ) -> Option<(vk::Buffer, u64)> {
        if let Some(b) = st
            .backend
            .host_memory
            .translate_buffer(va, len)
            .or_else(|| lookup_mapped_shadow_buf(st, va, len))
        {
            return Some(b);
        }
        ensure_host_range_imported(st, va, len);
        st.backend
            .host_memory
            .translate_buffer(va, len)
            .or_else(|| lookup_mapped_shadow_buf(st, va, len))
    }

    /// Safely stages a transient/MEM_MAPPED vertex or index buffer into our persistently
    /// mapped `HOST_VISIBLE | HOST_COHERENT` ring buffer (zero `VK_EXT_external_memory_host`
    /// unmap hazard even for short-lived `MEM_MAPPED` UI vertex ring buffers).
    /// If a single frame ever exceeds its 32 MiB half, allocates a timeline-fenced overflow
    /// chunk instead of wrapping over live draws in the same frame.
    #[allow(clippy::too_many_arguments)]
    fn stage_transient_buffer(
        dev: &Arc<victory_vulkan::VulkanDevice>,
        vb_staging: Option<&StagingBuffer>,
        vb_cursor: &mut usize,
        vb_half: usize,
        vb_overflow_active: &mut Option<(Arc<MappedBdaBuffer>, usize)>,
        batch_vb_overflow: &mut Vec<Arc<MappedBdaBuffer>>,
        va: usize,
        len: usize,
    ) -> Option<(vk::Buffer, u64)> {
        let sb = vb_staging?;
        let half_cap = sb.capacity / 2;
        if va < 0x10000 || len == 0 || len > (64 << 20) {
            return None;
        }
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
            PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
        };
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let queried = unsafe {
            VirtualQuery(
                va as *const c_void,
                &mut info,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        const READABLE: u32 =
            PAGE_READONLY | PAGE_READWRITE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE;
        if queried == 0
            || info.State != MEM_COMMIT
            || (info.Protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0
            || (info.Protect & READABLE) == 0
        {
            return None;
        }
        let reg_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if va.saturating_add(len) > reg_end {
            return None;
        }
        let copy_src = |dst: *mut u8| -> bool {
            // SAFETY: `VirtualQuery` just confirmed `[va, va + len)` is committed readable memory;
            // `dst` is persistently mapped coherent memory with capacity >= `len`.
            unsafe {
                if crate::safecopy::on() {
                    crate::safecopy::copy(dst, va as *const u8, len)
                } else {
                    std::ptr::copy_nonoverlapping(va as *const u8, dst, len);
                    true
                }
            }
        };
        let half_base = (vb_half & 1) * half_cap;
        let half_end = half_base + half_cap;
        let cur = (*vb_cursor).clamp(half_base, half_end);
        let aligned = cur.next_multiple_of(16);
        if aligned.saturating_add(len) <= half_end {
            if !copy_src(unsafe { sb.mapped.add(aligned) }) {
                return None;
            }
            *vb_cursor = aligned + len;
            return Some((sb.buffer, aligned as u64));
        }
        static VB_OVF_WARN: AtomicU64 = AtomicU64::new(0);
        if VB_OVF_WARN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                vb_half,
                used = cur.saturating_sub(half_base),
                half_cap,
                len,
                "[victory-vulkan] vb_staging half exhausted; allocating timeline-fenced overflow chunk"
            );
        }
        if let Some((chunk, ovf_cur)) = vb_overflow_active.as_mut() {
            let ovf_off = ovf_cur.next_multiple_of(16);
            if ovf_off.saturating_add(len) <= chunk.capacity {
                if !copy_src(unsafe { chunk.mapped.add(ovf_off) }) {
                    return None;
                }
                *ovf_cur = ovf_off + len;
                if !batch_vb_overflow.iter().any(|c| c.buffer == chunk.buffer) {
                    batch_vb_overflow.push(Arc::clone(chunk));
                }
                return Some((chunk.buffer, ovf_off as u64));
            }
        }
        let cap = len.next_multiple_of(4096).max(8 << 20);
        let chunk = Arc::new(create_mapped_bda_buffer(dev.clone(), cap)?);
        if !copy_src(chunk.mapped) {
            return None;
        }
        let buf = chunk.buffer;
        batch_vb_overflow.push(Arc::clone(&chunk));
        *vb_overflow_active = Some((chunk, len));
        Some((buf, 0))
    }

    fn vk_format_byte_size(fmt: vk::Format) -> u32 {
        match fmt {
            vk::Format::R8_UNORM | vk::Format::R8_SNORM | vk::Format::R8_UINT | vk::Format::R8_SINT => 1,
            vk::Format::R8G8_UNORM
            | vk::Format::R8G8_SNORM
            | vk::Format::R8G8_UINT
            | vk::Format::R8G8_SINT
            | vk::Format::R16_UNORM
            | vk::Format::R16_SNORM
            | vk::Format::R16_UINT
            | vk::Format::R16_SINT
            | vk::Format::R16_SFLOAT => 2,
            vk::Format::R16G16B16A16_UNORM
            | vk::Format::R16G16B16A16_SNORM
            | vk::Format::R16G16B16A16_UINT
            | vk::Format::R16G16B16A16_SINT
            | vk::Format::R16G16B16A16_SFLOAT
            | vk::Format::R32G32_UINT
            | vk::Format::R32G32_SINT
            | vk::Format::R32G32_SFLOAT => 8,
            vk::Format::R32G32B32_UINT
            | vk::Format::R32G32B32_SINT
            | vk::Format::R32G32B32_SFLOAT => 12,
            vk::Format::R32G32B32A32_UINT
            | vk::Format::R32G32B32A32_SINT
            | vk::Format::R32G32B32A32_SFLOAT => 16,
            _ => 4,
        }
    }

    fn format_block_dim(fmt: vk::Format) -> (u32, u32) {
        match fmt {
            vk::Format::BC1_RGB_UNORM_BLOCK
            | vk::Format::BC1_RGB_SRGB_BLOCK
            | vk::Format::BC1_RGBA_UNORM_BLOCK
            | vk::Format::BC1_RGBA_SRGB_BLOCK
            | vk::Format::BC4_UNORM_BLOCK
            | vk::Format::BC4_SNORM_BLOCK => (4, 8),
            vk::Format::BC2_UNORM_BLOCK
            | vk::Format::BC2_SRGB_BLOCK
            | vk::Format::BC3_UNORM_BLOCK
            | vk::Format::BC3_SRGB_BLOCK
            | vk::Format::BC5_UNORM_BLOCK
            | vk::Format::BC5_SNORM_BLOCK
            | vk::Format::BC6H_UFLOAT_BLOCK
            | vk::Format::BC6H_SFLOAT_BLOCK
            | vk::Format::BC7_UNORM_BLOCK
            | vk::Format::BC7_SRGB_BLOCK => (4, 16),
            vk::Format::R8_UNORM | vk::Format::R8_UINT | vk::Format::R8_SNORM | vk::Format::R8_SINT => {
                (1, 1)
            }
            vk::Format::R8G8_UNORM
            | vk::Format::R8G8_SNORM
            | vk::Format::R8G8_UINT
            | vk::Format::R8G8_SINT
            | vk::Format::R16_SFLOAT
            | vk::Format::R16_UNORM
            | vk::Format::R16_SNORM
            | vk::Format::R16_UINT
            | vk::Format::R16_SINT
            | vk::Format::B5G6R5_UNORM_PACK16
            | vk::Format::B5G5R5A1_UNORM_PACK16 => (1, 2),
            vk::Format::R16G16B16A16_SFLOAT
            | vk::Format::R16G16B16A16_UNORM
            | vk::Format::R16G16B16A16_SNORM
            | vk::Format::R16G16B16A16_UINT
            | vk::Format::R16G16B16A16_SINT
            | vk::Format::R32G32_SFLOAT
            | vk::Format::R32G32_UINT
            | vk::Format::R32G32_SINT => (1, 8),
            vk::Format::R32G32B32_SFLOAT
            | vk::Format::R32G32B32_UINT
            | vk::Format::R32G32B32_SINT => (1, 12),
            vk::Format::R32G32B32A32_SFLOAT
            | vk::Format::R32G32B32A32_UINT
            | vk::Format::R32G32B32A32_SINT => (1, 16),
            _ => (1, 4),
        }
    }

    fn row_texel_stride(fmt: vk::Format, row_pitch: u32) -> Option<u32> {
        let (block, bpe) = format_block_dim(fmt);
        (row_pitch / bpe).checked_mul(block)
    }

    fn record_pending_promotes(
        st: &BridgeState,
        rec: &mut CommandRecorder<'_>,
        layouts: &mut HashMap<usize, vk::ImageLayout>,
        mem_bars: &mut Vec<vk::MemoryBarrier2<'static>>,
        img_bars: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
        pending: &mut Vec<PendingPromoteCopy>,
        uploaded_texs: &mut Vec<Arc<VulkanTexture>>,
    ) -> bool {
        if pending.is_empty() {
            return false;
        }
        for p in pending.iter() {
            let src_sub = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(0)
                .level_count(p.src_tex.mip_levels.max(1))
                .base_array_layer(0)
                .layer_count(p.src_tex.array_layers.max(1));
            img_bars.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(
                        vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ,
                    )
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .old_layout(p.src_layout)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .image(p.src_tex.image)
                    .subresource_range(src_sub),
            );
            let dst_old = layouts
                .get(&p.res_id)
                .copied()
                .unwrap_or(vk::ImageLayout::UNDEFINED);
            let dst_sub = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(0)
                .level_count(p.dst_tex.mip_levels.max(1))
                .base_array_layer(0)
                .layer_count(p.dst_tex.array_layers.max(1));
            img_bars.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(dst_old)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .image(p.dst_tex.image)
                    .subresource_range(dst_sub),
            );
            layouts.insert(p.res_id, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        }
        flush_barriers(rec, mem_bars, img_bars, st);
        let mut regions: Vec<vk::ImageCopy> = Vec::with_capacity(16);
        for p in pending.iter() {
            regions.clear();
            let layers = p.src_tex.array_layers.min(p.dst_tex.array_layers).max(1);
            for m in p.start_full_mip.max(p.old_base)..p.full_mips {
                let src_mip = m - p.old_base;
                let dst_mip = m - p.new_base;
                if src_mip >= p.src_tex.mip_levels || dst_mip >= p.dst_tex.mip_levels {
                    break;
                }
                let sw = (p.src_tex.width >> src_mip).max(1);
                let sh = (p.src_tex.height >> src_mip).max(1);
                let dw = (p.dst_tex.width >> dst_mip).max(1);
                let dh = (p.dst_tex.height >> dst_mip).max(1);
                if sw != dw || sh != dh {
                    continue;
                }
                regions.push(
                    vk::ImageCopy::default()
                        .src_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .mip_level(src_mip)
                                .base_array_layer(0)
                                .layer_count(layers),
                        )
                        .dst_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .mip_level(dst_mip)
                                .base_array_layer(0)
                                .layer_count(layers),
                        )
                        .extent(vk::Extent3D {
                            width: sw,
                            height: sh,
                            depth: 1,
                        }),
                );
            }
            if !regions.is_empty() {
                rec.copy_image(
                    p.src_tex.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    p.dst_tex.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &regions,
                );
            }
        }
        for p in pending.drain(..) {
            let src_sub = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(0)
                .level_count(p.src_tex.mip_levels.max(1))
                .base_array_layer(0)
                .layer_count(p.src_tex.array_layers.max(1));
            img_bars.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(p.src_tex.image)
                    .subresource_range(src_sub),
            );
            let dst_sub = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(0)
                .level_count(p.dst_tex.mip_levels.max(1))
                .base_array_layer(0)
                .layer_count(p.dst_tex.array_layers.max(1));
            img_bars.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(
                        vk::AccessFlags2::SHADER_READ
                            | vk::AccessFlags2::TRANSFER_READ
                            | vk::AccessFlags2::TRANSFER_WRITE,
                    )
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(p.dst_tex.image)
                    .subresource_range(dst_sub),
            );
            layouts.insert(p.res_id, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            uploaded_texs.push(p.src_tex);
            uploaded_texs.push(p.dst_tex);
        }
        flush_barriers(rec, mem_bars, img_bars, st);
        true
    }

    fn create_tex_staging_chunk(
        dev: Arc<victory_vulkan::VulkanDevice>,
        capacity: usize,
        pool_counter: Option<Arc<AtomicUsize>>,
    ) -> Option<TexStagingChunk> {
        let buf_info = vk::BufferCreateInfo::default()
            .size(capacity as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { dev.device.create_buffer(&buf_info, None) }.ok()?;
        let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
        let mem_type = dev.find_host_visible_coherent_memory_type(req.memory_type_bits)?;
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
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
                .map_memory(memory, 0, capacity as u64, vk::MemoryMapFlags::empty())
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
        Some(TexStagingChunk {
            dev,
            buffer,
            memory,
            mapped,
            capacity,
            pool_counter,
        })
    }

    fn recycle_tex_staging_locked(pool: &mut TexStagingPool, done_seq: u64) {
        if pool.in_flight.is_empty() {
            return;
        }
        let mut idx = 0usize;
        while idx < pool.in_flight.len() {
            if pool.in_flight[idx].0 <= done_seq {
                let (_, chunk) = pool.in_flight.swap_remove(idx);
                if Arc::strong_count(&chunk) == 1
                    && chunk.capacity == TEX_STAGE_CHUNK
                    && pool.free.len() < TEX_STAGE_MAX_CHUNKS
                {
                    pool.free.push(chunk);
                }
            } else {
                idx += 1;
            }
        }
    }

    fn recycle_tex_staging(st: &BridgeState, done_seq: u64) {
        if let Ok(mut pool) = st.tex_staging.lock() {
            recycle_tex_staging_locked(&mut pool, done_seq);
        }
    }

    fn track_in_flight_tex_staging(
        st: &BridgeState,
        submit_seq: u64,
        used_chunks: Vec<Arc<TexStagingChunk>>,
        done_seq: u64,
    ) {
        if let Ok(mut pool) = st.tex_staging.lock() {
            recycle_tex_staging_locked(&mut pool, done_seq);
            for chunk in used_chunks {
                if submit_seq <= done_seq {
                    if Arc::strong_count(&chunk) == 1
                        && chunk.capacity == TEX_STAGE_CHUNK
                        && pool.free.len() < TEX_STAGE_MAX_CHUNKS
                    {
                        pool.free.push(chunk);
                    }
                } else {
                    pool.in_flight.push((submit_seq, chunk));
                }
            }
        }
    }

    fn drain_pending_tex_uploads(st: &BridgeState) -> Vec<PendingTexUpload> {
        if !st.tex_uploads_pending.load(Ordering::Acquire) {
            return Vec::new();
        }
        let Ok(mut pool) = st.tex_staging.lock() else {
            return Vec::new();
        };
        st.tex_uploads_pending.store(false, Ordering::Release);
        st.sync_tex_uploads_pending.store(false, Ordering::Release);
        if pool.pending_uploads.is_empty() {
            return Vec::new();
        }
        std::mem::take(&mut pool.pending_uploads)
    }

    fn alloc_tex_staging_slice(
        st: &BridgeState,
        total_bytes: usize,
    ) -> Option<(Arc<TexStagingChunk>, usize)> {
        if total_bytes > TEX_STAGE_MAX_SINGLE {
            return None;
        }
        if total_bytes > TEX_STAGE_CHUNK {
            let cap = total_bytes.next_multiple_of(4096);
            let chunk = create_tex_staging_chunk(st.backend.device.clone(), cap, None)?;
            return Some((Arc::new(chunk), 0));
        }
        for _ in 0..256 {
            if VK_DEVICE_LOST.load(Ordering::Acquire) {
                return None;
            }
            let done = st.completions.as_ref().map_or(0, |h| h.semaphore_value());
            let mut should_alloc: Option<Arc<AtomicUsize>> = None;
            let mut oldest_seq: Option<u64> = None;
            let mut has_pending = false;
            {
                let mut pool_guard = st.tex_staging.lock().ok()?;
                let pool = &mut *pool_guard;
                recycle_tex_staging_locked(pool, done);
                if let Some(active) = pool.active.as_ref() {
                    let aligned = pool.cursor.next_multiple_of(512);
                    if aligned.saturating_add(total_bytes) <= active.capacity {
                        let out = Arc::clone(active);
                        pool.cursor = aligned + total_bytes;
                        return Some((out, aligned));
                    }
                    if Arc::strong_count(active) == 1 && total_bytes <= active.capacity {
                        let out = Arc::clone(active);
                        pool.cursor = total_bytes;
                        return Some((out, 0));
                    }
                }
                if let Some(chunk) = pool.free.pop() {
                    if let Some(old) = pool.active.replace(Arc::clone(&chunk))
                        && Arc::strong_count(&old) == 1
                        && old.capacity == TEX_STAGE_CHUNK
                        && pool.free.len() < TEX_STAGE_MAX_CHUNKS
                    {
                        pool.free.push(old);
                    }
                    pool.cursor = total_bytes;
                    return Some((chunk, 0));
                }
                if pool.allocated_chunks.load(Ordering::Acquire) < TEX_STAGE_MAX_CHUNKS {
                    pool.allocated_chunks.fetch_add(1, Ordering::AcqRel);
                    should_alloc = Some(Arc::clone(&pool.allocated_chunks));
                } else {
                    oldest_seq = pool.in_flight.iter().map(|(s, _)| *s).min();
                    has_pending = !pool.pending_uploads.is_empty();
                }
            }
            if let Some(counter) = should_alloc {
                match create_tex_staging_chunk(
                    st.backend.device.clone(),
                    TEX_STAGE_CHUNK,
                    Some(Arc::clone(&counter)),
                ) {
                    Some(raw_chunk) => {
                        let chunk = Arc::new(raw_chunk);
                        let mut pool_guard = st.tex_staging.lock().ok()?;
                        let pool = &mut *pool_guard;
                        if let Some(active) = pool.active.as_ref() {
                            let aligned = pool.cursor.next_multiple_of(512);
                            if aligned.saturating_add(total_bytes) <= active.capacity {
                                let out = Arc::clone(active);
                                pool.cursor = aligned + total_bytes;
                                if pool.free.len() < TEX_STAGE_MAX_CHUNKS {
                                    pool.free.push(chunk);
                                }
                                return Some((out, aligned));
                            }
                        }
                        if let Some(old) = pool.active.replace(Arc::clone(&chunk))
                            && Arc::strong_count(&old) == 1
                            && old.capacity == TEX_STAGE_CHUNK
                            && pool.free.len() < TEX_STAGE_MAX_CHUNKS
                        {
                            pool.free.push(old);
                        }
                        pool.cursor = total_bytes;
                        return Some((chunk, 0));
                    }
                    None => {
                        counter.fetch_sub(1, Ordering::AcqRel);
                        return None;
                    }
                }
            }
            // At chunk cap: flush pending uploads non-blockingly and wait ONLY on the
            // oldest in-flight chunk's timeline `seq` outside `cmd_ring` and `tex_staging`.
            let wait_seq = if oldest_seq.is_none() && has_pending {
                flush_pending_uploads_async()
            } else {
                if has_pending {
                    let _ = flush_pending_uploads_async();
                }
                oldest_seq
            };
            if let Some(seq) = wait_seq
                && let Some(hub) = &st.completions
            {
                let wt0 = Instant::now();
                hub.wait_semaphore(seq);
                let us = wt0.elapsed().as_micros() as u64;
                st.vk_wait_us.fetch_add(us, Ordering::Relaxed);
                st.vk_wait_upload_us.fetch_add(us, Ordering::Relaxed);
            } else {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        None
    }

    fn record_pending_uploads(
        st: &BridgeState,
        rec: &mut CommandRecorder<'_>,
        layouts: &mut HashMap<usize, vk::ImageLayout>,
        mem_bars: &mut Vec<vk::MemoryBarrier2<'static>>,
        img_bars: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
        pending: &mut Vec<PendingTexUpload>,
        uploaded_texs: &mut Vec<Arc<VulkanTexture>>,
        used_chunks: &mut Vec<Arc<TexStagingChunk>>,
    ) -> bool {
        if pending.is_empty() {
            return false;
        }
        for u in pending.iter() {
            queue_tex_transition(
                rec,
                layouts,
                mem_bars,
                img_bars,
                u.res_id,
                &u.tex,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                st,
            );
        }
        flush_barriers(rec, mem_bars, img_bars, st);
        for u in pending.iter() {
            let region = vk::BufferImageCopy::default()
                .buffer_offset(u.buffer_offset)
                .buffer_row_length(u.row_texels)
                .buffer_image_height(u.img_height)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(u.mip_level)
                        .base_array_layer(u.array_layer)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: u.copy_w,
                    height: u.copy_h,
                    depth: u.copy_d,
                });
            rec.copy_buffer_to_image(
                u.chunk.buffer,
                u.tex.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        for u in pending.drain(..) {
            queue_tex_transition(
                rec,
                layouts,
                mem_bars,
                img_bars,
                u.res_id,
                &u.tex,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                st,
            );
            if !used_chunks.iter().any(|c| c.buffer == u.chunk.buffer) {
                used_chunks.push(u.chunk);
            }
            uploaded_texs.push(u.tex);
            st.tex_uploads_ok.fetch_add(1, Ordering::Relaxed);
        }
        flush_barriers(rec, mem_bars, img_bars, st);
        true
    }

    /// Non-blockingly flushes any pending texture promotions and staged texture uploads
    /// onto the GPU graphics queue, returning `Some(upload_seq)` when GPU upload work is
    /// still in flight (either newly submitted here or already drained by a concurrent
    /// batch submission) so callers (e.g. `texture::ahead`) can defer descriptor flips
    /// strictly until `upload_seq` completes without stalling `cmd_ring`.
    pub(crate) fn flush_pending_uploads_async() -> Option<u64> {
        let st = get()?;
        if VK_DEVICE_LOST.load(Ordering::Acquire) {
            return None;
        }
        let Ok(mut guard) = st.cmd_ring.lock() else {
            return None;
        };
        let rs = guard.as_mut()?;
        let mut pending = drain_pending_tex_uploads(st);
        let has_promotes = !rs.pending_promotes.is_empty();
        if !has_promotes && pending.is_empty() {
            let last = st.last_tex_upload_seq.load(Ordering::Acquire);
            let done = rs.ring.completed_value().unwrap_or(0);
            if last > done {
                return Some(last);
            }
            return None;
        }
        st.tex_promotes_pending.store(false, Ordering::Release);
        st.vk_upload_flushes.fetch_add(1, Ordering::Relaxed);
        let mut uploaded_texs = Vec::with_capacity(rs.pending_promotes.len() * 2 + pending.len());
        let mut used_chunks: Vec<Arc<TexStagingChunk>> = Vec::with_capacity(4);
        let mut rec = match rs.ring.begin() {
            Ok(r) => r,
            Err(e) => {
                let es = format!("{e:#}");
                mark_device_lost(st, &es);
                if let Some(bc) = rs.breadcrumbs.as_mut() {
                    bc.dump_on_hang(st, "async upload CommandRing::begin");
                }
                static ERR: AtomicU64 = AtomicU64::new(0);
                if ERR.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::warn!(error = %es, "[victory-vulkan] CommandRing::begin failed");
                }
                rs.pending_promotes.clear();
                return None;
            }
        };
        let layouts = &mut rs.tex_layouts;
        rs.mem_bars.clear();
        rs.img_bars.clear();
        record_pending_promotes(
            st,
            &mut rec,
            layouts,
            &mut rs.mem_bars,
            &mut rs.img_bars,
            &mut rs.pending_promotes,
            &mut uploaded_texs,
        );
        record_pending_uploads(
            st,
            &mut rec,
            layouts,
            &mut rs.mem_bars,
            &mut rs.img_bars,
            &mut pending,
            &mut uploaded_texs,
            &mut used_chunks,
        );
        let sub_t0 = Instant::now();
        let sparse_wait = st
            .sparse_pool
            .as_ref()
            .and_then(|p| p.flush_pending_binds().ok().flatten());
        let submit_res = if let Some((sem, val)) = sparse_wait {
            rec.submit_waiting_timeline(sem, val)
        } else {
            rec.submit()
        };
        match submit_res {
            Ok(seq) => {
                st.vk_submit_us
                    .fetch_add(sub_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                st.last_submit_seq.store(seq, Ordering::Release);
                st.last_tex_upload_seq.fetch_max(seq, Ordering::Release);
                st.cmd_submits_ok.fetch_add(1, Ordering::Relaxed);
                let done = rs.ring.completed_value().unwrap_or(0);
                rs.in_flight_upload_texs.retain(|(s, _)| *s > done);
                if !uploaded_texs.is_empty() {
                    rs.in_flight_upload_texs
                        .extend(uploaded_texs.into_iter().map(|t| (seq, t)));
                }
                track_in_flight_tex_staging(st, seq, used_chunks, done);
                Some(seq)
            }
            Err(e) => {
                let es = format!("{e:#}");
                mark_device_lost(st, &es);
                static UP_ERR: AtomicU64 = AtomicU64::new(0);
                if UP_ERR.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::warn!(
                        error = %es,
                        "[victory-vulkan] async texture upload submit failed"
                    );
                }
                None
            }
        }
    }

    /// Runs `cb` on `CompletionHub` strictly after timeline `seq` completes on the GPU
    /// (or immediately if `seq` has already completed or Vulkan is inactive).
    pub(crate) fn defer_on_upload(seq: u64, cb: Box<dyn FnOnce() + Send>) {
        if seq == 0 {
            cb();
            return;
        }
        let Some(st) = get() else {
            cb();
            return;
        };
        let Some(hub) = &st.completions else {
            cb();
            return;
        };
        if hub.semaphore_value() >= seq {
            cb();
            return;
        }
        let mut qst = hub.state.lock().unwrap_or_else(|e| e.into_inner());
        if hub.semaphore_value() >= seq {
            drop(qst);
            cb();
            return;
        }
        let pos = qst
            .queue
            .iter()
            .rposition(|c| c.seq <= seq)
            .map_or(0, |i| i + 1);
        qst.queue.insert(
            pos,
            PendingVkCompletion {
                seq,
                action: VkCompletionAction::Callback(cb),
            },
        );
        hub.wake.notify_one();
    }

    /// Copies already-detiled linear texels for any mip/layer/3D-depth into a `VulkanTexture`
    /// in `Mode::Vulkan` using a 64 MiB asynchronous staging ring (batched onto the next
    /// command buffer submission with zero per-upload GPU stalls).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_texture_uploaded(
        res_id: usize,
        src_data: *const u8,
        offset: u64,
        mip_level: u32,
        array_layer: u32,
        width: u32,
        height: u32,
        depth: u32,
        row_pitch: u32,
        rows: u32,
        src_max_bytes: u64,
    ) -> bool {
        if src_data.is_null() {
            return true;
        }
        on_texture_uploaded_with(
            res_id,
            mip_level,
            array_layer,
            width,
            height,
            depth,
            row_pitch,
            rows,
            |dst, total_bytes| {
                let copy_bytes = total_bytes.min(src_max_bytes as usize);
                // SAFETY: `src_data + offset` holds at least `copy_bytes` linear texel bytes;
                // `dst` is persistently mapped `HOST_COHERENT` staging memory of size >= `total_bytes`.
                unsafe {
                    if copy_bytes > 0 {
                        std::ptr::copy_nonoverlapping(src_data.add(offset as usize), dst, copy_bytes);
                    }
                    if copy_bytes < total_bytes {
                        std::ptr::write_bytes(dst.add(copy_bytes), 0, total_bytes - copy_bytes);
                    }
                }
            },
        )
    }

    /// Streams linear texels straight into Vulkan's async staging ring via `fill(dst, total_bytes)`
    /// without touching D3D12's uncached Write-Combined upload heap.
    /// Returns `false` if Vulkan could not materialize or stage the upload (so callers keep
    /// the texture pending for retry instead of permanently marking it uploaded).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_texture_uploaded_with(
        res_id: usize,
        mip_level: u32,
        array_layer: u32,
        width: u32,
        height: u32,
        depth: u32,
        row_pitch: u32,
        rows: u32,
        fill: impl FnOnce(*mut u8, usize),
    ) -> bool {
        let Some(st) = get() else {
            return true;
        };
        if mode() != Mode::Vulkan || width == 0 || height == 0 || rows == 0 {
            return true;
        }
        if VK_DEVICE_LOST.load(Ordering::Acquire) {
            return false;
        }
        let up_t0 = Instant::now();
        let Some(th) = materialize_texture_at(st, res_id, false, mip_level, true) else {
            return false;
        };
        if mip_level < th.base_mip {
            // Promotion to a finer base mip was refused at the VRAM cap; keep the
            // existing coarse mip intact without failing or blacking out the texture.
            return true;
        }
        let local_mip = mip_level - th.base_mip;
        let tex = th.tex.clone();
        if tex.format == vk::Format::R8_UNORM && width >= 512 {
            if let Some(diag) = &st.diag
                && width >= 1024
                && diag.active_flag.load(Ordering::Relaxed)
            {
                diag.note_frame_target(res_id, format!("R8_UP:{width}x{height}"));
            }
            static R8_PLANE_UP: AtomicU64 = AtomicU64::new(0);
            if R8_PLANE_UP.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::info!(
                    res_id = format_args!("{res_id:#x}"),
                    width,
                    height,
                    row_pitch,
                    rows,
                    is_a8_unorm = th.is_a8_unorm,
                    "[victory-vulkan] R8/A8 plane upload"
                );
            }
        }
        if is_depth_format(tex.format)
            || local_mip >= tex.mip_levels
            || array_layer >= tex.array_layers
        {
            return true;
        }
        let mip_w = (tex.width >> local_mip).max(1);
        let mip_h = (tex.height >> local_mip).max(1);
        let mip_d = (tex.depth >> local_mip).max(1);
        let copy_w = width.min(mip_w);
        let copy_h = height.min(mip_h);
        let copy_d = depth.max(1).min(mip_d);
        if copy_w == 0 || copy_h == 0 || copy_d == 0 {
            return true;
        }
        let Some(row_texels) = row_texel_stride(tex.format, row_pitch) else {
            return true;
        };
        if row_texels < copy_w {
            return true;
        }
        let (block, _) = format_block_dim(tex.format);
        let total_bytes = (row_pitch as usize)
            .saturating_mul(rows as usize)
            .saturating_mul(copy_d as usize);
        if total_bytes == 0 {
            return true;
        }
        let Some((chunk, aligned)) = alloc_tex_staging_slice(st, total_bytes) else {
            if total_bytes > TEX_STAGE_MAX_SINGLE {
                static OVERSIZE: AtomicU64 = AtomicU64::new(0);
                if OVERSIZE.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::warn!(
                        res_id = format_args!("{res_id:#x}"),
                        total_bytes,
                        cap = TEX_STAGE_MAX_SINGLE,
                        width,
                        height,
                        depth,
                        "[victory-vulkan] texture upload exceeded staging buffer capacity"
                    );
                }
            }
            return false;
        };
        // SAFETY: `chunk.mapped + aligned` is persistently mapped `HOST_COHERENT` staging memory
        // exclusively owned by this bump slice with at least `total_bytes` capacity.
        // Neither `cmd_ring` nor `tex_staging` is held during CPU detile/memcpy.
        fill(unsafe { chunk.mapped.add(aligned) }, total_bytes);
        let img_height = if copy_d > 1 {
            rows.saturating_mul(block)
        } else {
            0
        };
        let mut cur_th = th;
        let mut cur_local_mip = local_mip;
        for _ in 0..4 {
            if cur_th.evicted.load(Ordering::Acquire) {
                let refreshed = st
                    .textures
                    .read()
                    .ok()
                    .and_then(|t| t.get(&res_id).map(TexHandle::from_mirrored));
                let Some(next_th) = refreshed else {
                    return true;
                };
                if mip_level < next_th.base_mip
                    || (mip_level - next_th.base_mip) >= next_th.tex.mip_levels
                {
                    return true;
                }
                cur_local_mip = mip_level - next_th.base_mip;
                cur_th = next_th;
            }
            let Ok(mut pool) = st.tex_staging.lock() else {
                return false;
            };
            if cur_th.evicted.load(Ordering::Acquire) {
                drop(pool);
                continue;
            }
            pool.pending_uploads.push(PendingTexUpload {
                res_id,
                tex: cur_th.tex.clone(),
                chunk,
                buffer_offset: aligned as u64,
                full_mip: mip_level,
                row_texels,
                img_height,
                mip_level: cur_local_mip,
                array_layer,
                copy_w,
                copy_h,
                copy_d,
            });
            st.tex_uploads_pending.store(true, Ordering::Release);
            if !AHEAD_WORKER_THREAD.with(|c| c.get()) {
                st.sync_tex_uploads_pending.store(true, Ordering::Release);
            }
            drop(pool);
            cur_th
                .last_used_frame
                .store(st.vk_presents_ok.load(Ordering::Relaxed), Ordering::Relaxed);
            if cur_th.is_srv_clamped_tex() {
                let prev = cur_th.min_uploaded_mip.fetch_min(mip_level, Ordering::AcqRel);
                if mip_level < prev && (prev != u32::MAX || mip_level > 0) {
                    refresh_tex_srv_slots(st, res_id, &cur_th);
                }
            }
            st.vk_upload_us
                .fetch_add(up_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            return true;
        }
        false
    }

    static VK_PREP_SPLIT: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    // Breakdown of `preimport_batch_host_ranges`: [ws, ext, flt, rt, tex, err] (µs).
    static VK_PREIMP_SPLIT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

    fn is_failed_host_import(st: &BridgeState, va: usize) -> bool {
        let pg = va >> 16;
        st.failed_host_imports
            .read()
            .is_ok_and(|g| g.contains(&pg))
    }

    fn note_failed_host_import(st: &BridgeState, va: usize) {
        let pg = va >> 16;
        if let Ok(mut g) = st.failed_host_imports.write()
            && g.len() < 65_536
        {
            g.insert(pg);
        }
    }

    fn note_failed_host_import_range(st: &BridgeState, lo: usize, bytes: usize) {
        let first = lo >> 16;
        let last = lo.saturating_add(bytes).div_ceil(65_536);
        let span = last.saturating_sub(first).min(4096);
        if let Ok(mut g) = st.failed_host_imports.write() {
            for pg in first..first.saturating_add(span) {
                if g.len() >= 65_536 {
                    break;
                }
                g.insert(pg);
            }
        }
    }

    fn is_va_already_imported_clean(st: &BridgeState, va: usize, len: usize) -> bool {
        if st.backend.translate_gpu_address(va, len).is_some() {
            return true;
        }
        let Some(end) = va.checked_add(len) else {
            return false;
        };
        if let Ok(smap) = st.mapped_shadows.read()
            && let Some((&base, e)) = smap.range(..=va).next_back()
            && end <= base.saturating_add(e.cap)
            && !ranges_overlap(&e.dirty_ranges, va, end)
            && e.asking > 0
            && e.asking != u64::MAX
        {
            return true;
        }
        if st.wide_shadows_len.load(Ordering::Relaxed) > 0
            && let Ok(wide) = st.wide_shadows.read()
            && wide.iter().any(|e| {
                va >= e.base
                    && end <= e.base.saturating_add(e.cap)
                    && !ranges_overlap(&e.dirty_ranges, va, end)
                    && e.asking > 0
                    && e.asking != u64::MAX
            })
        {
            return true;
        }
        false
    }

    pub(crate) fn init() {
        let _ = get();
    }

    pub(crate) fn add_submit_prep_us(us: u64) {
        if let Some(st) = get() {
            st.vk_submit_prep_us.fetch_add(us, Ordering::Relaxed);
        }
    }

    pub(crate) fn add_submit_prep_split(
        copies_us: u64,
        up_us: u64,
        tx_us: u64,
        hs_us: u64,
        mw_us: u64,
    ) {
        VK_PREP_SPLIT[0].fetch_add(copies_us, Ordering::Relaxed);
        VK_PREP_SPLIT[1].fetch_add(up_us, Ordering::Relaxed);
        VK_PREP_SPLIT[2].fetch_add(tx_us, Ordering::Relaxed);
        VK_PREP_SPLIT[3].fetch_add(hs_us, Ordering::Relaxed);
        VK_PREP_SPLIT[4].fetch_add(mw_us, Ordering::Relaxed);
    }

    pub(crate) fn is_active() -> bool {
        mode() != Mode::D3d12
    }

    pub(crate) fn is_native_vulkan() -> bool {
        mode() == Mode::Vulkan
    }

    pub(crate) fn bypass_d3d12() -> bool {
        get().is_some_and(|st| st.bypass_d3d12)
    }

    pub(crate) fn diag_enabled() -> bool {
        get().is_some_and(|st| st.diag.is_some())
    }

    pub(crate) fn diag_inspect_bake_slot(
        frame: u64,
        phase: &str,
        pso: &str,
        slot: u32,
        res_id: usize,
        note: &str,
    ) {
        let Some(st) = get() else { return };
        let Some(diag) = &st.diag else { return };
        let linked = st
            .tex_slot_index
            .lock()
            .ok()
            .and_then(|ix| ix.slot_to_tex.get(&slot).copied());
        let tex_info = st.textures.read().ok().and_then(|m| {
            m.get(&res_id).map(|mt| {
                format!(
                    "{}x{}x{} {:?} mips={} min_up={} evict={} rt={} sample={}",
                    mt.tex.width,
                    mt.tex.height,
                    mt.tex.depth,
                    mt.tex.format,
                    mt.tex.mip_levels,
                    mt.min_uploaded_mip.load(Ordering::Acquire),
                    mt.evicted.load(Ordering::Acquire),
                    mt.is_gpu_target,
                    mt.can_sample,
                )
            })
        });
        let meta_info = st.tex_meta.read().ok().and_then(|m| {
            m.get(&res_id).map(|mm| {
                format!(
                    "meta({}x{}x{} dxgi={} mips={})",
                    mm.width, mm.height, mm.depth_or_array, mm.dxgi_format, mm.mip_levels
                )
            })
        });
        let pending_n = st
            .tex_staging
            .lock()
            .ok()
            .map(|pool| {
                (
                    pool.pending_uploads.len(),
                    pool.pending_uploads.iter().filter(|u| u.res_id == res_id).count(),
                )
            })
            .unwrap_or((0, 0));
        if res_id != 0 {
            diag.note_bake_target(res_id, format!("BakeSrc({phase}:slot={slot}:{pso})"));
        }
        diag.log_once(
            format!("bake_src:{phase}:{pso}:{slot}:{res_id:#x}"),
            &format!(
                "BAKE_SRC frame={frame} phase={phase} pso={pso} slot={slot} res={res_id:#x} linked={:?} vk_tex={:?} vk_meta={:?} pending={:?} {note}",
                linked.map(|(id, d)| (format!("{id:#x}"), d.map(|w| [w[0], w[1], w[4], w[5]]))),
                tex_info,
                meta_info,
                pending_n,
            ),
        );
    }

    pub(crate) fn defer_fence_signal(fence: crate::object::This, value: u64) -> bool {
        #[cfg(windows)]
        {
            let Some(st) = get() else {
                return false;
            };
            let Some(hub) = &st.completions else {
                return false;
            };
            let mut qst = hub.state.lock().unwrap_or_else(|e| e.into_inner());
            let target = st
                .last_submit_seq
                .load(Ordering::Acquire)
                .max(qst.queue.back().map_or(0, |c| c.seq));
            if target == 0
                || (!qst.executing && qst.queue.is_empty() && hub.semaphore_value() >= target)
            {
                return false;
            }
            qst.queue.push_back(PendingVkCompletion {
                seq: target,
                action: VkCompletionAction::FenceSignal {
                    fence: crate::fence::FenceRef::retain(fence),
                    value,
                },
            });
            hub.wake.notify_one();
            true
        }
        #[cfg(not(windows))]
        {
            let _ = (fence, value);
            false
        }
    }

    pub(crate) fn defer_memory_writes(writes: &[(usize, crate::queue::Written, usize)]) {
        if writes.is_empty() {
            return;
        }
        let Some(st) = get() else {
            for &(at, what, bytes) in writes {
                what.write(at as *mut u8, bytes);
            }
            return;
        };
        let Some(hub) = &st.completions else {
            for &(at, what, bytes) in writes {
                what.write(at as *mut u8, bytes);
            }
            return;
        };
        let mut qst = hub.state.lock().unwrap_or_else(|e| e.into_inner());
        let target = st
            .last_submit_seq
            .load(Ordering::Acquire)
            .max(qst.queue.back().map_or(0, |c| c.seq));
        if target == 0
            || (!qst.executing && qst.queue.is_empty() && hub.semaphore_value() >= target)
        {
            drop(qst);
            for &(at, what, bytes) in writes {
                what.write(at as *mut u8, bytes);
            }
            return;
        }
        for &(at, what, bytes) in writes {
            qst.queue.push_back(PendingVkCompletion {
                seq: target,
                action: VkCompletionAction::MemoryWrite { at, what, bytes },
            });
        }
        hub.wake.notify_one();
    }

    /// Schedules `crate::host::advance_finished(submission)` on `CompletionHub` strictly
    /// once `last_submit_seq` completes on the GPU (or immediately if already completed).
    pub(crate) fn defer_submission_finished(submission: u64) {
        let Some(st) = get() else {
            crate::host::advance_finished(submission);
            return;
        };
        let Some(hub) = &st.completions else {
            crate::host::advance_finished(submission);
            return;
        };
        let mut qst = hub.state.lock().unwrap_or_else(|e| e.into_inner());
        let target = st
            .last_submit_seq
            .load(Ordering::Acquire)
            .max(qst.queue.back().map_or(0, |c| c.seq));
        if target == 0
            || (!qst.executing && qst.queue.is_empty() && hub.semaphore_value() >= target)
        {
            drop(qst);
            crate::host::advance_finished(submission);
            return;
        }
        qst.queue.push_back(PendingVkCompletion {
            seq: target,
            action: VkCompletionAction::SubmissionFinished(submission),
        });
        hub.wake.notify_one();
    }

    pub(crate) fn pending_write_meets(wait: &crate::list::ValueWait) -> Option<bool> {
        let Some(st) = get() else {
            return Some(false);
        };
        let Some(hub) = &st.completions else {
            return Some(false);
        };
        let (address, bytes) = wait.place();
        let qst = hub.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut unsure = qst.executing;
        for item in qst.queue.iter().rev() {
            if let VkCompletionAction::MemoryWrite { at, what, bytes: n } = item.action {
                if at >= address + bytes || address >= at + n {
                    continue;
                }
                match what {
                    crate::queue::Written::Value(v) if at == address && n >= bytes => {
                        return Some(wait.holds_for(v));
                    }
                    _ => unsure = true,
                }
            }
        }
        if unsure { None } else { Some(false) }
    }

    static VK_WAIT_COMP_BY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

    pub(crate) fn wait_for_completions() {
        wait_for_completions_reason(0);
    }

    pub(crate) fn wait_for_value_write(address: usize, bytes: usize) {
        let Some(st) = get() else {
            return;
        };
        let Some(hub) = &st.completions else {
            return;
        };
        let end = address.saturating_add(bytes);
        let (target, wait_exec_only) = {
            let qst = hub.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut match_seq = 0u64;
            for item in qst.queue.iter() {
                if let VkCompletionAction::MemoryWrite { at, bytes: n, .. } = item.action
                    && at < end
                    && address < at.saturating_add(n)
                {
                    match_seq = match_seq.max(item.seq);
                }
            }
            if match_seq > 0 {
                (match_seq, false)
            } else if qst.executing {
                (0, true)
            } else {
                return;
            }
        };
        let wt0 = Instant::now();
        if wait_exec_only {
            let mut qst = hub.state.lock().unwrap_or_else(|e| e.into_inner());
            while qst.executing {
                let (next, timed_out) = hub
                    .drained
                    .wait_timeout(qst, std::time::Duration::from_secs(5))
                    .unwrap_or_else(|e| e.into_inner());
                qst = next;
                if timed_out.timed_out() {
                    break;
                }
            }
        } else {
            hub.wait_semaphore(target);
            hub.drain_up_to(target);
        }
        let us = wt0.elapsed().as_micros() as u64;
        st.vk_wait_us.fetch_add(us, Ordering::Relaxed);
        st.vk_wait_comp_us.fetch_add(us, Ordering::Relaxed);
        st.vk_wait_comp_calls.fetch_add(1, Ordering::Relaxed);
        VK_WAIT_COMP_BY[1].fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn wait_for_completions_reason(reason: usize) {
        let Some(st) = get() else {
            return;
        };
        let Some(hub) = &st.completions else {
            return;
        };
        let target = {
            let qst = hub.state.lock().unwrap_or_else(|e| e.into_inner());
            if reason == 4 {
                // `settle_for_bake`: only wait for pending texture uploads and deferred
                // upload/submission completions, not later pipelined 3D draw/RT submits.
                let mut t = st.last_tex_upload_seq.load(Ordering::Acquire);
                for item in qst.queue.iter() {
                    if matches!(
                        item.action,
                        VkCompletionAction::SubmissionFinished(_)
                            | VkCompletionAction::Callback(_)
                            | VkCompletionAction::ReadBack { .. }
                    ) {
                        t = t.max(item.seq);
                    }
                }
                if !qst.executing
                    && (t == 0
                        || (hub.semaphore_value() >= t
                            && !qst.queue.front().is_some_and(|c| c.seq <= t)))
                {
                    return;
                }
                t
            } else {
                let mut t = st.last_submit_seq.load(Ordering::Acquire);
                if let Some(back) = qst.queue.back() {
                    t = t.max(back.seq);
                }
                if !qst.executing
                    && qst.queue.is_empty()
                    && (t == 0 || hub.semaphore_value() >= t)
                {
                    return;
                }
                t
            }
        };
        let wt0 = Instant::now();
        if target > 0 {
            hub.wait_semaphore(target);
            hub.drain_up_to(target);
        } else {
            let mut qst = hub.state.lock().unwrap_or_else(|e| e.into_inner());
            while qst.executing {
                let (next, timed_out) = hub
                    .drained
                    .wait_timeout(qst, std::time::Duration::from_secs(5))
                    .unwrap_or_else(|e| e.into_inner());
                qst = next;
                if timed_out.timed_out() {
                    break;
                }
            }
        }
        let us = wt0.elapsed().as_micros() as u64;
        st.vk_wait_us.fetch_add(us, Ordering::Relaxed);
        st.vk_wait_comp_us.fetch_add(us, Ordering::Relaxed);
        st.vk_wait_comp_calls.fetch_add(1, Ordering::Relaxed);
        VK_WAIT_COMP_BY[reason.min(4)].fetch_add(1, Ordering::Relaxed);
    }

    fn collect_root_descriptors(stages: &[&HostShader]) -> Vec<VictoryRootDescriptor> {
        let mut rds: Vec<VictoryRootDescriptor> = stages
            .iter()
            .flat_map(|s| {
                let c = s.root_cbvs.iter().map(|&r| VictoryRootDescriptor {
                    slot: u32::from(r),
                    class: ResourceClass::Cbv,
                });
                let sr = s.root_srvs.iter().map(|&r| VictoryRootDescriptor {
                    slot: u32::from(r),
                    class: ResourceClass::Srv,
                });
                let u = s.root_uavs.iter().map(|&r| VictoryRootDescriptor {
                    slot: u32::from(r),
                    class: ResourceClass::Uav,
                });
                c.chain(sr).chain(u)
            })
            .collect();
        rds.sort_unstable();
        rds.dedup();
        rds
    }

    fn map_address_mode(a: u32) -> vk::SamplerAddressMode {
        match a {
            1 => vk::SamplerAddressMode::REPEAT,
            2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
            3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
            5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
            _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        }
    }

    fn map_compare_op(c: u32) -> vk::CompareOp {
        match c {
            1 => vk::CompareOp::NEVER,
            2 => vk::CompareOp::LESS,
            3 => vk::CompareOp::EQUAL,
            4 => vk::CompareOp::LESS_OR_EQUAL,
            5 => vk::CompareOp::GREATER,
            6 => vk::CompareOp::NOT_EQUAL,
            7 => vk::CompareOp::GREATER_OR_EQUAL,
            8 => vk::CompareOp::ALWAYS,
            _ => vk::CompareOp::ALWAYS,
        }
    }

    fn convert_static_sampler(s: &StaticSampler) -> StaticSamplerDesc {
        let f = s.filter;
        let aniso = (f & 0x40) != 0;
        let reduction = (f >> 7) & 3;
        let cmp = reduction == 1;
        let reduction_mode = match reduction {
            2 => vk::SamplerReductionMode::MIN,
            3 => vk::SamplerReductionMode::MAX,
            _ => vk::SamplerReductionMode::WEIGHTED_AVERAGE,
        };
        let min_linear = aniso || (f & 0x10) != 0;
        let mag_linear = aniso || (f & 0x04) != 0;
        let mip_linear = (f & 0x01) != 0;
        let border = match s.border {
            1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
        };
        StaticSamplerDesc {
            mag_filter: if mag_linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST },
            min_filter: if min_linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST },
            mipmap_mode: if mip_linear {
                vk::SamplerMipmapMode::LINEAR
            } else {
                vk::SamplerMipmapMode::NEAREST
            },
            address_u: map_address_mode(s.address[0]),
            address_v: map_address_mode(s.address[1]),
            address_w: map_address_mode(s.address[2]),
            mip_lod_bias: s.mip_lod_bias,
            anisotropy_enable: aniso,
            max_anisotropy: s.max_anisotropy.clamp(1, 16) as f32,
            compare_enable: cmp,
            compare_op: map_compare_op(s.comparison),
            min_lod: s.min_lod,
            max_lod: s.max_lod,
            border_color: border,
            reduction_mode,
        }
    }

    fn map_blend_factor(b: D3D12_BLEND) -> vk::BlendFactor {
        match b.0 {
            1 => vk::BlendFactor::ZERO,
            2 => vk::BlendFactor::ONE,
            3 => vk::BlendFactor::SRC_COLOR,
            4 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
            5 => vk::BlendFactor::SRC_ALPHA,
            6 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            7 => vk::BlendFactor::DST_ALPHA,
            8 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
            9 => vk::BlendFactor::DST_COLOR,
            10 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
            11 => vk::BlendFactor::SRC_ALPHA_SATURATE,
            14 => vk::BlendFactor::CONSTANT_COLOR,
            15 => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
            16 => vk::BlendFactor::SRC1_COLOR,
            17 => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
            18 => vk::BlendFactor::SRC1_ALPHA,
            19 => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
            _ => vk::BlendFactor::ONE,
        }
    }

    fn map_blend_op(op: D3D12_BLEND_OP) -> vk::BlendOp {
        match op.0 {
            1 => vk::BlendOp::ADD,
            2 => vk::BlendOp::SUBTRACT,
            3 => vk::BlendOp::REVERSE_SUBTRACT,
            4 => vk::BlendOp::MIN,
            5 => vk::BlendOp::MAX,
            _ => vk::BlendOp::ADD,
        }
    }

    fn map_stencil_op(op: D3D12_STENCIL_OP) -> vk::StencilOp {
        match op.0 {
            1 => vk::StencilOp::KEEP,
            2 => vk::StencilOp::ZERO,
            3 => vk::StencilOp::REPLACE,
            4 => vk::StencilOp::INCREMENT_AND_CLAMP,
            5 => vk::StencilOp::DECREMENT_AND_CLAMP,
            6 => vk::StencilOp::INVERT,
            7 => vk::StencilOp::INCREMENT_AND_WRAP,
            8 => vk::StencilOp::DECREMENT_AND_WRAP,
            _ => vk::StencilOp::KEEP,
        }
    }

    fn convert_graphics_state(g: &GraphicsState, include_vertex_input: bool) -> GraphicsPipelineState {
        let rt_count = (g.targets.NumRenderTargets as usize).min(8);
        let mut color_formats = Vec::with_capacity(rt_count);
        let mut blend_attachments = Vec::with_capacity(rt_count);
        let is_int_fmt = |f: vk::Format| {
            matches!(
                f,
                vk::Format::R8_UINT
                    | vk::Format::R8_SINT
                    | vk::Format::R8G8_UINT
                    | vk::Format::R8G8_SINT
                    | vk::Format::R8G8B8A8_UINT
                    | vk::Format::R8G8B8A8_SINT
                    | vk::Format::R16_UINT
                    | vk::Format::R16_SINT
                    | vk::Format::R16G16_UINT
                    | vk::Format::R16G16_SINT
                    | vk::Format::R16G16B16A16_UINT
                    | vk::Format::R16G16B16A16_SINT
                    | vk::Format::R32_UINT
                    | vk::Format::R32_SINT
                    | vk::Format::R32G32_UINT
                    | vk::Format::R32G32_SINT
                    | vk::Format::R32G32B32A32_UINT
                    | vk::Format::R32G32B32A32_SINT
                    | vk::Format::A2B10G10R10_UINT_PACK32
            )
        };
        for i in 0..rt_count {
            let fmt = dxgi_to_vk_format(g.targets.RTFormats[i].0 as u32)
                .unwrap_or(vk::Format::R8G8B8A8_UNORM);
            color_formats.push(fmt);
            let b_idx = if g.blend.IndependentBlendEnable.as_bool() { i } else { 0 };
            let rt = &g.blend.RenderTarget[b_idx];
            let mask = vk::ColorComponentFlags::from_raw(u32::from(rt.RenderTargetWriteMask & 0xF));
            blend_attachments.push(
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(rt.BlendEnable.as_bool() && !is_int_fmt(fmt))
                    .src_color_blend_factor(map_blend_factor(rt.SrcBlend))
                    .dst_color_blend_factor(map_blend_factor(rt.DestBlend))
                    .color_blend_op(map_blend_op(rt.BlendOp))
                    .src_alpha_blend_factor(map_blend_factor(rt.SrcBlendAlpha))
                    .dst_alpha_blend_factor(map_blend_factor(rt.DestBlendAlpha))
                    .alpha_blend_op(map_blend_op(rt.BlendOpAlpha))
                    .color_write_mask(mask),
            );
        }

        let depth_vk = if g.depth_format.0 == 0 {
            vk::Format::UNDEFINED
        } else {
            dxgi_to_vk_format(g.depth_format.0 as u32).unwrap_or(vk::Format::D32_SFLOAT)
        };
        let stencil_vk = if has_stencil_aspect(depth_vk) {
            depth_vk
        } else {
            vk::Format::UNDEFINED
        };

        let topology = match g.topology.0 {
            1 => vk::PrimitiveTopology::POINT_LIST,
            2 => vk::PrimitiveTopology::LINE_LIST,
            _ => vk::PrimitiveTopology::TRIANGLE_LIST,
        };
        let polygon_mode = if g.rasterizer.FillMode == D3D12_FILL_MODE_WIREFRAME {
            vk::PolygonMode::LINE
        } else {
            vk::PolygonMode::FILL
        };
        let cull_mode = match g.rasterizer.CullMode.0 {
            2 => vk::CullModeFlags::FRONT,
            3 => vk::CullModeFlags::BACK,
            _ => vk::CullModeFlags::NONE,
        };
        // Negative Vulkan viewport height maps D3D12 NDC (+Y up) to the exact same
        // framebuffer coordinates (+Y down) as D3D12, preserving triangle winding 1:1.
        let front_face = if g.rasterizer.FrontCounterClockwise.as_bool() {
            vk::FrontFace::COUNTER_CLOCKWISE
        } else {
            vk::FrontFace::CLOCKWISE
        };

        let make_stencil = |f: &D3D12_DEPTH_STENCILOP_DESC| {
            vk::StencilOpState::default()
                .fail_op(map_stencil_op(f.StencilFailOp))
                .depth_fail_op(map_stencil_op(f.StencilDepthFailOp))
                .pass_op(map_stencil_op(f.StencilPassOp))
                .compare_op(map_compare_op(f.StencilFunc.0 as u32))
                .compare_mask(u32::from(g.depth.StencilReadMask))
                .write_mask(u32::from(g.depth.StencilWriteMask))
        };

        let (vertex_bindings, vertex_attributes) = if include_vertex_input && !g.inputs.is_empty() {
            let mut slots: Vec<u32> = g.inputs.iter().map(|e| e.InputSlot).collect();
            slots.sort_unstable();
            slots.dedup();
            let bindings = slots
                .iter()
                .map(|&slot| {
                    let rate = g
                        .inputs
                        .iter()
                        .find(|e| e.InputSlot == slot)
                        .is_some_and(|e| e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA);
                    vk::VertexInputBindingDescription::default()
                        .binding(slot)
                        .stride(0)
                        .input_rate(if rate {
                            vk::VertexInputRate::INSTANCE
                        } else {
                            vk::VertexInputRate::VERTEX
                        })
                })
                .collect();
            let mut running_off = [0u32; 32];
            let attrs = g
                .inputs
                .iter()
                .enumerate()
                .map(|(loc, e)| {
                    let slot = (e.InputSlot as usize).min(31);
                    let fmt = dxgi_to_vk_format(e.Format.0 as u32)
                        .unwrap_or(vk::Format::R32G32B32A32_SFLOAT);
                    let elem_bytes = vk_format_byte_size(fmt);
                    let off = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                        let o = running_off[slot];
                        running_off[slot] = o.saturating_add(elem_bytes);
                        o
                    } else {
                        running_off[slot] = e.AlignedByteOffset.saturating_add(elem_bytes);
                        e.AlignedByteOffset
                    };
                    vk::VertexInputAttributeDescription::default()
                        .location(loc as u32)
                        .binding(e.InputSlot)
                        .format(fmt)
                        .offset(off)
                })
                .collect();
            (bindings, attrs)
        } else {
            (Vec::new(), Vec::new())
        };

        let sample_count = match g.samples.Count {
            2 => vk::SampleCountFlags::TYPE_2,
            4 => vk::SampleCountFlags::TYPE_4,
            8 => vk::SampleCountFlags::TYPE_8,
            _ => vk::SampleCountFlags::TYPE_1,
        };

        let dynamic_vertex_stride = !vertex_bindings.is_empty();
        GraphicsPipelineState {
            color_formats,
            depth_format: depth_vk,
            stencil_format: stencil_vk,
            topology,
            polygon_mode,
            cull_mode,
            front_face,
            depth_clamp_enable: !g.rasterizer.DepthClipEnable.as_bool(),
            depth_test_enable: g.depth.DepthEnable.as_bool(),
            depth_write_enable: g.depth.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL,
            depth_compare_op: map_compare_op(g.depth.DepthFunc.0 as u32),
            depth_bounds_test_enable: g.depth_bounds,
            stencil_test_enable: g.depth.StencilEnable.as_bool(),
            stencil_front: make_stencil(&g.depth.FrontFace),
            stencil_back: make_stencil(&g.depth.BackFace),
            blend_attachments,
            vertex_bindings,
            vertex_attributes,
            dynamic_vertex_stride,
            sample_count,
        }
    }

    /// Compiles a live translated DXIL shader to SPIR-V 1.6 via `dxil-spirv` and
    /// validates `vkCreateShaderModule` directly on the native Vulkan device.
    pub(crate) fn on_shader_translated(hash: &str, stage: &str, dxil_bytes: &[u8]) {
        let Some(st) = get() else {
            return;
        };
        // Under native Vulkan bypass (`VICTORY_VK_BYPASS_D3D12=1`), `run_pso_job`
        // directly compiles VictoryABI-remapped SPIR-V and caches machine code via
        // `vk-pipeline-cache.bin`. Skip the legacy unremapped `vkCreateShaderModule`
        // probe unless `VICTORY_VK_VALIDATE_SHADERS=1` is explicitly requested.
        if st.bypass_d3d12 && !st.validate_shaders_in_bypass {
            return;
        }
        if dxil_bytes.len() < 4 {
            return;
        }
        {
            let mut seen = st.seen_shaders.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.insert(hash.to_owned()) {
                return;
            }
        }

        let cache_path = st
            .cache_dir
            .as_ref()
            .map(|dir| dir.join(format!("{hash}.{stage}.spv")));

        let words_opt: Option<Vec<u32>> = cache_path.as_ref().and_then(|p| {
            let bytes = std::fs::read(p).ok()?;
            if bytes.len() < 20 || bytes.len() % 4 != 0 {
                return None;
            }
            st.cache_hits.fetch_add(1, Ordering::Relaxed);
            Some(
                bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            )
        });

        let words = match words_opt {
            Some(w) => {
                st.shaders_ok.fetch_add(1, Ordering::Relaxed);
                w
            }
            None => {
                let t0 = Instant::now();
                match DxilConverter::compile_dxil_to_spirv(dxil_bytes) {
                    Ok(compiled) => {
                        st.compile_us
                            .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                        st.shaders_ok.fetch_add(1, Ordering::Relaxed);
                        if let Some(p) = &cache_path {
                            let raw: Vec<u8> = compiled
                                .words
                                .iter()
                                .flat_map(|w| w.to_le_bytes())
                                .collect();
                            let _ = std::fs::write(p, raw);
                        }
                        compiled.words
                    }
                    Err(e) => {
                        let errs = st.shaders_err.fetch_add(1, Ordering::Relaxed);
                        if errs < 12 {
                            tracing::warn!(
                                hash,
                                stage,
                                bytes = dxil_bytes.len(),
                                error = %format!("{e:#}"),
                                "[victory-vulkan] dxil-spirv failed"
                            );
                        }
                        return;
                    }
                }
            }
        };

        match create_shader_module(&st.backend.device, &words) {
            Ok(module) => {
                st.modules_ok.fetch_add(1, Ordering::Relaxed);
                // SAFETY: `module` was just created from `st.backend.device` and is unused.
                unsafe { st.backend.device.device.destroy_shader_module(module, None) };
            }
            Err(e) => {
                let errs = st.modules_err.fetch_add(1, Ordering::Relaxed);
                if errs < 12 {
                    tracing::warn!(
                        hash,
                        stage,
                        spv_words = words.len(),
                        error = %format!("{e:#}"),
                        "[victory-vulkan] vkCreateShaderModule failed"
                    );
                }
            }
        }
    }

    /// Whether the Vulkan device supports hardware ray tracing (`VK_KHR_acceleration_structure`
    /// + `VK_KHR_ray_query` + `VK_KHR_ray_traversal_primitive_culling`) and the descriptor heap
    /// has room for the fixed `VK_RT_VIEWS_BASE` / `VK_MEMORY_VIEWS_BASE` (+ raw twin) regions.
    #[allow(dead_code)]
    pub(crate) fn has_hardware_rt() -> bool {
        let Some(st) = get() else {
            return false;
        };
        let caps = &st.backend.device.caps;
        let max_slot = (VK_MEMORY_VIEWS_BASE + VK_MEMORY_COPIES_MAX) | VK_RAW_TWIN_BASE;
        caps.has_acceleration_structure
            && caps.has_ray_query
            && caps.has_ray_traversal_primitive_culling
            && st.desc_heap.as_ref().is_some_and(|h| h.slot_count > max_slot)
    }

    /// Writes a top-level acceleration structure descriptor (`VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR`)
    /// directly into Set 0 `MUTABLE_EXT` slot `slot`.
    #[allow(dead_code)]
    pub(crate) fn write_acceleration_structure_slot(slot: u32, as_bda: u64) -> bool {
        let Some(st) = get() else {
            return false;
        };
        let Some(heap) = st.desc_heap.as_ref() else {
            return false;
        };
        if slot >= heap.slot_count {
            return false;
        }
        if as_bda == 0 || !st.backend.device.caps.has_acceleration_structure {
            return heap.write_null(slot).is_ok();
        }
        heap.write_acceleration_structure(slot, as_bda).is_ok()
    }

    /// Retires a Vulkan PSO when its owning `HostPipeline` is dropped, keeping the
    /// `VkPipeline` alive until all in-flight command buffers referencing it complete.
    pub(crate) fn on_pipeline_released(pso_id: usize) {
        let Some(st) = get() else {
            return;
        };
        if let Ok(mut seen) = st.seen_psos.lock() {
            seen.remove(&pso_id);
        }
        let removed = st
            .pipelines
            .write()
            .ok()
            .and_then(|mut reg| reg.remove(&pso_id));
        if let Some(cached) = removed
            && let Ok(mut retire) = st.retire_psos.lock()
        {
            let seq = st.last_submit_seq.load(Ordering::Acquire).saturating_add(16);
            retire.push((seq, cached));
        }
    }

    fn run_pso_job(job: PsoJob, slow_cache: Option<&Mutex<PipelineCache>>) {
        let Some(st) = get() else {
            return;
        };
        let (Some(res_heap), Some(samp_heap)) = (&st.desc_heap, &st.samp_heap) else {
            return;
        };
        let use_raw_twins = st.bypass_d3d12 && res_heap.slot_count >= 2 * VK_RAW_TWIN_BASE;
        let t0 = Instant::now();
        match job {
            PsoJob::Compute {
                pso_id,
                key,
                dxil,
                spec,
                samplers,
                uses_rt,
                slow_guard,
            } => {
                // Keep RAII decrement guard alive across all early returns/errors in this arm.
                let _slow_guard = slow_guard;
                if !st.seen_psos.lock().is_ok_and(|s| s.contains(&pso_id)) {
                    return;
                }
                let mut compiled = match DxilConverter::compile_victory_shader(&dxil, &spec) {
                    Ok(c) => c,
                    Err(e) => {
                        let errs = st.pso_compute_err.fetch_add(1, Ordering::Relaxed);
                        if errs < 10 {
                            tracing::warn!(key, error = %format!("{e:#}"), "[victory-vulkan] compute VictoryABI dxil-spirv failed");
                        }
                        return;
                    }
                };
                if use_raw_twins {
                    rewrite_ssbo_descriptor_indices(&mut compiled.words, VK_RAW_TWIN_BASE);
                }
                let pc_bytes = spec.push_constant_bytes();
                let max_pc = st.backend.device.caps.max_push_constants_size;
                if pc_bytes > max_pc {
                    let errs = st.pso_compute_err.fetch_add(1, Ordering::Relaxed);
                    if errs < 10 {
                        tracing::warn!(
                            key,
                            pc_bytes,
                            max_pc,
                            rds = spec.root_descriptors.len(),
                            words = spec.total_root_constant_words,
                            "[victory-vulkan] skipping compute PSO exceeding maxPushConstantsSize"
                        );
                    }
                    return;
                }
                let create_info = ComputePipelineCreate {
                    spirv: &compiled.words,
                    entry_point: &compiled.entry_point,
                    push_constant_bytes: pc_bytes,
                    static_samplers: &samplers,
                };
                let build_res = if let Some(wc_mu) = slow_cache {
                    let wc = wc_mu.lock().unwrap_or_else(|e| e.into_inner());
                    VulkanPipeline::new_compute(
                        st.backend.device.clone(),
                        Some(&*wc),
                        res_heap.set_layout,
                        samp_heap.set_layout,
                        &create_info,
                    )
                } else {
                    VulkanPipeline::new_compute(
                        st.backend.device.clone(),
                        st.fast_pipeline_cache.as_ref(),
                        res_heap.set_layout,
                        samp_heap.set_layout,
                        &create_info,
                    )
                };
                match build_res {
                    Ok(pso) => {
                        st.pso_build_us
                            .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                        st.pso_compute_ok.fetch_add(1, Ordering::Relaxed);
                        let built_total = st.pso_cache_dirty.fetch_add(1, Ordering::AcqRel) + 1;
                        if built_total.saturating_sub(st.last_saved_pso_count.load(Ordering::Relaxed))
                            >= 16
                        {
                            notify_pipeline_cache_save(false);
                        }
                        if st.seen_psos.lock().is_ok_and(|s| s.contains(&pso_id))
                            && let Ok(mut reg) = st.pipelines.write()
                        {
                            let uses_raw_memory = spec
                                .root_descriptors
                                .iter()
                                .any(|rd| rd.slot == u32::from(victory_shader::emit::SLOT_MEMORY));
                            let uses_rt_table = spec
                                .root_descriptors
                                .iter()
                                .any(|rd| rd.slot == u32::from(victory_shader::emit::SLOT_RT_TABLE));
                            reg.insert(
                                pso_id,
                                Arc::new(CachedPipeline {
                                    pso: Arc::new(pso),
                                    key,
                                    color_formats: Vec::new(),
                                    depth_format: vk::Format::UNDEFINED,
                                    depth_write: false,
                                    stencil_write: false,
                                    topology_class: 3,
                                    vertex_binding_slots: Vec::new(),
                                    root_desc_count: spec.root_descriptors.len(),
                                    has_root_uav: spec
                                        .root_descriptors
                                        .iter()
                                        .any(|rd| matches!(rd.class, ResourceClass::Uav) && rd.slot < 250),
                                    has_ray_queries: uses_rt,
                                    uses_raw_memory,
                                    uses_rt_table,
                                }),
                            );
                        }
                    }
                    Err(e) => {
                        let errs = st.pso_compute_err.fetch_add(1, Ordering::Relaxed);
                        if errs < 10 {
                            tracing::warn!(key, error = %format!("{e:#}"), "[victory-vulkan] vkCreateComputePipelines failed");
                        }
                    }
                }
            }
            PsoJob::Graphics {
                pso_id,
                key,
                is_mesh,
                first_dxil,
                first_spec,
                gs_dxil,
                ps,
                samplers,
                vertex_inputs,
                state,
                uses_rt,
            } => {
                if !st.seen_psos.lock().is_ok_and(|s| s.contains(&pso_id)) {
                    return;
                }
                let prefix = if is_mesh { "ms" } else { "vs" };
                let err_counter = if is_mesh {
                    &st.pso_mesh_err
                } else {
                    &st.pso_graphics_err
                };
                let ok_counter = if is_mesh {
                    &st.pso_mesh_ok
                } else {
                    &st.pso_graphics_ok
                };
                let mut first_out_io: HashMap<(String, u32), StageIoSlot> = HashMap::new();
                let mut first_spv = match DxilConverter::compile_victory_shader_with_io(
                    &first_dxil,
                    &first_spec,
                    Some(StageIoLinkage {
                        vertex_inputs: (!is_mesh && !vertex_inputs.is_empty())
                            .then_some(vertex_inputs.as_slice()),
                        stage_inputs: None,
                        stage_outputs_out: Some(&mut first_out_io),
                    }),
                ) {
                    Ok(c) => c,
                    Err(e) => {
                        let errs = err_counter.fetch_add(1, Ordering::Relaxed);
                        if errs < 10 {
                            tracing::warn!(prefix, key, error = %format!("{e:#}"), "[victory-vulkan] geometry VictoryABI dxil-spirv failed");
                        }
                        return;
                    }
                };
                if use_raw_twins {
                    rewrite_ssbo_descriptor_indices(&mut first_spv.words, VK_RAW_TWIN_BASE);
                }
                let mut gs_out_io: HashMap<(String, u32), StageIoSlot> = HashMap::new();
                let gs_spv = if let Some(gs_bytes) = gs_dxil {
                    match DxilConverter::compile_victory_shader_with_io(
                        &gs_bytes,
                        &VictoryAbiSpec::default(),
                        Some(StageIoLinkage {
                            vertex_inputs: None,
                            stage_inputs: Some(&first_out_io),
                            stage_outputs_out: Some(&mut gs_out_io),
                        }),
                    ) {
                        Ok(mut c) => {
                            if use_raw_twins {
                                rewrite_ssbo_descriptor_indices(&mut c.words, VK_RAW_TWIN_BASE);
                            }
                            Some(c)
                        }
                        Err(e) => {
                            let errs = err_counter.fetch_add(1, Ordering::Relaxed);
                            if errs < 10 {
                                tracing::warn!(prefix, key, error = %format!("{e:#}"), "[victory-vulkan] rect_gs dxil-spirv failed");
                            }
                            return;
                        }
                    }
                } else {
                    None
                };
                let (ps_uses_raw_memory, ps_uses_rt_table) = ps.as_ref().map_or((false, false), |(_, ps_spec)| {
                    (
                        ps_spec
                            .root_descriptors
                            .iter()
                            .any(|rd| rd.slot == u32::from(victory_shader::emit::SLOT_MEMORY)),
                        ps_spec
                            .root_descriptors
                            .iter()
                            .any(|rd| rd.slot == u32::from(victory_shader::emit::SLOT_RT_TABLE)),
                    )
                });
                let ps_in_io = if gs_spv.is_some() {
                    &gs_out_io
                } else {
                    &first_out_io
                };
                let ps_spv = if let Some((ps_dxil, ps_spec)) = ps {
                    match DxilConverter::compile_victory_shader_with_io(
                        &ps_dxil,
                        &ps_spec,
                        Some(StageIoLinkage {
                            vertex_inputs: None,
                            stage_inputs: Some(ps_in_io),
                            stage_outputs_out: None,
                        }),
                    ) {
                        Ok(mut c) => {
                            if use_raw_twins {
                                rewrite_ssbo_descriptor_indices(&mut c.words, VK_RAW_TWIN_BASE);
                            }
                            Some(c)
                        }
                        Err(e) => {
                            let errs = err_counter.fetch_add(1, Ordering::Relaxed);
                            if errs < 10 {
                                tracing::warn!(prefix, key, error = %format!("{e:#}"), "[victory-vulkan] pixel VictoryABI dxil-spirv failed");
                            }
                            return;
                        }
                    }
                } else {
                    None
                };
                if !first_out_io.is_empty() || !vertex_inputs.is_empty() {
                    static IO_LINK_LOG: AtomicU64 = AtomicU64::new(0);
                    if IO_LINK_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                        tracing::info!(
                            prefix,
                            key,
                            v_in = vertex_inputs.len(),
                            stage_out = first_out_io.len(),
                            has_gs = gs_spv.is_some(),
                            "[victory-vulkan] semantic stage-IO linkage applied"
                        );
                    }
                }
                let pc_bytes = first_spec.push_constant_bytes();
                let max_pc = st.backend.device.caps.max_push_constants_size;
                if pc_bytes > max_pc {
                    let errs = err_counter.fetch_add(1, Ordering::Relaxed);
                    if errs < 10 {
                        tracing::warn!(
                            prefix,
                            key,
                            pc_bytes,
                            max_pc,
                            rds = first_spec.root_descriptors.len(),
                            words = first_spec.total_root_constant_words,
                            "[victory-vulkan] skipping graphics PSO exceeding maxPushConstantsSize"
                        );
                    }
                    return;
                }
                let geometry = if is_mesh {
                    GeometryStage::Mesh {
                        spirv: &first_spv.words,
                        entry_point: &first_spv.entry_point,
                    }
                } else if let Some(ref gs) = gs_spv {
                    GeometryStage::VertexGeometry {
                        vs_spirv: &first_spv.words,
                        vs_entry: &first_spv.entry_point,
                        gs_spirv: &gs.words,
                        gs_entry: &gs.entry_point,
                    }
                } else {
                    GeometryStage::Vertex {
                        spirv: &first_spv.words,
                        entry_point: &first_spv.entry_point,
                    }
                };
                let pixel = ps_spv
                    .as_ref()
                    .map(|p| (p.words.as_slice(), p.entry_point.as_str()));
                match VulkanPipeline::new_graphics(
                    st.backend.device.clone(),
                    st.fast_pipeline_cache.as_ref(),
                    res_heap.set_layout,
                    samp_heap.set_layout,
                    &GraphicsPipelineCreate {
                        geometry,
                        pixel,
                        push_constant_bytes: pc_bytes,
                        static_samplers: &samplers,
                        state: &state,
                    },
                ) {
                    Ok(pso) => {
                        st.pso_build_us
                            .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                        ok_counter.fetch_add(1, Ordering::Relaxed);
                        let built_total = st.pso_cache_dirty.fetch_add(1, Ordering::AcqRel) + 1;
                        if built_total.saturating_sub(st.last_saved_pso_count.load(Ordering::Relaxed))
                            >= 16
                        {
                            notify_pipeline_cache_save(false);
                        }
                        if st.seen_psos.lock().is_ok_and(|s| s.contains(&pso_id))
                            && let Ok(mut reg) = st.pipelines.write()
                        {
                            let vb_slots: Vec<u32> =
                                state.vertex_bindings.iter().map(|b| b.binding).collect();
                            let uses_raw_memory = ps_uses_raw_memory
                                || first_spec
                                    .root_descriptors
                                    .iter()
                                    .any(|rd| rd.slot == u32::from(victory_shader::emit::SLOT_MEMORY));
                            let uses_rt_table = ps_uses_rt_table
                                || first_spec
                                    .root_descriptors
                                    .iter()
                                    .any(|rd| rd.slot == u32::from(victory_shader::emit::SLOT_RT_TABLE));
                            reg.insert(
                                pso_id,
                                Arc::new(CachedPipeline {
                                    pso: Arc::new(pso),
                                    key,
                                    color_formats: state.color_formats.clone(),
                                    depth_format: state.depth_format,
                                    depth_write: state.depth_write_enable,
                                    stencil_write: state.stencil_test_enable
                                        && (state.stencil_front.write_mask != 0
                                            || state.stencil_back.write_mask != 0),
                                    topology_class: match state.topology {
                                        vk::PrimitiveTopology::POINT_LIST => 1,
                                        vk::PrimitiveTopology::LINE_LIST
                                        | vk::PrimitiveTopology::LINE_STRIP => 2,
                                        _ => 3,
                                    },
                                    vertex_binding_slots: vb_slots,
                                    root_desc_count: first_spec.root_descriptors.len(),
                                    has_root_uav: first_spec
                                        .root_descriptors
                                        .iter()
                                        .any(|rd| matches!(rd.class, ResourceClass::Uav) && rd.slot < 250),
                                    has_ray_queries: uses_rt,
                                    uses_raw_memory,
                                    uses_rt_table,
                                }),
                            );
                        }
                    }
                    Err(e) => {
                        let errs = err_counter.fetch_add(1, Ordering::Relaxed);
                        if errs < 10 {
                            tracing::warn!(prefix, key, error = %format!("{e:#}"), "[victory-vulkan] vkCreateGraphicsPipelines failed");
                        }
                    }
                }
            }
        }
    }

    /// Queues a real `victory-shader` Compute pipeline for asynchronous NVIDIA
    /// driver machine-code `VkComputePipeline` compilation (zero stall on D3D12 workers).
    pub(crate) fn on_compute_pipeline(pso_id: usize, key: &str, cs: &HostShader) {
        let Some(st) = get() else {
            return;
        };
        let is_slow = cs.dxil.len() >= 96_000;
        let tx = if is_slow {
            st.pso_slow_tx.as_ref()
        } else {
            st.pso_fast_tx.as_ref()
        };
        let Some(tx) = tx else {
            return;
        };
        {
            let mut seen = st.seen_psos.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.insert(pso_id) {
                return;
            }
        }

        let rds = collect_root_descriptors(&[cs]);
        let spec = VictoryAbiSpec {
            user_data_word_offset: 0,
            total_root_constant_words: cs.user_data_dwords().max(1),
            root_descriptors: rds,
            reserved_root_descriptors: 0,
            auto_assign_root_descriptors: false,
            static_sampler_binding_base: 0,
        };
        let samplers: Vec<StaticSamplerDesc> =
            cs.static_samplers.iter().map(convert_static_sampler).collect();
        let slow_guard = if is_slow {
            st.pso_slow_pending.fetch_add(1, Ordering::AcqRel);
            Some(PsoSlowGuard(Arc::clone(&st.pso_slow_pending)))
        } else {
            None
        };
        let job = PsoJob::Compute {
            pso_id,
            key: key.to_owned(),
            dxil: cs.dxil.clone(),
            spec,
            samplers,
            uses_rt: !matches!(cs.ray_tracing, RayTracing::NoWalks),
            slow_guard,
        };
        if tx.try_send(job).is_ok() {
            st.pso_compute_queued.fetch_add(1, Ordering::Relaxed);
        } else if let Ok(mut seen) = st.seen_psos.lock() {
            // `job` (and any `slow_guard`) was dropped on `Err`, rolling back `pso_slow_pending`.
            seen.remove(&pso_id);
        }
    }

    /// Compiles a real `victory-shader` Mesh (`VK_EXT_mesh_shader`) + optional Pixel
    /// pipeline into a real `VkGraphicsPipeline` (`VK_KHR_dynamic_rendering`).
    pub(crate) fn on_mesh_pipeline(
        pso_id: usize,
        key: &str,
        ms: &HostShader,
        ms_dxil: &[u8],
        ps: Option<(&HostShader, &[u8])>,
        g: &GraphicsState,
    ) {
        build_graphics_pso(pso_id, key, true, ms, ms_dxil, None, ps, g);
    }

    /// Compiles a real `victory-shader` Vertex (+ optional Geometry + optional Pixel)
    /// pipeline into a real `VkGraphicsPipeline` (`VK_KHR_dynamic_rendering`).
    pub(crate) fn on_graphics_pipeline(
        pso_id: usize,
        key: &str,
        vs: &HostShader,
        vs_dxil: &[u8],
        gs_dxil: Option<&[u8]>,
        ps: Option<(&HostShader, &[u8])>,
        g: &GraphicsState,
    ) {
        build_graphics_pso(pso_id, key, false, vs, vs_dxil, gs_dxil, ps, g);
    }

    #[allow(clippy::too_many_arguments)]
    fn build_graphics_pso(
        pso_id: usize,
        key: &str,
        is_mesh: bool,
        first: &HostShader,
        first_dxil: &[u8],
        gs_dxil: Option<&[u8]>,
        ps: Option<(&HostShader, &[u8])>,
        g: &GraphicsState,
    ) {
        let Some(st) = get() else {
            return;
        };
        let Some(tx) = &st.pso_gfx_tx else {
            return;
        };
        {
            let mut seen = st.seen_psos.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.insert(pso_id) {
                return;
            }
        }

        let mut stage_refs = vec![first];
        if let Some((ps_host, _)) = ps {
            stage_refs.push(ps_host);
        }
        let rds = collect_root_descriptors(&stage_refs);
        let first_words = first.user_data_dwords().max(1);
        let ps_words = ps.map_or(0, |(p, _)| p.user_data_dwords().max(1));
        let total_words = first_words + ps_words;

        let first_spec = VictoryAbiSpec {
            user_data_word_offset: 0,
            total_root_constant_words: total_words,
            root_descriptors: rds.clone(),
            reserved_root_descriptors: 0,
            auto_assign_root_descriptors: false,
            static_sampler_binding_base: 0,
        };
        let mut samplers: Vec<StaticSamplerDesc> = first
            .static_samplers
            .iter()
            .map(convert_static_sampler)
            .collect();
        let ps_job = if let Some((ps_host, ps_dxil)) = ps
            && !ps_dxil.is_empty()
        {
            let ps_spec = VictoryAbiSpec {
                user_data_word_offset: first_words,
                total_root_constant_words: total_words,
                root_descriptors: rds,
                reserved_root_descriptors: 0,
                auto_assign_root_descriptors: false,
                static_sampler_binding_base: samplers.len() as u32,
            };
            samplers.extend(ps_host.static_samplers.iter().map(convert_static_sampler));
            if let Some(diag) = &st.diag
                && diag_is_bake_pso(key)
            {
                diag.log_once(
                    format!("bake_pso_samplers:{key}"),
                    &format!(
                        "BAKE_PSO_SAMPLERS key={key} first_s={} ps_s={} base={} samplers={:?}",
                        first.static_samplers.len(),
                        ps_host.static_samplers.len(),
                        ps_spec.static_sampler_binding_base,
                        samplers
                    ),
                );
            }
            Some((ps_dxil.to_vec(), ps_spec))
        } else {
            None
        };

        let uses_rt = !matches!(first.ray_tracing, RayTracing::NoWalks)
            || ps.is_some_and(|(p, _)| !matches!(p.ray_tracing, RayTracing::NoWalks));
        let vertex_inputs: Vec<(String, u32)> = if !is_mesh && !g.inputs.is_empty() {
            g.inputs
                .iter()
                .map(|e| {
                    let name = if e.SemanticName.0.is_null() {
                        String::new()
                    } else {
                        unsafe { std::ffi::CStr::from_ptr(e.SemanticName.0.cast()) }
                            .to_string_lossy()
                            .to_ascii_uppercase()
                    };
                    (name, e.SemanticIndex)
                })
                .collect()
        } else {
            Vec::new()
        };
        let state = convert_graphics_state(g, !is_mesh);
        let _ = tx.try_send(PsoJob::Graphics {
            pso_id,
            key: key.to_owned(),
            is_mesh,
            first_dxil: first_dxil.to_vec(),
            first_spec,
            gs_dxil: gs_dxil.map(|b| b.to_vec()),
            ps: ps_job,
            samplers,
            vertex_inputs,
            state,
            uses_rt,
        });
    }

    /// Mirrors a live zero-copy guest memory window `[start, start + len)` into
    /// `HostMemoryPool` via `VK_EXT_external_memory_host` and tests a real
    /// `DescriptorBufferHeap` slot write with its 64-bit `VkDeviceAddress`.
    pub(crate) fn on_host_memory_placed(start: u64, len: u64) {
        let Some(st) = get() else {
            return;
        };
        const K64: usize = 64 << 10;
        let at = (start as usize) & !(K64 - 1);
        let bytes = ((start as usize) + (len as usize).max(1)).next_multiple_of(K64) - at;

        let mut map = st.regions.write().unwrap_or_else(|e| e.into_inner());
        if map.contains_key(&at) {
            return;
        }
        let end = at.saturating_add(bytes);
        let has_overlap = map
            .range(..at)
            .next_back()
            .is_some_and(|(&r_at, &(r_len, _))| r_at.saturating_add(r_len) > at)
            || map.range(at..end).next().is_some();
        if has_overlap {
            return;
        }
        let live = st.mem_bytes_live.load(Ordering::Relaxed);
        if live.saturating_add(bytes as u64) > st.max_host_bytes {
            return;
        }

        let t0 = Instant::now();
        // SAFETY: `inplace::place_part` just verified `[at, at + bytes)` is committed private memory.
        match unsafe { st.backend.register_host_memory(at as *mut c_void, bytes) } {
            Ok(region) => {
                let reg_bda = region.device_address;
                let us = t0.elapsed().as_micros() as u64;
                st.mem_import_us.fetch_add(us, Ordering::Relaxed);
                st.mem_regions_ok.fetch_add(1, Ordering::Relaxed);
                st.mem_bytes_live.fetch_add(bytes as u64, Ordering::Relaxed);
                st.mem_bytes_total.fetch_add(bytes as u64, Ordering::Relaxed);
                map.insert(at, (bytes, region));
                drop(map);
                register_and_stamp_mem_dir_region(st, at, bytes, reg_bda);
            }
            Err(e) => {
                let errs = st.mem_regions_err.fetch_add(1, Ordering::Relaxed);
                if errs < 8 {
                    tracing::warn!(
                        at = format_args!("{at:#x}"),
                        bytes,
                        error = %format!("{e:#}"),
                        "[victory-vulkan] VK_EXT_external_memory_host import failed"
                    );
                }
            }
        }
    }

    /// Forgets any mirrored Vulkan host-memory imports overlapping `[at, at + len)`
    /// before the title frees, decommits, or changes page protection.
    pub(crate) fn on_host_memory_freeing(at: usize, len: usize) {
        let Some(st) = get() else {
            return;
        };
        st.freeing_gen.fetch_add(1, Ordering::AcqRel);
        let end = at.saturating_add(len);
        if len > 0
            && st
                .failed_host_imports
                .read()
                .is_ok_and(|g| !g.is_empty())
            && let Ok(mut neg) = st.failed_host_imports.write()
        {
            let first_pg = at >> 16;
            let last_pg = end.div_ceil(65_536);
            if last_pg.saturating_sub(first_pg) <= 4096 {
                for pg in first_pg..last_pg {
                    neg.remove(&pg);
                }
            } else {
                neg.retain(|&pg| pg < first_pg || pg >= last_pg);
            }
        }
        let mut removed_regions = Vec::new();
        {
            let mut map = st.regions.write().unwrap_or_else(|e| e.into_inner());
            let start_key = map
                .range(..at)
                .next_back()
                .filter(|(r_at, (r_len, _))| r_at.saturating_add(*r_len) > at)
                .map(|(&r_at, _)| r_at)
                .unwrap_or(at);
            let to_remove: Vec<usize> = map
                .range(start_key..end)
                .filter_map(|(&r_at, &(r_len, _))| {
                    (r_at < end && at < r_at.saturating_add(r_len)).then_some(r_at)
                })
                .collect();
            for key in to_remove {
                if let Some((r_len, region)) = map.remove(&key) {
                    let _ = st.backend.host_memory.forget(key);
                    st.mem_bytes_live
                        .fetch_sub(r_len as u64, Ordering::Relaxed);
                    st.mem_freed.fetch_add(1, Ordering::Relaxed);
                    removed_regions.push(region);
                }
            }
        }
        if !removed_regions.is_empty() {
            let retire_seq = st.last_submit_seq.load(Ordering::Acquire);
            for reg in &removed_regions {
                clear_mem_dir_region(st, reg.host_ptr, reg.size, retire_seq);
            }
        }
        if len > 0 {
            // Record ONLY the clipped `[c_lo, c_hi)` remapped sub-ranges on overlapping
            // `mapped_slabs` entries (O(log N) BTreeMap range lookup, zero whole-slice copies).
            let mut dirty_bases = Vec::new();
            {
                let mut smap = st.mapped_shadows.write().unwrap_or_else(|e| e.into_inner());
                let start_key = smap
                    .range(..at)
                    .next_back()
                    .filter(|(r_at, e)| r_at.saturating_add(e.cap) > at)
                    .map(|(&r_at, _)| r_at)
                    .unwrap_or(at);
                for (&r_at, entry) in smap.range_mut(start_key..end) {
                    let c_lo = at.max(r_at);
                    let c_hi = end.min(r_at.saturating_add(entry.cap));
                    if c_lo < c_hi {
                        let was_empty = entry.dirty_ranges.is_empty();
                        add_dirty_range(&mut entry.dirty_ranges, c_lo, c_hi);
                        if entry.asking == u64::MAX {
                            entry.asking = 0;
                        }
                        if was_empty {
                            dirty_bases.push(r_at);
                        }
                    }
                }
            }
            if !dirty_bases.is_empty()
                && let Ok(mut v) = st.new_or_dirty_shadows.lock()
            {
                v.extend(dirty_bases);
                st.new_or_dirty_pending.store(true, Ordering::Release);
            }
            if st.wide_shadows_len.load(Ordering::Relaxed) > 0 {
                let mut wide = st.wide_shadows.write().unwrap_or_else(|e| e.into_inner());
                let mut marked_any = false;
                for entry in wide.iter_mut() {
                    let c_lo = at.max(entry.base);
                    let c_hi = end.min(entry.base.saturating_add(entry.cap));
                    if c_lo < c_hi {
                        add_dirty_range(&mut entry.dirty_ranges, c_lo, c_hi);
                        if entry.asking == u64::MAX {
                            entry.asking = 0;
                        }
                        marked_any = true;
                    }
                }
                if marked_any {
                    st.wide_shadows_dirty.store(true, Ordering::Release);
                }
            }
        }
        if let Ok(mut retire) = st.retire_regions.lock()
            && !retire.is_empty()
        {
            let mut keep = Vec::with_capacity(retire.len());
            for (seq, reg) in retire.drain(..) {
                let r_end = reg.host_ptr.saturating_add(reg.size);
                if reg.host_ptr < end && at < r_end {
                    removed_regions.push(reg);
                } else {
                    keep.push((seq, reg));
                }
            }
            *retire = keep;
        }
        if len > 0
            && let Ok(mut gw) = st.gpu_written_mapped.write()
            && !gw.is_empty()
        {
            let first_pg = at >> 16;
            let last_pg = end.saturating_sub(1) >> 16;
            gw.retain(|&pg| pg < first_pg || pg > last_pg);
        }
        if !removed_regions.is_empty() {
            // Drain in-flight GPU work before unmapping host pages without risking AB-BA
            // deadlock against a submit thread holding `cmd_ring`.
            let deadline = Instant::now() + std::time::Duration::from_millis(500);
            let mut drained = false;
            loop {
                match st.cmd_ring.try_lock() {
                    Ok(guard) => {
                        if let Some(rs) = guard.as_ref() {
                            let _ = rs.ring.wait_idle();
                        }
                        drained = true;
                        break;
                    }
                    Err(std::sync::TryLockError::WouldBlock) => {
                        if Instant::now() >= deadline {
                            break;
                        }
                        std::thread::yield_now();
                    }
                    Err(_) => break,
                }
            }
            if !drained {
                static CONTEND: AtomicU64 = AtomicU64::new(0);
                if CONTEND.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::warn!(
                        at = format_args!("{at:#x}"),
                        len,
                        regions = removed_regions.len(),
                        "[victory-vulkan] on_host_memory_freeing avoided cmd_ring contention deadlock"
                    );
                }
            }
            drop(removed_regions);
        }
    }

    fn get_or_create_sampler(st: &BridgeState, desc: &D3D12_SAMPLER_DESC) -> Option<vk::Sampler> {
        // SAFETY: D3D12_SAMPLER_DESC is 52 bytes (13 u32 words), POD layout.
        let key: [u32; 13] = unsafe { std::ptr::from_ref(desc).cast::<[u32; 13]>().read_unaligned() };
        let mut cache = st.sampler_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&s) = cache.get(&key) {
            return Some(s);
        }
        // Cap unique sampler allocations safely below Vulkan's 4000 limit.
        if cache.len() >= 2048 {
            return cache.values().next().copied();
        }
        let f = desc.Filter.0 as u32;
        let aniso = (f & 0x40) != 0;
        let reduction = (f >> 7) & 3;
        let cmp = reduction == 1;
        let reduction_mode = match reduction {
            2 => vk::SamplerReductionMode::MIN,
            3 => vk::SamplerReductionMode::MAX,
            _ => vk::SamplerReductionMode::WEIGHTED_AVERAGE,
        };
        let min_linear = aniso || (f & 0x10) != 0;
        let mag_linear = aniso || (f & 0x04) != 0;
        let mip_linear = (f & 0x01) != 0;
        let border_color = if desc.BorderColor[0] > 0.5
            && desc.BorderColor[1] > 0.5
            && desc.BorderColor[2] > 0.5
        {
            vk::BorderColor::FLOAT_OPAQUE_WHITE
        } else if desc.BorderColor[3] > 0.5 {
            vk::BorderColor::FLOAT_OPAQUE_BLACK
        } else {
            vk::BorderColor::FLOAT_TRANSPARENT_BLACK
        };
        let mut red_info = vk::SamplerReductionModeCreateInfo::default()
            .reduction_mode(reduction_mode);
        let mut info = vk::SamplerCreateInfo::default()
            .mag_filter(if mag_linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST })
            .min_filter(if min_linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST })
            .mipmap_mode(if mip_linear {
                vk::SamplerMipmapMode::LINEAR
            } else {
                vk::SamplerMipmapMode::NEAREST
            })
            .address_mode_u(map_address_mode(desc.AddressU.0 as u32))
            .address_mode_v(map_address_mode(desc.AddressV.0 as u32))
            .address_mode_w(map_address_mode(desc.AddressW.0 as u32))
            .mip_lod_bias(desc.MipLODBias)
            .anisotropy_enable(aniso)
            .max_anisotropy(desc.MaxAnisotropy.clamp(1, 16) as f32)
            .compare_enable(cmp)
            .compare_op(map_compare_op(desc.ComparisonFunc.0 as u32))
            .min_lod(desc.MinLOD)
            .max_lod(desc.MaxLOD)
            .border_color(border_color);
        if reduction_mode != vk::SamplerReductionMode::WEIGHTED_AVERAGE {
            info = info.push_next(&mut red_info);
        }
        // SAFETY: valid Vulkan device and sampler create info.
        let sampler = unsafe { st.backend.device.device.create_sampler(&info, None) }.ok()?;
        cache.insert(key, sampler);
        Some(sampler)
    }

    /// Registers lightweight texture metadata on resource creation (0 VRAM until bound).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_texture_created(
        res_id: usize,
        dimension: u32,
        width: u32,
        height: u32,
        depth_or_array: u32,
        mip_levels: u32,
        dxgi_format: u32,
        sample_count: u32,
        flags: u32,
    ) {
        let Some(st) = get() else {
            return;
        };
        if width == 0 || height == 0 {
            return;
        }
        if let Ok(mut meta) = st.tex_meta.write() {
            meta.insert(
                res_id,
                RawTexMeta {
                    dimension,
                    width,
                    height,
                    depth_or_array: depth_or_array.max(1),
                    mip_levels: mip_levels.max(1),
                    dxgi_format,
                    sample_count: sample_count.max(1),
                    flags,
                },
            );
        }
    }

    /// Releases any mirrored `VulkanTexture` and metadata when the guest resource drops.
    pub(crate) fn on_texture_released(res_id: usize) {
        let Some(st) = get() else {
            return;
        };
        if let Ok(mut meta) = st.tex_meta.write() {
            meta.remove(&res_id);
        }
        if let Ok(mut texs) = st.textures.write()
            && let Some(removed) = texs.remove(&res_id)
        {
            removed.evicted.store(true, Ordering::Release);
            st.tex_bytes_live
                .fetch_sub(removed.bytes, Ordering::Relaxed);
            if !removed.is_gpu_target {
                st.non_rt_tex_bytes_live
                    .fetch_sub(removed.bytes, Ordering::Relaxed);
            }
            drop(texs);
            // Unlink from `tex_slot_index` so no stale slot tracking remains, while keeping
            // `MirroredTex` (its `VkImage` and all `VkImageView`s) alive in `retire_texs`
            // until GPU reaches `last_submit_seq + 64`. Do NOT write null to live Set 0
            // slots mid-frame so any in-flight pipelined Frame N draw still samples validly
            // until the title overwrites or recycles the descriptor slot.
            if let Ok(mut ix) = st.tex_slot_index.lock() {
                let _ = ix.take_tex_slots(res_id, &st.tex_slot_bits);
            }
            let seq = st.last_submit_seq.load(Ordering::Acquire).saturating_add(64);
            if let Ok(mut retire) = st.retire_texs.lock() {
                retire.push((seq, removed));
            }
        }
        let removed_twins = st
            .depth_twins
            .write()
            .ok()
            .and_then(|mut twins| twins.remove(&res_id));
        if let Some(twins) = removed_twins {
            let seq = st.last_submit_seq.load(Ordering::Acquire).saturating_add(64);
            if let Ok(mut retire) = st.retire_depth_twins.lock() {
                retire.push((seq, twins));
            }
        }
        if st.uav_desc_seen.read().ok().is_some_and(|s| s.contains(&res_id))
            && let Ok(mut seen) = st.uav_desc_seen.write()
        {
            seen.remove(&res_id);
        }
        if let Ok(mut guard) = st.cmd_ring.try_lock()
            && let Some(rs) = guard.as_mut()
        {
            rs.tex_layouts.remove(&res_id);
            rs.tex_layouts.remove(&(res_id | 1));
            rs.tex_layouts.remove(&(res_id | 2));
        }
    }

    fn estimate_tex_bytes(w: u32, h: u32, d: u32, layers: u32, mips: u32, fmt: vk::Format) -> u64 {
        let base = match fmt {
            vk::Format::BC1_RGB_UNORM_BLOCK
            | vk::Format::BC1_RGB_SRGB_BLOCK
            | vk::Format::BC1_RGBA_UNORM_BLOCK
            | vk::Format::BC1_RGBA_SRGB_BLOCK
            | vk::Format::BC4_UNORM_BLOCK
            | vk::Format::BC4_SNORM_BLOCK => {
                let bx = u64::from(w.div_ceil(4));
                let by = u64::from(h.div_ceil(4));
                bx * by * 8 * u64::from(d) * u64::from(layers)
            }
            vk::Format::BC2_UNORM_BLOCK
            | vk::Format::BC2_SRGB_BLOCK
            | vk::Format::BC3_UNORM_BLOCK
            | vk::Format::BC3_SRGB_BLOCK
            | vk::Format::BC5_UNORM_BLOCK
            | vk::Format::BC5_SNORM_BLOCK
            | vk::Format::BC6H_UFLOAT_BLOCK
            | vk::Format::BC6H_SFLOAT_BLOCK
            | vk::Format::BC7_UNORM_BLOCK
            | vk::Format::BC7_SRGB_BLOCK => {
                let bx = u64::from(w.div_ceil(4));
                let by = u64::from(h.div_ceil(4));
                bx * by * 16 * u64::from(d) * u64::from(layers)
            }
            _ => {
                let bpp: u64 = match fmt {
                    vk::Format::R32G32B32A32_SFLOAT
                    | vk::Format::R32G32B32A32_UINT
                    | vk::Format::R32G32B32A32_SINT => 16,
                    vk::Format::R16G16B16A16_SFLOAT
                    | vk::Format::R16G16B16A16_UNORM
                    | vk::Format::R16G16B16A16_SNORM
                    | vk::Format::R16G16B16A16_UINT
                    | vk::Format::R16G16B16A16_SINT
                    | vk::Format::R32G32_SFLOAT
                    | vk::Format::R32G32_UINT
                    | vk::Format::R32G32_SINT
                    | vk::Format::D32_SFLOAT_S8_UINT => 8,
                    vk::Format::R8_UNORM
                    | vk::Format::R8_UINT
                    | vk::Format::R8_SNORM
                    | vk::Format::R8_SINT => 1,
                    vk::Format::R8G8_UNORM
                    | vk::Format::R8G8_SNORM
                    | vk::Format::R8G8_UINT
                    | vk::Format::R8G8_SINT
                    | vk::Format::R16_SFLOAT
                    | vk::Format::R16_UNORM
                    | vk::Format::R16_SNORM
                    | vk::Format::R16_UINT
                    | vk::Format::R16_SINT
                    | vk::Format::D16_UNORM => 2,
                    _ => 4,
                };
                u64::from(w) * u64::from(h) * u64::from(d) * u64::from(layers) * bpp
            }
        };
        if mips > 1 { base + (base / 3) } else { base }
    }

    fn format_compat_class(f: vk::Format) -> u8 {
        match f {
            vk::Format::R8_UNORM
            | vk::Format::R8_SNORM
            | vk::Format::R8_UINT
            | vk::Format::R8_SINT => 1,
            vk::Format::R8G8_UNORM
            | vk::Format::R8G8_SNORM
            | vk::Format::R8G8_UINT
            | vk::Format::R8G8_SINT
            | vk::Format::R16_UNORM
            | vk::Format::R16_SNORM
            | vk::Format::R16_UINT
            | vk::Format::R16_SINT
            | vk::Format::R16_SFLOAT
            | vk::Format::B5G6R5_UNORM_PACK16
            | vk::Format::B5G5R5A1_UNORM_PACK16
            | vk::Format::B4G4R4A4_UNORM_PACK16 => 2,
            vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::R8G8B8A8_SNORM
            | vk::Format::R8G8B8A8_UINT
            | vk::Format::R8G8B8A8_SINT
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::A2B10G10R10_UNORM_PACK32
            | vk::Format::A2B10G10R10_UINT_PACK32
            | vk::Format::B10G11R11_UFLOAT_PACK32
            | vk::Format::E5B9G9R9_UFLOAT_PACK32
            | vk::Format::R16G16_UNORM
            | vk::Format::R16G16_SNORM
            | vk::Format::R16G16_UINT
            | vk::Format::R16G16_SINT
            | vk::Format::R16G16_SFLOAT
            | vk::Format::R32_UINT
            | vk::Format::R32_SINT
            | vk::Format::R32_SFLOAT => 4,
            vk::Format::R16G16B16A16_UNORM
            | vk::Format::R16G16B16A16_SNORM
            | vk::Format::R16G16B16A16_UINT
            | vk::Format::R16G16B16A16_SINT
            | vk::Format::R16G16B16A16_SFLOAT
            | vk::Format::R32G32_UINT
            | vk::Format::R32G32_SINT
            | vk::Format::R32G32_SFLOAT => 8,
            vk::Format::R32G32B32_UINT
            | vk::Format::R32G32B32_SINT
            | vk::Format::R32G32B32_SFLOAT => 12,
            vk::Format::R32G32B32A32_UINT
            | vk::Format::R32G32B32A32_SINT
            | vk::Format::R32G32B32A32_SFLOAT => 16,
            vk::Format::BC1_RGB_UNORM_BLOCK
            | vk::Format::BC1_RGB_SRGB_BLOCK
            | vk::Format::BC1_RGBA_UNORM_BLOCK
            | vk::Format::BC1_RGBA_SRGB_BLOCK => 21,
            vk::Format::BC2_UNORM_BLOCK | vk::Format::BC2_SRGB_BLOCK => 22,
            vk::Format::BC3_UNORM_BLOCK | vk::Format::BC3_SRGB_BLOCK => 23,
            vk::Format::BC4_UNORM_BLOCK | vk::Format::BC4_SNORM_BLOCK => 24,
            vk::Format::BC5_UNORM_BLOCK | vk::Format::BC5_SNORM_BLOCK => 25,
            vk::Format::BC6H_UFLOAT_BLOCK | vk::Format::BC6H_SFLOAT_BLOCK => 26,
            vk::Format::BC7_UNORM_BLOCK | vk::Format::BC7_SRGB_BLOCK => 27,
            _ => 0,
        }
    }

    #[derive(Clone)]
    struct TexHandle {
        tex: Arc<VulkanTexture>,
        alt_views: Arc<AltViews>,
        min_uploaded_mip: Arc<AtomicU32>,
        last_used_frame: Arc<AtomicU64>,
        evicted: Arc<AtomicBool>,
        base_mip: u32,
        full_mip_levels: u32,
        is_gpu_target: bool,
        is_a8_unorm: bool,
        can_sample: bool,
        can_storage: bool,
        can_rt: bool,
        can_ds: bool,
        has_stencil: bool,
        mutable_format: bool,
    }

    impl TexHandle {
        #[inline]
        fn from_mirrored(m: &MirroredTex) -> Self {
            Self {
                tex: m.tex.clone(),
                alt_views: m.alt_views.clone(),
                min_uploaded_mip: m.min_uploaded_mip.clone(),
                last_used_frame: m.last_used_frame.clone(),
                evicted: m.evicted.clone(),
                base_mip: m.base_mip,
                full_mip_levels: m.full_mip_levels,
                is_gpu_target: m.is_gpu_target,
                is_a8_unorm: m.is_a8_unorm,
                can_sample: m.can_sample,
                can_storage: m.can_storage,
                can_rt: m.can_rt,
                can_ds: m.can_ds,
                has_stencil: m.has_stencil,
                mutable_format: m.mutable_format,
            }
        }

        #[inline]
        fn is_srv_clamped_tex(&self) -> bool {
            !self.can_rt && !self.can_ds && !self.can_storage && self.full_mip_levels > 1
        }

        /// Returns the minimum uploaded mip in **full-texture mip space** (`>= self.base_mip`).
        #[inline]
        fn srv_clamp_mip(&self) -> u32 {
            if !self.is_srv_clamped_tex() {
                return self.base_mip;
            }
            let full_mips = self.full_mip_levels.max(self.tex.mip_levels).max(1);
            let m = self.min_uploaded_mip.load(Ordering::Acquire);
            let clamped = if m < full_mips { m } else { self.base_mip };
            clamped.max(self.base_mip).min(full_mips - 1)
        }

        fn default_view_type(&self) -> vk::ImageViewType {
            match self.tex.kind {
                TextureKind::Tex1D => vk::ImageViewType::TYPE_1D,
                TextureKind::Tex1DArray => vk::ImageViewType::TYPE_1D_ARRAY,
                TextureKind::Tex2D => vk::ImageViewType::TYPE_2D,
                TextureKind::Tex2DArray => vk::ImageViewType::TYPE_2D_ARRAY,
                TextureKind::Cube => vk::ImageViewType::CUBE,
                TextureKind::CubeArray => vk::ImageViewType::CUBE_ARRAY,
                TextureKind::Tex3D => vk::ImageViewType::TYPE_3D,
            }
        }

        fn get_or_create_view(&self, key: ViewKey) -> Option<vk::ImageView> {
            let def_aspect = if is_depth_format(self.tex.format) {
                vk::ImageAspectFlags::DEPTH.as_raw()
            } else {
                vk::ImageAspectFlags::COLOR.as_raw()
            };
            if key.view_type == self.default_view_type()
                && key.format == self.tex.format
                && key.aspect == def_aspect
                && key.base_mip == 0
                && key.mip_count == self.tex.mip_levels
                && key.base_layer == 0
                && key.layer_count == self.tex.array_layers
                && key.swizzle == 0
            {
                return Some(self.tex.view);
            }
            if key.format != self.tex.format {
                if !self.mutable_format {
                    return None;
                }
                let c0 = format_compat_class(self.tex.format);
                if c0 == 0 || c0 != format_compat_class(key.format) {
                    return None;
                }
            }
            let mut map = self.alt_views.views.lock().ok()?;
            if let Some(&v) = map.get(&key) {
                return Some(v);
            }
            let aspect = vk::ImageAspectFlags::from_raw(key.aspect);
            let range = vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: key.base_mip,
                level_count: key.mip_count,
                base_array_layer: key.base_layer,
                layer_count: key.layer_count,
            };
            let components = if key.swizzle == 0 {
                vk::ComponentMapping::default()
            } else {
                let sw = key.swizzle & 0x0fff;
                let map_ch = |code: u32| match code & 7 {
                    0 => vk::ComponentSwizzle::R,
                    1 => vk::ComponentSwizzle::G,
                    2 => vk::ComponentSwizzle::B,
                    3 => vk::ComponentSwizzle::A,
                    4 => vk::ComponentSwizzle::ZERO,
                    5 => vk::ComponentSwizzle::ONE,
                    _ => vk::ComponentSwizzle::IDENTITY,
                };
                vk::ComponentMapping {
                    r: map_ch(sw),
                    g: map_ch(sw >> 3),
                    b: map_ch(sw >> 6),
                    a: map_ch(sw >> 9),
                }
            };
            let v = self
                .tex
                .create_subresource_view_swizzled(key.view_type, key.format, aspect, range, components)
                .ok()?;
            map.insert(key, v);
            Some(v)
        }

        /// Returns an attachment-compatible single-mip/single-slice `VkImageView` for
        /// `target_fmt` at `(base_mip, base_layer)` (`VK_KHR_dynamic_rendering` requires
        /// `levelCount == 1`).
        fn view_for_rt_sub(
            &self,
            target_fmt: vk::Format,
            base_mip: u32,
            base_layer: u32,
        ) -> Option<vk::ImageView> {
            let max_mips = self.tex.mip_levels.max(1);
            let bm = base_mip.min(max_mips - 1);
            let max_layers = if self.tex.kind == TextureKind::Tex3D {
                (self.tex.depth >> bm).max(1)
            } else {
                self.tex.array_layers.max(1)
            };
            let bl = base_layer.min(max_layers - 1);
            let view_type = if matches!(self.tex.kind, TextureKind::Tex1D | TextureKind::Tex1DArray)
            {
                vk::ImageViewType::TYPE_1D
            } else {
                vk::ImageViewType::TYPE_2D
            };
            let key = ViewKey {
                view_type,
                format: target_fmt,
                aspect: vk::ImageAspectFlags::COLOR.as_raw(),
                base_mip: bm,
                mip_count: 1,
                base_layer: bl,
                layer_count: 1,
                swizzle: 0,
            };
            self.get_or_create_view(key)
        }

        /// Returns a depth-stencil attachment `VkImageView` at `(base_mip, base_layer)`.
        fn view_for_ds_sub(&self, base_mip: u32, base_layer: u32) -> vk::ImageView {
            let max_mips = self.tex.mip_levels.max(1);
            let max_layers = self.tex.array_layers.max(1);
            let bm = base_mip.min(max_mips - 1);
            let bl = base_layer.min(max_layers - 1);
            if bm == 0 && bl == 0 {
                return self.tex.ds_view;
            }
            let aspect = if self.has_stencil {
                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
            } else {
                vk::ImageAspectFlags::DEPTH
            };
            let key = ViewKey {
                view_type: vk::ImageViewType::TYPE_2D,
                format: self.tex.format,
                aspect: aspect.as_raw(),
                base_mip: bm,
                mip_count: 1,
                base_layer: bl,
                layer_count: 1,
                swizzle: 0,
            };
            self.get_or_create_view(key).unwrap_or(self.tex.ds_view)
        }

        /// Returns an SRV `VkImageView` matching a D3D12 `D3D12_SHADER_RESOURCE_VIEW_DESC`
        /// (dimension, mip range, array/cube slices, format alias, and depth vs stencil aspect).
        fn view_for_srv(&self, desc: Option<&[u32; 10]>) -> vk::ImageView {
            let local_mips = self.tex.mip_levels.max(1);
            let full_mips = self.full_mip_levels.max(local_mips).max(1);
            let clamp_up = self.srv_clamp_mip();
            let local_clamp = clamp_up
                .saturating_sub(self.base_mip)
                .min(local_mips - 1);
            let Some(d) = desc else {
                if self.is_a8_unorm || local_clamp > 0 {
                    // DXGI_FORMAT_A8_UNORM is backed by R8_UNORM: expose channel R on A
                    // and ZERO on R/G/B (`0x1000 | (4<<0) | (4<<3) | (4<<6) | (0<<9)`).
                    let swizzle = if self.is_a8_unorm {
                        0x1000 | (4 << 0) | (4 << 3) | (4 << 6) | (0 << 9)
                    } else {
                        0
                    };
                    let key = ViewKey {
                        view_type: self.default_view_type(),
                        format: self.tex.format,
                        aspect: if is_depth_format(self.tex.format) {
                            vk::ImageAspectFlags::DEPTH.as_raw()
                        } else {
                            vk::ImageAspectFlags::COLOR.as_raw()
                        },
                        base_mip: local_clamp,
                        mip_count: (local_mips - local_clamp).max(1),
                        base_layer: 0,
                        layer_count: self.tex.array_layers.max(1),
                        swizzle,
                    };
                    return self.get_or_create_view(key).unwrap_or(self.tex.view);
                }
                return self.tex.view;
            };
            let is_depth = is_depth_format(self.tex.format);
            let raw_fmt = crate::resource::pc_format(d[0]);
            let a8_srv = raw_fmt == 65 || (raw_fmt == 0 && self.is_a8_unorm);
            let plane_slice = match d[1] {
                4 => d[6],
                5 => d[8],
                _ => 0,
            };
            // Stencil-only SRV formats: X32_TYPELESS_G8X24_UINT (22) / X24_TYPELESS_G8_UINT (47),
            // or PlaneSlice == 1 on a depth-stencil texture. (21 is R32_FLOAT_X8X24_TYPELESS = DEPTH!)
            let stencil_srv = self.has_stencil && (plane_slice == 1 || matches!(raw_fmt, 22 | 47));
            let fmt = if is_depth {
                self.tex.format
            } else if raw_fmt != 0 {
                dxgi_to_vk_format(raw_fmt).unwrap_or(self.tex.format)
            } else {
                self.tex.format
            };
            let aspect = if stencil_srv {
                vk::ImageAspectFlags::STENCIL
            } else if is_depth {
                vk::ImageAspectFlags::DEPTH
            } else {
                vk::ImageAspectFlags::COLOR
            };
            let max_layers = self.tex.array_layers.max(1);
            // D3D12_SHADER_RESOURCE_VIEW_DESC layout (40 bytes = [u32; 10]):
            //   d[0] = Format, d[1] = ViewDimension, d[2] = Shader4ComponentMapping,
            //   d[3] = 4-byte alignment padding before the 8-byte-aligned union at d[4]!
            let mip_range = |most_detailed: u32, mip_levels: u32, min_lod_bits: u32| -> (u32, u32) {
                let mut bm = most_detailed.min(full_mips - 1);
                let mut mc = if mip_levels == u32::MAX || mip_levels == 0 {
                    full_mips - bm
                } else {
                    mip_levels.min(full_mips - bm)
                };
                let min_lod = f32::from_bits(min_lod_bits);
                if min_lod.is_finite() && min_lod > 0.0 {
                    let clamp_mip = (min_lod.ceil() as u32).min(full_mips - 1);
                    if clamp_mip > bm {
                        let lost = clamp_mip - bm;
                        bm = clamp_mip;
                        mc = mc.saturating_sub(lost).min(full_mips - bm).max(1);
                    }
                }
                if clamp_up > bm {
                    let lost = clamp_up - bm;
                    bm = clamp_up;
                    mc = mc.saturating_sub(lost).min(full_mips - bm).max(1);
                }
                let local_bm = bm.saturating_sub(self.base_mip).min(local_mips - 1);
                let local_mc = mc.min(local_mips - local_bm).max(1);
                (local_bm, local_mc)
            };
            let is_1d = matches!(self.tex.kind, TextureKind::Tex1D | TextureKind::Tex1DArray);
            let (view_type, base_mip, mip_count, base_layer, layer_count) = match d[1] {
                // D3D12_SRV_DIMENSION_TEXTURE1D (2)
                2 => {
                    let (bm, mc) = mip_range(d[4], d[5], d[6]);
                    let vt = if is_1d {
                        vk::ImageViewType::TYPE_1D
                    } else {
                        self.default_view_type()
                    };
                    (vt, bm, mc, 0, 1)
                }
                // D3D12_SRV_DIMENSION_TEXTURE1DARRAY (3)
                3 => {
                    let (bm, mc) = mip_range(d[4], d[5], d[8]);
                    let bl = d[6].min(max_layers - 1);
                    let lc = if d[7] == u32::MAX || d[7] == 0 {
                        max_layers - bl
                    } else {
                        d[7].min(max_layers - bl)
                    };
                    let vt = if is_1d {
                        vk::ImageViewType::TYPE_1D_ARRAY
                    } else {
                        vk::ImageViewType::TYPE_2D_ARRAY
                    };
                    (vt, bm, mc, bl, lc.max(1))
                }
                // D3D12_SRV_DIMENSION_TEXTURE2D (4)
                4 => {
                    let (bm, mc) = mip_range(d[4], d[5], d[7]);
                    let vt = if is_1d {
                        vk::ImageViewType::TYPE_1D
                    } else {
                        vk::ImageViewType::TYPE_2D
                    };
                    (vt, bm, mc, 0, 1)
                }
                // D3D12_SRV_DIMENSION_TEXTURE2DMS (6)
                6 => (vk::ImageViewType::TYPE_2D, 0, 1, 0, 1),
                // D3D12_SRV_DIMENSION_TEXTURE2DARRAY (5)
                5 => {
                    let (bm, mc) = mip_range(d[4], d[5], d[9]);
                    let bl = d[6].min(max_layers - 1);
                    let lc = if d[7] == u32::MAX || d[7] == 0 {
                        max_layers - bl
                    } else {
                        d[7].min(max_layers - bl)
                    };
                    (vk::ImageViewType::TYPE_2D_ARRAY, bm, mc, bl, lc.max(1))
                }
                // D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY (7)
                7 => {
                    let bl = d[4].min(max_layers - 1);
                    let lc = if d[5] == u32::MAX || d[5] == 0 {
                        max_layers - bl
                    } else {
                        d[5].min(max_layers - bl)
                    };
                    (vk::ImageViewType::TYPE_2D_ARRAY, 0, 1, bl, lc.max(1))
                }
                // D3D12_SRV_DIMENSION_TEXTURE3D (8)
                8 if self.tex.kind == TextureKind::Tex3D => {
                    let (bm, mc) = mip_range(d[4], d[5], d[6]);
                    (vk::ImageViewType::TYPE_3D, bm, mc, 0, 1)
                }
                // D3D12_SRV_DIMENSION_TEXTURECUBE (9)
                9 if max_layers >= 6 && self.tex.width == self.tex.height => {
                    let (bm, mc) = mip_range(d[4], d[5], d[6]);
                    (vk::ImageViewType::CUBE, bm, mc, 0, 6)
                }
                // D3D12_SRV_DIMENSION_TEXTURECUBEARRAY (10)
                10 if max_layers >= 6 && self.tex.width == self.tex.height => {
                    let (bm, mc) = mip_range(d[4], d[5], d[8]);
                    let bl = d[6].min(max_layers.saturating_sub(6));
                    let cubes = d[7].max(1).min((max_layers - bl) / 6).max(1);
                    (vk::ImageViewType::CUBE_ARRAY, bm, mc, bl, cubes * 6)
                }
                _ => (
                    self.default_view_type(),
                    local_clamp,
                    (local_mips - local_clamp).max(1),
                    0,
                    max_layers,
                ),
            };
            // D3D12 `X32_TYPELESS_G8X24_UINT` (22) and `X24_TYPELESS_G8_UINT` (47) (and
            // default-format plane-1 stencil SRVs) deliver the 8-bit stencil value in channel
            // G (1) with R (0) unused, whereas Vulkan `VK_IMAGE_ASPECT_STENCIL_BIT` delivers
            // stencil in channel R (0) and 0 in G (1). Remap D3D12 `G -> R` and `R -> ZERO`
            // before applying `Shader4ComponentMapping` so both default `.g` reads and
            // swizzled `G->R` reads observe the real stencil byte instead of 0.
            let swizzle = if stencil_srv && matches!(raw_fmt, 0 | 19..=22 | 44..=47) {
                let raw_map = if d[2] != 0 { d[2] & 0x0fff } else { 0x0688 };
                let mut remapped = 0u32;
                for ch in 0..4u32 {
                    let src = (raw_map >> (ch * 3)) & 7;
                    let mapped = match src {
                        1 => 0, // D3D12 G (stencil) -> Vulkan R (stencil)
                        0 => 4, // D3D12 R (X24/X32) -> ZERO
                        other => other,
                    };
                    remapped |= mapped << (ch * 3);
                }
                remapped | 0x1000
            } else if a8_srv {
                let raw_map = if d[2] != 0 { d[2] & 0x0fff } else { 0x0688 };
                let mut remapped = 0u32;
                for ch in 0..4u32 {
                    let src = (raw_map >> (ch * 3)) & 7;
                    let mapped = match src {
                        3 => 0,         // D3D12 A -> Vulkan R (backed by R8_UNORM)
                        0 | 1 | 2 => 4, // D3D12 R/G/B -> ZERO
                        other => other,
                    };
                    remapped |= mapped << (ch * 3);
                }
                remapped | 0x1000
            } else if d[2] != 0 && (d[2] & 0x0fff) != 0x0688 {
                (d[2] & 0x0fff) | 0x1000
            } else {
                0
            };
            let key = ViewKey {
                view_type,
                format: fmt,
                aspect: aspect.as_raw(),
                base_mip,
                mip_count,
                base_layer,
                layer_count,
                swizzle,
            };
            self.get_or_create_view(key)
                .or_else(|| {
                    self.get_or_create_view(ViewKey {
                        format: self.tex.format,
                        ..key
                    })
                })
                .unwrap_or(self.tex.view)
        }

        /// Returns a single-mip UAV `VkImageView` matching `D3D12_UNORDERED_ACCESS_VIEW_DESC`.
        fn view_for_uav(&self, desc: Option<&[u32; 10]>) -> vk::ImageView {
            let max_mips = self.tex.mip_levels.max(1);
            let max_layers = self.tex.array_layers.max(1);
            let (fmt, view_type, base_mip, base_layer, layer_count) = if let Some(d) = desc {
                let raw_fmt = crate::resource::pc_format(d[0]);
                let fmt = if raw_fmt != 0 {
                    dxgi_to_vk_format(raw_fmt).unwrap_or(self.tex.format)
                } else {
                    self.tex.format
                };
                let is_1d = matches!(self.tex.kind, TextureKind::Tex1D | TextureKind::Tex1DArray);
                match d[1] {
                    // D3D12_UAV_DIMENSION_TEXTURE1D (2)
                    2 => {
                        let vt = if is_1d {
                            vk::ImageViewType::TYPE_1D
                        } else {
                            self.default_view_type()
                        };
                        (fmt, vt, d[2].min(max_mips - 1), 0, 1)
                    }
                    // D3D12_UAV_DIMENSION_TEXTURE1DARRAY (3)
                    3 => {
                        let bm = d[2].min(max_mips - 1);
                        let bl = d[3].min(max_layers - 1);
                        let lc = if d[4] == u32::MAX || d[4] == 0 {
                            max_layers - bl
                        } else {
                            d[4].min(max_layers - bl)
                        };
                        let vt = if is_1d {
                            vk::ImageViewType::TYPE_1D_ARRAY
                        } else {
                            vk::ImageViewType::TYPE_2D_ARRAY
                        };
                        (fmt, vt, bm, bl, lc.max(1))
                    }
                    // D3D12_UAV_DIMENSION_TEXTURE2D (4)
                    4 => {
                        let vt = if is_1d {
                            vk::ImageViewType::TYPE_1D
                        } else {
                            vk::ImageViewType::TYPE_2D
                        };
                        (fmt, vt, d[2].min(max_mips - 1), 0, 1)
                    }
                    // D3D12_UAV_DIMENSION_TEXTURE2DARRAY (5)
                    5 => {
                        let bm = d[2].min(max_mips - 1);
                        let avail_layers = if self.tex.kind == TextureKind::Tex3D {
                            (self.tex.depth >> bm).max(1)
                        } else {
                            max_layers
                        };
                        let bl = d[3].min(avail_layers - 1);
                        let lc = if d[4] == u32::MAX || d[4] == 0 {
                            avail_layers - bl
                        } else {
                            d[4].min(avail_layers - bl)
                        };
                        (fmt, vk::ImageViewType::TYPE_2D_ARRAY, bm, bl, lc.max(1))
                    }
                    // D3D12_UAV_DIMENSION_TEXTURE3D (8)
                    8 if self.tex.kind == TextureKind::Tex3D => {
                        (fmt, vk::ImageViewType::TYPE_3D, d[2].min(max_mips - 1), 0, 1)
                    }
                    _ => (fmt, self.default_view_type(), 0, 0, max_layers),
                }
            } else {
                (self.tex.format, self.default_view_type(), 0, 0, max_layers)
            };
            let key = ViewKey {
                view_type,
                format: fmt,
                aspect: vk::ImageAspectFlags::COLOR.as_raw(),
                base_mip,
                mip_count: 1,
                base_layer,
                layer_count,
                swizzle: 0,
            };
            self.get_or_create_view(key)
                .or_else(|| {
                    self.get_or_create_view(ViewKey {
                        format: self.tex.format,
                        ..key
                    })
                })
                .unwrap_or(self.tex.view)
        }
    }

    #[inline]
    fn unlink_tex_slot(st: &BridgeState, slot: u32) {
        let idx = (slot as usize) >> 6;
        let bit = 1u64 << (slot & 63);
        if let Some(word) = st.tex_slot_bits.get(idx)
            && (word.load(Ordering::Relaxed) & bit) != 0
            && let Ok(mut ix) = st.tex_slot_index.lock()
        {
            ix.unlink(slot, &st.tex_slot_bits);
        }
    }

    /// Re-encodes all currently bound SRV slots referencing `res_id` after its
    /// `min_uploaded_mip` changed (partial-mip clamp up or higher-mip arrival).
    fn refresh_tex_srv_slots(st: &BridgeState, res_id: usize, th: &TexHandle) {
        let Some(heap) = &st.desc_heap else {
            return;
        };
        if th.evicted.load(Ordering::Acquire) {
            return;
        }
        let srv_layout = if is_depth_format(th.tex.format) {
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        let mut refreshed = 0u64;
        if let Ok(ix) = st.tex_slot_index.lock()
            && let Some(slots) = ix.tex_to_slots.get(&res_id)
        {
            if th.evicted.load(Ordering::Acquire) {
                return;
            }
            for &slot in slots {
                if slot >= heap.slot_count {
                    continue;
                }
                let saved_desc = ix
                    .slot_to_tex
                    .get(&slot)
                    .filter(|&&(r, _)| r == res_id)
                    .and_then(|&(_, d)| d);
                let img_view = th.view_for_srv(saved_desc.as_ref());
                if write_cached_image_slot(heap, th, slot, img_view, srv_layout, false) {
                    refreshed += 1;
                }
            }
        }
        if refreshed > 0 {
            let total = st.tex_mip_refreshes.fetch_add(refreshed, Ordering::Relaxed) + refreshed;
            static REFRESH_LOG: AtomicU64 = AtomicU64::new(0);
            if REFRESH_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    res_id = format_args!("{res_id:#x}"),
                    min_mip = th.min_uploaded_mip.load(Ordering::Relaxed),
                    mips = th.tex.mip_levels,
                    refreshed,
                    total,
                    "[victory-vulkan] refreshed partial-mip SRV slots"
                );
            }
        }
    }

    /// Evicts oldest idle **unbound** `non_rt` Vulkan textures to free at least `need_bytes`
    /// (batched to >= 64 MiB): Tier 1 (unbound, age >= 16 frames) and Tier 2 (unbound, age >= 2).
    ///
    /// Plan A Fase 1: NEVER evict textures that still have live bindless descriptor slots!
    /// Under `VICTORY_VK_BYPASS_D3D12=1`, `crate::sampled` (`u251`) is not active, so writing
    /// NULL to a bound descriptor slot permanently blacks out active character skin and posters.
    /// Instead, VRAM residency of streamed textures is governed natively by the title via
    /// `VICTORY_STREAM_BUDGET_MB` (`stream_budget.rs`), while this function stays as an
    /// unbound-only backstop.
    fn evict_lru_non_rt_textures(st: &BridgeState, need_bytes: u64) -> u64 {
        let target = need_bytes.max(64 << 20);
        let cur_frame = st.vk_presents_ok.load(Ordering::Relaxed);
        // Backoff: if a scan in this same frame already freed 0 bytes, avoid re-scanning
        // 15k+ textures on every subsequent texture creation in the same frame.
        static LAST_EMPTY_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        if LAST_EMPTY_FRAME.load(Ordering::Relaxed) == cur_frame {
            return 0;
        }
        let mut candidates: Vec<(usize, u64, u64)> = Vec::new();
        if let Ok(texs) = st.textures.read() {
            candidates.reserve(texs.len() / 2);
            for (&res_id, m) in texs.iter() {
                if !m.is_gpu_target {
                    let last = m.last_used_frame.load(Ordering::Relaxed);
                    if cur_frame.saturating_sub(last) >= 2 {
                        candidates.push((res_id, last, m.bytes));
                    }
                }
            }
        }
        if candidates.is_empty() {
            return 0;
        }
        let mut tier1: Vec<(usize, u64, u64)> = Vec::new();
        let mut tier2: Vec<(usize, u64, u64)> = Vec::new();
        if let Ok(ix) = st.tex_slot_index.lock() {
            for c in candidates {
                if ix.tex_to_slots.contains_key(&c.0) {
                    continue;
                }
                let age = cur_frame.saturating_sub(c.1);
                if age >= 16 {
                    tier1.push(c);
                } else if age >= 2 {
                    tier2.push(c);
                }
            }
        } else {
            return 0;
        }
        tier1.sort_unstable_by_key(|&(_, last, _)| last);
        tier2.sort_unstable_by_key(|&(_, last, _)| last);

        let mut removed_list: Vec<(usize, MirroredTex)> = Vec::new();
        let mut freed = 0u64;
        if let Ok(mut texs) = st.textures.write() {
            for (min_age, list) in [(16u64, &tier1), (2u64, &tier2)] {
                if freed >= target {
                    break;
                }
                for &(res_id, _, _) in list {
                    if freed >= target {
                        break;
                    }
                    let should_remove = texs.get(&res_id).is_some_and(|m| {
                        !m.is_gpu_target
                            && cur_frame.saturating_sub(m.last_used_frame.load(Ordering::Relaxed))
                                >= min_age
                    });
                    if should_remove && let Some(removed) = texs.remove(&res_id) {
                        removed.evicted.store(true, Ordering::Release);
                        st.tex_bytes_live
                            .fetch_sub(removed.bytes, Ordering::Relaxed);
                        st.non_rt_tex_bytes_live
                            .fetch_sub(removed.bytes, Ordering::Relaxed);
                        freed += removed.bytes;
                        removed_list.push((res_id, removed));
                    }
                }
            }
        }
        if removed_list.is_empty() {
            LAST_EMPTY_FRAME.store(cur_frame, Ordering::Relaxed);
            return 0;
        }
        let evicted_ids: Vec<usize> = removed_list.iter().map(|&(res_id, _)| res_id).collect();
        let seq = st.last_submit_seq.load(Ordering::Acquire).saturating_add(64);
        let count = removed_list.len() as u64;
        if let Ok(mut retire) = st.retire_texs.lock() {
            for (_, removed) in removed_list {
                retire.push((seq, removed));
            }
        }
        if let Ok(mut guard) = st.cmd_ring.try_lock()
            && let Some(rs) = guard.as_mut()
        {
            for &res_id in &evicted_ids {
                rs.tex_layouts.remove(&res_id);
            }
        }
        // All `BridgeState` locks released: notify `texture` non-blockingly so any
        // unbound evicted texture re-uploads cleanly if the title ever binds it again.
        for res_id in evicted_ids {
            crate::texture::try_mark_vk_evicted(res_id);
        }
        let total = st.tex_evictions.fetch_add(count, Ordering::Relaxed) + count;
        static EVICT_LOG: AtomicU64 = AtomicU64::new(0);
        let batch_n = EVICT_LOG.fetch_add(1, Ordering::Relaxed) + 1;
        if batch_n <= 8 || batch_n.is_power_of_two() {
            tracing::info!(
                batch_n,
                count,
                bound_evicted = 0usize,
                freed_mb = freed >> 20,
                total_evicted = total,
                non_rt_mb = st.non_rt_tex_bytes_live.load(Ordering::Relaxed) >> 20,
                "[victory-vulkan] LRU evicted idle unbound non_rt textures"
            );
        }
        freed
    }

    /// Clamps a requested coarse `base_mip` so the resulting `VkImage` mip-0 extent
    /// stays block-aligned for BC1–BC7 compressed formats.
    #[inline]
    fn clamp_base_mip(width: u32, height: u32, full_mips: u32, vk_fmt: vk::Format, want_base: u32) -> u32 {
        if want_base == 0 || full_mips <= 1 {
            return 0;
        }
        let (block, _) = format_block_dim(vk_fmt);
        let block = block.max(1);
        let mut base = want_base.min(full_mips - 1);
        while base > 0 {
            let w = width >> base;
            let h = height >> base;
            if w >= block && h >= block && w.is_multiple_of(block) && h.is_multiple_of(block) {
                break;
            }
            base -= 1;
        }
        base
    }

    /// Lazily materializes a real `VulkanTexture` on first shader view, clear, draw, or present,
    /// bounded by `VICTORY_VK_MAX_TEX_MB` (with `+256 MiB` priority headroom for render/depth targets).
    fn materialize_texture(st: &BridgeState, res_id: usize, priority_rt: bool) -> Option<TexHandle> {
        materialize_texture_at(st, res_id, priority_rt, 0, false)
    }

    /// Coarse-mip-aware materializer (Plan A Fase 3B): for streamed `non_rt` 2D single-layer
    /// textures, allocates the `VkImage` starting at `hint_base_mip` (`16x–64x` VRAM savings when
    /// only coarse mips are resident) and promotes cleanly to a finer `base_mip` when `promote`
    /// is true (during `on_texture_uploaded_with`) and a finer mip arrives.
    fn materialize_texture_at(
        st: &BridgeState,
        res_id: usize,
        priority_rt: bool,
        hint_base_mip: u32,
        promote: bool,
    ) -> Option<TexHandle> {
        if res_id == 0 {
            return None;
        }
        let cur_frame = st.vk_presents_ok.load(Ordering::Relaxed);
        if let Ok(texs) = st.textures.read()
            && let Some(m) = texs.get(&res_id)
        {
            if m.last_used_frame.load(Ordering::Relaxed) != cur_frame {
                m.last_used_frame.store(cur_frame, Ordering::Relaxed);
            }
            if !promote || m.base_mip <= hint_base_mip {
                return Some(TexHandle::from_mirrored(m));
            }
        }
        let meta = st.tex_meta.read().ok()?.get(&res_id).copied()?;
        // Apply console format stand-ins (`118..=120 -> 45..=47` depth, and `86/115/67` RT/UAV stand-ins).
        let allow_dsv = (meta.flags & 0x2) != 0;
        let is_rt_or_uav = (meta.flags & (0x1 | 0x4)) != 0;
        let mut dxgi_fmt = crate::resource::pc_format(meta.dxgi_format);
        if is_rt_or_uav {
            dxgi_fmt = crate::resource::target_format(dxgi_fmt);
        }
        let is_a8_unorm = dxgi_fmt == 65;
        let vk_fmt = if allow_dsv {
            match dxgi_fmt {
                39 => vk::Format::D32_SFLOAT,
                53 => vk::Format::D16_UNORM,
                19 => vk::Format::D32_SFLOAT_S8_UINT,
                44 => vk::Format::D24_UNORM_S8_UINT,
                other => dxgi_to_vk_format(other)?,
            }
        } else {
            dxgi_to_vk_format(dxgi_fmt)?
        };
        let (kind, depth, layers) = match meta.dimension {
            4 => (TextureKind::Tex3D, meta.depth_or_array.max(1), 1),
            3 if meta.depth_or_array > 1 => (TextureKind::Tex2DArray, 1, meta.depth_or_array),
            3 => (TextureKind::Tex2D, 1, 1),
            2 if meta.depth_or_array > 1 => (TextureKind::Tex1DArray, 1, meta.depth_or_array),
            2 => (TextureKind::Tex1D, 1, 1),
            _ => return None,
        };
        let max_dim = meta.width.max(meta.height).max(depth).max(1);
        let max_mips = 32 - max_dim.leading_zeros();
        // D3D12 `MipLevels == 0` requests the full mip chain down to 1x1.
        let full_mips = if meta.mip_levels == 0 {
            max_mips
        } else {
            meta.mip_levels.clamp(1, max_mips)
        };

        let is_gpu_target = priority_rt
            || (meta.flags & 0x7) != 0
            || meta.dimension == 2
            || meta.dimension == 4
            || layers > 1;
        let base_mip = if !is_gpu_target
            && kind == TextureKind::Tex2D
            && layers == 1
            && full_mips > 1
            && meta.sample_count <= 1
        {
            clamp_base_mip(meta.width, meta.height, full_mips, vk_fmt, hint_base_mip)
        } else {
            0
        };
        let alloc_w = (meta.width >> base_mip).max(1);
        let alloc_h = (meta.height >> base_mip).max(1);
        let alloc_mips = (full_mips - base_mip).max(1);
        let est_bytes = estimate_tex_bytes(alloc_w, alloc_h, depth, layers, alloc_mips, vk_fmt);
        let existing_bytes = if promote {
            st.textures
                .read()
                .ok()
                .and_then(|t| t.get(&res_id).map(|m| (m.base_mip, m.bytes)))
        } else {
            None
        };
        if let Some((old_base, _)) = existing_bytes
            && old_base <= base_mip
        {
            return st
                .textures
                .read()
                .ok()
                .and_then(|t| t.get(&res_id).map(TexHandle::from_mirrored));
        }
        let delta_bytes = existing_bytes.map_or(est_bytes, |(_, old_b)| est_bytes.saturating_sub(old_b));
        let log_cap_drop = |kind: &'static str, used_bytes: u64, cap_bytes: u64| {
            let n = st.tex_cap_drops.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(
                    n,
                    kind,
                    w = alloc_w,
                    h = alloc_h,
                    base_mip,
                    dxgi = meta.dxgi_format,
                    est_mb = est_bytes >> 20,
                    live_mb = st.tex_bytes_live.load(Ordering::Relaxed) >> 20,
                    non_rt_mb = used_bytes >> 20,
                    cap_mb = cap_bytes >> 20,
                    "[victory-vulkan] dropping texture exceeding cap"
                );
            }
        };
        if priority_rt {
            let live = st.tex_bytes_live.load(Ordering::Relaxed);
            let cap = st.max_tex_bytes.saturating_add(2560 << 20).max(3584 << 20);
            if live.saturating_add(delta_bytes) > cap {
                log_cap_drop("priority_rt", st.non_rt_tex_bytes_live.load(Ordering::Relaxed), cap);
                return None;
            }
        } else if is_gpu_target {
            let live = st.tex_bytes_live.load(Ordering::Relaxed);
            let cap = st.max_tex_bytes.saturating_add(2048 << 20).max(3072 << 20);
            if live.saturating_add(delta_bytes) > cap {
                log_cap_drop("gpu_target", st.non_rt_tex_bytes_live.load(Ordering::Relaxed), cap);
                return None;
            }
        } else {
            let mut non_rt = st.non_rt_tex_bytes_live.load(Ordering::Relaxed);
            if non_rt.saturating_add(delta_bytes) > st.max_tex_bytes {
                let need = non_rt.saturating_add(delta_bytes) - st.max_tex_bytes;
                evict_lru_non_rt_textures(st, need);
                non_rt = st.non_rt_tex_bytes_live.load(Ordering::Relaxed);
                if non_rt.saturating_add(delta_bytes) > st.max_tex_bytes {
                    if existing_bytes.is_some() {
                        // Promotion refused under cap: keep existing coarse texture intact!
                        return st
                            .textures
                            .read()
                            .ok()
                            .and_then(|t| t.get(&res_id).map(TexHandle::from_mirrored));
                    }
                    log_cap_drop("non_rt", non_rt, st.max_tex_bytes);
                    return None;
                }
            }
        }

        // Query exact optimal-tiling format features from the physical device so every
        // usage flag is 100% valid on the GPU driver (zero invalid vkCreateImage calls).
        let fmt_props = unsafe {
            st.backend
                .device
                .instance
                .get_physical_device_format_properties(st.backend.device.physical_device, vk_fmt)
        };
        let feat = fmt_props.optimal_tiling_features;
        let mut usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let mut can_sample = false;
        let mut can_storage = false;
        let mut can_rt = false;
        let mut can_ds = false;
        let has_stencil = has_stencil_aspect(vk_fmt);
        if is_depth_format(vk_fmt) {
            if feat.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
                usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
                can_ds = true;
            }
            if (meta.flags & 0x8) == 0 && feat.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
                usage |= vk::ImageUsageFlags::SAMPLED;
                can_sample = true;
            }
        } else {
            if (meta.flags & 0x1) != 0 && feat.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
                usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
                can_rt = true;
            }
            if (meta.flags & 0x4) != 0 && feat.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
                usage |= vk::ImageUsageFlags::STORAGE;
                can_storage = true;
            }
            if (meta.flags & 0x8) == 0 && feat.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
                usage |= vk::ImageUsageFlags::SAMPLED;
                can_sample = true;
            }
        }
        if !can_sample && !can_storage && !can_rt && !can_ds {
            return None;
        }
        let samples = match meta.sample_count {
            2 => vk::SampleCountFlags::TYPE_2,
            4 => vk::SampleCountFlags::TYPE_4,
            8 => vk::SampleCountFlags::TYPE_8,
            _ => vk::SampleCountFlags::TYPE_1,
        };
        let mutable_format = !is_depth_format(vk_fmt) && format_compat_class(vk_fmt) != 0;
        let desc = TextureDesc {
            kind,
            width: alloc_w,
            height: alloc_h,
            depth,
            mip_levels: alloc_mips,
            array_layers: layers,
            format: vk_fmt,
            usage,
            samples,
            mutable_format,
        };
        let mut texs = st.textures.write().ok()?;
        let mut promoting_info: Option<(u64, u32, u32, bool)> = None;
        if let Some(existing) = texs.get(&res_id) {
            if existing.last_used_frame.load(Ordering::Relaxed) != cur_frame {
                existing.last_used_frame.store(cur_frame, Ordering::Relaxed);
            }
            if !promote || existing.base_mip <= base_mip {
                return Some(TexHandle::from_mirrored(existing));
            }
            promoting_info = Some((
                existing.bytes,
                existing.base_mip,
                existing.min_uploaded_mip.load(Ordering::Acquire),
                existing.is_gpu_target,
            ));
        }
        match VulkanTexture::new(st.backend.device.clone(), &desc) {
            Ok(tex) => {
                let arc = Arc::new(tex);
                let alt_views = Arc::new(AltViews {
                    dev: st.backend.device.clone(),
                    views: Mutex::new(HashMap::new()),
                    default_srv_desc: OnceLock::new(),
                    desc_cache: RwLock::new(HashMap::new()),
                });
                // Preserve `old_min_mip` across promotion because existing coarse mips
                // (`old_base..full_mips`) are copied on the GPU from `old_tex` -> `new_tex`
                // before any new upload or draw reads `new_tex`.
                let init_min_mip = if let Some((_, _, old_min_mip, _)) = promoting_info {
                    old_min_mip
                } else if !can_rt && !can_ds && !can_storage && full_mips > 1 {
                    u32::MAX
                } else {
                    0
                };
                let min_uploaded_mip = Arc::new(AtomicU32::new(init_min_mip));
                let last_used_frame = Arc::new(AtomicU64::new(cur_frame));
                let evicted = Arc::new(AtomicBool::new(false));
                if let Some((old_bytes, _, _, old_is_gpu_target)) = promoting_info {
                    if est_bytes >= old_bytes {
                        st.tex_bytes_live
                            .fetch_add(est_bytes - old_bytes, Ordering::Relaxed);
                    } else {
                        st.tex_bytes_live
                            .fetch_sub(old_bytes - est_bytes, Ordering::Relaxed);
                    }
                    match (old_is_gpu_target, is_gpu_target) {
                        (false, false) => {
                            if est_bytes >= old_bytes {
                                st.non_rt_tex_bytes_live
                                    .fetch_add(est_bytes - old_bytes, Ordering::Relaxed);
                            } else {
                                st.non_rt_tex_bytes_live
                                    .fetch_sub(old_bytes - est_bytes, Ordering::Relaxed);
                            }
                        }
                        (false, true) => {
                            st.non_rt_tex_bytes_live
                                .fetch_sub(old_bytes, Ordering::Relaxed);
                        }
                        (true, false) => {
                            st.non_rt_tex_bytes_live
                                .fetch_add(est_bytes, Ordering::Relaxed);
                        }
                        (true, true) => {}
                    }
                } else {
                    st.tex_created_ok.fetch_add(1, Ordering::Relaxed);
                    st.tex_bytes_live.fetch_add(est_bytes, Ordering::Relaxed);
                    if !is_gpu_target {
                        st.non_rt_tex_bytes_live
                            .fetch_add(est_bytes, Ordering::Relaxed);
                    }
                }
                let mirrored = MirroredTex {
                    tex: arc,
                    alt_views,
                    min_uploaded_mip,
                    last_used_frame,
                    evicted,
                    bytes: est_bytes,
                    base_mip,
                    full_mip_levels: full_mips,
                    is_gpu_target,
                    is_a8_unorm,
                    can_sample,
                    can_storage,
                    can_rt,
                    can_ds,
                    has_stencil,
                    mutable_format,
                };
                let handle = TexHandle::from_mirrored(&mirrored);
                // Preserve the ENTIRE displaced `MirroredTex` (both `VkImage` AND `alt_views`
                // `VkImageView`s!) and mark it evicted BEFORE dropping `texs` so no concurrent
                // `on_descriptor_view` can write a retiring descriptor back into Set 0 and no
                // live `VkImageView` is destroyed while GPU warps are still sampling it!
                let old_mirrored = texs.insert(res_id, mirrored);
                if let Some(ref old) = old_mirrored {
                    old.evicted.store(true, Ordering::Release);
                }
                // Drop `texs` write lock before acquiring `cmd_ring`, `retire_texs`, or `tex_slot_index`.
                drop(texs);
                if let Some((_, old_base, old_min_mip, _)) = promoting_info {
                    let seq = st.last_submit_seq.load(Ordering::Acquire).saturating_add(64);
                    let old_src_tex = old_mirrored.as_ref().map(|o| o.tex.clone());
                    if let Some(old) = old_mirrored
                        && let Ok(mut retire) = st.retire_texs.lock()
                    {
                        retire.push((seq, old));
                    }
                    if let Ok(mut guard) = st.cmd_ring.lock()
                        && let Some(rs) = guard.as_mut()
                    {
                        // Retarget any still-staged coarse uploads directly into the promoted
                        // `new_tex` at their shifted mip levels so ZERO pending mips are lost!
                        // Lock order: `cmd_ring -> tex_staging` (leaf).
                        if let Ok(mut pool) = st.tex_staging.lock() {
                            for u in &mut pool.pending_uploads {
                                if u.res_id == res_id
                                    && u.tex.image != handle.tex.image
                                    && u.full_mip >= base_mip
                                {
                                    u.tex = handle.tex.clone();
                                    u.mip_level = u.full_mip - base_mip;
                                }
                            }
                        }
                        let old_layout = rs.tex_layouts.remove(&res_id);
                        // Collapse chained promotions (`6 -> 3 -> 0`) or schedule a GPU
                        // `vkCmdCopyImage` preserving every already-uploaded coarse mip tail
                        // (`old_base..full_mips`) from `old_tex` into `new_tex`.
                        if let Some(prev) =
                            rs.pending_promotes.iter_mut().find(|p| p.res_id == res_id)
                        {
                            prev.dst_tex = handle.tex.clone();
                            prev.new_base = base_mip;
                            st.tex_promotes_pending.store(true, Ordering::Release);
                        } else if let Some(src_tex) = old_src_tex
                            && let Some(src_layout) = old_layout
                            && src_layout != vk::ImageLayout::UNDEFINED
                        {
                            let start_full_mip = if old_min_mip < full_mips {
                                old_min_mip.max(old_base)
                            } else {
                                old_base
                            };
                            rs.pending_promotes.push(PendingPromoteCopy {
                                res_id,
                                src_tex,
                                dst_tex: handle.tex.clone(),
                                src_layout,
                                old_base,
                                new_base: base_mip,
                                start_full_mip,
                                full_mips,
                            });
                            st.tex_promotes_pending.store(true, Ordering::Release);
                        }
                    }
                    refresh_tex_srv_slots(st, res_id, &handle);
                    static PROMOTED: AtomicU64 = AtomicU64::new(0);
                    let pn = PROMOTED.fetch_add(1, Ordering::Relaxed) + 1;
                    if pn <= 8 || pn.is_power_of_two() {
                        tracing::info!(
                            pn,
                            res_id = format_args!("{res_id:#x}"),
                            old_base,
                            new_base = base_mip,
                            alloc_w,
                            alloc_h,
                            non_rt_mb = st.non_rt_tex_bytes_live.load(Ordering::Relaxed) >> 20,
                            "[victory-vulkan] promoted coarse-mip texture to finer VkImage"
                        );
                    }
                } else if base_mip > 0 {
                    static COARSE_ALLOC: AtomicU64 = AtomicU64::new(0);
                    let cn = COARSE_ALLOC.fetch_add(1, Ordering::Relaxed) + 1;
                    if cn <= 8 || cn.is_power_of_two() {
                        tracing::info!(
                            cn,
                            res_id = format_args!("{res_id:#x}"),
                            full_w = meta.width,
                            full_h = meta.height,
                            base_mip,
                            alloc_w,
                            alloc_h,
                            non_rt_mb = st.non_rt_tex_bytes_live.load(Ordering::Relaxed) >> 20,
                            "[victory-vulkan] allocated coarse-mip VkImage (VRAM saved)"
                        );
                    }
                }
                if can_storage
                    && !is_depth_format(vk_fmt)
                    && let Ok(mut pend) = st.pending_uav_inits.lock()
                {
                    pend.push(res_id);
                    st.pending_uav_inits_flag.store(true, Ordering::Release);
                }
                Some(handle)
            }
            Err(e) => {
                let errs = st.tex_created_err.fetch_add(1, Ordering::Relaxed);
                if errs < 8 {
                    tracing::warn!(
                        dxgi = meta.dxgi_format,
                        ?vk_fmt,
                        w = alloc_w,
                        h = alloc_h,
                        base_mip,
                        error = %format!("{e:#}"),
                        "[victory-vulkan] VulkanTexture::new failed"
                    );
                }
                if promoting_info.is_some() {
                    // Keep the existing coarse texture on transient allocation failure.
                    return texs.get(&res_id).map(TexHandle::from_mirrored);
                }
                // Drop `texs` write lock before acquiring `tex_meta` write lock (consistent lock order).
                drop(texs);
                if let Ok(mut meta_map) = st.tex_meta.write() {
                    meta_map.remove(&res_id);
                }
                None
            }
        }
    }

    fn make_twin_handle(
        st: &BridgeState,
        width: u32,
        height: u32,
        mip_levels: u32,
        array_layers: u32,
        format: vk::Format,
    ) -> Option<TexHandle> {
        let desc = TextureDesc {
            kind: if array_layers > 1 {
                TextureKind::Tex2DArray
            } else {
                TextureKind::Tex2D
            },
            width,
            height,
            depth: 1,
            mip_levels: mip_levels.max(1),
            array_layers: array_layers.max(1),
            format,
            usage: vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            samples: vk::SampleCountFlags::TYPE_1,
            mutable_format: true,
        };
        let tex = VulkanTexture::new(st.backend.device.clone(), &desc).ok()?;
        let alt_views = Arc::new(AltViews {
            dev: st.backend.device.clone(),
            views: Mutex::new(HashMap::new()),
            default_srv_desc: OnceLock::new(),
            desc_cache: RwLock::new(HashMap::new()),
        });
        Some(TexHandle {
            tex: Arc::new(tex),
            alt_views,
            min_uploaded_mip: Arc::new(AtomicU32::new(0)),
            last_used_frame: Arc::new(AtomicU64::new(0)),
            evicted: Arc::new(AtomicBool::new(false)),
            base_mip: 0,
            full_mip_levels: mip_levels.max(1),
            is_gpu_target: true,
            is_a8_unorm: false,
            can_sample: true,
            can_storage: true,
            can_rt: false,
            can_ds: false,
            has_stencil: false,
            mutable_format: true,
        })
    }

    /// Lazily allocates colour-format UAV twins (`R16_UNORM`/`R32_SFLOAT` depth +
    /// optional `R8_UINT` stencil) for a depth/depth-stencil texture written by
    /// compute shaders (such as tiled deferred material classification).
    fn get_or_create_depth_twins(
        st: &BridgeState,
        res_id: usize,
        th: &TexHandle,
    ) -> Option<DepthUavTwins> {
        if let Ok(twins) = st.depth_twins.read()
            && let Some(existing) = twins.get(&res_id)
        {
            return Some(existing.clone());
        }
        let raw_dxgi = st
            .tex_meta
            .read()
            .ok()
            .and_then(|m| m.get(&res_id).map(|meta| meta.dxgi_format))
            .unwrap_or(0);
        let depth_fmt = if (118..=120).contains(&raw_dxgi)
            || (53..=55).contains(&raw_dxgi)
            || th.tex.format == vk::Format::D16_UNORM
        {
            vk::Format::R16_UNORM
        } else {
            vk::Format::R32_SFLOAT
        };
        let depth_twin = make_twin_handle(
            st,
            th.tex.width,
            th.tex.height,
            th.tex.mip_levels,
            th.tex.array_layers,
            depth_fmt,
        )?;
        let stencil_twin = if th.has_stencil {
            make_twin_handle(
                st,
                th.tex.width,
                th.tex.height,
                th.tex.mip_levels,
                th.tex.array_layers,
                vk::Format::R8_UINT,
            )
        } else {
            None
        };
        let created = DepthUavTwins {
            depth_twin,
            stencil_twin,
            depth_uav_bound: Arc::new(AtomicBool::new(false)),
            stencil_uav_bound: Arc::new(AtomicBool::new(false)),
        };
        let mut map = st.depth_twins.write().ok()?;
        let entry = map.entry(res_id).or_insert_with(|| created.clone());
        Some(entry.clone())
    }

    /// Synchronizes compute-written depth/stencil UAV twins back into the real
    /// Vulkan depth-stencil attachment image so subsequent hardware depth/stencil
    /// tests (e.g. tiled deferred lighting) observe the freshly written planes.
    fn sync_depth_uav_twins(
        st: &BridgeState,
        rec: &mut CommandRecorder<'_>,
        layouts: &mut HashMap<usize, vk::ImageLayout>,
        depth_uav_syncs: &[(usize, TexHandle, DepthUavTwins)],
        stencil_scratch: Option<(vk::Buffer, usize)>,
    ) {
        if depth_uav_syncs.is_empty() {
            return;
        }
        let raw = &st.backend.device.device;
        for (tid, depth_th, twins) in depth_uav_syncs {
            if let Some(diag) = &st.diag {
                let db = twins.depth_uav_bound.load(Ordering::Relaxed);
                let sb = twins.stencil_uav_bound.load(Ordering::Relaxed);
                diag.log_once(
                    format!("depth_twin:{}:{}:{}x{}", db, sb, depth_th.tex.width, depth_th.tex.height),
                    &format!(
                        "depth_uav_sync res={tid:#x} {}x{} fmt={:?} depth_bound={db} stencil_bound={sb}",
                        depth_th.tex.width, depth_th.tex.height, depth_th.tex.format
                    ),
                );
            }
            let depth_key = *tid | 1;
            let stencil_key = *tid | 2;
            let extent = vk::Extent2D {
                width: depth_th.tex.width,
                height: depth_th.tex.height,
            };
            if twins.depth_uav_bound.load(Ordering::Relaxed) {
                transition_tex(
                    rec,
                    layouts,
                    depth_key,
                    &twins.depth_twin.tex,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
                transition_tex(
                    rec,
                    layouts,
                    *tid,
                    &depth_th.tex,
                    vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                );
                if let Ok(mut guard) = st.depth_blitter.lock() {
                    if guard.is_none() {
                        match DepthPlaneBlitter::new(st.backend.device.clone()) {
                            Ok(b) => *guard = Some(b),
                            Err(e) => {
                                tracing::warn!(
                                    error = %format!("{e:#}"),
                                    "[victory-vulkan] DepthPlaneBlitter::new failed"
                                );
                            }
                        }
                    }
                    if let Some(blitter) = guard.as_mut()
                        && let Err(e) = blitter.record_blit_depth(
                            rec,
                            twins.depth_twin.tex.view,
                            depth_th.tex.ds_view,
                            depth_th.tex.format,
                            depth_th.has_stencil,
                            extent,
                        )
                    {
                        static BLIT_ERR: AtomicU64 = AtomicU64::new(0);
                        if BLIT_ERR.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::warn!(
                                error = %format!("{e:#}"),
                                "[victory-vulkan] record_blit_depth failed"
                            );
                        }
                    }
                }
                rec.memory_barrier(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                );
                transition_tex(
                    rec,
                    layouts,
                    depth_key,
                    &twins.depth_twin.tex,
                    vk::ImageLayout::GENERAL,
                );
            }
            if depth_th.has_stencil
                && twins.stencil_uav_bound.load(Ordering::Relaxed)
                && let Some(st_twin) = &twins.stencil_twin
                && let Some((sc_buf, sc_cap)) = stencil_scratch
            {
                let bytes = (depth_th.tex.width as usize).saturating_mul(depth_th.tex.height as usize);
                if bytes > 0 && bytes <= sc_cap {
                    transition_tex(
                        rec,
                        layouts,
                        stencil_key,
                        &st_twin.tex,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    );
                    transition_tex(
                        rec,
                        layouts,
                        *tid,
                        &depth_th.tex,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    );
                    let src_region = vk::BufferImageCopy::default()
                        .buffer_offset(0)
                        .buffer_row_length(0)
                        .buffer_image_height(0)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .mip_level(0)
                                .base_array_layer(0)
                                .layer_count(1),
                        )
                        .image_extent(vk::Extent3D {
                            width: depth_th.tex.width,
                            height: depth_th.tex.height,
                            depth: 1,
                        });
                    let dst_region = vk::BufferImageCopy::default()
                        .buffer_offset(0)
                        .buffer_row_length(0)
                        .buffer_image_height(0)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::STENCIL)
                                .mip_level(0)
                                .base_array_layer(0)
                                .layer_count(1),
                        )
                        .image_extent(vk::Extent3D {
                            width: depth_th.tex.width,
                            height: depth_th.tex.height,
                            depth: 1,
                        });
                    unsafe {
                        raw.cmd_copy_image_to_buffer(
                            rec.raw(),
                            st_twin.tex.image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            sc_buf,
                            &[src_region],
                        );
                    }
                    rec.memory_barrier(
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_READ,
                    );
                    unsafe {
                        raw.cmd_copy_buffer_to_image(
                            rec.raw(),
                            sc_buf,
                            depth_th.tex.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[dst_region],
                        );
                    }
                    rec.memory_barrier(
                        vk::PipelineStageFlags2::TRANSFER,
                        vk::AccessFlags2::TRANSFER_WRITE,
                        vk::PipelineStageFlags2::ALL_COMMANDS,
                        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                    );
                    transition_tex(
                        rec,
                        layouts,
                        stencil_key,
                        &st_twin.tex,
                        vk::ImageLayout::GENERAL,
                    );
                }
            }
            if depth_th.can_sample {
                transition_tex(
                    rec,
                    layouts,
                    *tid,
                    &depth_th.tex,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                );
            }
        }
    }

    /// Probes (in `shadow` mode) or initializes (`vulkan` mode) a native Win32
    /// `VK_KHR_win32_surface` + `VulkanSwapchain` on the game's live `HWND`.
    pub(crate) fn on_window_ready(hwnd: *mut c_void, width: u32, height: u32) {
        let Some(st) = get() else {
            return;
        };
        if hwnd.is_null() || !st.backend.device.caps.has_win32_surface {
            return;
        }
        // SAFETY: querying our own module's HINSTANCE.
        let hinstance = unsafe { GetModuleHandleW(None) }
            .map(|h| h.0 as isize)
            .unwrap_or(0);
        let hwnd_raw = hwnd as isize;
        let dev = &st.backend.device;
        match mode() {
            Mode::Shadow => {
                if st.hwnd_surface_ok.load(Ordering::Relaxed) {
                    return;
                }
                // SAFETY: `hwnd` is the live window just verified by the presenter.
                match unsafe { VulkanSwapchain::probe_win32_surface(dev, hinstance, hwnd_raw) } {
                    Ok(probe) => {
                        if probe.supported {
                            st.hwnd_surface_ok.store(true, Ordering::Relaxed);
                        }
                        tracing::info!(
                            supported = probe.supported,
                            width,
                            height,
                            extent = ?(probe.current_extent.width, probe.current_extent.height),
                            formats = probe.format_count,
                            present_modes = ?probe.present_modes,
                            "[victory-vulkan] Win32 HWND surface verified"
                        );
                    }
                    Err(e) => {
                        tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan] Win32 HWND surface probe failed");
                    }
                }
            }
            Mode::Vulkan => {
                let mut sc_slot = st.swapchain.lock().unwrap_or_else(|e| e.into_inner());
                if sc_slot.is_none() {
                    // SAFETY: live HWND outlives the swapchain.
                    match unsafe {
                        VulkanSwapchain::from_win32(dev.clone(), hinstance, hwnd_raw, width, height)
                    } {
                        Ok(sc) => {
                            st.hwnd_surface_ok.store(true, Ordering::Relaxed);
                            tracing::info!(
                                format = ?sc.format,
                                width = sc.extent.width,
                                height = sc.extent.height,
                                images = sc.images.len(),
                                "[victory-vulkan] native VulkanSwapchain::from_win32 created"
                            );
                            *sc_slot = Some(sc);
                        }
                        Err(e) => {
                            tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan] VulkanSwapchain::from_win32 failed");
                        }
                    }
                }
            }
            Mode::D3d12 => {}
        }
    }

    /// Copies a transient/per-draw constant or root SRV buffer into `cbv_ring` (lock-free atomic cursor)
    /// and returns its 64-bit GPU `VkDeviceAddress`.
    fn stage_cbv_bda(st: &BridgeState, va: usize, len: usize) -> Option<vk::DeviceAddress> {
        stage_cbv_bda_ex(st, va, len, false)
    }

    fn stage_cbv_bda_ex(
        st: &BridgeState,
        va: usize,
        len: usize,
        allow_watch: bool,
    ) -> Option<vk::DeviceAddress> {
        let ring = st.cbv_ring.as_ref()?;
        let copy_len = len.clamp(16, 65_536);
        let aligned = copy_len.next_multiple_of(256) as u64;
        if va < 0x10000 || aligned as usize > ring.capacity / 2 {
            return None;
        }
        // Fast path: if `[va, va + copy_len)` already lies inside a live zero-copy imported
        // host memory region, it is already VirtualQuery-validated committed readable memory
        // (and `on_host_memory_freeing` removes it before decommit), saving thousands of
        // kernel `VirtualQuery` syscalls per frame.
        let avail = if st.backend.translate_gpu_address(va, copy_len).is_some() {
            copy_len
        } else {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
                PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
                VirtualQuery,
            };
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let mut queried = unsafe {
                VirtualQuery(
                    va as *const c_void,
                    &mut info,
                    std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
            if allow_watch
                && queried != 0
                && (info.State == MEM_RESERVE || (info.Protect & PAGE_NOACCESS) != 0)
                && crate::watch::materialize(va, copy_len)
            {
                queried = unsafe {
                    VirtualQuery(
                        va as *const c_void,
                        &mut info,
                        std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                    )
                };
            }
            const READABLE: u32 =
                PAGE_READONLY | PAGE_READWRITE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE;
            if queried == 0
                || info.State != MEM_COMMIT
                || (info.Protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0
                || (info.Protect & READABLE) == 0
            {
                return None;
            }
            let mut reg_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
            let want_end = va.saturating_add(copy_len);
            let mut steps = 0usize;
            while reg_end < want_end && steps < 128 {
                steps += 1;
                let mut ni: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                let mut nq = unsafe {
                    VirtualQuery(
                        reg_end as *const c_void,
                        &mut ni,
                        std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                    )
                };
                if allow_watch
                    && nq != 0
                    && (ni.State == MEM_RESERVE || (ni.Protect & PAGE_NOACCESS) != 0)
                    && crate::watch::materialize(reg_end, want_end.saturating_sub(reg_end))
                {
                    nq = unsafe {
                        VirtualQuery(
                            reg_end as *const c_void,
                            &mut ni,
                            std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                        )
                    };
                }
                if nq == 0
                    || ni.State != MEM_COMMIT
                    || (ni.Protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0
                    || (ni.Protect & READABLE) == 0
                    || ni.RegionSize == 0
                {
                    break;
                }
                reg_end = (ni.BaseAddress as usize).saturating_add(ni.RegionSize);
            }
            reg_end.saturating_sub(va).min(copy_len)
        };
        if avail == 0 {
            return None;
        }
        let aligned = avail.next_multiple_of(256) as u64;
        let half_size = (ring.capacity as u64) / 2;
        let usable = half_size.saturating_sub(4 << 20).max(aligned);
        let half = st.cbv_half.load(Ordering::Acquire) & 1;
        let raw_pos = st.cbv_cursors[half].fetch_add(aligned, Ordering::Relaxed);
        if raw_pos.saturating_add(aligned) > usable {
            static CBV_WRAP_WARN: AtomicU64 = AtomicU64::new(0);
            if CBV_WRAP_WARN.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    half,
                    raw_pos,
                    usable,
                    "[victory-vulkan] cbv_ring half exceeded capacity in one frame; wrapping within half"
                );
            }
        }
        let mut in_half = raw_pos % usable;
        if in_half + aligned > usable {
            in_half = 0;
        }
        let off = (half as u64) * half_size + in_half;
        // SAFETY: `VirtualQuery` confirmed `[va, va + avail)` is committed readable memory;
        // `ring.mapped + off` has capacity >= `aligned`.
        unsafe {
            let dst = ring.mapped.add(off as usize);
            std::ptr::copy_nonoverlapping(va as *const u8, dst, avail);
            if avail < aligned as usize {
                std::ptr::write_bytes(dst.add(avail), 0, aligned as usize - avail);
            }
        }
        Some(ring.bda + off)
    }

    const VK_RAW_TWIN_BASE: u32 = 1 << 20;

    #[inline]
    fn effective_raw_slot(st: &BridgeState, slot: u32, raw_slot: Option<u32>) -> Option<u32> {
        raw_slot.or_else(|| {
            (st.bypass_d3d12 && slot < VK_RAW_TWIN_BASE).then_some(slot | VK_RAW_TWIN_BASE)
        })
    }

    /// Mirrors a dynamic per-draw constant buffer (`View::Constant`) into BOTH `slot`
    /// and its raw twin `raw_slot` as `STORAGE_BUFFER` descriptors (`dxil-spirv` compiles
    /// all bindless `ResourceDescriptorHeap` CBVs with `BINDLESS_CBV_SSBO_EMULATION`).
    pub(crate) fn on_constant_view(slot: u32, raw_slot: Option<u32>, address: u64, size: u32) {
        let Some(st) = get() else {
            return;
        };
        let Some(heap) = &st.desc_heap else {
            return;
        };
        unlink_tex_slot(st, slot);
        let raw_slot = effective_raw_slot(st, slot, raw_slot);
        let len = (size as usize).clamp(16, 65_536);
        // When `address` lies inside a `DEVICE_LOCAL` sparse WC buffer, bind its live VRAM BDA
        // directly (just like `resolve_root_cached` and D3D12 `VICTORY_PORT_CBV_CARD=1`) instead of
        // copying stale CPU RAM into `cbv_ring`, preserving GPU-written CBVs (sky/clouds/lighting).
        let bda = (st
            .has_sparse_wc
            .load(Ordering::Acquire)
            .then(|| lookup_mapped_shadow_bda_loc_pref(st, address as usize, len, true))
            .flatten()
            .and_then(|(b, loc)| (loc == 2).then_some(b)))
        .or_else(|| stage_cbv_bda_ex(st, address as usize, len, true))
        .or_else(|| translate_bda_or_import_ex(st, address as usize, len, true));
        let Some(bda) = bda else {
            if slot < heap.slot_count {
                let _ = heap.write_null(slot);
            }
            if let Some(rs) = raw_slot
                && rs < heap.slot_count
            {
                let _ = heap.write_null(rs);
            }
            return;
        };
        let aligned_len = (len as u64).next_multiple_of(256);
        let wrote = if slot < heap.slot_count {
            heap.write_storage_buffer_pair(slot, raw_slot, bda, aligned_len)
                .is_ok()
        } else if let Some(rs) = raw_slot
            && rs < heap.slot_count
        {
            heap.write_storage_buffer(rs, bda, aligned_len).is_ok()
        } else {
            false
        };
        if wrote {
            st.cbv_writes_ok.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Clears a shader-visible resource descriptor slot (and optional raw twin slot)
    /// to an all-zero null descriptor so reused dynamic slots can never retain a stale
    /// `STORAGE_BUFFER` / `CBV` BDA when a texture or deferred view is evicted or skipped.
    pub(crate) fn on_descriptor_cleared(slot: u32, raw_slot: Option<u32>) {
        static NO_CLEAR: OnceLock<bool> = OnceLock::new();
        if *NO_CLEAR.get_or_init(|| std::env::var("VICTORY_VK_NO_CLEAR_HOOK").is_ok_and(|v| v == "1")) {
            return;
        }
        let Some(st) = get() else {
            return;
        };
        let Some(heap) = &st.desc_heap else {
            return;
        };
        unlink_tex_slot(st, slot);
        let raw_slot = effective_raw_slot(st, slot, raw_slot);
        if slot < heap.slot_count {
            let _ = heap.write_null(slot);
        }
        if let Some(rs) = raw_slot
            && rs < heap.slot_count
        {
            let _ = heap.write_null(rs);
        }
    }

    /// Writes the pre-created 1×1 neutral grey `(128, 128, 128, 255)` 2D/2DArray
    /// stand-in `VkImageView` into `slot` (and nulls any optional raw buffer twin slot),
    /// matching D3D12's `descriptor::host::neutral_for()` for deferred/in-flight 2D textures.
    pub(crate) fn on_descriptor_neutral_2d(slot: u32, raw_slot: Option<u32>, is_array: bool) {
        static NO_CLEAR: OnceLock<bool> = OnceLock::new();
        if *NO_CLEAR.get_or_init(|| std::env::var("VICTORY_VK_NO_CLEAR_HOOK").is_ok_and(|v| v == "1")) {
            return;
        }
        let Some(st) = get() else {
            return;
        };
        let Some(heap) = &st.desc_heap else {
            return;
        };
        unlink_tex_slot(st, slot);
        let raw_slot = effective_raw_slot(st, slot, raw_slot);
        if slot < heap.slot_count {
            if let Some(ng) = &st.neutral_grey {
                let desc = if is_array {
                    &ng.desc_2d_array
                } else {
                    &ng.desc_2d
                };
                let _ = heap.write_raw_slot(slot, desc);
            } else {
                let _ = heap.write_null(slot);
            }
        }
        if let Some(rs) = raw_slot
            && rs < heap.slot_count
        {
            let _ = heap.write_null(rs);
        }
    }

    /// Cached 64-byte raw `VK_EXT_descriptor_buffer` bytes (plus optional raw twin)
    /// for resolved `loc <= 2` buffer SRVs only, bypassing `LIST_VIEWS` re-encoding.
    #[derive(Clone, Copy)]
    pub(crate) struct VkCachedSlot {
        has_raw: bool,
        primary: [u8; 64],
        raw: [u8; 64],
    }

    fn write_cached_image_slot(
        heap: &DescriptorBufferHeap,
        th: &TexHandle,
        slot: u32,
        img_view: vk::ImageView,
        layout: vk::ImageLayout,
        is_storage: bool,
    ) -> bool {
        let expected_default_layout = if is_depth_format(th.tex.format) {
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        if !is_storage && img_view == th.tex.view && layout == expected_default_layout {
            if let Some(bytes) = th.alt_views.default_srv_desc.get() {
                return heap.write_raw_slot(slot, bytes).is_ok();
            }
            if let Ok(bytes) =
                heap.encode_image_descriptor(vk::DescriptorType::SAMPLED_IMAGE, img_view, layout)
            {
                let _ = th.alt_views.default_srv_desc.set(bytes);
                return heap.write_raw_slot(slot, &bytes).is_ok();
            }
            return false;
        }
        let key = (vk::Handle::as_raw(img_view), layout.as_raw(), is_storage);
        if let Ok(cache) = th.alt_views.desc_cache.read()
            && let Some(bytes) = cache.get(&key)
        {
            return heap.write_raw_slot(slot, bytes).is_ok();
        }
        let ty = if is_storage {
            vk::DescriptorType::STORAGE_IMAGE
        } else {
            vk::DescriptorType::SAMPLED_IMAGE
        };
        let Ok(bytes) = heap.encode_image_descriptor(ty, img_view, layout) else {
            return false;
        };
        if let Ok(mut cache) = th.alt_views.desc_cache.write() {
            cache.insert(key, bytes);
        }
        heap.write_raw_slot(slot, &bytes).is_ok()
    }

    /// Mirrors live shader-visible descriptor writes (`View::Constant`, `View::Sampler`,
    /// `View::ConsoleSampler`, `View::Shader`, `View::Unordered`) straight into
    /// `DescriptorBufferHeap` Set 0 / Set 1 (including raw twin slots for buffer/CBV views).
    ///
    /// `is_sampler_heap` must match the target host descriptor heap kind so a stale
    /// sampler record left inside a CBV/SRV/UAV view heap becomes a clean null view
    /// instead of corrupting `samp_heap` (upstream #3196).
    pub(crate) fn on_descriptor_view(
        slot: u32,
        raw_slot: Option<u32>,
        is_sampler_heap: bool,
        view: &View,
    ) {
        let _ = on_descriptor_view_inner(slot, raw_slot, is_sampler_heap, view, false);
    }

    /// Like [`on_descriptor_view`] (for CBV/SRV/UAV view heaps), and returns a
    /// [`VkCachedSlot`] ONLY when the view is a resolved buffer SRV (`loc <= 2`)
    /// whose raw descriptor bytes can be safely replayed within the same command-list
    /// recording without skipping `refresh_mapped_shadow` or `mark_mapped_gpu_written_known`.
    pub(crate) fn on_descriptor_view_cacheable(
        slot: u32,
        raw_slot: Option<u32>,
        view: &View,
    ) -> Option<VkCachedSlot> {
        on_descriptor_view_inner(slot, raw_slot, false, view, true)
    }

    pub(crate) fn write_cached_descriptor_slot(
        slot: u32,
        raw_slot: Option<u32>,
        cached: &VkCachedSlot,
    ) -> bool {
        let Some(st) = get() else {
            return false;
        };
        let Some(heap) = &st.desc_heap else {
            return false;
        };
        unlink_tex_slot(st, slot);
        let eff_raw = effective_raw_slot(st, slot, raw_slot);
        if eff_raw.is_some() != cached.has_raw {
            return false;
        }
        if heap
            .write_raw_slot_pair(
                slot,
                eff_raw,
                &cached.primary,
                cached.has_raw.then_some(&cached.raw),
            )
            .is_ok()
        {
            st.buf_srv_writes_ok.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    fn snapshot_buf_srv_slot(
        heap: &DescriptorBufferHeap,
        slot: u32,
        raw_slot: Option<u32>,
    ) -> Option<VkCachedSlot> {
        let primary = heap.read_raw_slot(slot)?;
        if let Some(rs) = raw_slot.filter(|&rs| rs < heap.slot_count && rs != slot) {
            let raw = heap.read_raw_slot(rs)?;
            Some(VkCachedSlot {
                has_raw: true,
                primary,
                raw,
            })
        } else {
            Some(VkCachedSlot {
                has_raw: false,
                primary,
                raw: [0u8; 64],
            })
        }
    }

    fn on_descriptor_view_inner(
        slot: u32,
        raw_slot: Option<u32>,
        is_sampler_heap: bool,
        view: &View,
        want_cache: bool,
    ) -> Option<VkCachedSlot> {
        let st = get()?;
        let raw_slot = effective_raw_slot(st, slot, raw_slot);
        let placed = crate::descriptor::host::placed_texture(view)
            .or_else(|| crate::descriptor::host::placed_texture_uav(view));
        let view = placed.as_ref().unwrap_or(view);
        if matches!(view, View::Sampler(_) | View::ConsoleSampler(_)) {
            if !is_sampler_heap {
                if let Some(heap) = st.desc_heap.as_ref()
                    && slot < heap.slot_count
                {
                    unlink_tex_slot(st, slot);
                    clear_slot_pair(heap, slot, raw_slot);
                }
                return None;
            }
        } else if is_sampler_heap {
            return None;
        }
        match view {
            View::Constant(address, size) => {
                on_constant_view(slot, raw_slot, *address, *size);
                None
            }
            View::Sampler(words) => {
                let heap = st.samp_heap.as_ref()?;
                if slot >= heap.slot_count {
                    return None;
                }
                // SAFETY: 13 words in D3D12_SAMPLER_DESC layout.
                let desc = unsafe {
                    std::ptr::from_ref(words)
                        .cast::<D3D12_SAMPLER_DESC>()
                        .read_unaligned()
                };
                if let Some(vk_s) = get_or_create_sampler(st, &desc)
                    && heap.write_sampler(slot, vk_s).is_ok()
                {
                    st.sampler_writes_ok.fetch_add(1, Ordering::Relaxed);
                }
                None
            }
            View::ConsoleSampler(words) => {
                let heap = st.samp_heap.as_ref()?;
                if slot >= heap.slot_count {
                    return None;
                }
                let desc = crate::sampler::console(words, false);
                if let Some(vk_s) = get_or_create_sampler(st, &desc)
                    && heap.write_sampler(slot, vk_s).is_ok()
                {
                    st.sampler_writes_ok.fetch_add(1, Ordering::Relaxed);
                }
                None
            }
            View::Placed(is_uav, _, _) => {
                let heap = st.desc_heap.as_ref()?;
                if slot >= heap.slot_count {
                    return None;
                }
                unlink_tex_slot(st, slot);
                if let Some((addr, len)) = crate::descriptor::host::buffer_range(view) {
                    let bytes = (len as usize).max(16);
                    if let Some((bda, loc)) =
                        translate_bda_or_import_kind(st, addr as usize, bytes, true, *is_uav)
                    {
                        if *is_uav {
                            mark_mem_dir_writable(st, addr, bytes as u64);
                        }
                        if loc != 0 {
                            if *is_uav {
                                mark_mapped_gpu_written_known(st, addr as usize, bytes);
                            } else if loc >= 3 {
                                refresh_mapped_shadow(st, addr as usize, bytes);
                            }
                        }
                        if write_buffer_slot(heap, slot, raw_slot, *is_uav, view, bda, bytes as u64) {
                            if *is_uav {
                                st.buf_uav_writes_ok.fetch_add(1, Ordering::Relaxed);
                                match loc {
                                    2 | 4 => {
                                        st.uav_loc_vram.fetch_add(1, Ordering::Relaxed);
                                    }
                                    1 | 3 => {
                                        st.uav_loc_host.fetch_add(1, Ordering::Relaxed);
                                    }
                                    _ => {
                                        st.uav_loc_reg.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                                return None;
                            } else {
                                st.buf_srv_writes_ok.fetch_add(1, Ordering::Relaxed);
                                return if want_cache && loc <= 2 {
                                    snapshot_buf_srv_slot(heap, slot, raw_slot)
                                } else {
                                    None
                                };
                            }
                        }
                        return None;
                    }
                }
                clear_slot_pair(heap, slot, raw_slot);
                None
            }
            View::Shader(res_id, desc) => {
                let heap = st.desc_heap.as_ref()?;
                if slot >= heap.slot_count {
                    return None;
                }
                // `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE` (= 11):
                // `d[4..6]` carries the 64-bit TLAS device address.
                if let Some(d) = desc
                    && d[1] == 11
                {
                    unlink_tex_slot(st, slot);
                    let loc = u64::from(d[4]) | (u64::from(d[5]) << 32);
                    if loc != 0 && st.backend.device.caps.has_acceleration_structure {
                        if let Some((bda, _)) =
                            translate_bda_or_import_kind(st, loc as usize, 256, true, false)
                        {
                            let _ = heap.write_acceleration_structure(slot, bda);
                        } else {
                            clear_slot_pair(heap, slot, raw_slot);
                        }
                    } else {
                        clear_slot_pair(heap, slot, raw_slot);
                    }
                    return None;
                }
                let buf_span = crate::descriptor::host::buffer_range(view).or_else(|| {
                    crate::resource::buffer_bytes(*res_id as _).map(|(p, l)| (p as u64, l))
                });
                if let Some((addr, len)) = buf_span {
                    unlink_tex_slot(st, slot);
                    let bytes = (len as usize).max(16);
                    if let Some((bda, loc)) =
                        translate_bda_or_import_kind(st, addr as usize, bytes, true, false)
                    {
                        if loc >= 3 {
                            refresh_mapped_shadow(st, addr as usize, bytes);
                        }
                        if write_buffer_slot(heap, slot, raw_slot, false, view, bda, bytes as u64) {
                            st.buf_srv_writes_ok.fetch_add(1, Ordering::Relaxed);
                            return if want_cache && loc <= 2 {
                                snapshot_buf_srv_slot(heap, slot, raw_slot)
                            } else {
                                None
                            };
                        }
                        None
                    } else {
                        static NULL_BUF_LOG: AtomicU64 = AtomicU64::new(0);
                        if NULL_BUF_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::info!(
                                slot,
                                addr = format_args!("{addr:#x}"),
                                bytes,
                                "[victory-vulkan] buffer SRV unresolved -> null slot"
                            );
                        }
                        clear_slot_pair(heap, slot, raw_slot);
                        None
                    }
                } else {
                    // Zero-copy hardware aliasing for placed cross-format SRVs (e.g. R9G9B9E5
                    // sky/light/probe views placed at a compute-written R32_UINT texture's VA).
                    let aliased = crate::resource::alias_of(*res_id as _);
                    let (target_id, is_alias) = if let Some(ref held) = aliased {
                        (held.get() as usize, true)
                    } else {
                        (*res_id, false)
                    };
                    let hint_base = if is_alias {
                        0
                    } else {
                        let srv_base = desc
                            .filter(|d| d[1] == 4)
                            .map(|d| {
                                let min_lod = f32::from_bits(d[7]);
                                let lod_mip = if min_lod.is_finite() && min_lod > 0.0 {
                                    min_lod.ceil() as u32
                                } else {
                                    0
                                };
                                d[4].max(lod_mip)
                            })
                            .unwrap_or(0);
                        if srv_base > 0 {
                            srv_base
                        } else {
                            crate::resource::texture_base_mip(target_id as _)
                        }
                    };
                    if let Some(th) = materialize_texture_at(st, target_id, is_alias, hint_base, false)
                        && th.can_sample
                    {
                        let mut adj = desc.unwrap_or([0u32; 10]);
                        let use_adj = if is_alias && adj[0] == 0 {
                            if let Some(raw_dxgi) = st
                                .tex_meta
                                .read()
                                .ok()
                                .and_then(|m| m.get(res_id).map(|meta| meta.dxgi_format))
                            {
                                adj[0] = raw_dxgi;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        let eff_desc = if use_adj { Some(&adj) } else { desc.as_ref() };
                        let srv_layout = if is_depth_format(th.tex.format) {
                            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                        } else {
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                        };
                        let track_slot = !th.is_gpu_target || th.is_srv_clamped_tex();
                        let mut th = th;
                        let (img_view, wrote) = if track_slot {
                            let mut result = (th.tex.view, false);
                            for attempt in 0..2 {
                                if let Ok(mut ix) = st.tex_slot_index.lock() {
                                    if th.evicted.load(Ordering::Acquire) {
                                        if attempt == 0 {
                                            drop(ix);
                                            if let Some(fresh) = st
                                                .textures
                                                .read()
                                                .ok()
                                                .and_then(|t| t.get(&target_id).map(TexHandle::from_mirrored))
                                                && !fresh.evicted.load(Ordering::Acquire)
                                            {
                                                th = fresh;
                                                continue;
                                            }
                                            if let Ok(mut ix2) = st.tex_slot_index.lock() {
                                                ix2.unlink(slot, &st.tex_slot_bits);
                                            }
                                        } else {
                                            ix.unlink(slot, &st.tex_slot_bits);
                                        }
                                        let _ = heap.write_null(slot);
                                        result = (th.tex.view, false);
                                        break;
                                    }
                                    let v = th.view_for_srv(eff_desc);
                                    if write_cached_image_slot(heap, &th, slot, v, srv_layout, false) {
                                        ix.link(slot, target_id, eff_desc.copied(), &st.tex_slot_bits);
                                        result = (v, true);
                                    } else {
                                        ix.unlink(slot, &st.tex_slot_bits);
                                        let _ = heap.write_null(slot);
                                        result = (v, false);
                                    }
                                    break;
                                } else {
                                    let _ = heap.write_null(slot);
                                    result = (th.tex.view, false);
                                    break;
                                }
                            }
                            result
                        } else {
                            unlink_tex_slot(st, slot);
                            let v = th.view_for_srv(eff_desc);
                            let ok = write_cached_image_slot(heap, &th, slot, v, srv_layout, false);
                            if !ok {
                                let _ = heap.write_null(slot);
                            }
                            (v, ok)
                        };
                        if is_alias && th.tex.format == vk::Format::R32_UINT {
                            static ALIAS_R32_LOG: AtomicU64 = AtomicU64::new(0);
                            static ALIAS_R32_1280_LOG: AtomicU64 = AtomicU64::new(0);
                            let is_1280 = th.tex.width == 1280 && th.tex.height == 720;
                            let should_log = ALIAS_R32_LOG.fetch_add(1, Ordering::Relaxed) < 8
                                || (is_1280
                                    && ALIAS_R32_1280_LOG.fetch_add(1, Ordering::Relaxed) < 4);
                            if should_log {
                                tracing::info!(
                                    slot,
                                    res_id = format_args!("{:#x}", *res_id),
                                    target_id = format_args!("{target_id:#x}"),
                                    w = th.tex.width,
                                    h = th.tex.height,
                                    eff_fmt = eff_desc.map_or(0, |d| d[0]),
                                    eff_dim = eff_desc.map_or(0, |d| d[1]),
                                    alt_view = (img_view != th.tex.view),
                                    "[victory-vulkan] R32_UINT alias SRV bound"
                                );
                            }
                        }
                        if wrote {
                            st.tex_srv_writes_ok.fetch_add(1, Ordering::Relaxed);
                        }
                        if let Some(rs) = raw_slot
                            && rs < heap.slot_count
                        {
                            let _ = heap.write_null(rs);
                        }
                    } else {
                        unlink_tex_slot(st, slot);
                        clear_slot_pair(heap, slot, raw_slot);
                    }
                    None
                }
            }
            View::Unordered(res_id, _, desc) => {
                let heap = st.desc_heap.as_ref()?;
                if slot >= heap.slot_count {
                    return None;
                }
                let buf_span = crate::descriptor::host::buffer_range(view).or_else(|| {
                    crate::resource::buffer_bytes(*res_id as _).map(|(p, l)| (p as u64, l))
                });
                if let Some((addr, len)) = buf_span {
                    unlink_tex_slot(st, slot);
                    let bytes = (len as usize).max(16);
                    if let Some((bda, loc)) =
                        translate_bda_or_import_kind(st, addr as usize, bytes, true, true)
                    {
                        mark_mem_dir_writable(st, addr, bytes as u64);
                        if loc != 0 {
                            mark_mapped_gpu_written_known(st, addr as usize, bytes);
                        }
                        if write_buffer_slot(heap, slot, raw_slot, true, view, bda, bytes as u64) {
                            st.buf_uav_writes_ok.fetch_add(1, Ordering::Relaxed);
                            match loc {
                                2 | 4 => {
                                    st.uav_loc_vram.fetch_add(1, Ordering::Relaxed);
                                }
                                1 | 3 => {
                                    st.uav_loc_host.fetch_add(1, Ordering::Relaxed);
                                }
                                _ => {
                                    st.uav_loc_reg.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    } else {
                        static NULL_BUF_LOG: AtomicU64 = AtomicU64::new(0);
                        if NULL_BUF_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                            tracing::info!(
                                slot,
                                addr = format_args!("{addr:#x}"),
                                bytes,
                                "[victory-vulkan] buffer SRV unresolved -> null slot"
                            );
                        }
                        clear_slot_pair(heap, slot, raw_slot);
                    }
                } else {
                    unlink_tex_slot(st, slot);
                    let aliased = crate::resource::alias_of(*res_id as _);
                    let target_id = aliased.as_ref().map_or(*res_id, |h| h.get() as usize);
                    if let Some(th) = materialize_texture(st, target_id, false) {
                    let img_view = if th.can_storage {
                        Some(th.view_for_uav(desc.as_ref()))
                    } else if th.can_ds
                        && let Some(twins) = get_or_create_depth_twins(st, target_id, &th)
                    {
                        let (plane_slice, raw_fmt) = if let Some(d) = desc.as_ref() {
                            let plane = match d[1] {
                                4 => d[3],
                                5 => d[5],
                                _ => 0,
                            };
                            (plane, crate::resource::pc_format(d[0]))
                        } else {
                            (0, 0)
                        };
                        let is_stencil = th.has_stencil
                            && (plane_slice == 1 || matches!(raw_fmt, 22 | 47 | 60..=64));
                        let (target_twin, override_fmt) = if is_stencil
                            && let Some(st_twin) = &twins.stencil_twin
                        {
                            twins.stencil_uav_bound.store(true, Ordering::Relaxed);
                            (st_twin, 62u32)
                        } else {
                            twins.depth_uav_bound.store(true, Ordering::Relaxed);
                            let fmt = match raw_fmt {
                                0 | 19..=21 | 39..=40 | 44..=46 | 53..=55 => {
                                    if twins.depth_twin.tex.format == vk::Format::R16_UNORM {
                                        56u32
                                    } else {
                                        41u32
                                    }
                                }
                                other => other,
                            };
                            (&twins.depth_twin, fmt)
                        };
                        let mut adj_desc = desc.unwrap_or([0u32; 10]);
                        adj_desc[0] = override_fmt;
                        Some(target_twin.view_for_uav(Some(&adj_desc)))
                    } else {
                        None
                    };
                    if let Some(img_view) = img_view
                        && write_cached_image_slot(
                            heap,
                            &th,
                            slot,
                            img_view,
                            vk::ImageLayout::GENERAL,
                            true,
                        )
                    {
                        st.tex_uav_writes_ok.fetch_add(1, Ordering::Relaxed);
                        if th.can_storage
                            && !st
                                .uav_desc_seen
                                .read()
                                .ok()
                                .is_some_and(|s| s.contains(&target_id))
                            && let Ok(mut seen) = st.uav_desc_seen.write()
                            && seen.insert(target_id)
                        {
                            if let Ok(mut pend) = st.pending_uav_inits.lock() {
                                pend.push(target_id);
                                st.pending_uav_inits_flag.store(true, Ordering::Release);
                            }
                        }
                    } else {
                        let _ = heap.write_null(slot);
                    }
                    if let Some(rs) = raw_slot
                        && rs < heap.slot_count
                    {
                        let _ = heap.write_null(rs);
                    }
                    } else {
                        clear_slot_pair(heap, slot, raw_slot);
                    }
                }
                None
            }
        }
    }

    fn clear_slot_pair(heap: &DescriptorBufferHeap, slot: u32, raw_slot: Option<u32>) {
        if slot < heap.slot_count {
            let _ = heap.write_null(slot);
        }
        if let Some(rs) = raw_slot
            && rs < heap.slot_count
        {
            let _ = heap.write_null(rs);
        }
    }

    /// Writes a buffer SRV/UAV into `slot` (using `UNIFORM_TEXEL_BUFFER` /
    /// `STORAGE_TEXEL_BUFFER` for typed `Buffer<T>` / `RWBuffer<T>` views so
    /// hardware `OpImageFetch` reads a valid texel descriptor instead of a raw
    /// 64-bit SSBO BDA) and writes `STORAGE_BUFFER` into `raw_slot` when present.
    fn write_buffer_slot(
        heap: &DescriptorBufferHeap,
        slot: u32,
        raw_slot: Option<u32>,
        is_uav: bool,
        view: &View,
        bda: vk::DeviceAddress,
        bytes: u64,
    ) -> bool {
        let mut ok = false;
        static NO_TEXEL: OnceLock<bool> = OnceLock::new();
        let use_texel = !*NO_TEXEL.get_or_init(|| {
            std::env::var("VICTORY_VK_NO_TEXEL_BUF").is_ok_and(|v| v == "1")
        });
        if use_texel
            && let Some((dxgi_fmt, elem_bytes)) = crate::descriptor::host::typed_buffer_format(view)
        {
            if let Some(vk_fmt) = dxgi_to_vk_format(dxgi_fmt)
                && elem_bytes > 0
            {
                let max_bytes = 134_217_728u64.saturating_mul(elem_bytes);
                let aligned = (bytes.min(max_bytes) / elem_bytes).max(1) * elem_bytes;
                let res = if is_uav {
                    heap.write_storage_texel_buffer(slot, bda, aligned, vk_fmt)
                } else {
                    heap.write_uniform_texel_buffer(slot, bda, aligned, vk_fmt)
                };
                if res.is_ok() {
                    ok = true;
                } else {
                    static TEXEL_ERR: AtomicU64 = AtomicU64::new(0);
                    if TEXEL_ERR.fetch_add(1, Ordering::Relaxed) < 6 {
                        tracing::warn!(slot, is_uav, ?vk_fmt, bda = format_args!("{bda:#x}"), aligned, err = ?res.err(), "[victory-vulkan] texel buffer write failed");
                    }
                    let _ = heap.write_null(slot);
                }
            } else {
                let _ = heap.write_null(slot);
            }
            if let Some(rs) = raw_slot
                && rs < heap.slot_count
            {
                let _ = heap.write_storage_buffer(rs, bda, bytes);
            }
        } else if heap.write_storage_buffer_pair(slot, raw_slot, bda, bytes).is_ok() {
            ok = true;
        }
        ok
    }

    fn push_cmd(list_id: usize, cmd: VkCmd) {
        let Some(st) = get() else {
            return;
        };
        st.vk_cmds_recorded.fetch_add(1, Ordering::Relaxed);
        let mut pool = st.cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
        pool.entry_mut(list_id).cmds.push(cmd);
    }

    pub(crate) fn record_clear_color(
        list_id: usize,
        res_id: usize,
        sub: (u32, u32),
        color: [f32; 4],
        rects: Vec<[i32; 4]>,
    ) {
        if !is_active() || res_id == 0 {
            return;
        }
        push_cmd(
            list_id,
            VkCmd::ClearColor {
                res_id,
                sub,
                color,
                rects,
            },
        );
    }

    pub(crate) fn record_clear_uav_uint(
        list_id: usize,
        res_id: usize,
        desc: Option<[u32; 10]>,
        values: [u32; 4],
    ) {
        if !is_active() || res_id == 0 {
            return;
        }
        push_cmd(list_id, VkCmd::ClearUavUint { res_id, desc, values });
    }

    pub(crate) fn record_clear_uav_float(
        list_id: usize,
        res_id: usize,
        desc: Option<[u32; 10]>,
        values: [f32; 4],
    ) {
        if !is_active() || res_id == 0 {
            return;
        }
        push_cmd(list_id, VkCmd::ClearUavFloat { res_id, desc, values });
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_clear_depth(
        list_id: usize,
        res_id: usize,
        sub: (u32, u32),
        depth: f32,
        stencil: u32,
        clear_depth: bool,
        clear_stencil: bool,
        rects: Vec<[i32; 4]>,
    ) {
        if !is_active() || res_id == 0 {
            return;
        }
        push_cmd(
            list_id,
            VkCmd::ClearDepth {
                res_id,
                sub,
                depth,
                stencil,
                clear_depth,
                clear_stencil,
                rects,
            },
        );
    }

    pub(crate) fn record_clear_texture_zeros(list_id: usize, res_id: usize) {
        if !is_active() || res_id == 0 {
            return;
        }
        push_cmd(list_id, VkCmd::ClearTextureZeros { res_id });
    }

    pub(crate) fn record_copy_resource(list_id: usize, src_res: usize, dst_res: usize) {
        if !is_active() || src_res == 0 || dst_res == 0 || src_res == dst_res {
            return;
        }
        push_cmd(list_id, VkCmd::CopyResource { src_res, dst_res });
    }

    pub(crate) fn record_copy_texture_region(
        list_id: usize,
        src_res: usize,
        src_sub: u32,
        src_box: Option<[u32; 6]>,
        dst_res: usize,
        dst_sub: u32,
        dst_xyz: [u32; 3],
    ) {
        if !is_active() || src_res == 0 || dst_res == 0 {
            return;
        }
        push_cmd(
            list_id,
            VkCmd::CopyTextureRegion {
                src_res,
                src_sub,
                src_box,
                dst_res,
                dst_sub,
                dst_xyz,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_copy_buffer_to_texture(
        list_id: usize,
        src_va: u64,
        src_bytes: u64,
        width: u32,
        height: u32,
        depth: u32,
        row_pitch: u32,
        src_box: Option<[u32; 6]>,
        dst_res: usize,
        dst_sub: u32,
        dst_xyz: [u32; 3],
    ) {
        if !is_active() || src_va == 0 || src_bytes == 0 || dst_res == 0 {
            return;
        }
        push_cmd(
            list_id,
            VkCmd::CopyBufferToTexture {
                src_va,
                src_bytes,
                width,
                height,
                depth,
                row_pitch,
                src_box,
                dst_res,
                dst_sub,
                dst_xyz,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_read_back_texture(
        list_id: usize,
        src_res: usize,
        src_sub: u32,
        src_box: Option<[u32; 6]>,
        dst_va: usize,
        row_bytes: usize,
        rows: usize,
        dst_pitch: usize,
    ) {
        if !is_active() || src_res == 0 || dst_va < 0x10000 || row_bytes == 0 || rows == 0 {
            return;
        }
        push_cmd(
            list_id,
            VkCmd::ReadBackTexture {
                src_res,
                src_sub,
                src_box,
                dst_va,
                row_bytes,
                rows,
                dst_pitch,
            },
        );
    }

    pub(crate) fn record_copy_buffer(list_id: usize, src_va: u64, dst_va: u64, size: u64) {
        if !is_active() || src_va == 0 || dst_va == 0 || size == 0 {
            return;
        }
        push_cmd(
            list_id,
            VkCmd::CopyBuffer {
                src_va,
                dst_va,
                size,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_dispatch(
        list_id: usize,
        pso_id: usize,
        pso_key: &str,
        root_sources: &[VkRootSource],
        user_data: &[u32],
        uav_textures: &[usize],
        has_buf_uav: bool,
        shader_stores: bool,
        groups: [u32; 3],
    ) {
        if !is_active() || groups[0] == 0 || groups[1] == 0 || groups[2] == 0 {
            return;
        }
        let Some(st) = get() else {
            return;
        };
        st.vk_cmds_recorded.fetch_add(1, Ordering::Relaxed);
        let keep_key = st.needs_pso_key;
        let mut pool = st.cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
        let list = pool.entry_mut(list_id);
        let a = &mut list.arena;
        let cmd = VkCmd::Dispatch {
            pso_id,
            pso_key: a.push_str(pso_key, keep_key),
            root_sources: VkCmdArena::push_slice(&mut a.root_sources, root_sources),
            user_data: VkCmdArena::push_slice(&mut a.user_data, user_data),
            uav_textures: VkCmdArena::push_slice(&mut a.uav_textures, uav_textures),
            has_buf_uav,
            shader_stores,
            groups,
        };
        list.cmds.push(cmd);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_dispatch_indirect(
        list_id: usize,
        pso_id: usize,
        pso_key: &str,
        root_sources: &[VkRootSource],
        user_data: &[u32],
        uav_textures: &[usize],
        has_buf_uav: bool,
        shader_stores: bool,
        args_va: u64,
    ) {
        if !is_active() || args_va == 0 {
            return;
        }
        let Some(st) = get() else {
            return;
        };
        st.vk_cmds_recorded.fetch_add(1, Ordering::Relaxed);
        let keep_key = st.needs_pso_key;
        let mut pool = st.cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
        let list = pool.entry_mut(list_id);
        let a = &mut list.arena;
        let cmd = VkCmd::DispatchIndirect {
            pso_id,
            pso_key: a.push_str(pso_key, keep_key),
            root_sources: VkCmdArena::push_slice(&mut a.root_sources, root_sources),
            user_data: VkCmdArena::push_slice(&mut a.user_data, user_data),
            uav_textures: VkCmdArena::push_slice(&mut a.uav_textures, uav_textures),
            has_buf_uav,
            shader_stores,
            args_va,
        };
        list.cmds.push(cmd);
    }

    pub(crate) fn record_draw(list_id: usize, draw: VkDrawRecord<'_>) {
        if !is_active() {
            return;
        }
        let Some(st) = get() else {
            return;
        };
        st.vk_cmds_recorded.fetch_add(1, Ordering::Relaxed);
        let keep_key = st.needs_pso_key;
        let mut pool = st.cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
        let list = pool.entry_mut(list_id);
        let a = &mut list.arena;
        let cmd = VkCmd::Draw(VkDrawCmd {
            pso_id: draw.pso_id,
            pso_key: a.push_str(draw.pso_key, keep_key),
            is_mesh: draw.is_mesh,
            topology: draw.topology,
            targets: a.push_targets(draw.targets, draw.target_subs),
            depth: draw.depth,
            depth_sub: draw.depth_sub,
            viewport: draw.viewport,
            scissor: draw.scissor,
            blend: draw.blend,
            stencil: draw.stencil,
            depth_bounds: draw.depth_bounds,
            root_sources: VkCmdArena::push_slice(&mut a.root_sources, draw.root_sources),
            user_data: VkCmdArena::push_slice(&mut a.user_data, draw.user_data),
            uav_textures: VkCmdArena::push_slice(&mut a.uav_textures, draw.uav_textures),
            shader_writes: draw.shader_writes,
            vertex_vas: VkCmdArena::push_slice(&mut a.vertex_vas, draw.vertex_vas),
            index_va: draw.index_va,
            kind: draw.kind,
        });
        list.cmds.push(cmd);
    }

    pub(crate) fn record_ambient_radiance(list_id: usize, rad_res: usize) {
        if !is_active() || rad_res == 0 {
            return;
        }
        push_cmd(list_id, VkCmd::AmbientRadiance { rad_res });
    }

    pub(crate) fn record_ambient_resolve(
        list_id: usize,
        light_res: usize,
        depth_res: usize,
        level: f32,
        most: f32,
        strength: f32,
        radius: f32,
    ) {
        if !is_active() || light_res == 0 {
            return;
        }
        push_cmd(
            list_id,
            VkCmd::AmbientResolve {
                light_res,
                depth_res,
                level,
                most,
                strength,
                radius,
            },
        );
    }

    pub(crate) fn record_ambient_air(list_id: usize, air_res: usize, air_mult: f32) {
        if !is_active() || air_res == 0 || air_mult <= 0.0 {
            return;
        }
        push_cmd(list_id, VkCmd::AmbientAir { air_res, air_mult });
    }

    pub(crate) fn record_ambient_specular(
        list_id: usize,
        refl_res: usize,
        depth_res: usize,
        level: f32,
        sky_keep: f32,
    ) {
        if !is_active() || refl_res == 0 || level <= 0.0 {
            return;
        }
        push_cmd(
            list_id,
            VkCmd::AmbientSpecular {
                refl_res,
                depth_res,
                level,
                sky_keep,
            },
        );
    }

    pub(crate) fn record_barrier(list_id: usize) {
        if !is_active() {
            return;
        }
        push_cmd(list_id, VkCmd::Barrier);
    }

    pub(crate) fn on_list_reset(list_id: usize) {
        let Some(st) = get() else {
            return;
        };
        if let Ok(mut pool) = st.cmd_lists.lock() {
            pool.reset_list(list_id);
        }
    }

    /// Returns whether `list_id` currently has any Vulkan commands recorded in its `VkCmdList`.
    pub(crate) fn has_recorded_cmds(list_id: usize) -> bool {
        let Some(st) = get() else {
            return false;
        };
        st.cmd_lists
            .lock()
            .ok()
            .is_some_and(|pool| pool.active.get(&list_id).is_some_and(|l| !l.cmds.is_empty()))
    }

    fn tex_subresource(tex: &VulkanTexture) -> vk::ImageSubresourceRange {
        let aspect = if is_depth_format(tex.format) {
            if has_stencil_aspect(tex.format) {
                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
            } else {
                vk::ImageAspectFlags::DEPTH
            }
        } else {
            vk::ImageAspectFlags::COLOR
        };
        vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .level_count(tex.mip_levels.max(1))
            .layer_count(tex.array_layers.max(1))
    }

    fn build_image_barrier(
        layouts: &mut HashMap<usize, vk::ImageLayout>,
        res_id: usize,
        tex: &VulkanTexture,
        new_layout: vk::ImageLayout,
    ) -> Option<vk::ImageMemoryBarrier2<'static>> {
        let new_layout = if new_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            && is_depth_format(tex.format)
        {
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        } else {
            new_layout
        };
        let old_layout = layouts
            .get(&res_id)
            .copied()
            .unwrap_or(vk::ImageLayout::UNDEFINED);
        if old_layout == new_layout {
            return None;
        }
        let (src_stage, src_access) = match old_layout {
            vk::ImageLayout::UNDEFINED => (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
                vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::NONE,
            ),
            vk::ImageLayout::GENERAL => (
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_GRAPHICS,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            ),
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            ),
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL => (
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::ALL_GRAPHICS
                    | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::NONE,
            ),
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            ),
            vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            ),
            _ => (
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE,
            ),
        };
        let (dst_stage, dst_access) = match new_layout {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            ),
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL => (
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::ALL_GRAPHICS
                    | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::SHADER_READ,
            ),
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            ),
            vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            ),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (
                vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            ),
            vk::ImageLayout::GENERAL => (
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_GRAPHICS,
                vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE
                    | vk::AccessFlags2::SHADER_SAMPLED_READ,
            ),
            _ => (
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            ),
        };
        layouts.insert(res_id, new_layout);
        Some(
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)
                .old_layout(old_layout)
                .new_layout(new_layout)
                .image(tex.image)
                .subresource_range(tex_subresource(tex)),
        )
    }

    fn flush_barriers(
        rec: &mut CommandRecorder<'_>,
        mem_bars: &mut Vec<vk::MemoryBarrier2<'static>>,
        img_bars: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
        st: &BridgeState,
    ) {
        if mem_bars.is_empty() && img_bars.is_empty() {
            return;
        }
        rec.pipeline_barriers(mem_bars, img_bars);
        st.vk_barrier_calls.fetch_add(1, Ordering::Relaxed);
        if !mem_bars.is_empty() {
            st.vk_barriers_emitted
                .fetch_add(mem_bars.len() as u64, Ordering::Relaxed);
            mem_bars.clear();
        }
        if !img_bars.is_empty() {
            st.vk_img_barriers_emitted
                .fetch_add(img_bars.len() as u64, Ordering::Relaxed);
            img_bars.clear();
        }
    }

    fn push_img_barrier(
        rec: &mut CommandRecorder<'_>,
        mem_bars: &mut Vec<vk::MemoryBarrier2<'static>>,
        img_bars: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
        barrier: vk::ImageMemoryBarrier2<'static>,
        st: &BridgeState,
    ) {
        if img_bars.iter().any(|b| b.image == barrier.image) {
            flush_barriers(rec, mem_bars, img_bars, st);
        }
        img_bars.push(barrier);
    }

    #[allow(clippy::too_many_arguments)]
    fn queue_tex_transition(
        rec: &mut CommandRecorder<'_>,
        layouts: &mut HashMap<usize, vk::ImageLayout>,
        mem_bars: &mut Vec<vk::MemoryBarrier2<'static>>,
        img_bars: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
        res_id: usize,
        tex: &VulkanTexture,
        new_layout: vk::ImageLayout,
        st: &BridgeState,
    ) {
        if let Some(barrier) = build_image_barrier(layouts, res_id, tex, new_layout) {
            push_img_barrier(rec, mem_bars, img_bars, barrier, st);
        }
    }

    fn transition_tex(
        rec: &mut CommandRecorder<'_>,
        layouts: &mut HashMap<usize, vk::ImageLayout>,
        res_id: usize,
        tex: &VulkanTexture,
        new_layout: vk::ImageLayout,
    ) {
        if let Some(barrier) = build_image_barrier(layouts, res_id, tex, new_layout) {
            rec.pipeline_barriers(&[], std::slice::from_ref(&barrier));
            if let Some(st) = get() {
                st.vk_img_barriers_emitted.fetch_add(1, Ordering::Relaxed);
                st.vk_barrier_calls.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn fit_user_data<'a>(
        pso: &VulkanPipeline,
        bda_count: usize,
        user_data: &'a [u32],
        scratch: &'a mut [u32; 64],
    ) -> &'a [u32] {
        let want_bytes = (pso.push_constant_bytes as usize).saturating_sub(bda_count * 8);
        let want_words = (want_bytes / 4).min(64);
        if user_data.len() == want_words {
            return user_data;
        }
        let copy = user_data.len().min(want_words);
        scratch[..copy].copy_from_slice(&user_data[..copy]);
        scratch[copy..want_words].fill(0);
        &scratch[..want_words]
    }

    /// Flushes and executes all Vulkan commands recorded into `list_ids` in exact
    /// submission order on the 3-slot async `CommandRing`.
    pub(crate) fn on_lists_submitted(list_ids: &[usize]) {
        let Some(st) = get() else {
            return;
        };
        let mut lists_out: Vec<VkCmdList> = Vec::with_capacity(list_ids.len());
        {
            let mut pool = st.cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
            for &id in list_ids {
                if let Some(list) = pool.take(id) {
                    if list.cmds.is_empty() {
                        pool.recycle(list);
                    } else {
                        lists_out.push(list);
                    }
                }
            }
        }
        if lists_out.is_empty() {
            // Upload-only submissions (e.g. `execute_sync_internal(bake_list)` before a
            // character skin bake) record zero draw/dispatch commands into `VkCmdList`.
            // Flush ONLY when a synchronous list upload or coarse-mip promote is pending
            // so unrelated empty lists never steal half-staged `ahead` background batches.
            if st.sync_tex_uploads_pending.load(Ordering::Acquire)
                || st.tex_promotes_pending.load(Ordering::Acquire)
            {
                let _ = flush_pending_uploads_async();
            }
            return;
        }
        // Pre-materialize & import all guest host ranges BEFORE taking `st.cmd_ring` lock
        // (avoids AB-BA deadlock with `watch`/`xmem` -> `title_memory_freeing`).
        let preimp_t0 = Instant::now();
        let unmapped_vas = preimport_batch_host_ranges(st, &lists_out);
        st.vk_preimport_us
            .fetch_add(preimp_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        // While D3D12 co-executes commands on shared live guest RAM, never double-execute
        // guest-RAM-mutating dispatches/buffer-copies from Vulkan unless Vulkan owns execution
        // (`VICTORY_VK_BYPASS_D3D12=1`) or `VICTORY_VK_EXEC_COMPUTE=1` is explicitly set.
        let allow_host_writes = st.bypass_d3d12 || st.exec_shadow_compute;
        {
            let Ok(mut ring_guard) = st.cmd_ring.lock() else {
                let mut pool = st.cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
                for list in lists_out {
                    pool.recycle(list);
                }
                return;
            };
            let _ring_guard_flag = CmdRingThreadGuard::enter();
            if let Some(rs) = ring_guard.as_mut() {
                if let Ok(done) = rs.ring.completed_value() {
                    if let Ok(mut retire) = st.retire_texs.try_lock()
                        && !retire.is_empty()
                    {
                        retire.retain(|(seq, _)| *seq > done);
                    }
                    if let Ok(mut retire_dt) = st.retire_depth_twins.try_lock()
                        && !retire_dt.is_empty()
                    {
                        retire_dt.retain(|(seq, _)| *seq > done);
                    }
                    if let Ok(mut retire_reg) = st.retire_regions.try_lock()
                        && !retire_reg.is_empty()
                    {
                        retire_reg.retain(|(seq, _)| *seq > done);
                    }
                    if let Ok(mut retire_pso) = st.retire_psos.try_lock()
                        && !retire_pso.is_empty()
                    {
                        retire_pso.retain(|(seq, _)| *seq > done);
                    }
                }
                let in_3d = st.buf_srv_writes_ok.load(Ordering::Relaxed) > 0;
                if !(in_3d && st.skip_3d_all) {
                    // Submit 3D intra-frame batches asynchronously on the 64-slot `CommandRing` (waiting only
                    // on `ReadBackTexture` and once per frame after `present_native_frame`), unless
                    // `VICTORY_VK_SYNC_EVERY_BATCH=1` is explicitly requested for debugging.
                    let sync_wait = (in_3d && st.sync_every_batch)
                        || st
                            .diag
                            .as_ref()
                            .is_some_and(|d| d.active_flag.load(Ordering::Relaxed));
                    let _ = execute_batch_chunk(
                        st,
                        rs,
                        allow_host_writes,
                        &mut lists_out,
                        &unmapped_vas,
                        sync_wait,
                    );
                }
            }
        }
        let mut pool = st.cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
        for list in lists_out {
            pool.recycle(list);
        }
    }

    /// Decodes a D3D12 subresource index into `(mip, array_layer, aspect)` including
    /// planar depth-stencil resources (`plane 0 = DEPTH`, `plane 1 = STENCIL`).
    fn decode_d3d12_subresource(
        sub: u32,
        mips: u32,
        layers: u32,
        is_depth: bool,
        has_stencil: bool,
    ) -> Option<(u32, u32, vk::ImageAspectFlags)> {
        let mips = mips.max(1);
        let layers = layers.max(1);
        if has_stencil {
            let plane_stride = mips.saturating_mul(layers).max(1);
            let plane = sub / plane_stride;
            if plane >= 2 {
                return None;
            }
            let rem = sub % plane_stride;
            let mip = rem % mips;
            let layer = rem / mips;
            let aspect = if plane == 1 {
                vk::ImageAspectFlags::STENCIL
            } else {
                vk::ImageAspectFlags::DEPTH
            };
            Some((mip, layer, aspect))
        } else {
            let mip = sub % mips;
            let layer = sub / mips;
            if layer >= layers {
                return None;
            }
            let aspect = if is_depth {
                vk::ImageAspectFlags::DEPTH
            } else {
                vk::ImageAspectFlags::COLOR
            };
            Some((mip, layer, aspect))
        }
    }

    fn uav_clear_subresource(
        th: &TexHandle,
        desc: Option<&[u32; 10]>,
    ) -> vk::ImageSubresourceRange {
        let max_mips = th.tex.mip_levels.max(1);
        let max_layers = th.tex.array_layers.max(1);
        let (base_mip, mip_count, base_layer, layer_count) = if let Some(d) = desc {
            match d[1] {
                // D3D12_UAV_DIMENSION_TEXTURE1D (2), TEXTURE2D (4), TEXTURE3D (8)
                2 | 4 | 8 => (d[2].min(max_mips - 1), 1, 0, 1),
                // D3D12_UAV_DIMENSION_TEXTURE1DARRAY (3), TEXTURE2DARRAY (5)
                3 | 5 => {
                    let bm = d[2].min(max_mips - 1);
                    let bl = d[3].min(max_layers - 1);
                    let lc = if d[4] == u32::MAX || d[4] == 0 {
                        max_layers - bl
                    } else {
                        d[4].min(max_layers - bl).max(1)
                    };
                    (bm, 1, bl, lc)
                }
                _ => (0, max_mips, 0, max_layers),
            }
        } else {
            (0, 1, 0, max_layers)
        };
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(base_mip)
            .level_count(mip_count)
            .base_array_layer(base_layer)
            .layer_count(layer_count)
    }

    struct ActiveRenderPass {
        target_ids: Vec<(usize, (u32, u32), vk::Format)>,
        depth_id: Option<(usize, (u32, u32), vk::Format)>,
        color_keys: Vec<(usize, vk::ImageView)>,
        depth_key: Option<(usize, vk::ImageView)>,
        area: vk::Rect2D,
        wrote_depth: bool,
        wrote_uav: bool,
        depth_read_only: bool,
        color_handles: Vec<(usize, TexHandle)>,
        depth_handle: Option<(usize, TexHandle)>,
        saved_color_atts: Vec<ColorAttachment>,
        saved_depth_att: Option<DepthAttachment>,
        last_vp: Option<[u32; 6]>,
        last_sc: Option<[i32; 4]>,
        last_blend: Option<[u32; 4]>,
        last_stencil: Option<u32>,
        last_db: Option<[u32; 2]>,
        last_topo: Option<vk::PrimitiveTopology>,
        prof_start_q: Option<u32>,
        prof_label: String,
        prof_draws: u32,
        bc_id: Option<u32>,
    }

    #[inline]
    fn lookup_cached_pso(
        st: &BridgeState,
        last_pso: &mut Option<(usize, Arc<CachedPipeline>)>,
        pso_id: usize,
    ) -> Option<Arc<CachedPipeline>> {
        if let Some((id, cached)) = last_pso.as_ref()
            && *id == pso_id
        {
            return Some(cached.clone());
        }
        let found = st
            .pipelines
            .read()
            .ok()
            .and_then(|r| r.get(&pso_id).cloned())?;
        *last_pso = Some((pso_id, found.clone()));
        Some(found)
    }

    fn flush_dirty_compute(
        rec: &mut CommandRecorder<'_>,
        dirty_gpu_write: &mut bool,
        dirty_compute_sync: &mut bool,
        st: &BridgeState,
    ) {
        if *dirty_gpu_write {
            rec.memory_barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            );
            *dirty_gpu_write = false;
            *dirty_compute_sync = false;
            st.vk_barriers_emitted.fetch_add(1, Ordering::Relaxed);
            st.vk_barrier_calls.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    fn push_mem_barrier(
        mem_bars: &mut Vec<vk::MemoryBarrier2<'static>>,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        if mem_bars.iter().any(|b| {
            b.src_stage_mask == src_stage
                && b.src_access_mask == src_access
                && b.dst_stage_mask == dst_stage
                && b.dst_access_mask == dst_access
        }) {
            return;
        }
        mem_bars.push(
            vk::MemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access),
        );
    }

    #[inline]
    fn flush_dirty_transfers(
        mem_bars: &mut Vec<vk::MemoryBarrier2<'static>>,
        dirty_transfer_dsts: &mut Vec<(u64, u64)>,
        dirty_transfer_srcs: &mut Vec<(u64, u64)>,
    ) {
        if !dirty_transfer_dsts.is_empty() {
            push_mem_barrier(
                mem_bars,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            );
            dirty_transfer_dsts.clear();
            dirty_transfer_srcs.clear();
        } else if !dirty_transfer_srcs.is_empty() {
            dirty_transfer_srcs.clear();
        }
    }

    #[inline]
    fn push_dirty_compute_barrier(
        mem_bars: &mut Vec<vk::MemoryBarrier2<'static>>,
        dirty_gpu_write: &mut bool,
        dirty_compute_sync: &mut bool,
    ) {
        if *dirty_gpu_write {
            push_mem_barrier(
                mem_bars,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            );
            *dirty_gpu_write = false;
            *dirty_compute_sync = false;
        }
    }

    #[inline]
    fn push_dirty_compute_to_compute(
        mem_bars: &mut Vec<vk::MemoryBarrier2<'static>>,
        dirty_gpu_write: &mut bool,
        dirty_compute_sync: &mut bool,
    ) {
        if *dirty_gpu_write {
            push_mem_barrier(
                mem_bars,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            );
            *dirty_gpu_write = false;
            *dirty_compute_sync = false;
        }
    }

    #[inline]
    fn push_dirty_compute_to_indirect_compute(
        mem_bars: &mut Vec<vk::MemoryBarrier2<'static>>,
        dirty_gpu_write: &mut bool,
        dirty_compute_sync: &mut bool,
    ) {
        if *dirty_gpu_write {
            push_mem_barrier(
                mem_bars,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            );
            *dirty_gpu_write = false;
            *dirty_compute_sync = false;
        }
    }

    #[inline]
    fn push_dirty_compute_to_graphics(
        mem_bars: &mut Vec<vk::MemoryBarrier2<'static>>,
        dirty_gpu_write: &mut bool,
        dirty_compute_sync: &mut bool,
    ) {
        if *dirty_gpu_write {
            push_mem_barrier(
                mem_bars,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            );
            *dirty_gpu_write = false;
            *dirty_compute_sync = false;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn queue_close_active_pass(
        rec: &mut CommandRecorder<'_>,
        layouts: &mut HashMap<usize, vk::ImageLayout>,
        mem_bars: &mut Vec<vk::MemoryBarrier2<'static>>,
        img_bars: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
        active: &mut Option<ActiveRenderPass>,
        st: &BridgeState,
        profiler: Option<&mut GpuProfiler>,
        breadcrumbs: Option<&mut GpuBreadcrumbs>,
        mut diag_ctx: Option<&mut DiagBatchCtx>,
    ) {
        let Some(ap) = active.take() else {
            return;
        };
        rec.end_rendering();
        if let (Some(bc), Some(id)) = (breadcrumbs, ap.bc_id) {
            bc.end(rec, id);
        }
        let pass_lbl = if ap.prof_draws > 1 {
            format!("{}+{}", ap.prof_label, ap.prof_draws - 1)
        } else {
            ap.prof_label.clone()
        };
        if let (Some(p), Some(sq)) = (profiler, ap.prof_start_q) {
            p.end_span(rec, Some(sq), "render_pass", pass_lbl.clone());
        }
        for (tid, th) in &ap.color_handles {
            if th.can_sample {
                queue_tex_transition(
                    rec,
                    layouts,
                    mem_bars,
                    img_bars,
                    *tid,
                    &th.tex,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    st,
                );
            }
        }
        if let Some((did, ref dh)) = ap.depth_handle
            && dh.can_sample
        {
            queue_tex_transition(
                rec,
                layouts,
                mem_bars,
                img_bars,
                did,
                &dh.tex,
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                st,
            );
        }
        // Only emit a global graphics->all-commands memory barrier when the pass executed
        // shader UAV/SSBO writes or targeted non-sampled attachments; normal sampled RT/DS
        // transitions already carry full image layout + memory visibility dependencies.
        let any_non_sample = ap.color_handles.iter().any(|(_, th)| !th.can_sample)
            || ap.depth_handle.as_ref().is_some_and(|(_, dh)| !dh.can_sample);
        let no_attachments = ap.color_handles.is_empty() && ap.depth_handle.is_none();
        if ap.wrote_uav || any_non_sample || no_attachments {
            push_mem_barrier(
                mem_bars,
                vk::PipelineStageFlags2::ALL_GRAPHICS,
                vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            );
        }
        if let (Some(diag), Some(dctx)) = (&st.diag, diag_ctx.as_deref_mut()) {
            for (rt_i, (tid, th)) in ap.color_handles.iter().enumerate() {
                diag_queue_snap(
                    st,
                    diag,
                    dctx,
                    rec,
                    layouts,
                    mem_bars,
                    img_bars,
                    format!("RP(rt{rt_i}/{}):{pass_lbl}", ap.color_handles.len()),
                    *tid,
                    th,
                );
            }
        }
    }

    /// Splits a coalesced dynamic render pass in place (`end_rendering` + immediate `begin_rendering`
    /// with `LOAD_OP_LOAD`) at `MAX_PASS_DRAWS` to preserve GPU preemption without image transitions
    /// or `ALL_GRAPHICS -> ALL_COMMANDS` global memory stalls.
    fn split_active_pass_in_place(
        rec: &mut CommandRecorder<'_>,
        ap: &mut ActiveRenderPass,
        profiler: Option<&mut GpuProfiler>,
        breadcrumbs: Option<&mut GpuBreadcrumbs>,
        frame_num: u64,
        pso_key: &str,
    ) {
        rec.end_rendering();
        // Plan A Fase 2: drain graphics SSBO/image UAV writes across pass splits so draw 33+
        // never observes stale UAV memory (previously masked by `VICTORY_VK_BREADCRUMBS=1`).
        if ap.wrote_uav {
            rec.memory_barrier(
                vk::PipelineStageFlags2::ALL_GRAPHICS,
                vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            );
            ap.wrote_uav = false;
        }
        if let Some(bc) = breadcrumbs {
            if let Some(id) = ap.bc_id.take() {
                bc.end(rec, id);
            }
            ap.bc_id = Some(bc.begin(
                rec,
                frame_num,
                "RenderPass",
                pso_key.to_string(),
                format!(
                    "split area={}x{} rts={} ds={}",
                    ap.area.extent.width,
                    ap.area.extent.height,
                    ap.saved_color_atts.len(),
                    ap.saved_depth_att.is_some()
                ),
                0,
                0,
            ));
        }
        if let Some(p) = profiler {
            if let Some(sq) = ap.prof_start_q.take() {
                let lbl = if ap.prof_draws > 1 {
                    format!("{}+{}", ap.prof_label, ap.prof_draws - 1)
                } else {
                    ap.prof_label.clone()
                };
                p.end_span(rec, Some(sq), "render_pass", lbl);
            }
            ap.prof_start_q = p.begin_span(rec);
        }
        ap.prof_label = pso_key.to_string();
        ap.prof_draws = 0;
        ap.last_vp = None;
        ap.last_sc = None;
        ap.last_blend = None;
        ap.last_stencil = None;
        ap.last_db = None;
        ap.last_topo = None;
        rec.begin_rendering(ap.area, &ap.saved_color_atts, ap.saved_depth_att.as_ref());
    }

    fn flush_slab_uploads(
        st: &BridgeState,
        rec: &mut CommandRecorder<'_>,
        batch_slab_staging: &mut Vec<Arc<MappedBdaBuffer>>,
        recorded_gpu_work: &mut bool,
        mut profiler: Option<&mut GpuProfiler>,
    ) {
        wait_sparse_init_idle(st);
        if !st.slab_uploads_pending.load(Ordering::Acquire) {
            return;
        }
        let (pending_zero_fills, pending_host, pending_dev) = {
            let Ok(mut q) = st.slab_uploads.lock() else {
                return;
            };
            st.slab_uploads_pending.store(false, Ordering::Release);
            if q.pending_zero_fills.is_empty()
                && q.pending_host.is_empty()
                && q.pending_dev.is_empty()
            {
                return;
            }
            (
                std::mem::take(&mut q.pending_zero_fills),
                std::mem::take(&mut q.pending_host),
                std::mem::take(&mut q.pending_dev),
            )
        };
        let ssq = profiler.as_deref_mut().and_then(|p| p.begin_span(rec));
        // Plan A Fase 2: unconditionally guard slab copies against prior in-flight GPU reads/
        // writes (even when `!is_pipelined()`, intra-frame batches execute asynchronously).
        rec.memory_barrier(
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        let dev = &st.backend.device.device;
        let had_fills = !pending_zero_fills.is_empty();
        if had_fills {
            for (dst_buf, dst_off, len) in pending_zero_fills {
                unsafe { dev.cmd_fill_buffer(rec.raw(), dst_buf, dst_off, len, 0) };
            }
            if !pending_host.is_empty() || !pending_dev.is_empty() {
                rec.memory_barrier(
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
            }
        }
        let had_host = !pending_host.is_empty();
        // Coalesce consecutive disjoint copies sharing `(src_buf, dst_buf)` into a single
        // `vkCmdCopyBuffer`. If a newer copy overlaps an earlier destination range in the same
        // batch (VUID-vkCmdCopyBuffer-pRegions-00117), flush and emit a `TRANSFER -> TRANSFER`
        // barrier first so destination overwrite ordering is strictly preserved.
        let mut copy_regions: Vec<vk::BufferCopy> = Vec::with_capacity(64);
        let mut cur_pair: Option<(vk::Buffer, vk::Buffer)> = None;
        for (src_chunk, src_off, dst_buf, dst_off, len) in pending_host {
            let pair = (src_chunk.buffer, dst_buf);
            let dst_end = dst_off.saturating_add(len);
            let overlaps = cur_pair == Some(pair)
                && copy_regions.iter().any(|r| {
                    r.dst_offset < dst_end && dst_off < r.dst_offset.saturating_add(r.size)
                });
            if cur_pair != Some(pair) || overlaps {
                if let Some((sb, db)) = cur_pair
                    && !copy_regions.is_empty()
                {
                    unsafe { dev.cmd_copy_buffer(rec.raw(), sb, db, &copy_regions) };
                    copy_regions.clear();
                    if overlaps || db == dst_buf {
                        rec.memory_barrier(
                            vk::PipelineStageFlags2::TRANSFER,
                            vk::AccessFlags2::TRANSFER_WRITE,
                            vk::PipelineStageFlags2::TRANSFER,
                            vk::AccessFlags2::TRANSFER_WRITE,
                        );
                    }
                }
                cur_pair = Some(pair);
            }
            if let Some(last) = copy_regions.last_mut()
                && last.src_offset + last.size == src_off
                && last.dst_offset + last.size == dst_off
            {
                last.size += len;
            } else {
                copy_regions.push(vk::BufferCopy {
                    src_offset: src_off,
                    dst_offset: dst_off,
                    size: len,
                });
            }
            if !batch_slab_staging
                .iter()
                .any(|c| c.buffer == src_chunk.buffer)
            {
                batch_slab_staging.push(src_chunk);
            }
        }
        if let Some((sb, db)) = cur_pair
            && !copy_regions.is_empty()
        {
            unsafe { dev.cmd_copy_buffer(rec.raw(), sb, db, &copy_regions) };
        }
        if !pending_dev.is_empty() {
            if had_host {
                rec.memory_barrier(
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                );
            }
            for (src_buf, src_off, dst_buf, dst_off, len) in pending_dev {
                rec.copy_buffer(src_buf, src_off, dst_buf, dst_off, len);
            }
        }
        rec.memory_barrier(
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        );
        if let Some(p) = profiler {
            p.end_span(rec, ssq, "slab_up", "flush_slab_uploads");
        }
        *recorded_gpu_work = true;
    }

    fn clear_rects_to_areas(
        rects: &[[i32; 4]],
        mip_w: u32,
        mip_h: u32,
    ) -> Vec<vk::Rect2D> {
        if rects.is_empty() {
            return vec![vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: mip_w,
                    height: mip_h,
                },
            }];
        }
        rects
            .iter()
            .filter_map(|r| {
                let x0 = r[0].clamp(0, mip_w as i32);
                let y0 = r[1].clamp(0, mip_h as i32);
                let x1 = r[2].clamp(x0, mip_w as i32);
                let y1 = r[3].clamp(y0, mip_h as i32);
                let w = (x1 - x0) as u32;
                let h = (y1 - y0) as u32;
                (w > 0 && h > 0).then_some(vk::Rect2D {
                    offset: vk::Offset2D { x: x0, y: y0 },
                    extent: vk::Extent2D {
                        width: w,
                        height: h,
                    },
                })
            })
            .collect()
    }

    fn execute_batch_chunk(
        st: &BridgeState,
        rs: &mut RingState,
        allow_host_writes: bool,
        lists: &mut [VkCmdList],
        unmapped_vas: &HashSet<usize>,
        sync_wait: bool,
    ) -> (bool, bool) {
        let rec_t0 = Instant::now();
        let completed_done = rs.ring.completed_value().unwrap_or(0);
        if completed_done > 0 {
            rs.in_flight_vb_overflow.retain(|(s, _)| *s > completed_done);
            recycle_slab_staging(st, completed_done);
            recycle_tex_staging(st, completed_done);
        }
        let mut rec = match rs.ring.begin() {
            Ok(r) => r,
            Err(e) => {
                let es = format!("{e:#}");
                mark_device_lost(st, &es);
                if let Some(bc) = rs.breadcrumbs.as_mut() {
                    bc.dump_on_hang(st, "CommandRing::begin");
                }
                static ERR: AtomicU64 = AtomicU64::new(0);
                if ERR.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::warn!(error = %es, "[victory-vulkan] CommandRing::begin failed");
                }
                return (false, false);
            }
        };
        rs.mem_bars.clear();
        rs.img_bars.clear();
        rs.batch_bda_cache.clear();
        rs.batch_buf_cache.clear();
        rs.batch_tex_cache.clear();
        let mem_bars = &mut rs.mem_bars;
        let img_bars = &mut rs.img_bars;
        let batch_bda_cache = &mut rs.batch_bda_cache;
        let batch_buf_cache = &mut rs.batch_buf_cache;
        let batch_tex_cache = &mut rs.batch_tex_cache;
        let layouts = &mut rs.tex_layouts;
        let pending_promotes = &mut rs.pending_promotes;
        let mut pending_uploads = drain_pending_tex_uploads(st);
        let dirty_gpu_write = &mut rs.dirty_gpu_write;
        let dirty_compute_sync = &mut rs.dirty_compute_sync;
        let mut profiler = rs.profiler.as_mut();
        let mut breadcrumbs = rs.breadcrumbs.as_mut();
        let frame_num = st.vk_presents_ok.load(Ordering::Relaxed);
        if let Some(p) = profiler.as_deref_mut() {
            p.maybe_reset(&mut rec, completed_done);
        }
        let vb_staging = rs.vb_staging.as_ref();
        let vb_cursor = &mut rs.vb_cursor;
        let vb_half = rs.vb_half;
        let vb_overflow_active = &mut rs.vb_overflow_active;
        let mut batch_vb_overflow: Vec<Arc<MappedBdaBuffer>> = Vec::new();
        let rb_arc = rs.readback.as_ref().cloned();
        let rb_buf_info = rb_arc.as_ref().map(|r| (r.buffer, r.mapped, r.capacity));
        let rb_cursor = &mut rs.rb_cursor;
        let rb_half = rs.rb_half;
        let stencil_scratch = rs.stencil_scratch.as_ref().map(|s| (s.buffer, s.capacity));
        let zero_buf = &mut rs.zero_buf;
        let indirect_scratch = rs.indirect_scratch.as_ref();
        let indirect_cursor = &mut rs.indirect_cursor;
        let indirect_half = rs.indirect_half;
        let mut batch_slab_staging: Vec<Arc<MappedBdaBuffer>> = Vec::new();
        let mut batch_tex_staging: Vec<Arc<TexStagingChunk>> = Vec::new();
        let mut pending_readbacks: Vec<(usize, ReadbackStorage, usize, usize, usize, usize, usize)> =
            Vec::new();
        let mut batch_upload_texs: Vec<Arc<VulkanTexture>> = Vec::new();
        let mut batch_had_tex_uploads = false;
        let batch_len: usize = lists.iter().map(|l| l.cmds.len()).sum();
        let in_3d = st.buf_srv_writes_ok.load(Ordering::Relaxed) > 0;
        let filter_cmds = in_3d && (st.skip_3d_compute || st.skip_3d_draw || st.skip_draw_uav);
        let mut recorded_gpu_work = false;
        flush_slab_uploads(
            st,
            &mut rec,
            &mut batch_slab_staging,
            &mut recorded_gpu_work,
            profiler.as_deref_mut(),
        );
        if !pending_promotes.is_empty() {
            st.tex_promotes_pending.store(false, Ordering::Release);
            let ok = record_pending_promotes(
                st,
                &mut rec,
                layouts,
                mem_bars,
                img_bars,
                pending_promotes,
                &mut batch_upload_texs,
            );
            recorded_gpu_work |= ok;
            batch_had_tex_uploads |= ok;
        }
        if !pending_uploads.is_empty() {
            let up_sq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
            let ok = record_pending_uploads(
                st,
                &mut rec,
                layouts,
                mem_bars,
                img_bars,
                &mut pending_uploads,
                &mut batch_upload_texs,
                &mut batch_tex_staging,
            );
            if ok && let Some(p) = profiler.as_deref_mut() {
                p.end_span(&mut rec, up_sq, "uploads", "batch_uploads");
            }
            recorded_gpu_work |= ok;
            batch_had_tex_uploads |= ok;
        }
        // Zero-initialize and transition newly created / UAV-bound storage images from
        // UNDEFINED -> TRANSFER_DST_OPTIMAL (clear to 0) -> GENERAL so bindless `OpImageWrite`
        // dispatches and early SRV reads (e.g. ped sun-tan 256x256 R10G10B10A2 UAVs,
        // matching D3D12's zero-initialized committed/placed memory) never observe UNDEFINED
        // layout or uninitialized VRAM garbage.
        if st.pending_uav_inits_flag.swap(false, Ordering::AcqRel)
            && let Ok(mut pend) = st.pending_uav_inits.lock()
            && !pend.is_empty()
        {
            let ids: Vec<usize> = pend.drain(..).collect();
            drop(pend);
            let mut to_clear: Vec<(usize, TexHandle)> = Vec::new();
            let mut seen_ids = HashSet::with_capacity(ids.len());
            for tid in ids {
                if !seen_ids.insert(tid) || layouts.contains_key(&tid) {
                    continue;
                }
                if let Some(th) = materialize_texture(st, tid, false)
                    && th.can_storage
                {
                    if !is_depth_format(th.tex.format) {
                        queue_tex_transition(
                            &mut rec,
                            layouts,
                            mem_bars,
                            img_bars,
                            tid,
                            &th.tex,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            st,
                        );
                        to_clear.push((tid, th));
                    } else {
                        queue_tex_transition(
                            &mut rec,
                            layouts,
                            mem_bars,
                            img_bars,
                            tid,
                            &th.tex,
                            vk::ImageLayout::GENERAL,
                            st,
                        );
                    }
                }
            }
            flush_barriers(&mut rec, mem_bars, img_bars, st);
            if !to_clear.is_empty() {
                let zero = vk::ClearColorValue { uint32: [0; 4] };
                for (tid, th) in &to_clear {
                    let sub = vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .base_mip_level(0)
                        .level_count(th.tex.mip_levels)
                        .base_array_layer(0)
                        .layer_count(th.tex.array_layers);
                    // SAFETY: image is in TRANSFER_DST_OPTIMAL, has TRANSFER_DST usage,
                    // and is a non-depth uncompressed storage color format.
                    unsafe {
                        st.backend.device.device.cmd_clear_color_image(
                            rec.raw(),
                            th.tex.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &zero,
                            &[sub],
                        );
                    }
                    queue_tex_transition(
                        &mut rec,
                        layouts,
                        mem_bars,
                        img_bars,
                        *tid,
                        &th.tex,
                        vk::ImageLayout::GENERAL,
                        st,
                    );
                }
                flush_barriers(&mut rec, mem_bars, img_bars, st);
                recorded_gpu_work = true;
            }
        }
        static BARRIER_PER_DISPATCH: OnceLock<bool> = OnceLock::new();
        let barrier_per_dispatch = *BARRIER_PER_DISPATCH.get_or_init(|| {
            std::env::var_os("VICTORY_VK_BARRIER_PER_DISPATCH").is_some_and(|v| v == "1")
        });
        static MAX_PASS_DRAWS: OnceLock<u32> = OnceLock::new();
        let max_pass_draws = *MAX_PASS_DRAWS.get_or_init(|| {
            std::env::var("VICTORY_VK_MAX_PASS_DRAWS")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(32)
        });
        let mut active_pass: Option<ActiveRenderPass> = None;
        let mut last_pso: Option<(usize, Arc<CachedPipeline>)> = None;
        let mut diag_ctx = if let Some(diag) = &st.diag
            && diag.active_flag.load(Ordering::Relaxed)
        {
            create_staging_buffer(
                &st.backend.device,
                192 << 20,
                vk::BufferUsageFlags::TRANSFER_DST,
            )
            .map(|rb| DiagBatchCtx {
                rb,
                cursor: 0,
                snaps: Vec::new(),
                seen_counts: HashMap::new(),
            })
        } else {
            None
        };
        let mut bdas: Vec<vk::DeviceAddress> = Vec::with_capacity(8);
        let mut uav_handles: Vec<(usize, TexHandle)> = Vec::with_capacity(8);
        let mut depth_uav_syncs: Vec<(usize, TexHandle, DepthUavTwins)> = Vec::with_capacity(4);
        let mut color_handles: Vec<(usize, TexHandle, vk::ImageView, u32)> = Vec::with_capacity(8);
        let mut color_keys: Vec<(usize, vk::ImageView)> = Vec::with_capacity(8);
        let mut color_atts: Vec<ColorAttachment> = Vec::with_capacity(8);
        let mut bound_vbs: Vec<(u32, vk::Buffer, u64, u64)> = Vec::with_capacity(8);
        let mut draw_uav_handles: Vec<(usize, TexHandle)> = Vec::with_capacity(4);
        let mut dirty_uav_reads: Vec<(usize, TexHandle)> = Vec::with_capacity(8);
        let mut dirty_transfer_dsts: Vec<(u64, u64)> = Vec::with_capacity(8);
        let mut dirty_transfer_srcs: Vec<(u64, u64)> = Vec::with_capacity(8);
        let mut resolve_root_cached = |src: VkRootSource| -> Option<vk::DeviceAddress> {
            match src {
                VkRootSource::GuestVa(va) => {
                    if let Some(&cached) = batch_bda_cache.get(&(va, false)) {
                        return cached;
                    }
                    if unmapped_vas.contains(&(va as usize)) {
                        batch_bda_cache.insert((va, false), None);
                        return None;
                    }
                    let req_len = root_va_req_len(va);
                    if let Some(bda) = translate_bda_or_import(st, va as usize, req_len) {
                        batch_bda_cache.insert((va, false), Some(bda));
                        Some(bda)
                    } else {
                        stage_cbv_bda(st, va as usize, req_len.min(65_536))
                    }
                }
                VkRootSource::GuestUav(va) => {
                    if let Some(&cached) = batch_bda_cache.get(&(va, true)) {
                        return cached;
                    }
                    if unmapped_vas.contains(&(va as usize)) {
                        batch_bda_cache.insert((va, true), None);
                        return None;
                    }
                    let req_len = if let Some((start, blen)) = crate::shadow::extent(va) {
                        mark_mem_dir_writable(st, start, blen);
                        (start + blen).saturating_sub(va).clamp(16, 64 << 20) as usize
                    } else {
                        let wlen = crate::memory::structure_extent_from(va)
                            .or_else(|| crate::memory::packed_structure_len(va))
                            .unwrap_or(4 << 20)
                            .clamp(65_536, 64 << 20);
                        mark_mem_dir_writable(st, va, wlen);
                        16
                    };
                    let res = translate_bda_or_import(st, va as usize, req_len);
                    batch_bda_cache.insert((va, true), res);
                    res
                }
                VkRootSource::StridesTable => st.aux_strides.as_ref().map(|b| b.bda),
                VkRootSource::ViewAddressesTable => st
                    .aux_strides
                    .as_ref()
                    .map(|b| b.bda + crate::descriptor::host::VIEW_ADDRESSES_OFFSET),
                VkRootSource::MemoryDirectory => st.aux_memory_dir.as_ref().map(|b| b.bda),
                VkRootSource::RtTable => st.aux_rt_table.as_ref().map(|b| b.bda),
                VkRootSource::RtCounts => st.aux_rt_counts.as_ref().map(|b| b.bda),
                VkRootSource::MemoryFaults => st.aux_faults.as_ref().map(|b| b.bda),
                VkRootSource::CodeTable(bda) => (bda != 0).then_some(bda),
                VkRootSource::ScratchNull => st.aux_scratch.as_ref().map(|b| b.bda),
            }
        };
        let mut translate_buf_cached = |va: usize, len: usize| -> Option<(vk::Buffer, u64)> {
            if let Some(&cached) = batch_buf_cache.get(&(va, len)) {
                return cached;
            }
            if unmapped_vas.contains(&va) {
                batch_buf_cache.insert((va, len), None);
                return None;
            }
            let res = translate_buffer_or_import(st, va, len);
            batch_buf_cache.insert((va, len), res);
            res
        };
        let mut materialize_tex_cached = |res_id: usize, priority_rt: bool| -> Option<TexHandle> {
            if res_id == 0 {
                return None;
            }
            if let Some(th) = batch_tex_cache.get(&res_id) {
                return Some(th.clone());
            }
            let th = materialize_texture(st, res_id, priority_rt)?;
            batch_tex_cache.insert(res_id, th.clone());
            Some(th)
        };
        let flush_uav_reads = |rec: &mut CommandRecorder<'_>,
                               layouts: &mut HashMap<usize, vk::ImageLayout>,
                               mem_bars: &mut Vec<vk::MemoryBarrier2<'static>>,
                               img_bars: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
                               dirty: &mut Vec<(usize, TexHandle)>,
                               keep: &[usize]| {
            if dirty.is_empty() {
                return;
            }
            dirty.retain(|(tid, th)| {
                if keep.contains(tid) {
                    true
                } else {
                    if th.can_sample {
                        queue_tex_transition(
                            rec,
                            layouts,
                            mem_bars,
                            img_bars,
                            *tid,
                            &th.tex,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            st,
                        );
                    }
                    false
                }
            });
        };
        let mut n_draw = 0u32;
        let mut n_mesh = 0u32;
        let mut n_disp = 0u32;
        let mut n_disp_ind = 0u32;
        let mut n_copy = 0u32;
        let mut n_ambient = 0u32;
        let mut tail_keys: [usize; 8] = [0; 8];
        let mut tail_idx = 0usize;

        #[derive(Clone, Copy)]
        enum ScanCmd {
            NonDraw,
            Draw {
                writes: bool,
            },
            IndirectDraw {
                kind: IndirectKind,
                args_va: u64,
                stride: u32,
                max_count: u32,
                count_va: Option<u64>,
                writes: bool,
            },
        }
        let clamp_indirect_one = |rec: &mut CommandRecorder<'_>,
                                  clamper: &IndirectClamper,
                                  scratch: &MappedBdaBuffer,
                                  cursor: &mut usize,
                                  args_va: u64,
                                  count_va: Option<u64>,
                                  kind: IndirectKind,
                                  src_stride: u32,
                                  max_count: u32|
         -> Option<(vk::Buffer, u64, u32)> {
            if max_count == 0 {
                return None;
            }
            let dst_stride = kind.min_stride();
            let src_req = (src_stride as usize)
                .saturating_mul(max_count as usize)
                .max(dst_stride as usize);
            let src_bda = translate_bda_or_import(st, args_va as usize, src_req)?;
            let count_bda = match count_va {
                Some(cva) => translate_bda_or_import(st, cva as usize, 4)?,
                None => 0,
            };
            let dst_bytes = (dst_stride as usize).saturating_mul(max_count as usize);
            let half_cap = scratch.capacity / 2;
            if dst_bytes == 0 || dst_bytes > half_cap {
                if dst_bytes > half_cap {
                    static IND_CAP_WARN: AtomicU64 = AtomicU64::new(0);
                    if IND_CAP_WARN.fetch_add(1, Ordering::Relaxed) < 8 {
                        tracing::warn!(
                            dst_bytes,
                            half_cap,
                            max_count,
                            ?kind,
                            "[victory-vulkan] indirect_scratch single draw exceeded half capacity; returning None"
                        );
                    }
                }
                return None;
            }
            let half_base = (indirect_half & 1) * half_cap;
            let half_end = half_base + half_cap;
            let off = (*cursor).clamp(half_base, half_end).next_multiple_of(16);
            if off.saturating_add(dst_bytes) > half_end {
                static IND_FULL_WARN: AtomicU64 = AtomicU64::new(0);
                if IND_FULL_WARN.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::warn!(
                        indirect_half,
                        used = off.saturating_sub(half_base),
                        dst_bytes,
                        half_cap,
                        max_count,
                        ?kind,
                        "[victory-vulkan] indirect_scratch half exhausted; returning None"
                    );
                }
                return None;
            }
            *cursor = off + dst_bytes;
            clamper.record_clamp(
                rec,
                src_bda,
                scratch.bda + off as u64,
                count_bda,
                kind,
                src_stride,
                dst_stride,
                max_count,
            );
            Some((scratch.buffer, off as u64, dst_stride))
        };
        let mut scan_cmds: Vec<ScanCmd> = Vec::new();
        let mut preclamped_indirect: HashMap<usize, (vk::Buffer, u64, u32)> = HashMap::new();
        let mut rt_submit_tags = crate::vk_rt::VkRtBatchSubmitTags::default();
        if crate::vk_rt::is_working() {
            flush_barriers(&mut rec, mem_bars, img_bars, st);
            let rt_sq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
            crate::vk_rt::execute_pending_compactions(&mut rec, frame_num, &mut recorded_gpu_work);
            if let Some(p) = profiler.as_deref_mut() {
                p.end_span(&mut rec, rt_sq, "rt", "compactions");
            }
        }

        for list in lists.iter_mut() {
            let arena = &list.arena;
            scan_cmds.clear();
            preclamped_indirect.clear();
            if st.indirect_clamper.is_some()
                && indirect_scratch.is_some()
                && list.cmds.iter().any(|c| {
                    matches!(
                        c,
                        VkCmd::Draw(d)
                            if matches!(
                                d.kind,
                                VkDrawKind::Indirect { .. }
                                    | VkDrawKind::IndexedIndirect { .. }
                                    | VkDrawKind::MeshIndirect { .. }
                            )
                    )
                })
            {
                scan_cmds.reserve(list.cmds.len());
                for c in &list.cmds {
                    match c {
                        VkCmd::Draw(d) => match d.kind {
                            VkDrawKind::Indirect {
                                args_va,
                                stride,
                                max_count,
                                count_va,
                            } => scan_cmds.push(ScanCmd::IndirectDraw {
                                kind: IndirectKind::Draw,
                                args_va,
                                stride,
                                max_count,
                                count_va,
                                writes: d.shader_writes,
                            }),
                            VkDrawKind::IndexedIndirect {
                                args_va,
                                stride,
                                max_count,
                                count_va,
                            } => scan_cmds.push(ScanCmd::IndirectDraw {
                                kind: IndirectKind::Indexed,
                                args_va,
                                stride,
                                max_count,
                                count_va,
                                writes: d.shader_writes,
                            }),
                            VkDrawKind::MeshIndirect {
                                args_va,
                                stride,
                                max_count,
                                count_va,
                            } => scan_cmds.push(ScanCmd::IndirectDraw {
                                kind: IndirectKind::Mesh,
                                args_va,
                                stride,
                                max_count,
                                count_va,
                                writes: d.shader_writes,
                            }),
                            _ => scan_cmds.push(ScanCmd::Draw {
                                writes: d.shader_writes,
                            }),
                        },
                        _ => scan_cmds.push(ScanCmd::NonDraw),
                    }
                }
            }
            for (cmd_idx, cmd) in list.cmds.drain(..).enumerate() {
                if filter_cmds {
                    let skip = match &cmd {
                        VkCmd::Dispatch { .. } | VkCmd::DispatchIndirect { .. } => st.skip_3d_compute,
                        VkCmd::Draw(d) => {
                            st.skip_3d_draw || (st.skip_draw_uav && !d.uav_textures.is_empty())
                        }
                        _ => false,
                    };
                    if skip {
                        continue;
                    }
                }
                match &cmd {
                    VkCmd::Draw(d) if d.is_mesh => {
                        n_mesh += 1;
                        tail_keys[tail_idx & 7] = d.pso_id;
                        tail_idx += 1;
                    }
                    VkCmd::Draw(d) => {
                        n_draw += 1;
                        tail_keys[tail_idx & 7] = d.pso_id;
                        tail_idx += 1;
                    }
                    VkCmd::Dispatch { pso_id, .. } => {
                        n_disp += 1;
                        tail_keys[tail_idx & 7] = *pso_id;
                        tail_idx += 1;
                    }
                    VkCmd::DispatchIndirect { pso_id, .. } => {
                        n_disp_ind += 1;
                        tail_keys[tail_idx & 7] = *pso_id;
                        tail_idx += 1;
                    }
                    VkCmd::CopyResource { .. }
                    | VkCmd::CopyTextureRegion { .. }
                    | VkCmd::CopyBufferToTexture { .. }
                    | VkCmd::CopyBuffer { .. } => n_copy += 1,
                    VkCmd::AmbientRadiance { .. }
                    | VkCmd::AmbientResolve { .. }
                    | VkCmd::AmbientAir { .. }
                    | VkCmd::AmbientSpecular { .. } => n_ambient += 1,
                    _ => {}
                }
                if !matches!(cmd, VkCmd::Draw(_)) {
                    queue_close_active_pass(
                        &mut rec,
                        layouts,
                        mem_bars,
                        img_bars,
                        &mut active_pass,
                        st,
                        profiler.as_deref_mut(),
                        breadcrumbs.as_deref_mut(),
                        diag_ctx.as_mut(),
                    );
                    if st.slab_uploads_pending.load(Ordering::Acquire) {
                        flush_dirty_transfers(mem_bars, &mut dirty_transfer_dsts, &mut dirty_transfer_srcs);
                        push_dirty_compute_barrier(mem_bars, dirty_gpu_write, dirty_compute_sync);
                        flush_barriers(&mut rec, mem_bars, img_bars, st);
                        flush_slab_uploads(
                            st,
                            &mut rec,
                            &mut batch_slab_staging,
                            &mut recorded_gpu_work,
                            profiler.as_deref_mut(),
                        );
                    }
                }
                if !matches!(
                    cmd,
                    VkCmd::Dispatch { .. } | VkCmd::DispatchIndirect { .. } | VkCmd::Barrier
                ) {
                    flush_uav_reads(
                        &mut rec,
                        layouts,
                        mem_bars,
                        img_bars,
                        &mut dirty_uav_reads,
                        &[],
                    );
                }
                if !matches!(cmd, VkCmd::CopyBuffer { .. }) {
                    flush_dirty_transfers(mem_bars, &mut dirty_transfer_dsts, &mut dirty_transfer_srcs);
                }
                if matches!(cmd, VkCmd::Barrier) {
                    if *dirty_gpu_write {
                        *dirty_compute_sync = true;
                    }
                } else if !matches!(
                    cmd,
                    VkCmd::Draw(_) | VkCmd::Dispatch { .. } | VkCmd::DispatchIndirect { .. }
                ) {
                    push_dirty_compute_barrier(mem_bars, dirty_gpu_write, dirty_compute_sync);
                }
            match cmd {
                VkCmd::ClearColor {
                    res_id,
                    sub,
                    color,
                    rects,
                } => {
                    if let Some(th) = materialize_tex_cached(res_id, true)
                        && th.can_rt
                        && let Some(rt_view) = th.view_for_rt_sub(th.tex.format, sub.0, sub.1)
                    {
                        let mip = sub.0.min(th.tex.mip_levels.saturating_sub(1));
                        let mip_w = (th.tex.width >> mip).max(1);
                        let mip_h = (th.tex.height >> mip).max(1);
                        let areas = clear_rects_to_areas(&rects, mip_w, mip_h);
                        if !areas.is_empty() {
                            let csq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                            queue_tex_transition(
                                &mut rec,
                                layouts,
                                mem_bars,
                                img_bars,
                                res_id,
                                &th.tex,
                                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                                st,
                            );
                            flush_barriers(&mut rec, mem_bars, img_bars, st);
                            for area in areas {
                                rec.begin_rendering(
                                    area,
                                    &[ColorAttachment::clear(rt_view, color)],
                                    None,
                                );
                                rec.end_rendering();
                            }
                            if th.can_sample {
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    res_id,
                                    &th.tex,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                    st,
                                );
                            }
                            if let Some(p) = profiler.as_deref_mut() {
                                p.end_span(&mut rec, csq, "clear", "ClearColor");
                            }
                            st.last_rendered_rt.store(res_id, Ordering::Relaxed);
                            st.vk_clears_ok.fetch_add(1, Ordering::Relaxed);
                            recorded_gpu_work = true;
                        }
                    }
                }
                VkCmd::ClearUavUint {
                    res_id,
                    desc,
                    values,
                } => {
                    if let Some(th) = materialize_tex_cached(res_id, false)
                        && !is_depth_format(th.tex.format)
                    {
                        if let Some(diag) = &st.diag {
                            let is_int = matches!(
                                th.tex.format,
                                vk::Format::R8_UINT
                                    | vk::Format::R8_SINT
                                    | vk::Format::R8G8_UINT
                                    | vk::Format::R8G8_SINT
                                    | vk::Format::R8G8B8A8_UINT
                                    | vk::Format::R8G8B8A8_SINT
                                    | vk::Format::R16_UINT
                                    | vk::Format::R16_SINT
                                    | vk::Format::R16G16_UINT
                                    | vk::Format::R16G16_SINT
                                    | vk::Format::R16G16B16A16_UINT
                                    | vk::Format::R16G16B16A16_SINT
                                    | vk::Format::R32_UINT
                                    | vk::Format::R32_SINT
                                    | vk::Format::R32G32_UINT
                                    | vk::Format::R32G32_SINT
                                    | vk::Format::R32G32B32A32_UINT
                                    | vk::Format::R32G32B32A32_SINT
                                    | vk::Format::A2B10G10R10_UINT_PACK32
                            );
                            if values != [0, 0, 0, 0] || !is_int {
                                diag.log_once(
                                    format!("clear_uav_uint:{:?}:{:?}:{}x{}x{}", th.tex.format, values, th.tex.width, th.tex.height, th.tex.depth),
                                    &format!(
                                        "ClearUavUint res={res_id:#x} fmt={:?} is_int={is_int} {}x{}x{} values={values:#x?}",
                                        th.tex.format, th.tex.width, th.tex.height, th.tex.depth
                                    ),
                                );
                            }
                        }
                        let csq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                        queue_tex_transition(
                            &mut rec,
                            layouts,
                            mem_bars,
                            img_bars,
                            res_id,
                            &th.tex,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            st,
                        );
                        flush_barriers(&mut rec, mem_bars, img_bars, st);
                        let sub = uav_clear_subresource(&th, desc.as_ref());
                        let clear_val = vk::ClearColorValue { uint32: values };
                        unsafe {
                            st.backend.device.device.cmd_clear_color_image(
                                rec.raw(),
                                th.tex.image,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                &clear_val,
                                &[sub],
                            );
                        }
                        if th.can_sample {
                            queue_tex_transition(
                                &mut rec,
                                layouts,
                                mem_bars,
                                img_bars,
                                res_id,
                                &th.tex,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                st,
                            );
                        }
                        if let Some(p) = profiler.as_deref_mut() {
                            p.end_span(&mut rec, csq, "clear", "ClearUavUint");
                        }
                        st.vk_clears_ok.fetch_add(1, Ordering::Relaxed);
                        recorded_gpu_work = true;
                    }
                }
                VkCmd::ClearUavFloat {
                    res_id,
                    desc,
                    values,
                } => {
                    if let Some(th) = materialize_tex_cached(res_id, false)
                        && !is_depth_format(th.tex.format)
                    {
                        let csq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                        queue_tex_transition(
                            &mut rec,
                            layouts,
                            mem_bars,
                            img_bars,
                            res_id,
                            &th.tex,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            st,
                        );
                        flush_barriers(&mut rec, mem_bars, img_bars, st);
                        let sub = uav_clear_subresource(&th, desc.as_ref());
                        let clear_val = vk::ClearColorValue { float32: values };
                        unsafe {
                            st.backend.device.device.cmd_clear_color_image(
                                rec.raw(),
                                th.tex.image,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                &clear_val,
                                &[sub],
                            );
                        }
                        if th.can_sample {
                            queue_tex_transition(
                                &mut rec,
                                layouts,
                                mem_bars,
                                img_bars,
                                res_id,
                                &th.tex,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                st,
                            );
                        }
                        if let Some(p) = profiler.as_deref_mut() {
                            p.end_span(&mut rec, csq, "clear", "ClearUavFloat");
                        }
                        st.vk_clears_ok.fetch_add(1, Ordering::Relaxed);
                        recorded_gpu_work = true;
                    }
                }
                VkCmd::ClearDepth {
                    res_id,
                    sub,
                    depth,
                    stencil,
                    clear_depth,
                    clear_stencil,
                    rects,
                } => {
                    if let Some(th) = materialize_tex_cached(res_id, true)
                        && th.can_ds
                        && (clear_depth || clear_stencil)
                    {
                        let mip = sub.0.min(th.tex.mip_levels.saturating_sub(1));
                        let mip_w = (th.tex.width >> mip).max(1);
                        let mip_h = (th.tex.height >> mip).max(1);
                        let areas = clear_rects_to_areas(&rects, mip_w, mip_h);
                        if !areas.is_empty() {
                            let csq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                            queue_tex_transition(
                                &mut rec,
                                layouts,
                                mem_bars,
                                img_bars,
                                res_id,
                                &th.tex,
                                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                st,
                            );
                            flush_barriers(&mut rec, mem_bars, img_bars, st);
                            let ds_view = th.view_for_ds_sub(sub.0, sub.1);
                            let att = DepthAttachment {
                                view: ds_view,
                                load_op: if clear_depth {
                                    vk::AttachmentLoadOp::CLEAR
                                } else {
                                    vk::AttachmentLoadOp::LOAD
                                },
                                stencil_load_op: if clear_stencil {
                                    vk::AttachmentLoadOp::CLEAR
                                } else {
                                    vk::AttachmentLoadOp::LOAD
                                },
                                store_op: vk::AttachmentStoreOp::STORE,
                                clear_depth: depth,
                                clear_stencil: stencil,
                                has_stencil: th.has_stencil && clear_stencil,
                                read_only: false,
                            };
                            for area in areas {
                                rec.begin_rendering(area, &[], Some(&att));
                                rec.end_rendering();
                            }
                            if th.can_sample {
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    res_id,
                                    &th.tex,
                                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                                    st,
                                );
                            }
                            if let Some(twins) = st
                                .depth_twins
                                .read()
                                .ok()
                                .and_then(|m| m.get(&res_id).cloned())
                            {
                                let raw = &st.backend.device.device;
                                if clear_depth {
                                    queue_tex_transition(
                                        &mut rec,
                                        layouts,
                                        mem_bars,
                                        img_bars,
                                        res_id | 1,
                                        &twins.depth_twin.tex,
                                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                        st,
                                    );
                                }
                                let do_stencil = clear_stencil && twins.stencil_twin.is_some();
                                if do_stencil && let Some(st_twin) = &twins.stencil_twin {
                                    queue_tex_transition(
                                        &mut rec,
                                        layouts,
                                        mem_bars,
                                        img_bars,
                                        res_id | 2,
                                        &st_twin.tex,
                                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                        st,
                                    );
                                }
                                flush_barriers(&mut rec, mem_bars, img_bars, st);
                                if clear_depth {
                                    let dkey = res_id | 1;
                                    let sub_range = vk::ImageSubresourceRange::default()
                                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                                        .base_mip_level(mip)
                                        .level_count(1)
                                        .base_array_layer(
                                            sub.1.min(twins.depth_twin.tex.array_layers.saturating_sub(1)),
                                        )
                                        .layer_count(1);
                                    let cv = vk::ClearColorValue {
                                        float32: [depth, 0.0, 0.0, 0.0],
                                    };
                                    unsafe {
                                        raw.cmd_clear_color_image(
                                            rec.raw(),
                                            twins.depth_twin.tex.image,
                                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                            &cv,
                                            &[sub_range],
                                        );
                                    }
                                    queue_tex_transition(
                                        &mut rec,
                                        layouts,
                                        mem_bars,
                                        img_bars,
                                        dkey,
                                        &twins.depth_twin.tex,
                                        vk::ImageLayout::GENERAL,
                                        st,
                                    );
                                }
                                if do_stencil && let Some(st_twin) = &twins.stencil_twin {
                                    let skey = res_id | 2;
                                    let sub_range = vk::ImageSubresourceRange::default()
                                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                                        .base_mip_level(mip)
                                        .level_count(1)
                                        .base_array_layer(
                                            sub.1.min(st_twin.tex.array_layers.saturating_sub(1)),
                                        )
                                        .layer_count(1);
                                    let cv = vk::ClearColorValue {
                                        uint32: [stencil, 0, 0, 0],
                                    };
                                    unsafe {
                                        raw.cmd_clear_color_image(
                                            rec.raw(),
                                            st_twin.tex.image,
                                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                            &cv,
                                            &[sub_range],
                                        );
                                    }
                                    queue_tex_transition(
                                        &mut rec,
                                        layouts,
                                        mem_bars,
                                        img_bars,
                                        skey,
                                        &st_twin.tex,
                                        vk::ImageLayout::GENERAL,
                                        st,
                                    );
                                }
                            }
                            if let Some(p) = profiler.as_deref_mut() {
                                p.end_span(&mut rec, csq, "clear", "ClearDepth");
                            }
                            st.vk_clears_ok.fetch_add(1, Ordering::Relaxed);
                            recorded_gpu_work = true;
                        }
                    }
                }
                VkCmd::ClearTextureZeros { res_id } => {
                    if let Some(dst) = materialize_tex_cached(res_id, true) {
                        let csq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                        if is_depth_format(dst.tex.format) {
                            queue_tex_transition(
                                &mut rec,
                                layouts,
                                mem_bars,
                                img_bars,
                                res_id,
                                &dst.tex,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                st,
                            );
                            flush_barriers(&mut rec, mem_bars, img_bars, st);
                            let ds = vk::ClearDepthStencilValue {
                                depth: 0.0,
                                stencil: 0,
                            };
                            let sub = tex_subresource(&dst.tex);
                            // SAFETY: `dst.tex.image` is a live depth image in TRANSFER_DST_OPTIMAL.
                            unsafe {
                                st.backend.device.device.cmd_clear_depth_stencil_image(
                                    rec.raw(),
                                    dst.tex.image,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    &ds,
                                    &[sub],
                                );
                            }
                            if dst.can_sample {
                                push_img_barrier(
                                    &mut rec,
                                    mem_bars,
                                    img_bars,
                                    vk::ImageMemoryBarrier2::default()
                                        .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                                        .dst_stage_mask(
                                            vk::PipelineStageFlags2::TRANSFER
                                                | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                                                | vk::PipelineStageFlags2::ALL_GRAPHICS
                                                | vk::PipelineStageFlags2::COMPUTE_SHADER,
                                        )
                                        .dst_access_mask(
                                            vk::AccessFlags2::TRANSFER_READ
                                                | vk::AccessFlags2::TRANSFER_WRITE
                                                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                                                | vk::AccessFlags2::SHADER_READ,
                                        )
                                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                                        .new_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                                        .image(dst.tex.image)
                                        .subresource_range(sub),
                                    st,
                                );
                                layouts.insert(
                                    res_id,
                                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                                );
                            } else {
                                rec.memory_barrier(
                                    vk::PipelineStageFlags2::TRANSFER,
                                    vk::AccessFlags2::TRANSFER_WRITE,
                                    vk::PipelineStageFlags2::TRANSFER
                                        | vk::PipelineStageFlags2::ALL_COMMANDS,
                                    vk::AccessFlags2::TRANSFER_READ
                                        | vk::AccessFlags2::TRANSFER_WRITE
                                        | vk::AccessFlags2::MEMORY_READ
                                        | vk::AccessFlags2::MEMORY_WRITE,
                                );
                            }
                            flush_barriers(&mut rec, mem_bars, img_bars, st);
                            st.vk_clears_ok.fetch_add(1, Ordering::Relaxed);
                            recorded_gpu_work = true;
                        } else {
                            if zero_buf.is_none() {
                                *zero_buf = create_device_zero_buffer(
                                    st.backend.device.clone(),
                                    ZERO_BUF_SIZE,
                                );
                            }
                            if let Some(zb) = zero_buf.as_mut() {
                                if !zb.initialized {
                                    // SAFETY: `zb.buffer` has TRANSFER_DST usage and 4-byte-aligned size.
                                    unsafe {
                                        st.backend.device.device.cmd_fill_buffer(
                                            rec.raw(),
                                            zb.buffer,
                                            0,
                                            zb.size,
                                            0,
                                        );
                                    }
                                    rec.memory_barrier(
                                        vk::PipelineStageFlags2::TRANSFER,
                                        vk::AccessFlags2::TRANSFER_WRITE,
                                        vk::PipelineStageFlags2::TRANSFER,
                                        vk::AccessFlags2::TRANSFER_READ,
                                    );
                                    zb.initialized = true;
                                }
                                let (block, bpe) = format_block_dim(dst.tex.format);
                                let block = block.max(1);
                                let bpe = bpe.max(1);
                                let mips = dst.tex.mip_levels.max(1);
                                let layers = dst.tex.array_layers.max(1);
                                let mut regions: Vec<vk::BufferImageCopy> =
                                    Vec::with_capacity(mips as usize);
                                for mip in 0..mips {
                                    let mw = (dst.tex.width >> mip).max(1);
                                    let mh = (dst.tex.height >> mip).max(1);
                                    let md = (dst.tex.depth >> mip).max(1);
                                    let row_blocks = mw.div_ceil(block);
                                    let row_bytes = u64::from(row_blocks) * u64::from(bpe);
                                    let col_blocks = mh.div_ceil(block);
                                    let slice_bytes =
                                        row_bytes.saturating_mul(u64::from(col_blocks));
                                    if slice_bytes == 0 {
                                        continue;
                                    }
                                    if md == 1
                                        && slice_bytes.saturating_mul(u64::from(layers)) <= zb.size
                                    {
                                        regions.push(
                                            vk::BufferImageCopy::default()
                                                .buffer_offset(0)
                                                .buffer_row_length(0)
                                                .buffer_image_height(0)
                                                .image_subresource(
                                                    vk::ImageSubresourceLayers::default()
                                                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                                                        .mip_level(mip)
                                                        .base_array_layer(0)
                                                        .layer_count(layers),
                                                )
                                                .image_extent(vk::Extent3D {
                                                    width: mw,
                                                    height: mh,
                                                    depth: 1,
                                                }),
                                        );
                                    } else if slice_bytes.saturating_mul(u64::from(md)) <= zb.size {
                                        for layer in 0..layers {
                                            regions.push(
                                                vk::BufferImageCopy::default()
                                                    .buffer_offset(0)
                                                    .buffer_row_length(0)
                                                    .buffer_image_height(0)
                                                    .image_subresource(
                                                        vk::ImageSubresourceLayers::default()
                                                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                                                            .mip_level(mip)
                                                            .base_array_layer(layer)
                                                            .layer_count(1),
                                                    )
                                                    .image_extent(vk::Extent3D {
                                                        width: mw,
                                                        height: mh,
                                                        depth: md,
                                                    }),
                                            );
                                        }
                                    } else if slice_bytes <= zb.size {
                                        let max_z = (zb.size / slice_bytes).max(1) as u32;
                                        for layer in 0..layers {
                                            let mut z = 0u32;
                                            while z < md {
                                                let cd = (md - z).min(max_z);
                                                regions.push(
                                                    vk::BufferImageCopy::default()
                                                        .buffer_offset(0)
                                                        .buffer_row_length(0)
                                                        .buffer_image_height(0)
                                                        .image_subresource(
                                                            vk::ImageSubresourceLayers::default()
                                                                .aspect_mask(
                                                                    vk::ImageAspectFlags::COLOR,
                                                                )
                                                                .mip_level(mip)
                                                                .base_array_layer(layer)
                                                                .layer_count(1),
                                                        )
                                                        .image_offset(vk::Offset3D {
                                                            x: 0,
                                                            y: 0,
                                                            z: z as i32,
                                                        })
                                                        .image_extent(vk::Extent3D {
                                                            width: mw,
                                                            height: mh,
                                                            depth: cd,
                                                        }),
                                                );
                                                z += cd;
                                            }
                                        }
                                    } else {
                                        let max_block_rows =
                                            (zb.size / row_bytes.max(1)).max(1) as u32;
                                        let chunk_h =
                                            max_block_rows.saturating_mul(block).max(block);
                                        for layer in 0..layers {
                                            for z in 0..md {
                                                let mut y = 0u32;
                                                while y < mh {
                                                    let ch = (mh - y).min(chunk_h);
                                                    regions.push(
                                                        vk::BufferImageCopy::default()
                                                            .buffer_offset(0)
                                                            .buffer_row_length(0)
                                                            .buffer_image_height(0)
                                                            .image_subresource(
                                                                vk::ImageSubresourceLayers::default(
                                                                )
                                                                .aspect_mask(
                                                                    vk::ImageAspectFlags::COLOR,
                                                                )
                                                                .mip_level(mip)
                                                                .base_array_layer(layer)
                                                                .layer_count(1),
                                                            )
                                                            .image_offset(vk::Offset3D {
                                                                x: 0,
                                                                y: y as i32,
                                                                z: z as i32,
                                                            })
                                                            .image_extent(vk::Extent3D {
                                                                width: mw,
                                                                height: ch,
                                                                depth: 1,
                                                            }),
                                                    );
                                                    y += ch;
                                                }
                                            }
                                        }
                                    }
                                }
                                if !regions.is_empty() {
                                    queue_tex_transition(
                                        &mut rec,
                                        layouts,
                                        mem_bars,
                                        img_bars,
                                        res_id,
                                        &dst.tex,
                                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                        st,
                                    );
                                    flush_barriers(&mut rec, mem_bars, img_bars, st);
                                    rec.copy_buffer_to_image(
                                        zb.buffer,
                                        dst.tex.image,
                                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                        &regions,
                                    );
                                    if dst.can_sample {
                                        push_img_barrier(
                                            &mut rec,
                                            mem_bars,
                                            img_bars,
                                            vk::ImageMemoryBarrier2::default()
                                                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                                                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                                                .dst_stage_mask(
                                                    vk::PipelineStageFlags2::TRANSFER
                                                        | vk::PipelineStageFlags2::ALL_GRAPHICS
                                                        | vk::PipelineStageFlags2::COMPUTE_SHADER,
                                                )
                                                .dst_access_mask(
                                                    vk::AccessFlags2::TRANSFER_READ
                                                        | vk::AccessFlags2::TRANSFER_WRITE
                                                        | vk::AccessFlags2::SHADER_READ,
                                                )
                                                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                                                .new_layout(
                                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                                )
                                                .image(dst.tex.image)
                                                .subresource_range(tex_subresource(&dst.tex)),
                                            st,
                                        );
                                        layouts.insert(
                                            res_id,
                                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                        );
                                    } else {
                                        rec.memory_barrier(
                                            vk::PipelineStageFlags2::TRANSFER,
                                            vk::AccessFlags2::TRANSFER_WRITE,
                                            vk::PipelineStageFlags2::TRANSFER
                                                | vk::PipelineStageFlags2::ALL_COMMANDS,
                                            vk::AccessFlags2::TRANSFER_READ
                                                | vk::AccessFlags2::TRANSFER_WRITE
                                                | vk::AccessFlags2::MEMORY_READ
                                                | vk::AccessFlags2::MEMORY_WRITE,
                                        );
                                    }
                                    flush_barriers(&mut rec, mem_bars, img_bars, st);
                                    if dst.is_srv_clamped_tex() {
                                        let prev = dst
                                            .min_uploaded_mip
                                            .fetch_min(dst.base_mip, Ordering::AcqRel);
                                        if dst.base_mip < prev
                                            && (prev != u32::MAX || dst.base_mip > 0)
                                        {
                                            refresh_tex_srv_slots(st, res_id, &dst);
                                        }
                                    }
                                    st.vk_clears_ok.fetch_add(1, Ordering::Relaxed);
                                    recorded_gpu_work = true;
                                }
                            }
                        }
                        if let Some(p) = profiler.as_deref_mut() {
                            p.end_span(&mut rec, csq, "clear", "ClearTextureZeros");
                        }
                    }
                }
                VkCmd::CopyResource { src_res, dst_res } => {
                    if let (Some(src), Some(dst)) = (
                        materialize_tex_cached(src_res, true),
                        materialize_tex_cached(dst_res, true),
                    ) {
                        let (sb, s_bpe) = format_block_dim(src.tex.format);
                        let (db, d_bpe) = format_block_dim(dst.tex.format);
                        let src_is_depth = is_depth_format(src.tex.format);
                        let dst_is_depth = is_depth_format(dst.tex.format);
                        let mip_delta = src.base_mip.saturating_sub(dst.base_mip);
                        let dst_at_src_w = (dst.tex.width >> mip_delta).max(1);
                        let dst_at_src_h = (dst.tex.height >> mip_delta).max(1);
                        let dst_at_src_d = (dst.tex.depth >> mip_delta).max(1);
                        let same_texel_dims = src.base_mip >= dst.base_mip
                            && src.tex.width == dst_at_src_w
                            && src.tex.height == dst_at_src_h
                            && src.tex.depth == dst_at_src_d;
                        let same_block_dims = src.base_mip >= dst.base_mip
                            && !src_is_depth
                            && !dst_is_depth
                            && s_bpe == d_bpe
                            && s_bpe > 0
                            && src.tex.depth == dst_at_src_d
                            && src.tex.width.div_ceil(sb) == dst_at_src_w.div_ceil(db)
                            && src.tex.height.div_ceil(sb) == dst_at_src_h.div_ceil(db);
                        let fmt_ok = src.tex.format == dst.tex.format
                            || (format_compat_class(src.tex.format) != 0
                                && format_compat_class(src.tex.format)
                                    == format_compat_class(dst.tex.format));
                        if src.base_mip < dst.base_mip {
                            static CR_MIP_WARN: AtomicU64 = AtomicU64::new(0);
                            if CR_MIP_WARN.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::warn!(
                                    src_res = format_args!("{src_res:#x}"),
                                    dst_res = format_args!("{dst_res:#x}"),
                                    src_base_mip = src.base_mip,
                                    dst_base_mip = dst.base_mip,
                                    "[victory-vulkan] CopyResource skipped: dst.base_mip > src.base_mip"
                                );
                            }
                        }
                        if src_is_depth == dst_is_depth
                            && ((same_texel_dims && fmt_ok) || same_block_dims)
                        {
                            let csq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                            queue_tex_transition(
                                &mut rec,
                                layouts,
                                mem_bars,
                                img_bars,
                                src_res,
                                &src.tex,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                st,
                            );
                            queue_tex_transition(
                                &mut rec,
                                layouts,
                                mem_bars,
                                img_bars,
                                dst_res,
                                &dst.tex,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                st,
                            );
                            flush_barriers(&mut rec, mem_bars, img_bars, st);
                            let aspect = if src_is_depth {
                                if src.has_stencil && dst.has_stencil {
                                    vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
                                } else {
                                    vk::ImageAspectFlags::DEPTH
                                }
                            } else {
                                vk::ImageAspectFlags::COLOR
                            };
                            let mips = src
                                .tex
                                .mip_levels
                                .min(dst.tex.mip_levels.saturating_sub(mip_delta))
                                .max(1);
                            let layers = src.tex.array_layers.min(dst.tex.array_layers).max(1);
                            let mut regions = Vec::with_capacity(mips as usize);
                            for mip in 0..mips {
                                let d_mip = mip + mip_delta;
                                let sw = (src.tex.width >> mip).max(1);
                                let sh = (src.tex.height >> mip).max(1);
                                let dw = (dst.tex.width >> d_mip).max(1);
                                let dh = (dst.tex.height >> d_mip).max(1);
                                if sb != db
                                    && (sw.div_ceil(sb) > dw.div_ceil(db)
                                        || sh.div_ceil(sb) > dh.div_ceil(db))
                                {
                                    continue;
                                }
                                regions.push(
                                    vk::ImageCopy::default()
                                        .src_subresource(
                                            vk::ImageSubresourceLayers::default()
                                                .aspect_mask(aspect)
                                                .mip_level(mip)
                                                .base_array_layer(0)
                                                .layer_count(layers),
                                        )
                                        .dst_subresource(
                                            vk::ImageSubresourceLayers::default()
                                                .aspect_mask(aspect)
                                                .mip_level(d_mip)
                                                .base_array_layer(0)
                                                .layer_count(layers),
                                        )
                                        .extent(vk::Extent3D {
                                            width: sw,
                                            height: sh,
                                            depth: (src.tex.depth >> mip).max(1),
                                        }),
                                );
                            }
                            if !regions.is_empty() {
                                rec.copy_image(
                                    src.tex.image,
                                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                    dst.tex.image,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    &regions,
                                );
                            }
                            if src.can_sample {
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    src_res,
                                    &src.tex,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                    st,
                                );
                            }
                            if dst.can_sample {
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    dst_res,
                                    &dst.tex,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                    st,
                                );
                            }
                            if dst.is_srv_clamped_tex() {
                                let new_min = src.base_mip;
                                let prev = dst.min_uploaded_mip.fetch_min(new_min, Ordering::AcqRel);
                                if new_min < prev && (prev != u32::MAX || new_min > dst.base_mip) {
                                    refresh_tex_srv_slots(st, dst_res, &dst);
                                }
                            }
                            if let Some(p) = profiler.as_deref_mut() {
                                p.end_span(&mut rec, csq, "copy", "CopyResource");
                            }
                            st.vk_copies_ok.fetch_add(1, Ordering::Relaxed);
                            recorded_gpu_work = true;
                            if let Some(diag) = &st.diag {
                                if dst.tex.width == dst.tex.height && dst.tex.width >= 256 {
                                    diag.note_bake_target(
                                        dst_res,
                                        format!("CopyResource({:?}->{:?})", src.tex.format, dst.tex.format),
                                    );
                                }
                            }
                        } else if let Some(diag) = &st.diag {
                            let sm = st.tex_meta.read().ok().and_then(|m| m.get(&src_res).copied());
                            let dm = st.tex_meta.read().ok().and_then(|m| m.get(&dst_res).copied());
                            if let (Some(sm), Some(dm)) = (sm, dm) {
                                diag.log_once(
                                    format!("skip_copy_res:{}x{}f{}->{}x{}f{}", sm.width, sm.height, sm.dxgi_format, dm.width, dm.height, dm.dxgi_format),
                                    &format!(
                                        "SKIPPED CopyResource src={src_res:#x}({}x{}x{} m{} f{}) -> dst={dst_res:#x}({}x{}x{} m{} f{})",
                                        sm.width, sm.height, sm.depth_or_array, sm.mip_levels, sm.dxgi_format,
                                        dm.width, dm.height, dm.depth_or_array, dm.mip_levels, dm.dxgi_format
                                    ),
                                );
                            }
                        }
                    } else if let Some(diag) = &st.diag {
                        let sm = st.tex_meta.read().ok().and_then(|m| m.get(&src_res).copied());
                        let dm = st.tex_meta.read().ok().and_then(|m| m.get(&dst_res).copied());
                        if let (Some(sm), Some(dm)) = (sm, dm) {
                            diag.log_once(
                                format!("skip_copy_res:{}x{}f{}->{}x{}f{}", sm.width, sm.height, sm.dxgi_format, dm.width, dm.height, dm.dxgi_format),
                                &format!(
                                    "SKIPPED CopyResource src={src_res:#x}({}x{}x{} m{} f{}) -> dst={dst_res:#x}({}x{}x{} m{} f{})",
                                    sm.width, sm.height, sm.depth_or_array, sm.mip_levels, sm.dxgi_format,
                                    dm.width, dm.height, dm.depth_or_array, dm.mip_levels, dm.dxgi_format
                                ),
                            );
                        }
                    }
                }
                VkCmd::CopyTextureRegion {
                    src_res,
                    src_sub,
                    src_box,
                    dst_res,
                    dst_sub,
                    dst_xyz,
                } => {
                    if let (Some(src), Some(dst)) = (
                        materialize_tex_cached(src_res, true),
                        materialize_tex_cached(dst_res, true),
                    ) {
                        let s_is_depth = is_depth_format(src.tex.format);
                        let d_is_depth = is_depth_format(dst.tex.format);
                        let (sb, s_bpe) = format_block_dim(src.tex.format);
                        let (db, d_bpe) = format_block_dim(dst.tex.format);
                        let compat_block = s_is_depth == d_is_depth
                            && s_bpe == d_bpe
                            && s_bpe > 0
                            && (sb == db || !s_is_depth);
                        let decoded = if compat_block {
                            decode_d3d12_subresource(
                                src_sub,
                                src.full_mip_levels,
                                src.tex.array_layers,
                                s_is_depth,
                                src.has_stencil,
                            )
                            .zip(decode_d3d12_subresource(
                                dst_sub,
                                dst.full_mip_levels,
                                dst.tex.array_layers,
                                d_is_depth,
                                dst.has_stencil,
                            ))
                        } else {
                            None
                        };
                        if let Some(((s_mip_full, _, _), (d_mip_full, _, _))) = decoded
                            && (d_mip_full < dst.base_mip || s_mip_full < src.base_mip)
                        {
                            static CTR_MIP_WARN: AtomicU64 = AtomicU64::new(0);
                            if CTR_MIP_WARN.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::warn!(
                                    src_res = format_args!("{src_res:#x}"),
                                    dst_res = format_args!("{dst_res:#x}"),
                                    src_sub,
                                    dst_sub,
                                    s_mip_full,
                                    src_base_mip = src.base_mip,
                                    d_mip_full,
                                    dst_base_mip = dst.base_mip,
                                    "[victory-vulkan] CopyTextureRegion skipped: base_mip > target mip"
                                );
                            }
                        }
                        if let Some((
                            (s_mip_full, s_layer, s_aspect),
                            (d_mip_full, d_layer, d_aspect),
                        )) = decoded
                            && s_aspect == d_aspect
                            && s_mip_full >= src.base_mip
                            && d_mip_full >= dst.base_mip
                        {
                            let s_mip = s_mip_full - src.base_mip;
                            let d_mip = d_mip_full - dst.base_mip;
                            let sw = (src.tex.width >> s_mip).max(1);
                            let sh = (src.tex.height >> s_mip).max(1);
                            let sd = (src.tex.depth >> s_mip).max(1);
                            let dw = (dst.tex.width >> d_mip).max(1);
                            let dh = (dst.tex.height >> d_mip).max(1);
                            let dd = (dst.tex.depth >> d_mip).max(1);
                            let (sx, sy, sz, bw, bh, bd) = match src_box {
                                Some([l, t, f, r, b, bk]) if r > l && b > t && bk > f => {
                                    (l, t, f, r - l, b - t, bk - f)
                                }
                                _ => (0, 0, 0, sw, sh, sd),
                            };
                            // Vulkan `vkCmdCopyImage` specifies `extent` in source texels and supports
                            // size-compatible uncompressed <-> BC-compressed copies (e.g. R32G32B32A32_UINT
                            // -> BC3/BC7 for baked ped skin textures, R32G32_UINT -> BC1 for 4224x4224 atlases).
                            let aligned = (sb <= 1 || (sx % sb == 0 && sy % sb == 0))
                                && (db <= 1 || (dst_xyz[0] % db == 0 && dst_xyz[1] % db == 0));
                            let dst_avail_w =
                                dw.saturating_sub(dst_xyz[0]).div_ceil(db).saturating_mul(sb);
                            let dst_avail_h =
                                dh.saturating_sub(dst_xyz[1]).div_ceil(db).saturating_mul(sb);
                            let mut cw = bw.min(sw.saturating_sub(sx)).min(dst_avail_w);
                            let mut ch = bh.min(sh.saturating_sub(sy)).min(dst_avail_h);
                            if sb > 1 {
                                if sx + cw < sw {
                                    cw = (cw / sb) * sb;
                                }
                                if sy + ch < sh {
                                    ch = (ch / sb) * sb;
                                }
                            }
                            let cd = bd.min(sd.saturating_sub(sz)).min(dd.saturating_sub(dst_xyz[2]));
                            if aligned && cw > 0 && ch > 0 && cd > 0 {
                                let csq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    src_res,
                                    &src.tex,
                                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                    st,
                                );
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    dst_res,
                                    &dst.tex,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    st,
                                );
                                flush_barriers(&mut rec, mem_bars, img_bars, st);
                                let region = vk::ImageCopy::default()
                                    .src_subresource(
                                        vk::ImageSubresourceLayers::default()
                                            .aspect_mask(s_aspect)
                                            .mip_level(s_mip)
                                            .base_array_layer(s_layer)
                                            .layer_count(1),
                                    )
                                    .src_offset(vk::Offset3D {
                                        x: sx as i32,
                                        y: sy as i32,
                                        z: sz as i32,
                                    })
                                    .dst_subresource(
                                        vk::ImageSubresourceLayers::default()
                                            .aspect_mask(d_aspect)
                                            .mip_level(d_mip)
                                            .base_array_layer(d_layer)
                                            .layer_count(1),
                                    )
                                    .dst_offset(vk::Offset3D {
                                        x: dst_xyz[0] as i32,
                                        y: dst_xyz[1] as i32,
                                        z: dst_xyz[2] as i32,
                                    })
                                    .extent(vk::Extent3D {
                                        width: cw,
                                        height: ch,
                                        depth: cd,
                                    });
                                rec.copy_image(
                                    src.tex.image,
                                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                    dst.tex.image,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    &[region],
                                );
                                if src.can_sample {
                                    queue_tex_transition(
                                        &mut rec,
                                        layouts,
                                        mem_bars,
                                        img_bars,
                                        src_res,
                                        &src.tex,
                                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                        st,
                                    );
                                }
                                if dst.can_sample {
                                    queue_tex_transition(
                                        &mut rec,
                                        layouts,
                                        mem_bars,
                                        img_bars,
                                        dst_res,
                                        &dst.tex,
                                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                        st,
                                    );
                                }
                                if dst.is_srv_clamped_tex() {
                                    let prev = dst
                                        .min_uploaded_mip
                                        .fetch_min(d_mip_full, Ordering::AcqRel);
                                    if d_mip_full < prev
                                        && (prev != u32::MAX || d_mip_full > dst.base_mip)
                                    {
                                        refresh_tex_srv_slots(st, dst_res, &dst);
                                    }
                                }
                                if let Some(p) = profiler.as_deref_mut() {
                                    p.end_span(&mut rec, csq, "copy", "CopyTextureRegion");
                                }
                                st.vk_copies_ok.fetch_add(1, Ordering::Relaxed);
                                recorded_gpu_work = true;
                                if let Some(diag) = &st.diag {
                                    if src.tex.format != dst.tex.format {
                                        diag.log_once(
                                            format!("xfmt_ctr:{:?}->{:?}:{}x{}->{}x{}", src.tex.format, dst.tex.format, src.tex.width, src.tex.height, dst.tex.width, dst.tex.height),
                                            &format!(
                                                "CROSS-FMT CopyTextureRegion src={src_res:#x}({}x{} {:?} sub={src_sub}) -> dst={dst_res:#x}({}x{} {:?} sub={dst_sub}) box={src_box:?} dst_xyz={dst_xyz:?} ext=({cw}x{ch}x{cd})",
                                                src.tex.width, src.tex.height, src.tex.format, dst.tex.width, dst.tex.height, dst.tex.format
                                            ),
                                        );
                                    }
                                    if dst.tex.width == dst.tex.height && dst.tex.width >= 256 {
                                        diag.note_bake_target(
                                            dst_res,
                                            format!("CopyTexReg({:?}->{:?} sub{src_sub}->{dst_sub})", src.tex.format, dst.tex.format),
                                        );
                                    }
                                }
                            }
                        } else if let Some(diag) = &st.diag {
                            let sm = st.tex_meta.read().ok().and_then(|m| m.get(&src_res).copied());
                            let dm = st.tex_meta.read().ok().and_then(|m| m.get(&dst_res).copied());
                            if let (Some(sm), Some(dm)) = (sm, dm) {
                                diag.log_once(
                                    format!("skip_ctr:{}x{}f{}->{}x{}f{}", sm.width, sm.height, sm.dxgi_format, dm.width, dm.height, dm.dxgi_format),
                                    &format!(
                                        "SKIPPED CopyTextureRegion src={src_res:#x}({}x{} f{} sub={src_sub}) -> dst={dst_res:#x}({}x{} f{} sub={dst_sub}) box={src_box:?} dst_xyz={dst_xyz:?}",
                                        sm.width, sm.height, sm.dxgi_format, dm.width, dm.height, dm.dxgi_format
                                    ),
                                );
                            }
                        }
                    } else if let Some(diag) = &st.diag {
                        let sm = st.tex_meta.read().ok().and_then(|m| m.get(&src_res).copied());
                        let dm = st.tex_meta.read().ok().and_then(|m| m.get(&dst_res).copied());
                        if let (Some(sm), Some(dm)) = (sm, dm) {
                            diag.log_once(
                                format!("skip_ctr:{}x{}f{}->{}x{}f{}", sm.width, sm.height, sm.dxgi_format, dm.width, dm.height, dm.dxgi_format),
                                &format!(
                                    "SKIPPED CopyTextureRegion src={src_res:#x}({}x{} f{} sub={src_sub}) -> dst={dst_res:#x}({}x{} f{} sub={dst_sub}) box={src_box:?} dst_xyz={dst_xyz:?}",
                                    sm.width, sm.height, sm.dxgi_format, dm.width, dm.height, dm.dxgi_format
                                ),
                            );
                        }
                    }
                }
                VkCmd::CopyBufferToTexture {
                    src_va,
                    src_bytes,
                    width,
                    height,
                    depth,
                    row_pitch,
                    src_box,
                    dst_res,
                    dst_sub,
                    dst_xyz,
                } => {
                    if let Some(dst) = materialize_tex_cached(dst_res, true)
                        && !is_depth_format(dst.tex.format)
                    {
                        let d_full_mips = dst.full_mip_levels.max(dst.tex.mip_levels).max(1);
                        let (d_mip_full, d_layer) = (dst_sub % d_full_mips, dst_sub / d_full_mips);
                        if d_mip_full < dst.base_mip {
                            static CBT_MIP_WARN: AtomicU64 = AtomicU64::new(0);
                            if CBT_MIP_WARN.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::warn!(
                                    dst_res = format_args!("{dst_res:#x}"),
                                    dst_sub,
                                    d_mip_full,
                                    dst_base_mip = dst.base_mip,
                                    "[victory-vulkan] CopyBufferToTexture skipped: dst.base_mip > d_mip_full"
                                );
                            }
                        }
                        if d_mip_full >= dst.base_mip
                            && d_mip_full < d_full_mips
                            && d_layer < dst.tex.array_layers.max(1)
                        {
                            let d_mip = d_mip_full - dst.base_mip;
                            let dw = (dst.tex.width >> d_mip).max(1);
                            let dh = (dst.tex.height >> d_mip).max(1);
                            let dd = (dst.tex.depth >> d_mip).max(1);
                            let (sx, sy, sz, bw, bh, bd) = match src_box {
                                Some([l, t, f, r, b, bk]) if r > l && b > t && bk > f => {
                                    (l, t, f, r - l, b - t, bk - f)
                                }
                                _ => (0, 0, 0, width, height, depth.max(1)),
                            };
                            let cw = bw.min(dw.saturating_sub(dst_xyz[0]));
                            let ch = bh.min(dh.saturating_sub(dst_xyz[1]));
                            let cd = bd.min(dd.saturating_sub(dst_xyz[2]));
                            if cw > 0
                                && ch > 0
                                && cd > 0
                                && let Some(row_texels) = row_texel_stride(dst.tex.format, row_pitch)
                                && row_texels >= cw
                                && let Some((src_buf, src_off)) =
                                    translate_buf_cached(src_va as usize, src_bytes.max(16) as usize)
                            {
                                let (block, bpe) = format_block_dim(dst.tex.format);
                                let slice_rows = height.div_ceil(block);
                                let slice_bytes = u64::from(row_pitch) * u64::from(slice_rows);
                                let box_off = u64::from(sz) * slice_bytes
                                    + u64::from(sy / block) * u64::from(row_pitch)
                                    + u64::from(sx / block) * u64::from(bpe);
                                let csq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    dst_res,
                                    &dst.tex,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    st,
                                );
                                flush_barriers(&mut rec, mem_bars, img_bars, st);
                                let region = vk::BufferImageCopy::default()
                                    .buffer_offset(src_off + box_off)
                                    .buffer_row_length(row_texels)
                                    .buffer_image_height(if cd > 1 {
                                        slice_rows.saturating_mul(block)
                                    } else {
                                        0
                                    })
                                    .image_subresource(
                                        vk::ImageSubresourceLayers::default()
                                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                                            .mip_level(d_mip)
                                            .base_array_layer(d_layer)
                                            .layer_count(1),
                                    )
                                    .image_offset(vk::Offset3D {
                                        x: dst_xyz[0] as i32,
                                        y: dst_xyz[1] as i32,
                                        z: dst_xyz[2] as i32,
                                    })
                                    .image_extent(vk::Extent3D {
                                        width: cw,
                                        height: ch,
                                        depth: cd,
                                    });
                                rec.copy_buffer_to_image(
                                    src_buf,
                                    dst.tex.image,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    &[region],
                                );
                                if dst.can_sample {
                                    queue_tex_transition(
                                        &mut rec,
                                        layouts,
                                        mem_bars,
                                        img_bars,
                                        dst_res,
                                        &dst.tex,
                                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                        st,
                                    );
                                }
                                if dst.is_srv_clamped_tex() {
                                    let prev = dst
                                        .min_uploaded_mip
                                        .fetch_min(d_mip_full, Ordering::AcqRel);
                                    if d_mip_full < prev
                                        && (prev != u32::MAX || d_mip_full > dst.base_mip)
                                    {
                                        refresh_tex_srv_slots(st, dst_res, &dst);
                                    }
                                }
                                if let Some(p) = profiler.as_deref_mut() {
                                    p.end_span(&mut rec, csq, "copy", "CopyBufferToTexture");
                                }
                                st.vk_copies_ok.fetch_add(1, Ordering::Relaxed);
                                recorded_gpu_work = true;
                            }
                        }
                    }
                }
                VkCmd::ReadBackTexture {
                    src_res,
                    src_sub,
                    src_box,
                    dst_va,
                    row_bytes,
                    rows,
                    dst_pitch,
                } => {
                    if let Some((rb_buf, _rb_ptr, rb_cap)) = rb_buf_info
                        && let Some(src) = materialize_tex_cached(src_res, true)
                    {
                        let s_is_depth = is_depth_format(src.tex.format);
                        if let Some((s_mip, s_layer, aspect)) = decode_d3d12_subresource(
                            src_sub,
                            src.tex.mip_levels,
                            src.tex.array_layers,
                            s_is_depth,
                            src.has_stencil,
                        ) {
                            let sw = (src.tex.width >> s_mip).max(1);
                            let sh = (src.tex.height >> s_mip).max(1);
                            let (sx, sy, sz, bw, bh) = match src_box {
                                Some([l, t, f, r, b, bk]) if r > l && b > t && bk > f => {
                                    (l, t, f, r - l, b - t)
                                }
                                _ => (0, 0, 0, sw, sh),
                            };
                            let cw = bw.min(sw.saturating_sub(sx));
                            let ch = bh.min(sh.saturating_sub(sy));
                            let total = row_bytes.saturating_mul(rows);
                            let rb_half_cap = rb_cap / 2;
                            let rb_half_base = (rb_half & 1) * rb_half_cap;
                            let rb_half_end = rb_half_base + rb_half_cap;
                            let cur_rb = (*rb_cursor).clamp(rb_half_base, rb_half_end);
                            let aligned_off = cur_rb.next_multiple_of(16);
                            let rb_target: Option<(vk::Buffer, usize, ReadbackStorage, bool)> =
                                if cw > 0 && ch > 0 && total > 0 {
                                    if aligned_off.saturating_add(total) <= rb_half_end
                                        && let Some(ring_arc) = rb_arc.as_ref()
                                    {
                                        Some((
                                            rb_buf,
                                            aligned_off,
                                            ReadbackStorage::Ring(Arc::clone(ring_arc)),
                                            true,
                                        ))
                                    } else {
                                        static RB_OVF_WARN: AtomicU64 = AtomicU64::new(0);
                                        if RB_OVF_WARN.fetch_add(1, Ordering::Relaxed) < 8 {
                                            tracing::warn!(
                                                rb_half,
                                                used = cur_rb.saturating_sub(rb_half_base),
                                                total,
                                                rb_half_cap,
                                                "[victory-vulkan] readback half exhausted; allocating one-shot readback buffer"
                                            );
                                        }
                                        create_mapped_bda_buffer(
                                            st.backend.device.clone(),
                                            total.next_multiple_of(4096),
                                        )
                                        .map(|b| {
                                            let buf = b.buffer;
                                            (buf, 0, ReadbackStorage::OneShot(Arc::new(b)), false)
                                        })
                                    }
                                } else {
                                    None
                                };
                            if let Some((copy_buf, copy_off, rb_storage, advance_cursor)) = rb_target {
                                let prev_layout = layouts
                                    .get(&src_res)
                                    .copied()
                                    .unwrap_or(vk::ImageLayout::UNDEFINED);
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    src_res,
                                    &src.tex,
                                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                    st,
                                );
                                flush_barriers(&mut rec, mem_bars, img_bars, st);
                                let region = vk::BufferImageCopy::default()
                                    .buffer_offset(copy_off as u64)
                                    .buffer_row_length(0)
                                    .buffer_image_height(0)
                                    .image_subresource(
                                        vk::ImageSubresourceLayers::default()
                                            .aspect_mask(aspect)
                                            .mip_level(s_mip)
                                            .base_array_layer(s_layer)
                                            .layer_count(1),
                                    )
                                    .image_offset(vk::Offset3D {
                                        x: sx as i32,
                                        y: sy as i32,
                                        z: sz as i32,
                                    })
                                    .image_extent(vk::Extent3D {
                                        width: cw,
                                        height: ch,
                                        depth: 1,
                                    });
                                unsafe {
                                    st.backend.device.device.cmd_copy_image_to_buffer(
                                        rec.raw(),
                                        src.tex.image,
                                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                        copy_buf,
                                        &[region],
                                    );
                                }
                                if st.has_sparse_wc.load(Ordering::Acquire)
                                    && dst_pitch == row_bytes
                                    && let Some((sp_buf, sp_off)) =
                                        lookup_mapped_shadow_buf(st, dst_va, total)
                                {
                                    rec.memory_barrier(
                                        vk::PipelineStageFlags2::TRANSFER,
                                        vk::AccessFlags2::TRANSFER_WRITE,
                                        vk::PipelineStageFlags2::TRANSFER,
                                        vk::AccessFlags2::TRANSFER_READ,
                                    );
                                    rec.copy_buffer(
                                        copy_buf,
                                        copy_off as u64,
                                        sp_buf,
                                        sp_off,
                                        total as u64,
                                    );
                                    rec.memory_barrier(
                                        vk::PipelineStageFlags2::TRANSFER,
                                        vk::AccessFlags2::TRANSFER_WRITE,
                                        vk::PipelineStageFlags2::ALL_COMMANDS,
                                        vk::AccessFlags2::MEMORY_READ
                                            | vk::AccessFlags2::MEMORY_WRITE,
                                    );
                                }
                                push_mem_barrier(
                                    mem_bars,
                                    vk::PipelineStageFlags2::TRANSFER,
                                    vk::AccessFlags2::TRANSFER_WRITE,
                                    vk::PipelineStageFlags2::HOST,
                                    vk::AccessFlags2::HOST_READ,
                                );
                                let restore = if prev_layout != vk::ImageLayout::UNDEFINED {
                                    prev_layout
                                } else if src.can_sample {
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                                } else {
                                    vk::ImageLayout::GENERAL
                                };
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    src_res,
                                    &src.tex,
                                    restore,
                                    st,
                                );
                                if advance_cursor {
                                    *rb_cursor = copy_off + total;
                                }
                                pending_readbacks.push((
                                    src_res,
                                    rb_storage,
                                    copy_off,
                                    dst_va,
                                    row_bytes,
                                    rows,
                                    dst_pitch,
                                ));
                                st.vk_copies_ok.fetch_add(1, Ordering::Relaxed);
                                recorded_gpu_work = true;
                            }
                        }
                    }
                }
                VkCmd::CopyBuffer {
                    src_va,
                    dst_va,
                    size,
                } => {
                    if allow_host_writes
                        && let (Some((sb, so)), Some((db, doff))) = (
                            translate_buf_cached(src_va as usize, size as usize),
                            translate_buf_cached(dst_va as usize, size as usize),
                        )
                    {
                        let src_end = src_va.saturating_add(size);
                        let dst_end = dst_va.saturating_add(size);
                        let raw_waw = dirty_transfer_dsts.iter().any(|&(d0, d1)| {
                            (src_va < d1 && d0 < src_end) || (dst_va < d1 && d0 < dst_end)
                        });
                        let war = dirty_transfer_srcs
                            .iter()
                            .any(|&(s0, s1)| dst_va < s1 && s0 < dst_end);
                        if raw_waw || war {
                            push_mem_barrier(
                                mem_bars,
                                vk::PipelineStageFlags2::TRANSFER,
                                vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                                vk::PipelineStageFlags2::TRANSFER,
                                vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                            );
                            dirty_transfer_dsts.clear();
                            dirty_transfer_srcs.clear();
                        }
                        if st.slab_uploads_pending.load(Ordering::Acquire) {
                            flush_dirty_transfers(
                                mem_bars,
                                &mut dirty_transfer_dsts,
                                &mut dirty_transfer_srcs,
                            );
                            push_dirty_compute_barrier(
                                mem_bars,
                                dirty_gpu_write,
                                dirty_compute_sync,
                            );
                            flush_barriers(&mut rec, mem_bars, img_bars, st);
                            flush_slab_uploads(
                                st,
                                &mut rec,
                                &mut batch_slab_staging,
                                &mut recorded_gpu_work,
                                profiler.as_deref_mut(),
                            );
                        }
                        flush_barriers(&mut rec, mem_bars, img_bars, st);
                        let csq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                        let bc_id = breadcrumbs.as_deref_mut().map(|bc| {
                            bc.begin(
                                &mut rec,
                                frame_num,
                                "CopyBuffer",
                                format!("size={size}"),
                                format!("src={src_va:#x} dst={dst_va:#x}"),
                                src_va,
                                dst_va,
                            )
                        });
                        rec.copy_buffer(sb, so, db, doff, size);
                        dirty_transfer_dsts.push((dst_va, dst_end));
                        dirty_transfer_srcs.push((src_va, src_end));
                        if let (Some(bc), Some(id)) = (breadcrumbs.as_deref_mut(), bc_id) {
                            bc.end(&mut rec, id);
                        }
                        if let Some(p) = profiler.as_deref_mut() {
                            p.end_span(&mut rec, csq, "copy", "CopyBuffer");
                        }
                        st.vk_copies_ok.fetch_add(1, Ordering::Relaxed);
                        recorded_gpu_work = true;
                    }
                }
                VkCmd::Dispatch {
                    pso_id,
                    pso_key,
                    root_sources,
                    user_data,
                    uav_textures,
                    has_buf_uav,
                    shader_stores,
                    groups,
                } => {
                    let pso_key = pso_key.str(&arena.pso_keys);
                    let root_sources = root_sources.slice(&arena.root_sources);
                    let user_data = user_data.slice(&arena.user_data);
                    let uav_textures = uav_textures.slice(&arena.uav_textures);
                    let Some(cached) = lookup_cached_pso(st, &mut last_pso, pso_id) else {
                        st.skip_disp_pso.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    let pso = &cached.pso;
                    let req_rds = cached.root_desc_count;
                    let has_root_uav = cached.has_root_uav;
                    let uses_raw_memory = cached.uses_raw_memory;
                    let uses_rt_table = cached.uses_rt_table;
                    static ALLOW_RAW_MEM: OnceLock<bool> = OnceLock::new();
                    let allow_raw_mem = *ALLOW_RAW_MEM.get_or_init(|| {
                        std::env::var_os("VICTORY_VK_ALLOW_RAW_MEM").is_some_and(|v| v == "1")
                    });
                    let rt_allowed = st.bypass_d3d12
                        && !victory_shader::emit::bvh_no_hit()
                        && crate::vk_rt::is_working();
                    if st.gate_rt_on_pso
                        && (uses_rt_table || cached.has_ray_queries)
                        && st.pso_slow_pending.load(Ordering::Acquire) > 0
                    {
                        st.skip_disp_pso.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let raw_mem_allowed = allow_raw_mem
                        || (st.bypass_d3d12
                            && !victory_shader::emit::bvh_no_hit()
                            && st.aux_memory_dir.is_some());
                    if (uses_rt_table && !rt_allowed)
                        || (uses_raw_memory && (!raw_mem_allowed || !allow_host_writes))
                    {
                        static SKIP_DISP_SEEN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
                        let set = SKIP_DISP_SEEN.get_or_init(|| Mutex::new(HashSet::new()));
                        if let Ok(mut g) = set.lock()
                            && g.len() < 32
                        {
                            let key_name = if cached.key.is_empty() { pso_key } else { cached.key.as_str() };
                            let full_key = format!("cs:{key_name}");
                            if g.insert(full_key.clone()) {
                                tracing::info!(
                                    pso = %full_key,
                                    pso_id = format_args!("{pso_id:#x}"),
                                    has_ray_queries = cached.has_ray_queries,
                                    uses_rt_table,
                                    uses_raw_memory,
                                    allow_raw_mem,
                                    allow_host_writes,
                                    ?groups,
                                    "[victory-vulkan] skip_disp_bda: rt/raw_memory"
                                );
                            }
                        }
                        st.skip_disp_bda.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if uses_raw_memory {
                        static RAW_MEM_OK: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
                        let set = RAW_MEM_OK.get_or_init(|| Mutex::new(HashSet::new()));
                        if let Ok(mut g) = set.lock()
                            && g.len() < 16
                        {
                            let key_name = if cached.key.is_empty() { pso_key } else { cached.key.as_str() };
                            let full_key = format!("cs:{key_name}");
                            if g.insert(full_key.clone()) {
                                tracing::info!(
                                    pso = %full_key,
                                    ?groups,
                                    "[victory-vulkan] non-RT raw_memory compute dispatch enabled"
                                );
                            }
                        }
                    }
                    bdas.clear();
                    let mut all_bdas_ok = root_sources.len() >= req_rds;
                    if all_bdas_ok {
                        for &src in root_sources.iter().take(req_rds) {
                            if let Some(bda) = resolve_root_cached(src) {
                                bdas.push(bda);
                            } else {
                                all_bdas_ok = false;
                                break;
                            }
                        }
                    }
                    if !all_bdas_ok {
                        st.skip_disp_bda.fetch_add(1, Ordering::Relaxed);
                        flush_barriers(&mut rec, mem_bars, img_bars, st);
                        continue;
                    }
                    st.vk_dispatches_ready.fetch_add(1, Ordering::Relaxed);
                    // Pure image-only compute shaders (no buffer/global stores, no root UAVs,
                    // no buffer table UAVs, no raw SLOT_MEMORY) can ONLY write isolated Vulkan
                    // VRAM textures (e.g. menu/SDR tonemap & composite) and are 100% safe to run
                    // alongside D3D12 without touching shared guest RAM.
                    let safe_image_only =
                        !shader_stores && !has_root_uav && !has_buf_uav && !uses_raw_memory;
                    static DISP_LOGGED: AtomicU64 = AtomicU64::new(0);
                    if DISP_LOGGED.fetch_add(1, Ordering::Relaxed) < 12 {
                        let uav_hex: Vec<String> =
                            uav_textures.iter().map(|id| format!("{id:#x}")).collect();
                        tracing::info!(
                            pso_key,
                            ?groups,
                            shader_stores,
                            has_root_uav,
                            has_buf_uav,
                            uses_raw_memory,
                            safe_image_only,
                            ?uav_hex,
                            "[victory-vulkan] dispatch sample"
                        );
                    }
                    if (allow_host_writes || safe_image_only)
                        && let (Some(res_heap), Some(samp_heap)) = (&st.desc_heap, &st.samp_heap)
                    {
                        flush_uav_reads(
                            &mut rec,
                            layouts,
                            mem_bars,
                            img_bars,
                            &mut dirty_uav_reads,
                            uav_textures,
                        );
                        uav_handles.clear();
                        depth_uav_syncs.clear();
                        for &raw_tid in uav_textures {
                            let alias = crate::resource::alias_of(raw_tid as _);
                            let tid = alias.as_ref().map_or(raw_tid, |h| h.get() as usize);
                            if let Some(th) = materialize_tex_cached(tid, true) {
                                if th.can_ds
                                    && let Some(twins) = st
                                        .depth_twins
                                        .read()
                                        .ok()
                                        .and_then(|m| m.get(&tid).cloned())
                                {
                                    if twins.depth_uav_bound.load(Ordering::Relaxed) {
                                        queue_tex_transition(
                                            &mut rec,
                                            layouts,
                                            mem_bars,
                                            img_bars,
                                            tid | 1,
                                            &twins.depth_twin.tex,
                                            vk::ImageLayout::GENERAL,
                                            st,
                                        );
                                    }
                                    if twins.stencil_uav_bound.load(Ordering::Relaxed)
                                        && let Some(st_twin) = &twins.stencil_twin
                                    {
                                        queue_tex_transition(
                                            &mut rec,
                                            layouts,
                                            mem_bars,
                                            img_bars,
                                            tid | 2,
                                            &st_twin.tex,
                                            vk::ImageLayout::GENERAL,
                                            st,
                                        );
                                    }
                                    depth_uav_syncs.push((tid, th, twins));
                                } else {
                                    queue_tex_transition(
                                        &mut rec,
                                        layouts,
                                        mem_bars,
                                        img_bars,
                                        tid,
                                        &th.tex,
                                        vk::ImageLayout::GENERAL,
                                        st,
                                    );
                                    uav_handles.push((tid, th));
                                }
                            }
                        }
                        if st.slab_uploads_pending.load(Ordering::Acquire) {
                            push_dirty_compute_barrier(
                                mem_bars,
                                dirty_gpu_write,
                                dirty_compute_sync,
                            );
                            flush_barriers(&mut rec, mem_bars, img_bars, st);
                            flush_slab_uploads(
                                st,
                                &mut rec,
                                &mut batch_slab_staging,
                                &mut recorded_gpu_work,
                                profiler.as_deref_mut(),
                            );
                        }
                        push_dirty_compute_to_compute(mem_bars, dirty_gpu_write, dirty_compute_sync);
                        flush_barriers(&mut rec, mem_bars, img_bars, st);
                        if let (Some(diag), Some(dctx)) = (&st.diag, diag_ctx.as_mut())
                            && pso_key.contains("577248728544d74b")
                        {
                            let ud4 = user_data.get(4).copied().unwrap_or(0);
                            let ud5 = user_data.get(5).copied().unwrap_or(0);
                            let slots = [
                                ("2d_inscat", ud5.wrapping_add(64) >> 5),
                                ("2d_trans", ud5.wrapping_add(96) >> 5),
                                ("2d_depth", ud5.wrapping_add(128) >> 5),
                                ("3d_trans", ud4.wrapping_add(1216) >> 5),
                                ("3d_inscat", ud4.wrapping_add(2496) >> 5),
                                ("hdr_uav", ud5.wrapping_add(192) >> 5),
                            ];
                            let s_exp = ud4.wrapping_add(192) >> 5;
                            let mut desc_parts: Vec<String> = Vec::with_capacity(slots.len());
                            let mut to_snap: Vec<(&str, u32, usize, TexHandle)> = Vec::new();
                            for (name, slot) in slots {
                                let linked = st
                                    .tex_slot_index
                                    .lock()
                                    .ok()
                                    .and_then(|ix| ix.slot_to_tex.get(&slot).copied());
                                if let Some((rid, _)) = linked {
                                    let lay = layouts
                                        .get(&rid)
                                        .copied()
                                        .unwrap_or(vk::ImageLayout::UNDEFINED);
                                    if let Some(th) = materialize_tex_cached(rid, false) {
                                        desc_parts.push(format!(
                                            "{name}(s={slot})={rid:#x}({}x{}x{} {:?} {:?})",
                                            th.tex.width,
                                            th.tex.height,
                                            th.tex.depth,
                                            th.tex.format,
                                            lay
                                        ));
                                        if name != "hdr_uav" {
                                            to_snap.push((name, slot, rid, th));
                                        }
                                    } else {
                                        desc_parts.push(format!("{name}(s={slot})={rid:#x}(NOT_MAT)"));
                                    }
                                } else {
                                    desc_parts.push(format!("{name}(s={slot})=NONE"));
                                }
                            }
                            let seq = diag.seq.fetch_add(1, Ordering::Relaxed);
                            diag.push_line(format!(
                                "#{seq:04} FOG_PRE:{pso_key} ud4={ud4} ud5={ud5} exp_slot={s_exp} {}",
                                desc_parts.join(" ")
                            ));
                            for (name, slot, rid, th) in to_snap {
                                diag_queue_snap_forced(
                                    st,
                                    diag,
                                    dctx,
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    format!("FOG_IN:{name}(s={slot})"),
                                    rid,
                                    &th,
                                    true,
                                );
                            }
                        }
                        rec.bind_compute_pipeline(&pso);
                        let mut ud_pad = [0u32; 64];
                        let ud = fit_user_data(&pso, bdas.len(), user_data, &mut ud_pad);
                        if rec
                            .bind_descriptor_heaps(
                                vk::PipelineBindPoint::COMPUTE,
                                pso.layout,
                                res_heap,
                                samp_heap,
                            )
                            .is_ok()
                            && (!pso.has_static_samplers()
                                || rec
                                    .bind_embedded_samplers(
                                        vk::PipelineBindPoint::COMPUTE,
                                        pso.layout,
                                        2,
                                    )
                                    .is_ok())
                            && rec
                                .push_victory_abi(
                                    pso.layout,
                                    vk::ShaderStageFlags::COMPUTE,
                                    &bdas,
                                    ud,
                                )
                                .is_ok()
                        {
                            let dsq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                            let bc_id = breadcrumbs.as_deref_mut().map(|bc| {
                                bc.begin(
                                    &mut rec,
                                    frame_num,
                                    "Dispatch",
                                    pso_key.to_owned(),
                                    format!(
                                        "groups={groups:?} buf_uav={has_buf_uav} stores={shader_stores} uavs={}",
                                        uav_textures.len()
                                    ),
                                    0,
                                    0,
                                )
                            });
                            rec.dispatch(groups[0], groups[1], groups[2]);
                            if let (Some(bc), Some(id)) = (breadcrumbs.as_deref_mut(), bc_id) {
                                bc.end(&mut rec, id);
                            }
                            if barrier_per_dispatch {
                                rec.memory_barrier(
                                    vk::PipelineStageFlags2::ALL_COMMANDS,
                                    vk::AccessFlags2::MEMORY_WRITE,
                                    vk::PipelineStageFlags2::ALL_COMMANDS,
                                    vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                                );
                                *dirty_gpu_write = false;
                                *dirty_compute_sync = false;
                                st.vk_barriers_emitted.fetch_add(1, Ordering::Relaxed);
                                st.vk_barrier_calls.fetch_add(1, Ordering::Relaxed);
                            } else {
                                *dirty_gpu_write = true;
                                st.vk_barriers_saved.fetch_add(1, Ordering::Relaxed);
                            }
                            if !depth_uav_syncs.is_empty() {
                                flush_dirty_compute(&mut rec, dirty_gpu_write, dirty_compute_sync, st);
                                sync_depth_uav_twins(
                                    st,
                                    &mut rec,
                                    layouts,
                                    &depth_uav_syncs,
                                    stencil_scratch,
                                );
                            }
                            if let Some(p) = profiler.as_deref_mut() {
                                p.end_span(
                                    &mut rec,
                                    dsq,
                                    "dispatch",
                                    format!("{pso_key}@{}x{}x{}", groups[0], groups[1], groups[2]),
                                );
                            }
                            for (tid, th) in &uav_handles {
                                if th.tex.kind == TextureKind::Tex3D
                                    && th.tex.format == vk::Format::A2B10G10R10_UNORM_PACK32
                                    && th.can_sample
                                {
                                    st.last_air_trans.store(*tid, Ordering::Relaxed);
                                }
                            }
                            st.vk_dispatches_exec.fetch_add(1, Ordering::Relaxed);
                            recorded_gpu_work = true;
                        }
                        if let Some(diag) = &st.diag {
                            for (tid, th) in &uav_handles {
                                if matches!(
                                    th.tex.format,
                                    vk::Format::R32G32B32A32_UINT | vk::Format::R32G32_UINT
                                ) {
                                    diag.log_once(
                                        format!("bc_comp:{pso_key}:{:?}:{}x{}", th.tex.format, th.tex.width, th.tex.height),
                                        &format!(
                                            "BC_COMP frame={frame_num} pso={pso_key} g={groups:?} dst={tid:#x}({}x{} {:?})",
                                            th.tex.width, th.tex.height, th.tex.format
                                        ),
                                    );
                                }
                            }
                        }
                        if let (Some(diag), Some(dctx)) = (&st.diag, diag_ctx.as_mut()) {
                            flush_dirty_compute(&mut rec, dirty_gpu_write, dirty_compute_sync, st);
                            if uav_handles.is_empty() {
                                let seq = diag.seq.fetch_add(1, Ordering::Relaxed);
                                diag.push_line(format!(
                                    "#{seq:04} CS_BUF:{pso_key} g={groups:?} buf_uav={has_buf_uav} stores={shader_stores}"
                                ));
                            } else {
                                for (tid, th) in &uav_handles {
                                    diag_queue_snap(
                                        st,
                                        diag,
                                        dctx,
                                        &mut rec,
                                        layouts,
                                        mem_bars,
                                        img_bars,
                                        format!("CS:{pso_key} g={groups:?}"),
                                        *tid,
                                        th,
                                    );
                                }
                            }
                        }
                        for (tid, th) in uav_handles.drain(..) {
                            if th.can_sample && !dirty_uav_reads.iter().any(|(id, _)| *id == tid) {
                                dirty_uav_reads.push((tid, th));
                            }
                        }
                    } else {
                        flush_barriers(&mut rec, mem_bars, img_bars, st);
                    }
                }
                VkCmd::DispatchIndirect {
                    pso_id,
                    pso_key,
                    root_sources,
                    user_data,
                    uav_textures,
                    has_buf_uav,
                    shader_stores,
                    args_va,
                } => {
                    let pso_key = pso_key.str(&arena.pso_keys);
                    let root_sources = root_sources.slice(&arena.root_sources);
                    let user_data = user_data.slice(&arena.user_data);
                    let uav_textures = uav_textures.slice(&arena.uav_textures);
                    let Some(cached) = lookup_cached_pso(st, &mut last_pso, pso_id) else {
                        st.skip_disp_pso.fetch_add(1, Ordering::Relaxed);
                        flush_barriers(&mut rec, mem_bars, img_bars, st);
                        continue;
                    };
                    let pso = &cached.pso;
                    let req_rds = cached.root_desc_count;
                    let has_root_uav = cached.has_root_uav;
                    let uses_raw_memory = cached.uses_raw_memory;
                    let uses_rt_table = cached.uses_rt_table;
                    static ALLOW_RAW_MEM_IND: OnceLock<bool> = OnceLock::new();
                    let allow_raw_mem = *ALLOW_RAW_MEM_IND.get_or_init(|| {
                        std::env::var_os("VICTORY_VK_ALLOW_RAW_MEM").is_some_and(|v| v == "1")
                    });
                    let rt_allowed = st.bypass_d3d12
                        && !victory_shader::emit::bvh_no_hit()
                        && crate::vk_rt::is_working();
                    if st.gate_rt_on_pso
                        && (uses_rt_table || cached.has_ray_queries)
                        && st.pso_slow_pending.load(Ordering::Acquire) > 0
                    {
                        st.skip_disp_pso.fetch_add(1, Ordering::Relaxed);
                        flush_barriers(&mut rec, mem_bars, img_bars, st);
                        continue;
                    }
                    let raw_mem_allowed = allow_raw_mem
                        || (st.bypass_d3d12
                            && !victory_shader::emit::bvh_no_hit()
                            && st.aux_memory_dir.is_some());
                    let safe_image_only =
                        !shader_stores && !has_root_uav && !has_buf_uav && !uses_raw_memory;
                    if (!allow_host_writes && !safe_image_only)
                        || (uses_rt_table && !rt_allowed)
                        || (uses_raw_memory && !raw_mem_allowed)
                    {
                        static SKIP_IND_SEEN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
                        let set = SKIP_IND_SEEN.get_or_init(|| Mutex::new(HashSet::new()));
                        if let Ok(mut g) = set.lock()
                            && g.len() < 32
                        {
                            let key_name = if cached.key.is_empty() { pso_key } else { cached.key.as_str() };
                            let full_key = format!("cs:{key_name}");
                            if g.insert(format!("ind:{full_key}")) {
                                tracing::info!(
                                    pso = %full_key,
                                    pso_id = format_args!("{pso_id:#x}"),
                                    has_ray_queries = cached.has_ray_queries,
                                    uses_rt_table,
                                    uses_raw_memory,
                                    allow_raw_mem,
                                    allow_host_writes,
                                    "[victory-vulkan] skip_disp_bda (indirect): rt/raw_memory"
                                );
                            }
                        }
                        st.skip_disp_bda.fetch_add(1, Ordering::Relaxed);
                        flush_barriers(&mut rec, mem_bars, img_bars, st);
                        continue;
                    }
                    if uses_raw_memory {
                        static RAW_MEM_IND_OK: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
                        let set = RAW_MEM_IND_OK.get_or_init(|| Mutex::new(HashSet::new()));
                        if let Ok(mut g) = set.lock()
                            && g.len() < 16
                        {
                            let key_name = if cached.key.is_empty() { pso_key } else { cached.key.as_str() };
                            let full_key = format!("cs:{key_name}");
                            if g.insert(format!("ind:{full_key}")) {
                                tracing::info!(
                                    pso = %full_key,
                                    "[victory-vulkan] non-RT raw_memory indirect compute dispatch enabled"
                                );
                            }
                        }
                    }
                    bdas.clear();
                    let mut all_bdas_ok = root_sources.len() >= req_rds;
                    if all_bdas_ok {
                        for &src in root_sources.iter().take(req_rds) {
                            if let Some(bda) = resolve_root_cached(src) {
                                bdas.push(bda);
                            } else {
                                all_bdas_ok = false;
                                break;
                            }
                        }
                    }
                    if !all_bdas_ok {
                        static SKIP_IND_BDA: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
                        let set = SKIP_IND_BDA.get_or_init(|| Mutex::new(HashSet::new()));
                        if let Ok(mut g) = set.lock()
                            && g.len() < 16
                        {
                            let full_key = format!("cs:{pso_key}");
                            if g.insert(full_key.clone()) {
                                tracing::info!(
                                    pso = %full_key,
                                    "[victory-vulkan] skip_disp_bda (indirect): root_source unresolved"
                                );
                            }
                        }
                        st.skip_disp_bda.fetch_add(1, Ordering::Relaxed);
                        flush_barriers(&mut rec, mem_bars, img_bars, st);
                        continue;
                    }
                    let Some((arg_buf, arg_off)) =
                        translate_buf_cached(args_va as usize, 12)
                    else {
                        static SKIP_IND_ARG: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
                        let set = SKIP_IND_ARG.get_or_init(|| Mutex::new(HashSet::new()));
                        if let Ok(mut g) = set.lock()
                            && g.len() < 16
                        {
                            let full_key = format!("cs:{pso_key}");
                            if g.insert(full_key.clone()) {
                                tracing::info!(
                                    pso = %full_key,
                                    args_va = format_args!("{args_va:#x}"),
                                    "[victory-vulkan] skip_disp_bda (indirect): args_va unresolved"
                                );
                            }
                        }
                        st.skip_disp_bda.fetch_add(1, Ordering::Relaxed);
                        flush_barriers(&mut rec, mem_bars, img_bars, st);
                        continue;
                    };
                    st.vk_dispatches_ready.fetch_add(1, Ordering::Relaxed);
                    if (allow_host_writes || safe_image_only)
                        && let (Some(res_heap), Some(samp_heap)) = (&st.desc_heap, &st.samp_heap)
                    {
                        flush_uav_reads(
                            &mut rec,
                            layouts,
                            mem_bars,
                            img_bars,
                            &mut dirty_uav_reads,
                            uav_textures,
                        );
                        uav_handles.clear();
                        depth_uav_syncs.clear();
                        for &raw_tid in uav_textures {
                            let alias = crate::resource::alias_of(raw_tid as _);
                            let tid = alias.as_ref().map_or(raw_tid, |h| h.get() as usize);
                            if let Some(th) = materialize_tex_cached(tid, true) {
                                if th.can_ds
                                    && let Some(twins) = st
                                        .depth_twins
                                        .read()
                                        .ok()
                                        .and_then(|m| m.get(&tid).cloned())
                                {
                                    if twins.depth_uav_bound.load(Ordering::Relaxed) {
                                        queue_tex_transition(
                                            &mut rec,
                                            layouts,
                                            mem_bars,
                                            img_bars,
                                            tid | 1,
                                            &twins.depth_twin.tex,
                                            vk::ImageLayout::GENERAL,
                                            st,
                                        );
                                    }
                                    if twins.stencil_uav_bound.load(Ordering::Relaxed)
                                        && let Some(st_twin) = &twins.stencil_twin
                                    {
                                        queue_tex_transition(
                                            &mut rec,
                                            layouts,
                                            mem_bars,
                                            img_bars,
                                            tid | 2,
                                            &st_twin.tex,
                                            vk::ImageLayout::GENERAL,
                                            st,
                                        );
                                    }
                                    depth_uav_syncs.push((tid, th, twins));
                                } else {
                                    queue_tex_transition(
                                        &mut rec,
                                        layouts,
                                        mem_bars,
                                        img_bars,
                                        tid,
                                        &th.tex,
                                        vk::ImageLayout::GENERAL,
                                        st,
                                    );
                                    uav_handles.push((tid, th));
                                }
                            }
                        }
                        push_dirty_compute_to_indirect_compute(
                            mem_bars,
                            dirty_gpu_write,
                            dirty_compute_sync,
                        );
                        flush_barriers(&mut rec, mem_bars, img_bars, st);
                        let (eff_arg_buf, eff_arg_off) = if let (Some(clamper), Some(ind_scratch)) =
                            (&st.indirect_clamper, indirect_scratch)
                            && let Some((cbuf, coff, _)) = clamp_indirect_one(
                                &mut rec,
                                clamper,
                                ind_scratch,
                                indirect_cursor,
                                args_va,
                                None,
                                IndirectKind::Dispatch,
                                12,
                                1,
                            ) {
                            IndirectClamper::barrier_after_clamp(&mut rec);
                            (cbuf, coff)
                        } else {
                            (arg_buf, arg_off)
                        };
                        rec.bind_compute_pipeline(&pso);
                        let mut ud_pad = [0u32; 64];
                        let ud = fit_user_data(&pso, bdas.len(), user_data, &mut ud_pad);
                        if rec
                            .bind_descriptor_heaps(
                                vk::PipelineBindPoint::COMPUTE,
                                pso.layout,
                                res_heap,
                                samp_heap,
                            )
                            .is_ok()
                            && (!pso.has_static_samplers()
                                || rec
                                    .bind_embedded_samplers(
                                        vk::PipelineBindPoint::COMPUTE,
                                        pso.layout,
                                        2,
                                    )
                                    .is_ok())
                            && rec
                                .push_victory_abi(
                                    pso.layout,
                                    vk::ShaderStageFlags::COMPUTE,
                                    &bdas,
                                    ud,
                                )
                                .is_ok()
                        {
                            let dsq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                            let bc_id = breadcrumbs.as_deref_mut().map(|bc| {
                                bc.begin(
                                    &mut rec,
                                    frame_num,
                                    "DispatchIndirect",
                                    pso_key.to_owned(),
                                    format!(
                                        "arg_off={arg_off} buf_uav={has_buf_uav} stores={shader_stores} uavs={}",
                                        uav_textures.len()
                                    ),
                                    args_va,
                                    0,
                                )
                            });
                            rec.dispatch_indirect(eff_arg_buf, eff_arg_off);
                            if let (Some(bc), Some(id)) = (breadcrumbs.as_deref_mut(), bc_id) {
                                bc.end(&mut rec, id);
                            }
                            if barrier_per_dispatch {
                                rec.memory_barrier(
                                    vk::PipelineStageFlags2::ALL_COMMANDS,
                                    vk::AccessFlags2::MEMORY_WRITE,
                                    vk::PipelineStageFlags2::ALL_COMMANDS,
                                    vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                                );
                                *dirty_gpu_write = false;
                                *dirty_compute_sync = false;
                                st.vk_barriers_emitted.fetch_add(1, Ordering::Relaxed);
                                st.vk_barrier_calls.fetch_add(1, Ordering::Relaxed);
                            } else {
                                *dirty_gpu_write = true;
                                st.vk_barriers_saved.fetch_add(1, Ordering::Relaxed);
                            }
                            if !depth_uav_syncs.is_empty() {
                                flush_dirty_compute(&mut rec, dirty_gpu_write, dirty_compute_sync, st);
                                sync_depth_uav_twins(
                                    st,
                                    &mut rec,
                                    layouts,
                                    &depth_uav_syncs,
                                    stencil_scratch,
                                );
                            }
                            if let Some(p) = profiler.as_deref_mut() {
                                p.end_span(&mut rec, dsq, "dispatch", format!("{pso_key}@ind"));
                            }
                            for (tid, th) in &uav_handles {
                                if th.tex.kind == TextureKind::Tex3D
                                    && th.tex.format == vk::Format::A2B10G10R10_UNORM_PACK32
                                    && th.can_sample
                                {
                                    st.last_air_trans.store(*tid, Ordering::Relaxed);
                                }
                            }
                            st.vk_dispatches_exec.fetch_add(1, Ordering::Relaxed);
                            recorded_gpu_work = true;
                        }
                        if let (Some(diag), Some(dctx)) = (&st.diag, diag_ctx.as_mut()) {
                            flush_dirty_compute(&mut rec, dirty_gpu_write, dirty_compute_sync, st);
                            if uav_handles.is_empty() {
                                let seq = diag.seq.fetch_add(1, Ordering::Relaxed);
                                diag.push_line(format!(
                                    "#{seq:04} CS_IND_BUF:{pso_key} buf_uav={has_buf_uav} stores={shader_stores}"
                                ));
                            } else {
                                for (tid, th) in &uav_handles {
                                    diag_queue_snap(
                                        st,
                                        diag,
                                        dctx,
                                        &mut rec,
                                        layouts,
                                        mem_bars,
                                        img_bars,
                                        format!("CS_IND:{pso_key}"),
                                        *tid,
                                        th,
                                    );
                                }
                            }
                        }
                        for (tid, th) in uav_handles.drain(..) {
                            if th.can_sample && !dirty_uav_reads.iter().any(|(id, _)| *id == tid) {
                                dirty_uav_reads.push((tid, th));
                            }
                        }
                    } else {
                        flush_barriers(&mut rec, mem_bars, img_bars, st);
                    }
                }
                VkCmd::Draw(d) => {
                    let pso_key = d.pso_key.str(&arena.pso_keys);
                    let targets = d.targets.slice(&arena.targets);
                    let root_sources = d.root_sources.slice(&arena.root_sources);
                    let user_data = d.user_data.slice(&arena.user_data);
                    let uav_textures = d.uav_textures.slice(&arena.uav_textures);
                    let vertex_vas = d.vertex_vas.slice(&arena.vertex_vas);
                    let Some(cached) = lookup_cached_pso(st, &mut last_pso, d.pso_id) else {
                        st.skip_draw_pso.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    let pso = &cached.pso;
                    let color_fmts = &cached.color_formats;
                    let depth_fmt = cached.depth_format;
                    let depth_write = cached.depth_write;
                    let stencil_write = cached.stencil_write;
                    let topology_class = cached.topology_class;
                    let vb_slots = &cached.vertex_binding_slots;
                    let req_rds = cached.root_desc_count;
                    let has_root_uav = cached.has_root_uav;
                    let uses_raw_memory = cached.uses_raw_memory;
                    let uses_rt_table = cached.uses_rt_table;
                    let rt_allowed = st.bypass_d3d12
                        && !victory_shader::emit::bvh_no_hit()
                        && crate::vk_rt::is_working();
                    if st.gate_rt_on_pso
                        && (uses_rt_table || cached.has_ray_queries)
                        && st.pso_slow_pending.load(Ordering::Acquire) > 0
                    {
                        st.skip_draw_pso.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let raw_mem_allowed = st.bypass_d3d12
                        && !victory_shader::emit::bvh_no_hit()
                        && st.aux_memory_dir.is_some();
                    if (uses_rt_table && !rt_allowed) || (uses_raw_memory && !raw_mem_allowed) {
                        static SKIP_RAW_LOG: AtomicU64 = AtomicU64::new(0);
                        if SKIP_RAW_LOG.fetch_add(1, Ordering::Relaxed) < 6 {
                            let prefix = if d.is_mesh { "ms" } else { "vs" };
                            let key_name = if cached.key.is_empty() { pso_key } else { cached.key.as_str() };
                            tracing::info!(
                                pso = %format_args!("{prefix}:{key_name}"),
                                pso_id = format_args!("{:#x}", d.pso_id),
                                has_ray_queries = cached.has_ray_queries,
                                uses_rt_table,
                                uses_raw_memory,
                                "[victory-vulkan] skip_draw_bda: raw_memory/rt_table"
                            );
                        }
                        st.skip_draw_bda.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if !allow_host_writes
                        && matches!(
                            d.kind,
                            VkDrawKind::Indirect { .. }
                                | VkDrawKind::IndexedIndirect { .. }
                                | VkDrawKind::MeshIndirect { .. }
                        )
                    {
                        st.skip_draw_bda.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    // Validate attachment count + formats match the compiled dynamic-rendering PSO.
                    // In D3D12, extra trailing OM render targets or an unused bound DSV when the PSO
                    // has `DSVFormat == UNKNOWN` are legal; bind only the attachments declared by the PSO.
                    if targets.len() < color_fmts.len() {
                        st.skip_draw_rt.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let want_depth = depth_fmt != vk::Format::UNDEFINED;
                    if want_depth && d.depth == 0 {
                        st.skip_draw_rt.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let has_draw_uavs = !uav_textures.is_empty();
                    let is_indirect_draw = matches!(
                        d.kind,
                        VkDrawKind::Indirect { .. }
                            | VkDrawKind::IndexedIndirect { .. }
                            | VkDrawKind::MeshIndirect { .. }
                    );
                    if is_indirect_draw
                        && !preclamped_indirect.contains_key(&cmd_idx)
                        && let (Some(clamper), Some(ind_scratch)) =
                            (&st.indirect_clamper, indirect_scratch)
                        && !scan_cmds.is_empty()
                    {
                        queue_close_active_pass(
                            &mut rec,
                            layouts,
                            mem_bars,
                            img_bars,
                            &mut active_pass,
                            st,
                            profiler.as_deref_mut(),
                            breadcrumbs.as_deref_mut(),
                            diag_ctx.as_mut(),
                        );
                        flush_dirty_transfers(
                            mem_bars,
                            &mut dirty_transfer_dsts,
                            &mut dirty_transfer_srcs,
                        );
                        push_dirty_compute_barrier(mem_bars, dirty_gpu_write, dirty_compute_sync);
                        flush_barriers(&mut rec, mem_bars, img_bars, st);
                        if st.slab_uploads_pending.load(Ordering::Acquire) {
                            flush_slab_uploads(
                                st,
                                &mut rec,
                                &mut batch_slab_staging,
                                &mut recorded_gpu_work,
                                profiler.as_deref_mut(),
                            );
                        }
                        let mut clamped_any = false;
                        for (j, &sc) in scan_cmds.iter().enumerate().skip(cmd_idx) {
                            match sc {
                                ScanCmd::NonDraw => break,
                                ScanCmd::Draw { writes } => {
                                    if writes {
                                        break;
                                    }
                                }
                                ScanCmd::IndirectDraw {
                                    kind,
                                    args_va,
                                    stride,
                                    max_count,
                                    count_va,
                                    writes,
                                } => {
                                    if let Some(clamped) = clamp_indirect_one(
                                        &mut rec,
                                        clamper,
                                        ind_scratch,
                                        indirect_cursor,
                                        args_va,
                                        count_va,
                                        kind,
                                        stride,
                                        max_count,
                                    ) {
                                        preclamped_indirect.insert(j, clamped);
                                        clamped_any = true;
                                    }
                                    if writes {
                                        break;
                                    }
                                }
                            }
                        }
                        if clamped_any {
                            IndirectClamper::barrier_after_clamp(&mut rec);
                            recorded_gpu_work = true;
                        }
                    }
                    let bc_per_draw = breadcrumbs.as_deref().is_some_and(|bc| bc.per_draw);
                    let depth_read_only = want_depth && !depth_write && !stencil_write;
                    // Fast path: when targets, subresources, formats, and depth-write mode match
                    // the currently open render pass (~89% of draws), skip texture/view lookups.
                    let fast_reuse_pass = !has_draw_uavs
                        && !bc_per_draw
                        && !st.slab_uploads_pending.load(Ordering::Acquire)
                        && active_pass.as_ref().is_some_and(|ap| {
                            !(ap.wrote_uav && is_indirect_draw)
                                && ap.target_ids.len() == color_fmts.len()
                                && ap.depth_read_only == depth_read_only
                                && !(ap.wrote_depth && !depth_write)
                                && ap.target_ids.iter().enumerate().all(|(i, &(tid, sub, fmt))| {
                                    let (dtid, dsub) = targets[i];
                                    dtid == tid && dsub == sub && color_fmts[i] == fmt
                                })
                                && match (want_depth, ap.depth_id) {
                                    (false, None) => true,
                                    (true, Some((did, dsub, dfmt))) => {
                                        d.depth == did && d.depth_sub == dsub && depth_fmt == dfmt
                                    }
                                    _ => false,
                                }
                        });
                    color_handles.clear();
                    let mut depth_handle: Option<(usize, TexHandle, vk::ImageView, u32)> = None;
                    if !fast_reuse_pass {
                        let mut att_ok = true;
                        for (i, &(tid, sub)) in targets.iter().take(color_fmts.len()).enumerate() {
                            if let Some(th) = materialize_tex_cached(tid, true)
                                && th.can_rt
                                && let Some(view) = th.view_for_rt_sub(color_fmts[i], sub.0, sub.1)
                            {
                                let mip = sub.0.min(th.tex.mip_levels.saturating_sub(1));
                                color_handles.push((tid, th, view, mip));
                            } else {
                                att_ok = false;
                                break;
                            }
                        }
                        depth_handle = if want_depth {
                            if let Some(dh) = materialize_tex_cached(d.depth, true)
                                && dh.can_ds
                                && dh.tex.format == depth_fmt
                            {
                                let ds_view = dh.view_for_ds_sub(d.depth_sub.0, d.depth_sub.1);
                                let mip = d.depth_sub.0.min(dh.tex.mip_levels.saturating_sub(1));
                                Some((d.depth, dh, ds_view, mip))
                            } else {
                                att_ok = false;
                                None
                            }
                        } else {
                            None
                        };
                        if !att_ok {
                            static SKIP_RT_LOG: AtomicU64 = AtomicU64::new(0);
                            if SKIP_RT_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                                let prefix = if d.is_mesh { "ms" } else { "vs" };
                                let d_fmt = (d.depth != 0).then(|| {
                                    st.textures
                                        .read()
                                        .ok()
                                        .and_then(|t| t.get(&d.depth).map(|m| (m.tex.format, m.can_ds)))
                                });
                                let d_meta = (d.depth != 0).then(|| {
                                    st.tex_meta.read().ok().and_then(|m| m.get(&d.depth).copied())
                                });
                                let rt_info: Vec<_> = targets
                                    .iter()
                                    .take(color_fmts.len())
                                    .map(|(tid, _)| {
                                        let tex = st.textures.read().ok().and_then(|t| {
                                            t.get(tid).map(|m| (m.tex.format, m.can_rt, m.mutable_format))
                                        });
                                        let meta = st.tex_meta.read().ok().and_then(|m| m.get(tid).copied());
                                        (*tid, tex, meta)
                                    })
                                    .collect();
                                tracing::info!(
                                    pso = %format_args!("{prefix}:{pso_key}"),
                                    ?color_fmts,
                                    ?rt_info,
                                    ?depth_fmt,
                                    ?d_fmt,
                                    ?d_meta,
                                    "[victory-vulkan] skip_draw_rt detail"
                                );
                            }
                            st.skip_draw_rt.fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                    }

                    // Translate all required root BDAs (auto-importing committed host pages on demand).
                    bdas.clear();
                    let mut bdas_ok = root_sources.len() >= req_rds;
                    if bdas_ok {
                        for &src in root_sources.iter().take(req_rds) {
                            if let Some(bda) = resolve_root_cached(src) {
                                bdas.push(bda);
                            } else {
                                bdas_ok = false;
                                break;
                            }
                        }
                    }
                    if !bdas_ok {
                        static SKIP_BDA_LOG: AtomicU64 = AtomicU64::new(0);
                        if SKIP_BDA_LOG.fetch_add(1, Ordering::Relaxed) < 6 {
                            let prefix = if d.is_mesh { "ms" } else { "vs" };
                            let vq = root_sources.iter().find_map(|s| match *s {
                                VkRootSource::GuestVa(va) | VkRootSource::GuestUav(va) => {
                                    use windows_sys::Win32::System::Memory::{
                                        MEMORY_BASIC_INFORMATION, VirtualQuery,
                                    };
                                    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                                    let q = unsafe {
                                        VirtualQuery(
                                            va as *const c_void,
                                            &mut info,
                                            std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                                        )
                                    };
                                    Some((va, q, info.State, info.Type, info.Protect))
                                }
                                _ => None,
                            });
                            tracing::info!(
                                pso = %format_args!("{prefix}:{pso_key}"),
                                req_rds,
                                sources = ?root_sources,
                                ?vq,
                                "[victory-vulkan] skip_draw_bda: root_source unresolved"
                            );
                        }
                        st.skip_draw_bda.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    // While D3D12 co-executes on shared guest RAM, skip draws with root UAVs
                    // (read-only root CBV/SRV draws targeting isolated Vulkan RTs are safe).
                    if !allow_host_writes && has_root_uav {
                        st.skip_draw_bda.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }

                    // Translate vertex & index buffers (zero-copy BDA pool first, falling back to
                    // transient staging ring for MEM_MAPPED UI vertex/index buffers).
                    bound_vbs.clear();
                    let mut vb_ok = true;
                    for &slot in vb_slots {
                        if let Some(&(_, va, sz, stride)) =
                            vertex_vas.iter().find(|&&(s, _, _, _)| s == slot)
                            && let Some((buf, off)) =
                                translate_buf_cached(va as usize, sz.max(16) as usize)
                                    .or_else(|| {
                                        stage_transient_buffer(
                                            &st.backend.device,
                                            vb_staging,
                                            vb_cursor,
                                            vb_half,
                                            vb_overflow_active,
                                            &mut batch_vb_overflow,
                                            va as usize,
                                            sz.max(16) as usize,
                                        )
                                    })
                        {
                            bound_vbs.push((slot, buf, off, u64::from(stride)));
                        } else {
                            vb_ok = false;
                            break;
                        }
                    }
                    if !vb_ok {
                        st.skip_draw_vb.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let bound_ib = match d.kind {
                        VkDrawKind::Indexed { .. } | VkDrawKind::IndexedIndirect { .. } => {
                            let Some((va, sz, is_u32)) = d.index_va else {
                                st.skip_draw_vb.fetch_add(1, Ordering::Relaxed);
                                continue;
                            };
                            let Some((buf, off)) =
                                translate_buf_cached(va as usize, sz.max(4) as usize)
                                    .or_else(|| {
                                        stage_transient_buffer(
                                            &st.backend.device,
                                            vb_staging,
                                            vb_cursor,
                                            vb_half,
                                            vb_overflow_active,
                                            &mut batch_vb_overflow,
                                            va as usize,
                                            sz.max(4) as usize,
                                        )
                                    })
                            else {
                                st.skip_draw_vb.fetch_add(1, Ordering::Relaxed);
                                continue;
                            };
                            Some((
                                buf,
                                off,
                                if is_u32 {
                                    vk::IndexType::UINT32
                                } else {
                                    vk::IndexType::UINT16
                                },
                            ))
                        }
                        _ => None,
                    };

                    let (Some(res_heap), Some(samp_heap)) = (&st.desc_heap, &st.samp_heap) else {
                        continue;
                    };

                    let (area, area_w, area_h) = if fast_reuse_pass {
                        let a = active_pass.as_ref().unwrap().area;
                        (a, a.extent.width, a.extent.height)
                    } else {
                        let (mut area_w, mut area_h) = (u32::MAX, u32::MAX);
                        for &(_, ref th, _, mip) in &color_handles {
                            area_w = area_w.min((th.tex.width >> mip).max(1));
                            area_h = area_h.min((th.tex.height >> mip).max(1));
                        }
                        if let Some((_, ref dh, _, mip)) = depth_handle {
                            area_w = area_w.min((dh.tex.width >> mip).max(1));
                            area_h = area_h.min((dh.tex.height >> mip).max(1));
                        }
                        if area_w == u32::MAX || area_h == u32::MAX {
                            if let Some(v) = d.viewport {
                                area_w = (v[0].max(0.0) + v[2].max(1.0)).ceil().clamp(1.0, 16384.0) as u32;
                                area_h = (v[1].max(0.0) + v[3].max(1.0)).ceil().clamp(1.0, 16384.0) as u32;
                            } else if let Some(r) = d.scissor {
                                area_w = r[2].clamp(1, 16384) as u32;
                                area_h = r[3].clamp(1, 16384) as u32;
                            } else {
                                area_w = 1280;
                                area_h = 720;
                            }
                        }
                        if area_w == 0 || area_h == 0 {
                            continue;
                        }
                        (
                            vk::Rect2D {
                                offset: vk::Offset2D { x: 0, y: 0 },
                                extent: vk::Extent2D {
                                    width: area_w,
                                    height: area_h,
                                },
                            },
                            area_w,
                            area_h,
                        )
                    };
                    let pass_wrote_uav = d.shader_writes || has_root_uav || has_draw_uavs;
                    draw_uav_handles.clear();
                    if fast_reuse_pass && active_pass.is_some() {
                        st.vk_pass_merges.fetch_add(1, Ordering::Relaxed);
                        if let Some(ap) = active_pass.as_mut() {
                            if max_pass_draws > 0 && ap.prof_draws >= max_pass_draws {
                                split_active_pass_in_place(
                                    &mut rec,
                                    ap,
                                    profiler.as_deref_mut(),
                                    breadcrumbs.as_deref_mut(),
                                    frame_num,
                                    pso_key,
                                );
                            }
                            ap.wrote_depth |= depth_write;
                            ap.wrote_uav |= pass_wrote_uav;
                            ap.prof_draws += 1;
                        }
                    } else {
                        color_keys.clear();
                        color_keys.extend(color_handles.iter().map(|&(tid, _, view, _)| (tid, view)));
                        let depth_key =
                            depth_handle.as_ref().map(|&(did, _, ds_view, _)| (did, ds_view));
                        let can_reuse_pass = !has_draw_uavs
                            && !bc_per_draw
                            && !st.slab_uploads_pending.load(Ordering::Acquire)
                            && active_pass.as_ref().is_some_and(|ap| {
                                !(ap.wrote_uav && is_indirect_draw)
                                    && ap.area == area
                                    && ap.color_keys == color_keys
                                    && ap.depth_key == depth_key
                                    && ap.depth_read_only == depth_read_only
                                    && !(ap.wrote_depth && !depth_write)
                            });
                        if can_reuse_pass {
                            st.vk_pass_merges.fetch_add(1, Ordering::Relaxed);
                            if let Some(ap) = active_pass.as_mut() {
                                if max_pass_draws > 0 && ap.prof_draws >= max_pass_draws {
                                    split_active_pass_in_place(
                                        &mut rec,
                                        ap,
                                        profiler.as_deref_mut(),
                                        breadcrumbs.as_deref_mut(),
                                        frame_num,
                                        pso_key,
                                    );
                                }
                                ap.wrote_depth |= depth_write;
                                ap.wrote_uav |= pass_wrote_uav;
                                ap.prof_draws += 1;
                            }
                        } else {
                            queue_close_active_pass(
                                &mut rec,
                                layouts,
                                mem_bars,
                                img_bars,
                                &mut active_pass,
                                st,
                                profiler.as_deref_mut(),
                                breadcrumbs.as_deref_mut(),
                                diag_ctx.as_mut(),
                            );
                            if st.slab_uploads_pending.load(Ordering::Acquire) {
                                push_dirty_compute_barrier(
                                    mem_bars,
                                    dirty_gpu_write,
                                    dirty_compute_sync,
                                );
                                flush_barriers(&mut rec, mem_bars, img_bars, st);
                                flush_slab_uploads(
                                    st,
                                    &mut rec,
                                    &mut batch_slab_staging,
                                    &mut recorded_gpu_work,
                                    profiler.as_deref_mut(),
                                );
                            }
                            push_dirty_compute_to_graphics(
                                mem_bars,
                                dirty_gpu_write,
                                dirty_compute_sync,
                            );
                            for &raw_tid in uav_textures {
                                let alias = crate::resource::alias_of(raw_tid as _);
                                let tid = alias.as_ref().map_or(raw_tid, |h| h.get() as usize);
                                if !color_handles.iter().any(|(c, _, _, _)| *c == tid)
                                    && depth_handle.as_ref().is_none_or(|(did, _, _, _)| *did != tid)
                                    && let Some(th) = materialize_tex_cached(tid, false)
                                {
                                    queue_tex_transition(
                                        &mut rec,
                                        layouts,
                                        mem_bars,
                                        img_bars,
                                        tid,
                                        &th.tex,
                                        vk::ImageLayout::GENERAL,
                                        st,
                                    );
                                    draw_uav_handles.push((tid, th));
                                }
                            }
                            for &(tid, ref th, _, _) in &color_handles {
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    tid,
                                    &th.tex,
                                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                                    st,
                                );
                            }
                            if let Some((did, ref dh, _, _)) = depth_handle {
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    did,
                                    &dh.tex,
                                    if depth_read_only {
                                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                    } else {
                                        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                                    },
                                    st,
                                );
                            }
                            flush_barriers(&mut rec, mem_bars, img_bars, st);
                            color_atts.clear();
                            color_atts.extend(
                                color_handles
                                    .iter()
                                    .map(|(_, _, view, _)| ColorAttachment::load(*view)),
                            );
                            let depth_att = depth_handle.as_ref().map(|(_, dh, ds_view, _)| {
                                if depth_read_only {
                                    DepthAttachment::load_read_only(*ds_view, dh.has_stencil)
                                } else {
                                    DepthAttachment::load(*ds_view, dh.has_stencil)
                                }
                            });
                            // Ensure descriptor buffers are bound OUTSIDE dynamic rendering
                            // (`VUID-vkCmdBindDescriptorBuffersEXT-renderpass`) before opening the pass.
                            let _ = rec.bind_descriptor_buffers(res_heap, samp_heap);
                            let rp_sq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                            let bc_id = breadcrumbs.as_deref_mut().map(|bc| {
                                bc.begin(
                                    &mut rec,
                                    frame_num,
                                    "RenderPass",
                                    pso_key.to_owned(),
                                    format!(
                                        "area={}x{} rts={} ds={}",
                                        area_w,
                                        area_h,
                                        color_handles.len(),
                                        depth_handle.is_some()
                                    ),
                                    0,
                                    0,
                                )
                            });
                            rec.begin_rendering(area, &color_atts, depth_att.as_ref());
                            let target_ids: Vec<(usize, (u32, u32), vk::Format)> = targets
                                .iter()
                                .take(color_fmts.len())
                                .enumerate()
                                .map(|(i, &(tid, sub))| (tid, sub, color_fmts[i]))
                                .collect();
                            let depth_id =
                                want_depth.then_some((d.depth, d.depth_sub, depth_fmt));
                            active_pass = Some(ActiveRenderPass {
                                target_ids,
                                depth_id,
                                color_keys: color_keys.clone(),
                                depth_key,
                                area,
                                wrote_depth: depth_write,
                                wrote_uav: pass_wrote_uav,
                                depth_read_only,
                                color_handles: color_handles
                                    .iter()
                                    .map(|(tid, th, _, _)| (*tid, th.clone()))
                                    .collect(),
                                depth_handle: depth_handle
                                    .as_ref()
                                    .map(|(did, dh, _, _)| (*did, dh.clone())),
                                saved_color_atts: color_atts.clone(),
                                saved_depth_att: depth_att,
                                last_vp: None,
                                last_sc: None,
                                last_blend: None,
                                last_stencil: None,
                                last_db: None,
                                last_topo: None,
                                prof_start_q: rp_sq,
                                prof_label: pso_key.to_owned(),
                                prof_draws: 1,
                                bc_id,
                            });
                        }
                    }
                    // Negative Vulkan viewport height flips Y to match D3D12 NDC (+Y up).
                    let vp = if let Some(v) = d.viewport {
                        let w = v[2].max(1.0);
                        let h = v[3].max(1.0);
                        vk::Viewport {
                            x: v[0],
                            y: v[1] + h,
                            width: w,
                            height: -h,
                            min_depth: v[4].clamp(0.0, 1.0),
                            max_depth: v[5].clamp(0.0, 1.0),
                        }
                    } else {
                        vk::Viewport {
                            x: 0.0,
                            y: area_h as f32,
                            width: area_w as f32,
                            height: -(area_h as f32),
                            min_depth: 0.0,
                            max_depth: 1.0,
                        }
                    };
                    let sc = if let Some(r) = d.scissor {
                        let x0 = r[0].clamp(0, area_w as i32);
                        let y0 = r[1].clamp(0, area_h as i32);
                        let x1 = r[2].clamp(x0, area_w as i32);
                        let y1 = r[3].clamp(y0, area_h as i32);
                        vk::Rect2D {
                            offset: vk::Offset2D { x: x0, y: y0 },
                            extent: vk::Extent2D {
                                width: (x1 - x0) as u32,
                                height: (y1 - y0) as u32,
                            },
                        }
                    } else {
                        area
                    };
                    let vp_key = [
                        vp.x.to_bits(),
                        vp.y.to_bits(),
                        vp.width.to_bits(),
                        vp.height.to_bits(),
                        vp.min_depth.to_bits(),
                        vp.max_depth.to_bits(),
                    ];
                    let sc_key = [
                        sc.offset.x,
                        sc.offset.y,
                        sc.extent.width as i32,
                        sc.extent.height as i32,
                    ];
                    let blend = d.blend.unwrap_or([0.0; 4]);
                    let blend_key = [
                        blend[0].to_bits(),
                        blend[1].to_bits(),
                        blend[2].to_bits(),
                        blend[3].to_bits(),
                    ];
                    let stencil_ref = d.stencil.unwrap_or(0);
                    let db = d.depth_bounds.unwrap_or([0.0, 1.0]);
                    let db_clamped = [db[0].clamp(0.0, 1.0), db[1].clamp(0.0, 1.0)];
                    let db_key = [db_clamped[0].to_bits(), db_clamped[1].to_bits()];
                    let ap = active_pass.as_mut();
                    if ap.as_ref().is_none_or(|p| p.last_vp != Some(vp_key)) {
                        rec.set_viewport(vp);
                        if let Some(p) = active_pass.as_mut() {
                            p.last_vp = Some(vp_key);
                        }
                    }
                    if active_pass.as_ref().is_none_or(|p| p.last_sc != Some(sc_key)) {
                        rec.set_scissor(sc);
                        if let Some(p) = active_pass.as_mut() {
                            p.last_sc = Some(sc_key);
                        }
                    }
                    if active_pass.as_ref().is_none_or(|p| p.last_blend != Some(blend_key)) {
                        rec.set_blend_constants(blend);
                        if let Some(p) = active_pass.as_mut() {
                            p.last_blend = Some(blend_key);
                        }
                    }
                    if active_pass.as_ref().is_none_or(|p| p.last_stencil != Some(stencil_ref)) {
                        rec.set_stencil_reference(stencil_ref);
                        if let Some(p) = active_pass.as_mut() {
                            p.last_stencil = Some(stencil_ref);
                        }
                    }
                    if active_pass.as_ref().is_none_or(|p| p.last_db != Some(db_key)) {
                        rec.set_depth_bounds(db_clamped[0], db_clamped[1]);
                        if let Some(p) = active_pass.as_mut() {
                            p.last_db = Some(db_key);
                        }
                    }
                    rec.bind_graphics_pipeline(&pso);
                    if d.is_mesh {
                        if let Some(p) = active_pass.as_mut() {
                            p.last_topo = None;
                        }
                    } else {
                        let vk_topo = match topology_class {
                            1 => vk::PrimitiveTopology::POINT_LIST,
                            2 => match d.topology {
                                3 => vk::PrimitiveTopology::LINE_STRIP,
                                _ => vk::PrimitiveTopology::LINE_LIST,
                            },
                            _ => match d.topology {
                                5 => vk::PrimitiveTopology::TRIANGLE_STRIP,
                                _ => vk::PrimitiveTopology::TRIANGLE_LIST,
                            },
                        };
                        if active_pass.as_ref().is_none_or(|p| p.last_topo != Some(vk_topo)) {
                            rec.set_primitive_topology(vk_topo);
                            if let Some(p) = active_pass.as_mut() {
                                p.last_topo = Some(vk_topo);
                            }
                        }
                    }
                    let stages = pso.push_constant_stages;
                    let mut ud_pad = [0u32; 64];
                    let ud = fit_user_data(&pso, bdas.len(), user_data, &mut ud_pad);
                    if rec
                        .bind_descriptor_heaps(
                            vk::PipelineBindPoint::GRAPHICS,
                            pso.layout,
                            res_heap,
                            samp_heap,
                        )
                        .is_ok()
                        && (!pso.has_static_samplers()
                            || rec
                                .bind_embedded_samplers(
                                    vk::PipelineBindPoint::GRAPHICS,
                                    pso.layout,
                                    2,
                                )
                                .is_ok())
                        && rec
                            .push_victory_abi(pso.layout, stages, &bdas, ud)
                            .is_ok()
                    {
                        for &(slot, buf, off, stride) in &bound_vbs {
                            rec.bind_vertex_buffers_with_strides(slot, &[buf], &[off], &[stride]);
                        }
                        if let Some((buf, off, ty)) = bound_ib {
                            rec.bind_index_buffer(buf, off, ty);
                        }
                        match d.kind {
                            VkDrawKind::Instanced {
                                vertices,
                                instances,
                                first_vertex,
                                first_instance,
                            } => {
                                rec.draw(vertices, instances, first_vertex, first_instance);
                                st.vk_draws_ok.fetch_add(1, Ordering::Relaxed);
                                recorded_gpu_work = true;
                            }
                            VkDrawKind::Indexed {
                                indices,
                                instances,
                                first_index,
                                vertex_offset,
                                first_instance,
                            } => {
                                rec.draw_indexed(
                                    indices,
                                    instances,
                                    first_index,
                                    vertex_offset,
                                    first_instance,
                                );
                                st.vk_draws_ok.fetch_add(1, Ordering::Relaxed);
                                recorded_gpu_work = true;
                            }
                            VkDrawKind::Mesh { groups } => {
                                if rec.draw_mesh_tasks(groups[0], groups[1], groups[2]).is_ok() {
                                    st.vk_mesh_draws_ok.fetch_add(1, Ordering::Relaxed);
                                    recorded_gpu_work = true;
                                }
                            }
                            VkDrawKind::Indirect {
                                args_va,
                                stride,
                                max_count,
                                count_va,
                            } => {
                                let resolved = preclamped_indirect.get(&cmd_idx).copied().or_else(|| {
                                    let req = (stride as usize)
                                        .saturating_mul(max_count.max(1) as usize)
                                        .max(16);
                                    translate_buf_cached(args_va as usize, req)
                                        .map(|(ab, ao)| (ab, ao, stride))
                                });
                                if let Some((ab, ao, eff_stride)) = resolved {
                                    if let Some(cva) = count_va {
                                        if let Some((cb, co)) = translate_buf_cached(cva as usize, 4) {
                                            rec.draw_indirect_count(ab, ao, cb, co, max_count, eff_stride);
                                            st.vk_draws_ok.fetch_add(1, Ordering::Relaxed);
                                            recorded_gpu_work = true;
                                        }
                                    } else {
                                        rec.draw_indirect(ab, ao, max_count, eff_stride);
                                        st.vk_draws_ok.fetch_add(1, Ordering::Relaxed);
                                        recorded_gpu_work = true;
                                    }
                                }
                            }
                            VkDrawKind::IndexedIndirect {
                                args_va,
                                stride,
                                max_count,
                                count_va,
                            } => {
                                let resolved = preclamped_indirect.get(&cmd_idx).copied().or_else(|| {
                                    let req = (stride as usize)
                                        .saturating_mul(max_count.max(1) as usize)
                                        .max(20);
                                    translate_buf_cached(args_va as usize, req)
                                        .map(|(ab, ao)| (ab, ao, stride))
                                });
                                if let Some((ab, ao, eff_stride)) = resolved {
                                    if let Some(cva) = count_va {
                                        if let Some((cb, co)) = translate_buf_cached(cva as usize, 4) {
                                            rec.draw_indexed_indirect_count(ab, ao, cb, co, max_count, eff_stride);
                                            st.vk_draws_ok.fetch_add(1, Ordering::Relaxed);
                                            recorded_gpu_work = true;
                                        }
                                    } else {
                                        rec.draw_indexed_indirect(ab, ao, max_count, eff_stride);
                                        st.vk_draws_ok.fetch_add(1, Ordering::Relaxed);
                                        recorded_gpu_work = true;
                                    }
                                }
                            }
                            VkDrawKind::MeshIndirect {
                                args_va,
                                stride,
                                max_count,
                                count_va,
                            } => {
                                let resolved = preclamped_indirect.get(&cmd_idx).copied().or_else(|| {
                                    let req = (stride as usize)
                                        .saturating_mul(max_count.max(1) as usize)
                                        .max(12);
                                    translate_buf_cached(args_va as usize, req)
                                        .map(|(ab, ao)| (ab, ao, stride))
                                });
                                if let Some((ab, ao, eff_stride)) = resolved {
                                    let ok = if let Some(cva) = count_va {
                                        translate_buf_cached(cva as usize, 4).is_some_and(
                                            |(cb, co)| {
                                                rec.draw_mesh_tasks_indirect_count(
                                                    ab, ao, cb, co, max_count, eff_stride,
                                                )
                                                .is_ok()
                                            },
                                        )
                                    } else {
                                        rec.draw_mesh_tasks_indirect(ab, ao, max_count, eff_stride).is_ok()
                                    };
                                    if ok {
                                        st.vk_mesh_draws_ok.fetch_add(1, Ordering::Relaxed);
                                        recorded_gpu_work = true;
                                    }
                                }
                            }
                        }
                        if let (Some(bc), Some(id)) = (
                            breadcrumbs.as_deref_mut(),
                            active_pass.as_ref().and_then(|ap| ap.bc_id),
                        ) {
                            let (draw_desc, a_va, c_va) = match d.kind {
                                VkDrawKind::Instanced {
                                    vertices,
                                    instances,
                                    ..
                                } => (format!("Draw({vertices},{instances})"), 0, 0),
                                VkDrawKind::Indexed {
                                    indices,
                                    instances,
                                    ..
                                } => (format!("Indexed({indices},{instances})"), 0, 0),
                                VkDrawKind::Mesh { groups } => (format!("Mesh({groups:?})"), 0, 0),
                                VkDrawKind::Indirect {
                                    args_va,
                                    stride,
                                    max_count,
                                    count_va,
                                } => (
                                    format!("Indirect(max={max_count},st={stride})"),
                                    args_va,
                                    count_va.unwrap_or(0),
                                ),
                                VkDrawKind::IndexedIndirect {
                                    args_va,
                                    stride,
                                    max_count,
                                    count_va,
                                } => (
                                    format!("IndexedIndirect(max={max_count},st={stride})"),
                                    args_va,
                                    count_va.unwrap_or(0),
                                ),
                                VkDrawKind::MeshIndirect {
                                    args_va,
                                    stride,
                                    max_count,
                                    count_va,
                                } => (
                                    format!("MeshIndirect(max={max_count},st={stride})"),
                                    args_va,
                                    count_va.unwrap_or(0),
                                ),
                            };
                            bc.append_pass_draw(id, pso_key, &draw_desc, a_va, c_va);
                        }
                        if let Some(first_rt) = active_pass
                            .as_ref()
                            .and_then(|ap| ap.color_handles.first().map(|(tid, _)| *tid))
                        {
                            st.last_rendered_rt.store(first_rt, Ordering::Relaxed);
                        }
                        static DRAW_LOGGED: AtomicU64 = AtomicU64::new(0);
                        if DRAW_LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
                            let rts: Vec<String> = active_pass
                                .as_ref()
                                .map(|ap| {
                                    ap.color_handles
                                        .iter()
                                        .map(|(tid, th)| {
                                            format!("{tid:#x}({}x{:?})", th.tex.width, th.tex.format)
                                        })
                                        .collect()
                                })
                                .unwrap_or_default();
                            tracing::info!(
                                pso = %pso_key,
                                ?rts,
                                vp = ?d.viewport,
                                kind = ?d.kind,
                                uavs = uav_textures.len(),
                                "[victory-vulkan] draw sample"
                            );
                        }
                    }
                    if let Some(diag) = &st.diag {
                        let is_bake = diag_is_bake_pso(pso_key)
                            || (d.depth == 0
                                && !targets.is_empty()
                                && area_w >= 256
                                && area_w == area_h
                                && area_w <= 2048);
                        if is_bake {
                            let rts: Vec<String> = targets
                                .iter()
                                .take(color_fmts.len())
                                .enumerate()
                                .map(|(i, &(tid, sub))| format!("{tid:#x}(m{}l{}:{:?})", sub.0, sub.1, color_fmts[i]))
                                .collect();
                            diag.log_once(
                                format!("bake:{pso_key}:{area_w}x{area_h}:{}", rts.len()),
                                &format!(
                                    "BAKE_DRAW frame={frame_num} pso={pso_key} static_s={} area={area_w}x{area_h} vp={:?} sc={:?} kind={:?} rts={rts:?}",
                                    pso.has_static_samplers(), d.viewport, d.scissor, d.kind
                                ),
                            );
                            for &(tid, _) in targets.iter().take(color_fmts.len()) {
                                diag.note_bake_target(tid, format!("BakeDraw:{pso_key}"));
                            }
                        }
                        if diag.active_flag.load(Ordering::Relaxed)
                            && color_fmts.len() >= 3
                            && area_w == 1280
                            && area_h == 720
                        {
                            diag.log_once(
                                format!("gbuf_pso:{pso_key}"),
                                &format!("GBUF_PSO pso={pso_key} rts={} fmts={color_fmts:?} mesh={}", color_fmts.len(), d.is_mesh),
                            );
                        }
                    }
                    // If this draw wrote UAV textures, close the render pass immediately so UAV
                    // writes are visible and transition back to SHADER_READ_ONLY_OPTIMAL; otherwise
                    // keep `active_pass` open to coalesce consecutive draws sharing the same targets.
                    if has_draw_uavs || bc_per_draw {
                        queue_close_active_pass(
                            &mut rec,
                            layouts,
                            mem_bars,
                            img_bars,
                            &mut active_pass,
                            st,
                            profiler.as_deref_mut(),
                            breadcrumbs.as_deref_mut(),
                            diag_ctx.as_mut(),
                        );
                        if let (Some(diag), Some(dctx)) = (&st.diag, diag_ctx.as_mut()) {
                            for (tid, th) in &draw_uav_handles {
                                diag_queue_snap(
                                    st,
                                    diag,
                                    dctx,
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    format!("DRAW_UAV:{pso_key}"),
                                    *tid,
                                    th,
                                );
                            }
                        }
                        for (tid, th) in &draw_uav_handles {
                            if th.can_sample {
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    *tid,
                                    &th.tex,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                    st,
                                );
                            }
                        }
                    }
                }
                VkCmd::AmbientRadiance { rad_res } => {
                    queue_close_active_pass(
                        &mut rec,
                        layouts,
                        mem_bars,
                        img_bars,
                        &mut active_pass,
                        st,
                        profiler.as_deref_mut(),
                        breadcrumbs.as_deref_mut(),
                        diag_ctx.as_mut(),
                    );
                    let rad_alias = crate::resource::alias_of(rad_res as _);
                    let rad_id = rad_alias.as_ref().map_or(rad_res, |h| h.get() as usize);
                    if let Some(rad_th) = materialize_tex_cached(rad_id, false)
                        && rad_th.can_sample
                        && let Ok(mut guard) = st.ambient_filter.lock()
                    {
                        if guard.is_none() {
                            match IndirectLightFilter::new(st.backend.device.clone()) {
                                Ok(f) => *guard = Some(f),
                                Err(e) => {
                                    tracing::warn!(
                                        error = %format!("{e:#}"),
                                        "[victory-vulkan] IndirectLightFilter::new failed"
                                    );
                                }
                            }
                        }
                        if let Some(filter) = guard.as_mut() {
                            static LOG_RAD: std::sync::Once = std::sync::Once::new();
                            LOG_RAD.call_once(|| {
                                tracing::info!(
                                    rad_res = format_args!("{rad_res:#x}"),
                                    rad_id = format_args!("{rad_id:#x}"),
                                    fmt = ?rad_th.tex.format,
                                    w = rad_th.tex.width,
                                    h = rad_th.tex.height,
                                    "[victory-vulkan] AmbientRadiance first pass"
                                );
                            });
                            push_mem_barrier(
                                mem_bars,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_WRITE,
                                vk::PipelineStageFlags2::ALL_COMMANDS,
                                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                            );
                            *dirty_gpu_write = false;
                            *dirty_compute_sync = false;
                            queue_tex_transition(
                                &mut rec,
                                layouts,
                                mem_bars,
                                img_bars,
                                rad_id,
                                &rad_th.tex,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                st,
                            );
                            flush_barriers(&mut rec, mem_bars, img_bars, st);
                            static AMBIENT_ONCE: OnceLock<bool> = OnceLock::new();
                            let once = *AMBIENT_ONCE.get_or_init(|| {
                                std::env::var_os("VICTORY_AMBIENT_ONCE").is_some_and(|v| v == "1")
                            });
                            let asq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                            let bc_id = breadcrumbs.as_deref_mut().map(|bc| {
                                bc.begin(
                                    &mut rec,
                                    frame_num,
                                    "AmbientRadiance",
                                    format!("rad={rad_id:#x}"),
                                    format!("w={} h={}", rad_th.tex.width, rad_th.tex.height),
                                    0,
                                    0,
                                )
                            });
                            filter.record_radiance_cells(&mut rec, rad_th.tex.view, 0.04, 20.0, once);
                            *dirty_gpu_write = true;
                            if let (Some(bc), Some(id)) = (breadcrumbs.as_deref_mut(), bc_id) {
                                bc.end(&mut rec, id);
                            }
                            if let Some(p) = profiler.as_deref_mut() {
                                p.end_span(&mut rec, asq, "ambient", "AmbientRadiance");
                            }
                            if let (Some(diag), Some(_)) = (&st.diag, diag_ctx.as_ref()) {
                                let seq = diag.seq.fetch_add(1, Ordering::Relaxed);
                                diag.push_line(format!(
                                    "#{seq:04} AmbientRadiance rad={rad_id:#x} ema={:?}",
                                    filter.read_ema()
                                ));
                            }
                            st.vk_ambient_ok.fetch_add(1, Ordering::Relaxed);
                            recorded_gpu_work = true;
                        }
                    }
                }
                VkCmd::AmbientResolve {
                    light_res,
                    depth_res,
                    level,
                    most,
                    strength,
                    radius,
                } => {
                    queue_close_active_pass(
                        &mut rec,
                        layouts,
                        mem_bars,
                        img_bars,
                        &mut active_pass,
                        st,
                        profiler.as_deref_mut(),
                        breadcrumbs.as_deref_mut(),
                        diag_ctx.as_mut(),
                    );
                    let light_alias = crate::resource::alias_of(light_res as _);
                    let light_id = light_alias.as_ref().map_or(light_res, |h| h.get() as usize);
                    if let Some(light_th) = materialize_tex_cached(light_id, false)
                        && light_th.can_storage
                        && let Ok(mut guard) = st.ambient_filter.lock()
                    {
                        if guard.is_none() {
                            match IndirectLightFilter::new(st.backend.device.clone()) {
                                Ok(f) => *guard = Some(f),
                                Err(e) => {
                                    tracing::warn!(
                                        error = %format!("{e:#}"),
                                        "[victory-vulkan] IndirectLightFilter::new failed"
                                    );
                                }
                            }
                        }
                        if let Some(filter) = guard.as_mut() {
                            // Explicit UAV barrier: preceding `CS_ScreenProbes_TemporalResolve`
                            // leaves `light_id` in `GENERAL`, so `queue_tex_transition` alone
                            // would be a no-op and race on the GPU.
                            push_mem_barrier(
                                mem_bars,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_WRITE,
                                vk::PipelineStageFlags2::ALL_COMMANDS,
                                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                            );
                            *dirty_gpu_write = false;
                            *dirty_compute_sync = false;
                            queue_tex_transition(
                                &mut rec,
                                layouts,
                                mem_bars,
                                img_bars,
                                light_id,
                                &light_th.tex,
                                vk::ImageLayout::GENERAL,
                                st,
                            );
                            let depth_alias = if depth_res != 0 {
                                crate::resource::alias_of(depth_res as _)
                            } else {
                                None
                            };
                            let depth_id = depth_alias.as_ref().map_or(depth_res, |h| h.get() as usize);
                            let mut depth_fmt_log = vk::Format::UNDEFINED;
                            let mut depth_dim_log = (0u32, 0u32);
                            let depth_view = if depth_id != 0
                                && let Some(dth) = materialize_tex_cached(depth_id, false)
                                && dth.can_sample
                            {
                                depth_fmt_log = dth.tex.format;
                                depth_dim_log = (dth.tex.width, dth.tex.height);
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    depth_id,
                                    &dth.tex,
                                    if is_depth_format(dth.tex.format) {
                                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                    } else {
                                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                                    },
                                    st,
                                );
                                Some(dth.tex.view)
                            } else {
                                None
                            };
                            flush_barriers(&mut rec, mem_bars, img_bars, st);
                            let light_view = if light_th.tex.format == vk::Format::R32_UINT {
                                light_th.tex.view
                            } else {
                                let d = [42u32, 4, 0, 0, 0, 0, 0, 0, 0, 0];
                                light_th.view_for_uav(Some(&d))
                            };
                            static LOG_RES: std::sync::Once = std::sync::Once::new();
                            LOG_RES.call_once(|| {
                                tracing::info!(
                                    light_res = format_args!("{light_res:#x}"),
                                    light_id = format_args!("{light_id:#x}"),
                                    light_fmt = ?light_th.tex.format,
                                    w = light_th.tex.width,
                                    h = light_th.tex.height,
                                    alt_uav_view = (light_view != light_th.tex.view),
                                    depth_res = format_args!("{depth_res:#x}"),
                                    depth_id = format_args!("{depth_id:#x}"),
                                    depth_fmt = ?depth_fmt_log,
                                    depth_w = depth_dim_log.0,
                                    depth_h = depth_dim_log.1,
                                    has_depth = depth_view.is_some(),
                                    level,
                                    most,
                                    strength,
                                    radius,
                                    "[victory-vulkan] AmbientResolve first pass"
                                );
                            });
                            static AMBIENT_ONCE_RES: OnceLock<bool> = OnceLock::new();
                            let once = *AMBIENT_ONCE_RES.get_or_init(|| {
                                std::env::var_os("VICTORY_AMBIENT_ONCE").is_some_and(|v| v == "1")
                            });
                            filter.reset_ema_if_black(0.005);
                            let asq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                            let bc_id = breadcrumbs.as_deref_mut().map(|bc| {
                                bc.begin(
                                    &mut rec,
                                    frame_num,
                                    "AmbientResolve",
                                    format!("light={light_id:#x}"),
                                    format!("w={} h={}", light_th.tex.width, light_th.tex.height),
                                    0,
                                    0,
                                )
                            });
                            filter.record_resolve_diffuse_ex(
                                &mut rec,
                                light_view,
                                depth_view,
                                light_th.tex.width,
                                light_th.tex.height,
                                level,
                                most,
                                strength,
                                radius,
                                0.1,
                                0.45,
                                once,
                            );
                            *dirty_gpu_write = true;
                            if let (Some(bc), Some(id)) = (breadcrumbs.as_deref_mut(), bc_id) {
                                bc.end(&mut rec, id);
                            }
                            if let Some(p) = profiler.as_deref_mut() {
                                p.end_span(&mut rec, asq, "ambient", "AmbientResolve");
                            }
                            if let (Some(diag), Some(dctx)) = (&st.diag, diag_ctx.as_mut()) {
                                let seq = diag.seq.fetch_add(1, Ordering::Relaxed);
                                diag.push_line(format!(
                                    "#{seq:04} AmbientResolve light={light_id:#x}({}x{} {:?}) depth={depth_id:#x} ema={:?}",
                                    light_th.tex.width, light_th.tex.height, light_th.tex.format, filter.read_ema()
                                ));
                                diag_queue_snap(
                                    st,
                                    diag,
                                    dctx,
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    "AmbientResolve".to_owned(),
                                    light_id,
                                    &light_th,
                                );
                            }
                            if light_th.can_sample {
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    light_id,
                                    &light_th.tex,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                    st,
                                );
                                dirty_uav_reads.retain(|&(id, _)| id != light_id);
                            }
                            st.vk_ambient_ok.fetch_add(1, Ordering::Relaxed);
                            recorded_gpu_work = true;
                        }
                    }
                }
                VkCmd::AmbientAir { air_res, air_mult } => {
                    queue_close_active_pass(
                        &mut rec,
                        layouts,
                        mem_bars,
                        img_bars,
                        &mut active_pass,
                        st,
                        profiler.as_deref_mut(),
                        breadcrumbs.as_deref_mut(),
                        diag_ctx.as_mut(),
                    );
                    let air_alias = crate::resource::alias_of(air_res as _);
                    let air_id = air_alias.as_ref().map_or(air_res, |h| h.get() as usize);
                    if let Some(air_th) = materialize_tex_cached(air_id, false)
                        && air_th.can_storage
                        && air_th.tex.kind == TextureKind::Tex3D
                        && let Ok(mut guard) = st.ambient_filter.lock()
                    {
                        if guard.is_none() {
                            match IndirectLightFilter::new(st.backend.device.clone()) {
                                Ok(f) => *guard = Some(f),
                                Err(e) => {
                                    tracing::warn!(
                                        error = %format!("{e:#}"),
                                        "[victory-vulkan] IndirectLightFilter::new failed"
                                    );
                                }
                            }
                        }
                        if let Some(filter) = guard.as_mut() {
                            let trans_id = st.last_air_trans.load(Ordering::Relaxed);
                            let trans_th = (trans_id != 0 && trans_id != air_id)
                                .then(|| materialize_tex_cached(trans_id, false))
                                .flatten()
                                .filter(|t| {
                                    t.tex.kind == TextureKind::Tex3D
                                        && t.tex.format == vk::Format::A2B10G10R10_UNORM_PACK32
                                        && t.can_sample
                                        && t.tex.width == air_th.tex.width
                                        && t.tex.height == air_th.tex.height
                                        && t.tex.depth == air_th.tex.depth
                                });
                            static LOG_AIR: std::sync::Once = std::sync::Once::new();
                            LOG_AIR.call_once(|| {
                                tracing::info!(
                                    air_res = format_args!("{air_res:#x}"),
                                    air_id = format_args!("{air_id:#x}"),
                                    fmt = ?air_th.tex.format,
                                    w = air_th.tex.width,
                                    h = air_th.tex.height,
                                    d = air_th.tex.depth,
                                    trans_id = format_args!("{trans_id:#x}"),
                                    has_trans = trans_th.is_some(),
                                    air_mult,
                                    "[victory-vulkan] AmbientAir first pass"
                                );
                            });
                            // Explicit UAV barrier: preceding `CS_AccumulateLocalLightInscatteringVolume`
                            // leaves `air_id` in `GENERAL`, so `queue_tex_transition` alone would
                            // skip synchronization and allow the two compute dispatches to overlap!
                            push_mem_barrier(
                                mem_bars,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_WRITE,
                                vk::PipelineStageFlags2::ALL_COMMANDS,
                                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                            );
                            *dirty_gpu_write = false;
                            *dirty_compute_sync = false;
                            queue_tex_transition(
                                &mut rec,
                                layouts,
                                mem_bars,
                                img_bars,
                                air_id,
                                &air_th.tex,
                                vk::ImageLayout::GENERAL,
                                st,
                            );
                            let trans_view = if let Some(t) = &trans_th {
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    trans_id,
                                    &t.tex,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                    st,
                                );
                                dirty_uav_reads.retain(|&(id, _)| id != trans_id);
                                Some(t.tex.view)
                            } else {
                                None
                            };
                            flush_barriers(&mut rec, mem_bars, img_bars, st);
                            if let (Some(diag), Some(dctx)) = (&st.diag, diag_ctx.as_mut()) {
                                diag_queue_snap_forced(
                                    st,
                                    diag,
                                    dctx,
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    format!("AmbientAir_PRE(mult={air_mult})"),
                                    air_id,
                                    &air_th,
                                    true,
                                );
                            }
                            filter.reset_ema_if_black(0.005);
                            let asq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                            let bc_id = breadcrumbs.as_deref_mut().map(|bc| {
                                bc.begin(
                                    &mut rec,
                                    frame_num,
                                    "AmbientAir",
                                    format!("air={air_id:#x}"),
                                    format!(
                                        "w={} h={} d={}",
                                        air_th.tex.width, air_th.tex.height, air_th.tex.depth
                                    ),
                                    0,
                                    0,
                                )
                            });
                            filter.record_clamp_air_with_trans(
                                &mut rec,
                                air_th.tex.view,
                                trans_view,
                                air_th.tex.width,
                                air_th.tex.height,
                                air_th.tex.depth,
                                air_mult,
                            );
                            *dirty_gpu_write = true;
                            if let (Some(bc), Some(id)) = (breadcrumbs.as_deref_mut(), bc_id) {
                                bc.end(&mut rec, id);
                            }
                            if let Some(p) = profiler.as_deref_mut() {
                                p.end_span(&mut rec, asq, "ambient", "AmbientAir");
                            }
                            if let (Some(diag), Some(dctx)) = (&st.diag, diag_ctx.as_mut()) {
                                let seq = diag.seq.fetch_add(1, Ordering::Relaxed);
                                diag.push_line(format!(
                                    "#{seq:04} AmbientAir air={air_id:#x}({}x{}x{} {:?}) trans={trans_id:#x}({}) mult={air_mult} ema={:?}",
                                    air_th.tex.width, air_th.tex.height, air_th.tex.depth, air_th.tex.format, trans_view.is_some(), filter.read_ema()
                                ));
                                diag_queue_snap_forced(
                                    st,
                                    diag,
                                    dctx,
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    format!("AmbientAir_POST(mult={air_mult})"),
                                    air_id,
                                    &air_th,
                                    true,
                                );
                            }
                            if air_th.can_sample {
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    air_id,
                                    &air_th.tex,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                    st,
                                );
                                dirty_uav_reads.retain(|&(id, _)| id != air_id);
                            }
                            st.vk_ambient_ok.fetch_add(1, Ordering::Relaxed);
                            recorded_gpu_work = true;
                        }
                    }
                }
                VkCmd::AmbientSpecular {
                    refl_res,
                    depth_res,
                    level,
                    sky_keep,
                } => {
                    queue_close_active_pass(
                        &mut rec,
                        layouts,
                        mem_bars,
                        img_bars,
                        &mut active_pass,
                        st,
                        profiler.as_deref_mut(),
                        breadcrumbs.as_deref_mut(),
                        diag_ctx.as_mut(),
                    );
                    let refl_alias = crate::resource::alias_of(refl_res as _);
                    let refl_id = refl_alias.as_ref().map_or(refl_res, |h| h.get() as usize);
                    if let Some(refl_th) = materialize_tex_cached(refl_id, false)
                        && refl_th.can_storage
                        && let Ok(mut guard) = st.ambient_filter.lock()
                    {
                        if guard.is_none() {
                            match IndirectLightFilter::new(st.backend.device.clone()) {
                                Ok(f) => *guard = Some(f),
                                Err(e) => {
                                    tracing::warn!(
                                        error = %format!("{e:#}"),
                                        "[victory-vulkan] IndirectLightFilter::new failed"
                                    );
                                }
                            }
                        }
                        if let Some(filter) = guard.as_mut() {
                            push_mem_barrier(
                                mem_bars,
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_WRITE,
                                vk::PipelineStageFlags2::ALL_COMMANDS,
                                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                            );
                            *dirty_gpu_write = false;
                            *dirty_compute_sync = false;
                            queue_tex_transition(
                                &mut rec,
                                layouts,
                                mem_bars,
                                img_bars,
                                refl_id,
                                &refl_th.tex,
                                vk::ImageLayout::GENERAL,
                                st,
                            );
                            let depth_alias = if depth_res != 0 {
                                crate::resource::alias_of(depth_res as _)
                            } else {
                                None
                            };
                            let depth_id = depth_alias.as_ref().map_or(depth_res, |h| h.get() as usize);
                            let (depth_view, dw, dh) = if depth_id != 0
                                && let Some(dth) = materialize_tex_cached(depth_id, false)
                                && dth.can_sample
                            {
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    depth_id,
                                    &dth.tex,
                                    if is_depth_format(dth.tex.format) {
                                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                    } else {
                                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                                    },
                                    st,
                                );
                                (Some(dth.tex.view), dth.tex.width, dth.tex.height)
                            } else {
                                (None, 0, 0)
                            };
                            flush_barriers(&mut rec, mem_bars, img_bars, st);
                            static LOG_SPEC: std::sync::Once = std::sync::Once::new();
                            LOG_SPEC.call_once(|| {
                                tracing::info!(
                                    refl_res = format_args!("{refl_res:#x}"),
                                    refl_id = format_args!("{refl_id:#x}"),
                                    fmt = ?refl_th.tex.format,
                                    w = refl_th.tex.width,
                                    h = refl_th.tex.height,
                                    depth_res = format_args!("{depth_res:#x}"),
                                    depth_id = format_args!("{depth_id:#x}"),
                                    dw,
                                    dh,
                                    level,
                                    sky_keep,
                                    "[victory-vulkan] AmbientSpecular first pass"
                                );
                            });
                            filter.reset_ema_if_black(0.005);
                            let asq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                            let bc_id = breadcrumbs.as_deref_mut().map(|bc| {
                                bc.begin(
                                    &mut rec,
                                    frame_num,
                                    "AmbientSpecular",
                                    format!("refl={refl_id:#x}"),
                                    format!("w={} h={}", refl_th.tex.width, refl_th.tex.height),
                                    0,
                                    0,
                                )
                            });
                            filter.record_reflect_specular(
                                &mut rec,
                                refl_th.tex.view,
                                depth_view,
                                refl_th.tex.width,
                                refl_th.tex.height,
                                dw,
                                dh,
                                level,
                                sky_keep,
                                0.1,
                                0.45,
                            );
                            *dirty_gpu_write = true;
                            if let (Some(bc), Some(id)) = (breadcrumbs.as_deref_mut(), bc_id) {
                                bc.end(&mut rec, id);
                            }
                            if let Some(p) = profiler.as_deref_mut() {
                                p.end_span(&mut rec, asq, "ambient", "AmbientSpecular");
                            }
                            if let (Some(diag), Some(_)) = (&st.diag, diag_ctx.as_ref()) {
                                let seq = diag.seq.fetch_add(1, Ordering::Relaxed);
                                diag.push_line(format!(
                                    "#{seq:04} AmbientSpecular refl={refl_id:#x}({}x{} {:?}) depth={depth_id:#x} ema={:?}",
                                    refl_th.tex.width, refl_th.tex.height, refl_th.tex.format, filter.read_ema()
                                ));
                            }
                            if refl_th.can_sample {
                                queue_tex_transition(
                                    &mut rec,
                                    layouts,
                                    mem_bars,
                                    img_bars,
                                    refl_id,
                                    &refl_th.tex,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                    st,
                                );
                                dirty_uav_reads.retain(|&(id, _)| id != refl_id);
                            }
                            st.vk_ambient_ok.fetch_add(1, Ordering::Relaxed);
                            recorded_gpu_work = true;
                        }
                    }
                }
                VkCmd::RtBatch(batch) => {
                    flush_barriers(&mut rec, mem_bars, img_bars, st);
                    let rt_sq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                    crate::vk_rt::execute_rt_batch(
                        &mut rec,
                        &batch,
                        frame_num,
                        &mut rt_submit_tags,
                        &mut recorded_gpu_work,
                    );
                    if let Some(p) = profiler.as_deref_mut() {
                        p.end_span(
                            &mut rec,
                            rt_sq,
                            "rt",
                            format!("RtBatch(b={},t={})", batch.bottoms.len(), batch.tops.len()),
                        );
                    }
                    *dirty_gpu_write = true;
                    *dirty_compute_sync = false;
                }
                VkCmd::RtCopyAs {
                    src_as,
                    dst_as,
                    mode,
                } => {
                    flush_barriers(&mut rec, mem_bars, img_bars, st);
                    let rt_sq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                    crate::vk_rt::execute_rt_copy_as(
                        &mut rec,
                        &src_as,
                        &dst_as,
                        mode,
                        &mut recorded_gpu_work,
                    );
                    if let Some(p) = profiler.as_deref_mut() {
                        p.end_span(&mut rec, rt_sq, "rt", "RtCopyAs");
                    }
                    *dirty_gpu_write = true;
                    *dirty_compute_sync = false;
                }
                VkCmd::RtLeaves(cmd) => {
                    flush_barriers(&mut rec, mem_bars, img_bars, st);
                    let rt_sq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                    crate::vk_rt::execute_rt_leaves(
                        &mut rec,
                        &cmd,
                        &mut rt_submit_tags,
                        &mut recorded_gpu_work,
                    );
                    if let Some(p) = profiler.as_deref_mut() {
                        p.end_span(&mut rec, rt_sq, "rt", "RtLeaves");
                    }
                    *dirty_gpu_write = true;
                    *dirty_compute_sync = false;
                }
                VkCmd::RtSeal(cmd) => {
                    flush_barriers(&mut rec, mem_bars, img_bars, st);
                    let rt_sq = profiler.as_deref_mut().and_then(|p| p.begin_span(&mut rec));
                    crate::vk_rt::execute_rt_seal(
                        &mut rec,
                        &cmd,
                        &mut rt_submit_tags,
                        &mut recorded_gpu_work,
                    );
                    if let Some(p) = profiler.as_deref_mut() {
                        p.end_span(&mut rec, rt_sq, "rt", "RtSeal");
                    }
                    *dirty_gpu_write = true;
                    *dirty_compute_sync = false;
                }
                VkCmd::Barrier => {}
            }
            }
        }

        queue_close_active_pass(
            &mut rec,
            layouts,
            mem_bars,
            img_bars,
            &mut active_pass,
            st,
            profiler.as_deref_mut(),
            breadcrumbs.as_deref_mut(),
            diag_ctx.as_mut(),
        );
        flush_uav_reads(
            &mut rec,
            layouts,
            mem_bars,
            img_bars,
            &mut dirty_uav_reads,
            &[],
        );
        flush_dirty_transfers(mem_bars, &mut dirty_transfer_dsts, &mut dirty_transfer_srcs);
        if sync_wait {
            push_dirty_compute_barrier(mem_bars, dirty_gpu_write, dirty_compute_sync);
        }
        flush_barriers(&mut rec, mem_bars, img_bars, st);
        wait_sparse_init_idle(st);
        if st.slab_uploads_pending.load(Ordering::Acquire) {
            flush_slab_uploads(
                st,
                &mut rec,
                &mut batch_slab_staging,
                &mut recorded_gpu_work,
                profiler.as_deref_mut(),
            );
        }
        batch_tex_cache.clear();
        batch_bda_cache.clear();
        batch_buf_cache.clear();
        st.vk_rec_us
            .fetch_add(rec_t0.elapsed().as_micros() as u64, Ordering::Relaxed);

        if recorded_gpu_work {
            static ASYNC_READBACK: OnceLock<bool> = OnceLock::new();
            let async_rb = *ASYNC_READBACK.get_or_init(|| {
                std::env::var_os("VICTORY_VK_ASYNC_READBACK").is_none_or(|v| v != "0")
            }) && st.completions.is_some();
            let need_wait = sync_wait || (!pending_readbacks.is_empty() && !async_rb);
            let sub_t0 = Instant::now();
            wait_sparse_init_idle(st);
            let sparse_wait = st
                .sparse_pool
                .as_ref()
                .and_then(|p| p.flush_pending_binds().ok().flatten());
            let res = match (need_wait, sparse_wait) {
                (true, Some((sem, val))) => {
                    rec.submit_and_wait_timeout_waiting_timeline(20_000_000_000, sem, val)
                }
                (true, None) => rec.submit_and_wait_timeout(20_000_000_000),
                (false, Some((sem, val))) => rec.submit_waiting_timeline(sem, val),
                (false, None) => rec.submit(),
            };
            let sub_us = sub_t0.elapsed().as_micros() as u64;
            if need_wait {
                st.vk_wait_us.fetch_add(sub_us, Ordering::Relaxed);
                if !pending_readbacks.is_empty() {
                    st.vk_wait_readback_us.fetch_add(sub_us, Ordering::Relaxed);
                    st.vk_readback_waits.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                st.vk_submit_us.fetch_add(sub_us, Ordering::Relaxed);
            }
            match res {
                Ok(seq) => {
                    st.last_submit_seq.store(seq, Ordering::Release);
                    if !rt_submit_tags.is_empty() {
                        crate::vk_rt::on_batch_submitted(rt_submit_tags, seq);
                    }
                    if batch_had_tex_uploads {
                        st.last_tex_upload_seq.fetch_max(seq, Ordering::Release);
                    }
                    st.cmd_submits_ok.fetch_add(1, Ordering::Relaxed);
                    if need_wait {
                        rs.in_flight_upload_texs.retain(|(s, _)| *s > seq);
                        rs.in_flight_vb_overflow.retain(|(s, _)| *s > seq);
                        track_in_flight_slab_staging(st, seq, batch_slab_staging, seq);
                        track_in_flight_tex_staging(st, seq, batch_tex_staging, seq);
                        if let (Some(diag), Some(dctx)) = (&st.diag, diag_ctx.as_ref())
                            && !dctx.rb.mapped.is_null()
                        {
                            for s in &dctx.snaps {
                                if s.offset + s.bytes <= dctx.rb.capacity {
                                    let data = unsafe {
                                        std::slice::from_raw_parts(
                                            dctx.rb.mapped.add(s.offset),
                                            s.bytes,
                                        )
                                    };
                                    let stats = diag_analyze_buf(
                                        s.fmt,
                                        s.w,
                                        s.h.saturating_mul(s.d.max(1)),
                                        s.bpp,
                                        data,
                                    );
                                    let mut extra_png = String::new();
                                    if s.d == 1
                                        && ((s.fmt == vk::Format::R16G16B16A16_SFLOAT
                                            || s.fmt == vk::Format::R32_UINT)
                                            && s.w == 1280
                                            && s.h == 720
                                            || (s.w == 1920 && s.h == 1080))
                                        && let Some(tag) = diag.active_tag.lock().ok().and_then(|g| g.clone())
                                    {
                                        let kind_pfx = if s.fmt == vk::Format::R32_UINT {
                                            "gi"
                                        } else if s.w == 1920 {
                                            "pre"
                                        } else {
                                            "hdr"
                                        };
                                        let pname = format!("{tag}_{kind_pfx}_{:04}.png", s.seq);
                                        diag_save_tex_png(
                                            &diag.dir.join(&pname),
                                            s.fmt,
                                            s.w,
                                            s.h,
                                            s.bpp,
                                            data,
                                        );
                                        extra_png = format!(" png={pname}");
                                    }
                                    let dims = if s.d > 1 {
                                        format!("{}x{}x{}", s.w, s.h, s.d)
                                    } else {
                                        format!("{}x{}", s.w, s.h)
                                    };
                                    diag.push_line(format!(
                                        "#{:04} res={:#x} {dims} {:?} {} -> {}{}",
                                        s.seq, s.res_id, s.fmt, s.label, stats, extra_png
                                    ));
                                }
                            }
                        }
                    } else {
                        if !batch_upload_texs.is_empty() {
                            rs.in_flight_upload_texs
                                .extend(batch_upload_texs.into_iter().map(|t| (seq, t)));
                        }
                        if !batch_vb_overflow.is_empty() {
                            rs.in_flight_vb_overflow
                                .extend(batch_vb_overflow.into_iter().map(|c| (seq, c)));
                        }
                        if !batch_slab_staging.is_empty() {
                            let done = rs.ring.completed_value().unwrap_or(0);
                            track_in_flight_slab_staging(st, seq, batch_slab_staging, done);
                        }
                        if !batch_tex_staging.is_empty() {
                            let done = rs.ring.completed_value().unwrap_or(0);
                            track_in_flight_tex_staging(st, seq, batch_tex_staging, done);
                        }
                    }
                    if !pending_readbacks.is_empty() {
                        if need_wait {
                            for (src_res, rb, rb_off, dst_va, row_bytes, rows, dst_pitch) in
                                pending_readbacks
                            {
                                let need = row_bytes.saturating_mul(rows);
                                if rb_off + need <= rb.capacity() {
                                    // SAFETY: GPU copy into `rb.mapped() + rb_off` just completed;
                                    // `dst_va` is a validated title destination buffer from `list::read_back`.
                                    unsafe {
                                        let src_base = rb.mapped().add(rb_off);
                                        if let Some(diag) = &st.diag
                                            && diag.active_flag.load(Ordering::Relaxed)
                                            && rows <= 4
                                            && row_bytes <= 128
                                        {
                                            let slice = std::slice::from_raw_parts(src_base, need);
                                            let floats: Vec<f32> = slice
                                                .chunks_exact(4)
                                                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                                .collect();
                                            diag.push_line(format!(
                                                "READBACK res={src_res:#x} rows={rows} row_bytes={row_bytes} f32={floats:?}"
                                            ));
                                        }
                                        for r in 0..rows {
                                            std::ptr::copy_nonoverlapping(
                                                src_base.add(r * row_bytes),
                                                (dst_va + r * dst_pitch) as *mut u8,
                                                row_bytes,
                                            );
                                        }
                                    }
                                }
                            }
                        } else if let Some(hub) = &st.completions {
                            hub.enqueue_batch(pending_readbacks.into_iter().map(
                                |(_src_res, rb, rb_off, dst_va, row_bytes, rows, dst_pitch)| {
                                    PendingVkCompletion {
                                        seq,
                                        action: VkCompletionAction::ReadBack {
                                            rb,
                                            rb_off,
                                            dst_va,
                                            row_bytes,
                                            rows,
                                            dst_pitch,
                                        },
                                    }
                                },
                            ));
                        }
                    }
                }
                Err(e) => {
                    if let Some(bc) = breadcrumbs.as_deref_mut() {
                        bc.dump_on_hang(st, "CommandRecorder::submit");
                    }
                    static ERR: AtomicU64 = AtomicU64::new(0);
                    if ERR.fetch_add(1, Ordering::Relaxed) < 12 {
                        tracing::warn!(
                            error = %format!("{e:#}"),
                            batch_len,
                            n_draw,
                            n_mesh,
                            n_disp,
                            n_disp_ind,
                            n_copy,
                            n_ambient,
                            tail = ?tail_keys,
                            completed = ?rs.ring.completed_value(),
                            "[victory-vulkan] CommandRecorder::submit failed"
                        );
                    }
                    if let Some(dctx) = diag_ctx.take() {
                        destroy_staging_buffer(&st.backend.device, dctx.rb);
                    }
                    return (false, true);
                }
            }
        }
        if let Some(dctx) = diag_ctx.take() {
            destroy_staging_buffer(&st.backend.device, dctx.rb);
        }
        (true, recorded_gpu_work)
    }

    fn take_vk_snapshot_path(frame: u64) -> Option<std::path::PathBuf> {
        if let Some(path) = crate::screenshot::take() {
            return Some(path);
        }
        static SNAP_DIR: OnceLock<Option<std::path::PathBuf>> = OnceLock::new();
        let dir = SNAP_DIR
            .get_or_init(|| {
                std::env::var_os("VICTORY_VK_SNAPSHOT_DIR")
                    .filter(|v| !v.is_empty())
                    .map(std::path::PathBuf::from)
            })
            .as_ref()?;
        let trigger = dir.join("snap");
        let text = std::fs::read_to_string(&trigger).ok()?;
        let _ = std::fs::remove_file(&trigger);
        let raw_name = text.lines().next().map(str::trim).unwrap_or("");
        let file = std::path::Path::new(raw_name)
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|n| !n.is_empty());
        let name = file
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("frame-{frame}.png"));
        Some(dir.join(name))
    }

    fn destroy_staging_buffer(dev: &victory_vulkan::VulkanDevice, sb: StagingBuffer) {
        // SAFETY: caller owns `sb` exclusively and all GPU work referencing it has completed or been aborted before submit.
        unsafe {
            dev.device.unmap_memory(sb._memory);
            dev.device.destroy_buffer(sb.buffer, None);
            dev.device.free_memory(sb._memory, None);
        }
    }

    fn finish_swapchain_present_or_snapshot(
        rec: &mut victory_vulkan::CommandRecorder<'_>,
        image: vk::Image,
        sub: vk::ImageSubresourceRange,
        extent: vk::Extent2D,
        snap_buf: Option<&StagingBuffer>,
    ) {
        if let Some(sb) = snap_buf {
            rec.image_barrier(
                image,
                sub,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            );
            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(0)
                        .base_array_layer(0)
                        .layer_count(1),
                )
                .image_offset(vk::Offset3D::default())
                .image_extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                });
            rec.copy_image_to_buffer(
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                sb.buffer,
                &[region],
            );
            rec.memory_barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            );
            rec.image_barrier(
                image,
                sub,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                vk::AccessFlags2::NONE,
            );
        } else {
            rec.image_barrier(
                image,
                sub,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                vk::AccessFlags2::NONE,
            );
        }
    }

    fn spawn_save_swapchain_snapshot(
        path: std::path::PathBuf,
        frame: u64,
        w: u32,
        h: u32,
        is_bgra: bool,
        pixels: Vec<u8>,
    ) {
        std::thread::spawn(move || {
            let row_pixels = w as usize;
            let height = h as usize;
            let mut raw = Vec::with_capacity((row_pixels * 3 + 1) * height);
            for y in 0..height {
                raw.push(0);
                let row = &pixels[y * row_pixels * 4..][..row_pixels * 4];
                for p in row.chunks_exact(4) {
                    if is_bgra {
                        raw.extend([p[2], p[1], p[0]]);
                    } else {
                        raw.extend_from_slice(&p[..3]);
                    }
                }
            }
            let png = crate::screenshot::encode_png(w, h, &raw);
            let res = path
                .parent()
                .map_or(Ok(()), std::fs::create_dir_all)
                .and_then(|()| std::fs::write(&path, png));
            match res {
                Ok(()) => tracing::info!(
                    frame,
                    path = %path.display(),
                    width = w,
                    height = h,
                    "[victory-vulkan] swapchain snapshot saved"
                ),
                Err(e) => tracing::warn!(
                    frame,
                    path = %path.display(),
                    error = %e,
                    "[victory-vulkan] swapchain snapshot failed"
                ),
            }
        });
    }

    /// Native `VICTORY_BACKEND=vulkan` two-plane presentation: acquires the next image
    /// from `VulkanSwapchain::from_win32`, alpha-composites the optional overlay plane
    /// over the base scene plane via `PlaneCompositor` (bilinear resampling + NaN-safe
    /// premultiplied alpha), and presents directly via `vkQueuePresentKHR` (zero DXGI).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn present_native_frame(
        hwnd: *mut c_void,
        width: u32,
        height: u32,
        base_res_id: usize,
        overlay_res_id: usize,
        base_rect: [f32; 4],
        over_rect: [f32; 4],
        frame: u64,
    ) -> bool {
        let Some(st) = get() else {
            return false;
        };
        if mode() != Mode::Vulkan || hwnd.is_null() {
            return false;
        }
        let pres_t0 = Instant::now();
        let mut sc_guard = st.swapchain.lock().unwrap_or_else(|e| e.into_inner());
        if sc_guard.is_none() {
            // SAFETY: querying our own module's HINSTANCE.
            let hinstance = unsafe { GetModuleHandleW(None) }
                .map(|h| h.0 as isize)
                .unwrap_or(0);
            match unsafe {
                VulkanSwapchain::from_win32(
                    st.backend.device.clone(),
                    hinstance,
                    hwnd as isize,
                    width.max(64),
                    height.max(64),
                )
            } {
                Ok(sc) => {
                    st.hwnd_surface_ok.store(true, Ordering::Relaxed);
                    tracing::info!(
                        format = ?sc.format,
                        width = sc.extent.width,
                        height = sc.extent.height,
                        images = sc.images.len(),
                        "[victory-vulkan] native VulkanSwapchain::from_win32 live"
                    );
                    *sc_guard = Some(sc);
                }
                Err(e) => {
                    tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan] VulkanSwapchain::from_win32 failed");
                    return false;
                }
            }
        }
        let Some(sc) = sc_guard.as_mut() else {
            return false;
        };
        let Ok(acq) = sc.acquire_next() else {
            let _ = sc.recreate(width.max(64), height.max(64));
            return false;
        };

        let src_id = if base_res_id != 0 {
            let prev = st.last_present_base.swap(base_res_id, Ordering::Relaxed);
            if prev != 0 && prev != base_res_id {
                st.prev_present_base.store(prev, Ordering::Relaxed);
            }
            base_res_id
        } else {
            st.last_rendered_rt.load(Ordering::Relaxed)
        };
        let (base_tex, over_tex) = st
            .textures
            .read()
            .ok()
            .map(|t| {
                let b = t.get(&src_id).filter(|m| m.can_sample).map(|m| m.tex.clone());
                let o = (overlay_res_id != 0)
                    .then(|| {
                        t.get(&overlay_res_id)
                            .filter(|m| m.can_sample)
                            .map(|m| m.tex.clone())
                    })
                    .flatten();
                (b, o)
            })
            .unwrap_or((None, None));
        static PRESENT_LOGGED: AtomicU64 = AtomicU64::new(0);
        static PRESENT_LOGGED_3D: AtomicU64 = AtomicU64::new(0);
        let in_3d = st.buf_srv_writes_ok.load(Ordering::Relaxed) > 0;
        if PRESENT_LOGGED.fetch_add(1, Ordering::Relaxed) < 6
            || (in_3d && PRESENT_LOGGED_3D.fetch_add(1, Ordering::Relaxed) < 6)
        {
            tracing::info!(
                frame,
                in_3d,
                base_res_id = format_args!("{base_res_id:#x}"),
                overlay_res_id = format_args!("{overlay_res_id:#x}"),
                base_dims = ?base_tex.as_ref().map(|t| (t.width, t.height, t.format)),
                over_dims = ?over_tex.as_ref().map(|t| (t.width, t.height, t.format)),
                swap_extent = ?(acq.extent.width, acq.extent.height),
                "[victory-vulkan] present_native_frame planes"
            );
        }

        let mut comp_guard = st.compositor.lock().unwrap_or_else(|e| e.into_inner());
        let need_comp = comp_guard
            .as_ref()
            .is_none_or(|c| c.target_format() != sc.format);
        if need_comp {
            match PlaneCompositor::new(st.backend.device.clone(), sc.format) {
                Ok(c) => *comp_guard = Some(c),
                Err(e) => {
                    tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan] PlaneCompositor::new failed");
                }
            }
        }

        let Ok(mut ring_guard) = st.cmd_ring.lock() else {
            return false;
        };
        let Some(rs) = ring_guard.as_mut() else {
            return false;
        };
        let prof_done = rs.ring.completed_value().unwrap_or(0);
        let Ok(mut rec) = rs.ring.begin() else {
            return false;
        };
        let is_bgra = matches!(
            sc.format,
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
        );
        let mut snap = take_vk_snapshot_path(frame).and_then(|path| {
            let bytes = (acq.extent.width as usize)
                .checked_mul(acq.extent.height as usize)?
                .checked_mul(4)?;
            let sb = create_staging_buffer(
                &st.backend.device,
                bytes,
                vk::BufferUsageFlags::TRANSFER_DST,
            )?;
            Some((path, sb, bytes))
        });
        if let Some(p) = rs.profiler.as_mut() {
            p.maybe_reset(&mut rec, prof_done);
        }
        let mut pres_upload_texs: Vec<Arc<VulkanTexture>> = Vec::new();
        let mut pres_tex_staging: Vec<Arc<TexStagingChunk>> = Vec::new();
        let mut pres_had_tex_uploads = false;
        let mut pres_pending_uploads = drain_pending_tex_uploads(st);
        rs.mem_bars.clear();
        rs.img_bars.clear();
        if !rs.pending_promotes.is_empty() {
            st.tex_promotes_pending.store(false, Ordering::Release);
            let ok = record_pending_promotes(
                st,
                &mut rec,
                &mut rs.tex_layouts,
                &mut rs.mem_bars,
                &mut rs.img_bars,
                &mut rs.pending_promotes,
                &mut pres_upload_texs,
            );
            pres_had_tex_uploads |= ok;
        }
        if !pres_pending_uploads.is_empty() {
            let up_sq = rs.profiler.as_mut().and_then(|p| p.begin_span(&mut rec));
            let uploaded_any = record_pending_uploads(
                st,
                &mut rec,
                &mut rs.tex_layouts,
                &mut rs.mem_bars,
                &mut rs.img_bars,
                &mut pres_pending_uploads,
                &mut pres_upload_texs,
                &mut pres_tex_staging,
            );
            if uploaded_any && let Some(p) = rs.profiler.as_mut() {
                p.end_span(&mut rec, up_sq, "uploads", "present_uploads");
            }
            pres_had_tex_uploads |= uploaded_any;
        }
        push_dirty_compute_barrier(
            &mut rs.mem_bars,
            &mut rs.dirty_gpu_write,
            &mut rs.dirty_compute_sync,
        );
        let sc_sub = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);

        // Plan A Fase 3 (Pre-Intro Bug C): never sample an unwritten `UNDEFINED` plane
        // (e.g. `base_res_id` before the first 3D frame), which would bleed recycled VRAM
        // garbage under translucent overlay pixels; passing `None` renders solid black.
        let base_tex = base_tex.filter(|_| rs.tex_layouts.contains_key(&src_id));
        let over_tex = over_tex.filter(|_| rs.tex_layouts.contains_key(&overlay_res_id));
        if let Some(comp) = comp_guard.as_mut()
            && (base_tex.is_some() || over_tex.is_some())
        {
            if let Some(ref b) = base_tex {
                queue_tex_transition(
                    &mut rec,
                    &mut rs.tex_layouts,
                    &mut rs.mem_bars,
                    &mut rs.img_bars,
                    src_id,
                    b,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    st,
                );
            }
            if let Some(ref o) = over_tex {
                queue_tex_transition(
                    &mut rec,
                    &mut rs.tex_layouts,
                    &mut rs.mem_bars,
                    &mut rs.img_bars,
                    overlay_res_id,
                    o,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    st,
                );
            }
            push_img_barrier(
                &mut rec,
                &mut rs.mem_bars,
                &mut rs.img_bars,
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .image(acq.image)
                    .subresource_range(sc_sub),
                st,
            );
            flush_barriers(&mut rec, &mut rs.mem_bars, &mut rs.img_bars, st);
            let comp_sq = rs.profiler.as_mut().and_then(|p| p.begin_span(&mut rec));
            comp.compose(
                &mut rec,
                acq.view,
                acq.extent,
                base_tex.as_ref().map(|t| t.view),
                base_rect,
                over_tex.as_ref().map(|t| t.view),
                over_rect,
            );
            if let Some(p) = rs.profiler.as_mut() {
                p.end_span(&mut rec, comp_sq, "present", "compose");
            }
            finish_swapchain_present_or_snapshot(
                &mut rec,
                acq.image,
                sc_sub,
                acq.extent,
                snap.as_ref().map(|(_, sb, _)| sb),
            );
        } else {
            push_img_barrier(
                &mut rec,
                &mut rs.mem_bars,
                &mut rs.img_bars,
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .image(acq.image)
                    .subresource_range(sc_sub),
                st,
            );
            flush_barriers(&mut rec, &mut rs.mem_bars, &mut rs.img_bars, st);
            rec.begin_rendering(
                vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: acq.extent,
                },
                &[ColorAttachment::clear(acq.view, [0.05, 0.08, 0.14, 1.0])],
                None,
            );
            rec.end_rendering();
            finish_swapchain_present_or_snapshot(
                &mut rec,
                acq.image,
                sc_sub,
                acq.extent,
                snap.as_ref().map(|(_, sb, _)| sb),
            );
        }

        if let Ok(present_seq) = rec.submit_with_semaphores(
            Some((
                acq.image_available,
                vk::PipelineStageFlags2::TRANSFER
                    | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            )),
            Some((acq.render_finished, vk::PipelineStageFlags2::ALL_COMMANDS)),
        ) {
            st.last_submit_seq.store(present_seq, Ordering::Release);
            if pres_had_tex_uploads {
                st.last_tex_upload_seq.fetch_max(present_seq, Ordering::Release);
            }
            st.cmd_submits_ok.fetch_add(1, Ordering::Relaxed);
            if let Some(p) = rs.profiler.as_mut() {
                p.mark_submitted(present_seq, frame);
            }
            if !pres_tex_staging.is_empty() {
                let done = rs.ring.completed_value().unwrap_or(0);
                track_in_flight_tex_staging(st, present_seq, pres_tex_staging, done);
            }
            match sc.present(acq.image_index, acq.render_finished) {
                Ok(suboptimal) => {
                    st.vk_presents_ok.fetch_add(1, Ordering::Relaxed);
                    if suboptimal {
                        let _ = sc.recreate(width.max(64), height.max(64));
                    }
                    st.vk_present_us
                        .fetch_add(pres_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                    // Wait for either the current frame (single-frame mode in 3D) or the
                    // previous frame (`VICTORY_VK_PIPELINED=1` 2-frame overlap and 2D/UI)
                    // before recycling double-buffered per-frame rings (`vb_staging`,
                    // `indirect_scratch`, `cbv_ring`, and—strictly after `CompletionHub`
                    // drains—`readback`).
                    let single_frame = !is_pipelined();
                    if !pres_upload_texs.is_empty() {
                        rs.in_flight_upload_texs
                            .extend(pres_upload_texs.into_iter().map(|t| (present_seq, t)));
                    }
                    let wait_target = if single_frame && in_3d && !st.sync_every_batch {
                        present_seq
                    } else {
                        rs.prev_present_seq
                    };
                    rs.prev_present_seq = present_seq;
                    let mut waited_present_seq = false;
                    let mut wait_ok = wait_target == 0;
                    let mut drain_hub_target = 0u64;
                    if wait_target > 0 {
                        let wt0 = Instant::now();
                        let wait_res = rs.ring.wait_timeout(wait_target, 20_000_000_000);
                        let wait_us = wt0.elapsed().as_micros() as u64;
                        st.vk_wait_us.fetch_add(wait_us, Ordering::Relaxed);
                        st.vk_wait_present_us.fetch_add(wait_us, Ordering::Relaxed);
                        if let Err(e) = wait_res {
                            if let Some(bc) = rs.breadcrumbs.as_mut() {
                                bc.dump_on_hang(st, "present wait_timeout");
                            }
                            tracing::warn!(
                                frame,
                                present_seq,
                                wait_target,
                                wait_ms = wait_us / 1000,
                                error = %format!("{e:#}"),
                                "[victory-vulkan] present wait_timeout failed"
                            );
                        } else {
                            wait_ok = true;
                            waited_present_seq = wait_target == present_seq;
                            drain_hub_target = wait_target;
                            if wait_us > 2_000_000 {
                                tracing::warn!(
                                    frame,
                                    present_seq,
                                    wait_target,
                                    wait_ms = wait_us / 1000,
                                    "[victory-vulkan] slow present GPU wait"
                                );
                            }
                        }
                    }
                    let done_seq = rs.ring.completed_value().unwrap_or(0).max(drain_hub_target);
                    if done_seq > 0 {
                        st.last_completed_seq.fetch_max(done_seq, Ordering::Release);
                        waited_present_seq |= done_seq >= present_seq;
                        rs.in_flight_upload_texs.retain(|(s, _)| *s > done_seq);
                        rs.in_flight_vb_overflow.retain(|(s, _)| *s > done_seq);
                        recycle_slab_staging(st, done_seq);
                        recycle_tex_staging(st, done_seq);
                        if let Ok(mut retire) = st.retire_texs.try_lock()
                            && !retire.is_empty()
                        {
                            retire.retain(|(seq, _)| *seq > done_seq);
                        }
                        if let Ok(mut retire_dt) = st.retire_depth_twins.try_lock()
                            && !retire_dt.is_empty()
                        {
                            retire_dt.retain(|(seq, _)| *seq > done_seq);
                        }
                        if let Ok(mut retire_reg) = st.retire_regions.try_lock()
                            && !retire_reg.is_empty()
                        {
                            retire_reg.retain(|(seq, _)| *seq > done_seq);
                        }
                        if let Ok(mut retire_pso) = st.retire_psos.try_lock()
                            && !retire_pso.is_empty()
                        {
                            retire_pso.retain(|(seq, _)| *seq > done_seq);
                        }
                    }
                    if let Some(p) = rs.profiler.as_mut() {
                        let now_ms = crate::host::now_ms();
                        if p.profile_seq > 0 {
                            p.flush_report(done_seq, now_ms);
                        } else if !p.active {
                            p.arm_if_due(in_3d, now_ms);
                        }
                    }
                    let flip_rb_after_drain = wait_ok;
                    if wait_ok {
                        rs.vb_half ^= 1;
                        rs.vb_overflow_active = None;
                        if let Some(vb) = rs.vb_staging.as_ref() {
                            rs.vb_cursor = (rs.vb_half & 1) * (vb.capacity / 2);
                        } else {
                            rs.vb_cursor = 0;
                        }
                        rs.indirect_half ^= 1;
                        if let Some(ind) = rs.indirect_scratch.as_ref() {
                            rs.indirect_cursor = (rs.indirect_half & 1) * (ind.capacity / 2);
                        } else {
                            rs.indirect_cursor = 0;
                        }
                        let next_cbv_half = (st.cbv_half.load(Ordering::Relaxed) ^ 1) & 1;
                        st.cbv_cursors[next_cbv_half].store(0, Ordering::Release);
                        st.cbv_half.store(next_cbv_half, Ordering::Release);
                    }
                    crate::vk_rt::on_frame_advance(frame, done_seq, present_seq, wait_ok);
                    if let Some((path, sb, bytes)) = snap.take() {
                        if !waited_present_seq {
                            waited_present_seq = rs.ring.wait_timeout(present_seq, 20_000_000_000).is_ok();
                        }
                        if waited_present_seq && !sb.mapped.is_null() {
                            // SAFETY: `present_seq` completed and `sb.mapped` covers `bytes` host-coherent bytes.
                            let pixels = unsafe { std::slice::from_raw_parts(sb.mapped, bytes) }.to_vec();
                            spawn_save_swapchain_snapshot(
                                path,
                                frame,
                                acq.extent.width,
                                acq.extent.height,
                                is_bgra,
                                pixels,
                            );
                        }
                        destroy_staging_buffer(&st.backend.device, sb);
                    }
                    if let Some(diag) = &st.diag {
                        if diag.active_flag.load(Ordering::Relaxed) {
                            if !waited_present_seq {
                                let _ = rs.ring.wait_timeout(present_seq, 20_000_000_000);
                            }
                            let tag = diag
                                .active_tag
                                .lock()
                                .ok()
                                .and_then(|mut g| g.take())
                                .unwrap_or_else(|| format!("f{frame}"));
                            diag.active_flag.store(false, Ordering::Release);
                            diag_dump_end_of_frame(st, rs, diag, &tag, frame);
                        } else {
                            let trig = diag.dir.join("diag");
                            if let Ok(text) = std::fs::read_to_string(&trig) {
                                let _ = std::fs::remove_file(&trig);
                                let tag = text
                                    .lines()
                                    .next()
                                    .map(str::trim)
                                    .filter(|s| !s.is_empty())
                                    .unwrap_or("diag")
                                    .to_owned();
                                if let Ok(mut g) = diag.pass_log.lock() {
                                    g.clear();
                                }
                                if let Ok(mut g) = diag.frame_targets.lock() {
                                    g.clear();
                                }
                                diag.seq.store(0, Ordering::Relaxed);
                                if let Ok(mut g) = diag.active_tag.lock() {
                                    *g = Some(tag.clone());
                                }
                                diag.active_flag.store(true, Ordering::Release);
                                tracing::info!(tag, frame, "[vk-diag] armed for next full frame");
                            }
                        }
                    }
                    drop(ring_guard);
                    drop(comp_guard);
                    drop(sc_guard);
                    if drain_hub_target > 0
                        && let Some(hub) = &st.completions
                    {
                        let ht0 = Instant::now();
                        hub.drain_up_to(drain_hub_target);
                        let hus = ht0.elapsed().as_micros() as u64;
                        st.vk_wait_us.fetch_add(hus, Ordering::Relaxed);
                        st.vk_hub_drain_us.fetch_add(hus, Ordering::Relaxed);
                    }
                    // Flip `rs.readback` half strictly AFTER `hub.drain_up_to(drain_hub_target)`
                    // confirms `vk-complete` has finished reading all async readbacks from the
                    // completed half so Frame N+1 can never overwrite unread readback bytes.
                    if flip_rb_after_drain
                        && let Ok(mut rg) = st.cmd_ring.lock()
                        && let Some(rs) = rg.as_mut()
                    {
                        rs.rb_half ^= 1;
                        if let Some(rb) = rs.readback.as_ref() {
                            rs.rb_cursor = (rs.rb_half & 1) * (rb.capacity / 2);
                        } else {
                            rs.rb_cursor = 0;
                        }
                    }
                    on_frame_presented(frame);
                    return true;
                }
                Err(_) => {
                    let _ = rs.ring.wait_timeout(present_seq, 20_000_000_000);
                    rs.prev_present_seq = 0;
                    if let Some((_, sb, _)) = snap.take() {
                        destroy_staging_buffer(&st.backend.device, sb);
                    }
                    let _ = sc.recreate(width.max(64), height.max(64));
                }
            }
        } else if let Some((_, sb, _)) = snap.take() {
            destroy_staging_buffer(&st.backend.device, sb);
        }
        false
    }

    /// Periodic live telemetry report (every 10 s while frames are presenting)
    /// and `VkPipelineCache` flush (every 30 s).
    pub(crate) fn on_frame_presented(frame: u64) {
        let Some(st) = get() else {
            return;
        };
        let now = crate::host::now_ms();

        // Non-blocking nudge to the background cache-saver thread (never stalls `pres`).
        let dirty_now = st.pso_cache_dirty.load(Ordering::Relaxed);
        let last_save = st.last_cache_save_ms.load(Ordering::Relaxed);
        if dirty_now > st.last_saved_pso_count.load(Ordering::Relaxed)
            && now >= last_save.saturating_add(10_000)
        {
            notify_pipeline_cache_save(false);
        }

        let last = st.last_report_ms.load(Ordering::Relaxed);
        if now < last + 10_000
            || st
                .last_report_ms
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        let s_ok = st.shaders_ok.load(Ordering::Relaxed);
        let s_err = st.shaders_err.load(Ordering::Relaxed);
        let m_ok = st.modules_ok.load(Ordering::Relaxed);
        let m_err = st.modules_err.load(Ordering::Relaxed);
        let hits = st.cache_hits.load(Ordering::Relaxed);
        let p_cs_ok = st.pso_compute_ok.load(Ordering::Relaxed);
        let p_cs_err = st.pso_compute_err.load(Ordering::Relaxed);
        let p_cs_queued = st.pso_compute_queued.load(Ordering::Relaxed).max(p_cs_ok + p_cs_err);
        let p_slow_pend = st.pso_slow_pending.load(Ordering::Relaxed);
        let p_ms_ok = st.pso_mesh_ok.load(Ordering::Relaxed);
        let p_ms_err = st.pso_mesh_err.load(Ordering::Relaxed);
        let p_vs_ok = st.pso_graphics_ok.load(Ordering::Relaxed);
        let p_vs_err = st.pso_graphics_err.load(Ordering::Relaxed);
        let p_cached = st.pipelines.read().map_or(0, |r| r.len());
        let p_total = p_cs_ok + p_ms_ok + p_vs_ok;
        let avg_pso_ms = if p_total > 0 {
            (st.pso_build_us.load(Ordering::Relaxed) as f64) / (p_total as f64 * 1000.0)
        } else {
            0.0
        };
        let r_ok = st.mem_regions_ok.load(Ordering::Relaxed);
        let r_err = st.mem_regions_err.load(Ordering::Relaxed);
        let live_mb = st.mem_bytes_live.load(Ordering::Relaxed) >> 20;
        let avg_import_ms = if r_ok > 0 {
            (st.mem_import_us.load(Ordering::Relaxed) as f64) / (r_ok as f64 * 1000.0)
        } else {
            0.0
        };
        let tex_ok = st.tex_created_ok.load(Ordering::Relaxed);
        let tex_err = st.tex_created_err.load(Ordering::Relaxed);
        let tex_cap_drops = st.tex_cap_drops.load(Ordering::Relaxed);
        let tex_evictions = st.tex_evictions.load(Ordering::Relaxed);
        let tex_mip_refreshes = st.tex_mip_refreshes.load(Ordering::Relaxed);
        let tex_live = st.textures.read().map_or(0, |t| t.len());
        let tex_mb = st.tex_bytes_live.load(Ordering::Relaxed) >> 20;
        let non_rt_mb = st.non_rt_tex_bytes_live.load(Ordering::Relaxed) >> 20;
        let cbv_ok = st.cbv_writes_ok.load(Ordering::Relaxed);
        let samp_ok = st.sampler_writes_ok.load(Ordering::Relaxed);
        let tex_srv = st.tex_srv_writes_ok.load(Ordering::Relaxed);
        let tex_uav = st.tex_uav_writes_ok.load(Ordering::Relaxed);
        let buf_srv = st.buf_srv_writes_ok.load(Ordering::Relaxed);
        let buf_uav = st.buf_uav_writes_ok.load(Ordering::Relaxed);
        let cmd_submits = st.cmd_submits_ok.load(Ordering::Relaxed);
        let cmds_rec = st.vk_cmds_recorded.load(Ordering::Relaxed);
        let vk_clears = st.vk_clears_ok.load(Ordering::Relaxed);
        let vk_copies = st.vk_copies_ok.load(Ordering::Relaxed);
        let vk_draws = st.vk_draws_ok.load(Ordering::Relaxed);
        let vk_mesh = st.vk_mesh_draws_ok.load(Ordering::Relaxed);
        let vk_disp_ready = st.vk_dispatches_ready.load(Ordering::Relaxed);
        let vk_disp_exec = st.vk_dispatches_exec.load(Ordering::Relaxed);
        let vk_presents = st.vk_presents_ok.load(Ordering::Relaxed);
        let tex_uploads = st.tex_uploads_ok.load(Ordering::Relaxed);
        let skip_draw_pso = st.skip_draw_pso.load(Ordering::Relaxed);
        let skip_draw_rt = st.skip_draw_rt.load(Ordering::Relaxed);
        let skip_draw_bda = st.skip_draw_bda.load(Ordering::Relaxed);
        let skip_draw_vb = st.skip_draw_vb.load(Ordering::Relaxed);
        let prev_frame = st.last_report_frame.swap(frame, Ordering::Relaxed);
        let dt_ms = now.saturating_sub(last).max(1);
        let fps = if last > 0 && frame > prev_frame {
            ((frame - prev_frame) as f64) * 1000.0 / (dt_ms as f64)
        } else {
            0.0
        };
        let pass_merges = st.vk_pass_merges.load(Ordering::Relaxed);
        let vk_ambient = st.vk_ambient_ok.load(Ordering::Relaxed);
        let ema = st
            .ambient_filter
            .try_lock()
            .ok()
            .and_then(|g| g.as_ref().map(|f| f.read_ema()))
            .unwrap_or([0.0; 4]);
        let rec_ms = st.vk_rec_us.swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let sub_ms = st.vk_submit_us.swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let up_ms = st.vk_upload_us.swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let up_flushes = st.vk_upload_flushes.swap(0, Ordering::Relaxed);
        let pres_ms = st.vk_present_us.swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let wait_ms = st.vk_wait_us.swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let wait_pres_ms = st.vk_wait_present_us.swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let wait_rb_ms = st.vk_wait_readback_us.swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let wait_up_ms = st.vk_wait_upload_us.swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let wait_comp_ms = st.vk_wait_comp_us.swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let wait_comp_calls = st.vk_wait_comp_calls.swap(0, Ordering::Relaxed);
        let comp_by: [u64; 5] =
            std::array::from_fn(|i| VK_WAIT_COMP_BY[i].swap(0, Ordering::Relaxed));
        let hub_drain_ms = st.vk_hub_drain_us.swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let bar_emit = st.vk_barriers_emitted.swap(0, Ordering::Relaxed);
        let bar_save = st.vk_barriers_saved.swap(0, Ordering::Relaxed);
        let img_bar = st.vk_img_barriers_emitted.swap(0, Ordering::Relaxed);
        let bar_calls = st.vk_barrier_calls.swap(0, Ordering::Relaxed);
        let slab_mb = st.mapped_shadow_bytes.load(Ordering::Relaxed) >> 20;
        let vram_slab_mb = st.vram_shadow_bytes.load(Ordering::Relaxed) >> 20;
        let uav_v = st.uav_loc_vram.swap(0, Ordering::Relaxed);
        let uav_h = st.uav_loc_host.swap(0, Ordering::Relaxed);
        let uav_r = st.uav_loc_reg.swap(0, Ordering::Relaxed);
        let slab_ch = st.mapped_slabs.read().map_or(0, |s| s.len());
        let preimp_ms = st.vk_preimport_us.swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let prep_ms = st.vk_submit_prep_us.swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let ws_ms = st.vk_watch_sync_us.swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let ws_reg = st.vk_wsync_regions.swap(0, Ordering::Relaxed);
        let ws_nw = st.vk_wsync_need_watch.swap(0, Ordering::Relaxed);
        let ws_unw = st.vk_wsync_unwatched.swap(0, Ordering::Relaxed);
        let ws_pg = st.vk_wsync_pages.swap(0, Ordering::Relaxed);
        let ws_cp_ms = st.vk_wsync_copy_us.swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let ws_sw_ms = st.vk_wsync_stage_wait_us.swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let rb_waits = st.vk_readback_waits.swap(0, Ordering::Relaxed);
        let (rb_async, vk_fences) = st.completions.as_ref().map_or((0, 0), |h| {
            (
                h.async_rb_count.swap(0, Ordering::Relaxed),
                h.async_fence_count.swap(0, Ordering::Relaxed),
            )
        });
        let f_win = frame.saturating_sub(prev_frame).max(1) as f64;
        let tot_f = if last > 0 && frame > prev_frame {
            dt_ms as f64 / f_win
        } else {
            0.0
        };
        let rec_f = rec_ms / f_win;
        let sub_f = sub_ms / f_win;
        let up_f = up_ms / f_win;
        let pres_f = pres_ms / f_win;
        let wait_f = wait_ms / f_win;
        let wait_pres_f = wait_pres_ms / f_win;
        let wait_rb_f = wait_rb_ms / f_win;
        let wait_up_f = wait_up_ms / f_win;
        let wait_comp_f = wait_comp_ms / f_win;
        let hub_drain_f = hub_drain_ms / f_win;
        let prep_f = prep_ms / f_win;
        let preimp_f = preimp_ms / f_win;
        let ws_f = ws_ms / f_win;
        let ws_cp_f = ws_cp_ms / f_win;
        let ws_sw_f = ws_sw_ms / f_win;
        let ws_b = crate::watch::take_vk_batch_stats();
        let pr_b: [u64; 5] = std::array::from_fn(|i| VK_PREP_SPLIT[i].swap(0, Ordering::Relaxed));
        let pi_b: [u64; 6] = std::array::from_fn(|i| VK_PREIMP_SPLIT[i].swap(0, Ordering::Relaxed));
        let other_f = (tot_f - rec_f - sub_f - up_f - pres_f - wait_f).max(0.0);
        let skip_disp_pso = st.skip_disp_pso.load(Ordering::Relaxed);
        let skip_disp_bda = st.skip_disp_bda.load(Ordering::Relaxed);
        let rt_t = crate::vk_rt::telemetry_snapshot();
        let vram = st.backend.device.vram.stats();
        let hwnd_surface = st.hwnd_surface_ok.load(Ordering::Relaxed);
        let unique_samplers = st.sampler_cache.lock().map_or(0, |c| c.len());
        let (code_tables, code_table_kb) = st
            .code_table_pool
            .try_lock()
            .map_or((0, 0), |p| (p.by.len(), p.total_bytes >> 10));
        tracing::info!(
            frame,
            fps = format_args!("{fps:.1}"),
            mode = ?mode(),
            shaders_ok = s_ok,
            shaders_err = s_err,
            vk_modules_ok = m_ok,
            vk_modules_err = m_err,
            spv_cache_hits = hits,
            pso_cs = %format!("{p_cs_ok}/{p_cs_queued}"),
            pso_slow_pend = p_slow_pend,
            pso_ms = %format!("{p_ms_ok}/{}", p_ms_ok + p_ms_err),
            pso_vs = %format!("{p_vs_ok}/{}", p_vs_ok + p_vs_err),
            pso_cached = p_cached,
            avg_pso_ms = format_args!("{avg_pso_ms:.2}"),
            host_regions_ok = r_ok,
            host_regions_err = r_err,
            host_live_mb = live_mb,
            avg_import_ms = format_args!("{avg_import_ms:.2}"),
            tex_ok,
            tex_err,
            tex_cap_drops,
            tex_evictions,
            tex_mip_refreshes,
            tex_live,
            tex_mb,
            non_rt_mb,
            vram_blocks = vram.block_count,
            vram_res_mb = vram.total_block_bytes >> 20,
            vram_used_mb = vram.used_bytes >> 20,
            tex_uploads,
            cbv_writes = cbv_ok,
            sampler_writes = samp_ok,
            unique_samplers,
            code_tables,
            code_table_kb,
            tex_srv,
            tex_uav,
            buf_srv,
            buf_uav,
            cmds_rec,
            cmd_submits,
            vk_clears,
            vk_copies,
            vk_draws,
            vk_mesh,
            pass_merges,
            vk_ambient,
            ema = %format!("{:.3},{:.3},{:.3},{:.0}", ema[0], ema[1], ema[2], ema[3]),
            vk_disp_ready,
            vk_disp_exec,
            vk_presents,
            rec_ms = format_args!("{rec_ms:.1}"),
            wait_ms = format_args!("{wait_ms:.1}"),
            ms_f = %format!("tot={tot_f:.1},rec={rec_f:.1},sub={sub_f:.1},up={up_f:.1},pres={pres_f:.1},wait={wait_f:.1},other={other_f:.1}"),
            wait_split = %format!("pres={wait_pres_f:.1},rb={wait_rb_f:.1}({rb_waits}),up={wait_up_f:.1},comp={wait_comp_f:.1}({wait_comp_calls}:lm={}/f={}/t={}/b={}/o={}),hub={hub_drain_f:.1}", comp_by[1], comp_by[2], comp_by[3], comp_by[4], comp_by[0]),
            rb_async,
            vk_fences,
            cpu_split = %format!("prep={prep_f:.1},preimp={preimp_f:.1},wsync={ws_f:.1}"),
            preimp_brk = %format!("ws={:.1},ext={:.1},flt={:.1},rt={:.1},tex={:.1},err={:.1}", pi_b[0] as f64 / 1000.0 / f_win, pi_b[1] as f64 / 1000.0 / f_win, pi_b[2] as f64 / 1000.0 / f_win, pi_b[3] as f64 / 1000.0 / f_win, pi_b[4] as f64 / 1000.0 / f_win, pi_b[5] as f64 / 1000.0 / f_win),
            wsync_st = %format!("reg={ws_reg},nw={ws_nw},unw={ws_unw},pg={ws_pg},cp={ws_cp_f:.1},sw={ws_sw_f:.1}"),
            ws_brk = %format!("g={:.1},k={:.1},p={:.1},nwg={},nwk={},rst={},run={},uns={}", ws_b[0] as f64 / 1000.0 / f_win, ws_b[1] as f64 / 1000.0 / f_win, ws_b[2] as f64 / 1000.0 / f_win, ws_b[3], ws_b[4], ws_b[5], ws_b[6], ws_b[7]),
            prep_brk = %format!("cp={:.1},up={:.1},tx={:.1},hs={:.1},mw={:.1}", pr_b[0] as f64 / 1000.0 / f_win, pr_b[1] as f64 / 1000.0 / f_win, pr_b[2] as f64 / 1000.0 / f_win, pr_b[3] as f64 / 1000.0 / f_win, pr_b[4] as f64 / 1000.0 / f_win),
            up_flushes,
            vk_bar = %format!("emit={bar_emit},save={bar_save}"),
            img_bar,
            bar_calls,
            slab_mb,
            vram_slab_mb,
            slab_ch,
            sparse = %st.sparse_pool.as_ref().map_or_else(
                || "off".to_owned(),
                |p| {
                    let s = p.stats();
                    format!(
                        "{}M/{}M(v={},h={},b={})",
                        s.vram_bound_bytes >> 20,
                        s.host_bound_bytes >> 20,
                        s.vram_tiles,
                        s.host_tiles,
                        s.bind_submits
                    )
                },
            ),
            uav_loc = %format!("{uav_v}/{uav_h}/{uav_r}"),
            skip_draw = %format!("pso={skip_draw_pso},rt={skip_draw_rt},bda={skip_draw_bda},vb={skip_draw_vb}"),
            skip_disp = %format!("pso={skip_disp_pso},bda={skip_disp_bda}"),
            rt_mode = if rt_t.active { rt_t.mode } else { "off" },
            rt_blas = rt_t.blas_live,
            rt_tlas = rt_t.tlas_tied,
            rt_compacted = rt_t.compacted,
            rt_saved_mb = rt_t.saved_mb,
            rt_pool_mb = rt_t.pool_mb,
            rt_builds = %format!("b={},t={},h={}", rt_t.blas_builds, rt_t.tlas_builds, rt_t.helper_dispatches),
            rt_unread = rt_t.leaves_unread,
            rt_veto = rt_t.records_veto,
            hwnd_surface,
            "[victory-vulkan] live telemetry"
        );
    }
}

#[cfg(not(feature = "vulkan"))]
mod imp {
    use std::ffi::c_void;
    use victory_shader::emit::HostShader;

    use crate::descriptor::View;
    use crate::pipeline::host::GraphicsState;

    #[derive(Clone, Copy, Debug)]
    pub(crate) enum VkDrawKind {
        Instanced {
            vertices: u32,
            instances: u32,
            first_vertex: u32,
            first_instance: u32,
        },
        Indexed {
            indices: u32,
            instances: u32,
            first_index: u32,
            vertex_offset: i32,
            first_instance: u32,
        },
        Mesh {
            groups: [u32; 3],
        },
        Indirect {
            args_va: u64,
            stride: u32,
            max_count: u32,
            count_va: Option<u64>,
        },
        IndexedIndirect {
            args_va: u64,
            stride: u32,
            max_count: u32,
            count_va: Option<u64>,
        },
        MeshIndirect {
            args_va: u64,
            stride: u32,
            max_count: u32,
            count_va: Option<u64>,
        },
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) enum VkRootSource {
        GuestVa(u64),
        GuestUav(u64),
        StridesTable,
        ViewAddressesTable,
        MemoryDirectory,
        RtTable,
        RtCounts,
        MemoryFaults,
        CodeTable(u64),
        ScratchNull,
    }

    pub(crate) struct VkDrawRecord<'a> {
        pub(crate) pso_id: usize,
        pub(crate) pso_key: &'a str,
        pub(crate) is_mesh: bool,
        pub(crate) topology: u32,
        pub(crate) targets: &'a [usize],
        pub(crate) target_subs: &'a [(u32, u32)],
        pub(crate) depth: usize,
        pub(crate) depth_sub: (u32, u32),
        pub(crate) viewport: Option<[f32; 6]>,
        pub(crate) scissor: Option<[i32; 4]>,
        pub(crate) blend: Option<[f32; 4]>,
        pub(crate) stencil: Option<u32>,
        pub(crate) depth_bounds: Option<[f32; 2]>,
        pub(crate) root_sources: &'a [VkRootSource],
        pub(crate) user_data: &'a [u32],
        pub(crate) uav_textures: &'a [usize],
        pub(crate) shader_writes: bool,
        pub(crate) vertex_vas: &'a [(u32, u64, u32, u32)],
        pub(crate) index_va: Option<(u64, u32, bool)>,
        pub(crate) kind: VkDrawKind,
    }

    pub(crate) fn init() {}
    pub(crate) fn is_active() -> bool {
        false
    }
    pub(crate) fn is_native_vulkan() -> bool {
        false
    }
    pub(crate) fn bypass_d3d12() -> bool {
        false
    }
    pub(crate) fn register_code_table(_words: &[u32]) -> u64 {
        0
    }
    pub(crate) fn defer_fence_signal(_fence: crate::object::This, _value: u64) -> bool {
        false
    }
    pub(crate) fn defer_memory_writes(writes: &[(usize, crate::queue::Written, usize)]) {
        for &(at, what, bytes) in writes {
            what.write(at as *mut u8, bytes);
        }
    }
    pub(crate) fn defer_submission_finished(submission: u64) {
        crate::host::advance_finished(submission);
    }
    pub(crate) fn pending_write_meets(_wait: &crate::list::ValueWait) -> Option<bool> {
        Some(false)
    }
    pub(crate) fn wait_for_completions() {}
    pub(crate) fn wait_for_completions_reason(_reason: usize) {}
    pub(crate) fn wait_for_value_write(_address: usize, _bytes: usize) {}
    pub(crate) fn on_shader_translated(_hash: &str, _stage: &str, _dxil_bytes: &[u8]) {}
    #[allow(dead_code)]
    pub(crate) fn has_hardware_rt() -> bool {
        false
    }
    #[allow(dead_code)]
    pub(crate) fn write_acceleration_structure_slot(_slot: u32, _as_bda: u64) -> bool {
        false
    }
    pub(crate) fn on_pipeline_released(_pso_id: usize) {}
    pub(crate) fn on_compute_pipeline(_pso_id: usize, _key: &str, _cs: &HostShader) {}
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_mesh_pipeline(
        _pso_id: usize,
        _key: &str,
        _ms: &HostShader,
        _ms_dxil: &[u8],
        _ps: Option<(&HostShader, &[u8])>,
        _g: &GraphicsState,
    ) {
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_graphics_pipeline(
        _pso_id: usize,
        _key: &str,
        _vs: &HostShader,
        _vs_dxil: &[u8],
        _gs_dxil: Option<&[u8]>,
        _ps: Option<(&HostShader, &[u8])>,
        _g: &GraphicsState,
    ) {
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_texture_created(
        _res_id: usize,
        _dimension: u32,
        _width: u32,
        _height: u32,
        _depth_or_array: u32,
        _mip_levels: u32,
        _dxgi_format: u32,
        _sample_count: u32,
        _flags: u32,
    ) {
    }
    pub(crate) fn on_texture_released(_res_id: usize) {}
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_texture_uploaded(
        _res_id: usize,
        _src_data: *const u8,
        _offset: u64,
        _mip_level: u32,
        _array_layer: u32,
        _width: u32,
        _height: u32,
        _depth: u32,
        _row_pitch: u32,
        _rows: u32,
        _src_max_bytes: u64,
    ) -> bool {
        true
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_texture_uploaded_with(
        _res_id: usize,
        _mip_level: u32,
        _array_layer: u32,
        _width: u32,
        _height: u32,
        _depth: u32,
        _row_pitch: u32,
        _rows: u32,
        _fill: impl FnOnce(*mut u8, usize),
    ) -> bool {
        true
    }
    pub(crate) fn on_window_ready(_hwnd: *mut c_void, _width: u32, _height: u32) {}
    pub(crate) fn on_descriptor_view(
        _slot: u32,
        _raw_slot: Option<u32>,
        _is_sampler_heap: bool,
        _view: &View,
    ) {}

    #[allow(dead_code)]
    #[derive(Clone, Copy)]
    pub(crate) struct VkCachedSlot {
        has_raw: bool,
        primary: [u8; 64],
        raw: [u8; 64],
    }

    pub(crate) fn on_descriptor_view_cacheable(
        _slot: u32,
        _raw_slot: Option<u32>,
        _view: &View,
    ) -> Option<VkCachedSlot> {
        None
    }

    pub(crate) fn write_cached_descriptor_slot(
        _slot: u32,
        _raw_slot: Option<u32>,
        _cached: &VkCachedSlot,
    ) -> bool {
        false
    }
    pub(crate) fn on_constant_view(_slot: u32, _raw_slot: Option<u32>, _address: u64, _size: u32) {}
    pub(crate) fn on_strides_heap_created(_count: u32) {}
    pub(crate) fn on_stride_written(_index: u32, _word: u32) {}
    pub(crate) fn on_descriptor_cleared(_slot: u32, _raw_slot: Option<u32>) {}
    pub(crate) fn on_descriptor_neutral_2d(_slot: u32, _raw_slot: Option<u32>, _is_array: bool) {}
    pub(crate) fn on_view_address_written(_index: u32, _address: u64) {}
    pub(crate) fn on_structure_extent(_start: u64, _len: u64) {}
    pub(crate) fn vk_memory_views_base() -> u32 {
        999_999
    }
    pub(crate) fn vk_rt_views_base() -> u32 {
        0
    }
    #[allow(dead_code)]
    pub(crate) fn vk_rt_table_bda() -> u64 {
        0
    }
    pub(crate) fn vk_rt_counts_info() -> Option<(u64, usize)> {
        None
    }
    pub(crate) fn rt_is_working() -> bool {
        false
    }
    pub(crate) fn on_host_memory_placed(_start: u64, _len: u64) {}
    pub(crate) fn on_host_memory_freeing(_at: usize, _len: usize) {}
    pub(crate) fn record_clear_color(
        _list_id: usize,
        _res_id: usize,
        _sub: (u32, u32),
        _color: [f32; 4],
        _rects: Vec<[i32; 4]>,
    ) {
    }
    pub(crate) fn record_clear_uav_uint(
        _list_id: usize,
        _res_id: usize,
        _desc: Option<[u32; 10]>,
        _values: [u32; 4],
    ) {
    }
    pub(crate) fn record_clear_uav_float(
        _list_id: usize,
        _res_id: usize,
        _desc: Option<[u32; 10]>,
        _values: [f32; 4],
    ) {
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_clear_depth(
        _list_id: usize,
        _res_id: usize,
        _sub: (u32, u32),
        _depth: f32,
        _stencil: u32,
        _clear_depth: bool,
        _clear_stencil: bool,
        _rects: Vec<[i32; 4]>,
    ) {
    }
    pub(crate) fn record_clear_texture_zeros(_list_id: usize, _res_id: usize) {}
    pub(crate) fn record_copy_resource(_list_id: usize, _src_res: usize, _dst_res: usize) {}
    pub(crate) fn record_copy_texture_region(
        _list_id: usize,
        _src_res: usize,
        _src_sub: u32,
        _src_box: Option<[u32; 6]>,
        _dst_res: usize,
        _dst_sub: u32,
        _dst_xyz: [u32; 3],
    ) {
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_copy_buffer_to_texture(
        _list_id: usize,
        _src_va: u64,
        _src_bytes: u64,
        _width: u32,
        _height: u32,
        _depth: u32,
        _row_pitch: u32,
        _src_box: Option<[u32; 6]>,
        _dst_res: usize,
        _dst_sub: u32,
        _dst_xyz: [u32; 3],
    ) {
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_read_back_texture(
        _list_id: usize,
        _src_res: usize,
        _src_sub: u32,
        _src_box: Option<[u32; 6]>,
        _dst_va: usize,
        _row_bytes: usize,
        _rows: usize,
        _dst_pitch: usize,
    ) {
    }
    pub(crate) fn record_copy_buffer(_list_id: usize, _src_va: u64, _dst_va: u64, _size: u64) {}
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_dispatch(
        _list_id: usize,
        _pso_id: usize,
        _pso_key: &str,
        _root_sources: &[VkRootSource],
        _user_data: &[u32],
        _uav_textures: &[usize],
        _has_buf_uav: bool,
        _shader_stores: bool,
        _groups: [u32; 3],
    ) {
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_dispatch_indirect(
        _list_id: usize,
        _pso_id: usize,
        _pso_key: &str,
        _root_sources: &[VkRootSource],
        _user_data: &[u32],
        _uav_textures: &[usize],
        _has_buf_uav: bool,
        _shader_stores: bool,
        _args_va: u64,
    ) {
    }
    pub(crate) fn record_draw(_list_id: usize, _draw: VkDrawRecord<'_>) {}
    pub(crate) fn record_ambient_radiance(_list_id: usize, _rad_res: usize) {}
    pub(crate) fn record_ambient_resolve(
        _list_id: usize,
        _light_res: usize,
        _depth_res: usize,
        _level: f32,
        _most: f32,
        _strength: f32,
        _radius: f32,
    ) {
    }
    pub(crate) fn record_ambient_air(_list_id: usize, _air_res: usize, _air_mult: f32) {}
    pub(crate) fn record_ambient_specular(
        _list_id: usize,
        _refl_res: usize,
        _depth_res: usize,
        _level: f32,
        _sky_keep: f32,
    ) {
    }
    pub(crate) fn record_barrier(_list_id: usize) {}
    pub(crate) fn on_list_reset(_list_id: usize) {}
    pub(crate) fn has_recorded_cmds(_list_id: usize) -> bool {
        false
    }
    pub(crate) fn on_lists_submitted(_list_ids: &[usize]) {}
    pub(crate) fn mark_thread_ahead_worker() {}
    pub(crate) fn flush_pending_uploads_async() -> Option<u64> {
        None
    }
    pub(crate) fn defer_on_upload(_seq: u64, cb: Box<dyn FnOnce() + Send>) {
        cb();
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn present_native_frame(
        _hwnd: *mut c_void,
        _width: u32,
        _height: u32,
        _base_res_id: usize,
        _overlay_res_id: usize,
        _base_rect: [f32; 4],
        _over_rect: [f32; 4],
        _frame: u64,
    ) -> bool {
        false
    }
    pub(crate) fn on_frame_presented(_frame: u64) {}
    pub(crate) fn flush_pipeline_cache_sync() {}
    pub(crate) fn diag_enabled() -> bool {
        false
    }
    pub(crate) fn diag_inspect_bake_slot(
        _frame: u64,
        _phase: &str,
        _pso: &str,
        _slot: u32,
        _res_id: usize,
        _note: &str,
    ) {
    }
    pub(crate) fn add_submit_prep_us(_us: u64) {}
    pub(crate) fn add_submit_prep_split(
        _copies_us: u64,
        _up_us: u64,
        _tx_us: u64,
        _hs_us: u64,
        _mw_us: u64,
    ) {
    }
}

pub(crate) use imp::{
    VkCachedSlot, VkDrawKind, VkDrawRecord, VkRootSource, add_submit_prep_split,
    add_submit_prep_us, bypass_d3d12,
    defer_fence_signal, defer_memory_writes, defer_on_upload, defer_submission_finished,
    diag_enabled, diag_inspect_bake_slot,
    flush_pending_uploads_async, flush_pipeline_cache_sync, has_recorded_cmds, init, is_active, is_native_vulkan,
    mark_thread_ahead_worker,
    on_compute_pipeline, on_constant_view, on_descriptor_cleared, on_descriptor_neutral_2d,
    on_descriptor_view,
    on_descriptor_view_cacheable, on_frame_presented, on_graphics_pipeline,
    on_host_memory_freeing, on_host_memory_placed, on_list_reset, on_lists_submitted,
    on_mesh_pipeline, on_pipeline_released, on_shader_translated, on_stride_written,
    on_strides_heap_created,
    on_texture_created, on_texture_released, on_texture_uploaded, on_texture_uploaded_with,
    on_structure_extent, on_view_address_written,
    on_window_ready, pending_write_meets, present_native_frame, record_clear_color,
    record_clear_depth, record_clear_texture_zeros, record_clear_uav_float, record_clear_uav_uint,
    record_copy_buffer,
    record_copy_buffer_to_texture, record_copy_resource,
    record_copy_texture_region, record_dispatch, record_dispatch_indirect, record_draw,
    record_ambient_air, record_ambient_radiance, record_ambient_resolve, record_ambient_specular,
    record_barrier, record_read_back_texture, register_code_table, rt_is_working,
    vk_memory_views_base, vk_rt_counts_info, vk_rt_views_base, wait_for_completions,
    wait_for_completions_reason, wait_for_value_write,
    write_cached_descriptor_slot,
};
#[allow(unused_imports)]
pub(crate) use imp::{has_hardware_rt, vk_rt_table_bda, write_acceleration_structure_slot};
#[cfg(feature = "vulkan")]
pub(crate) use imp::{
    VkCopyRef, record_rt_batch, record_rt_copy_as, record_rt_leaves, record_rt_seal,
    vk_card_pages_readonly, vk_completed_seq, vk_desc_heap_write_leaf_view,
    vk_desc_heap_write_tlas, vk_device, vk_find_copy, vk_mark_gpu_written,
    vk_pipeline_cache, vk_submit_init_cmd, vk_write_rt_table,
};
