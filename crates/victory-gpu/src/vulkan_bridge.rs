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
    use std::collections::{HashMap, HashSet};
    use std::ffi::c_void;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::mpsc::{SyncSender, sync_channel};
    use std::sync::{Arc, Mutex, OnceLock, RwLock};
    use std::time::Instant;

    use victory_shader::emit::{HostShader, RayTracing, StaticSampler};
    use victory_vulkan::{
        ColorAttachment, CommandRecorder, CommandRing, ComputePipelineCreate, DepthAttachment,
        DescriptorBufferHeap, DxilConverter, GeometryStage, GpuBackend, GraphicsPipelineCreate,
        GraphicsPipelineState, HostImportRegion, PipelineCache, PlaneCompositor, ResourceClass,
        StaticSamplerDesc, TextureDesc, TextureKind, VictoryAbiSpec, VictoryRootDescriptor,
        VulkanBackend, VulkanPipeline, VulkanSwapchain, VulkanTexture, dxgi_to_vk_format,
        has_stencil_aspect, is_depth_format, shader::create_shader_module, vk,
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

    enum PsoJob {
        Compute {
            key: String,
            dxil: Vec<u8>,
            spec: VictoryAbiSpec,
            samplers: Vec<StaticSamplerDesc>,
            uses_rt: bool,
        },
        Graphics {
            key: String,
            is_mesh: bool,
            first_dxil: Vec<u8>,
            first_spec: VictoryAbiSpec,
            gs_dxil: Option<Vec<u8>>,
            ps: Option<(Vec<u8>, VictoryAbiSpec)>,
            samplers: Vec<StaticSamplerDesc>,
            state: GraphicsPipelineState,
            uses_rt: bool,
        },
    }

    #[derive(Clone, Copy)]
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

    struct AltViews {
        dev: Arc<victory_vulkan::VulkanDevice>,
        views: Mutex<HashMap<vk::Format, vk::ImageView>>,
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
        bytes: u64,
        can_sample: bool,
        can_storage: bool,
        can_rt: bool,
        can_ds: bool,
        has_stencil: bool,
        mutable_format: bool,
    }

    struct CachedPipeline {
        pso: Arc<VulkanPipeline>,
        color_formats: Vec<vk::Format>,
        depth_format: vk::Format,
        vertex_binding_slots: Vec<u32>,
        root_desc_count: usize,
        has_root_uav: bool,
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
        StridesTable,
        ViewAddressesTable,
        MemoryDirectory,
        ScratchNull,
    }

    pub(crate) struct VkDrawRecord {
        pub(crate) pso_key: String,
        pub(crate) is_mesh: bool,
        pub(crate) targets: Vec<usize>,
        pub(crate) depth: usize,
        pub(crate) viewport: Option<[f32; 6]>,
        pub(crate) scissor: Option<[i32; 4]>,
        pub(crate) blend: Option<[f32; 4]>,
        pub(crate) stencil: Option<u32>,
        pub(crate) root_sources: Vec<VkRootSource>,
        pub(crate) user_data: Vec<u32>,
        pub(crate) uav_textures: Vec<usize>,
        pub(crate) vertex_vas: Vec<(u32, u64, u32, u32)>,
        pub(crate) index_va: Option<(u64, u32, bool)>,
        pub(crate) kind: VkDrawKind,
    }

    enum VkCmd {
        ClearColor {
            res_id: usize,
            color: [f32; 4],
        },
        ClearUavUint {
            res_id: usize,
            values: [u32; 4],
        },
        ClearUavFloat {
            res_id: usize,
            values: [f32; 4],
        },
        ClearDepth {
            res_id: usize,
            depth: f32,
            stencil: u32,
            clear_depth: bool,
            clear_stencil: bool,
        },
        CopyResource {
            src_res: usize,
            dst_res: usize,
        },
        CopyBuffer {
            src_va: u64,
            dst_va: u64,
            size: u64,
        },
        Dispatch {
            pso_key: String,
            root_sources: Vec<VkRootSource>,
            user_data: Vec<u32>,
            uav_textures: Vec<usize>,
            has_buf_uav: bool,
            shader_stores: bool,
            groups: [u32; 3],
        },
        DispatchIndirect {
            pso_key: String,
            root_sources: Vec<VkRootSource>,
            user_data: Vec<u32>,
            uav_textures: Vec<usize>,
            has_buf_uav: bool,
            shader_stores: bool,
            args_va: u64,
        },
        Draw(VkDrawRecord),
    }

    struct StagingBuffer {
        buffer: vk::Buffer,
        _memory: vk::DeviceMemory,
        mapped: *mut u8,
        capacity: usize,
    }
    // SAFETY: protected by `BridgeState::cmd_ring` mutex.
    unsafe impl Send for StagingBuffer {}

    /// Persistently-mapped `HOST_VISIBLE | HOST_COHERENT | SHADER_DEVICE_ADDRESS` buffer
    /// used to back `victory-shader` synthetic root SRVs (`SLOT_STRIDES`, `SLOT_VIEW_ADDRESSES`,
    /// `SLOT_MEMORY`, and diagnostic/null scratch tables) with direct 64-bit GPU BDA visibility.
    struct MappedBdaBuffer {
        _buffer: vk::Buffer,
        _memory: vk::DeviceMemory,
        mapped: *mut u8,
        bda: vk::DeviceAddress,
        capacity: usize,
    }
    // SAFETY: persistently mapped coherent host memory; writes use aligned volatile stores.
    unsafe impl Send for MappedBdaBuffer {}
    unsafe impl Sync for MappedBdaBuffer {}

    struct RingState {
        ring: CommandRing,
        tex_layouts: HashMap<usize, vk::ImageLayout>,
        staging: Option<StagingBuffer>,
        vb_staging: Option<StagingBuffer>,
        vb_cursor: usize,
    }

    struct BridgeState {
        backend: VulkanBackend,
        desc_heap: Option<DescriptorBufferHeap>,
        samp_heap: Option<DescriptorBufferHeap>,
        pipeline_cache: Option<PipelineCache>,
        cmd_ring: Mutex<Option<RingState>>,
        swapchain: Mutex<Option<VulkanSwapchain>>,
        compositor: Mutex<Option<PlaneCompositor>>,
        aux_strides: Option<MappedBdaBuffer>,
        aux_memory_dir: Option<MappedBdaBuffer>,
        aux_scratch: Option<MappedBdaBuffer>,
        cbv_ring: Option<MappedBdaBuffer>,
        cbv_cursor: AtomicU64,
        pso_fast_tx: Option<SyncSender<PsoJob>>,
        pso_gfx_tx: Option<SyncSender<PsoJob>>,
        pso_slow_tx: Option<SyncSender<PsoJob>>,
        cache_dir: Option<PathBuf>,
        max_host_bytes: u64,
        max_tex_bytes: u64,
        exec_shadow_compute: bool,
        bypass_d3d12: bool,
        seen_shaders: Mutex<HashSet<String>>,
        seen_psos: Mutex<HashSet<String>>,
        /// Live retained `VulkanPipeline` registry ready for `CommandRecorder` execution.
        pipelines: RwLock<HashMap<String, CachedPipeline>>,
        /// Per-HostList recorded Vulkan command IR (cleared on reset, flushed on submit).
        cmd_lists: Mutex<HashMap<usize, Vec<VkCmd>>>,
        /// Live zero-copy `VK_EXT_external_memory_host` regions keyed by aligned guest base.
        regions: Mutex<HashMap<usize, (usize, Arc<HostImportRegion>)>>,
        /// Deduplicated `VkSampler` cache keyed by raw D3D12 sampler words (avoids 4K sampler limit).
        sampler_cache: Mutex<HashMap<[u32; 13], vk::Sampler>>,
        /// Lightweight texture metadata registered on `hand_out_resource` (zero VRAM until bound).
        tex_meta: RwLock<HashMap<usize, RawTexMeta>>,
        /// Lazily materialized real `VulkanTexture`s keyed by guest resource pointer.
        textures: RwLock<HashMap<usize, MirroredTex>>,
        hwnd_surface_ok: AtomicBool,
        last_rendered_rt: std::sync::atomic::AtomicUsize,
        // Live telemetry counters
        shaders_ok: AtomicU64,
        shaders_err: AtomicU64,
        modules_ok: AtomicU64,
        modules_err: AtomicU64,
        cache_hits: AtomicU64,
        compile_us: AtomicU64,
        pso_compute_ok: AtomicU64,
        pso_compute_err: AtomicU64,
        pso_mesh_ok: AtomicU64,
        pso_mesh_err: AtomicU64,
        pso_graphics_ok: AtomicU64,
        pso_graphics_err: AtomicU64,
        pso_build_us: AtomicU64,
        mem_regions_ok: AtomicU64,
        mem_regions_err: AtomicU64,
        mem_bytes_live: AtomicU64,
        mem_bytes_total: AtomicU64,
        mem_import_us: AtomicU64,
        mem_freed: AtomicU64,
        tex_created_ok: AtomicU64,
        tex_created_err: AtomicU64,
        tex_bytes_live: AtomicU64,
        cbv_writes_ok: AtomicU64,
        sampler_writes_ok: AtomicU64,
        tex_srv_writes_ok: AtomicU64,
        tex_uav_writes_ok: AtomicU64,
        buf_srv_writes_ok: AtomicU64,
        buf_uav_writes_ok: AtomicU64,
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
        last_report_ms: AtomicU64,
        last_cache_save_ms: AtomicU64,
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
                        let pipeline_cache = match &cache_dir {
                            Some(dir) => PipelineCache::load_from_file(
                                backend.device.clone(),
                                &dir.join("vk-pipeline-cache.bin"),
                            )
                            .ok(),
                            None => PipelineCache::new(backend.device.clone(), None).ok(),
                        };
                        let max_mb: u64 = std::env::var("VICTORY_VK_MAX_MEM_MB")
                            .ok()
                            .and_then(|s| s.trim().parse().ok())
                            .unwrap_or(512);
                        let max_tex_mb: u64 = std::env::var("VICTORY_VK_MAX_TEX_MB")
                            .ok()
                            .and_then(|s| s.trim().parse().ok())
                            .unwrap_or(if m == Mode::Vulkan { 4096 } else { 256 });
                        let exec_shadow_compute = std::env::var("VICTORY_VK_EXEC_COMPUTE")
                            .is_ok_and(|v| v == "1");
                        let staging = if m == Mode::Vulkan {
                            create_staging_buffer(
                                &backend.device,
                                16 << 20,
                                vk::BufferUsageFlags::TRANSFER_SRC,
                            )
                        } else {
                            None
                        };
                        let vb_staging = create_staging_buffer(
                            &backend.device,
                            8 << 20,
                            vk::BufferUsageFlags::VERTEX_BUFFER
                                | vk::BufferUsageFlags::INDEX_BUFFER
                                | vk::BufferUsageFlags::INDIRECT_BUFFER,
                        );
                        let cmd_ring = CommandRing::with_slots(backend.device.clone(), 3).ok().map(
                            |ring| RingState {
                                ring,
                                tex_layouts: HashMap::new(),
                                staging,
                                vb_staging,
                                vb_cursor: 0,
                            },
                        );
                        // Synthetic victory-shader tables (zeroed HOST_VISIBLE | BDA):
                        // - aux_strides: 8 MiB SLOT_STRIDES + 8 MiB SLOT_VIEW_ADDRESSES (16 MiB)
                        // - aux_memory_dir: 16 MiB SLOT_MEMORY directory (MEMORY_PAGES * 8)
                        // - aux_scratch: 1 MiB isolated scratch / null-view sentinel
                        let aux_strides = create_mapped_bda_buffer(&backend.device, 16 << 20);
                        let aux_memory_dir = create_mapped_bda_buffer(
                            &backend.device,
                            (victory_shader::emit::MEMORY_PAGES as usize) * 8,
                        );
                        let aux_scratch = create_mapped_bda_buffer(&backend.device, 1 << 20);
                        let cbv_ring = create_mapped_bda_buffer(&backend.device, 16 << 20);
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
                            mesh_shader = c.has_mesh_shader,
                            dyn_render = c.has_dynamic_rendering,
                            win32_surf = c.has_win32_surface,
                            cmd_ring_slots = cmd_ring.as_ref().map_or(0, |r| r.ring.slot_count()),
                            dxil_spirv = %format!("{maj}.{min}.{pat}"),
                            max_host_mb = max_mb,
                            max_tex_mb,
                            "[victory-vulkan] initialized native Vulkan bridge"
                        );
                        let (pso_fast_tx, pso_fast_rx) = sync_channel::<PsoJob>(2048);
                        let (pso_gfx_tx, pso_gfx_rx) = sync_channel::<PsoJob>(4096);
                        let (pso_slow_tx, pso_slow_rx) = sync_channel::<PsoJob>(512);
                        let pso_fast_rx = Arc::new(Mutex::new(pso_fast_rx));
                        for idx in 0..2 {
                            let rx = pso_fast_rx.clone();
                            let _ = std::thread::Builder::new()
                                .name(format!("victory-vk-pso-cs-{idx}"))
                                .spawn(move || {
                                    loop {
                                        let job = rx.lock().ok().and_then(|r| r.recv().ok());
                                        let Some(job) = job else { break };
                                        run_pso_job(job);
                                    }
                                });
                        }
                        let pso_gfx_rx = Arc::new(Mutex::new(pso_gfx_rx));
                        for idx in 0..3 {
                            let rx = pso_gfx_rx.clone();
                            let _ = std::thread::Builder::new()
                                .name(format!("victory-vk-pso-gfx-{idx}"))
                                .spawn(move || {
                                    loop {
                                        let job = rx.lock().ok().and_then(|r| r.recv().ok());
                                        let Some(job) = job else { break };
                                        run_pso_job(job);
                                    }
                                });
                        }
                        let _ = std::thread::Builder::new()
                            .name("victory-vk-pso-slow".into())
                            .spawn(move || {
                                for job in pso_slow_rx {
                                    run_pso_job(job);
                                }
                            });
                        Some(BridgeState {
                            backend,
                            desc_heap,
                            samp_heap,
                            pipeline_cache,
                            cmd_ring: Mutex::new(cmd_ring),
                            swapchain: Mutex::new(None),
                            compositor: Mutex::new(None),
                            aux_strides,
                            aux_memory_dir,
                            aux_scratch,
                            cbv_ring,
                            cbv_cursor: AtomicU64::new(0),
                            pso_fast_tx: Some(pso_fast_tx),
                            pso_gfx_tx: Some(pso_gfx_tx),
                            pso_slow_tx: Some(pso_slow_tx),
                            cache_dir,
                            max_host_bytes: max_mb << 20,
                            max_tex_bytes: max_tex_mb << 20,
                            exec_shadow_compute,
                            bypass_d3d12: m == Mode::Vulkan
                                && std::env::var("VICTORY_VK_BYPASS_D3D12")
                                    .ok()
                                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
                            seen_shaders: Mutex::new(HashSet::new()),
                            seen_psos: Mutex::new(HashSet::new()),
                            pipelines: RwLock::new(HashMap::new()),
                            cmd_lists: Mutex::new(HashMap::new()),
                            regions: Mutex::new(HashMap::new()),
                            sampler_cache: Mutex::new(HashMap::new()),
                            tex_meta: RwLock::new(HashMap::new()),
                            textures: RwLock::new(HashMap::new()),
                            hwnd_surface_ok: AtomicBool::new(false),
                            last_rendered_rt: std::sync::atomic::AtomicUsize::new(0),
                            shaders_ok: AtomicU64::new(0),
                            shaders_err: AtomicU64::new(0),
                            modules_ok: AtomicU64::new(0),
                            modules_err: AtomicU64::new(0),
                            cache_hits: AtomicU64::new(0),
                            compile_us: AtomicU64::new(0),
                            pso_compute_ok: AtomicU64::new(0),
                            pso_compute_err: AtomicU64::new(0),
                            pso_mesh_ok: AtomicU64::new(0),
                            pso_mesh_err: AtomicU64::new(0),
                            pso_graphics_ok: AtomicU64::new(0),
                            pso_graphics_err: AtomicU64::new(0),
                            pso_build_us: AtomicU64::new(0),
                            mem_regions_ok: AtomicU64::new(0),
                            mem_regions_err: AtomicU64::new(0),
                            mem_bytes_live: AtomicU64::new(0),
                            mem_bytes_total: AtomicU64::new(0),
                            mem_import_us: AtomicU64::new(0),
                            mem_freed: AtomicU64::new(0),
                            tex_created_ok: AtomicU64::new(0),
                            tex_created_err: AtomicU64::new(0),
                            tex_bytes_live: AtomicU64::new(0),
                            cbv_writes_ok: AtomicU64::new(0),
                            sampler_writes_ok: AtomicU64::new(0),
                            tex_srv_writes_ok: AtomicU64::new(0),
                            tex_uav_writes_ok: AtomicU64::new(0),
                            buf_srv_writes_ok: AtomicU64::new(0),
                            buf_uav_writes_ok: AtomicU64::new(0),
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
                            last_report_ms: AtomicU64::new(0),
                            last_cache_save_ms: AtomicU64::new(0),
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
        dev: &victory_vulkan::VulkanDevice,
        capacity: usize,
    ) -> Option<MappedBdaBuffer> {
        let buf_info = vk::BufferCreateInfo::default()
            .size(capacity as u64)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::UNIFORM_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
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
        // SAFETY: persistently mapped buffer of size `capacity`.
        unsafe { std::ptr::write_bytes(mapped, 0, capacity) };
        let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let bda = unsafe { dev.device.get_buffer_device_address(&bda_info) };
        Some(MappedBdaBuffer {
            _buffer: buffer,
            _memory: memory,
            mapped,
            bda,
            capacity,
        })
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

    /// On-demand `VirtualQuery`-validated zero-copy `VK_EXT_external_memory_host` import
    /// for committed private guest RAM (`MEM_COMMIT | MEM_PRIVATE | PAGE_READWRITE`).
    fn ensure_host_range_imported(st: &BridgeState, va: usize, len: usize) {
        if va < 0x10000 || len == 0 {
            return;
        }
        if st.backend.translate_gpu_address(va, len).is_some() {
            return;
        }
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_IMAGE, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
            VirtualQuery,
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
            || (info.Type != MEM_PRIVATE && info.Type != MEM_IMAGE)
            || (info.Protect & (PAGE_GUARD | PAGE_NOACCESS)) != 0
            || (info.Protect & READABLE) == 0
        {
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
            return;
        }
        let reg_base = info.BaseAddress as usize;
        let reg_end = reg_base.saturating_add(info.RegionSize);
        let req_end = va.saturating_add(len);
        if req_end > reg_end {
            return;
        }
        let align = (st.backend.device.caps.min_imported_host_pointer_alignment as usize).max(4096);
        const WINDOW: usize = 4 << 20;
        let win_start = (va & !(WINDOW - 1)).max(reg_base).next_multiple_of(align);
        let at = if win_start <= va {
            win_start
        } else {
            (va & !(align - 1)).max(reg_base)
        };
        let target_end = req_end.max(at.saturating_add(WINDOW)).min(reg_end) & !(align - 1);
        if target_end < req_end || target_end <= at {
            return;
        }

        let mut map = st.regions.lock().unwrap_or_else(|e| e.into_inner());
        if map.len() >= 2048 {
            return;
        }
        if st.backend.translate_gpu_address(va, len).is_some() {
            return;
        }
        // Clip against any adjacent imported region so there is never an overlap.
        let mut lo = at;
        let mut hi = target_end;
        for (&r_at, &(r_len, _)) in map.iter() {
            let r_end = r_at.saturating_add(r_len);
            if r_end <= va && r_end > lo {
                lo = r_end;
            }
            if r_at >= req_end && r_at < hi {
                hi = r_at;
            }
            if r_at < req_end && r_end > va {
                return;
            }
        }
        lo = lo.next_multiple_of(align);
        hi &= !(align - 1);
        if lo > va || hi < req_end || hi <= lo {
            return;
        }
        let final_bytes = hi - lo;
        let live = st.mem_bytes_live.load(Ordering::Relaxed);
        if live.saturating_add(final_bytes as u64) > st.max_host_bytes {
            return;
        }
        let t0 = Instant::now();
        // SAFETY: `VirtualQuery` just verified `[lo, lo + final_bytes)` is committed private RW RAM,
        // and `on_host_memory_freeing` intercepts every `VirtualFree` before unmapping.
        if let Ok(region) = unsafe { st.backend.register_host_memory(lo as *mut c_void, final_bytes) } {
            st.mem_import_us
                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            st.mem_regions_ok.fetch_add(1, Ordering::Relaxed);
            st.mem_bytes_live
                .fetch_add(final_bytes as u64, Ordering::Relaxed);
            st.mem_bytes_total
                .fetch_add(final_bytes as u64, Ordering::Relaxed);
            map.insert(lo, (final_bytes, region));
        }
    }

    fn translate_bda_or_import(st: &BridgeState, va: usize, len: usize) -> Option<vk::DeviceAddress> {
        if let Some(bda) = st.backend.translate_gpu_address(va, len) {
            return Some(bda);
        }
        ensure_host_range_imported(st, va, len);
        st.backend.translate_gpu_address(va, len)
    }

    fn resolve_root_source(st: &BridgeState, src: VkRootSource) -> Option<vk::DeviceAddress> {
        match src {
            VkRootSource::GuestVa(va) => translate_bda_or_import(st, va as usize, 16),
            VkRootSource::StridesTable => st.aux_strides.as_ref().map(|b| b.bda),
            VkRootSource::ViewAddressesTable => st
                .aux_strides
                .as_ref()
                .map(|b| b.bda + crate::descriptor::host::VIEW_ADDRESSES_OFFSET),
            VkRootSource::MemoryDirectory => st.aux_memory_dir.as_ref().map(|b| b.bda),
            VkRootSource::ScratchNull => st.aux_scratch.as_ref().map(|b| b.bda),
        }
    }

    fn translate_buffer_or_import(
        st: &BridgeState,
        va: usize,
        len: usize,
    ) -> Option<(vk::Buffer, u64)> {
        if let Some(b) = st.backend.host_memory.translate_buffer(va, len) {
            return Some(b);
        }
        ensure_host_range_imported(st, va, len);
        st.backend.host_memory.translate_buffer(va, len)
    }

    /// Safely stages a transient/MEM_MAPPED vertex or index buffer into our persistently
    /// mapped `HOST_VISIBLE | HOST_COHERENT` ring buffer (zero `VK_EXT_external_memory_host`
    /// unmap hazard even for short-lived `MEM_MAPPED` UI vertex ring buffers).
    fn stage_transient_buffer(
        vb_staging: Option<&StagingBuffer>,
        vb_cursor: &mut usize,
        va: usize,
        len: usize,
    ) -> Option<(vk::Buffer, u64)> {
        let sb = vb_staging?;
        if va < 0x10000 || len == 0 || len > sb.capacity / 2 {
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
        let aligned = (*vb_cursor).next_multiple_of(16);
        let offset = if aligned.saturating_add(len) <= sb.capacity {
            aligned
        } else {
            0
        };
        *vb_cursor = offset + len;
        // SAFETY: `VirtualQuery` just confirmed `[va, va + len)` is committed readable memory;
        // `sb.mapped + offset` is persistently mapped coherent memory with capacity >= offset + len.
        unsafe {
            std::ptr::copy_nonoverlapping(va as *const u8, sb.mapped.add(offset), len);
        }
        Some((sb.buffer, offset as u64))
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

    fn row_texel_stride(fmt: vk::Format, row_pitch: u32) -> Option<u32> {
        let stride = match fmt {
            vk::Format::BC1_RGBA_UNORM_BLOCK
            | vk::Format::BC1_RGBA_SRGB_BLOCK
            | vk::Format::BC4_UNORM_BLOCK
            | vk::Format::BC4_SNORM_BLOCK => (row_pitch / 8).checked_mul(4)?,
            vk::Format::BC2_UNORM_BLOCK
            | vk::Format::BC2_SRGB_BLOCK
            | vk::Format::BC3_UNORM_BLOCK
            | vk::Format::BC3_SRGB_BLOCK
            | vk::Format::BC5_UNORM_BLOCK
            | vk::Format::BC5_SNORM_BLOCK
            | vk::Format::BC6H_UFLOAT_BLOCK
            | vk::Format::BC6H_SFLOAT_BLOCK
            | vk::Format::BC7_UNORM_BLOCK
            | vk::Format::BC7_SRGB_BLOCK => (row_pitch / 16).checked_mul(4)?,
            vk::Format::R8_UNORM | vk::Format::R8_UINT | vk::Format::R8_SNORM | vk::Format::R8_SINT => {
                row_pitch
            }
            vk::Format::R8G8_UNORM
            | vk::Format::R8G8_UINT
            | vk::Format::R16_SFLOAT
            | vk::Format::R16_UNORM
            | vk::Format::R16_UINT
            | vk::Format::B5G6R5_UNORM_PACK16
            | vk::Format::B5G5R5A1_UNORM_PACK16 => row_pitch / 2,
            vk::Format::R16G16B16A16_SFLOAT
            | vk::Format::R16G16B16A16_UNORM
            | vk::Format::R32G32_SFLOAT
            | vk::Format::R32G32_UINT => row_pitch / 8,
            vk::Format::R32G32B32A32_SFLOAT
            | vk::Format::R32G32B32A32_UINT
            | vk::Format::R32G32B32A32_SINT => row_pitch / 16,
            _ => row_pitch / 4,
        };
        Some(stride)
    }

    /// Copies already-detiled linear texels for any mip/layer into a `VulkanTexture`
    /// in `Mode::Vulkan` (materializing the texture eagerly if it has not been bound yet).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn on_texture_uploaded(
        res_id: usize,
        src_data: *const u8,
        offset: u64,
        mip_level: u32,
        array_layer: u32,
        width: u32,
        height: u32,
        row_pitch: u32,
        rows: u32,
    ) {
        let Some(st) = get() else {
            return;
        };
        if mode() != Mode::Vulkan || src_data.is_null() || width == 0 || height == 0 || rows == 0 {
            return;
        }
        let Some(th) = materialize_texture(st, res_id, false) else {
            return;
        };
        let tex = th.tex;
        if is_depth_format(tex.format)
            || mip_level >= tex.mip_levels
            || array_layer >= tex.array_layers
        {
            return;
        }
        let mip_w = (tex.width >> mip_level).max(1);
        let mip_h = (tex.height >> mip_level).max(1);
        let copy_w = width.min(mip_w);
        let copy_h = height.min(mip_h);
        if copy_w == 0 || copy_h == 0 {
            return;
        }
        let Some(row_texels) = row_texel_stride(tex.format, row_pitch) else {
            return;
        };
        if row_texels < copy_w {
            return;
        }
        let bytes = (row_pitch as usize).saturating_mul(rows as usize);
        if bytes == 0 {
            return;
        }
        let Ok(mut guard) = st.cmd_ring.lock() else {
            return;
        };
        let Some(rs) = guard.as_mut() else {
            return;
        };
        let Some(staging) = rs.staging.as_ref() else {
            return;
        };
        if bytes > staging.capacity {
            return;
        }
        let staging_buf = staging.buffer;
        let dst_ptr = staging.mapped;
        // SAFETY: `src_data + offset` holds `row_pitch * rows` linear texel bytes;
        // `dst_ptr` is persistently mapped `HOST_COHERENT` staging memory of size >= `bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(src_data.add(offset as usize), dst_ptr, bytes);
        }
        let mut rec = match rs.ring.begin() {
            Ok(r) => r,
            Err(e) => {
                static ERR: AtomicU64 = AtomicU64::new(0);
                if ERR.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan] CommandRing::begin failed");
                }
                return;
            }
        };
        transition_tex(
            &mut rec,
            &mut rs.tex_layouts,
            res_id,
            &tex,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        let region = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(row_texels)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .mip_level(mip_level)
                    .base_array_layer(array_layer)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: copy_w,
                height: copy_h,
                depth: 1,
            });
        rec.copy_buffer_to_image(
            staging_buf,
            tex.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
        );
        transition_tex(
            &mut rec,
            &mut rs.tex_layouts,
            res_id,
            &tex,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        if rec.submit_and_wait().is_ok() {
            st.tex_uploads_ok.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn init() {
        let _ = get();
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
        let cmp = (f & 0x80) != 0;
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
        for i in 0..rt_count {
            let fmt = dxgi_to_vk_format(g.targets.RTFormats[i].0 as u32)
                .unwrap_or(vk::Format::R8G8B8A8_UNORM);
            color_formats.push(fmt);
            let b_idx = if g.blend.IndependentBlendEnable.as_bool() { i } else { 0 };
            let rt = &g.blend.RenderTarget[b_idx];
            let mask = vk::ColorComponentFlags::from_raw(u32::from(rt.RenderTargetWriteMask & 0xF));
            blend_attachments.push(
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(rt.BlendEnable.as_bool())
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
        // Negative Vulkan viewport height flips screen-space Y to match D3D12 NDC (+Y up),
        // which also inverts triangle winding; mirror that inversion in `front_face`.
        let front_face = if g.rasterizer.FrontCounterClockwise.as_bool() {
            vk::FrontFace::CLOCKWISE
        } else {
            vk::FrontFace::COUNTER_CLOCKWISE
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

    fn run_pso_job(job: PsoJob) {
        let Some(st) = get() else {
            return;
        };
        let (Some(res_heap), Some(samp_heap)) = (&st.desc_heap, &st.samp_heap) else {
            return;
        };
        let t0 = Instant::now();
        match job {
            PsoJob::Compute {
                key,
                dxil,
                spec,
                samplers,
                uses_rt,
            } => {
                let compiled = match DxilConverter::compile_victory_shader(&dxil, &spec) {
                    Ok(c) => c,
                    Err(e) => {
                        let errs = st.pso_compute_err.fetch_add(1, Ordering::Relaxed);
                        if errs < 10 {
                            tracing::warn!(key, error = %format!("{e:#}"), "[victory-vulkan] compute VictoryABI dxil-spirv failed");
                        }
                        return;
                    }
                };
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
                match VulkanPipeline::new_compute(
                    st.backend.device.clone(),
                    st.pipeline_cache.as_ref(),
                    res_heap.set_layout,
                    samp_heap.set_layout,
                    &ComputePipelineCreate {
                        spirv: &compiled.words,
                        entry_point: &compiled.entry_point,
                        push_constant_bytes: pc_bytes,
                        static_samplers: &samplers,
                    },
                ) {
                    Ok(pso) => {
                        st.pso_build_us
                            .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                        st.pso_compute_ok.fetch_add(1, Ordering::Relaxed);
                        if let Ok(mut reg) = st.pipelines.write() {
                            reg.insert(
                                format!("cs:{key}"),
                                CachedPipeline {
                                    pso: Arc::new(pso),
                                    color_formats: Vec::new(),
                                    depth_format: vk::Format::UNDEFINED,
                                    vertex_binding_slots: Vec::new(),
                                    root_desc_count: spec.root_descriptors.len(),
                                    has_root_uav: spec
                                        .root_descriptors
                                        .iter()
                                        .any(|rd| matches!(rd.class, ResourceClass::Uav) && rd.slot < 250),
                                    uses_raw_memory: spec
                                        .root_descriptors
                                        .iter()
                                        .any(|rd| rd.slot == u32::from(victory_shader::emit::SLOT_MEMORY)),
                                    uses_rt_table: uses_rt
                                        || spec
                                            .root_descriptors
                                            .iter()
                                            .any(|rd| rd.slot == u32::from(victory_shader::emit::SLOT_RT_TABLE)),
                                },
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
                key,
                is_mesh,
                first_dxil,
                first_spec,
                gs_dxil,
                ps,
                samplers,
                state,
                uses_rt,
            } => {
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
                let first_spv = match DxilConverter::compile_victory_shader(&first_dxil, &first_spec) {
                    Ok(c) => c,
                    Err(e) => {
                        let errs = err_counter.fetch_add(1, Ordering::Relaxed);
                        if errs < 10 {
                            tracing::warn!(prefix, key, error = %format!("{e:#}"), "[victory-vulkan] geometry VictoryABI dxil-spirv failed");
                        }
                        return;
                    }
                };
                let gs_spv = if let Some(gs_bytes) = gs_dxil {
                    match DxilConverter::compile_victory_shader(&gs_bytes, &VictoryAbiSpec::default()) {
                        Ok(c) => Some(c),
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
                let ps_spv = if let Some((ps_dxil, ps_spec)) = ps {
                    match DxilConverter::compile_victory_shader(&ps_dxil, &ps_spec) {
                        Ok(c) => Some(c),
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
                    st.pipeline_cache.as_ref(),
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
                        if let Ok(mut reg) = st.pipelines.write() {
                            let vb_slots: Vec<u32> =
                                state.vertex_bindings.iter().map(|b| b.binding).collect();
                            reg.insert(
                                format!("{prefix}:{key}"),
                                CachedPipeline {
                                    pso: Arc::new(pso),
                                    color_formats: state.color_formats.clone(),
                                    depth_format: state.depth_format,
                                    vertex_binding_slots: vb_slots,
                                    root_desc_count: first_spec.root_descriptors.len(),
                                    has_root_uav: first_spec
                                        .root_descriptors
                                        .iter()
                                        .any(|rd| matches!(rd.class, ResourceClass::Uav) && rd.slot < 250),
                                    uses_raw_memory: first_spec
                                        .root_descriptors
                                        .iter()
                                        .any(|rd| rd.slot == u32::from(victory_shader::emit::SLOT_MEMORY)),
                                    uses_rt_table: uses_rt
                                        || first_spec
                                            .root_descriptors
                                            .iter()
                                            .any(|rd| rd.slot == u32::from(victory_shader::emit::SLOT_RT_TABLE)),
                                },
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
    pub(crate) fn on_compute_pipeline(key: &str, cs: &HostShader) {
        let Some(st) = get() else {
            return;
        };
        let tx = if cs.dxil.len() >= 96_000 {
            st.pso_slow_tx.as_ref()
        } else {
            st.pso_fast_tx.as_ref()
        };
        let Some(tx) = tx else {
            return;
        };
        {
            let mut seen = st.seen_psos.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.insert(format!("cs:{key}")) {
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
        let _ = tx.try_send(PsoJob::Compute {
            key: key.to_owned(),
            dxil: cs.dxil.clone(),
            spec,
            samplers,
            uses_rt: !matches!(cs.ray_tracing, RayTracing::NoWalks),
        });
    }

    /// Compiles a real `victory-shader` Mesh (`VK_EXT_mesh_shader`) + optional Pixel
    /// pipeline into a real `VkGraphicsPipeline` (`VK_KHR_dynamic_rendering`).
    pub(crate) fn on_mesh_pipeline(
        key: &str,
        ms: &HostShader,
        ms_dxil: &[u8],
        ps: Option<(&HostShader, &[u8])>,
        g: &GraphicsState,
    ) {
        build_graphics_pso(key, true, ms, ms_dxil, None, ps, g);
    }

    /// Compiles a real `victory-shader` Vertex (+ optional Geometry + optional Pixel)
    /// pipeline into a real `VkGraphicsPipeline` (`VK_KHR_dynamic_rendering`).
    pub(crate) fn on_graphics_pipeline(
        key: &str,
        vs: &HostShader,
        vs_dxil: &[u8],
        gs_dxil: Option<&[u8]>,
        ps: Option<(&HostShader, &[u8])>,
        g: &GraphicsState,
    ) {
        build_graphics_pso(key, false, vs, vs_dxil, gs_dxil, ps, g);
    }

    fn build_graphics_pso(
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
        let prefix = if is_mesh { "ms" } else { "vs" };
        {
            let mut seen = st.seen_psos.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.insert(format!("{prefix}:{key}")) {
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
            Some((ps_dxil.to_vec(), ps_spec))
        } else {
            None
        };

        let uses_rt = !matches!(first.ray_tracing, RayTracing::NoWalks)
            || ps.is_some_and(|(p, _)| !matches!(p.ray_tracing, RayTracing::NoWalks));
        let state = convert_graphics_state(g, !is_mesh);
        let _ = tx.try_send(PsoJob::Graphics {
            key: key.to_owned(),
            is_mesh,
            first_dxil: first_dxil.to_vec(),
            first_spec,
            gs_dxil: gs_dxil.map(|b| b.to_vec()),
            ps: ps_job,
            samplers,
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

        let mut map = st.regions.lock().unwrap_or_else(|e| e.into_inner());
        if map.contains_key(&at) {
            return;
        }
        if map
            .iter()
            .any(|(&r_at, &(r_len, _))| at < r_at.saturating_add(r_len) && r_at < at.saturating_add(bytes))
        {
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
                let us = t0.elapsed().as_micros() as u64;
                st.mem_import_us.fetch_add(us, Ordering::Relaxed);
                st.mem_regions_ok.fetch_add(1, Ordering::Relaxed);
                st.mem_bytes_live.fetch_add(bytes as u64, Ordering::Relaxed);
                st.mem_bytes_total.fetch_add(bytes as u64, Ordering::Relaxed);
                map.insert(at, (bytes, region));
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
        let end = at.saturating_add(len);
        let mut map = st.regions.lock().unwrap_or_else(|e| e.into_inner());
        let to_remove: Vec<usize> = map
            .iter()
            .filter_map(|(&r_at, &(r_len, _))| {
                (r_at < end && at < r_at.saturating_add(r_len)).then_some(r_at)
            })
            .collect();
        for key in to_remove {
            if let Some((r_len, region)) = map.remove(&key) {
                let _ = st.backend.host_memory.forget(key);
                drop(region);
                st.mem_bytes_live
                    .fetch_sub(r_len as u64, Ordering::Relaxed);
                st.mem_freed.fetch_add(1, Ordering::Relaxed);
            }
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
        let cmp = (f & 0x80) != 0;
        let min_linear = aniso || (f & 0x10) != 0;
        let mag_linear = aniso || (f & 0x04) != 0;
        let mip_linear = (f & 0x01) != 0;
        let info = vk::SamplerCreateInfo::default()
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
            .border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK);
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
            st.tex_bytes_live
                .fetch_sub(removed.bytes, Ordering::Relaxed);
        }
        if let Ok(mut guard) = st.cmd_ring.try_lock()
            && let Some(rs) = guard.as_mut()
        {
            rs.tex_layouts.remove(&res_id);
        }
    }

    fn estimate_tex_bytes(w: u32, h: u32, d: u32, layers: u32, mips: u32, fmt: vk::Format) -> u64 {
        let bpp: u64 = match fmt {
            vk::Format::R32G32B32A32_SFLOAT
            | vk::Format::R32G32B32A32_UINT
            | vk::Format::R32G32B32A32_SINT => 16,
            vk::Format::R16G16B16A16_SFLOAT
            | vk::Format::R16G16B16A16_UNORM
            | vk::Format::R32G32_SFLOAT
            | vk::Format::D32_SFLOAT_S8_UINT => 8,
            vk::Format::BC1_RGBA_UNORM_BLOCK
            | vk::Format::BC1_RGBA_SRGB_BLOCK
            | vk::Format::BC4_UNORM_BLOCK
            | vk::Format::BC4_SNORM_BLOCK => 1,
            vk::Format::R8_UNORM | vk::Format::R8_UINT | vk::Format::R8_SNORM => 1,
            vk::Format::R16_SFLOAT | vk::Format::R16_UNORM | vk::Format::D16_UNORM => 2,
            _ => 4,
        };
        let base = u64::from(w) * u64::from(h) * u64::from(d) * u64::from(layers) * bpp;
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
            | vk::Format::R16_SFLOAT => 2,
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
            vk::Format::R32G32B32A32_UINT
            | vk::Format::R32G32B32A32_SINT
            | vk::Format::R32G32B32A32_SFLOAT => 16,
            _ => 0,
        }
    }

    #[derive(Clone)]
    struct TexHandle {
        tex: Arc<VulkanTexture>,
        alt_views: Arc<AltViews>,
        can_sample: bool,
        can_storage: bool,
        can_rt: bool,
        can_ds: bool,
        has_stencil: bool,
        mutable_format: bool,
    }

    impl TexHandle {
        /// Returns an attachment-compatible `VkImageView` for `target_fmt` (creating and
        /// caching an alias `VkImageView` when the image was created with `MUTABLE_FORMAT`
        /// and `target_fmt` belongs to the same Vulkan format-compatibility class).
        fn view_for_format(&self, target_fmt: vk::Format) -> Option<vk::ImageView> {
            if self.tex.format == target_fmt {
                return Some(self.tex.view);
            }
            if !self.mutable_format {
                return None;
            }
            let c0 = format_compat_class(self.tex.format);
            if c0 == 0 || c0 != format_compat_class(target_fmt) {
                return None;
            }
            let mut map = self.alt_views.views.lock().ok()?;
            if let Some(&v) = map.get(&target_fmt) {
                return Some(v);
            }
            let view_type = match self.tex.kind {
                TextureKind::Tex2D => vk::ImageViewType::TYPE_2D,
                TextureKind::Tex2DArray => vk::ImageViewType::TYPE_2D_ARRAY,
                TextureKind::Cube => vk::ImageViewType::CUBE,
                TextureKind::CubeArray => vk::ImageViewType::CUBE_ARRAY,
                TextureKind::Tex3D => vk::ImageViewType::TYPE_3D,
            };
            let range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: self.tex.mip_levels,
                base_array_layer: 0,
                layer_count: self.tex.array_layers,
            };
            let v = self
                .tex
                .create_subresource_view(
                    view_type,
                    target_fmt,
                    vk::ImageAspectFlags::COLOR,
                    range,
                )
                .ok()?;
            map.insert(target_fmt, v);
            Some(v)
        }
    }

    /// Lazily materializes a real `VulkanTexture` on first shader view, clear, draw, or present,
    /// bounded by `VICTORY_VK_MAX_TEX_MB` (with `+256 MiB` priority headroom for render/depth targets).
    fn materialize_texture(st: &BridgeState, res_id: usize, priority_rt: bool) -> Option<TexHandle> {
        if res_id == 0 {
            return None;
        }
        if let Ok(texs) = st.textures.read()
            && let Some(m) = texs.get(&res_id)
        {
            return Some(TexHandle {
                tex: m.tex.clone(),
                alt_views: m.alt_views.clone(),
                can_sample: m.can_sample,
                can_storage: m.can_storage,
                can_rt: m.can_rt,
                can_ds: m.can_ds,
                has_stencil: m.has_stencil,
                mutable_format: m.mutable_format,
            });
        }
        let meta = st.tex_meta.read().ok()?.get(&res_id).copied()?;
        // Typeless depth formats with ALLOW_DEPTH_STENCIL must map to depth formats.
        let allow_dsv = (meta.flags & 0x2) != 0;
        let vk_fmt = if allow_dsv {
            match meta.dxgi_format {
                39 => vk::Format::D32_SFLOAT,
                53 => vk::Format::D16_UNORM,
                19 => vk::Format::D32_SFLOAT_S8_UINT,
                44 => vk::Format::D24_UNORM_S8_UINT,
                other => dxgi_to_vk_format(other)?,
            }
        } else {
            dxgi_to_vk_format(meta.dxgi_format)?
        };
        let (kind, depth, layers) = match meta.dimension {
            4 => (TextureKind::Tex3D, meta.depth_or_array.max(1), 1),
            3 if meta.depth_or_array > 1 => (TextureKind::Tex2DArray, 1, meta.depth_or_array),
            3 | 2 => (TextureKind::Tex2D, 1, 1),
            _ => return None,
        };
        let max_dim = meta.width.max(meta.height).max(depth).max(1);
        let max_mips = 32 - max_dim.leading_zeros();
        let mip_levels = meta.mip_levels.clamp(1, max_mips);

        let est_bytes = estimate_tex_bytes(meta.width, meta.height, depth, layers, mip_levels, vk_fmt);
        let live = st.tex_bytes_live.load(Ordering::Relaxed);
        let cap = if priority_rt {
            st.max_tex_bytes.saturating_add(256 << 20)
        } else {
            st.max_tex_bytes
        };
        if live.saturating_add(est_bytes) > cap {
            return None;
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
        let mutable_format = (can_rt || can_storage) && !is_depth_format(vk_fmt) && format_compat_class(vk_fmt) != 0;
        let desc = TextureDesc {
            kind,
            width: meta.width,
            height: meta.height,
            depth,
            mip_levels,
            array_layers: layers,
            format: vk_fmt,
            usage,
            samples,
            mutable_format,
        };
        let mut texs = st.textures.write().ok()?;
        if let Some(existing) = texs.get(&res_id) {
            return Some(TexHandle {
                tex: existing.tex.clone(),
                alt_views: existing.alt_views.clone(),
                can_sample: existing.can_sample,
                can_storage: existing.can_storage,
                can_rt: existing.can_rt,
                can_ds: existing.can_ds,
                has_stencil: existing.has_stencil,
                mutable_format: existing.mutable_format,
            });
        }
        match VulkanTexture::new(st.backend.device.clone(), &desc) {
            Ok(tex) => {
                let arc = Arc::new(tex);
                let alt_views = Arc::new(AltViews {
                    dev: st.backend.device.clone(),
                    views: Mutex::new(HashMap::new()),
                });
                st.tex_created_ok.fetch_add(1, Ordering::Relaxed);
                st.tex_bytes_live.fetch_add(est_bytes, Ordering::Relaxed);
                texs.insert(
                    res_id,
                    MirroredTex {
                        tex: arc.clone(),
                        alt_views: alt_views.clone(),
                        bytes: est_bytes,
                        can_sample,
                        can_storage,
                        can_rt,
                        can_ds,
                        has_stencil,
                        mutable_format,
                    },
                );
                Some(TexHandle {
                    tex: arc,
                    alt_views,
                    can_sample,
                    can_storage,
                    can_rt,
                    can_ds,
                    has_stencil,
                    mutable_format,
                })
            }
            Err(e) => {
                let errs = st.tex_created_err.fetch_add(1, Ordering::Relaxed);
                if errs < 8 {
                    tracing::warn!(
                        dxgi = meta.dxgi_format,
                        ?vk_fmt,
                        w = meta.width,
                        h = meta.height,
                        error = %format!("{e:#}"),
                        "[victory-vulkan] VulkanTexture::new failed"
                    );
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

    /// Copies a transient/per-draw constant buffer into `cbv_ring` (lock-free atomic cursor)
    /// and returns its 64-bit GPU `VkDeviceAddress`.
    fn stage_cbv_bda(st: &BridgeState, va: usize, len: usize) -> Option<vk::DeviceAddress> {
        let ring = st.cbv_ring.as_ref()?;
        let copy_len = len.clamp(16, 65_536);
        let aligned = copy_len.next_multiple_of(256) as u64;
        if va < 0x10000 || aligned as usize > ring.capacity / 2 {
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
        let avail = reg_end.saturating_sub(va).min(copy_len);
        if avail == 0 {
            return None;
        }
        let cap = ring.capacity as u64;
        let raw_pos = st.cbv_cursor.fetch_add(aligned, Ordering::Relaxed);
        let mut off = raw_pos % cap;
        if off + aligned > cap {
            off = 0;
        }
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
        let len = (size as usize).clamp(16, 65_536);
        let bda = stage_cbv_bda(st, address as usize, len)
            .or_else(|| translate_bda_or_import(st, address as usize, len));
        let Some(bda) = bda else {
            return;
        };
        let aligned_len = (len as u64).next_multiple_of(256);
        let mut wrote = false;
        if slot < heap.slot_count && heap.write_storage_buffer(slot, bda, aligned_len).is_ok() {
            wrote = true;
        }
        if let Some(rs) = raw_slot
            && rs < heap.slot_count
            && heap.write_storage_buffer(rs, bda, aligned_len).is_ok()
        {
            wrote = true;
        }
        if wrote {
            st.cbv_writes_ok.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Mirrors live shader-visible descriptor writes (`View::Constant`, `View::Sampler`,
    /// `View::ConsoleSampler`, `View::Shader`, `View::Unordered`) straight into
    /// `DescriptorBufferHeap` Set 0 / Set 1 (including raw twin slots for buffer/CBV views).
    pub(crate) fn on_descriptor_view(slot: u32, raw_slot: Option<u32>, view: &View) {
        let Some(st) = get() else {
            return;
        };
        let placed = crate::descriptor::host::placed_texture(view);
        let view = placed.as_ref().unwrap_or(view);
        match view {
            View::Constant(address, size) => {
                on_constant_view(slot, raw_slot, *address, *size);
            }
            View::Sampler(words) => {
                let Some(heap) = &st.samp_heap else { return };
                if slot >= heap.slot_count {
                    return;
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
            }
            View::ConsoleSampler(words) => {
                let Some(heap) = &st.samp_heap else { return };
                if slot >= heap.slot_count {
                    return;
                }
                let desc = crate::sampler::console(words, false);
                if let Some(vk_s) = get_or_create_sampler(st, &desc)
                    && heap.write_sampler(slot, vk_s).is_ok()
                {
                    st.sampler_writes_ok.fetch_add(1, Ordering::Relaxed);
                }
            }
            View::Placed(is_uav, _, _) => {
                let Some(heap) = &st.desc_heap else { return };
                if slot >= heap.slot_count {
                    return;
                }
                if let Some((addr, len)) = crate::descriptor::host::buffer_range(view) {
                    let bytes = (len as usize).max(16);
                    if let Some(bda) = translate_bda_or_import(st, addr as usize, bytes) {
                        if heap.write_storage_buffer(slot, bda, bytes as u64).is_ok() {
                            if *is_uav {
                                st.buf_uav_writes_ok.fetch_add(1, Ordering::Relaxed);
                            } else {
                                st.buf_srv_writes_ok.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        if let Some(rs) = raw_slot
                            && rs < heap.slot_count
                        {
                            let _ = heap.write_storage_buffer(rs, bda, bytes as u64);
                        }
                    }
                }
            }
            View::Shader(res_id, desc) => {
                let Some(heap) = &st.desc_heap else { return };
                if slot >= heap.slot_count {
                    return;
                }
                let buf_span = crate::descriptor::host::buffer_range(view).or_else(|| {
                    crate::resource::buffer_bytes(*res_id as _).map(|(p, l)| (p as u64, l))
                });
                if let Some((addr, len)) = buf_span {
                    let bytes = (len as usize).max(16);
                    if let Some(bda) = translate_bda_or_import(st, addr as usize, bytes) {
                        if heap.write_storage_buffer(slot, bda, bytes as u64).is_ok() {
                            st.buf_srv_writes_ok.fetch_add(1, Ordering::Relaxed);
                        }
                        if let Some(rs) = raw_slot
                            && rs < heap.slot_count
                        {
                            let _ = heap.write_storage_buffer(rs, bda, bytes as u64);
                        }
                    }
                } else if let Some(th) = materialize_texture(st, *res_id, false)
                    && th.can_sample
                {
                    let img_view = desc
                        .as_ref()
                        .and_then(|d| (d[0] != 0).then(|| dxgi_to_vk_format(d[0])).flatten())
                        .and_then(|fmt| th.view_for_format(fmt))
                        .unwrap_or(th.tex.view);
                    if heap
                        .write_sampled_image(
                            slot,
                            img_view,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        )
                        .is_ok()
                    {
                        st.tex_srv_writes_ok.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            View::Unordered(res_id, _, desc) => {
                let Some(heap) = &st.desc_heap else { return };
                if slot >= heap.slot_count {
                    return;
                }
                let buf_span = crate::descriptor::host::buffer_range(view).or_else(|| {
                    crate::resource::buffer_bytes(*res_id as _).map(|(p, l)| (p as u64, l))
                });
                if let Some((addr, len)) = buf_span {
                    let bytes = (len as usize).max(16);
                    if let Some(bda) = translate_bda_or_import(st, addr as usize, bytes) {
                        if heap.write_storage_buffer(slot, bda, bytes as u64).is_ok() {
                            st.buf_uav_writes_ok.fetch_add(1, Ordering::Relaxed);
                        }
                        if let Some(rs) = raw_slot
                            && rs < heap.slot_count
                        {
                            let _ = heap.write_storage_buffer(rs, bda, bytes as u64);
                        }
                    }
                } else if let Some(th) = materialize_texture(st, *res_id, false)
                    && th.can_storage
                {
                    let img_view = desc
                        .as_ref()
                        .and_then(|d| (d[0] != 0).then(|| dxgi_to_vk_format(d[0])).flatten())
                        .and_then(|fmt| th.view_for_format(fmt))
                        .unwrap_or(th.tex.view);
                    if heap
                        .write_storage_image(slot, img_view, vk::ImageLayout::GENERAL)
                        .is_ok()
                    {
                        st.tex_uav_writes_ok.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    }

    fn push_cmd(list_id: usize, cmd: VkCmd) {
        let Some(st) = get() else {
            return;
        };
        st.vk_cmds_recorded.fetch_add(1, Ordering::Relaxed);
        let mut lists = st.cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
        lists.entry(list_id).or_default().push(cmd);
    }

    pub(crate) fn record_clear_color(list_id: usize, res_id: usize, color: [f32; 4]) {
        if !is_active() || res_id == 0 {
            return;
        }
        push_cmd(list_id, VkCmd::ClearColor { res_id, color });
    }

    pub(crate) fn record_clear_uav_uint(list_id: usize, res_id: usize, values: [u32; 4]) {
        if !is_active() || res_id == 0 {
            return;
        }
        push_cmd(list_id, VkCmd::ClearUavUint { res_id, values });
    }

    pub(crate) fn record_clear_uav_float(list_id: usize, res_id: usize, values: [f32; 4]) {
        if !is_active() || res_id == 0 {
            return;
        }
        push_cmd(list_id, VkCmd::ClearUavFloat { res_id, values });
    }

    pub(crate) fn record_clear_depth(
        list_id: usize,
        res_id: usize,
        depth: f32,
        stencil: u32,
        clear_depth: bool,
        clear_stencil: bool,
    ) {
        if !is_active() || res_id == 0 {
            return;
        }
        push_cmd(
            list_id,
            VkCmd::ClearDepth {
                res_id,
                depth,
                stencil,
                clear_depth,
                clear_stencil,
            },
        );
    }

    pub(crate) fn record_copy_resource(list_id: usize, src_res: usize, dst_res: usize) {
        if !is_active() || src_res == 0 || dst_res == 0 || src_res == dst_res {
            return;
        }
        push_cmd(list_id, VkCmd::CopyResource { src_res, dst_res });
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
        pso_key: &str,
        root_sources: Vec<VkRootSource>,
        user_data: Vec<u32>,
        uav_textures: Vec<usize>,
        has_buf_uav: bool,
        shader_stores: bool,
        groups: [u32; 3],
    ) {
        if !is_active() || groups[0] == 0 || groups[1] == 0 || groups[2] == 0 {
            return;
        }
        push_cmd(
            list_id,
            VkCmd::Dispatch {
                pso_key: pso_key.to_owned(),
                root_sources,
                user_data,
                uav_textures,
                has_buf_uav,
                shader_stores,
                groups,
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_dispatch_indirect(
        list_id: usize,
        pso_key: &str,
        root_sources: Vec<VkRootSource>,
        user_data: Vec<u32>,
        uav_textures: Vec<usize>,
        has_buf_uav: bool,
        shader_stores: bool,
        args_va: u64,
    ) {
        if !is_active() || args_va == 0 {
            return;
        }
        push_cmd(
            list_id,
            VkCmd::DispatchIndirect {
                pso_key: pso_key.to_owned(),
                root_sources,
                user_data,
                uav_textures,
                has_buf_uav,
                shader_stores,
                args_va,
            },
        );
    }

    pub(crate) fn record_draw(list_id: usize, draw: VkDrawRecord) {
        if !is_active() {
            return;
        }
        push_cmd(list_id, VkCmd::Draw(draw));
    }

    pub(crate) fn on_list_reset(list_id: usize) {
        let Some(st) = get() else {
            return;
        };
        if let Ok(mut lists) = st.cmd_lists.lock() {
            lists.remove(&list_id);
        }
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

    fn transition_tex(
        rec: &mut CommandRecorder<'_>,
        layouts: &mut HashMap<usize, vk::ImageLayout>,
        res_id: usize,
        tex: &VulkanTexture,
        new_layout: vk::ImageLayout,
    ) {
        let old_layout = layouts
            .get(&res_id)
            .copied()
            .unwrap_or(vk::ImageLayout::UNDEFINED);
        if old_layout == new_layout {
            return;
        }
        let (src_stage, src_access) = match old_layout {
            vk::ImageLayout::UNDEFINED => (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE),
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            ),
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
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
            _ => (
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            ),
        };
        rec.image_barrier(
            tex.image,
            tex_subresource(tex),
            old_layout,
            new_layout,
            src_stage,
            src_access,
            dst_stage,
            dst_access,
        );
        layouts.insert(res_id, new_layout);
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
        let mut batch: Vec<VkCmd> = Vec::new();
        {
            let mut lists = st.cmd_lists.lock().unwrap_or_else(|e| e.into_inner());
            for &id in list_ids {
                if let Some(cmds) = lists.remove(&id) {
                    batch.extend(cmds);
                }
            }
        }
        if batch.is_empty() {
            return;
        }
        // While D3D12 co-executes commands on shared live guest RAM, never double-execute
        // guest-RAM-mutating dispatches/buffer-copies from Vulkan unless Vulkan owns execution
        // (`VICTORY_VK_BYPASS_D3D12=1`) or `VICTORY_VK_EXEC_COMPUTE=1` is explicitly set.
        let allow_host_writes = st.bypass_d3d12 || st.exec_shadow_compute;
        let Ok(mut ring_guard) = st.cmd_ring.lock() else {
            return;
        };
        let Some(rs) = ring_guard.as_mut() else {
            return;
        };
        let mut rec = match rs.ring.begin() {
            Ok(r) => r,
            Err(e) => {
                static ERR: AtomicU64 = AtomicU64::new(0);
                if ERR.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan] CommandRing::begin failed");
                }
                return;
            }
        };
        let layouts = &mut rs.tex_layouts;
        let vb_staging = rs.vb_staging.as_ref();
        let vb_cursor = &mut rs.vb_cursor;
        let batch_len = batch.len();
        let mut batch_exec_psos: Vec<String> = Vec::new();
        let log_big_batch = batch_len >= 25;
        let mut recorded_gpu_work = false;

        for cmd in batch {
            match cmd {
                VkCmd::ClearColor { res_id, color } => {
                    if let Some(th) = materialize_texture(st, res_id, true)
                        && th.can_rt
                    {
                        transition_tex(
                            &mut rec,
                            layouts,
                            res_id,
                            &th.tex,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        );
                        let area = vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: th.tex.width,
                                height: th.tex.height,
                            },
                        };
                        rec.begin_rendering(
                            area,
                            &[ColorAttachment::clear(th.tex.view, color)],
                            None,
                        );
                        rec.end_rendering();
                        if th.can_sample {
                            transition_tex(
                                &mut rec,
                                layouts,
                                res_id,
                                &th.tex,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            );
                        }
                        st.last_rendered_rt.store(res_id, Ordering::Relaxed);
                        st.vk_clears_ok.fetch_add(1, Ordering::Relaxed);
                        recorded_gpu_work = true;
                    }
                }
                VkCmd::ClearUavUint { res_id, values } => {
                    if let Some(th) = materialize_texture(st, res_id, false)
                        && !is_depth_format(th.tex.format)
                    {
                        transition_tex(
                            &mut rec,
                            layouts,
                            res_id,
                            &th.tex,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        );
                        let sub = vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(th.tex.mip_levels)
                            .layer_count(th.tex.array_layers);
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
                            transition_tex(
                                &mut rec,
                                layouts,
                                res_id,
                                &th.tex,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            );
                        }
                        st.vk_clears_ok.fetch_add(1, Ordering::Relaxed);
                        recorded_gpu_work = true;
                    }
                }
                VkCmd::ClearUavFloat { res_id, values } => {
                    if let Some(th) = materialize_texture(st, res_id, false)
                        && !is_depth_format(th.tex.format)
                    {
                        transition_tex(
                            &mut rec,
                            layouts,
                            res_id,
                            &th.tex,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        );
                        let sub = vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(th.tex.mip_levels)
                            .layer_count(th.tex.array_layers);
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
                            transition_tex(
                                &mut rec,
                                layouts,
                                res_id,
                                &th.tex,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            );
                        }
                        st.vk_clears_ok.fetch_add(1, Ordering::Relaxed);
                        recorded_gpu_work = true;
                    }
                }
                VkCmd::ClearDepth {
                    res_id,
                    depth,
                    stencil,
                    clear_depth,
                    clear_stencil,
                } => {
                    if let Some(th) = materialize_texture(st, res_id, true)
                        && th.can_ds
                        && (clear_depth || clear_stencil)
                    {
                        transition_tex(
                            &mut rec,
                            layouts,
                            res_id,
                            &th.tex,
                            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        );
                        let area = vk::Rect2D {
                            offset: vk::Offset2D { x: 0, y: 0 },
                            extent: vk::Extent2D {
                                width: th.tex.width,
                                height: th.tex.height,
                            },
                        };
                        let att = DepthAttachment {
                            view: th.tex.view,
                            load_op: vk::AttachmentLoadOp::CLEAR,
                            store_op: vk::AttachmentStoreOp::STORE,
                            clear_depth: depth,
                            clear_stencil: stencil,
                            has_stencil: th.has_stencil && clear_stencil,
                        };
                        rec.begin_rendering(area, &[], Some(&att));
                        rec.end_rendering();
                        st.vk_clears_ok.fetch_add(1, Ordering::Relaxed);
                        recorded_gpu_work = true;
                    }
                }
                VkCmd::CopyResource { src_res, dst_res } => {
                    if let (Some(src), Some(dst)) = (
                        materialize_texture(st, src_res, true),
                        materialize_texture(st, dst_res, true),
                    ) && src.tex.width == dst.tex.width
                        && src.tex.height == dst.tex.height
                        && src.tex.format == dst.tex.format
                        && is_depth_format(src.tex.format) == is_depth_format(dst.tex.format)
                    {
                        transition_tex(
                            &mut rec,
                            layouts,
                            src_res,
                            &src.tex,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        );
                        transition_tex(
                            &mut rec,
                            layouts,
                            dst_res,
                            &dst.tex,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        );
                        let aspect = if is_depth_format(src.tex.format) {
                            vk::ImageAspectFlags::DEPTH
                        } else {
                            vk::ImageAspectFlags::COLOR
                        };
                        let region = vk::ImageCopy::default()
                            .src_subresource(
                                vk::ImageSubresourceLayers::default()
                                    .aspect_mask(aspect)
                                    .layer_count(1),
                            )
                            .dst_subresource(
                                vk::ImageSubresourceLayers::default()
                                    .aspect_mask(aspect)
                                    .layer_count(1),
                            )
                            .extent(vk::Extent3D {
                                width: src.tex.width,
                                height: src.tex.height,
                                depth: 1,
                            });
                        rec.copy_image(
                            src.tex.image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            dst.tex.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[region],
                        );
                        if src.can_sample {
                            transition_tex(
                                &mut rec,
                                layouts,
                                src_res,
                                &src.tex,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            );
                        }
                        if dst.can_sample {
                            transition_tex(
                                &mut rec,
                                layouts,
                                dst_res,
                                &dst.tex,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            );
                        }
                        st.vk_copies_ok.fetch_add(1, Ordering::Relaxed);
                        recorded_gpu_work = true;
                    }
                }
                VkCmd::CopyBuffer {
                    src_va,
                    dst_va,
                    size,
                } => {
                    if allow_host_writes
                        && let (Some((sb, so)), Some((db, doff))) = (
                            translate_buffer_or_import(st, src_va as usize, size as usize),
                            translate_buffer_or_import(st, dst_va as usize, size as usize),
                        )
                    {
                        rec.copy_buffer(sb, so, db, doff, size);
                        rec.memory_barrier(
                            vk::PipelineStageFlags2::TRANSFER,
                            vk::AccessFlags2::TRANSFER_WRITE,
                            vk::PipelineStageFlags2::ALL_COMMANDS,
                            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                        );
                        st.vk_copies_ok.fetch_add(1, Ordering::Relaxed);
                        recorded_gpu_work = true;
                    }
                }
                VkCmd::Dispatch {
                    pso_key,
                    root_sources,
                    user_data,
                    uav_textures,
                    has_buf_uav,
                    shader_stores,
                    groups,
                } => {
                    let full_key = format!("cs:{pso_key}");
                    let pso_entry = st.pipelines.read().ok().and_then(|r| {
                        r.get(&full_key).map(|c| {
                            (
                                c.pso.clone(),
                                c.root_desc_count,
                                c.has_root_uav,
                                c.uses_raw_memory,
                                c.uses_rt_table,
                            )
                        })
                    });
                    let Some((pso, req_rds, has_root_uav, uses_raw_memory, uses_rt_table)) = pso_entry else {
                        st.skip_disp_pso.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    if uses_rt_table || uses_raw_memory {
                        st.skip_disp_bda.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let mut bdas = Vec::with_capacity(req_rds);
                    let mut all_bdas_ok = root_sources.len() >= req_rds;
                    if all_bdas_ok {
                        for &src in root_sources.iter().take(req_rds) {
                            if let Some(bda) = resolve_root_source(st, src) {
                                bdas.push(bda);
                            } else {
                                all_bdas_ok = false;
                                break;
                            }
                        }
                    }
                    if !all_bdas_ok {
                        st.skip_disp_bda.fetch_add(1, Ordering::Relaxed);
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
                        let mut uav_handles = Vec::with_capacity(uav_textures.len());
                        for &tid in &uav_textures {
                            if let Some(th) = materialize_texture(st, tid, true) {
                                transition_tex(
                                    &mut rec,
                                    layouts,
                                    tid,
                                    &th.tex,
                                    vk::ImageLayout::GENERAL,
                                );
                                uav_handles.push((tid, th));
                            }
                        }
                        rec.bind_compute_pipeline(&pso);
                        let mut ud_pad = [0u32; 64];
                        let ud = fit_user_data(&pso, bdas.len(), &user_data, &mut ud_pad);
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
                            rec.dispatch(groups[0], groups[1], groups[2]);
                            rec.memory_barrier(
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_WRITE,
                                vk::PipelineStageFlags2::ALL_COMMANDS,
                                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                            );
                            st.vk_dispatches_exec.fetch_add(1, Ordering::Relaxed);
                            if log_big_batch && batch_exec_psos.len() < 16 {
                                batch_exec_psos.push(format!("cs:{pso_key}@{groups:?}"));
                            }
                            recorded_gpu_work = true;
                        }
                        for (tid, th) in &uav_handles {
                            if th.can_sample {
                                transition_tex(
                                    &mut rec,
                                    layouts,
                                    *tid,
                                    &th.tex,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                );
                            }
                        }
                    }
                }
                VkCmd::DispatchIndirect {
                    pso_key,
                    root_sources,
                    user_data,
                    uav_textures,
                    has_buf_uav,
                    shader_stores,
                    args_va,
                } => {
                    let full_key = format!("cs:{pso_key}");
                    let pso_entry = st.pipelines.read().ok().and_then(|r| {
                        r.get(&full_key).map(|c| {
                            (
                                c.pso.clone(),
                                c.root_desc_count,
                                c.has_root_uav,
                                c.uses_raw_memory,
                                c.uses_rt_table,
                            )
                        })
                    });
                    let Some((pso, req_rds, has_root_uav, uses_raw_memory, uses_rt_table)) = pso_entry else {
                        st.skip_disp_pso.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    if uses_rt_table || uses_raw_memory {
                        st.skip_disp_bda.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let mut bdas = Vec::with_capacity(req_rds);
                    let mut all_bdas_ok = root_sources.len() >= req_rds;
                    if all_bdas_ok {
                        for &src in root_sources.iter().take(req_rds) {
                            if let Some(bda) = resolve_root_source(st, src) {
                                bdas.push(bda);
                            } else {
                                all_bdas_ok = false;
                                break;
                            }
                        }
                    }
                    if !all_bdas_ok {
                        st.skip_disp_bda.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let Some((arg_buf, arg_off)) =
                        translate_buffer_or_import(st, args_va as usize, 12)
                    else {
                        st.skip_disp_bda.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    st.vk_dispatches_ready.fetch_add(1, Ordering::Relaxed);
                    let safe_image_only =
                        !shader_stores && !has_root_uav && !has_buf_uav && !uses_raw_memory;
                    if (allow_host_writes || safe_image_only)
                        && let (Some(res_heap), Some(samp_heap)) = (&st.desc_heap, &st.samp_heap)
                    {
                        let mut uav_handles = Vec::with_capacity(uav_textures.len());
                        for &tid in &uav_textures {
                            if let Some(th) = materialize_texture(st, tid, true) {
                                transition_tex(
                                    &mut rec,
                                    layouts,
                                    tid,
                                    &th.tex,
                                    vk::ImageLayout::GENERAL,
                                );
                                uav_handles.push((tid, th));
                            }
                        }
                        rec.bind_compute_pipeline(&pso);
                        let mut ud_pad = [0u32; 64];
                        let ud = fit_user_data(&pso, bdas.len(), &user_data, &mut ud_pad);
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
                            rec.dispatch_indirect(arg_buf, arg_off);
                            rec.memory_barrier(
                                vk::PipelineStageFlags2::COMPUTE_SHADER,
                                vk::AccessFlags2::SHADER_WRITE,
                                vk::PipelineStageFlags2::ALL_COMMANDS,
                                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                            );
                            st.vk_dispatches_exec.fetch_add(1, Ordering::Relaxed);
                            if log_big_batch && batch_exec_psos.len() < 16 {
                                batch_exec_psos.push(format!("cs_ind:{pso_key}"));
                            }
                            recorded_gpu_work = true;
                        }
                        for (tid, th) in &uav_handles {
                            if th.can_sample {
                                transition_tex(
                                    &mut rec,
                                    layouts,
                                    *tid,
                                    &th.tex,
                                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                                );
                            }
                        }
                    }
                }
                VkCmd::Draw(d) => {
                    let prefix = if d.is_mesh { "ms" } else { "vs" };
                    let full_key = format!("{prefix}:{}", d.pso_key);
                    let cached = st.pipelines.read().ok().and_then(|r| {
                        r.get(&full_key).map(|c| {
                            (
                                c.pso.clone(),
                                c.color_formats.clone(),
                                c.depth_format,
                                c.vertex_binding_slots.clone(),
                                c.root_desc_count,
                                c.has_root_uav,
                                c.uses_raw_memory,
                                c.uses_rt_table,
                            )
                        })
                    });
                    let Some((
                        pso,
                        color_fmts,
                        depth_fmt,
                        vb_slots,
                        req_rds,
                        has_root_uav,
                        uses_raw_memory,
                        uses_rt_table,
                    )) = cached
                    else {
                        st.skip_draw_pso.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    if uses_rt_table || uses_raw_memory {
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
                    if d.targets.len() < color_fmts.len() {
                        st.skip_draw_rt.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let want_depth = depth_fmt != vk::Format::UNDEFINED;
                    if want_depth && d.depth == 0 {
                        st.skip_draw_rt.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    let mut color_handles = Vec::with_capacity(color_fmts.len());
                    let mut att_ok = true;
                    for (i, &tid) in d.targets.iter().take(color_fmts.len()).enumerate() {
                        if let Some(th) = materialize_texture(st, tid, true)
                            && th.can_rt
                            && let Some(view) = th.view_for_format(color_fmts[i])
                        {
                            color_handles.push((tid, th, view));
                        } else {
                            att_ok = false;
                            break;
                        }
                    }
                    let depth_handle = if want_depth {
                        if let Some(dh) = materialize_texture(st, d.depth, true)
                            && dh.can_ds
                            && dh.tex.format == depth_fmt
                        {
                            Some((d.depth, dh))
                        } else {
                            att_ok = false;
                            None
                        }
                    } else {
                        None
                    };
                    if !att_ok || (color_handles.is_empty() && depth_handle.is_none()) {
                        st.skip_draw_rt.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }

                    // Translate all required root BDAs (auto-importing committed host pages on demand).
                    let mut bdas = Vec::with_capacity(req_rds);
                    let mut bdas_ok = d.root_sources.len() >= req_rds;
                    if bdas_ok {
                        for &src in d.root_sources.iter().take(req_rds) {
                            if let Some(bda) = resolve_root_source(st, src) {
                                bdas.push(bda);
                            } else {
                                bdas_ok = false;
                                break;
                            }
                        }
                    }
                    if !bdas_ok {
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
                    let mut bound_vbs: Vec<(u32, vk::Buffer, u64, u64)> = Vec::new();
                    let mut vb_ok = true;
                    for &slot in &vb_slots {
                        if let Some(&(_, va, sz, stride)) =
                            d.vertex_vas.iter().find(|&&(s, _, _, _)| s == slot)
                            && let Some((buf, off)) =
                                translate_buffer_or_import(st, va as usize, sz.max(16) as usize)
                                    .or_else(|| {
                                        stage_transient_buffer(
                                            vb_staging,
                                            vb_cursor,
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
                                translate_buffer_or_import(st, va as usize, sz.max(4) as usize)
                                    .or_else(|| {
                                        stage_transient_buffer(
                                            vb_staging,
                                            vb_cursor,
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

                    // Transition all color + depth attachments to optimal attachment layouts.
                    let mut draw_uav_handles = Vec::new();
                    for &tid in &d.uav_textures {
                        if !color_handles.iter().any(|(c, _, _)| *c == tid)
                            && depth_handle.as_ref().is_none_or(|(did, _)| *did != tid)
                            && let Some(th) = materialize_texture(st, tid, false)
                        {
                            transition_tex(
                                &mut rec,
                                layouts,
                                tid,
                                &th.tex,
                                vk::ImageLayout::GENERAL,
                            );
                            draw_uav_handles.push((tid, th));
                        }
                    }
                    let (mut area_w, mut area_h) = (u32::MAX, u32::MAX);
                    for &(tid, ref th, _) in &color_handles {
                        transition_tex(
                            &mut rec,
                            layouts,
                            tid,
                            &th.tex,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        );
                        area_w = area_w.min(th.tex.width);
                        area_h = area_h.min(th.tex.height);
                    }
                    if let Some((did, ref dh)) = depth_handle {
                        transition_tex(
                            &mut rec,
                            layouts,
                            did,
                            &dh.tex,
                            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        );
                        area_w = area_w.min(dh.tex.width);
                        area_h = area_h.min(dh.tex.height);
                    }
                    if area_w == 0 || area_h == 0 || area_w == u32::MAX {
                        continue;
                    }
                    let area = vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: area_w,
                            height: area_h,
                        },
                    };
                    let color_atts: Vec<ColorAttachment> = color_handles
                        .iter()
                        .map(|(_, _, view)| ColorAttachment::load(*view))
                        .collect();
                    let depth_att = depth_handle
                        .as_ref()
                        .map(|(_, dh)| DepthAttachment::load(dh.tex.view, dh.has_stencil));

                    rec.begin_rendering(area, &color_atts, depth_att.as_ref());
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
                    rec.set_viewport(vp);
                    rec.set_scissor(sc);
                    if let Some(blend) = d.blend {
                        rec.set_blend_constants(blend);
                    }
                    if let Some(sref) = d.stencil {
                        rec.set_stencil_reference(sref);
                    }
                    rec.bind_graphics_pipeline(&pso);
                    let stages = pso.push_constant_stages;
                    let mut ud_pad = [0u32; 64];
                    let ud = fit_user_data(&pso, bdas.len(), &d.user_data, &mut ud_pad);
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
                        for (slot, buf, off, stride) in bound_vbs {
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
                                let req = (stride as usize).saturating_mul(max_count.max(1) as usize).max(16);
                                if let Some((ab, ao)) = translate_buffer_or_import(st, args_va as usize, req) {
                                    if let Some(cva) = count_va {
                                        if let Some((cb, co)) = translate_buffer_or_import(st, cva as usize, 4) {
                                            rec.draw_indirect_count(ab, ao, cb, co, max_count, stride);
                                            st.vk_draws_ok.fetch_add(1, Ordering::Relaxed);
                                            recorded_gpu_work = true;
                                        }
                                    } else {
                                        rec.draw_indirect(ab, ao, max_count, stride);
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
                                let req = (stride as usize).saturating_mul(max_count.max(1) as usize).max(20);
                                if let Some((ab, ao)) = translate_buffer_or_import(st, args_va as usize, req) {
                                    if let Some(cva) = count_va {
                                        if let Some((cb, co)) = translate_buffer_or_import(st, cva as usize, 4) {
                                            rec.draw_indexed_indirect_count(ab, ao, cb, co, max_count, stride);
                                            st.vk_draws_ok.fetch_add(1, Ordering::Relaxed);
                                            recorded_gpu_work = true;
                                        }
                                    } else {
                                        rec.draw_indexed_indirect(ab, ao, max_count, stride);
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
                                let req = (stride as usize).saturating_mul(max_count.max(1) as usize).max(12);
                                if let Some((ab, ao)) = translate_buffer_or_import(st, args_va as usize, req) {
                                    let ok = if let Some(cva) = count_va {
                                        translate_buffer_or_import(st, cva as usize, 4).is_some_and(
                                            |(cb, co)| {
                                                rec.draw_mesh_tasks_indirect_count(
                                                    ab, ao, cb, co, max_count, stride,
                                                )
                                                .is_ok()
                                            },
                                        )
                                    } else {
                                        rec.draw_mesh_tasks_indirect(ab, ao, max_count, stride).is_ok()
                                    };
                                    if ok {
                                        st.vk_mesh_draws_ok.fetch_add(1, Ordering::Relaxed);
                                        recorded_gpu_work = true;
                                    }
                                }
                            }
                        }
                        if log_big_batch && batch_exec_psos.len() < 16 {
                            batch_exec_psos.push(format!("{prefix}:{}", d.pso_key));
                        }
                        if let Some(&(first_rt, _, _)) = color_handles.first() {
                            st.last_rendered_rt.store(first_rt, Ordering::Relaxed);
                        }
                        static DRAW_LOGGED: AtomicU64 = AtomicU64::new(0);
                        if DRAW_LOGGED.fetch_add(1, Ordering::Relaxed) < 8 {
                            let rts: Vec<String> = color_handles
                                .iter()
                                .map(|(tid, th, _)| {
                                    format!("{tid:#x}({}x{:?})", th.tex.width, th.tex.format)
                                })
                                .collect();
                            tracing::info!(
                                pso = %d.pso_key,
                                ?rts,
                                vp = ?d.viewport,
                                kind = ?d.kind,
                                uavs = d.uav_textures.len(),
                                "[victory-vulkan] draw sample"
                            );
                        }
                    }
                    rec.end_rendering();
                    // Transition sampleable color attachments and UAV textures back to
                    // SHADER_READ_ONLY_OPTIMAL so subsequent bindless passes sample cleanly.
                    for &(tid, ref th, _) in &color_handles {
                        if th.can_sample {
                            transition_tex(
                                &mut rec,
                                layouts,
                                tid,
                                &th.tex,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            );
                        }
                    }
                    for (tid, th) in &draw_uav_handles {
                        if th.can_sample {
                            transition_tex(
                                &mut rec,
                                layouts,
                                *tid,
                                &th.tex,
                                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                            );
                        }
                    }
                }
            }
        }

        if recorded_gpu_work {
            if log_big_batch {
                static BIG_LOG: AtomicU64 = AtomicU64::new(0);
                if BIG_LOG.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::info!(
                        batch_len,
                        exec = ?batch_exec_psos,
                        "[victory-vulkan] submitting 3D batch"
                    );
                }
            }
            match rec.submit() {
                Ok(_) => {
                    st.cmd_submits_ok.fetch_add(1, Ordering::Relaxed);
                }
                Err(e) => {
                    static ERR: AtomicU64 = AtomicU64::new(0);
                    if ERR.fetch_add(1, Ordering::Relaxed) < 8 {
                        tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan] CommandRecorder::submit failed");
                    }
                }
            }
        }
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
        if PRESENT_LOGGED.fetch_add(1, Ordering::Relaxed) < 6 {
            tracing::info!(
                frame,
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
        let Ok(mut rec) = rs.ring.begin() else {
            return false;
        };
        let sc_sub = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);

        if let Some(comp) = comp_guard.as_mut()
            && (base_tex.is_some() || over_tex.is_some())
        {
            if let Some(ref b) = base_tex {
                transition_tex(
                    &mut rec,
                    &mut rs.tex_layouts,
                    src_id,
                    b,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            }
            if let Some(ref o) = over_tex {
                transition_tex(
                    &mut rec,
                    &mut rs.tex_layouts,
                    overlay_res_id,
                    o,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                );
            }
            rec.image_barrier(
                acq.image,
                sc_sub,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
            comp.compose(
                &mut rec,
                acq.view,
                acq.extent,
                base_tex.as_ref().map(|t| t.view),
                base_rect,
                over_tex.as_ref().map(|t| t.view),
                over_rect,
            );
            rec.image_barrier(
                acq.image,
                sc_sub,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                vk::AccessFlags2::NONE,
            );
        } else {
            rec.image_barrier(
                acq.image,
                sc_sub,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
            rec.begin_rendering(
                vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: acq.extent,
                },
                &[ColorAttachment::clear(acq.view, [0.05, 0.08, 0.14, 1.0])],
                None,
            );
            rec.end_rendering();
            rec.image_barrier(
                acq.image,
                sc_sub,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                vk::AccessFlags2::NONE,
            );
        }

        if rec
            .submit_with_semaphores(
                Some((
                    acq.image_available,
                    vk::PipelineStageFlags2::TRANSFER
                        | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                )),
                Some((acq.render_finished, vk::PipelineStageFlags2::ALL_COMMANDS)),
            )
            .is_ok()
        {
            st.cmd_submits_ok.fetch_add(1, Ordering::Relaxed);
            match sc.present(acq.image_index, acq.render_finished) {
                Ok(suboptimal) => {
                    st.vk_presents_ok.fetch_add(1, Ordering::Relaxed);
                    if suboptimal {
                        let _ = sc.recreate(width.max(64), height.max(64));
                    }
                    drop(ring_guard);
                    drop(sc_guard);
                    on_frame_presented(frame);
                    return true;
                }
                Err(_) => {
                    let _ = sc.recreate(width.max(64), height.max(64));
                }
            }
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

        // Periodically persist driver VkPipelineCache every 30 s.
        let last_save = st.last_cache_save_ms.load(Ordering::Relaxed);
        if now >= last_save + 30_000
            && st
                .last_cache_save_ms
                .compare_exchange(last_save, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            && let (Some(dir), Some(cache)) = (&st.cache_dir, &st.pipeline_cache)
        {
            let _ = cache.save_to_file(&dir.join("vk-pipeline-cache.bin"));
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
        let tex_live = st.textures.read().map_or(0, |t| t.len());
        let tex_mb = st.tex_bytes_live.load(Ordering::Relaxed) >> 20;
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
        let skip_disp_pso = st.skip_disp_pso.load(Ordering::Relaxed);
        let skip_disp_bda = st.skip_disp_bda.load(Ordering::Relaxed);
        let vram = st.backend.device.vram.stats();
        let hwnd_surface = st.hwnd_surface_ok.load(Ordering::Relaxed);
        let unique_samplers = st.sampler_cache.lock().map_or(0, |c| c.len());
        tracing::info!(
            frame,
            mode = ?mode(),
            shaders_ok = s_ok,
            shaders_err = s_err,
            vk_modules_ok = m_ok,
            vk_modules_err = m_err,
            spv_cache_hits = hits,
            pso_cs = %format!("{p_cs_ok}/{}", p_cs_ok + p_cs_err),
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
            tex_live,
            tex_mb,
            vram_blocks = vram.block_count,
            vram_res_mb = vram.total_block_bytes >> 20,
            vram_used_mb = vram.used_bytes >> 20,
            tex_uploads,
            cbv_writes = cbv_ok,
            sampler_writes = samp_ok,
            unique_samplers,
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
            vk_disp_ready,
            vk_disp_exec,
            vk_presents,
            skip_draw = %format!("pso={skip_draw_pso},rt={skip_draw_rt},bda={skip_draw_bda},vb={skip_draw_vb}"),
            skip_disp = %format!("pso={skip_disp_pso},bda={skip_disp_bda}"),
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
        StridesTable,
        ViewAddressesTable,
        MemoryDirectory,
        ScratchNull,
    }

    pub(crate) struct VkDrawRecord {
        pub(crate) pso_key: String,
        pub(crate) is_mesh: bool,
        pub(crate) targets: Vec<usize>,
        pub(crate) depth: usize,
        pub(crate) viewport: Option<[f32; 6]>,
        pub(crate) scissor: Option<[i32; 4]>,
        pub(crate) blend: Option<[f32; 4]>,
        pub(crate) stencil: Option<u32>,
        pub(crate) root_sources: Vec<VkRootSource>,
        pub(crate) user_data: Vec<u32>,
        pub(crate) uav_textures: Vec<usize>,
        pub(crate) vertex_vas: Vec<(u32, u64, u32, u32)>,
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
    pub(crate) fn on_shader_translated(_hash: &str, _stage: &str, _dxil_bytes: &[u8]) {}
    pub(crate) fn on_compute_pipeline(_key: &str, _cs: &HostShader) {}
    pub(crate) fn on_mesh_pipeline(
        _key: &str,
        _ms: &HostShader,
        _ms_dxil: &[u8],
        _ps: Option<(&HostShader, &[u8])>,
        _g: &GraphicsState,
    ) {
    }
    pub(crate) fn on_graphics_pipeline(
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
        _row_pitch: u32,
        _rows: u32,
    ) {
    }
    pub(crate) fn on_window_ready(_hwnd: *mut c_void, _width: u32, _height: u32) {}
    pub(crate) fn on_descriptor_view(_slot: u32, _raw_slot: Option<u32>, _view: &View) {}
    pub(crate) fn on_constant_view(_slot: u32, _raw_slot: Option<u32>, _address: u64, _size: u32) {}
    pub(crate) fn on_strides_heap_created(_count: u32) {}
    pub(crate) fn on_stride_written(_index: u32, _word: u32) {}
    pub(crate) fn on_view_address_written(_index: u32, _address: u64) {}
    pub(crate) fn on_host_memory_placed(_start: u64, _len: u64) {}
    pub(crate) fn on_host_memory_freeing(_at: usize, _len: usize) {}
    pub(crate) fn record_clear_color(_list_id: usize, _res_id: usize, _color: [f32; 4]) {}
    pub(crate) fn record_clear_uav_uint(_list_id: usize, _res_id: usize, _values: [u32; 4]) {}
    pub(crate) fn record_clear_uav_float(_list_id: usize, _res_id: usize, _values: [f32; 4]) {}
    pub(crate) fn record_clear_depth(
        _list_id: usize,
        _res_id: usize,
        _depth: f32,
        _stencil: u32,
        _clear_depth: bool,
        _clear_stencil: bool,
    ) {
    }
    pub(crate) fn record_copy_resource(_list_id: usize, _src_res: usize, _dst_res: usize) {}
    pub(crate) fn record_copy_buffer(_list_id: usize, _src_va: u64, _dst_va: u64, _size: u64) {}
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_dispatch(
        _list_id: usize,
        _pso_key: &str,
        _root_sources: Vec<VkRootSource>,
        _user_data: Vec<u32>,
        _uav_textures: Vec<usize>,
        _has_buf_uav: bool,
        _shader_stores: bool,
        _groups: [u32; 3],
    ) {
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_dispatch_indirect(
        _list_id: usize,
        _pso_key: &str,
        _root_sources: Vec<VkRootSource>,
        _user_data: Vec<u32>,
        _uav_textures: Vec<usize>,
        _has_buf_uav: bool,
        _shader_stores: bool,
        _args_va: u64,
    ) {
    }
    pub(crate) fn record_draw(_list_id: usize, _draw: VkDrawRecord) {}
    pub(crate) fn on_list_reset(_list_id: usize) {}
    pub(crate) fn on_lists_submitted(_list_ids: &[usize]) {}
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
}

pub(crate) use imp::{
    VkDrawKind, VkDrawRecord, VkRootSource, bypass_d3d12, init, is_active, is_native_vulkan,
    on_compute_pipeline, on_constant_view, on_descriptor_view, on_frame_presented, on_graphics_pipeline,
    on_host_memory_freeing, on_host_memory_placed, on_list_reset, on_lists_submitted,
    on_mesh_pipeline, on_shader_translated, on_stride_written, on_strides_heap_created,
    on_texture_created, on_texture_released, on_texture_uploaded, on_view_address_written,
    on_window_ready, present_native_frame, record_clear_color, record_clear_depth,
    record_clear_uav_float, record_clear_uav_uint, record_copy_buffer, record_copy_resource,
    record_dispatch, record_dispatch_indirect, record_draw,
};
