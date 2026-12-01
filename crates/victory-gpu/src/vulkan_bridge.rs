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
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
    use std::sync::mpsc::{SyncSender, sync_channel};
    use std::sync::{Arc, Mutex, OnceLock, RwLock};
    use std::time::Instant;

    use victory_shader::emit::{HostShader, StaticSampler};
    use victory_vulkan::{
        CommandRing, ComputePipelineCreate, DescriptorBufferHeap, DxilConverter, GeometryStage,
        GpuBackend, GraphicsPipelineCreate, GraphicsPipelineState, HostImportRegion, PipelineCache,
        ResourceClass, StaticSamplerDesc, TextureDesc, TextureKind, VictoryAbiSpec,
        VictoryRootDescriptor, VulkanBackend, VulkanPipeline, VulkanSwapchain, VulkanTexture,
        dxgi_to_vk_format, has_stencil_aspect, is_depth_format, shader::create_shader_module, vk,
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
        },
        Graphics {
            key: String,
            is_mesh: bool,
            first_dxil: Vec<u8>,
            first_spec: VictoryAbiSpec,
            ps: Option<(Vec<u8>, VictoryAbiSpec)>,
            samplers: Vec<StaticSamplerDesc>,
            state: GraphicsPipelineState,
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

    struct MirroredTex {
        tex: Arc<VulkanTexture>,
        bytes: u64,
        can_sample: bool,
        can_storage: bool,
    }

    struct BridgeState {
        backend: VulkanBackend,
        desc_heap: Option<DescriptorBufferHeap>,
        samp_heap: Option<DescriptorBufferHeap>,
        pipeline_cache: Option<PipelineCache>,
        cmd_ring: Mutex<Option<CommandRing>>,
        swapchain: Mutex<Option<VulkanSwapchain>>,
        pso_fast_tx: Option<SyncSender<PsoJob>>,
        pso_slow_tx: Option<SyncSender<PsoJob>>,
        cache_dir: Option<PathBuf>,
        max_host_bytes: u64,
        max_tex_bytes: u64,
        seen_shaders: Mutex<HashSet<String>>,
        seen_psos: Mutex<HashSet<String>>,
        /// Live retained `VulkanPipeline` registry ready for `CommandRecorder` execution.
        pipelines: RwLock<HashMap<String, Arc<VulkanPipeline>>>,
        /// Live zero-copy `VK_EXT_external_memory_host` regions keyed by aligned guest base.
        regions: Mutex<HashMap<usize, (usize, Arc<HostImportRegion>)>>,
        /// Deduplicated `VkSampler` cache keyed by raw D3D12 sampler words (avoids 4K sampler limit).
        sampler_cache: Mutex<HashMap<[u32; 13], vk::Sampler>>,
        /// Lightweight texture metadata registered on `hand_out_resource` (zero VRAM until bound).
        tex_meta: RwLock<HashMap<usize, RawTexMeta>>,
        /// Lazily materialized real `VulkanTexture`s keyed by guest resource pointer.
        textures: RwLock<HashMap<usize, MirroredTex>>,
        next_desc_slot: AtomicU32,
        hwnd_surface_ok: AtomicBool,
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
        desc_writes_ok: AtomicU64,
        cbv_writes_ok: AtomicU64,
        sampler_writes_ok: AtomicU64,
        tex_srv_writes_ok: AtomicU64,
        tex_uav_writes_ok: AtomicU64,
        buf_srv_writes_ok: AtomicU64,
        buf_uav_writes_ok: AtomicU64,
        cmd_submits_ok: AtomicU64,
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
                            match DescriptorBufferHeap::new(backend.device.clone(), ty, 65_536) {
                                Ok(h) => Some(h),
                                Err(e) => {
                                    tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan] Resource DescriptorBufferHeap init failed");
                                    None
                                }
                            }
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
                        let cmd_ring = CommandRing::with_slots(backend.device.clone(), 3).ok();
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
                            desc_stride = c.max_resource_descriptor_size,
                            mesh_shader = c.has_mesh_shader,
                            dyn_render = c.has_dynamic_rendering,
                            win32_surf = c.has_win32_surface,
                            cmd_ring_slots = cmd_ring.as_ref().map_or(0, CommandRing::slot_count),
                            dxil_spirv = %format!("{maj}.{min}.{pat}"),
                            max_host_mb = max_mb,
                            max_tex_mb,
                            "[victory-vulkan] initialized native Vulkan bridge"
                        );
                        let (pso_fast_tx, pso_fast_rx) = sync_channel::<PsoJob>(2048);
                        let (pso_slow_tx, pso_slow_rx) = sync_channel::<PsoJob>(512);
                        let _ = std::thread::Builder::new()
                            .name("victory-vk-pso-fast".into())
                            .spawn(move || {
                                for job in pso_fast_rx {
                                    run_pso_job(job);
                                }
                            });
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
                            pso_fast_tx: Some(pso_fast_tx),
                            pso_slow_tx: Some(pso_slow_tx),
                            cache_dir,
                            max_host_bytes: max_mb << 20,
                            max_tex_bytes: max_tex_mb << 20,
                            seen_shaders: Mutex::new(HashSet::new()),
                            seen_psos: Mutex::new(HashSet::new()),
                            pipelines: RwLock::new(HashMap::new()),
                            regions: Mutex::new(HashMap::new()),
                            sampler_cache: Mutex::new(HashMap::new()),
                            tex_meta: RwLock::new(HashMap::new()),
                            textures: RwLock::new(HashMap::new()),
                            next_desc_slot: AtomicU32::new(0),
                            hwnd_surface_ok: AtomicBool::new(false),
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
                            desc_writes_ok: AtomicU64::new(0),
                            cbv_writes_ok: AtomicU64::new(0),
                            sampler_writes_ok: AtomicU64::new(0),
                            tex_srv_writes_ok: AtomicU64::new(0),
                            tex_uav_writes_ok: AtomicU64::new(0),
                            buf_srv_writes_ok: AtomicU64::new(0),
                            buf_uav_writes_ok: AtomicU64::new(0),
                            cmd_submits_ok: AtomicU64::new(0),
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

    pub(crate) fn init() {
        let _ = get();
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
                    let off = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                        let o = running_off[slot];
                        running_off[slot] = o.saturating_add(16);
                        o
                    } else {
                        running_off[slot] = e.AlignedByteOffset.saturating_add(16);
                        e.AlignedByteOffset
                    };
                    vk::VertexInputAttributeDescription::default()
                        .location(loc as u32)
                        .binding(e.InputSlot)
                        .format(
                            dxgi_to_vk_format(e.Format.0 as u32)
                                .unwrap_or(vk::Format::R32G32B32A32_SFLOAT),
                        )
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
                            reg.insert(format!("cs:{key}"), Arc::new(pso));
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
                ps,
                samplers,
                state,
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
                            reg.insert(format!("{prefix}:{key}"), Arc::new(pso));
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
        build_graphics_pso(key, true, ms, ms_dxil, ps, g);
    }

    /// Compiles a real `victory-shader` Vertex + optional Pixel pipeline into a real
    /// `VkGraphicsPipeline` (`VK_KHR_dynamic_rendering`).
    pub(crate) fn on_graphics_pipeline(
        key: &str,
        vs: &HostShader,
        vs_dxil: &[u8],
        ps: Option<(&HostShader, &[u8])>,
        g: &GraphicsState,
    ) {
        build_graphics_pso(key, false, vs, vs_dxil, ps, g);
    }

    fn build_graphics_pso(
        key: &str,
        is_mesh: bool,
        first: &HostShader,
        first_dxil: &[u8],
        ps: Option<(&HostShader, &[u8])>,
        g: &GraphicsState,
    ) {
        let Some(st) = get() else {
            return;
        };
        let Some(tx) = &st.pso_fast_tx else {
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

        let state = convert_graphics_state(g, !is_mesh);
        let _ = tx.try_send(PsoJob::Graphics {
            key: key.to_owned(),
            is_mesh,
            first_dxil: first_dxil.to_vec(),
            first_spec,
            ps: ps_job,
            samplers,
            state,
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

                if let Some(heap) = &st.desc_heap {
                    let bda = region.device_address + (start - at as u64);
                    let slot = st.next_desc_slot.fetch_add(1, Ordering::Relaxed) % heap.slot_count;
                    if heap.write_storage_buffer(slot, bda, len.max(16)).is_ok() {
                        st.desc_writes_ok.fetch_add(1, Ordering::Relaxed);
                    }
                }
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

    /// Lazily materializes a real `VulkanTexture` on first shader view bind,
    /// bounded by `VICTORY_VK_MAX_TEX_MB`.
    fn materialize_texture(st: &BridgeState, res_id: usize) -> Option<(Arc<VulkanTexture>, bool, bool)> {
        if let Ok(texs) = st.textures.read()
            && let Some(m) = texs.get(&res_id)
        {
            return Some((m.tex.clone(), m.can_sample, m.can_storage));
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
        if live.saturating_add(est_bytes) > st.max_tex_bytes {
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
        if is_depth_format(vk_fmt) {
            if feat.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
                usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
            }
            if (meta.flags & 0x8) == 0 && feat.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
                usage |= vk::ImageUsageFlags::SAMPLED;
                can_sample = true;
            }
        } else {
            if (meta.flags & 0x1) != 0 && feat.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
                usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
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
        if !can_sample && !can_storage {
            return None;
        }
        let samples = match meta.sample_count {
            2 => vk::SampleCountFlags::TYPE_2,
            4 => vk::SampleCountFlags::TYPE_4,
            8 => vk::SampleCountFlags::TYPE_8,
            _ => vk::SampleCountFlags::TYPE_1,
        };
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
            mutable_format: false,
        };
        let mut texs = st.textures.write().ok()?;
        if let Some(existing) = texs.get(&res_id) {
            return Some((existing.tex.clone(), existing.can_sample, existing.can_storage));
        }
        match VulkanTexture::new(st.backend.device.clone(), &desc) {
            Ok(tex) => {
                let arc = Arc::new(tex);
                st.tex_created_ok.fetch_add(1, Ordering::Relaxed);
                st.tex_bytes_live.fetch_add(est_bytes, Ordering::Relaxed);
                texs.insert(
                    res_id,
                    MirroredTex {
                        tex: arc.clone(),
                        bytes: est_bytes,
                        can_sample,
                        can_storage,
                    },
                );
                Some((arc, can_sample, can_storage))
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

    /// Mirrors live shader-visible descriptor writes (`View::Constant`, `View::Sampler`,
    /// `View::ConsoleSampler`, `View::Shader`, `View::Unordered`) straight into
    /// `DescriptorBufferHeap` Set 0 / Set 1 in O(1).
    pub(crate) fn on_descriptor_view(slot: u32, view: &View) {
        let Some(st) = get() else {
            return;
        };
        match view {
            View::Constant(address, size) => {
                let Some(heap) = &st.desc_heap else { return };
                let len = (*size).max(16) as usize;
                if let Some(bda) = st.backend.translate_gpu_address(*address as usize, len)
                    && heap
                        .write_uniform_buffer(slot % heap.slot_count, bda, len as u64)
                        .is_ok()
                {
                    st.cbv_writes_ok.fetch_add(1, Ordering::Relaxed);
                }
            }
            View::Sampler(words) => {
                let Some(heap) = &st.samp_heap else { return };
                // SAFETY: 13 words in D3D12_SAMPLER_DESC layout.
                let desc = unsafe {
                    std::ptr::from_ref(words)
                        .cast::<D3D12_SAMPLER_DESC>()
                        .read_unaligned()
                };
                if let Some(vk_s) = get_or_create_sampler(st, &desc)
                    && heap.write_sampler(slot % heap.slot_count, vk_s).is_ok()
                {
                    st.sampler_writes_ok.fetch_add(1, Ordering::Relaxed);
                }
            }
            View::ConsoleSampler(words) => {
                let Some(heap) = &st.samp_heap else { return };
                let desc = crate::sampler::console(words, false);
                if let Some(vk_s) = get_or_create_sampler(st, &desc)
                    && heap.write_sampler(slot % heap.slot_count, vk_s).is_ok()
                {
                    st.sampler_writes_ok.fetch_add(1, Ordering::Relaxed);
                }
            }
            View::Shader(res_id, _) => {
                let Some(heap) = &st.desc_heap else { return };
                if let Some((ptr, len)) = crate::resource::buffer_bytes(*res_id as _) {
                    let bytes = (len as usize).max(16);
                    if let Some(bda) = st.backend.translate_gpu_address(ptr as usize, bytes)
                        && heap
                            .write_storage_buffer(slot % heap.slot_count, bda, bytes as u64)
                            .is_ok()
                    {
                        st.buf_srv_writes_ok.fetch_add(1, Ordering::Relaxed);
                    }
                } else if let Some((tex, can_sample, _)) = materialize_texture(st, *res_id)
                    && can_sample
                    && heap
                        .write_sampled_image(
                            slot % heap.slot_count,
                            tex.view,
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        )
                        .is_ok()
                {
                    st.tex_srv_writes_ok.fetch_add(1, Ordering::Relaxed);
                }
            }
            View::Unordered(res_id, _, _) => {
                let Some(heap) = &st.desc_heap else { return };
                if let Some((ptr, len)) = crate::resource::buffer_bytes(*res_id as _) {
                    let bytes = (len as usize).max(16);
                    if let Some(bda) = st.backend.translate_gpu_address(ptr as usize, bytes)
                        && heap
                            .write_storage_buffer(slot % heap.slot_count, bda, bytes as u64)
                            .is_ok()
                    {
                        st.buf_uav_writes_ok.fetch_add(1, Ordering::Relaxed);
                    }
                } else if let Some((tex, _, can_storage)) = materialize_texture(st, *res_id)
                    && can_storage
                    && heap
                        .write_storage_image(
                            slot % heap.slot_count,
                            tex.view,
                            vk::ImageLayout::GENERAL,
                        )
                        .is_ok()
                {
                    st.tex_uav_writes_ok.fetch_add(1, Ordering::Relaxed);
                }
            }
            _ => {}
        }
    }

    /// Periodic live telemetry report (every 10 s while frames are presenting),
    /// periodic `CommandRing` async submission heartbeat, and `VkPipelineCache` flush (30 s).
    pub(crate) fn on_frame_presented(frame: u64) {
        let Some(st) = get() else {
            return;
        };
        let now = crate::host::now_ms();

        // Exercise the 3-slot async CommandRing + TimelineFence live every 60 frames.
        if frame.is_multiple_of(60)
            && let Ok(mut guard) = st.cmd_ring.try_lock()
            && let Some(ring) = guard.as_mut()
            && let Ok(mut rec) = ring.begin()
        {
            rec.memory_barrier(
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ,
            );
            if rec.submit().is_ok() {
                st.cmd_submits_ok.fetch_add(1, Ordering::Relaxed);
            }
        }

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
        let d_ok = st.desc_writes_ok.load(Ordering::Relaxed);
        let cbv_ok = st.cbv_writes_ok.load(Ordering::Relaxed);
        let samp_ok = st.sampler_writes_ok.load(Ordering::Relaxed);
        let tex_srv = st.tex_srv_writes_ok.load(Ordering::Relaxed);
        let tex_uav = st.tex_uav_writes_ok.load(Ordering::Relaxed);
        let buf_srv = st.buf_srv_writes_ok.load(Ordering::Relaxed);
        let buf_uav = st.buf_uav_writes_ok.load(Ordering::Relaxed);
        let cmd_submits = st.cmd_submits_ok.load(Ordering::Relaxed);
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
            desc_buf_writes = d_ok,
            cbv_writes = cbv_ok,
            sampler_writes = samp_ok,
            unique_samplers,
            tex_srv,
            tex_uav,
            buf_srv,
            buf_uav,
            cmd_submits,
            hwnd_surface,
            "[victory-vulkan] live shadow telemetry"
        );
    }
}

#[cfg(not(feature = "vulkan"))]
mod imp {
    use std::ffi::c_void;
    use victory_shader::emit::HostShader;

    use crate::descriptor::View;
    use crate::pipeline::host::GraphicsState;

    pub(crate) fn init() {}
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
    pub(crate) fn on_window_ready(_hwnd: *mut c_void, _width: u32, _height: u32) {}
    pub(crate) fn on_descriptor_view(_slot: u32, _view: &View) {}
    pub(crate) fn on_host_memory_placed(_start: u64, _len: u64) {}
    pub(crate) fn on_host_memory_freeing(_at: usize, _len: usize) {}
    pub(crate) fn on_frame_presented(_frame: u64) {}
}

pub(crate) use imp::{
    init, on_compute_pipeline, on_descriptor_view, on_frame_presented, on_graphics_pipeline,
    on_host_memory_freeing, on_host_memory_placed, on_mesh_pipeline, on_shader_translated,
    on_texture_created, on_texture_released, on_window_ready,
};
