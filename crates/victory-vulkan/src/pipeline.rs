//! Native Vulkan 1.3/1.4 Compute, Vertex+Pixel, and Mesh+Pixel (`VK_EXT_mesh_shader`)
//! pipelines using `VK_KHR_dynamic_rendering`, `VK_EXT_descriptor_buffer`, and
//! disk-backed `VkPipelineCache`.

use std::ffi::CString;
use std::path::Path;
use std::sync::{Arc, Weak};

use anyhow::{Context, Result, bail};
use ash::vk;
use ash::vk::Handle as _;

use crate::device::VulkanDevice;
use crate::shader::create_shader_module;

/// Persistent driver-binary `VkPipelineCache` wrapper.
pub struct PipelineCache {
    dev: Arc<VulkanDevice>,
    pub handle: vk::PipelineCache,
}

impl PipelineCache {
    /// Creates a `VkPipelineCache`, optionally seeded with serialized binary bytes.
    pub fn new(dev: Arc<VulkanDevice>, initial_data: Option<&[u8]>) -> Result<Self> {
        let mut info = vk::PipelineCacheCreateInfo::default();
        if let Some(bytes) = initial_data
            && !bytes.is_empty()
        {
            info = info.initial_data(bytes);
        }
        let handle = unsafe {
            dev.device
                .create_pipeline_cache(&info, None)
                .context("vkCreatePipelineCache failed")?
        };
        Ok(Self { dev, handle })
    }

    /// Loads a `VkPipelineCache` from `path`, falling back to an empty cache if missing.
    pub fn load_from_file(dev: Arc<VulkanDevice>, path: &Path) -> Result<Self> {
        let data = std::fs::read(path).ok();
        Self::new(dev, data.as_deref())
    }

    /// Returns the driver's current serialized pipeline cache size in bytes without allocating.
    pub fn data_size(&self) -> Result<usize> {
        let mut size = 0usize;
        let raw_dev = self.dev.device.handle();
        let res = unsafe {
            (self.dev.device.fp_v1_0().get_pipeline_cache_data)(
                raw_dev,
                self.handle,
                &mut size,
                std::ptr::null_mut(),
            )
        };
        res.result().context("vkGetPipelineCacheData(size) failed")?;
        Ok(size)
    }

    /// Serializes the driver's compiled pipeline cache data to bytes.
    pub fn save_to_bytes(&self) -> Result<Vec<u8>> {
        unsafe {
            self.dev
                .device
                .get_pipeline_cache_data(self.handle)
                .context("vkGetPipelineCacheData failed")
        }
    }

    /// Atomically persists the pipeline cache to `path` and returns bytes written.
    pub fn save_to_file(&self, path: &Path) -> Result<usize> {
        let bytes = self.save_to_bytes()?;
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, &bytes).with_context(|| format!("write {}", tmp.display()))?;
        std::fs::rename(&tmp, path).with_context(|| format!("rename to {}", path.display()))?;
        Ok(bytes.len())
    }
}

impl Drop for PipelineCache {
    fn drop(&mut self) {
        unsafe { self.dev.device.destroy_pipeline_cache(self.handle, None) };
    }
}

/// Windows-free description of one static immutable sampler (`SAMPLER_SPACE = 0`).
#[derive(Debug, Clone, Copy)]
pub struct StaticSamplerDesc {
    pub mag_filter: vk::Filter,
    pub min_filter: vk::Filter,
    pub mipmap_mode: vk::SamplerMipmapMode,
    pub address_u: vk::SamplerAddressMode,
    pub address_v: vk::SamplerAddressMode,
    pub address_w: vk::SamplerAddressMode,
    pub mip_lod_bias: f32,
    pub anisotropy_enable: bool,
    pub max_anisotropy: f32,
    pub compare_enable: bool,
    pub compare_op: vk::CompareOp,
    pub min_lod: f32,
    pub max_lod: f32,
    pub border_color: vk::BorderColor,
    pub reduction_mode: vk::SamplerReductionMode,
}

impl Default for StaticSamplerDesc {
    fn default() -> Self {
        Self {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            address_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            mip_lod_bias: 0.0,
            anisotropy_enable: false,
            max_anisotropy: 1.0,
            compare_enable: false,
            compare_op: vk::CompareOp::NEVER,
            min_lod: 0.0,
            max_lod: vk::LOD_CLAMP_NONE,
            border_color: vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            reduction_mode: vk::SamplerReductionMode::WEIGHTED_AVERAGE,
        }
    }
}

/// Parameters for creating a `victory-shader`-ABI Vulkan Compute pipeline.
pub struct ComputePipelineCreate<'a> {
    pub spirv: &'a [u32],
    pub entry_point: &'a str,
    pub push_constant_bytes: u32,
    pub static_samplers: &'a [StaticSamplerDesc],
}

/// Rasterizer, depth/stencil, blend, vertex-input, and dynamic-rendering formats
/// for a Vertex+Pixel or Mesh+Pixel Vulkan graphics pipeline.
#[derive(Debug, Clone)]
pub struct GraphicsPipelineState {
    pub color_formats: Vec<vk::Format>,
    pub depth_format: vk::Format,
    pub stencil_format: vk::Format,
    pub topology: vk::PrimitiveTopology,
    pub polygon_mode: vk::PolygonMode,
    pub cull_mode: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    pub depth_clamp_enable: bool,
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_compare_op: vk::CompareOp,
    pub depth_bounds_test_enable: bool,
    pub stencil_test_enable: bool,
    pub stencil_front: vk::StencilOpState,
    pub stencil_back: vk::StencilOpState,
    pub blend_attachments: Vec<vk::PipelineColorBlendAttachmentState>,
    pub vertex_bindings: Vec<vk::VertexInputBindingDescription>,
    pub vertex_attributes: Vec<vk::VertexInputAttributeDescription>,
    pub dynamic_vertex_stride: bool,
    pub sample_count: vk::SampleCountFlags,
}

impl Default for GraphicsPipelineState {
    fn default() -> Self {
        let keep = vk::StencilOpState::default()
            .fail_op(vk::StencilOp::KEEP)
            .depth_fail_op(vk::StencilOp::KEEP)
            .pass_op(vk::StencilOp::KEEP)
            .compare_op(vk::CompareOp::ALWAYS)
            .compare_mask(0xff)
            .write_mask(0xff);
        Self {
            color_formats: vec![vk::Format::R8G8B8A8_UNORM],
            depth_format: vk::Format::UNDEFINED,
            stencil_format: vk::Format::UNDEFINED,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            polygon_mode: vk::PolygonMode::FILL,
            cull_mode: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::CLOCKWISE,
            depth_clamp_enable: false,
            depth_test_enable: false,
            depth_write_enable: false,
            depth_compare_op: vk::CompareOp::LESS,
            depth_bounds_test_enable: false,
            stencil_test_enable: false,
            stencil_front: keep,
            stencil_back: keep,
            blend_attachments: Vec::new(),
            vertex_bindings: Vec::new(),
            vertex_attributes: Vec::new(),
            dynamic_vertex_stride: false,
            sample_count: vk::SampleCountFlags::TYPE_1,
        }
    }
}

/// Primary geometry stage for a Vulkan graphics pipeline (Vertex, Vertex+Geometry, or Mesh).
pub enum GeometryStage<'a> {
    Vertex {
        spirv: &'a [u32],
        entry_point: &'a str,
    },
    VertexGeometry {
        vs_spirv: &'a [u32],
        vs_entry: &'a str,
        gs_spirv: &'a [u32],
        gs_entry: &'a str,
    },
    Mesh {
        spirv: &'a [u32],
        entry_point: &'a str,
    },
}

/// Parameters for creating a `victory-shader`-ABI Vulkan Graphics/Mesh pipeline.
pub struct GraphicsPipelineCreate<'a> {
    pub geometry: GeometryStage<'a>,
    pub pixel: Option<(&'a [u32], &'a str)>,
    pub push_constant_bytes: u32,
    pub static_samplers: &'a [StaticSamplerDesc],
    pub state: &'a GraphicsPipelineState,
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0f32.to_bits()
    } else {
        v.to_bits()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct StaticSamplerKey {
    mag_filter: i32,
    min_filter: i32,
    mipmap_mode: i32,
    address_u: i32,
    address_v: i32,
    address_w: i32,
    mip_lod_bias_bits: u32,
    anisotropy_enable: bool,
    max_anisotropy_bits: u32,
    compare_enable: bool,
    compare_op: i32,
    min_lod_bits: u32,
    max_lod_bits: u32,
    border_color: i32,
    reduction_mode: i32,
}

impl From<&StaticSamplerDesc> for StaticSamplerKey {
    fn from(d: &StaticSamplerDesc) -> Self {
        Self {
            mag_filter: d.mag_filter.as_raw(),
            min_filter: d.min_filter.as_raw(),
            mipmap_mode: d.mipmap_mode.as_raw(),
            address_u: d.address_u.as_raw(),
            address_v: d.address_v.as_raw(),
            address_w: d.address_w.as_raw(),
            mip_lod_bias_bits: canonical_f32_bits(d.mip_lod_bias),
            anisotropy_enable: d.anisotropy_enable,
            max_anisotropy_bits: canonical_f32_bits(d.max_anisotropy.max(1.0)),
            compare_enable: d.compare_enable,
            compare_op: d.compare_op.as_raw(),
            min_lod_bits: canonical_f32_bits(d.min_lod),
            max_lod_bits: canonical_f32_bits(d.max_lod),
            border_color: d.border_color.as_raw(),
            reduction_mode: d.reduction_mode.as_raw(),
        }
    }
}

/// Canonical deduplication key for shared `VkPipelineLayout` handles on a `VulkanDevice`.
///
/// Keyed by exact `(res_set_layout, samp_set_layout, stage_flags, pc_bytes, static_samplers)`
/// so identical pipeline ABIs share a single `VkPipelineLayout` (maximizing `CommandRecorder`
/// descriptor-buffer offset & embedded-sampler cache hits) while preserving exact
/// `VkPushConstantRange::size` hashes for `vk-pipeline-cache.bin` and NVIDIA `GLCache`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct PipelineLayoutKey {
    res_set_layout: u64,
    samp_set_layout: u64,
    stage_flags: u32,
    pc_bytes: u32,
    static_samplers: Vec<StaticSamplerKey>,
}

/// Reference-counted RAII owner for a deduplicated canonical `VkPipelineLayout`
/// (plus its optional Set 2 `EMBEDDED_IMMUTABLE_SAMPLERS_EXT` layout & samplers).
///
/// Never destroyed in `VulkanPipeline::drop` directly: destroyed only when the last
/// `Arc<SharedPipelineLayout>` drops.
pub(crate) struct SharedPipelineLayout {
    dev: Arc<VulkanDevice>,
    key: PipelineLayoutKey,
    pub(crate) layout: vk::PipelineLayout,
    pub(crate) static_sampler_set_layout: Option<vk::DescriptorSetLayout>,
    static_samplers: Vec<vk::Sampler>,
}

// SAFETY: Vulkan pipeline layout, descriptor set layout, and immutable sampler handles
// are immutable and thread-safe to share/bind across threads and command buffers.
unsafe impl Send for SharedPipelineLayout {}
unsafe impl Sync for SharedPipelineLayout {}

impl Drop for SharedPipelineLayout {
    fn drop(&mut self) {
        {
            let mut cache = self
                .dev
                .pipeline_layout_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if cache.get(&self.key).is_some_and(|w| w.strong_count() == 0) {
                cache.remove(&self.key);
            }
        }
        unsafe {
            self.dev.device.destroy_pipeline_layout(self.layout, None);
            if let Some(sl) = self.static_sampler_set_layout {
                self.dev.device.destroy_descriptor_set_layout(sl, None);
            }
            for &s in &self.static_samplers {
                self.dev.device.destroy_sampler(s, None);
            }
        }
    }
}

fn get_or_create_shared_layout(
    dev: &Arc<VulkanDevice>,
    res_set_layout: vk::DescriptorSetLayout,
    samp_set_layout: vk::DescriptorSetLayout,
    stage_flags: vk::ShaderStageFlags,
    pc_bytes: u32,
    static_sampler_descs: &[StaticSamplerDesc],
) -> Result<Arc<SharedPipelineLayout>> {
    let key = PipelineLayoutKey {
        res_set_layout: res_set_layout.as_raw(),
        samp_set_layout: samp_set_layout.as_raw(),
        stage_flags: stage_flags.as_raw(),
        pc_bytes,
        static_samplers: static_sampler_descs
            .iter()
            .map(StaticSamplerKey::from)
            .collect(),
    };

    {
        let cache = dev
            .pipeline_layout_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = cache.get(&key).and_then(Weak::upgrade) {
            return Ok(existing);
        }
    }

    let (static_layout, static_samplers) =
        create_static_sampler_set(dev, static_sampler_descs, stage_flags)?;

    let mut set_layouts = Vec::with_capacity(2 + usize::from(static_layout.is_some()));
    set_layouts.push(res_set_layout);
    set_layouts.push(samp_set_layout);
    if let Some(sl) = static_layout {
        set_layouts.push(sl);
    }
    let pc_range = vk::PushConstantRange::default()
        .stage_flags(stage_flags)
        .offset(0)
        .size(pc_bytes);
    let pc_ranges = if pc_bytes > 0 {
        std::slice::from_ref(&pc_range)
    } else {
        &[]
    };

    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(pc_ranges);
    let layout = match unsafe { dev.device.create_pipeline_layout(&layout_info, None) } {
        Ok(l) => l,
        Err(e) => {
            unsafe {
                if let Some(sl) = static_layout {
                    dev.device.destroy_descriptor_set_layout(sl, None);
                }
                for s in static_samplers {
                    dev.device.destroy_sampler(s, None);
                }
            }
            return Err(e).context("vkCreatePipelineLayout(canonical) failed");
        }
    };

    let created = Arc::new(SharedPipelineLayout {
        dev: dev.clone(),
        key: key.clone(),
        layout,
        static_sampler_set_layout: static_layout,
        static_samplers,
    });

    let mut cache = dev
        .pipeline_layout_cache
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = cache.get(&key).and_then(Weak::upgrade) {
        // Release the cache mutex BEFORE dropping our duplicate Arc so
        // `SharedPipelineLayout::drop` cannot deadlock on `pipeline_layout_cache`.
        drop(cache);
        drop(created);
        return Ok(existing);
    }
    cache.insert(key, Arc::downgrade(&created));
    Ok(created)
}

/// Compiled native Vulkan Compute, Vertex+Pixel, Vertex+Geometry+Pixel, or Mesh+Pixel pipeline.
pub struct VulkanPipeline {
    dev: Arc<VulkanDevice>,
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub is_compute: bool,
    pub is_mesh: bool,
    pub push_constant_bytes: u32,
    pub push_constant_stages: vk::ShaderStageFlags,
    pub(crate) has_dynamic_vertex_stride: bool,
    shared_layout: Arc<SharedPipelineLayout>,
}

// SAFETY: Vulkan pipeline, layout, and immutable sampler handles are thread-safe to share/bind.
unsafe impl Send for VulkanPipeline {}
unsafe impl Sync for VulkanPipeline {}

fn create_static_sampler_set(
    dev: &VulkanDevice,
    descs: &[StaticSamplerDesc],
    stage_flags: vk::ShaderStageFlags,
) -> Result<(Option<vk::DescriptorSetLayout>, Vec<vk::Sampler>)> {
    if descs.is_empty() {
        return Ok((None, Vec::new()));
    }
    let mut samplers = Vec::with_capacity(descs.len());
    for d in descs {
        let mut red_info = vk::SamplerReductionModeCreateInfo::default()
            .reduction_mode(d.reduction_mode);
        let mut info = vk::SamplerCreateInfo::default()
            .mag_filter(d.mag_filter)
            .min_filter(d.min_filter)
            .mipmap_mode(d.mipmap_mode)
            .address_mode_u(d.address_u)
            .address_mode_v(d.address_v)
            .address_mode_w(d.address_w)
            .mip_lod_bias(d.mip_lod_bias)
            .anisotropy_enable(d.anisotropy_enable)
            .max_anisotropy(d.max_anisotropy.max(1.0))
            .compare_enable(d.compare_enable)
            .compare_op(d.compare_op)
            .min_lod(d.min_lod)
            .max_lod(d.max_lod)
            .border_color(d.border_color);
        if d.reduction_mode != vk::SamplerReductionMode::WEIGHTED_AVERAGE {
            info = info.push_next(&mut red_info);
        }
        match unsafe { dev.device.create_sampler(&info, None) } {
            Ok(s) => samplers.push(s),
            Err(e) => {
                for s in samplers {
                    unsafe { dev.device.destroy_sampler(s, None) };
                }
                return Err(e).context("vkCreateSampler(static) failed");
            }
        }
    }

    let bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = samplers
        .iter()
        .enumerate()
        .map(|(i, s)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i as u32)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(stage_flags)
                .immutable_samplers(std::slice::from_ref(s))
        })
        .collect();

    let flags = if dev.caps.has_descriptor_buffer {
        vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT
            | vk::DescriptorSetLayoutCreateFlags::EMBEDDED_IMMUTABLE_SAMPLERS_EXT
    } else {
        vk::DescriptorSetLayoutCreateFlags::empty()
    };
    let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(flags)
        .bindings(&bindings);
    let set_layout = match unsafe { dev.device.create_descriptor_set_layout(&layout_info, None) } {
        Ok(l) => l,
        Err(e) => {
            for s in samplers {
                unsafe { dev.device.destroy_sampler(s, None) };
            }
            return Err(e).context("vkCreateDescriptorSetLayout(static_samplers) failed");
        }
    };
    Ok((Some(set_layout), samplers))
}

impl VulkanPipeline {
    /// Returns `true` if this pipeline's layout includes Set 2 (`EMBEDDED_IMMUTABLE_SAMPLERS_EXT`).
    pub fn has_static_samplers(&self) -> bool {
        self.shared_layout.static_sampler_set_layout.is_some()
    }

    /// Creates a native `VkComputePipeline` matching the `victory-shader` ABI
    /// (Set 0 = `res_set_layout`, Set 1 = `samp_set_layout`, optional Set 2 = static samplers).
    pub fn new_compute(
        dev: Arc<VulkanDevice>,
        cache: Option<&PipelineCache>,
        res_set_layout: vk::DescriptorSetLayout,
        samp_set_layout: vk::DescriptorSetLayout,
        create: &ComputePipelineCreate<'_>,
    ) -> Result<Self> {
        let max_pc = dev.caps.max_push_constants_size;
        let pc_bytes = create.push_constant_bytes.min(max_pc);
        let module = create_shader_module(&dev, create.spirv)?;
        let ep = CString::new(create.entry_point)?;

        let shared_layout = match get_or_create_shared_layout(
            &dev,
            res_set_layout,
            samp_set_layout,
            vk::ShaderStageFlags::COMPUTE,
            pc_bytes,
            create.static_samplers,
        ) {
            Ok(l) => l,
            Err(e) => {
                unsafe { dev.device.destroy_shader_module(module, None) };
                return Err(e);
            }
        };
        let layout = shared_layout.layout;

        let stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&ep);
        let flags = if dev.caps.has_descriptor_buffer {
            vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
        } else {
            vk::PipelineCreateFlags::empty()
        };
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .flags(flags)
            .stage(stage_info)
            .layout(layout);
        let cache_handle = cache.map_or(vk::PipelineCache::null(), |c| c.handle);

        let pipeline = match unsafe {
            dev.device
                .create_compute_pipelines(cache_handle, &[pipe_info], None)
        } {
            Ok(pipes) => pipes[0],
            Err((_, e)) => {
                unsafe {
                    dev.device.destroy_shader_module(module, None);
                }
                return Err(e).context("vkCreateComputePipelines(victory_abi) failed");
            }
        };

        unsafe { dev.device.destroy_shader_module(module, None) };
        Ok(Self {
            dev,
            pipeline,
            layout,
            is_compute: true,
            is_mesh: false,
            push_constant_bytes: pc_bytes,
            push_constant_stages: vk::ShaderStageFlags::COMPUTE,
            has_dynamic_vertex_stride: false,
            shared_layout,
        })
    }

    /// Creates a native `VkGraphicsPipeline` (Vertex+Pixel or Mesh+Pixel via `VK_EXT_mesh_shader`)
    /// using `VK_KHR_dynamic_rendering` (zero `VkRenderPass`) and `VK_EXT_descriptor_buffer`.
    pub fn new_graphics(
        dev: Arc<VulkanDevice>,
        cache: Option<&PipelineCache>,
        res_set_layout: vk::DescriptorSetLayout,
        samp_set_layout: vk::DescriptorSetLayout,
        create: &GraphicsPipelineCreate<'_>,
    ) -> Result<Self> {
        let (is_mesh, geom_stage, geom_spv, geom_ep_str, gs_info) = match create.geometry {
            GeometryStage::Vertex { spirv, entry_point } => {
                (false, vk::ShaderStageFlags::VERTEX, spirv, entry_point, None)
            }
            GeometryStage::VertexGeometry {
                vs_spirv,
                vs_entry,
                gs_spirv,
                gs_entry,
            } => (
                false,
                vk::ShaderStageFlags::VERTEX,
                vs_spirv,
                vs_entry,
                Some((gs_spirv, gs_entry)),
            ),
            GeometryStage::Mesh { spirv, entry_point } => {
                if !dev.caps.has_mesh_shader {
                    bail!("Device does not support VK_EXT_mesh_shader");
                }
                (true, vk::ShaderStageFlags::MESH_EXT, spirv, entry_point, None)
            }
        };

        let max_pc = dev.caps.max_push_constants_size;
        let pc_bytes = create.push_constant_bytes.min(max_pc);
        let geom_mod = create_shader_module(&dev, geom_spv)?;
        let gs_mod = match gs_info {
            Some((gs_spv, _)) => match create_shader_module(&dev, gs_spv) {
                Ok(m) => Some(m),
                Err(e) => {
                    unsafe { dev.device.destroy_shader_module(geom_mod, None) };
                    return Err(e);
                }
            },
            None => None,
        };
        let pixel_mod = match create.pixel {
            Some((ps_spv, _)) => match create_shader_module(&dev, ps_spv) {
                Ok(m) => Some(m),
                Err(e) => {
                    unsafe {
                        if let Some(gm) = gs_mod {
                            dev.device.destroy_shader_module(gm, None);
                        }
                        dev.device.destroy_shader_module(geom_mod, None);
                    }
                    return Err(e);
                }
            },
            None => None,
        };

        let geom_ep = CString::new(geom_ep_str)?;
        let gs_ep = match gs_info {
            Some((_, ep)) => Some(CString::new(ep)?),
            None => None,
        };
        let pixel_ep = match create.pixel {
            Some((_, ep)) => Some(CString::new(ep)?),
            None => None,
        };

        let mut pc_stages = geom_stage;
        if gs_mod.is_some() {
            pc_stages |= vk::ShaderStageFlags::GEOMETRY;
        }
        if pixel_mod.is_some() {
            pc_stages |= vk::ShaderStageFlags::FRAGMENT;
        }

        let shared_layout = match get_or_create_shared_layout(
            &dev,
            res_set_layout,
            samp_set_layout,
            pc_stages,
            pc_bytes,
            create.static_samplers,
        ) {
            Ok(l) => l,
            Err(e) => {
                unsafe {
                    if let Some(pm) = pixel_mod {
                        dev.device.destroy_shader_module(pm, None);
                    }
                    if let Some(gm) = gs_mod {
                        dev.device.destroy_shader_module(gm, None);
                    }
                    dev.device.destroy_shader_module(geom_mod, None);
                }
                return Err(e);
            }
        };
        let layout = shared_layout.layout;

        let mut stages = vec![
            vk::PipelineShaderStageCreateInfo::default()
                .stage(geom_stage)
                .module(geom_mod)
                .name(&geom_ep),
        ];
        if let (Some(gm), Some(gep)) = (gs_mod, &gs_ep) {
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::GEOMETRY)
                    .module(gm)
                    .name(gep),
            );
        }
        if let (Some(pm), Some(pep)) = (pixel_mod, &pixel_ep) {
            stages.push(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(pm)
                    .name(pep),
            );
        }

        let st = create.state;
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&st.vertex_bindings)
            .vertex_attribute_descriptions(&st.vertex_attributes);
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(st.topology)
            .primitive_restart_enable(false);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(st.depth_clamp_enable)
            .polygon_mode(st.polygon_mode)
            .cull_mode(st.cull_mode)
            .front_face(st.front_face)
            .line_width(1.0);
        let multisample =
            vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(st.sample_count);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(st.depth_test_enable)
            .depth_write_enable(st.depth_write_enable)
            .depth_compare_op(st.depth_compare_op)
            .depth_bounds_test_enable(st.depth_bounds_test_enable)
            .min_depth_bounds(0.0)
            .max_depth_bounds(1.0)
            .stencil_test_enable(st.stencil_test_enable)
            .front(st.stencil_front)
            .back(st.stencil_back);

        let default_att = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(false);
        let blend_atts: Vec<vk::PipelineColorBlendAttachmentState> =
            if st.blend_attachments.len() == st.color_formats.len() {
                st.blend_attachments.clone()
            } else {
                vec![default_att; st.color_formats.len()]
            };
        let color_blend =
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_atts);

        let mut dyn_states = vec![
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::DEPTH_BOUNDS,
        ];
        if !is_mesh {
            dyn_states.push(vk::DynamicState::PRIMITIVE_TOPOLOGY);
            if st.dynamic_vertex_stride {
                dyn_states.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
            }
        }
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&st.color_formats)
            .depth_attachment_format(st.depth_format)
            .stencil_attachment_format(st.stencil_format);

        let flags = if dev.caps.has_descriptor_buffer {
            vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
        } else {
            vk::PipelineCreateFlags::empty()
        };

        let mut pipe_info = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .stages(&stages)
            .viewport_state(&viewport_state)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic_state)
            .layout(layout)
            .push_next(&mut rendering_info);
        if !is_mesh {
            pipe_info = pipe_info
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input_assembly);
        }

        let cache_handle = cache.map_or(vk::PipelineCache::null(), |c| c.handle);
        let pipeline = match unsafe {
            dev.device
                .create_graphics_pipelines(cache_handle, &[pipe_info], None)
        } {
            Ok(pipes) => pipes[0],
            Err((_, e)) => {
                unsafe {
                    if let Some(pm) = pixel_mod {
                        dev.device.destroy_shader_module(pm, None);
                    }
                    if let Some(gm) = gs_mod {
                        dev.device.destroy_shader_module(gm, None);
                    }
                    dev.device.destroy_shader_module(geom_mod, None);
                }
                return Err(e).context("vkCreateGraphicsPipelines(victory_abi) failed");
            }
        };

        unsafe {
            if let Some(pm) = pixel_mod {
                dev.device.destroy_shader_module(pm, None);
            }
            if let Some(gm) = gs_mod {
                dev.device.destroy_shader_module(gm, None);
            }
            dev.device.destroy_shader_module(geom_mod, None);
        }

        Ok(Self {
            dev,
            pipeline,
            layout,
            is_compute: false,
            is_mesh,
            push_constant_bytes: pc_bytes,
            push_constant_stages: pc_stages,
            has_dynamic_vertex_stride: !is_mesh && st.dynamic_vertex_stride,
            shared_layout,
        })
    }
}

impl Drop for VulkanPipeline {
    fn drop(&mut self) {
        // Destroy only the pipeline handle; the canonical `VkPipelineLayout` and any
        // Set 2 embedded static samplers are reference-counted by `self.shared_layout`
        // and destroyed automatically only when the last referencing pipeline drops.
        unsafe {
            self.dev.device.destroy_pipeline(self.pipeline, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::CommandRing;
    use crate::descriptors::DescriptorBufferHeap;

    /// Minimal valid SPIR-V 1.3 compute shader (`layout(local_size_x=1) in; void main() {}`).
    fn minimal_compute_spirv() -> Vec<u32> {
        vec![
            0x0723_0203,              // SPIR-V magic
            0x0001_0300,              // Version 1.3
            0,                        // Generator
            5,                        // Bound
            0,                        // Schema
            (2 << 16) | 17, 1,        // OpCapability Shader
            (3 << 16) | 14, 0, 1,     // OpMemoryModel Logical GLSL450
            (5 << 16) | 15, 5, 4, u32::from_le_bytes(*b"main"), 0, // OpEntryPoint GLCompute %4 "main"
            (6 << 16) | 16, 4, 17, 1, 1, 1, // OpExecutionMode %4 LocalSize 1 1 1
            (2 << 16) | 19, 1,        // %1 = OpTypeVoid
            (3 << 16) | 33, 2, 1,     // %2 = OpTypeFunction %1
            (5 << 16) | 54, 1, 4, 0, 2, // %4 = OpFunction %1 None %2
            (2 << 16) | 248, 3,       // %3 = OpLabel
            (1 << 16) | 253,          // OpReturn
            (1 << 16) | 56,           // OpFunctionEnd
        ]
    }

    #[test]
    fn canonical_pipeline_layout_dedup_cache_hits_and_safe_drop() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        if !dev.caps.has_descriptor_buffer {
            return;
        }
        let res_heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::MUTABLE_EXT, 64)
            .expect("res_heap");
        let samp_heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::SAMPLER, 16)
            .expect("samp_heap");
        let spv = minimal_compute_spirv();

        // 1. Two compute PSOs with the same push constant size (64B) must share the exact
        //    same canonical VkPipelineLayout; a distinct push constant size (16B) gets its
        //    own layout so VkPushConstantRange::size matches driver pipeline caches exactly.
        let pso1 = VulkanPipeline::new_compute(
            dev.clone(),
            None,
            res_heap.set_layout,
            samp_heap.set_layout,
            &ComputePipelineCreate {
                spirv: &spv,
                entry_point: "main",
                push_constant_bytes: 64,
                static_samplers: &[],
            },
        )
        .expect("pso1");
        let pso2 = VulkanPipeline::new_compute(
            dev.clone(),
            None,
            res_heap.set_layout,
            samp_heap.set_layout,
            &ComputePipelineCreate {
                spirv: &spv,
                entry_point: "main",
                push_constant_bytes: 64,
                static_samplers: &[],
            },
        )
        .expect("pso2");
        assert_eq!(pso1.layout, pso2.layout, "same-PC compute PSOs must share 1 canonical layout");
        assert_eq!(pso1.push_constant_bytes, 64);
        assert_eq!(pso2.push_constant_bytes, 64);
        assert_eq!(pso1.push_constant_stages, vk::ShaderStageFlags::COMPUTE);
        assert!(!pso1.has_static_samplers());
        assert_eq!(dev.cached_pipeline_layout_count(), 1);

        // 2. Different PC size (0B / 16B) gets a distinct layout preserving cache hash parity.
        let pso_zero_pc = VulkanPipeline::new_compute(
            dev.clone(),
            None,
            res_heap.set_layout,
            samp_heap.set_layout,
            &ComputePipelineCreate {
                spirv: &spv,
                entry_point: "main",
                push_constant_bytes: 0,
                static_samplers: &[],
            },
        )
        .expect("pso_zero_pc");
        assert_ne!(pso_zero_pc.layout, pso1.layout);
        assert_eq!(dev.cached_pipeline_layout_count(), 2);

        // 3. Static-sampler compute PSOs with identical sampler descs and PC size share 1 layout.
        let samplers = [StaticSamplerDesc::default()];
        let pso_s1 = VulkanPipeline::new_compute(
            dev.clone(),
            None,
            res_heap.set_layout,
            samp_heap.set_layout,
            &ComputePipelineCreate {
                spirv: &spv,
                entry_point: "main",
                push_constant_bytes: 128,
                static_samplers: &samplers,
            },
        )
        .expect("pso_s1");
        let pso_s2 = VulkanPipeline::new_compute(
            dev.clone(),
            None,
            res_heap.set_layout,
            samp_heap.set_layout,
            &ComputePipelineCreate {
                spirv: &spv,
                entry_point: "main",
                push_constant_bytes: 128,
                static_samplers: &samplers,
            },
        )
        .expect("pso_s2");
        assert_eq!(pso_s1.layout, pso_s2.layout);
        assert_ne!(pso_s1.layout, pso1.layout);
        assert!(pso_s1.has_static_samplers());
        assert!(pso_s2.has_static_samplers());
        assert_eq!(dev.cached_pipeline_layout_count(), 3);

        // 4. Verify CommandRecorder hits both descriptor-offset and embedded-sampler caches
        //    across PSO switches sharing canonical layouts, and executes cleanly on GPU.
        let mut ring = CommandRing::new(dev.clone()).expect("CommandRing::new");
        {
            let mut rec = ring.begin().expect("begin");
            rec.bind_compute_pipeline(&pso1);
            rec.bind_descriptor_heaps(
                vk::PipelineBindPoint::COMPUTE,
                pso1.layout,
                &res_heap,
                &samp_heap,
            )
            .expect("bind pso1 heaps");
            assert_eq!(rec.desc_offset_emits, 1);
            rec.push_victory_abi(pso1.layout, pso1.push_constant_stages, &[], &[1, 2, 3, 4])
                .expect("push pso1");
            rec.dispatch(1, 1, 1);

            // Switching to pso2 (same canonical layout): 0 extra vkCmdSetDescriptorBufferOffsetsEXT!
            rec.bind_compute_pipeline(&pso2);
            rec.bind_descriptor_heaps(
                vk::PipelineBindPoint::COMPUTE,
                pso2.layout,
                &res_heap,
                &samp_heap,
            )
            .expect("bind pso2 heaps");
            assert_eq!(rec.desc_offset_emits, 1, "pso2 must hit canonical layout offset cache");
            rec.push_victory_abi(pso2.layout, pso2.push_constant_stages, &[], &[7u32; 16])
                .expect("push pso2");
            rec.dispatch(1, 1, 1);

            // Switch to static-sampler layout (pso_s1 -> pso_s2): 1 offset + 1 embedded bind total.
            rec.bind_compute_pipeline(&pso_s1);
            rec.bind_descriptor_heaps(
                vk::PipelineBindPoint::COMPUTE,
                pso_s1.layout,
                &res_heap,
                &samp_heap,
            )
            .expect("bind pso_s1 heaps");
            rec.bind_embedded_samplers(vk::PipelineBindPoint::COMPUTE, pso_s1.layout, 2)
                .expect("bind pso_s1 embedded");
            assert_eq!(rec.desc_offset_emits, 2);
            assert_eq!(rec.embedded_sampler_emits, 1);
            rec.dispatch(1, 1, 1);

            rec.bind_compute_pipeline(&pso_s2);
            rec.bind_descriptor_heaps(
                vk::PipelineBindPoint::COMPUTE,
                pso_s2.layout,
                &res_heap,
                &samp_heap,
            )
            .expect("bind pso_s2 heaps");
            rec.bind_embedded_samplers(vk::PipelineBindPoint::COMPUTE, pso_s2.layout, 2)
                .expect("bind pso_s2 embedded");
            assert_eq!(rec.desc_offset_emits, 2, "pso_s2 must hit offset cache");
            assert_eq!(rec.embedded_sampler_emits, 1, "pso_s2 must hit embedded sampler cache");
            rec.dispatch(1, 1, 1);

            rec.submit_and_wait().expect("submit batch 1");
        }

        // 5. Safe drop: dropping pso1 MUST NOT destroy the shared VkPipelineLayout still used by pso2.
        drop(pso1);
        assert_eq!(dev.cached_pipeline_layout_count(), 3);
        {
            let mut rec = ring.begin().expect("begin after pso1 drop");
            rec.bind_compute_pipeline(&pso2);
            rec.bind_descriptor_heaps(
                vk::PipelineBindPoint::COMPUTE,
                pso2.layout,
                &res_heap,
                &samp_heap,
            )
            .expect("bind pso2 heaps after pso1 drop");
            rec.push_victory_abi(pso2.layout, pso2.push_constant_stages, &[], &[9u32; 16])
                .expect("push pso2 after pso1 drop");
            rec.dispatch(1, 1, 1);
            rec.submit_and_wait().expect("submit after pso1 drop");
        }

        // 6. Dropping all remaining pipelines cleanly frees every cached layout (0 leaks).
        drop(pso2);
        assert_eq!(dev.cached_pipeline_layout_count(), 2);
        drop(pso_zero_pc);
        drop(pso_s1);
        assert_eq!(dev.cached_pipeline_layout_count(), 1);
        drop(pso_s2);
        assert_eq!(dev.cached_pipeline_layout_count(), 0);
    }
}
