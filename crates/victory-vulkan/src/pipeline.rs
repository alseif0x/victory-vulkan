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
    pub depth_bias_enable: bool,
    pub depth_bias_constant_factor: f32,
    pub depth_bias_clamp: f32,
    pub depth_bias_slope_factor: f32,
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
            depth_bias_enable: false,
            depth_bias_constant_factor: 0.0,
            depth_bias_clamp: 0.0,
            depth_bias_slope_factor: 0.0,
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

/// Returns the canonical push-constant (and Set 2 static-sampler) stage mask shared by
/// every Victory ABI `VkPipelineLayout` created on `dev`.
///
/// Covering `ALL_GRAPHICS | COMPUTE` (plus `MESH_EXT` whenever `VK_EXT_mesh_shader` is
/// enabled on `dev`) makes ALL Victory ABI pipeline layouts strictly Vulkan §14.2.2
/// layout-compatible for Push Constants, Set 0 (`ResourceDescriptorHeap`), and Set 1
/// (`SamplerDescriptorHeap`) across VS, VS+GS, VS+PS, MS, MS+PS, depth-only, color,
/// and Compute pipelines — regardless of Set 2 static samplers.
///
/// `TASK_EXT` is intentionally omitted because `DeviceCapabilities` does not track
/// `taskShader` separately from `meshShader` and `VulkanPipeline` never attaches a
/// task-shader stage, guaranteeing validation/driver compliance on all GPUs.
#[inline]
pub(crate) fn canonical_victory_abi_pc_stages(dev: &VulkanDevice) -> vk::ShaderStageFlags {
    let mut stages = vk::ShaderStageFlags::ALL_GRAPHICS | vk::ShaderStageFlags::COMPUTE;
    if dev.caps.has_mesh_shader {
        stages |= vk::ShaderStageFlags::MESH_EXT;
    }
    stages
}

/// Canonical deduplication key for shared `VkPipelineLayout` handles on a `VulkanDevice`.
///
/// Keyed by `(res_set_layout, samp_set_layout, static_samplers)` with a single canonical
/// push-constant range (`canonical_victory_abi_pc_stages(dev)`, `offset = 0`,
/// `size = device.caps.max_push_constants_size.min(256) & !3`, i.e. 256 B on RTX 3070 Ti).
/// All Victory ABI pipelines sharing identical Set 2 static samplers share a single
/// `VkPipelineLayout` across VS, VS+GS, VS+PS, MS, MS+PS, depth-only, color, and Compute;
/// even pipelines with distinct Set 2 static samplers remain strictly Vulkan §14.2.2
/// layout-compatible for Push Constants, Set 0, and Set 1.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct PipelineLayoutKey {
    res_set_layout: u64,
    samp_set_layout: u64,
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
    static_sampler_descs: &[StaticSamplerDesc],
) -> Result<Arc<SharedPipelineLayout>> {
    let key = PipelineLayoutKey {
        res_set_layout: res_set_layout.as_raw(),
        samp_set_layout: samp_set_layout.as_raw(),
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

    let canonical_stages = canonical_victory_abi_pc_stages(dev);
    let (static_layout, static_samplers) =
        create_static_sampler_set(dev, static_sampler_descs, canonical_stages)?;

    let mut set_layouts = Vec::with_capacity(2 + usize::from(static_layout.is_some()));
    set_layouts.push(res_set_layout);
    set_layouts.push(samp_set_layout);
    if let Some(sl) = static_layout {
        set_layouts.push(sl);
    }
    let canonical_pc_bytes = dev.caps.max_push_constants_size.min(256) & !3;
    let pc_range = vk::PushConstantRange::default()
        .stage_flags(canonical_stages)
        .offset(0)
        .size(canonical_pc_bytes);
    let pc_ranges = if canonical_pc_bytes > 0 {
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
    /// Returns the canonical push-constant `VkShaderStageFlags` shared by every Victory ABI
    /// pipeline layout created on `dev` (`ALL_GRAPHICS | COMPUTE`, plus `MESH_EXT` when
    /// `VK_EXT_mesh_shader` is enabled).
    #[inline]
    pub fn victory_abi_pc_stages(dev: &VulkanDevice) -> vk::ShaderStageFlags {
        canonical_victory_abi_pc_stages(dev)
    }

    /// Returns `true` if this pipeline's layout includes Set 2 (`EMBEDDED_IMMUTABLE_SAMPLERS_EXT`).
    #[inline]
    pub fn has_static_samplers(&self) -> bool {
        self.shared_layout.static_sampler_set_layout.is_some()
    }

    /// Returns the deduplicated Set 2 (`EMBEDDED_IMMUTABLE_SAMPLERS_EXT`) descriptor set layout
    /// handle for this pipeline, or `None` if it has no static samplers.
    #[inline]
    pub fn static_sampler_set_layout(&self) -> Option<vk::DescriptorSetLayout> {
        self.shared_layout.static_sampler_set_layout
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
        let max_pc = dev.caps.max_push_constants_size.min(256) & !3;
        let pc_bytes = create.push_constant_bytes.min(max_pc);
        let canonical_stages = canonical_victory_abi_pc_stages(&dev);
        let module = create_shader_module(&dev, create.spirv)?;
        let ep = CString::new(create.entry_point)?;

        let shared_layout = match get_or_create_shared_layout(
            &dev,
            res_set_layout,
            samp_set_layout,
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
            push_constant_stages: canonical_stages,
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

        let max_pc = dev.caps.max_push_constants_size.min(256) & !3;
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

        let canonical_stages = canonical_victory_abi_pc_stages(&dev);

        let shared_layout = match get_or_create_shared_layout(
            &dev,
            res_set_layout,
            samp_set_layout,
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
            .depth_bias_enable(st.depth_bias_enable)
            .depth_bias_constant_factor(st.depth_bias_constant_factor)
            .depth_bias_clamp(st.depth_bias_clamp)
            .depth_bias_slope_factor(st.depth_bias_slope_factor)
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
            push_constant_stages: canonical_stages,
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
pub(crate) mod tests {
    use super::*;
    use crate::cmd::{ColorAttachment, CommandRing};
    use crate::descriptors::DescriptorBufferHeap;
    use crate::texture::VulkanTexture;

    /// Minimal valid SPIR-V 1.3 compute shader (`layout(local_size_x=1) in; void main() {}`).
    pub(crate) fn minimal_compute_spirv() -> Vec<u32> {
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

    /// Validated SPIR-V 1.6 vertex shader: `in vec2 in_pos (loc 0); gl_Position = vec4(in_pos, 0, 1)`.
    pub(crate) const MINIMAL_VERT_SPV: &[u32] = &[
        0x07230203, 0x00010600, 0x0008000b, 0x0000001b, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
        0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
        0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000012, 0x00030003,
        0x00000002, 0x000001cc, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00060005, 0x0000000b,
        0x505f6c67, 0x65567265, 0x78657472, 0x00000000, 0x00060006, 0x0000000b, 0x00000000, 0x505f6c67,
        0x7469736f, 0x006e6f69, 0x00070006, 0x0000000b, 0x00000001, 0x505f6c67, 0x746e696f, 0x657a6953,
        0x00000000, 0x00070006, 0x0000000b, 0x00000002, 0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e,
        0x00070006, 0x0000000b, 0x00000003, 0x435f6c67, 0x446c6c75, 0x61747369, 0x0065636e, 0x00030005,
        0x0000000d, 0x00000000, 0x00040005, 0x00000012, 0x705f6e69, 0x0000736f, 0x00030047, 0x0000000b,
        0x00000002, 0x00050048, 0x0000000b, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000000b,
        0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x0000000b, 0x00000002, 0x0000000b, 0x00000003,
        0x00050048, 0x0000000b, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x00000012, 0x0000001e,
        0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006,
        0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040015, 0x00000008, 0x00000020,
        0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000001, 0x0004001c, 0x0000000a, 0x00000006,
        0x00000009, 0x0006001e, 0x0000000b, 0x00000007, 0x00000006, 0x0000000a, 0x0000000a, 0x00040020,
        0x0000000c, 0x00000003, 0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d, 0x00000003, 0x00040015,
        0x0000000e, 0x00000020, 0x00000001, 0x0004002b, 0x0000000e, 0x0000000f, 0x00000000, 0x00040017,
        0x00000010, 0x00000006, 0x00000002, 0x00040020, 0x00000011, 0x00000001, 0x00000010, 0x0004003b,
        0x00000011, 0x00000012, 0x00000001, 0x0004002b, 0x00000006, 0x00000014, 0x00000000, 0x0004002b,
        0x00000006, 0x00000015, 0x3f800000, 0x00040020, 0x00000019, 0x00000003, 0x00000007, 0x00050036,
        0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x00000010,
        0x00000013, 0x00000012, 0x00050051, 0x00000006, 0x00000016, 0x00000013, 0x00000000, 0x00050051,
        0x00000006, 0x00000017, 0x00000013, 0x00000001, 0x00070050, 0x00000007, 0x00000018, 0x00000016,
        0x00000017, 0x00000014, 0x00000015, 0x00050041, 0x00000019, 0x0000001a, 0x0000000d, 0x0000000f,
        0x0003003e, 0x0000001a, 0x00000018, 0x000100fd, 0x00010038,
    ];

    /// Validated SPIR-V 1.6 fragment shader: reads `vec4 color` from push constants, writes `loc 0`.
    pub(crate) const MINIMAL_FRAG_SPV: &[u32] = &[
        0x07230203, 0x00010600, 0x0008000b, 0x00000012, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
        0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
        0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x00030010,
        0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001cc, 0x00040005, 0x00000004, 0x6e69616d,
        0x00000000, 0x00050005, 0x00000009, 0x5f74756f, 0x6f6c6f63, 0x00000072, 0x00030005, 0x0000000a,
        0x00004350, 0x00050006, 0x0000000a, 0x00000000, 0x6f6c6f63, 0x00000072, 0x00030005, 0x0000000c,
        0x00006370, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00030047, 0x0000000a, 0x00000002,
        0x00050048, 0x0000000a, 0x00000000, 0x00000023, 0x00000000, 0x00020013, 0x00000002, 0x00030021,
        0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006,
        0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009,
        0x00000003, 0x0003001e, 0x0000000a, 0x00000007, 0x00040020, 0x0000000b, 0x00000009, 0x0000000a,
        0x0004003b, 0x0000000b, 0x0000000c, 0x00000009, 0x00040015, 0x0000000d, 0x00000020, 0x00000001,
        0x0004002b, 0x0000000d, 0x0000000e, 0x00000000, 0x00040020, 0x0000000f, 0x00000009, 0x00000007,
        0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041,
        0x0000000f, 0x00000010, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000007, 0x00000011, 0x00000010,
        0x0003003e, 0x00000009, 0x00000011, 0x000100fd, 0x00010038,
    ];

    /// Validated SPIR-V 1.6 `SPV_EXT_mesh_shader` fullscreen triangle mesh shader.
    pub(crate) const MINIMAL_MESH_SPV: &[u32] = &[
        0x07230203, 0x00010600, 0x0008000b, 0x00000029, 0x00000000, 0x00020011, 0x000014a3, 0x0006000a,
        0x5f565053, 0x5f545845, 0x6873656d, 0x6168735f, 0x00726564, 0x0006000b, 0x00000001, 0x4c534c47,
        0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x000014f5,
        0x00000004, 0x6e69616d, 0x00000000, 0x0000000f, 0x00000022, 0x0006014b, 0x00000004, 0x00000026,
        0x00000007, 0x00000007, 0x00000007, 0x00040010, 0x00000004, 0x0000001a, 0x00000003, 0x00040010,
        0x00000004, 0x00001496, 0x00000001, 0x00030010, 0x00000004, 0x000014b2, 0x00030003, 0x00000002,
        0x000001cc, 0x00060004, 0x455f4c47, 0x6d5f5458, 0x5f687365, 0x64616873, 0x00007265, 0x00040005,
        0x00000004, 0x6e69616d, 0x00000000, 0x00070005, 0x0000000c, 0x4d5f6c67, 0x50687365, 0x65567265,
        0x78657472, 0x00545845, 0x00060006, 0x0000000c, 0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69,
        0x00070006, 0x0000000c, 0x00000001, 0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000, 0x00070006,
        0x0000000c, 0x00000002, 0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x0000000c,
        0x00000003, 0x435f6c67, 0x446c6c75, 0x61747369, 0x0065636e, 0x00070005, 0x0000000f, 0x4d5f6c67,
        0x56687365, 0x69747265, 0x45736563, 0x00005458, 0x000a0005, 0x00000022, 0x505f6c67, 0x696d6972,
        0x65766974, 0x61697254, 0x656c676e, 0x69646e49, 0x45736563, 0x00005458, 0x00030047, 0x0000000c,
        0x00000002, 0x00050048, 0x0000000c, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000000c,
        0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x0000000c, 0x00000002, 0x0000000b, 0x00000003,
        0x00050048, 0x0000000c, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x00000022, 0x0000000b,
        0x000014b0, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006,
        0x00000020, 0x00000000, 0x0004002b, 0x00000006, 0x00000007, 0x00000001, 0x0004002b, 0x00000006,
        0x00000008, 0x00000003, 0x00030016, 0x00000009, 0x00000020, 0x00040017, 0x0000000a, 0x00000009,
        0x00000004, 0x0004001c, 0x0000000b, 0x00000009, 0x00000007, 0x0006001e, 0x0000000c, 0x0000000a,
        0x00000009, 0x0000000b, 0x0000000b, 0x0004001c, 0x0000000d, 0x0000000c, 0x00000008, 0x00040020,
        0x0000000e, 0x00000003, 0x0000000d, 0x0004003b, 0x0000000e, 0x0000000f, 0x00000003, 0x00040015,
        0x00000010, 0x00000020, 0x00000001, 0x0004002b, 0x00000010, 0x00000011, 0x00000000, 0x0004002b,
        0x00000009, 0x00000012, 0xbf800000, 0x0004002b, 0x00000009, 0x00000013, 0x00000000, 0x0004002b,
        0x00000009, 0x00000014, 0x3f800000, 0x0007002c, 0x0000000a, 0x00000015, 0x00000012, 0x00000012,
        0x00000013, 0x00000014, 0x00040020, 0x00000016, 0x00000003, 0x0000000a, 0x0004002b, 0x00000010,
        0x00000018, 0x00000001, 0x0004002b, 0x00000009, 0x00000019, 0x40400000, 0x0007002c, 0x0000000a,
        0x0000001a, 0x00000019, 0x00000012, 0x00000013, 0x00000014, 0x0004002b, 0x00000010, 0x0000001c,
        0x00000002, 0x0007002c, 0x0000000a, 0x0000001d, 0x00000012, 0x00000019, 0x00000013, 0x00000014,
        0x00040017, 0x0000001f, 0x00000006, 0x00000003, 0x0004001c, 0x00000020, 0x0000001f, 0x00000007,
        0x00040020, 0x00000021, 0x00000003, 0x00000020, 0x0004003b, 0x00000021, 0x00000022, 0x00000003,
        0x0004002b, 0x00000006, 0x00000023, 0x00000000, 0x0004002b, 0x00000006, 0x00000024, 0x00000002,
        0x0006002c, 0x0000001f, 0x00000025, 0x00000023, 0x00000007, 0x00000024, 0x00040020, 0x00000026,
        0x00000003, 0x0000001f, 0x0006002c, 0x0000001f, 0x00000028, 0x00000007, 0x00000007, 0x00000007,
        0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x000314af,
        0x00000008, 0x00000007, 0x00060041, 0x00000016, 0x00000017, 0x0000000f, 0x00000011, 0x00000011,
        0x0003003e, 0x00000017, 0x00000015, 0x00060041, 0x00000016, 0x0000001b, 0x0000000f, 0x00000018,
        0x00000011, 0x0003003e, 0x0000001b, 0x0000001a, 0x00060041, 0x00000016, 0x0000001e, 0x0000000f,
        0x0000001c, 0x00000011, 0x0003003e, 0x0000001e, 0x0000001d, 0x00050041, 0x00000026, 0x00000027,
        0x00000022, 0x00000011, 0x0003003e, 0x00000027, 0x00000025, 0x000100fd, 0x00010038,
    ];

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
        let expected_stages = VulkanPipeline::victory_abi_pc_stages(&dev);

        // 1. Compute PSOs with identical descriptor/sampler sets share a single canonical
        //    VkPipelineLayout (fixed maxPushConstantsSize.min(256) push constant range),
        //    regardless of per-shader push_constant_bytes (0B, 16B, 64B, 128B, ...).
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
                push_constant_bytes: 16,
                static_samplers: &[],
            },
        )
        .expect("pso2");
        assert_eq!(
            pso1.layout, pso2.layout,
            "compute PSOs with different PC sizes must share 1 canonical layout"
        );
        assert_eq!(pso1.push_constant_bytes, 64);
        assert_eq!(pso2.push_constant_bytes, 16);
        assert_eq!(pso1.push_constant_stages, expected_stages);
        assert_eq!(pso2.push_constant_stages, expected_stages);
        assert!(!pso1.has_static_samplers());
        assert_eq!(pso1.static_sampler_set_layout(), None);
        assert_eq!(dev.cached_pipeline_layout_count(), 1);

        // 2. Zero-PC PSO also shares the canonical layout while preserving push_constant_bytes == 0.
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
        assert_eq!(pso_zero_pc.layout, pso1.layout);
        assert_eq!(pso_zero_pc.push_constant_bytes, 0);
        assert_eq!(dev.cached_pipeline_layout_count(), 1);

        // 3. Static-sampler compute PSOs with identical sampler descs share 1 layout even with
        //    different PC sizes (128B vs 32B).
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
                push_constant_bytes: 32,
                static_samplers: &samplers,
            },
        )
        .expect("pso_s2");
        assert_eq!(pso_s1.layout, pso_s2.layout);
        assert_ne!(pso_s1.layout, pso1.layout);
        assert!(pso_s1.has_static_samplers());
        assert!(pso_s2.has_static_samplers());
        assert_eq!(
            pso_s1.static_sampler_set_layout(),
            pso_s2.static_sampler_set_layout()
        );
        assert!(pso_s1.static_sampler_set_layout().is_some());
        assert_eq!(pso_s1.push_constant_bytes, 128);
        assert_eq!(pso_s2.push_constant_bytes, 32);
        assert_eq!(dev.cached_pipeline_layout_count(), 2);

        // 4. Verify CommandRecorder binds Sets 0 & 1 ONCE per CB across ALL Victory ABI layouts
        //    (even when switching between Set-2-less pso1/pso2 and Set-2 pso_s1/pso_s2!) and
        //    dedups Set 2 embedded samplers, executing cleanly on GPU.
        let mut ring = CommandRing::new(dev.clone()).expect("CommandRing::new");
        {
            let mut rec = ring.begin().expect("begin");
            assert_eq!(rec.victory_abi_pc_stages(), expected_stages);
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

            // Switching to pso2 (different shader PC size, same canonical layout): 0 extra emits!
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

            // Switch to static-sampler layout (pso_s1 -> pso_s2): 0 extra Set 0/1 offset emits
            // (Vulkan §14.2.2 compatible!) + 1 embedded Set 2 bind total.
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
            assert_eq!(
                rec.desc_offset_emits, 1,
                "Set 0 & 1 offsets must persist across distinct Set 2 Victory ABI layouts"
            );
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
            assert_eq!(rec.desc_offset_emits, 1, "pso_s2 must hit Sets 0 & 1 cache");
            assert_eq!(rec.embedded_sampler_emits, 1, "pso_s2 must hit embedded sampler cache");
            rec.dispatch(1, 1, 1);

            rec.submit_and_wait().expect("submit batch 1");
        }

        // 5. Safe drop: dropping pso1 MUST NOT destroy the shared VkPipelineLayout still used by pso2.
        drop(pso1);
        assert_eq!(dev.cached_pipeline_layout_count(), 2);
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
            rec.push_victory_abi(pso2.layout, pso2.push_constant_stages, &[], &[9u32; 4])
                .expect("push pso2 after pso1 drop");
            rec.dispatch(1, 1, 1);
            rec.submit_and_wait().expect("submit after pso1 drop");
        }

        // 6. Dropping all remaining pipelines cleanly frees every cached layout (0 leaks).
        drop(pso2);
        assert_eq!(dev.cached_pipeline_layout_count(), 2);
        drop(pso_zero_pc);
        assert_eq!(dev.cached_pipeline_layout_count(), 1);
        drop(pso_s1);
        assert_eq!(dev.cached_pipeline_layout_count(), 1);
        drop(pso_s2);
        assert_eq!(dev.cached_pipeline_layout_count(), 0);
    }

    #[test]
    fn unified_victory_abi_stages_sets01_once_and_set2_dedup() {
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
        let cs_spv = minimal_compute_spirv();

        let expected_stages = vk::ShaderStageFlags::ALL_GRAPHICS
            | vk::ShaderStageFlags::COMPUTE
            | if dev.caps.has_mesh_shader {
                vk::ShaderStageFlags::MESH_EXT
            } else {
                vk::ShaderStageFlags::empty()
            };
        assert_eq!(VulkanPipeline::victory_abi_pc_stages(&dev), expected_stages);

        let samp_a = [StaticSamplerDesc::default()];
        let samp_b = [StaticSamplerDesc {
            mag_filter: vk::Filter::NEAREST,
            min_filter: vk::Filter::NEAREST,
            ..Default::default()
        }];

        let vs_state = GraphicsPipelineState {
            color_formats: vec![vk::Format::R8G8B8A8_UNORM],
            vertex_bindings: vec![vk::VertexInputBindingDescription {
                binding: 0,
                stride: 8,
                input_rate: vk::VertexInputRate::VERTEX,
            }],
            vertex_attributes: vec![vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            }],
            dynamic_vertex_stride: true,
            ..Default::default()
        };
        let depth_only_state = GraphicsPipelineState {
            color_formats: Vec::new(),
            depth_format: vk::Format::D32_SFLOAT,
            depth_test_enable: true,
            depth_write_enable: true,
            ..vs_state.clone()
        };

        // Create CS, VS+PS, VS depth-only, MS+PS, MS depth-only across empty / Set2 A / Set2 B.
        let cs_none = VulkanPipeline::new_compute(
            dev.clone(),
            None,
            res_heap.set_layout,
            samp_heap.set_layout,
            &ComputePipelineCreate {
                spirv: &cs_spv,
                entry_point: "main",
                push_constant_bytes: 32,
                static_samplers: &[],
            },
        )
        .expect("cs_none");
        let cs_a = VulkanPipeline::new_compute(
            dev.clone(),
            None,
            res_heap.set_layout,
            samp_heap.set_layout,
            &ComputePipelineCreate {
                spirv: &cs_spv,
                entry_point: "main",
                push_constant_bytes: 64,
                static_samplers: &samp_a,
            },
        )
        .expect("cs_a");
        let cs_b = VulkanPipeline::new_compute(
            dev.clone(),
            None,
            res_heap.set_layout,
            samp_heap.set_layout,
            &ComputePipelineCreate {
                spirv: &cs_spv,
                entry_point: "main",
                push_constant_bytes: 16,
                static_samplers: &samp_b,
            },
        )
        .expect("cs_b");

        let vs_ps_a = VulkanPipeline::new_graphics(
            dev.clone(),
            None,
            res_heap.set_layout,
            samp_heap.set_layout,
            &GraphicsPipelineCreate {
                geometry: GeometryStage::Vertex {
                    spirv: MINIMAL_VERT_SPV,
                    entry_point: "main",
                },
                pixel: Some((MINIMAL_FRAG_SPV, "main")),
                push_constant_bytes: 16,
                static_samplers: &samp_a,
                state: &vs_state,
            },
        )
        .expect("vs_ps_a");
        let vs_ps_b = VulkanPipeline::new_graphics(
            dev.clone(),
            None,
            res_heap.set_layout,
            samp_heap.set_layout,
            &GraphicsPipelineCreate {
                geometry: GeometryStage::Vertex {
                    spirv: MINIMAL_VERT_SPV,
                    entry_point: "main",
                },
                pixel: Some((MINIMAL_FRAG_SPV, "main")),
                push_constant_bytes: 16,
                static_samplers: &samp_b,
                state: &vs_state,
            },
        )
        .expect("vs_ps_b");
        let vs_depth_none = VulkanPipeline::new_graphics(
            dev.clone(),
            None,
            res_heap.set_layout,
            samp_heap.set_layout,
            &GraphicsPipelineCreate {
                geometry: GeometryStage::Vertex {
                    spirv: MINIMAL_VERT_SPV,
                    entry_point: "main",
                },
                pixel: None,
                push_constant_bytes: 16,
                static_samplers: &[],
                state: &depth_only_state,
            },
        )
        .expect("vs_depth_none");

        // All stages share the EXACT canonical push-constant stage flags AND identical
        // VkPipelineLayout whenever Set 2 static samplers match (even across CS / VS / depth-only!).
        assert_eq!(cs_none.push_constant_stages, expected_stages);
        assert_eq!(cs_a.push_constant_stages, expected_stages);
        assert_eq!(cs_b.push_constant_stages, expected_stages);
        assert_eq!(vs_ps_a.push_constant_stages, expected_stages);
        assert_eq!(vs_ps_b.push_constant_stages, expected_stages);
        assert_eq!(vs_depth_none.push_constant_stages, expected_stages);

        assert_eq!(
            cs_none.layout, vs_depth_none.layout,
            "CS and VS depth-only with no static samplers must share ONE VkPipelineLayout"
        );
        assert_eq!(
            cs_a.layout, vs_ps_a.layout,
            "CS and VS+PS with identical static samplers must share ONE VkPipelineLayout"
        );
        assert_eq!(
            cs_b.layout, vs_ps_b.layout,
            "CS and VS+PS with Set 2 B must share ONE VkPipelineLayout"
        );
        assert_eq!(
            cs_a.static_sampler_set_layout(),
            vs_ps_a.static_sampler_set_layout()
        );
        assert_ne!(
            vs_ps_a.static_sampler_set_layout(),
            vs_ps_b.static_sampler_set_layout()
        );

        let ms_ps_a = if dev.caps.has_mesh_shader {
            let ms_state = GraphicsPipelineState {
                color_formats: vec![vk::Format::R8G8B8A8_UNORM],
                ..Default::default()
            };
            let pso = VulkanPipeline::new_graphics(
                dev.clone(),
                None,
                res_heap.set_layout,
                samp_heap.set_layout,
                &GraphicsPipelineCreate {
                    geometry: GeometryStage::Mesh {
                        spirv: MINIMAL_MESH_SPV,
                        entry_point: "main",
                    },
                    pixel: Some((MINIMAL_FRAG_SPV, "main")),
                    push_constant_bytes: 16,
                    static_samplers: &samp_a,
                    state: &ms_state,
                },
            )
            .expect("ms_ps_a");
            assert_eq!(pso.push_constant_stages, expected_stages);
            assert_eq!(
                pso.layout, vs_ps_a.layout,
                "MS+PS and VS+PS sharing Set 2 A must share ONE VkPipelineLayout"
            );
            assert_eq!(
                pso.static_sampler_set_layout(),
                vs_ps_a.static_sampler_set_layout()
            );
            Some(pso)
        } else {
            None
        };

        let ms_depth_none = if dev.caps.has_mesh_shader {
            let ms_depth_state = GraphicsPipelineState {
                color_formats: Vec::new(),
                depth_format: vk::Format::D32_SFLOAT,
                depth_test_enable: true,
                depth_write_enable: true,
                ..Default::default()
            };
            let pso = VulkanPipeline::new_graphics(
                dev.clone(),
                None,
                res_heap.set_layout,
                samp_heap.set_layout,
                &GraphicsPipelineCreate {
                    geometry: GeometryStage::Mesh {
                        spirv: MINIMAL_MESH_SPV,
                        entry_point: "main",
                    },
                    pixel: None,
                    push_constant_bytes: 16,
                    static_samplers: &[],
                    state: &ms_depth_state,
                },
            )
            .expect("ms_depth_none");
            assert_eq!(pso.push_constant_stages, expected_stages);
            assert_eq!(pso.layout, cs_none.layout);
            Some(pso)
        } else {
            None
        };

        // Only 3 cached VkPipelineLayouts total: (none, Set2 A, Set2 B)!
        assert_eq!(dev.cached_pipeline_layout_count(), 3);

        // Execute a real CB switching across CS (none -> A -> B -> A) AND Graphics
        // (VS+PS A -> VS depth-only none -> MS+PS A -> MS depth-only none -> VS+PS B -> VS+PS A)
        // verifying Sets 0 & 1 bind ONCE per bind point and Set 2 dedups across VS/MS/depth-only!
        let rt = VulkanTexture::new_2d(
            dev.clone(),
            16,
            16,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        )
        .expect("rt");
        let sub = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 16,
                height: 16,
            },
        };
        let vp = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let green: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
        let green_bytes: [u8; 16] = unsafe { std::mem::transmute(green) };

        let mut ring = CommandRing::new(dev.clone()).expect("ring");
        {
            let mut rec = ring.begin().expect("begin");
            rec.bind_descriptor_buffers(&res_heap, &samp_heap)
                .expect("prebind buffers");

            // Compute: cs_none -> cs_a -> cs_b -> cs_a (Sets 0 & 1 emitted ONCE total!).
            rec.bind_compute_pipeline(&cs_none);
            rec.bind_pipeline_descriptors(&cs_none, &res_heap, &samp_heap)
                .expect("cs_none desc");
            rec.dispatch(1, 1, 1);
            assert_eq!(rec.desc_offset_emits, 1);
            assert_eq!(rec.embedded_sampler_emits, 0);

            rec.bind_compute_pipeline(&cs_a);
            rec.bind_pipeline_descriptors(&cs_a, &res_heap, &samp_heap)
                .expect("cs_a desc");
            rec.dispatch(1, 1, 1);
            assert_eq!(rec.desc_offset_emits, 1, "CS Sets 0 & 1 bound once per CB");
            assert_eq!(rec.embedded_sampler_emits, 1, "CS Set 2 A bound once");

            rec.bind_compute_pipeline(&cs_b);
            rec.bind_pipeline_descriptors(&cs_b, &res_heap, &samp_heap)
                .expect("cs_b desc");
            rec.dispatch(1, 1, 1);
            assert_eq!(rec.desc_offset_emits, 1, "CS Sets 0 & 1 survive Set 2 A -> B");
            assert_eq!(rec.embedded_sampler_emits, 2, "CS Set 2 B emitted on change");

            rec.bind_compute_pipeline(&cs_none);
            rec.bind_pipeline_descriptors(&cs_none, &res_heap, &samp_heap)
                .expect("cs_none 2");
            rec.dispatch(1, 1, 1);
            assert_eq!(rec.desc_offset_emits, 1);
            assert_eq!(rec.embedded_sampler_emits, 2);

            // Returning to cs_b after Set-2-less cs_none must STILL hit Set 2 B cache!
            rec.bind_compute_pipeline(&cs_b);
            rec.bind_pipeline_descriptors(&cs_b, &res_heap, &samp_heap)
                .expect("cs_b 2");
            rec.dispatch(1, 1, 1);
            assert_eq!(rec.desc_offset_emits, 1);
            assert_eq!(
                rec.embedded_sampler_emits, 2,
                "CS Set 2 B must survive intervening Set-2-less dispatch"
            );

            // Graphics pass: VS+PS(A) -> VS depth-only(none) -> MS+PS(A) -> MS depth-only(none) -> VS+PS(B) -> MS+PS(A).
            rec.image_barrier(
                rt.image,
                sub,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
            rec.begin_rendering(area, &[ColorAttachment::clear(rt.view, [0.0; 4])], None);
            rec.set_viewport(vp);
            rec.set_scissor(area);

            // 1. VS+PS (Set 2 A): emits 1 Graphics Sets 0&1 offset + 1 Graphics Set 2 A bind.
            rec.bind_graphics_pipeline(&vs_ps_a);
            rec.bind_pipeline_descriptors(&vs_ps_a, &res_heap, &samp_heap)
                .expect("vs_ps_a desc");
            rec.push_constants_victory_abi(&vs_ps_a, 0, &green_bytes);
            assert_eq!(rec.desc_offset_emits, 2, "1st Graphics Sets 0 & 1 bind");
            assert_eq!(rec.embedded_sampler_emits, 3, "1st Graphics Set 2 A bind");

            // 2. Depth-only VS (no Set 2): 0 emits, preserves Graphics Set 2 A!
            rec.bind_graphics_pipeline(&vs_depth_none);
            rec.bind_pipeline_descriptors(&vs_depth_none, &res_heap, &samp_heap)
                .expect("vs_depth_none desc");
            assert_eq!(rec.desc_offset_emits, 2);
            assert_eq!(rec.embedded_sampler_emits, 3);

            // 3. MS+PS (Set 2 A) & MS depth-only (no Set 2): 0 extra emits!
            if let Some(ref ms) = ms_ps_a {
                rec.bind_graphics_pipeline(ms);
                rec.bind_pipeline_descriptors(ms, &res_heap, &samp_heap)
                    .expect("ms_ps_a desc");
                rec.draw_mesh_tasks(1, 1, 1).expect("draw_mesh_tasks");
                assert_eq!(rec.desc_offset_emits, 2, "MS+PS must hit Graphics Sets 0 & 1 cache");
                assert_eq!(
                    rec.embedded_sampler_emits, 3,
                    "MS+PS sharing Set 2 A must hit Graphics Set 2 cache after depth-only switch"
                );
            }
            if let Some(ref ms_d) = ms_depth_none {
                rec.bind_graphics_pipeline(ms_d);
                rec.bind_pipeline_descriptors(ms_d, &res_heap, &samp_heap)
                    .expect("ms_depth_none desc");
                assert_eq!(rec.desc_offset_emits, 2);
                assert_eq!(rec.embedded_sampler_emits, 3);
            }

            // 4. VS+PS (Set 2 B): 0 Sets 0&1 emits, +1 Set 2 emit!
            rec.bind_graphics_pipeline(&vs_ps_b);
            rec.bind_pipeline_descriptors(&vs_ps_b, &res_heap, &samp_heap)
                .expect("vs_ps_b desc");
            assert_eq!(rec.desc_offset_emits, 2, "Set 2 B switch must NOT re-emit Sets 0 & 1");
            assert_eq!(rec.embedded_sampler_emits, 4, "Set 2 B change must emit once");

            // 5. Back to MS+PS (Set 2 A) via legacy bind_descriptor_heaps + bind_embedded_samplers:
            //    0 Sets 0&1 emits, +1 Set 2 emit!
            if let Some(ref ms) = ms_ps_a {
                rec.bind_graphics_pipeline(ms);
                rec.bind_descriptor_heaps(
                    vk::PipelineBindPoint::GRAPHICS,
                    ms.layout,
                    &res_heap,
                    &samp_heap,
                )
                .expect("legacy bind_descriptor_heaps");
                rec.bind_embedded_samplers(vk::PipelineBindPoint::GRAPHICS, ms.layout, 2)
                    .expect("legacy bind_embedded_samplers");
                rec.draw_mesh_tasks(1, 1, 1).expect("draw_mesh_tasks 2");
                assert_eq!(rec.desc_offset_emits, 2);
                assert_eq!(rec.embedded_sampler_emits, 5);
            }

            rec.end_rendering();
            rec.submit_and_wait().expect("submit unified batch");
        }
    }
}
