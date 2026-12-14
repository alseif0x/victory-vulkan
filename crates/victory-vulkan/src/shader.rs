//! DXIL -> SPIR-V 1.6 shader compiler FFI (`HansKristian-Work/dxil-spirv`)
//! and Vulkan `VkShaderModule` / `VkComputePipeline` helpers.

use std::collections::HashMap;
#[cfg(feature = "dxil-spirv")]
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ffi::CString;
#[cfg(feature = "dxil-spirv")]
use std::ptr;

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::device::VulkanDevice;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderStage {
    Unknown = 0,
    Vertex = 1,
    Hull = 2,
    Domain = 3,
    Geometry = 4,
    Pixel = 5,
    Compute = 6,
    Intersection = 7,
    ClosestHit = 8,
    Miss = 9,
    AnyHit = 10,
    RayGeneration = 11,
    Callable = 12,
    Amplification = 13,
    Mesh = 14,
}

impl From<i32> for ShaderStage {
    fn from(v: i32) -> Self {
        match v {
            1 => Self::Vertex,
            2 => Self::Hull,
            3 => Self::Domain,
            4 => Self::Geometry,
            5 => Self::Pixel,
            6 => Self::Compute,
            7 => Self::Intersection,
            8 => Self::ClosestHit,
            9 => Self::Miss,
            10 => Self::AnyHit,
            11 => Self::RayGeneration,
            12 => Self::Callable,
            13 => Self::Amplification,
            14 => Self::Mesh,
            _ => Self::Unknown,
        }
    }
}

/// Register space used by `victory-shader` for per-stage root constants (`b0`).
pub const VICTORY_USER_DATA_SPACE: u32 = 0;
/// Register space used by `victory-shader` for 64-bit BDA root CBV/SRV/UAV descriptors.
pub const VICTORY_ROOT_VIEW_SPACE: u32 = 1;
/// Register space used by `victory-shader` for per-stage static samplers (`s0..`).
pub const VICTORY_SAMPLER_SPACE: u32 = 0;

/// Resource class for a `victory-shader` root descriptor in `space 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResourceClass {
    Cbv = 0,
    Srv = 1,
    Uav = 2,
}

/// One root descriptor entry (`b<slot>`, `t<slot>`, or `u<slot>` in `space 1`)
/// packed into the Vulkan push-constant BDA array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VictoryRootDescriptor {
    pub slot: u32,
    pub class: ResourceClass,
}

/// Exact `victory-shader` root-signature ABI mapping onto Vulkan 1.4:
/// - Push constants `[0 .. 8 * root_descriptors.len())`: 64-bit BDA root descriptors (`space 1`)
/// - Push constants `[8 * N .. +4 * total_root_constant_words)`: per-stage `b0, space 0` user data
/// - Set 0, Binding 0: SM 6.6 `ResourceDescriptorHeap` (`VK_EXT_descriptor_buffer`)
/// - Set 1, Binding 0: SM 6.6 `SamplerDescriptorHeap` (`VK_EXT_descriptor_buffer`)
/// - Set 2, Binding `static_sampler_binding_base + n`: `s<n>, space 0` immutable `VkSampler`s
#[derive(Debug, Clone, Default)]
pub struct VictoryAbiSpec {
    /// 32-bit word offset of this stage's `b0, space 0` root constants inside the
    /// root-constant section (after the 64-bit BDA root descriptors).
    pub user_data_word_offset: u32,
    /// Total 32-bit root constant words across all stages in the pipeline.
    pub total_root_constant_words: u32,
    /// Ordered list of root descriptors (`space 1`) exposed as 64-bit BDA push constants.
    /// Index `i` maps to `root_constant_index = i` (byte offset `8 * i`).
    pub root_descriptors: Vec<VictoryRootDescriptor>,
    /// Minimum number of 64-bit root descriptor slots to reserve in push constants
    /// (useful when compiling standalone DXIL files with `auto_assign_root_descriptors = true`).
    pub reserved_root_descriptors: u32,
    /// If `true`, any `space 1` binding not pre-listed in `root_descriptors` is
    /// assigned the next available BDA slot up to `reserved_root_descriptors`.
    pub auto_assign_root_descriptors: bool,
    /// Binding offset in Vulkan descriptor set 2 for this stage's `s0.., space 0` static samplers.
    pub static_sampler_binding_base: u32,
}

impl VictoryAbiSpec {
    /// Total push constant block size in bytes emitted by `dxil-spirv`:
    /// `8 * root_descriptor_count + 4 * total_root_constant_words`.
    pub fn push_constant_bytes(&self) -> u32 {
        let rd_count = (self.root_descriptors.len() as u32).max(self.reserved_root_descriptors);
        rd_count * 8 + self.total_root_constant_words * 4
    }
}

/// Compilation options controlling how DXIL bindings map onto Vulkan descriptor heaps.
#[derive(Debug, Clone, Copy, Default)]
pub struct CompileOptions {
    /// When `true`, maps classic D3D12 descriptor-table bindings (`tN`, `uN`, `bN`)
    /// onto the unified bindless `DescriptorBufferHeap` at `(set = 0, binding = 0)`
    /// indexed by root constant `0` + `register_index` (in addition to SM 6.6
    /// `ResourceDescriptorHeap` / `SamplerDescriptorHeap`).
    pub bindless_tables: bool,
    /// Number of 32-bit root constant words exposed via Vulkan push constants.
    pub root_constant_words: u32,
}

/// Device shader-compilation capabilities propagated from `VulkanDevice` to `dxil-spirv`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShaderCompileCaps {
    pub subgroup_min_size: u32,
    pub subgroup_max_size: u32,
    pub supports_maximal_reconvergence: bool,
    pub supports_quad_control: bool,
    pub supports_float_controls2: bool,
}

static DEFAULT_COMPILE_CAPS: std::sync::RwLock<ShaderCompileCaps> =
    std::sync::RwLock::new(ShaderCompileCaps {
        subgroup_min_size: 0,
        subgroup_max_size: 0,
        supports_maximal_reconvergence: false,
        supports_quad_control: false,
        supports_float_controls2: false,
    });

/// Stores the process-wide default [`ShaderCompileCaps`] discovered by [`VulkanDevice::new`].
pub fn set_default_compile_caps(caps: ShaderCompileCaps) {
    if let Ok(mut guard) = DEFAULT_COMPILE_CAPS.write() {
        *guard = caps;
    }
}

/// Returns the current process-wide default [`ShaderCompileCaps`].
pub fn default_compile_caps() -> ShaderCompileCaps {
    DEFAULT_COMPILE_CAPS
        .read()
        .map(|g| *g)
        .unwrap_or_default()
}

/// Output of translating a DXIL container/bitcode blob into SPIR-V 1.6 words.
#[derive(Debug, Clone)]
pub struct CompiledSpirv {
    pub stage: ShaderStage,
    pub entry_point: String,
    pub words: Vec<u32>,
    pub workgroup_size: Option<[u32; 3]>,
}

/// Resolved Vulkan stage-I/O location, component, and flags for one semantic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StageIoSlot {
    pub location: u32,
    pub component: u32,
    pub flags: u32,
}

/// Optional semantic-based vertex-input and cross-stage I/O linkage for
/// `DxilConverter::compile_victory_shader_with_io`.
pub struct StageIoLinkage<'a> {
    /// Ordered `(SEMANTIC_UPPER, semantic_index)` from `D3D12_INPUT_ELEMENT_DESC`
    /// (Vulkan attribute location == slice index). Applied ONLY to `ShaderStage::Vertex`.
    pub vertex_inputs: Option<&'a [(String, u32)]>,
    /// Producer stage output map `(SEMANTIC_UPPER, semantic_index) -> StageIoSlot`.
    /// Applied to `ShaderStage::Geometry` and `ShaderStage::Pixel` (NEVER `Vertex`).
    pub stage_inputs: Option<&'a HashMap<(String, u32), StageIoSlot>>,
    /// When `Some`, records this stage's emitted user outputs `(SEMANTIC_UPPER, semantic_index) -> StageIoSlot`.
    pub stage_outputs_out: Option<&'a mut HashMap<(String, u32), StageIoSlot>>,
}

/// Wrapper around the `dxil-spirv` C API.
pub struct DxilConverter;

#[cfg(feature = "dxil-spirv")]
mod dxil_ffi {
    use super::*;

#[repr(C)]
struct DxilSpvCompiledSpirv {
    data: *const c_void,
    size: usize,
}

#[repr(C)]
struct DxilSpvOptionBase {
    ty: c_int,
}

#[repr(C)]
struct DxilSpvOptionBool {
    base: DxilSpvOptionBase,
    enable: u8,
}

#[repr(C)]
struct DxilSpvOptionScalarBlockLayout {
    base: DxilSpvOptionBase,
    supported: u8,
    supports_per_component_robustness: u8,
}

#[repr(C)]
struct DxilSpvOptionPreciseControl {
    base: DxilSpvOptionBase,
    force_precise: u8,
    propagate_precise: u8,
}

#[repr(C)]
struct DxilSpvOptionSubgroupProperties {
    base: DxilSpvOptionBase,
    minimum_size: c_uint,
    maximum_size: c_uint,
}

#[repr(C)]
struct DxilSpvOptionQuadControlReconvergence {
    base: DxilSpvOptionBase,
    supports_quad_control: u8,
    supports_maximal_reconvergence: u8,
    force_maximal_reconvergence: u8,
}

#[repr(C)]
struct DxilSpvOptionShaderQuirk {
    base: DxilSpvOptionBase,
    quirk: c_int,
}

#[repr(C)]
struct DxilSpvD3dBinding {
    stage: c_int,
    kind: c_int,
    resource_index: c_uint,
    register_space: c_uint,
    register_index: c_uint,
    range_size: c_uint,
    alignment: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DxilSpvBindless {
    heap_root_offset: c_uint,
    use_heap: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DxilSpvVulkanBinding {
    set: c_uint,
    binding: c_uint,
    root_constant_index: c_uint,
    bindless: DxilSpvBindless,
    descriptor_type: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DxilSpvPushConstantMapping {
    offset_in_words: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy)]
union DxilSpvCbvVulkanUnion {
    uniform_binding: DxilSpvVulkanBinding,
    push_constant: DxilSpvPushConstantMapping,
}

#[repr(C)]
struct DxilSpvSrvVulkanBinding {
    buffer_binding: DxilSpvVulkanBinding,
    offset_binding: DxilSpvVulkanBinding,
}

#[repr(C)]
struct DxilSpvUavD3dBinding {
    d3d_binding: DxilSpvD3dBinding,
    has_counter: u8,
}

#[repr(C)]
struct DxilSpvUavVulkanBinding {
    buffer_binding: DxilSpvVulkanBinding,
    counter_binding: DxilSpvVulkanBinding,
    offset_binding: DxilSpvVulkanBinding,
}

#[repr(C)]
struct DxilSpvCbvVulkanBinding {
    vulkan: DxilSpvCbvVulkanUnion,
    push_constant: u8,
}

#[repr(C)]
struct DxilSpvD3dVertexInput {
    semantic: *const c_char,
    semantic_index: u32,
    start_row: u32,
    rows: u32,
}

#[repr(C)]
struct DxilSpvVulkanVertexInput {
    location: u32,
}

#[repr(C)]
struct DxilSpvD3dShaderStageIo {
    semantic: *const c_char,
    semantic_index: u32,
    start_row: u32,
    rows: u32,
}

#[repr(C)]
struct DxilSpvVulkanShaderStageIo {
    location: u32,
    component: u32,
    flags: u32,
}

const DXIL_SPV_SUCCESS: c_int = 0;
const DXIL_SPV_TRUE: u8 = 1;
const DXIL_SPV_FALSE: u8 = 0;
const DXIL_SPV_OPTION_SHADER_DEMOTE_TO_HELPER: c_int = 1;
const DXIL_SPV_OPTION_BINDLESS_CBV_SSBO_EMULATION: c_int = 6;
const DXIL_SPV_OPTION_PHYSICAL_STORAGE_BUFFER: c_int = 7;
const DXIL_SPV_OPTION_TYPED_UAV_READ_WITHOUT_FORMAT: c_int = 10;
const DXIL_SPV_OPTION_SHADER_I8_DOT: c_int = 17;
const DXIL_SPV_OPTION_SCALAR_BLOCK_LAYOUT: c_int = 20;
const DXIL_SPV_OPTION_BARYCENTRIC_KHR: c_int = 21;
#[allow(dead_code)]
const DXIL_SPV_OPTION_ROBUST_PHYSICAL_CBV_LOAD: c_int = 22;
const DXIL_SPV_OPTION_STRICT_HELPER_LANE_WAVE_OPS: c_int = 27;
const DXIL_SPV_OPTION_DEAD_CODE_ELIMINATE: c_int = 29;
const DXIL_SPV_OPTION_PRECISE_CONTROL: c_int = 30;
const DXIL_SPV_OPTION_SUBGROUP_PROPERTIES: c_int = 34;
// NOTE: DXIL_SPV_OPTION_DESCRIPTOR_HEAP_ROBUSTNESS (35) requires either a bound
// ResourceDescriptorHeapSize UBO or RawDescriptorHeapView meta-descriptor +
// physical_address_descriptor_stride != 0 (dxil_converter.cpp:3476), otherwise
// dxil_spv_converter_run() fails unconditionally; keep constant defined for ABI reference.
#[allow(dead_code)]
const DXIL_SPV_OPTION_DESCRIPTOR_HEAP_ROBUSTNESS: c_int = 35;
const DXIL_SPV_OPTION_QUAD_CONTROL_RECONVERGENCE: c_int = 37;
const DXIL_SPV_OPTION_SHADER_QUIRK: c_int = 42;
#[allow(dead_code)]
const DXIL_SPV_OPTION_FLOAT_CONTROLS_2: c_int = 54;
const DXIL_SPV_SHADER_QUIRK_FIXUP_RSQRT_INF_NAN: c_int = 10;
const DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY: c_int = 0;
const DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO: c_int = 1;
const DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_BUFFER_DEVICE_ADDRESS: c_int = 3;
const DXIL_SPV_RESOURCE_KIND_RAW_BUFFER: c_int = 11;
const DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER: c_int = 12;

fn zeroed_vk_binding() -> DxilSpvVulkanBinding {
    DxilSpvVulkanBinding {
        set: 0,
        binding: 0,
        root_constant_index: 0,
        bindless: DxilSpvBindless {
            heap_root_offset: 0,
            use_heap: DXIL_SPV_FALSE,
        },
        descriptor_type: DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY,
    }
}

fn is_global_heap(b: &DxilSpvD3dBinding) -> bool {
    b.register_space == u32::MAX && b.register_index == u32::MAX
}

unsafe extern "C" fn remap_srv_bindless(
    userdata: *mut c_void,
    d3d: *const DxilSpvD3dBinding,
    vk_out: *mut DxilSpvSrvVulkanBinding,
) -> u8 {
    let b = unsafe { &*d3d };
    let opts = if userdata.is_null() {
        CompileOptions::default()
    } else {
        unsafe { *userdata.cast::<CompileOptions>() }
    };
    let mut buf = zeroed_vk_binding();
    if is_global_heap(b) {
        buf.bindless.use_heap = DXIL_SPV_TRUE;
        buf.set = 0;
        buf.binding = 0;
    } else if opts.bindless_tables {
        buf.bindless.use_heap = DXIL_SPV_TRUE;
        buf.set = 0;
        buf.binding = 0;
        buf.root_constant_index = 0;
        buf.bindless.heap_root_offset = b.register_index;
    } else {
        buf.set = b.register_space;
        buf.binding = b.register_index;
    }
    if b.kind == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER || b.kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER {
        buf.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
    }
    let mut off = zeroed_vk_binding();
    off.set = 15;
    unsafe {
        *vk_out = DxilSpvSrvVulkanBinding {
            buffer_binding: buf,
            offset_binding: off,
        };
    }
    DXIL_SPV_TRUE
}

unsafe extern "C" fn remap_uav_bindless(
    userdata: *mut c_void,
    d3d: *const DxilSpvUavD3dBinding,
    vk_out: *mut DxilSpvUavVulkanBinding,
) -> u8 {
    let u = unsafe { &*d3d };
    let b = &u.d3d_binding;
    let opts = if userdata.is_null() {
        CompileOptions::default()
    } else {
        unsafe { *userdata.cast::<CompileOptions>() }
    };
    let mut buf = zeroed_vk_binding();
    if is_global_heap(b) {
        buf.bindless.use_heap = DXIL_SPV_TRUE;
        buf.set = 0;
        buf.binding = 0;
    } else if opts.bindless_tables {
        buf.bindless.use_heap = DXIL_SPV_TRUE;
        buf.set = 0;
        buf.binding = 0;
        buf.root_constant_index = 0;
        buf.bindless.heap_root_offset = b.register_index;
    } else {
        buf.set = b.register_space;
        buf.binding = b.register_index;
    }
    if b.kind == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER || b.kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER {
        buf.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
    }
    let mut cnt = zeroed_vk_binding();
    cnt.set = 7;
    if u.has_counter != 0 && (is_global_heap(b) || opts.bindless_tables) {
        cnt.bindless.use_heap = DXIL_SPV_TRUE;
    }
    let mut off = zeroed_vk_binding();
    off.set = 15;
    unsafe {
        *vk_out = DxilSpvUavVulkanBinding {
            buffer_binding: buf,
            counter_binding: cnt,
            offset_binding: off,
        };
    }
    DXIL_SPV_TRUE
}

unsafe extern "C" fn remap_cbv_bindless(
    userdata: *mut c_void,
    d3d: *const DxilSpvD3dBinding,
    vk_out: *mut DxilSpvCbvVulkanBinding,
) -> u8 {
    let b = unsafe { &*d3d };
    let opts = if userdata.is_null() {
        CompileOptions::default()
    } else {
        unsafe { *userdata.cast::<CompileOptions>() }
    };
    let mut uni = zeroed_vk_binding();
    if is_global_heap(b) {
        uni.bindless.use_heap = DXIL_SPV_TRUE;
        uni.set = 0;
        uni.binding = 0;
    } else if opts.bindless_tables {
        uni.bindless.use_heap = DXIL_SPV_TRUE;
        uni.set = 0;
        uni.binding = 0;
        uni.root_constant_index = 0;
        uni.bindless.heap_root_offset = b.register_index;
    } else {
        uni.set = b.register_space;
        uni.binding = b.register_index;
    }
    unsafe {
        *vk_out = DxilSpvCbvVulkanBinding {
            vulkan: DxilSpvCbvVulkanUnion { uniform_binding: uni },
            push_constant: DXIL_SPV_FALSE,
        };
    }
    DXIL_SPV_TRUE
}

unsafe extern "C" fn remap_sampler_bindless(
    userdata: *mut c_void,
    d3d: *const DxilSpvD3dBinding,
    vk_out: *mut DxilSpvVulkanBinding,
) -> u8 {
    let b = unsafe { &*d3d };
    let opts = if userdata.is_null() {
        CompileOptions::default()
    } else {
        unsafe { *userdata.cast::<CompileOptions>() }
    };
    let mut samp = zeroed_vk_binding();
    if is_global_heap(b) {
        samp.bindless.use_heap = DXIL_SPV_TRUE;
        samp.set = 1;
        samp.binding = 0;
    } else if opts.bindless_tables {
        samp.bindless.use_heap = DXIL_SPV_TRUE;
        samp.set = 1;
        samp.binding = 0;
        samp.root_constant_index = 1;
        samp.bindless.heap_root_offset = b.register_index;
    } else {
        samp.set = b.register_space;
        samp.binding = b.register_index;
    }
    unsafe { *vk_out = samp };
    DXIL_SPV_TRUE
}

type SrvRemapperCb = unsafe extern "C" fn(*mut c_void, *const DxilSpvD3dBinding, *mut DxilSpvSrvVulkanBinding) -> u8;
type UavRemapperCb = unsafe extern "C" fn(*mut c_void, *const DxilSpvUavD3dBinding, *mut DxilSpvUavVulkanBinding) -> u8;
type CbvRemapperCb = unsafe extern "C" fn(*mut c_void, *const DxilSpvD3dBinding, *mut DxilSpvCbvVulkanBinding) -> u8;
type SamplerRemapperCb = unsafe extern "C" fn(*mut c_void, *const DxilSpvD3dBinding, *mut DxilSpvVulkanBinding) -> u8;
type VertexInputRemapperCb = unsafe extern "C" fn(*mut c_void, *const DxilSpvD3dVertexInput, *mut DxilSpvVulkanVertexInput) -> u8;
type StageIoRemapperCb = unsafe extern "C" fn(*mut c_void, *const DxilSpvD3dShaderStageIo, *mut DxilSpvVulkanShaderStageIo) -> u8;

unsafe extern "C" {
    fn dxil_spv_get_version(major: *mut c_uint, minor: *mut c_uint, patch: *mut c_uint);
    fn dxil_spv_begin_thread_allocator_context();
    fn dxil_spv_end_thread_allocator_context();
    fn dxil_spv_parse_dxil_blob(
        data: *const c_void,
        size: usize,
        blob: *mut *mut c_void,
    ) -> c_int;
    fn dxil_spv_parse_dxil(
        data: *const c_void,
        size: usize,
        blob: *mut *mut c_void,
    ) -> c_int;
    fn dxil_spv_parsed_blob_get_shader_stage(blob: *mut c_void) -> c_int;
    fn dxil_spv_parsed_blob_free(blob: *mut c_void);
    fn dxil_spv_create_converter(blob: *mut c_void, converter: *mut *mut c_void) -> c_int;
    fn dxil_spv_converter_free(converter: *mut c_void);
    fn dxil_spv_converter_set_srv_remapper(converter: *mut c_void, cb: SrvRemapperCb, userdata: *mut c_void);
    fn dxil_spv_converter_set_uav_remapper(converter: *mut c_void, cb: UavRemapperCb, userdata: *mut c_void);
    fn dxil_spv_converter_set_cbv_remapper(converter: *mut c_void, cb: CbvRemapperCb, userdata: *mut c_void);
    fn dxil_spv_converter_set_sampler_remapper(converter: *mut c_void, cb: SamplerRemapperCb, userdata: *mut c_void);
    fn dxil_spv_converter_set_vertex_input_remapper(converter: *mut c_void, cb: VertexInputRemapperCb, userdata: *mut c_void);
    fn dxil_spv_converter_set_stage_input_remapper(converter: *mut c_void, cb: StageIoRemapperCb, userdata: *mut c_void);
    fn dxil_spv_converter_set_stage_output_remapper(converter: *mut c_void, cb: StageIoRemapperCb, userdata: *mut c_void);
    fn dxil_spv_converter_set_root_constant_word_count(converter: *mut c_void, num_words: c_uint);
    fn dxil_spv_converter_set_root_descriptor_count(converter: *mut c_void, count: c_uint);
    fn dxil_spv_converter_add_option(
        converter: *mut c_void,
        option: *const DxilSpvOptionBase,
    ) -> c_int;
    fn dxil_spv_converter_run(converter: *mut c_void) -> c_int;
    fn dxil_spv_converter_get_compiled_spirv(
        converter: *mut c_void,
        compiled: *mut DxilSpvCompiledSpirv,
    ) -> c_int;
    fn dxil_spv_converter_get_compiled_entry_point(
        converter: *mut c_void,
        entry_point: *mut *const c_char,
    ) -> c_int;
    fn dxil_spv_converter_get_compute_workgroup_dimensions(
        converter: *mut c_void,
        x: *mut c_uint,
        y: *mut c_uint,
        z: *mut c_uint,
    ) -> c_int;
}

impl DxilConverter {
    /// Returns the linked `dxil-spirv` C API `(major, minor, patch)` version.
    pub fn api_version() -> (u32, u32, u32) {
        let (mut maj, mut min, mut pat) = (0, 0, 0);
        unsafe { dxil_spv_get_version(&mut maj, &mut min, &mut pat) };
        (maj, min, pat)
    }

    /// Converts a DXBC-wrapped DXIL container (starting with `DXBC`) or raw DXIL
    /// LLVM bitcode into validated SPIR-V words using default SM 6.6 bindless options.
    pub fn compile_dxil_to_spirv(dxil_bytes: &[u8]) -> Result<CompiledSpirv> {
        Self::compile_dxil_to_spirv_with_options(dxil_bytes, &CompileOptions::default())
    }

    /// Converts DXIL into SPIR-V 1.6 words with explicit bindless/root-constant options.
    pub fn compile_dxil_to_spirv_with_options(
        dxil_bytes: &[u8],
        options: &CompileOptions,
    ) -> Result<CompiledSpirv> {
        if dxil_bytes.len() < 4 {
            bail!("DXIL input too small ({} bytes)", dxil_bytes.len());
        }

        struct ThreadAllocGuard;
        impl Drop for ThreadAllocGuard {
            fn drop(&mut self) {
                unsafe { dxil_spv_end_thread_allocator_context() };
            }
        }

        unsafe { dxil_spv_begin_thread_allocator_context() };
        let _guard = ThreadAllocGuard;

        let mut blob: *mut c_void = ptr::null_mut();
        let is_dxbc = &dxil_bytes[0..4] == b"DXBC";
        let parse_res = unsafe {
            if is_dxbc {
                dxil_spv_parse_dxil_blob(dxil_bytes.as_ptr().cast(), dxil_bytes.len(), &mut blob)
            } else {
                dxil_spv_parse_dxil(dxil_bytes.as_ptr().cast(), dxil_bytes.len(), &mut blob)
            }
        };
        if parse_res != DXIL_SPV_SUCCESS || blob.is_null() {
            bail!("dxil_spv parse failed (code={parse_res}, dxbc={is_dxbc})");
        }

        struct BlobGuard(*mut c_void);
        impl Drop for BlobGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe { dxil_spv_parsed_blob_free(self.0) };
                }
            }
        }
        let blob_guard = BlobGuard(blob);
        let stage = ShaderStage::from(unsafe { dxil_spv_parsed_blob_get_shader_stage(blob_guard.0) });

        let mut converter: *mut c_void = ptr::null_mut();
        let create_res = unsafe { dxil_spv_create_converter(blob_guard.0, &mut converter) };
        if create_res != DXIL_SPV_SUCCESS || converter.is_null() {
            bail!("dxil_spv_create_converter failed (code={create_res})");
        }

        struct ConvGuard(*mut c_void);
        impl Drop for ConvGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe { dxil_spv_converter_free(self.0) };
                }
            }
        }
        let conv_guard = ConvGuard(converter);

        // Wire SM 6.6 + optional descriptor-table bindless remappers.
        let mut opts_copy = *options;
        let ud = std::ptr::from_mut(&mut opts_copy).cast::<c_void>();
        unsafe {
            dxil_spv_converter_set_srv_remapper(conv_guard.0, remap_srv_bindless, ud);
            dxil_spv_converter_set_uav_remapper(conv_guard.0, remap_uav_bindless, ud);
            dxil_spv_converter_set_cbv_remapper(conv_guard.0, remap_cbv_bindless, ud);
            dxil_spv_converter_set_sampler_remapper(conv_guard.0, remap_sampler_bindless, ud);
            if opts_copy.root_constant_words > 0 {
                dxil_spv_converter_set_root_constant_word_count(
                    conv_guard.0,
                    opts_copy.root_constant_words,
                );
            }
        }

        // Enable modern Vulkan 1.3/1.4 features (BDA physical storage buffer, scalar layout, bindless CBV SSBO, DCE).
        let opts = [
            DxilSpvOptionBool {
                base: DxilSpvOptionBase {
                    ty: DXIL_SPV_OPTION_SHADER_DEMOTE_TO_HELPER,
                },
                enable: DXIL_SPV_TRUE,
            },
            DxilSpvOptionBool {
                base: DxilSpvOptionBase {
                    ty: DXIL_SPV_OPTION_BINDLESS_CBV_SSBO_EMULATION,
                },
                enable: DXIL_SPV_TRUE,
            },
            DxilSpvOptionBool {
                base: DxilSpvOptionBase {
                    ty: DXIL_SPV_OPTION_PHYSICAL_STORAGE_BUFFER,
                },
                enable: DXIL_SPV_TRUE,
            },
            DxilSpvOptionBool {
                base: DxilSpvOptionBase {
                    ty: DXIL_SPV_OPTION_TYPED_UAV_READ_WITHOUT_FORMAT,
                },
                enable: DXIL_SPV_TRUE,
            },
            DxilSpvOptionBool {
                base: DxilSpvOptionBase {
                    ty: DXIL_SPV_OPTION_SHADER_I8_DOT,
                },
                enable: DXIL_SPV_TRUE,
            },
            DxilSpvOptionBool {
                base: DxilSpvOptionBase {
                    ty: DXIL_SPV_OPTION_BARYCENTRIC_KHR,
                },
                enable: DXIL_SPV_TRUE,
            },
            DxilSpvOptionBool {
                base: DxilSpvOptionBase {
                    ty: DXIL_SPV_OPTION_DEAD_CODE_ELIMINATE,
                },
                enable: DXIL_SPV_TRUE,
            },
        ];
        for opt in &opts {
            let _ = unsafe { dxil_spv_converter_add_option(conv_guard.0, &opt.base) };
        }
        let scalar_opt = DxilSpvOptionScalarBlockLayout {
            base: DxilSpvOptionBase {
                ty: DXIL_SPV_OPTION_SCALAR_BLOCK_LAYOUT,
            },
            supported: DXIL_SPV_TRUE,
            supports_per_component_robustness: DXIL_SPV_FALSE,
        };
        let _ = unsafe { dxil_spv_converter_add_option(conv_guard.0, &scalar_opt.base) };

        let run_res = unsafe { dxil_spv_converter_run(conv_guard.0) };
        if run_res != DXIL_SPV_SUCCESS {
            bail!("dxil_spv_converter_run failed (code={run_res}, stage={stage:?})");
        }

        let mut compiled = DxilSpvCompiledSpirv {
            data: ptr::null(),
            size: 0,
        };
        let get_res = unsafe { dxil_spv_converter_get_compiled_spirv(conv_guard.0, &mut compiled) };
        if get_res != DXIL_SPV_SUCCESS || compiled.data.is_null() || compiled.size == 0 || !compiled.size.is_multiple_of(4) {
            bail!("dxil_spv_converter_get_compiled_spirv failed (code={get_res}, size={})", compiled.size);
        }

        let word_count = compiled.size / 4;
        let words = unsafe { std::slice::from_raw_parts(compiled.data.cast::<u32>(), word_count) }.to_vec();

        let mut ep_ptr: *const c_char = ptr::null();
        let entry_point = if unsafe { dxil_spv_converter_get_compiled_entry_point(conv_guard.0, &mut ep_ptr) } == DXIL_SPV_SUCCESS
            && !ep_ptr.is_null()
        {
            unsafe { CStr::from_ptr(ep_ptr) }
                .to_string_lossy()
                .into_owned()
        } else {
            "main".to_owned()
        };

        let workgroup_size = if stage == ShaderStage::Compute {
            let (mut x, mut y, mut z) = (0, 0, 0);
            if unsafe {
                dxil_spv_converter_get_compute_workgroup_dimensions(
                    conv_guard.0,
                    &mut x,
                    &mut y,
                    &mut z,
                )
            } == DXIL_SPV_SUCCESS
            {
                Some([x, y, z])
            } else {
                None
            }
        } else {
            None
        };

        Ok(CompiledSpirv {
            stage,
            entry_point,
            words,
            workgroup_size,
        })
    }
}
struct VictoryRemapState<'a> {
    spec: &'a VictoryAbiSpec,
    assigned: Vec<VictoryRootDescriptor>,
    rd_limit: u32,
    io: Option<StageIoLinkage<'a>>,
    next_unmatched_vert_loc: u32,
    next_unused_stage_loc: u32,
}

impl<'a> VictoryRemapState<'a> {
    fn new(spec: &'a VictoryAbiSpec, io: Option<StageIoLinkage<'a>>) -> Self {
        let rd_limit = (spec.root_descriptors.len() as u32).max(spec.reserved_root_descriptors);
        let next_unmatched_vert_loc = io
            .as_ref()
            .and_then(|l| l.vertex_inputs)
            .map_or(0, |v| v.len() as u32);
        let next_unused_stage_loc = io
            .as_ref()
            .and_then(|l| l.stage_inputs)
            .map_or(0, |m| m.values().map(|s| s.location + 1).max().unwrap_or(0));
        Self {
            spec,
            assigned: spec.root_descriptors.clone(),
            rd_limit,
            io,
            next_unmatched_vert_loc,
            next_unused_stage_loc,
        }
    }

    fn find_or_assign_root_desc(&mut self, slot: u32, class: ResourceClass) -> Option<u32> {
        let key = VictoryRootDescriptor { slot, class };
        if let Some(pos) = self.assigned.iter().position(|x| *x == key) {
            return Some(pos as u32);
        }
        if self.spec.auto_assign_root_descriptors && (self.assigned.len() as u32) < self.rd_limit {
            let idx = self.assigned.len() as u32;
            self.assigned.push(key);
            return Some(idx);
        }
        None
    }
}

unsafe extern "C" fn remap_srv_victory(
    userdata: *mut c_void,
    d3d: *const DxilSpvD3dBinding,
    vk_out: *mut DxilSpvSrvVulkanBinding,
) -> u8 {
    let b = unsafe { &*d3d };
    let st = unsafe { &mut *userdata.cast::<VictoryRemapState<'_>>() };
    let mut buf = zeroed_vk_binding();
    if is_global_heap(b) {
        buf.bindless.use_heap = DXIL_SPV_TRUE;
        buf.set = 0;
        buf.binding = 0;
        if b.kind == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER || b.kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER {
            buf.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
        }
    } else if b.register_space == VICTORY_ROOT_VIEW_SPACE {
        if let Some(idx) = st.find_or_assign_root_desc(b.register_index, ResourceClass::Srv) {
            buf.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_BUFFER_DEVICE_ADDRESS;
            buf.root_constant_index = idx;
        } else {
            buf.set = 3;
            buf.binding = b.register_index;
            buf.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
        }
    } else {
        buf.set = b.register_space;
        buf.binding = b.register_index;
        if b.kind == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER || b.kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER {
            buf.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
        }
    }
    let mut off = zeroed_vk_binding();
    off.set = 15;
    unsafe {
        *vk_out = DxilSpvSrvVulkanBinding {
            buffer_binding: buf,
            offset_binding: off,
        };
    }
    DXIL_SPV_TRUE
}

unsafe extern "C" fn remap_uav_victory(
    userdata: *mut c_void,
    d3d: *const DxilSpvUavD3dBinding,
    vk_out: *mut DxilSpvUavVulkanBinding,
) -> u8 {
    let u = unsafe { &*d3d };
    let b = &u.d3d_binding;
    let st = unsafe { &mut *userdata.cast::<VictoryRemapState<'_>>() };
    let mut buf = zeroed_vk_binding();
    if is_global_heap(b) {
        buf.bindless.use_heap = DXIL_SPV_TRUE;
        buf.set = 0;
        buf.binding = 0;
        if b.kind == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER || b.kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER {
            buf.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
        }
    } else if b.register_space == VICTORY_ROOT_VIEW_SPACE {
        if let Some(idx) = st.find_or_assign_root_desc(b.register_index, ResourceClass::Uav) {
            buf.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_BUFFER_DEVICE_ADDRESS;
            buf.root_constant_index = idx;
        } else {
            buf.set = 3;
            buf.binding = 64 + b.register_index;
            buf.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
        }
    } else {
        buf.set = b.register_space;
        buf.binding = b.register_index;
        if b.kind == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER || b.kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER {
            buf.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
        }
    }
    let mut cnt = zeroed_vk_binding();
    cnt.set = 7;
    if u.has_counter != 0 && is_global_heap(b) {
        cnt.bindless.use_heap = DXIL_SPV_TRUE;
    }
    let mut off = zeroed_vk_binding();
    off.set = 15;
    unsafe {
        *vk_out = DxilSpvUavVulkanBinding {
            buffer_binding: buf,
            counter_binding: cnt,
            offset_binding: off,
        };
    }
    DXIL_SPV_TRUE
}

unsafe extern "C" fn remap_cbv_victory(
    userdata: *mut c_void,
    d3d: *const DxilSpvD3dBinding,
    vk_out: *mut DxilSpvCbvVulkanBinding,
) -> u8 {
    let b = unsafe { &*d3d };
    let st = unsafe { &mut *userdata.cast::<VictoryRemapState<'_>>() };
    if b.register_space == VICTORY_USER_DATA_SPACE && b.register_index == 0 {
        unsafe {
            *vk_out = DxilSpvCbvVulkanBinding {
                vulkan: DxilSpvCbvVulkanUnion {
                    push_constant: DxilSpvPushConstantMapping {
                        offset_in_words: st.spec.user_data_word_offset,
                    },
                },
                push_constant: DXIL_SPV_TRUE,
            };
        }
        return DXIL_SPV_TRUE;
    }
    let mut uni = zeroed_vk_binding();
    if is_global_heap(b) {
        uni.bindless.use_heap = DXIL_SPV_TRUE;
        uni.set = 0;
        uni.binding = 0;
    } else if b.register_space == VICTORY_ROOT_VIEW_SPACE {
        if let Some(idx) = st.find_or_assign_root_desc(b.register_index, ResourceClass::Cbv) {
            uni.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_BUFFER_DEVICE_ADDRESS;
            uni.root_constant_index = idx;
        } else {
            uni.set = 3;
            uni.binding = 128 + b.register_index;
        }
    } else {
        uni.set = b.register_space;
        uni.binding = b.register_index;
    }
    unsafe {
        *vk_out = DxilSpvCbvVulkanBinding {
            vulkan: DxilSpvCbvVulkanUnion { uniform_binding: uni },
            push_constant: DXIL_SPV_FALSE,
        };
    }
    DXIL_SPV_TRUE
}

unsafe extern "C" fn remap_sampler_victory(
    userdata: *mut c_void,
    d3d: *const DxilSpvD3dBinding,
    vk_out: *mut DxilSpvVulkanBinding,
) -> u8 {
    let b = unsafe { &*d3d };
    let st = unsafe { &*userdata.cast::<VictoryRemapState<'_>>() };
    let mut samp = zeroed_vk_binding();
    if is_global_heap(b) {
        samp.bindless.use_heap = DXIL_SPV_TRUE;
        samp.set = 1;
        samp.binding = 0;
    } else if b.register_space == VICTORY_SAMPLER_SPACE {
        samp.bindless.use_heap = DXIL_SPV_FALSE;
        samp.set = 2;
        samp.binding = st.spec.static_sampler_binding_base + b.register_index;
    } else {
        samp.set = b.register_space;
        samp.binding = b.register_index;
    }
    unsafe { *vk_out = samp };
    DXIL_SPV_TRUE
}

unsafe fn semantic_upper(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .to_ascii_uppercase()
    }
}

unsafe extern "C" fn remap_vertex_input_victory(
    userdata: *mut c_void,
    d3d: *const DxilSpvD3dVertexInput,
    vk_out: *mut DxilSpvVulkanVertexInput,
) -> u8 {
    let b = unsafe { &*d3d };
    let st = unsafe { &mut *userdata.cast::<VictoryRemapState<'_>>() };
    let sem = unsafe { semantic_upper(b.semantic) };
    let loc = if let Some(inputs) = st.io.as_ref().and_then(|l| l.vertex_inputs) {
        if let Some(pos) = inputs
            .iter()
            .position(|(name, idx)| name == &sem && *idx == b.semantic_index)
        {
            pos as u32
        } else {
            let l = st.next_unmatched_vert_loc;
            st.next_unmatched_vert_loc = l.saturating_add(b.rows.max(1));
            l
        }
    } else {
        b.start_row
    };
    unsafe { (*vk_out).location = loc };
    DXIL_SPV_TRUE
}

unsafe extern "C" fn remap_stage_output_victory(
    userdata: *mut c_void,
    d3d: *const DxilSpvD3dShaderStageIo,
    vk_out: *mut DxilSpvVulkanShaderStageIo,
) -> u8 {
    let b = unsafe { &*d3d };
    let vk = unsafe { &*vk_out };
    let st = unsafe { &mut *userdata.cast::<VictoryRemapState<'_>>() };
    if let Some(out_map) = st.io.as_mut().and_then(|l| l.stage_outputs_out.as_deref_mut()) {
        let sem = unsafe { semantic_upper(b.semantic) };
        out_map.insert(
            (sem, b.semantic_index),
            StageIoSlot {
                location: vk.location,
                component: vk.component,
                flags: vk.flags,
            },
        );
    }
    DXIL_SPV_TRUE
}

unsafe extern "C" fn remap_stage_input_victory(
    userdata: *mut c_void,
    d3d: *const DxilSpvD3dShaderStageIo,
    vk_out: *mut DxilSpvVulkanShaderStageIo,
) -> u8 {
    let b = unsafe { &*d3d };
    let st = unsafe { &mut *userdata.cast::<VictoryRemapState<'_>>() };
    if let Some(in_map) = st.io.as_ref().and_then(|l| l.stage_inputs) {
        let sem = unsafe { semantic_upper(b.semantic) };
        let slot = if let Some(&s) = in_map.get(&(sem, b.semantic_index)) {
            s
        } else {
            let l = st.next_unused_stage_loc;
            st.next_unused_stage_loc = l.saturating_add(1);
            StageIoSlot {
                location: l,
                component: 0,
                flags: 0,
            }
        };
        unsafe {
            (*vk_out).location = slot.location;
            (*vk_out).component = slot.component;
            (*vk_out).flags = slot.flags;
        }
    }
    DXIL_SPV_TRUE
}

impl DxilConverter {
    /// Compiles a `victory-shader` DXIL shader onto the exact Vulkan 1.4 root-signature ABI
    /// (`USER_DATA_SPACE` push constants, `ROOT_CBV_SPACE` 64-bit BDA root descriptors,
    /// `SAMPLER_SPACE` set-2 static samplers, and SM 6.6 `DescriptorBufferHeap` sets 0 & 1).
    pub fn compile_victory_shader(
        dxil_bytes: &[u8],
        spec: &VictoryAbiSpec,
    ) -> Result<CompiledSpirv> {
        Self::compile_victory_shader_with_io(dxil_bytes, spec, None)
    }

    /// Compiles a `victory-shader` DXIL shader onto the exact Vulkan 1.4 root-signature ABI
    /// with optional semantic vertex-input and cross-stage I/O linkage.
    pub fn compile_victory_shader_with_io(
        dxil_bytes: &[u8],
        spec: &VictoryAbiSpec,
        io: Option<StageIoLinkage<'_>>,
    ) -> Result<CompiledSpirv> {
        if dxil_bytes.len() < 4 {
            bail!("DXIL input too small ({} bytes)", dxil_bytes.len());
        }

        struct ThreadAllocGuard;
        impl Drop for ThreadAllocGuard {
            fn drop(&mut self) {
                unsafe { dxil_spv_end_thread_allocator_context() };
            }
        }
        unsafe { dxil_spv_begin_thread_allocator_context() };
        let _guard = ThreadAllocGuard;

        let mut blob: *mut c_void = ptr::null_mut();
        let is_dxbc = &dxil_bytes[0..4] == b"DXBC";
        let parse_res = unsafe {
            if is_dxbc {
                dxil_spv_parse_dxil_blob(dxil_bytes.as_ptr().cast(), dxil_bytes.len(), &mut blob)
            } else {
                dxil_spv_parse_dxil(dxil_bytes.as_ptr().cast(), dxil_bytes.len(), &mut blob)
            }
        };
        if parse_res != DXIL_SPV_SUCCESS || blob.is_null() {
            bail!("dxil_spv parse failed (code={parse_res}, dxbc={is_dxbc})");
        }
        struct BlobGuard(*mut c_void);
        impl Drop for BlobGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe { dxil_spv_parsed_blob_free(self.0) };
                }
            }
        }
        let blob_guard = BlobGuard(blob);
        let stage = ShaderStage::from(unsafe { dxil_spv_parsed_blob_get_shader_stage(blob_guard.0) });

        let mut converter: *mut c_void = ptr::null_mut();
        let create_res = unsafe { dxil_spv_create_converter(blob_guard.0, &mut converter) };
        if create_res != DXIL_SPV_SUCCESS || converter.is_null() {
            bail!("dxil_spv_create_converter failed (code={create_res})");
        }
        struct ConvGuard(*mut c_void);
        impl Drop for ConvGuard {
            fn drop(&mut self) {
                if !self.0.is_null() {
                    unsafe { dxil_spv_converter_free(self.0) };
                }
            }
        }
        let conv_guard = ConvGuard(converter);

        let has_vert_in = stage == ShaderStage::Vertex
            && io.as_ref().is_some_and(|l| l.vertex_inputs.is_some());
        let has_stage_in = stage != ShaderStage::Vertex
            && io.as_ref().is_some_and(|l| l.stage_inputs.is_some());
        let has_stage_out = io
            .as_ref()
            .is_some_and(|l| l.stage_outputs_out.is_some());

        let mut state = VictoryRemapState::new(spec, io);
        let rd_count = state.rd_limit;
        let ud = std::ptr::from_mut(&mut state).cast::<c_void>();
        unsafe {
            dxil_spv_converter_set_srv_remapper(conv_guard.0, remap_srv_victory, ud);
            dxil_spv_converter_set_uav_remapper(conv_guard.0, remap_uav_victory, ud);
            dxil_spv_converter_set_cbv_remapper(conv_guard.0, remap_cbv_victory, ud);
            dxil_spv_converter_set_sampler_remapper(conv_guard.0, remap_sampler_victory, ud);
            if has_vert_in {
                dxil_spv_converter_set_vertex_input_remapper(
                    conv_guard.0,
                    remap_vertex_input_victory,
                    ud,
                );
            }
            if has_stage_in {
                dxil_spv_converter_set_stage_input_remapper(
                    conv_guard.0,
                    remap_stage_input_victory,
                    ud,
                );
            }
            if has_stage_out {
                dxil_spv_converter_set_stage_output_remapper(
                    conv_guard.0,
                    remap_stage_output_victory,
                    ud,
                );
            }
            dxil_spv_converter_set_root_descriptor_count(conv_guard.0, rd_count);
            dxil_spv_converter_set_root_constant_word_count(
                conv_guard.0,
                spec.total_root_constant_words,
            );
        }

        let add_opt = |name: &'static str, opt: &DxilSpvOptionBase| {
            let rc = unsafe { dxil_spv_converter_add_option(conv_guard.0, opt) };
            if rc != DXIL_SPV_SUCCESS {
                tracing::debug!(
                    option = name,
                    code = rc,
                    ?stage,
                    "dxil_spv_converter_add_option returned non-zero"
                );
            }
        };

        let opts: [(&'static str, DxilSpvOptionBool); 7] = [
            (
                "SHADER_DEMOTE_TO_HELPER",
                DxilSpvOptionBool {
                    base: DxilSpvOptionBase {
                        ty: DXIL_SPV_OPTION_SHADER_DEMOTE_TO_HELPER,
                    },
                    enable: DXIL_SPV_TRUE,
                },
            ),
            (
                "BINDLESS_CBV_SSBO_EMULATION",
                DxilSpvOptionBool {
                    base: DxilSpvOptionBase {
                        ty: DXIL_SPV_OPTION_BINDLESS_CBV_SSBO_EMULATION,
                    },
                    enable: DXIL_SPV_TRUE,
                },
            ),
            (
                "PHYSICAL_STORAGE_BUFFER",
                DxilSpvOptionBool {
                    base: DxilSpvOptionBase {
                        ty: DXIL_SPV_OPTION_PHYSICAL_STORAGE_BUFFER,
                    },
                    enable: DXIL_SPV_TRUE,
                },
            ),
            (
                "TYPED_UAV_READ_WITHOUT_FORMAT",
                DxilSpvOptionBool {
                    base: DxilSpvOptionBase {
                        ty: DXIL_SPV_OPTION_TYPED_UAV_READ_WITHOUT_FORMAT,
                    },
                    enable: DXIL_SPV_TRUE,
                },
            ),
            (
                "SHADER_I8_DOT",
                DxilSpvOptionBool {
                    base: DxilSpvOptionBase {
                        ty: DXIL_SPV_OPTION_SHADER_I8_DOT,
                    },
                    enable: DXIL_SPV_TRUE,
                },
            ),
            (
                "BARYCENTRIC_KHR",
                DxilSpvOptionBool {
                    base: DxilSpvOptionBase {
                        ty: DXIL_SPV_OPTION_BARYCENTRIC_KHR,
                    },
                    enable: DXIL_SPV_TRUE,
                },
            ),
            (
                "DEAD_CODE_ELIMINATE",
                DxilSpvOptionBool {
                    base: DxilSpvOptionBase {
                        ty: DXIL_SPV_OPTION_DEAD_CODE_ELIMINATE,
                    },
                    enable: DXIL_SPV_TRUE,
                },
            ),
        ];
        for (name, opt) in &opts {
            add_opt(name, &opt.base);
        }
        let scalar_opt = DxilSpvOptionScalarBlockLayout {
            base: DxilSpvOptionBase {
                ty: DXIL_SPV_OPTION_SCALAR_BLOCK_LAYOUT,
            },
            supported: DXIL_SPV_TRUE,
            supports_per_component_robustness: DXIL_SPV_FALSE,
        };
        add_opt("SCALAR_BLOCK_LAYOUT", &scalar_opt.base);

        // Hoist SUBGROUP_PROPERTIES out of `spv_extras` (opt-in via VICTORY_VK_SUBGROUP_PROPS=1
        // so existing vk-pipeline-cache.bin stays warm by default).
        let subgroup_props_on = std::env::var("VICTORY_VK_SUBGROUP_PROPS")
            .map(|v| v == "1")
            .unwrap_or(false);
        if subgroup_props_on {
            let caps = super::default_compile_caps();
            if caps.subgroup_min_size > 0 && caps.subgroup_max_size >= caps.subgroup_min_size {
                let sg_props = DxilSpvOptionSubgroupProperties {
                    base: DxilSpvOptionBase {
                        ty: DXIL_SPV_OPTION_SUBGROUP_PROPERTIES,
                    },
                    minimum_size: caps.subgroup_min_size,
                    maximum_size: caps.subgroup_max_size,
                };
                add_opt("SUBGROUP_PROPERTIES", &sg_props.base);
            }
        }

        // Optional vkd3d-proton NVIDIA extra dxil-spirv options (opt-in via VICTORY_VK_SPV_EXTRAS=1).
        // Default OFF so existing vk-pipeline-cache.bin stays warm and translated console shaders
        // without HLSL `precise` metadata are not exposed to aggressive fast-math / reconvergence
        // codegen regressions. FLOAT_CONTROLS_2 (NotNaN/NotInf fast-math) and obsolete
        // ROBUST_PHYSICAL_CBV_LOAD (64 KiB cap) are deliberately omitted even when opted in.
        let spv_extras = std::env::var("VICTORY_VK_SPV_EXTRAS")
            .map(|v| v == "1")
            .unwrap_or(false);
        if spv_extras {
            let caps = super::default_compile_caps();

            let strict_helper = DxilSpvOptionBool {
                base: DxilSpvOptionBase {
                    ty: DXIL_SPV_OPTION_STRICT_HELPER_LANE_WAVE_OPS,
                },
                enable: DXIL_SPV_TRUE,
            };
            add_opt("STRICT_HELPER_LANE_WAVE_OPS", &strict_helper.base);

            let fixup_rsqrt = DxilSpvOptionShaderQuirk {
                base: DxilSpvOptionBase {
                    ty: DXIL_SPV_OPTION_SHADER_QUIRK,
                },
                quirk: DXIL_SPV_SHADER_QUIRK_FIXUP_RSQRT_INF_NAN,
            };
            add_opt("SHADER_QUIRK(FIXUP_RSQRT_INF_NAN)", &fixup_rsqrt.base);

            let precise_ctrl = DxilSpvOptionPreciseControl {
                base: DxilSpvOptionBase {
                    ty: DXIL_SPV_OPTION_PRECISE_CONTROL,
                },
                force_precise: DXIL_SPV_FALSE,
                propagate_precise: DXIL_SPV_TRUE,
            };
            add_opt("PRECISE_CONTROL", &precise_ctrl.base);

            let reconvergence = std::env::var("VICTORY_VK_RECONVERGENCE")
                .map(|v| v != "0")
                .unwrap_or(true);
            let force_reconv = std::env::var("VICTORY_VK_FORCE_RECONVERGENCE")
                .map(|v| v == "1")
                .unwrap_or(false);
            if reconvergence
                && (caps.supports_maximal_reconvergence || caps.supports_quad_control)
            {
                let quad_reconv = DxilSpvOptionQuadControlReconvergence {
                    base: DxilSpvOptionBase {
                        ty: DXIL_SPV_OPTION_QUAD_CONTROL_RECONVERGENCE,
                    },
                    supports_quad_control: if caps.supports_quad_control {
                        DXIL_SPV_TRUE
                    } else {
                        DXIL_SPV_FALSE
                    },
                    supports_maximal_reconvergence: if caps.supports_maximal_reconvergence {
                        DXIL_SPV_TRUE
                    } else {
                        DXIL_SPV_FALSE
                    },
                    force_maximal_reconvergence: if force_reconv && caps.supports_maximal_reconvergence {
                        DXIL_SPV_TRUE
                    } else {
                        DXIL_SPV_FALSE
                    },
                };
                add_opt("QUAD_CONTROL_RECONVERGENCE", &quad_reconv.base);
            }
        }

        let run_res = unsafe { dxil_spv_converter_run(conv_guard.0) };
        if run_res != DXIL_SPV_SUCCESS {
            bail!("dxil_spv_converter_run(victory_abi) failed (code={run_res}, stage={stage:?})");
        }

        let mut compiled = DxilSpvCompiledSpirv {
            data: ptr::null(),
            size: 0,
        };
        let get_res = unsafe { dxil_spv_converter_get_compiled_spirv(conv_guard.0, &mut compiled) };
        if get_res != DXIL_SPV_SUCCESS
            || compiled.data.is_null()
            || compiled.size == 0
            || !compiled.size.is_multiple_of(4)
        {
            bail!(
                "dxil_spv_converter_get_compiled_spirv(victory_abi) failed (code={get_res}, size={})",
                compiled.size
            );
        }

        let word_count = compiled.size / 4;
        let raw_words =
            unsafe { std::slice::from_raw_parts(compiled.data.cast::<u32>(), word_count) };
        let words = if matches!(stage, ShaderStage::Compute | ShaderStage::Mesh) {
            super::sanitize_divergent_barriers(raw_words).0
        } else {
            raw_words.to_vec()
        };

        let mut ep_ptr: *const c_char = ptr::null();
        let entry_point = if unsafe {
            dxil_spv_converter_get_compiled_entry_point(conv_guard.0, &mut ep_ptr)
        } == DXIL_SPV_SUCCESS
            && !ep_ptr.is_null()
        {
            unsafe { CStr::from_ptr(ep_ptr) }
                .to_string_lossy()
                .into_owned()
        } else {
            "main".to_owned()
        };

        let workgroup_size = if stage == ShaderStage::Compute {
            let (mut x, mut y, mut z) = (0, 0, 0);
            if unsafe {
                dxil_spv_converter_get_compute_workgroup_dimensions(
                    conv_guard.0,
                    &mut x,
                    &mut y,
                    &mut z,
                )
            } == DXIL_SPV_SUCCESS
            {
                Some([x, y, z])
            } else {
                None
            }
        } else {
            None
        };

        Ok(CompiledSpirv {
            stage,
            entry_point,
            words,
            workgroup_size,
        })
    }
}
} // mod dxil_ffi

#[cfg(not(feature = "dxil-spirv"))]
impl DxilConverter {
    pub fn api_version() -> (u32, u32, u32) {
        (0, 0, 0)
    }

    pub fn compile_dxil_to_spirv(_dxil_bytes: &[u8]) -> Result<CompiledSpirv> {
        bail!("victory-vulkan was compiled without the `dxil-spirv` feature")
    }

    pub fn compile_dxil_to_spirv_with_options(
        _dxil_bytes: &[u8],
        _options: &CompileOptions,
    ) -> Result<CompiledSpirv> {
        bail!("victory-vulkan was compiled without the `dxil-spirv` feature")
    }

    pub fn compile_victory_shader(
        _dxil_bytes: &[u8],
        _spec: &VictoryAbiSpec,
    ) -> Result<CompiledSpirv> {
        bail!("victory-vulkan was compiled without the `dxil-spirv` feature")
    }

    pub fn compile_victory_shader_with_io(
        _dxil_bytes: &[u8],
        _spec: &VictoryAbiSpec,
        _io: Option<StageIoLinkage<'_>>,
    ) -> Result<CompiledSpirv> {
        bail!("victory-vulkan was compiled without the `dxil-spirv` feature")
    }
}

/// Creates a Vulkan `VkShaderModule` from SPIR-V words.
pub fn create_shader_module(dev: &VulkanDevice, words: &[u32]) -> Result<vk::ShaderModule> {
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    unsafe {
        dev.device
            .create_shader_module(&info, None)
            .context("vkCreateShaderModule failed")
    }
}

/// Creates a push-constant-only compute pipeline (ideal for pure BDA shaders).
pub fn create_bda_compute_pipeline(
    dev: &VulkanDevice,
    spirv_words: &[u32],
    entry_point: &str,
    push_constant_bytes: u32,
) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
    let module = create_shader_module(dev, spirv_words)?;
    let ep = CString::new(entry_point)?;

    let pc_ranges = if push_constant_bytes > 0 {
        vec![
            vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(push_constant_bytes),
        ]
    } else {
        vec![]
    };

    let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc_ranges);
    let layout = match unsafe { dev.device.create_pipeline_layout(&layout_info, None) } {
        Ok(l) => l,
        Err(e) => {
            unsafe { dev.device.destroy_shader_module(module, None) };
            return Err(e).context("vkCreatePipelineLayout failed");
        }
    };

    let stage_info = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&ep);
    let pipe_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage_info)
        .layout(layout);

    let pipeline = match unsafe {
        dev.device
            .create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
    } {
        Ok(pipes) => pipes[0],
        Err((_, e)) => {
            unsafe {
                dev.device.destroy_pipeline_layout(layout, None);
                dev.device.destroy_shader_module(module, None);
            }
            return Err(e).context("vkCreateComputePipelines failed");
        }
    };

    unsafe { dev.device.destroy_shader_module(module, None) };
    Ok((layout, pipeline))
}

/// Creates a `VK_EXT_descriptor_buffer`-enabled compute pipeline using `set_layouts`.
pub fn create_descriptor_buffer_compute_pipeline(
    dev: &VulkanDevice,
    spirv_words: &[u32],
    entry_point: &str,
    set_layouts: &[vk::DescriptorSetLayout],
    push_constant_bytes: u32,
) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
    let module = create_shader_module(dev, spirv_words)?;
    let ep = CString::new(entry_point)?;

    let pc_ranges = if push_constant_bytes > 0 {
        vec![
            vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(push_constant_bytes),
        ]
    } else {
        vec![]
    };

    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(set_layouts)
        .push_constant_ranges(&pc_ranges);
    let layout = match unsafe { dev.device.create_pipeline_layout(&layout_info, None) } {
        Ok(l) => l,
        Err(e) => {
            unsafe { dev.device.destroy_shader_module(module, None) };
            return Err(e).context("vkCreatePipelineLayout(descriptor_buffer) failed");
        }
    };

    let stage_info = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(&ep);
    let pipe_info = vk::ComputePipelineCreateInfo::default()
        .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
        .stage(stage_info)
        .layout(layout);

    let pipeline = match unsafe {
        dev.device
            .create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
    } {
        Ok(pipes) => pipes[0],
        Err((_, e)) => {
            unsafe {
                dev.device.destroy_pipeline_layout(layout, None);
                dev.device.destroy_shader_module(module, None);
            }
            return Err(e).context("vkCreateComputePipelines(descriptor_buffer) failed");
        }
    };

    unsafe { dev.device.destroy_shader_module(module, None) };
    Ok((layout, pipeline))
}

/// Parameters for creating a `VK_EXT_mesh_shader` + `VK_KHR_dynamic_rendering` pipeline.
pub struct MeshPipelineDesc<'a> {
    pub mesh_spirv: &'a [u32],
    pub mesh_entry: &'a str,
    pub pixel_spirv: &'a [u32],
    pub pixel_entry: &'a str,
    pub set_layouts: &'a [vk::DescriptorSetLayout],
    pub push_constant_bytes: u32,
    pub color_format: vk::Format,
}

/// Creates a `VK_EXT_mesh_shader` + `VK_KHR_dynamic_rendering` graphics pipeline
/// (with `VK_EXT_descriptor_buffer` when `set_layouts` is non-empty and zero `VkRenderPass`).
pub fn create_mesh_graphics_pipeline(
    dev: &VulkanDevice,
    desc: &MeshPipelineDesc<'_>,
) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
    if !dev.caps.has_mesh_shader {
        bail!("Device does not support VK_EXT_mesh_shader");
    }

    let mesh_mod = create_shader_module(dev, desc.mesh_spirv)?;
    let pixel_mod = match create_shader_module(dev, desc.pixel_spirv) {
        Ok(m) => m,
        Err(e) => {
            unsafe { dev.device.destroy_shader_module(mesh_mod, None) };
            return Err(e);
        }
    };

    let mesh_ep = CString::new(desc.mesh_entry)?;
    let pixel_ep = CString::new(desc.pixel_entry)?;

    let pc_ranges = if desc.push_constant_bytes > 0 {
        vec![
            vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT)
                .offset(0)
                .size(desc.push_constant_bytes),
        ]
    } else {
        vec![]
    };

    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(desc.set_layouts)
        .push_constant_ranges(&pc_ranges);
    let layout = match unsafe { dev.device.create_pipeline_layout(&layout_info, None) } {
        Ok(l) => l,
        Err(e) => {
            unsafe {
                dev.device.destroy_shader_module(pixel_mod, None);
                dev.device.destroy_shader_module(mesh_mod, None);
            }
            return Err(e).context("vkCreatePipelineLayout(mesh) failed");
        }
    };

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::MESH_EXT)
            .module(mesh_mod)
            .name(&mesh_ep),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(pixel_mod)
            .name(&pixel_ep),
    ];

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let color_att = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(false);
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_att));
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

    let color_formats = [desc.color_format];
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);

    let flags = if !desc.set_layouts.is_empty() {
        vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
    } else {
        vk::PipelineCreateFlags::empty()
    };

    let pipe_info = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags)
        .stages(&stages)
        .viewport_state(&viewport_state)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering_info);

    let pipeline = match unsafe {
        dev.device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
    } {
        Ok(pipes) => pipes[0],
        Err((_, e)) => {
            unsafe {
                dev.device.destroy_pipeline_layout(layout, None);
                dev.device.destroy_shader_module(pixel_mod, None);
                dev.device.destroy_shader_module(mesh_mod, None);
            }
            return Err(e).context("vkCreateGraphicsPipelines(mesh+dynamic_rendering) failed");
        }
    };

    unsafe {
        dev.device.destroy_shader_module(pixel_mod, None);
        dev.device.destroy_shader_module(mesh_mod, None);
    }
    Ok((layout, pipeline))
}

/// Downgrades any `OpControlBarrier` that may be executed by a workgroup-divergent
/// subset of invocations/subgroups into an `OpMemoryBarrier` preserving the exact
/// memory scope and semantics while eliminating workgroup execution-barrier
/// deadlocks (`NVRM: Xid 109` / `BAR.SYNC`) on GPUs where diverged or exited
/// subgroups do not arrive at the barrier.
///
/// Uses per-function CFG post-dominance and workgroup-uniformity taint analysis so
/// barriers inside **workgroup-uniform** selections/loops (e.g. `OpArrayLength == 0`
/// null-buffer guards, uniform CBV/LDS tile checks, 64-thread Wave64-emulated LDS
/// ballots, and synthetic `victory-shader` 4096-iteration loop-timeout guards) are
/// **preserved** intact.
///
/// For multi-subgroup (`wg_threads > 32`) divergent early-return guards around
/// barrier-bearing bodies (e.g. `if (x >= width || y >= height) return;` or
/// `OpGroupNonUniformAll(Subgroup)` wave-skips) whose body has no impure helper
/// calls or unhandled `PhysicalStorageBuffer` dereferences, the entry branch is
/// neutralized so all lanes converge at every `OpControlBarrier`, and for per-lane
/// divergent guards every memory-mutating side effect and `PhysicalStorageBuffer`
/// memory read inside the body (`OpImageWrite`, non-`Function`/`Private` `OpStore`,
/// `OpCopyMemory*` touching non-private or PSB memory, mutating `OpAtomic*`, and
/// `PhysicalStorageBuffer` `OpLoad`/`OpAtomicLoad`) is structured-CFG predicated
/// on the original guard condition so out-of-bounds lanes cannot corrupt LDS,
/// buffers, or images or fault on arbitrary BDA pointers. Any remaining genuinely
/// thread/subgroup-divergent barriers are safely downgraded to `OpMemoryBarrier`.
pub fn sanitize_divergent_barriers(words: &[u32]) -> (Vec<u32>, usize) {
    use std::collections::{HashMap, HashSet};

    const SPIRV_MAGIC: u32 = 0x0723_0203;
    const OP_UNDEF: u32 = 1;
    const OP_EXT_INST: u32 = 12;
    const OP_EXEC_MODE: u32 = 16;
    const OP_TYPE_BOOL: u32 = 20;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_FLOAT: u32 = 22;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_MATRIX: u32 = 24;
    const OP_TYPE_ARRAY: u32 = 28;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_CONSTANT_TRUE: u32 = 41;
    const OP_CONSTANT_FALSE: u32 = 42;
    const OP_CONSTANT: u32 = 43;
    const OP_CONSTANT_COMPOSITE: u32 = 44;
    const OP_CONSTANT_SAMPLER: u32 = 45;
    const OP_CONSTANT_NULL: u32 = 46;
    const OP_SPEC_CONSTANT_TRUE: u32 = 48;
    const OP_SPEC_CONSTANT_FALSE: u32 = 49;
    const OP_SPEC_CONSTANT: u32 = 50;
    const OP_SPEC_CONSTANT_COMPOSITE: u32 = 51;
    const OP_SPEC_CONSTANT_OP: u32 = 52;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_PARAM: u32 = 55;
    const OP_FUNCTION_END: u32 = 56;
    const OP_FUNCTION_CALL: u32 = 57;
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_STORE: u32 = 62;
    const OP_COPY_MEMORY: u32 = 63;
    const OP_COPY_MEMORY_SIZED: u32 = 64;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_PTR_ACCESS_CHAIN: u32 = 67;
    const OP_ARRAY_LENGTH: u32 = 68;
    const OP_IN_BOUNDS_PTR_ACCESS_CHAIN: u32 = 70;
    const OP_DECORATE: u32 = 71;
    const OP_VECTOR_SHUFFLE: u32 = 79;
    const OP_COMPOSITE_CONSTRUCT: u32 = 80;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_COMPOSITE_INSERT: u32 = 82;
    const OP_COPY_OBJECT: u32 = 83;
    const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u32 = 87;
    const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u32 = 88;
    const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u32 = 89;
    const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u32 = 90;
    const OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD: u32 = 91;
    const OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD: u32 = 92;
    const OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD: u32 = 93;
    const OP_IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD: u32 = 94;
    const OP_IMAGE_FETCH: u32 = 95;
    const OP_IMAGE_GATHER: u32 = 96;
    const OP_IMAGE_DREF_GATHER: u32 = 97;
    const OP_IMAGE_READ: u32 = 98;
    const OP_IMAGE_WRITE: u32 = 99;
    const OP_CONVERT_PTR_TO_U: u32 = 117;
    const OP_CONVERT_U_TO_PTR: u32 = 120;
    const OP_BITCAST: u32 = 124;
    const OP_IADD: u32 = 128;
    const OP_LOGICAL_OR: u32 = 166;
    const OP_LOGICAL_AND: u32 = 167;
    const OP_LOGICAL_NOT: u32 = 168;
    const OP_SELECT: u32 = 169;
    const OP_INOT_EQUAL: u32 = 171;
    const OP_UGREATER_THAN_EQUAL: u32 = 174;
    const OP_ULESS_THAN: u32 = 176;
    const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
    const OP_CONTROL_BARRIER: u32 = 224;
    const OP_MEMORY_BARRIER: u32 = 225;
    const OP_ATOMIC_LOAD: u32 = 227;
    const OP_ATOMIC_STORE: u32 = 228;
    const OP_PHI: u32 = 245;
    const OP_LOOP_MERGE: u32 = 246;
    const OP_SELECTION_MERGE: u32 = 247;
    const OP_LABEL: u32 = 248;
    const OP_BRANCH: u32 = 249;
    const OP_BRANCH_COND: u32 = 250;
    const OP_SWITCH: u32 = 251;
    const OP_KILL: u32 = 252;
    const OP_RETURN: u32 = 253;
    const OP_RETURN_VALUE: u32 = 254;
    const OP_UNREACHABLE: u32 = 255;
    const OP_LIFETIME_START: u32 = 256;
    const OP_LIFETIME_STOP: u32 = 257;
    const OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD: u32 = 305;
    const OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD: u32 = 306;
    const OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD: u32 = 307;
    const OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD: u32 = 308;
    const OP_IMAGE_SPARSE_SAMPLE_PROJ_IMPLICIT_LOD: u32 = 309;
    const OP_IMAGE_SPARSE_SAMPLE_PROJ_EXPLICIT_LOD: u32 = 310;
    const OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_IMPLICIT_LOD: u32 = 311;
    const OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_EXPLICIT_LOD: u32 = 312;
    const OP_IMAGE_SPARSE_FETCH: u32 = 313;
    const OP_IMAGE_SPARSE_GATHER: u32 = 314;
    const OP_IMAGE_SPARSE_DREF_GATHER: u32 = 315;
    const OP_NO_LINE: u32 = 317;
    const OP_ATOMIC_FLAG_TEST_AND_SET: u32 = 318;
    const OP_ATOMIC_FLAG_CLEAR: u32 = 319;
    const OP_IMAGE_SPARSE_READ: u32 = 320;
    const OP_CONSTANT_PIPE_STORAGE: u32 = 323;
    const OP_GROUP_NON_UNIFORM_ALL: u32 = 334;
    const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u32 = 338;
    const OP_GROUP_NON_UNIFORM_IADD: u32 = 349;
    const OP_PTR_EQUAL: u32 = 401;
    const OP_PTR_NOT_EQUAL: u32 = 402;
    const OP_PTR_DIFF: u32 = 403;
    const OP_TERMINATE_INVOCATION: u32 = 4416;
    const OP_UNTYPED_VARIABLE_KHR: u32 = 4418;
    const OP_UNTYPED_ARRAY_LENGTH_KHR: u32 = 4425;
    const OP_EXT_INST_WITH_FORWARD_REFS_KHR: u32 = 4433;
    const OP_TRACE_RAY_KHR: u32 = 4445;
    const OP_EXECUTE_CALLABLE_KHR: u32 = 4446;
    const OP_IGNORE_INTERSECTION_KHR: u32 = 4448;
    const OP_TERMINATE_RAY_KHR: u32 = 4449;
    const OP_RAY_QUERY_INIT_KHR: u32 = 4473;
    const OP_RAY_QUERY_TERM_KHR: u32 = 4474;
    const OP_RAY_QUERY_GEN_IS_KHR: u32 = 4475;
    const OP_RAY_QUERY_CONFIRM_KHR: u32 = 4476;
    const OP_CONSTANT_DATA_KHR: u32 = 5147;
    const OP_SPEC_CONSTANT_DATA_KHR: u32 = 5148;
    const OP_IMAGE_SAMPLE_FOOTPRINT_NV: u32 = 5283;
    const OP_EMIT_MESH_TASKS_EXT: u32 = 5294;
    const OP_SET_MESH_OUTPUTS_EXT: u32 = 5295;
    const OP_DEMOTE_TO_HELPER: u32 = 5380;
    const OP_ATOMIC_FMIN_EXT: u32 = 5614;
    const OP_ATOMIC_FMAX_EXT: u32 = 5615;
    const OP_ATOMIC_FADD_EXT: u32 = 6035;

    const SC_PRIVATE: u32 = 6;
    const SC_FUNCTION: u32 = 7;
    const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return (words.to_vec(), 0);
    }

    // Parse instruction boundaries once.
    let mut insts: Vec<(usize, u32, usize)> = Vec::with_capacity(words.len() / 3);
    let mut has_barrier = false;
    let mut has_function = false;
    let mut wg_threads: u32 = 64;
    let mut builtins: HashMap<u32, u32> = HashMap::new();
    let mut const_u32: HashMap<u32, u32> = HashMap::new();
    let mut global_const_bool: HashMap<u32, bool> = HashMap::new();
    let mut bool_const_true: HashMap<u32, u32> = HashMap::new();
    let mut bool_const_false: HashMap<u32, u32> = HashMap::new();
    let mut const_null_by_ty: HashMap<u32, u32> = HashMap::new();
    let mut type_bool_end: HashMap<u32, usize> = HashMap::new();
    let mut type_def_end: HashMap<u32, usize> = HashMap::new();
    let mut null_capable_types: HashSet<u32> = HashSet::new();
    let mut ptr_type_sc: HashMap<u32, u32> = HashMap::new();
    let mut global_id_type: HashMap<u32, u32> = HashMap::new();
    let mut global_div_ids: HashSet<u32> = HashSet::new();
    let mut global_priv_vars: HashSet<u32> = HashSet::new();

    let mut i = 5usize;
    while i < words.len() {
        let w0 = words[i];
        let op = w0 & 0xFFFF;
        let wc = (w0 >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        let inst = &words[i..i + wc];
        insts.push((i, op, wc));
        match op {
            OP_CONTROL_BARRIER if wc == 4 => has_barrier = true,
            OP_FUNCTION => has_function = true,
            OP_EXEC_MODE if wc >= 6 && inst[2] == 17 => {
                // ExecutionMode LocalSize (17)
                wg_threads = inst[3]
                    .saturating_mul(inst[4])
                    .saturating_mul(inst[5])
                    .max(1);
            }
            19..=38 if wc >= 2 => {
                type_def_end.insert(inst[1], i + wc);
                match op {
                    OP_TYPE_BOOL => {
                        type_bool_end.insert(inst[1], i + wc);
                        null_capable_types.insert(inst[1]);
                    }
                    OP_TYPE_INT | OP_TYPE_FLOAT => {
                        null_capable_types.insert(inst[1]);
                    }
                    OP_TYPE_VECTOR | OP_TYPE_MATRIX | OP_TYPE_ARRAY if wc >= 4 => {
                        if null_capable_types.contains(&inst[2]) {
                            null_capable_types.insert(inst[1]);
                        }
                    }
                    OP_TYPE_STRUCT => {
                        if inst[2..].iter().all(|m| null_capable_types.contains(m)) {
                            null_capable_types.insert(inst[1]);
                        }
                    }
                    OP_TYPE_POINTER if wc >= 4 => {
                        ptr_type_sc.insert(inst[1], inst[2]);
                    }
                    _ => {}
                }
            }
            OP_DECORATE if wc >= 4 && inst[2] == 11 => {
                // Decoration BuiltIn (11)
                builtins.insert(inst[1], inst[3]);
            }
            OP_CONSTANT if wc == 4 => {
                const_u32.insert(inst[2], inst[3]);
                if !has_function {
                    global_id_type.insert(inst[2], inst[1]);
                }
            }
            OP_CONSTANT_TRUE if wc >= 3 => {
                global_const_bool.insert(inst[2], true);
                bool_const_true.entry(inst[1]).or_insert(inst[2]);
                if !has_function {
                    global_id_type.insert(inst[2], inst[1]);
                }
            }
            OP_CONSTANT_FALSE if wc >= 3 => {
                global_const_bool.insert(inst[2], false);
                bool_const_false.entry(inst[1]).or_insert(inst[2]);
                if !has_function {
                    global_id_type.insert(inst[2], inst[1]);
                }
            }
            OP_CONSTANT_NULL if wc >= 3 => {
                const_null_by_ty.entry(inst[1]).or_insert(inst[2]);
                if !has_function {
                    global_id_type.insert(inst[2], inst[1]);
                }
            }
            OP_UNDEF | 44..=45 | 48..=52 if wc >= 3 && !has_function => {
                global_id_type.insert(inst[2], inst[1]);
            }
            OP_VARIABLE if wc >= 4 => {
                let vid = inst[2];
                let sc = inst[3];
                if !has_function {
                    global_id_type.insert(vid, inst[1]);
                }
                if let Some(&bi) = builtins.get(&vid)
                    && matches!(bi, 27 | 28 | 29 | 39 | 41)
                {
                    // LocalInvocationId(27), GlobalInvocationId(28), LocalInvocationIndex(29),
                    // SubgroupId(39), SubgroupLocalInvocationId(41).
                    global_div_ids.insert(vid);
                }
                if sc == SC_PRIVATE || sc == SC_FUNCTION {
                    // StorageClass Private(6) or Function(7)
                    global_priv_vars.insert(vid);
                }
            }
            _ => {}
        }
        i += wc;
    }

    if !has_barrier {
        return (words.to_vec(), 0);
    }

    // Fallback for minimal synthetic SPIR-V streams without OpFunction/OpLabel structure.
    if !has_function {
        let mut out = Vec::with_capacity(words.len());
        out.extend_from_slice(&words[..5]);
        let mut active_merges: Vec<u32> = Vec::new();
        let mut seen_return = false;
        let mut downgraded = 0usize;
        let mut pos = 5usize;
        while pos < words.len() {
            let w0 = words[pos];
            let op = w0 & 0xFFFF;
            let wc = (w0 >> 16) as usize;
            if wc == 0 || pos + wc > words.len() {
                out.extend_from_slice(&words[pos..]);
                break;
            }
            let inst = &words[pos..pos + wc];
            pos += wc;
            match op {
                OP_LABEL if wc >= 2 => {
                    let id = inst[1];
                    active_merges.retain(|&m| m != id);
                    out.extend_from_slice(inst);
                }
                OP_SELECTION_MERGE | OP_LOOP_MERGE if wc >= 2 => {
                    let merge_id = inst[1];
                    if !active_merges.contains(&merge_id) {
                        active_merges.push(merge_id);
                    }
                    out.extend_from_slice(inst);
                }
                OP_RETURN | OP_RETURN_VALUE => {
                    seen_return = true;
                    out.extend_from_slice(inst);
                }
                OP_FUNCTION_END => {
                    active_merges.clear();
                    seen_return = false;
                    out.extend_from_slice(inst);
                }
                OP_CONTROL_BARRIER if wc == 4 && (!active_merges.is_empty() || seen_return) => {
                    out.push((3 << 16) | OP_MEMORY_BARRIER);
                    out.push(inst[2]);
                    out.push(inst[3]);
                    downgraded += 1;
                }
                _ => out.extend_from_slice(inst),
            }
        }
        return (out, downgraded);
    }

    #[inline]
    fn has_result_id(op: u32, wc: usize) -> bool {
        wc >= 3
            && !matches!(
                op,
                0 | 8
                    | OP_NO_LINE
                    | OP_STORE
                    | OP_COPY_MEMORY
                    | OP_COPY_MEMORY_SIZED
                    | OP_IMAGE_WRITE
                    | 218..=221
                    | OP_CONTROL_BARRIER
                    | OP_MEMORY_BARRIER
                    | OP_ATOMIC_STORE
                    | OP_ATOMIC_FLAG_CLEAR
                    | OP_LOOP_MERGE
                    | OP_SELECTION_MERGE
                    | OP_LABEL
                    | OP_BRANCH
                    | OP_BRANCH_COND
                    | OP_SWITCH
                    | OP_KILL
                    | OP_RETURN
                    | OP_RETURN_VALUE
                    | OP_UNREACHABLE
                    | OP_LIFETIME_START
                    | OP_LIFETIME_STOP
                    | OP_TERMINATE_INVOCATION
                    | OP_TRACE_RAY_KHR
                    | OP_EXECUTE_CALLABLE_KHR
                    | OP_IGNORE_INTERSECTION_KHR
                    | OP_TERMINATE_RAY_KHR
                    | OP_RAY_QUERY_INIT_KHR
                    | OP_RAY_QUERY_TERM_KHR
                    | OP_RAY_QUERY_GEN_IS_KHR
                    | OP_RAY_QUERY_CONFIRM_KHR
                    | OP_EMIT_MESH_TASKS_EXT
                    | OP_SET_MESH_OUTPUTS_EXT
                    | OP_DEMOTE_TO_HELPER
            )
    }

    #[inline]
    fn is_mutating_value_atomic(op: u32) -> bool {
        matches!(
            op,
            229..=242
                | OP_ATOMIC_FLAG_TEST_AND_SET
                | OP_ATOMIC_FMIN_EXT
                | OP_ATOMIC_FMAX_EXT
                | OP_ATOMIC_FADD_EXT
        )
    }

    #[inline]
    fn is_psb_ptr(
        pid: u32,
        id_type: &HashMap<u32, u32>,
        ptr_type_sc: &HashMap<u32, u32>,
    ) -> bool {
        id_type
            .get(&pid)
            .and_then(|ty| ptr_type_sc.get(ty))
            == Some(&SC_PHYSICAL_STORAGE_BUFFER)
    }

    #[inline]
    fn is_psb_load(
        op: u32,
        inst: &[u32],
        id_type: &HashMap<u32, u32>,
        ptr_type_sc: &HashMap<u32, u32>,
    ) -> bool {
        matches!(op, OP_LOAD | OP_ATOMIC_LOAD)
            && inst.len() >= 4
            && is_psb_ptr(inst[3], id_type, ptr_type_sc)
    }

    #[inline]
    fn is_mutating_void_side_effect(
        op: u32,
        inst: &[u32],
        id_type: &HashMap<u32, u32>,
        ptr_type_sc: &HashMap<u32, u32>,
    ) -> bool {
        match op {
            OP_IMAGE_WRITE | OP_ATOMIC_STORE | OP_ATOMIC_FLAG_CLEAR => true,
            OP_STORE if inst.len() >= 3 => {
                let sc = id_type
                    .get(&inst[1])
                    .and_then(|ty| ptr_type_sc.get(ty))
                    .copied();
                !matches!(sc, Some(SC_FUNCTION | SC_PRIVATE))
            }
            OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED if inst.len() >= 3 => {
                let dst_sc = id_type
                    .get(&inst[1])
                    .and_then(|ty| ptr_type_sc.get(ty))
                    .copied();
                let src_sc = id_type
                    .get(&inst[2])
                    .and_then(|ty| ptr_type_sc.get(ty))
                    .copied();
                !matches!(dst_sc, Some(SC_FUNCTION | SC_PRIVATE))
                    || src_sc == Some(SC_PHYSICAL_STORAGE_BUFFER)
            }
            _ => false,
        }
    }

    /// Returns true if `inst` is an unexpected/unhandled `PhysicalStorageBuffer` operation
    /// that cannot be proven memory-safe or cleanly predicated in an inactive lane.
    #[inline]
    fn is_unhandled_psb_op(
        op: u32,
        inst: &[u32],
        id_type: &HashMap<u32, u32>,
        ptr_type_sc: &HashMap<u32, u32>,
    ) -> bool {
        let wc = inst.len();
        match op {
            // Pure PSB pointer address / value operations (perform no memory access).
            OP_UNDEF
            | OP_CONVERT_U_TO_PTR
            | OP_CONVERT_PTR_TO_U
            | OP_BITCAST
            | OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
            | OP_PTR_ACCESS_CHAIN
            | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
            | OP_COMPOSITE_CONSTRUCT
            | OP_COMPOSITE_EXTRACT
            | OP_COMPOSITE_INSERT
            | OP_COPY_OBJECT
            | OP_SELECT
            | OP_PHI
            | OP_PTR_EQUAL
            | OP_PTR_NOT_EQUAL
            | OP_PTR_DIFF => false,

            // Memory operations explicitly predicated by block-splitting (with result-type
            // null-capability checked for OpLoad / OpAtomicLoad / value-returning OpAtomic*).
            OP_LOAD | OP_ATOMIC_LOAD if wc >= 4 => false,
            OP_STORE | OP_COPY_MEMORY if wc >= 3 => false,
            OP_COPY_MEMORY_SIZED if wc >= 4 => false,
            OP_ATOMIC_STORE | OP_ATOMIC_FLAG_CLEAR => false,
            _ if is_mutating_value_atomic(op) && wc >= 4 => false,

            // Function calls are checked via `fn_impure` (which retains `is_psb_instruction`).
            OP_FUNCTION_CALL => false,

            // Standard instructions that may carry literal bitmask/index operands and never
            // dereference PhysicalStorageBuffer pointers.
            0 | 8 | OP_NO_LINE | OP_VECTOR_SHUFFLE | 86..=108 | 305..=316 | 320 | 5281..=5284
            | OP_CONTROL_BARRIER | OP_MEMORY_BARRIER | OP_LOOP_MERGE | OP_SELECTION_MERGE
            | OP_LABEL | OP_BRANCH | OP_BRANCH_COND | OP_SWITCH | OP_RETURN | OP_RETURN_VALUE
            | OP_UNREACHABLE | OP_LIFETIME_START | OP_LIFETIME_STOP | 333..=375
            | 4450..=4455 => false,

            // OpExtInst: every operand from inst[5..] is an SSA ID.
            OP_EXT_INST => {
                (wc >= 3 && ptr_type_sc.get(&inst[1]) == Some(&SC_PHYSICAL_STORAGE_BUFFER))
                    || (wc > 5
                        && inst[5..]
                            .iter()
                            .any(|&id| is_psb_ptr(id, id_type, ptr_type_sc)))
            }

            // Any other opcode (e.g. OpCooperativeMatrixLoad/Store*, OpArrayLength,
            // OpGenericCastToPtr*, or future extension memory ops): disqualify if its result
            // type is a PSB pointer or any operand is a PSB pointer ID.
            _ => {
                (wc >= 2 && ptr_type_sc.get(&inst[1]) == Some(&SC_PHYSICAL_STORAGE_BUFFER))
                    || (wc >= 2
                        && inst[1..]
                            .iter()
                            .any(|&id| is_psb_ptr(id, id_type, ptr_type_sc)))
            }
        }
    }

    #[inline]
    fn is_psb_instruction(
        op: u32,
        inst: &[u32],
        id_type: &HashMap<u32, u32>,
        ptr_type_sc: &HashMap<u32, u32>,
    ) -> bool {
        let wc = inst.len();
        if op == OP_CONVERT_U_TO_PTR || op == OP_CONVERT_PTR_TO_U {
            return true;
        }
        if (has_result_id(op, wc) || op == OP_FUNCTION_PARAM)
            && ptr_type_sc.get(&inst[1]) == Some(&SC_PHYSICAL_STORAGE_BUFFER)
        {
            return true;
        }
        let check_ptr = |pid: u32| -> bool { is_psb_ptr(pid, id_type, ptr_type_sc) };
        match op {
            OP_STORE | OP_ATOMIC_STORE | OP_ATOMIC_FLAG_CLEAR if wc >= 2 => check_ptr(inst[1]),
            OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED if wc >= 3 => {
                check_ptr(inst[1]) || check_ptr(inst[2])
            }
            OP_LOAD
            | OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
            | OP_PTR_ACCESS_CHAIN
            | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
            | OP_ATOMIC_LOAD
                if wc >= 4 =>
            {
                check_ptr(inst[3])
            }
            _ if is_mutating_value_atomic(op) && wc >= 4 => check_ptr(inst[3]),
            _ => false,
        }
    }

    /// Returns true if any **SSA `<id>` operand** of result-producing instruction `inst`
    /// is contained in `div_ids`, excluding every literal bitmask, enum word, constant
    /// payload, and member/component index defined by the SPIR-V specification.
    ///
    /// Critical: treating a literal word (such as `OpImageRead`'s `ImageOperands` mask
    /// `0x600 = 1536`) as an SSA `<id>` causes false divergence whenever `%1536` happens
    /// to be a thread-divergent value elsewhere in the function!
    #[inline]
    fn any_operand_id_div(op: u32, inst: &[u32], div_ids: &HashSet<u32>) -> bool {
        let wc = inst.len();
        let has_div = |slice: &[u32]| slice.iter().any(|id| div_ids.contains(id));
        match op {
            // Constants, SpecConstants, and OpUndef are workgroup-uniform and may carry
            // raw literal words/opcodes in inst[3..].
            OP_UNDEF
            | OP_CONSTANT_TRUE
            | OP_CONSTANT_FALSE
            | OP_CONSTANT
            | OP_CONSTANT_COMPOSITE
            | OP_CONSTANT_SAMPLER
            | OP_CONSTANT_NULL
            | OP_SPEC_CONSTANT_TRUE
            | OP_SPEC_CONSTANT_FALSE
            | OP_SPEC_CONSTANT
            | OP_SPEC_CONSTANT_COMPOSITE
            | OP_SPEC_CONSTANT_OP
            | OP_CONSTANT_PIPE_STORAGE
            | OP_CONSTANT_DATA_KHR
            | OP_SPEC_CONSTANT_DATA_KHR => false,

            // OpVariable: inst[3] is literal StorageClass; optional inst[4] is Initializer <id>.
            OP_VARIABLE => wc > 4 && div_ids.contains(&inst[4]),
            // OpUntypedVariableKHR: inst[3] StorageClass, inst[4] opt DataType, inst[5] opt Initializer.
            OP_UNTYPED_VARIABLE_KHR => wc > 5 && div_ids.contains(&inst[5]),

            // OpExtInst / OpExtInstWithForwardRefsKHR: inst[3] Set <id>, inst[4] literal opcode,
            // inst[5..] operand <id>s. Must never fall through when wc == 5.
            OP_EXT_INST | OP_EXT_INST_WITH_FORWARD_REFS_KHR => wc > 5 && has_div(&inst[5..]),

            // OpLoad: inst[3] Pointer <id>; inst[4..] optional MemoryAccess mask + literal alignment/scope.
            OP_LOAD => wc > 3 && div_ids.contains(&inst[3]),

            // OpArrayLength: inst[3] Structure <id>, inst[4] literal member index.
            OP_ARRAY_LENGTH => wc > 3 && div_ids.contains(&inst[3]),
            // OpUntypedArrayLengthKHR: inst[3] Type <id>, inst[4] Pointer <id>, inst[5] literal member index.
            OP_UNTYPED_ARRAY_LENGTH_KHR => wc > 4 && div_ids.contains(&inst[4]),

            // OpCompositeExtract: inst[3] Composite <id>, inst[4..] literal indices.
            OP_COMPOSITE_EXTRACT => wc > 3 && div_ids.contains(&inst[3]),

            // OpCompositeInsert / OpVectorShuffle: inst[3..5] <id>s, inst[5..] literal indices.
            OP_COMPOSITE_INSERT | OP_VECTOR_SHUFFLE => wc > 3 && has_div(&inst[3..wc.min(5)]),

            // Image sample/fetch/read ops with literal ImageOperands bitmask at inst[5]:
            //   inst[3] = SampledImage/Image <id>, inst[4] = Coordinate <id>,
            //   inst[5] = literal ImageOperands bitmask (SKIP),
            //   inst[6..] = ImageOperands payload words (per SPIR-V unified1 grammar, every
            //               ImageOperands payload — Bias, Lod, Grad, ConstOffset, Offset,
            //               ConstOffsets, Sample, MinLod, MakeTexelAvailable/Visible Scope,
            //               Offsets — is an <id> with zero literal payloads).
            OP_IMAGE_SAMPLE_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_EXPLICIT_LOD
            | OP_IMAGE_SAMPLE_PROJ_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_PROJ_EXPLICIT_LOD
            | OP_IMAGE_FETCH
            | OP_IMAGE_READ
            | OP_IMAGE_SPARSE_SAMPLE_IMPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_EXPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_PROJ_IMPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_PROJ_EXPLICIT_LOD
            | OP_IMAGE_SPARSE_FETCH
            | OP_IMAGE_SPARSE_READ => {
                (wc > 3 && has_div(&inst[3..wc.min(5)]))
                    || (wc > 6 && has_div(&inst[6..]))
            }

            // Image Dref/Gather ops with literal ImageOperands bitmask at inst[6]:
            //   inst[3] = SampledImage <id>, inst[4] = Coordinate <id>,
            //   inst[5] = Dref or Component <id>,
            //   inst[6] = literal ImageOperands bitmask (SKIP),
            //   inst[7..] = ImageOperands payload <id>s.
            OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD
            | OP_IMAGE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
            | OP_IMAGE_SAMPLE_PROJ_DREF_EXPLICIT_LOD
            | OP_IMAGE_GATHER
            | OP_IMAGE_DREF_GATHER
            | OP_IMAGE_SPARSE_SAMPLE_DREF_IMPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_DREF_EXPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_IMPLICIT_LOD
            | OP_IMAGE_SPARSE_SAMPLE_PROJ_DREF_EXPLICIT_LOD
            | OP_IMAGE_SPARSE_GATHER
            | OP_IMAGE_SPARSE_DREF_GATHER => {
                (wc > 3 && has_div(&inst[3..wc.min(6)]))
                    || (wc > 7 && has_div(&inst[7..]))
            }

            // OpImageSampleFootprintNV: inst[3..7] <id>s, inst[7] literal ImageOperands, inst[8..] <id>s.
            OP_IMAGE_SAMPLE_FOOTPRINT_NV => {
                (wc > 3 && has_div(&inst[3..wc.min(7)]))
                    || (wc > 8 && has_div(&inst[8..]))
            }

            // OpGroup* (264..=271, 5000..=5007, 6401..=6408):
            //   inst[3] = Execution Scope <id>, inst[4] = literal GroupOperation (SKIP), inst[5..] = <id>s.
            264..=271 | 5000..=5007 | 6401..=6408 => {
                (wc > 3 && div_ids.contains(&inst[3])) || (wc > 5 && has_div(&inst[5..]))
            }

            // OpSDot / OpUDot / OpSUDot: inst[3..5] vectors, optional inst[5] literal PackedVectorFormat.
            4450..=4452 => wc > 3 && has_div(&inst[3..wc.min(5)]),
            // OpSDotAccSat / OpUDotAccSat / OpSUDotAccSat: inst[3..6] operands, optional inst[6] literal PackedVectorFormat.
            4453..=4455 => wc > 3 && has_div(&inst[3..wc.min(6)]),

            // Cooperative matrix/vector & raw access chain ops with trailing literal operands / MemoryAccess.
            4457 | 4459 | 5359 => wc > 3 && has_div(&inst[3..wc.min(6)]),
            5302 => wc > 3 && has_div(&inst[3..wc.min(5)]),
            5398 => wc > 3 && has_div(&inst[3..wc.min(7)]),

            _ => wc > 3 && has_div(&inst[3..]),
        }
    }

    // Precompute per-function purity (no external/workgroup side effects, barriers, or PSB)
    // so neutralized early-return bodies may safely retain calls to pure helpers like
    // `ByteAddressMask`, while bodies calling impure helpers fall back to barrier downgrade.
    let mut fn_impure: HashMap<u32, bool> = HashMap::new();
    let mut fn_callees: HashMap<u32, Vec<u32>> = HashMap::new();
    {
        let mut fidx = 0usize;
        while fidx < insts.len() {
            if insts[fidx].1 != OP_FUNCTION {
                fidx += 1;
                continue;
            }
            let fstart = fidx;
            let foff = insts[fstart].0;
            let fn_id = if insts[fstart].2 >= 3 {
                words[foff + 2]
            } else {
                0
            };
            fidx += 1;
            while fidx < insts.len() && insts[fidx].1 != OP_FUNCTION_END {
                fidx += 1;
            }
            let fend = fidx;
            if fidx < insts.len() {
                fidx += 1;
            }
            let mut local_types = global_id_type.clone();
            let mut saw_label = false;
            let mut direct_impure = false;
            let mut callees: Vec<u32> = Vec::new();
            for ii in (fstart + 1)..fend {
                let (off, op, wc) = insts[ii];
                let inst = &words[off..off + wc];
                if op == OP_LABEL {
                    saw_label = true;
                    continue;
                }
                if op == OP_FUNCTION_PARAM && wc >= 3 {
                    local_types.insert(inst[2], inst[1]);
                } else if has_result_id(op, wc) {
                    local_types.insert(inst[2], inst[1]);
                }
                if is_psb_instruction(op, inst, &local_types, &ptr_type_sc)
                    || is_mutating_void_side_effect(op, inst, &local_types, &ptr_type_sc)
                    || is_mutating_value_atomic(op)
                    || matches!(
                        op,
                        OP_CONTROL_BARRIER
                            | OP_KILL
                            | OP_TERMINATE_INVOCATION
                            | OP_EMIT_MESH_TASKS_EXT
                            | OP_SET_MESH_OUTPUTS_EXT
                            | OP_DEMOTE_TO_HELPER
                    )
                {
                    direct_impure = true;
                } else if op == OP_FUNCTION_CALL && wc >= 4 {
                    callees.push(inst[3]);
                }
            }
            if !saw_label {
                direct_impure = true;
            }
            fn_impure.insert(fn_id, direct_impure);
            fn_callees.insert(fn_id, callees);
        }
        loop {
            let mut changed = false;
            for (&fid, callees) in &fn_callees {
                if fn_impure.get(&fid).copied().unwrap_or(true) {
                    continue;
                }
                if callees
                    .iter()
                    .any(|c| fn_impure.get(c).copied().unwrap_or(true))
                {
                    fn_impure.insert(fid, true);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    struct BasicBlock {
        label_id: u32,
        label_off: usize,
        inst_indices: Vec<usize>,
        cond_id: Option<u32>,
        term_branch_cond: Option<(u32, u32, u32)>,
        term_branch_cond_off: Option<usize>,
        term_switch_ii: Option<usize>,
        merge_label: Option<u32>,
        is_loop_header: bool,
        succ_labels: Vec<u32>,
        has_barrier: bool,
    }

    // Collect instruction word offsets of OpControlBarrier instances to downgrade,
    // OpBranchConditional condition rewrites for neutralized early returns,
    // rewritten split basic blocks for side-effect predication, and OpPhi predecessor updates.
    let mut downgrade_offsets: HashSet<usize> = HashSet::new();
    let mut rewrite_branch_cond: HashMap<usize, u32> = HashMap::new();
    let mut block_rewrites: HashMap<usize, (usize, Vec<u32>)> = HashMap::new();
    let mut rewrite_phi_inst: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut synth_consts: HashMap<usize, Vec<(u32, u32, u32)>> = HashMap::new();
    let mut next_id = words[3];
    let mut downgraded_in_rewrites = 0usize;

    let mut idx = 0usize;
    while idx < insts.len() {
        if insts[idx].1 != OP_FUNCTION {
            idx += 1;
            continue;
        }
        let fn_start = idx;
        idx += 1;
        while idx < insts.len() && insts[idx].1 != OP_FUNCTION_END {
            idx += 1;
        }
        let fn_end = idx;
        if idx < insts.len() {
            idx += 1;
        }

        // Split function body into basic blocks.
        let mut blocks: Vec<BasicBlock> = Vec::new();
        let mut label_to_blk: HashMap<u32, usize> = HashMap::new();
        let mut fn_has_barrier = false;
        let mut fn_div_seeds: HashSet<u32> = global_div_ids.clone();
        let mut priv_vars: HashSet<u32> = global_priv_vars.clone();
        let mut id_type: HashMap<u32, u32> = global_id_type.clone();
        let mut inst_def: HashMap<u32, usize> = HashMap::new();
        let mut excl_scan_ids: HashSet<u32> = HashSet::new();
        let mut wave64_tids: HashSet<u32> = HashSet::new();

        for ii in (fn_start + 1)..fn_end {
            let (off, op, wc) = insts[ii];
            let inst = &words[off..off + wc];
            if op == OP_FUNCTION_PARAM && wc >= 3 {
                // Conservatively treat helper function parameters as divergent.
                fn_div_seeds.insert(inst[2]);
                id_type.insert(inst[2], inst[1]);
                continue;
            }
            if op == OP_LABEL && wc >= 2 {
                let bid = blocks.len();
                label_to_blk.insert(inst[1], bid);
                blocks.push(BasicBlock {
                    label_id: inst[1],
                    label_off: off,
                    inst_indices: Vec::new(),
                    cond_id: None,
                    term_branch_cond: None,
                    term_branch_cond_off: None,
                    term_switch_ii: None,
                    merge_label: None,
                    is_loop_header: false,
                    succ_labels: Vec::new(),
                    has_barrier: false,
                });
                continue;
            }
            let Some(blk) = blocks.last_mut() else {
                continue;
            };
            blk.inst_indices.push(ii);
            if op == OP_CONTROL_BARRIER && wc == 4 {
                blk.has_barrier = true;
                fn_has_barrier = true;
            } else if op == OP_VARIABLE
                && wc >= 4
                && (inst[3] == SC_PRIVATE || inst[3] == SC_FUNCTION)
            {
                priv_vars.insert(inst[2]);
            }
            if has_result_id(op, wc) {
                inst_def.insert(inst[2], ii);
                id_type.insert(inst[2], inst[1]);
                if wg_threads <= 64 {
                    if op == OP_GROUP_NON_UNIFORM_IADD && wc >= 6 && inst[4] == 2 {
                        // ExclusiveScan
                        excl_scan_ids.insert(inst[2]);
                    } else if op == OP_IADD
                        && wc >= 5
                        && (excl_scan_ids.contains(&inst[3]) || excl_scan_ids.contains(&inst[4]))
                    {
                        wave64_tids.insert(inst[2]);
                    } else if op == OP_LOAD
                        && wc >= 4
                        && builtins.get(&inst[3]) == Some(&29)
                    {
                        // LocalInvocationIndex
                        wave64_tids.insert(inst[2]);
                    }
                }
            }
            match op {
                OP_SELECTION_MERGE if wc >= 2 => {
                    blk.merge_label = Some(inst[1]);
                }
                OP_LOOP_MERGE if wc >= 3 => {
                    blk.is_loop_header = true;
                }
                OP_BRANCH if wc >= 2 => {
                    blk.succ_labels.push(inst[1]);
                }
                OP_BRANCH_COND if wc >= 4 => {
                    blk.cond_id = Some(inst[1]);
                    blk.term_branch_cond = Some((inst[1], inst[2], inst[3]));
                    blk.term_branch_cond_off = Some(off);
                    blk.succ_labels.push(inst[2]);
                    if inst[3] != inst[2] {
                        blk.succ_labels.push(inst[3]);
                    }
                }
                OP_SWITCH if wc >= 3 => {
                    blk.cond_id = Some(inst[1]);
                    blk.term_switch_ii = Some(ii);
                    blk.succ_labels.push(inst[2]);
                    let mut k = 4usize;
                    while k < wc {
                        if !blk.succ_labels.contains(&inst[k]) {
                            blk.succ_labels.push(inst[k]);
                        }
                        k += 2;
                    }
                }
                _ => {}
            }
        }

        if !fn_has_barrier || blocks.is_empty() {
            continue;
        }

        let n = blocks.len();
        let exit_idx = n;

        let is_timeout_4096_cmp = |id: u32, want_ge: bool| -> bool {
            let Some(&def_ii) = inst_def.get(&id) else {
                return false;
            };
            let (doff, dop, dwc) = insts[def_ii];
            let expected = if want_ge {
                OP_UGREATER_THAN_EQUAL
            } else {
                OP_ULESS_THAN
            };
            if dop != expected || dwc < 5 {
                return false;
            }
            let dinst = &words[doff..doff + dwc];
            if const_u32.get(&dinst[4]) != Some(&4096) {
                return false;
            }
            let Some(&add_ii) = inst_def.get(&dinst[3]) else {
                return false;
            };
            let (aoff, aop, awc) = insts[add_ii];
            if aop != OP_IADD || awc < 5 {
                return false;
            }
            let ainst = &words[aoff..aoff + awc];
            const_u32.get(&ainst[3]) == Some(&1) || const_u32.get(&ainst[4]) == Some(&1)
        };

        let is_and_with_timeout_4096 = |root: u32| -> bool {
            let mut stack = vec![(root, 0u8)];
            while let Some((id, depth)) = stack.pop() {
                if depth >= 8 {
                    continue;
                }
                let Some(&def_ii) = inst_def.get(&id) else {
                    continue;
                };
                let (doff, dop, dwc) = insts[def_ii];
                if dop != OP_LOGICAL_AND || dwc < 5 {
                    continue;
                }
                let dinst = &words[doff..doff + dwc];
                if is_timeout_4096_cmp(dinst[3], true) || is_timeout_4096_cmp(dinst[4], true) {
                    return true;
                }
                stack.push((dinst[3], depth + 1));
                stack.push((dinst[4], depth + 1));
            }
            false
        };

        let is_partner_abort_check = |id: u32| -> bool {
            let Some(&def_ii) = inst_def.get(&id) else {
                return false;
            };
            let (doff, dop, dwc) = insts[def_ii];
            if dop != OP_INOT_EQUAL || dwc < 5 {
                return false;
            }
            let dinst = &words[doff..doff + dwc];
            let other = if const_u32.get(&dinst[4]) == Some(&0) {
                dinst[3]
            } else if const_u32.get(&dinst[3]) == Some(&0) {
                dinst[4]
            } else {
                return false;
            };
            let Some(&bc_ii) = inst_def.get(&other) else {
                return false;
            };
            let (boff, bop, bwc) = insts[bc_ii];
            if bop != OP_GROUP_NON_UNIFORM_BROADCAST_FIRST || bwc < 5 {
                return false;
            }
            let binst = &words[boff..boff + bwc];
            inst_def
                .get(&binst[4])
                .is_some_and(|&ld_ii| insts[ld_ii].1 == OP_LOAD)
        };

        // Checks whether `start_lbl` is a pure early-return chain (only OpBranch -> OpReturn,
        // zero OpPhi / side effects).
        let is_pure_return_chain = |start_lbl: u32| -> bool {
            let Some(mut cur) = label_to_blk.get(&start_lbl).copied() else {
                return false;
            };
            for _ in 0..8 {
                let b = &blocks[cur];
                if b.inst_indices.len() != 1 {
                    return false;
                }
                let (off, op, wc) = insts[b.inst_indices[0]];
                if op == OP_RETURN {
                    return true;
                }
                if op == OP_BRANCH && wc >= 2 {
                    let next_lbl = words[off + 1];
                    let Some(&next_blk) = label_to_blk.get(&next_lbl) else {
                        return false;
                    };
                    if next_blk == cur {
                        return false;
                    }
                    cur = next_blk;
                } else {
                    return false;
                }
            }
            false
        };

        // Checks whether `lbl` is a bare `OpUnreachable` merge block (emitted by `dxil-spirv`'s
        // CFG structurizer for `OpSelectionMerge %unreach / OpBranchConditional %c %ret %body`
        // where both arms terminate in `OpReturn`).
        let is_unreachable_block = |lbl: u32| -> bool {
            let Some(&bidx) = label_to_blk.get(&lbl) else {
                return false;
            };
            let b = &blocks[bidx];
            b.inst_indices.len() == 1 && insts[b.inst_indices[0]].1 == OP_UNREACHABLE
        };

        // Recognizes early-return selections in both structured forms:
        // 1. `OpSelectionMerge %ret_merge / OpBranchConditional %c %ret_merge %body` (or swapped)
        // 2. `OpSelectionMerge %unreach / OpBranchConditional %c %ret_blk %body` (or swapped)
        //    where `%unreach` is `OpUnreachable` and exactly one arm is a pure return chain.
        // Returns `Some((skip_is_true, skip_lbl, body_lbl))`.
        let classify_early_return_selection =
            |merge_lbl: u32, tb: u32, fb: u32| -> Option<(bool, u32, u32)> {
                if tb == fb {
                    return None;
                }
                if merge_lbl == tb || merge_lbl == fb {
                    let skip_is_true = merge_lbl == tb;
                    let body_lbl = if skip_is_true { fb } else { tb };
                    if is_pure_return_chain(merge_lbl) {
                        return Some((skip_is_true, merge_lbl, body_lbl));
                    }
                    return None;
                }
                if is_unreachable_block(merge_lbl) {
                    let tb_ret = is_pure_return_chain(tb);
                    let fb_ret = is_pure_return_chain(fb);
                    if tb_ret && !fb_ret {
                        return Some((true, tb, fb));
                    }
                    if fb_ret && !tb_ret {
                        return Some((false, fb, tb));
                    }
                }
                None
            };

        // Checks whether the region starting at `body_lbl` before reaching `merge_lbl`
        // contains an OpControlBarrier.
        let body_reaches_barrier = |body_lbl: u32, merge_lbl: u32| -> bool {
            let Some(&start) = label_to_blk.get(&body_lbl) else {
                return false;
            };
            let stop = label_to_blk.get(&merge_lbl).copied();
            let mut seen = vec![false; n];
            let mut stack = vec![start];
            seen[start] = true;
            while let Some(u) = stack.pop() {
                if Some(u) == stop {
                    continue;
                }
                if blocks[u].has_barrier {
                    return true;
                }
                for &lbl in &blocks[u].succ_labels {
                    if let Some(&v) = label_to_blk.get(&lbl)
                        && Some(v) != stop
                        && !seen[v]
                    {
                        seen[v] = true;
                        stack.push(v);
                    }
                }
            }
            false
        };

        // Build initial CFG successor edges, pruning:
        // 1. Synthetic `victory-shader` 4096-iteration runaway-loop panic abort edges
        //    (`(iter + 1) < 4096` and `((... && (iter + 1) >= 4096) || partner_aborted)`).
        // 2. Multi-subgroup `OpGroupNonUniformAll(Subgroup)` early-return wave-skips
        //    around barrier-bearing bodies (RDNA2 `S_CBRANCH_EXECZ` early-out optimization):
        //    rewrite the branch condition to `OpConstantFalse`/`OpConstantTrue` so every
        //    subgroup traverses the already-predicated body and arrives at every hardware
        //    `OpControlBarrier` without deadlocking or racing.
        let mut live_succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (bi, blk) in blocks.iter().enumerate() {
            let mut pruned_target: Option<u32> = None;
            if let Some((cond, tb, fb)) = blk.term_branch_cond
                && let Some(&def_ii) = inst_def.get(&cond)
            {
                let (doff, dop, dwc) = insts[def_ii];
                let dinst = &words[doff..doff + dwc];
                if is_timeout_4096_cmp(cond, false) {
                    pruned_target = Some(fb);
                } else if dop == OP_LOGICAL_OR
                    && dwc >= 5
                    && ((is_and_with_timeout_4096(dinst[3]) && is_partner_abort_check(dinst[4]))
                        || (is_and_with_timeout_4096(dinst[4])
                            && is_partner_abort_check(dinst[3])))
                {
                    pruned_target = Some(tb);
                } else if wg_threads > 32
                    && tb != fb
                    && dop == OP_GROUP_NON_UNIFORM_ALL
                    && dwc >= 5
                    && const_u32.get(&dinst[3]) == Some(&3)
                    && let Some(merge_lbl) = blk.merge_label
                    && let Some((skip_is_true, skip_lbl, body_lbl)) =
                        classify_early_return_selection(merge_lbl, tb, fb)
                    && let Some(bc_off) = blk.term_branch_cond_off
                {
                    if body_reaches_barrier(body_lbl, merge_lbl)
                    {
                        let bool_ty = dinst[1];
                        let repl_id = if skip_is_true {
                            if let Some(&id) = bool_const_false.get(&bool_ty) {
                                Some(id)
                            } else if let Some(&ins_pos) = type_bool_end.get(&bool_ty) {
                                let id = next_id;
                                next_id += 1;
                                bool_const_false.insert(bool_ty, id);
                                synth_consts
                                    .entry(ins_pos)
                                    .or_default()
                                    .push((OP_CONSTANT_FALSE, bool_ty, id));
                                Some(id)
                            } else {
                                None
                            }
                        } else if let Some(&id) = bool_const_true.get(&bool_ty) {
                            Some(id)
                        } else if let Some(&ins_pos) = type_bool_end.get(&bool_ty) {
                            let id = next_id;
                            next_id += 1;
                            bool_const_true.insert(bool_ty, id);
                            synth_consts
                                .entry(ins_pos)
                                .or_default()
                                .push((OP_CONSTANT_TRUE, bool_ty, id));
                            Some(id)
                        } else {
                            None
                        };
                        if let Some(cid) = repl_id {
                            rewrite_branch_cond.insert(bc_off, cid);
                            pruned_target = Some(skip_lbl);
                        }
                    }
                }
            }
            for &lbl in &blk.succ_labels {
                if Some(lbl) == pruned_target {
                    continue;
                }
                if let Some(&dst) = label_to_blk.get(&lbl)
                    && !live_succs[bi].contains(&dst)
                {
                    live_succs[bi].push(dst);
                }
            }
            if live_succs[bi].is_empty() {
                live_succs[bi].push(exit_idx);
            }
        }

        // Per-block active predicates `(cond_id, skip_is_true, bool_ty)` accumulated from
        // neutralized per-lane divergent early-return guards whose bodies contain barriers.
        let mut block_preds: HashMap<usize, Vec<(u32, bool, u32)>> = HashMap::new();
        let mut neutralized_headers: HashSet<usize> = HashSet::new();
        let mut reachable = vec![false; n];
        let mut bfs_stack: Vec<usize> = Vec::with_capacity(n);
        let mut bar_div = vec![false; n];

        // Iteratively run phi-folding + post-dominance + uniformity taint analysis.
        // Whenever a multi-subgroup (`wg_threads > 32`) divergent early-return guard
        // around a barrier-bearing body (with no impure helper calls or unhandled
        // PhysicalStorageBuffer dereferences) is discovered, neutralize its entry
        // branch so all lanes converge at every barrier, record its guard predicate
        // for every block in the body, and re-run the analysis so any nested or
        // remaining divergent barriers are accurately classified.
        loop {
            // Iteratively fold boolean and u32 OpPhis whose only remaining live incoming
            // edges share the same constant value (eliminates dead 4096 abort checks and
            // structurizer exit-tag OpSwitch cases).
            let mut const_bool: HashMap<u32, bool> = global_const_bool.clone();
            let mut const_val_u32: HashMap<u32, u32> = const_u32.clone();
            loop {
                reachable.fill(false);
                bfs_stack.clear();
                reachable[0] = true;
                bfs_stack.push(0);
                while let Some(u) = bfs_stack.pop() {
                    for &s in &live_succs[u] {
                        if s < n && !reachable[s] {
                            reachable[s] = true;
                            bfs_stack.push(s);
                        }
                    }
                }
                let mut changed = false;
                for bi in 0..n {
                    if !reachable[bi] {
                        continue;
                    }
                    for &ii in &blocks[bi].inst_indices {
                        let (off, op, wc) = insts[ii];
                        if op != OP_PHI || wc < 5 {
                            continue;
                        }
                        let inst = &words[off..off + wc];
                        let res = inst[2];
                        if const_bool.contains_key(&res) || const_val_u32.contains_key(&res) {
                            continue;
                        }
                        let mut folded_b: Option<bool> = None;
                        let mut all_same_b = true;
                        let mut folded_u: Option<u32> = None;
                        let mut all_same_u = true;
                        let mut k = 3usize;
                        while k + 1 < wc {
                            let val_id = inst[k];
                            let pred_lbl = inst[k + 1];
                            k += 2;
                            let Some(&pb) = label_to_blk.get(&pred_lbl) else {
                                continue;
                            };
                            if !reachable[pb] || !live_succs[pb].contains(&bi) {
                                continue;
                            }
                            if all_same_b {
                                if let Some(&bv) = const_bool.get(&val_id) {
                                    match folded_b {
                                        None => folded_b = Some(bv),
                                        Some(prev) if prev == bv => {}
                                        Some(_) => all_same_b = false,
                                    }
                                } else {
                                    all_same_b = false;
                                }
                            }
                            if all_same_u {
                                if let Some(&uv) = const_val_u32.get(&val_id) {
                                    match folded_u {
                                        None => folded_u = Some(uv),
                                        Some(prev) if prev == uv => {}
                                        Some(_) => all_same_u = false,
                                    }
                                } else {
                                    all_same_u = false;
                                }
                            }
                            if !all_same_b && !all_same_u {
                                break;
                            }
                        }
                        if all_same_b && let Some(bv) = folded_b {
                            const_bool.insert(res, bv);
                            changed = true;
                        } else if all_same_u && let Some(uv) = folded_u {
                            const_val_u32.insert(res, uv);
                            changed = true;
                        }
                    }
                    if let Some((cond, tb, fb)) = blocks[bi].term_branch_cond
                        && let Some(&bv) = const_bool.get(&cond)
                    {
                        let keep_lbl = if bv { tb } else { fb };
                        let keep = label_to_blk.get(&keep_lbl).copied().unwrap_or(exit_idx);
                        if live_succs[bi].len() != 1 || live_succs[bi][0] != keep {
                            live_succs[bi].clear();
                            live_succs[bi].push(keep);
                            changed = true;
                        }
                    } else if let Some(sw_ii) = blocks[bi].term_switch_ii {
                        let (soff, _, swc) = insts[sw_ii];
                        let sinst = &words[soff..soff + swc];
                        if let Some(&sel_val) = const_val_u32.get(&sinst[1]) {
                            let mut keep_lbl = sinst[2]; // default target
                            let mut k = 3usize;
                            while k + 1 < swc {
                                if sinst[k] == sel_val {
                                    keep_lbl = sinst[k + 1];
                                    break;
                                }
                                k += 2;
                            }
                            let keep = label_to_blk.get(&keep_lbl).copied().unwrap_or(exit_idx);
                            if live_succs[bi].len() != 1 || live_succs[bi][0] != keep {
                                live_succs[bi].clear();
                                live_succs[bi].push(keep);
                                changed = true;
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }

            // Compute post-dominators over reachable blocks + virtual EXIT node using bitsets.
            let total_nodes = n + 1;
            let bw = total_nodes.div_ceil(64);
            let mut pdom: Vec<u64> = vec![!0u64; total_nodes * bw];
            // Clear unused tail bits in last word of each set.
            let rem_bits = total_nodes % 64;
            let tail_mask = if rem_bits == 0 {
                !0u64
            } else {
                (1u64 << rem_bits) - 1
            };
            for u in 0..total_nodes {
                pdom[u * bw + (bw - 1)] &= tail_mask;
            }
            // pdom[exit_idx] = { exit_idx }
            for w in 0..bw {
                pdom[exit_idx * bw + w] = 0;
            }
            pdom[exit_idx * bw + (exit_idx / 64)] = 1u64 << (exit_idx % 64);

            let mut tmp = vec![0u64; bw];
            loop {
                let mut changed = false;
                for bi in (0..n).rev() {
                    if !reachable[bi] {
                        continue;
                    }
                    let mut first = true;
                    for &s in &live_succs[bi] {
                        if s < n && !reachable[s] {
                            continue;
                        }
                        if first {
                            tmp.copy_from_slice(&pdom[s * bw..(s + 1) * bw]);
                            first = false;
                        } else {
                            for w in 0..bw {
                                tmp[w] &= pdom[s * bw + w];
                            }
                        }
                    }
                    if first {
                        tmp.fill(0);
                    }
                    tmp[bi / 64] |= 1u64 << (bi % 64);
                    let dst = &mut pdom[bi * bw..(bi + 1) * bw];
                    if dst != tmp.as_slice() {
                        dst.copy_from_slice(&tmp);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }

            // Precompute popcounts and immediate post-dominators ipdom[bi].
            let mut pdom_cnt = vec![0u32; total_nodes];
            for u in 0..total_nodes {
                let mut c = 0u32;
                for w in 0..bw {
                    c += pdom[u * bw + w].count_ones();
                }
                pdom_cnt[u] = c;
            }
            let mut ipdom = vec![exit_idx; n];
            for bi in 0..n {
                if !reachable[bi] {
                    continue;
                }
                let mut best = exit_idx;
                let mut best_cnt = 0u32;
                for w in 0..bw {
                    let mut bits = pdom[bi * bw + w];
                    if w == bi / 64 {
                        bits &= !(1u64 << (bi % 64));
                    }
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        let d = w * 64 + tz;
                        if d < total_nodes && pdom_cnt[d] > best_cnt {
                            best_cnt = pdom_cnt[d];
                            best = d;
                        }
                        bits &= bits - 1;
                    }
                }
                ipdom[bi] = best;
            }

            // Track AccessChain pointers rooted at Private/Function variables.
            let mut priv_ptr_base: HashMap<u32, u32> = HashMap::new();
            for &pv in &priv_vars {
                priv_ptr_base.insert(pv, pv);
            }
            for bi in 0..n {
                if !reachable[bi] {
                    continue;
                }
                for &ii in &blocks[bi].inst_indices {
                    let (off, op, wc) = insts[ii];
                    if (op == OP_ACCESS_CHAIN || op == OP_IN_BOUNDS_ACCESS_CHAIN) && wc >= 4 {
                        let inst = &words[off..off + wc];
                        if let Some(&root) = priv_ptr_base.get(&inst[3]) {
                            priv_ptr_base.insert(inst[2], root);
                        }
                    }
                }
            }

            // Workgroup-uniformity taint + divergent control-region fixpoint.
            let mut div_ids: HashSet<u32> = fn_div_seeds.clone();
            let mut div_branch = vec![false; n];
            let mut phi_div = vec![false; n];
            bar_div.fill(false);
            let mut visited = vec![false; n];

            loop {
                let mut changed = false;

                // 1. Mark newly divergent branches and expand their divergent regions up to ipdom.
                for bi in 0..n {
                    if !reachable[bi] || div_branch[bi] || live_succs[bi].len() <= 1 {
                        continue;
                    }
                    if let Some(cond) = blocks[bi].cond_id
                        && div_ids.contains(&cond)
                    {
                        div_branch[bi] = true;
                        changed = true;
                        let join = ipdom[bi];
                        visited.fill(false);
                        bfs_stack.clear();
                        for &s in &live_succs[bi] {
                            if s == join {
                                if join < n && !phi_div[join] {
                                    phi_div[join] = true;
                                    changed = true;
                                }
                            } else if s < n && !visited[s] {
                                visited[s] = true;
                                bfs_stack.push(s);
                            }
                        }
                        while let Some(u) = bfs_stack.pop() {
                            if !bar_div[u] {
                                bar_div[u] = true;
                                changed = true;
                            }
                            if !phi_div[u] {
                                phi_div[u] = true;
                                changed = true;
                            }
                            for &s in &live_succs[u] {
                                if s == join {
                                    if join < n && !phi_div[join] {
                                        phi_div[join] = true;
                                        changed = true;
                                    }
                                } else if s < n && !visited[s] {
                                    visited[s] = true;
                                    bfs_stack.push(s);
                                }
                            }
                        }
                    }
                }

                // 2. Propagate SSA taint across reachable blocks.
                for bi in 0..n {
                    if !reachable[bi] {
                        continue;
                    }
                    for &ii in &blocks[bi].inst_indices {
                        let (off, op, wc) = insts[ii];
                        let inst = &words[off..off + wc];
                        if matches!(op, OP_STORE | OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED)
                            && wc >= 3
                        {
                            if let Some(&root) = priv_ptr_base.get(&inst[1])
                                && !div_ids.contains(&root)
                                && (bar_div[bi]
                                    || div_ids.contains(&inst[1])
                                    || div_ids.contains(&inst[2])
                                    || (op == OP_COPY_MEMORY_SIZED
                                        && wc >= 4
                                        && div_ids.contains(&inst[3]))
                                    || (matches!(op, OP_COPY_MEMORY | OP_COPY_MEMORY_SIZED)
                                        && block_preds.contains_key(&bi)
                                        && is_psb_ptr(inst[2], &id_type, &ptr_type_sc)))
                            {
                                div_ids.insert(root);
                                changed = true;
                            }
                            continue;
                        }
                        if !has_result_id(op, wc) {
                            continue;
                        }
                        let res = inst[2];
                        if div_ids.contains(&res) || const_bool.contains_key(&res) {
                            continue;
                        }
                        // Wave64-on-Wave32: `tid >> k` (k >= 6) when wg_threads <= 64 is identically 0.
                        if op == OP_SHIFT_RIGHT_LOGICAL
                            && wc >= 5
                            && wg_threads <= 64
                            && wave64_tids.contains(&inst[3])
                            && const_u32.get(&inst[4]).copied().unwrap_or(0) >= 6
                        {
                            continue;
                        }
                        let becomes_div = if op == OP_PHI {
                            if phi_div[bi] {
                                true
                            } else {
                                let mut any_div = false;
                                let mut k = 3usize;
                                while k + 1 < wc {
                                    let val_id = inst[k];
                                    let pred_lbl = inst[k + 1];
                                    k += 2;
                                    if let Some(&pb) = label_to_blk.get(&pred_lbl)
                                        && reachable[pb]
                                        && live_succs[pb].contains(&bi)
                                        && div_ids.contains(&val_id)
                                    {
                                        any_div = true;
                                        break;
                                    }
                                }
                                any_div
                            }
                        } else if (333..=375).contains(&op) {
                            // OpGroupNonUniform*: Subgroup scope (3) is divergent across
                            // subgroups whenever wg_threads > 32; per-lane ops are always
                            // divergent.
                            let scope = const_u32.get(&inst[3]).copied().unwrap_or(3);
                            (scope == 3 && wg_threads > 32)
                                || !matches!(op, 334 | 335 | 336 | 338 | 339)
                        } else if (227..=244).contains(&op)
                            || matches!(
                                op,
                                OP_ATOMIC_FLAG_TEST_AND_SET
                                    | OP_ATOMIC_FMIN_EXT
                                    | OP_ATOMIC_FMAX_EXT
                                    | OP_ATOMIC_FADD_EXT
                            )
                            || (block_preds.contains_key(&bi)
                                && is_psb_load(op, inst, &id_type, &ptr_type_sc))
                        {
                            // OpAtomic* return values are unique per invocation, and
                            // predicated PhysicalStorageBuffer loads in neutralized bodies
                            // become divergent via OpPhi(loaded, null).
                            true
                        } else {
                            any_operand_id_div(op, inst, &div_ids)
                        };
                        if becomes_div {
                            div_ids.insert(res);
                            changed = true;
                        }
                    }
                }

                if !changed {
                    break;
                }
            }

            // Check for multi-subgroup per-lane divergent early-return guards around
            // barrier-bearing bodies that can be safely neutralized + side-effect predicated.
            let mut newly_neutralized = false;
            if wg_threads > 32 {
                for bi in 0..n {
                    if !reachable[bi]
                        || !div_branch[bi]
                        || live_succs[bi].len() <= 1
                        || blocks[bi].is_loop_header
                        || neutralized_headers.contains(&bi)
                    {
                        continue;
                    }
                    let Some((cond, tb, fb)) = blocks[bi].term_branch_cond else {
                        continue;
                    };
                    if tb == fb {
                        continue;
                    }
                    let Some(merge_lbl) = blocks[bi].merge_label else {
                        continue;
                    };
                    let Some((skip_is_true, _skip_lbl, body_lbl)) =
                        classify_early_return_selection(merge_lbl, tb, fb)
                    else {
                        continue;
                    };
                    let Some(bc_off) = blocks[bi].term_branch_cond_off else {
                        continue;
                    };
                    if !body_reaches_barrier(body_lbl, merge_lbl) {
                        continue;
                    }
                    let Some(&body_blk) = label_to_blk.get(&body_lbl) else {
                        continue;
                    };
                    let stop_blk = label_to_blk.get(&merge_lbl).copied();

                    // Collect all blocks reachable from `body_blk` before `merge_lbl` and verify
                    // `bi` strictly dominates every block in the region (single-entry region).
                    let mut in_body = vec![false; n];
                    let mut body_blocks: Vec<usize> = Vec::new();
                    let mut stack = vec![body_blk];
                    in_body[body_blk] = true;
                    while let Some(u) = stack.pop() {
                        if Some(u) == stop_blk {
                            continue;
                        }
                        body_blocks.push(u);
                        for &lbl in &blocks[u].succ_labels {
                            if let Some(&v) = label_to_blk.get(&lbl)
                                && Some(v) != stop_blk
                                && !in_body[v]
                            {
                                in_body[v] = true;
                                stack.push(v);
                            }
                        }
                    }
                    if in_body[bi] {
                        continue;
                    }
                    let mut single_entry = true;
                    'entry_chk: for p in 0..n {
                        if p == bi || in_body[p] {
                            continue;
                        }
                        for &lbl in &blocks[p].succ_labels {
                            if let Some(&v) = label_to_blk.get(&lbl)
                                && in_body[v]
                            {
                                single_entry = false;
                                break 'entry_chk;
                            }
                        }
                    }
                    if !single_entry {
                        continue;
                    }

                    // Ensure the body contains NO unhandled PhysicalStorageBuffer dereferences,
                    // NO impure helper calls, NO mesh/kill/terminate instructions, and every
                    // value-returning OpAtomic* or PhysicalStorageBuffer OpLoad/OpAtomicLoad
                    // has a non-pointer null-capable type for OpConstantNull synthesis.
                    let mut disqualified = false;
                    'body_chk: for &u in &body_blocks {
                        for &ii in &blocks[u].inst_indices {
                            let (off, op, wc) = insts[ii];
                            let inst = &words[off..off + wc];
                            if is_unhandled_psb_op(op, inst, &id_type, &ptr_type_sc)
                                || matches!(
                                    op,
                                    OP_VARIABLE
                                        | OP_KILL
                                        | OP_TERMINATE_INVOCATION
                                        | OP_EMIT_MESH_TASKS_EXT
                                        | OP_SET_MESH_OUTPUTS_EXT
                                        | OP_DEMOTE_TO_HELPER
                                )
                            {
                                disqualified = true;
                                break 'body_chk;
                            }
                            if op == OP_FUNCTION_CALL
                                && wc >= 4
                                && fn_impure.get(&inst[3]).copied().unwrap_or(true)
                            {
                                disqualified = true;
                                break 'body_chk;
                            }
                            if (is_mutating_value_atomic(op)
                                || is_psb_load(op, inst, &id_type, &ptr_type_sc))
                                && (wc < 4
                                    || ptr_type_sc.contains_key(&inst[1])
                                    || !null_capable_types.contains(&inst[1])
                                    || (!const_null_by_ty.contains_key(&inst[1])
                                        && !type_def_end.contains_key(&inst[1])))
                            {
                                disqualified = true;
                                break 'body_chk;
                            }
                        }
                    }
                    if disqualified {
                        continue;
                    }

                    let Some(bool_ty) = id_type
                        .get(&cond)
                        .copied()
                        .or_else(|| type_bool_end.keys().copied().next())
                    else {
                        continue;
                    };
                    let repl_id = if skip_is_true {
                        if let Some(&id) = bool_const_false.get(&bool_ty) {
                            Some(id)
                        } else if let Some(&ins_pos) = type_bool_end.get(&bool_ty) {
                            let id = next_id;
                            next_id += 1;
                            bool_const_false.insert(bool_ty, id);
                            synth_consts
                                .entry(ins_pos)
                                .or_default()
                                .push((OP_CONSTANT_FALSE, bool_ty, id));
                            Some(id)
                        } else {
                            None
                        }
                    } else if let Some(&id) = bool_const_true.get(&bool_ty) {
                        Some(id)
                    } else if let Some(&ins_pos) = type_bool_end.get(&bool_ty) {
                        let id = next_id;
                        next_id += 1;
                        bool_const_true.insert(bool_ty, id);
                        synth_consts
                            .entry(ins_pos)
                            .or_default()
                            .push((OP_CONSTANT_TRUE, bool_ty, id));
                        Some(id)
                    } else {
                        None
                    };
                    let Some(cid) = repl_id else {
                        continue;
                    };

                    // Rewrite entry branch to unconditionally enter body_blk and record
                    // guard predicate for every block in the body.
                    rewrite_branch_cond.insert(bc_off, cid);
                    neutralized_headers.insert(bi);
                    live_succs[bi].clear();
                    live_succs[bi].push(body_blk);
                    for &u in &body_blocks {
                        block_preds
                            .entry(u)
                            .or_default()
                            .push((cond, skip_is_true, bool_ty));
                    }
                    newly_neutralized = true;
                    break;
                }
            }

            if !newly_neutralized {
                break;
            }
        }

        for bi in 0..n {
            if !blocks[bi].has_barrier || !bar_div[bi] {
                continue;
            }
            for &ii in &blocks[bi].inst_indices {
                let (off, op, wc) = insts[ii];
                if op == OP_CONTROL_BARRIER && wc == 4 {
                    downgrade_offsets.insert(off);
                }
            }
        }

        // Predicate externally visible and Workgroup memory-mutating side effects inside
        // neutralized early-return bodies using clean structured CFG block-splitting.
        if !block_preds.is_empty() {
            let mut fn_split_blocks: Vec<(usize, usize, usize, Vec<u32>)> = Vec::new();
            let mut block_exit_label: HashMap<u32, u32> = HashMap::new();

            for (bi, blk) in blocks.iter().enumerate() {
                let Some(guards) = block_preds.get(&bi) else {
                    continue;
                };
                if guards.is_empty() || blk.inst_indices.is_empty() {
                    continue;
                }

                // Locate prologue (OpPhi / OpVariable) and epilogue (optional merge + terminator).
                let len = blk.inst_indices.len();
                let mut prologue_end = 0usize;
                for (k, &ii) in blk.inst_indices.iter().enumerate() {
                    let op = insts[ii].1;
                    if op == OP_PHI || op == OP_VARIABLE {
                        prologue_end = k + 1;
                    }
                }
                let mut epilogue_start = len.saturating_sub(1);
                let mut epilogue_merge_ii: Option<usize> = None;
                if epilogue_start > prologue_end {
                    let prev_ii = blk.inst_indices[epilogue_start - 1];
                    let prev_op = insts[prev_ii].1;
                    if prev_op == OP_SELECTION_MERGE || prev_op == OP_LOOP_MERGE {
                        epilogue_start -= 1;
                        epilogue_merge_ii = Some(prev_ii);
                    }
                }

                // Only split blocks that actually contain at least one mutating side effect
                // or PhysicalStorageBuffer memory load.
                let has_side_effect = blk.inst_indices[prologue_end..epilogue_start].iter().any(|&ii| {
                    let (off, op, wc) = insts[ii];
                    let inst = &words[off..off + wc];
                    is_mutating_void_side_effect(op, inst, &id_type, &ptr_type_sc)
                        || is_mutating_value_atomic(op)
                        || is_psb_load(op, inst, &id_type, &ptr_type_sc)
                });
                if !has_side_effect {
                    continue;
                }

                let orig_lbl = blk.label_id;
                let mut blk_out: Vec<u32> = Vec::with_capacity(len * 5);
                blk_out.extend_from_slice(&[(2 << 16) | OP_LABEL, orig_lbl]);
                for &ii in &blk.inst_indices[..prologue_end] {
                    let (off, _, wc) = insts[ii];
                    blk_out.extend_from_slice(&words[off..off + wc]);
                }
                let prologue_word_len = blk_out.len();

                let mut cur_lbl = orig_lbl;
                let mut defer_selection_merge: Option<usize> = None;

                // If this block is a loop header (`OpLoopMerge`), keep `OpLoopMerge` in `orig_lbl`
                // so loop backedges remain valid, and branch unconditionally to a fresh body
                // sub-block where the side-effect selection splits occur.
                if let Some(merge_ii) = epilogue_merge_ii {
                    let (moff, mop, mwc) = insts[merge_ii];
                    if mop == OP_LOOP_MERGE {
                        let body_sub = next_id;
                        next_id += 1;
                        let minst = &words[moff..moff + mwc];
                        blk_out.push(minst[0]);
                        blk_out.push(minst[1]); // merge target
                        // If single-block self-loop (continue target == orig_lbl), point continue
                        // target to body_sub which dominates the backedge block.
                        blk_out.push(if minst[2] == orig_lbl {
                            body_sub
                        } else {
                            minst[2]
                        });
                        blk_out.extend_from_slice(&minst[3..]);
                        blk_out.extend_from_slice(&[(2 << 16) | OP_BRANCH, body_sub]);
                        blk_out.extend_from_slice(&[(2 << 16) | OP_LABEL, body_sub]);
                        cur_lbl = body_sub;
                    } else {
                        defer_selection_merge = Some(merge_ii);
                    }
                }

                // Walk middle instructions, splitting around side effects (coalescing consecutive
                // void side effects into a single guarded block).
                let mut k = prologue_end;
                while k < epilogue_start {
                    let ii = blk.inst_indices[k];
                    let (off, op, wc) = insts[ii];
                    let inst = &words[off..off + wc];
                    let is_void_se = is_mutating_void_side_effect(op, inst, &id_type, &ptr_type_sc);
                    let is_val_se = is_mutating_value_atomic(op)
                        || is_psb_load(op, inst, &id_type, &ptr_type_sc);

                    if !is_void_se && !is_val_se {
                        if op == OP_CONTROL_BARRIER && wc == 4 && downgrade_offsets.contains(&off) {
                            blk_out.push((3 << 16) | OP_MEMORY_BARRIER);
                            blk_out.push(inst[2]);
                            blk_out.push(inst[3]);
                            downgraded_in_rewrites += 1;
                        } else {
                            blk_out.extend_from_slice(inst);
                        }
                        k += 1;
                        continue;
                    }

                    // Coalesce consecutive void side effects; emit each value-returning atomic
                    // or PhysicalStorageBuffer load in its own split so its OpPhi result is
                    // immediately available.
                    let run_end = if is_void_se {
                        let mut end = k + 1;
                        while end < epilogue_start {
                            let (noff, nop, nwc) = insts[blk.inst_indices[end]];
                            if is_mutating_void_side_effect(
                                nop,
                                &words[noff..noff + nwc],
                                &id_type,
                                &ptr_type_sc,
                            ) {
                                end += 1;
                            } else {
                                break;
                            }
                        }
                        end
                    } else {
                        k + 1
                    };

                    let exec_lbl = next_id;
                    next_id += 1;
                    let merge_lbl = next_id;
                    next_id += 1;

                    let (branch_cond, true_lbl, false_lbl) = if guards.len() == 1 {
                        let (c, skip_is_true, _) = guards[0];
                        if skip_is_true {
                            (c, merge_lbl, exec_lbl)
                        } else {
                            (c, exec_lbl, merge_lbl)
                        }
                    } else {
                        let mut acc: Option<u32> = None;
                        for &(c, skip_is_true, bty) in guards {
                            let keep_c = if skip_is_true {
                                let not_id = next_id;
                                next_id += 1;
                                blk_out.extend_from_slice(&[
                                    (4 << 16) | OP_LOGICAL_NOT,
                                    bty,
                                    not_id,
                                    c,
                                ]);
                                not_id
                            } else {
                                c
                            };
                            acc = Some(match acc {
                                None => keep_c,
                                Some(prev) => {
                                    let and_id = next_id;
                                    next_id += 1;
                                    blk_out.extend_from_slice(&[
                                        (5 << 16) | OP_LOGICAL_AND,
                                        bty,
                                        and_id,
                                        prev,
                                        keep_c,
                                    ]);
                                    and_id
                                }
                            });
                        }
                        (acc.unwrap(), exec_lbl, merge_lbl)
                    };

                    blk_out.extend_from_slice(&[(3 << 16) | OP_SELECTION_MERGE, merge_lbl, 0]);
                    blk_out.extend_from_slice(&[
                        (4 << 16) | OP_BRANCH_COND,
                        branch_cond,
                        true_lbl,
                        false_lbl,
                    ]);
                    blk_out.extend_from_slice(&[(2 << 16) | OP_LABEL, exec_lbl]);

                    let mut val_phi: Option<(u32, u32, u32)> = None;
                    for &sii in &blk.inst_indices[k..run_end] {
                        let (soff, sop, swc) = insts[sii];
                        let sinst = &words[soff..soff + swc];
                        if (is_mutating_value_atomic(sop)
                            || is_psb_load(sop, sinst, &id_type, &ptr_type_sc))
                            && swc >= 4
                        {
                            let res_ty = sinst[1];
                            let orig_res = sinst[2];
                            let fresh_res = next_id;
                            next_id += 1;
                            blk_out.push(sinst[0]);
                            blk_out.push(res_ty);
                            blk_out.push(fresh_res);
                            blk_out.extend_from_slice(&sinst[3..]);
                            val_phi = Some((res_ty, orig_res, fresh_res));
                        } else {
                            blk_out.extend_from_slice(sinst);
                        }
                    }

                    blk_out.extend_from_slice(&[(2 << 16) | OP_BRANCH, merge_lbl]);
                    blk_out.extend_from_slice(&[(2 << 16) | OP_LABEL, merge_lbl]);

                    if let Some((res_ty, orig_res, fresh_res)) = val_phi {
                        let null_id = if let Some(&id) = const_null_by_ty.get(&res_ty) {
                            id
                        } else {
                            let ins_pos = type_def_end[&res_ty];
                            let id = next_id;
                            next_id += 1;
                            const_null_by_ty.insert(res_ty, id);
                            synth_consts
                                .entry(ins_pos)
                                .or_default()
                                .push((OP_CONSTANT_NULL, res_ty, id));
                            id
                        };
                        blk_out.extend_from_slice(&[
                            (7 << 16) | OP_PHI,
                            res_ty,
                            orig_res,
                            fresh_res,
                            exec_lbl,
                            null_id,
                            cur_lbl,
                        ]);
                    }

                    cur_lbl = merge_lbl;
                    k = run_end;
                }

                // Emit deferred OpSelectionMerge (if any) and original terminator in `cur_lbl`.
                if let Some(merge_ii) = defer_selection_merge {
                    let (moff, _, mwc) = insts[merge_ii];
                    blk_out.extend_from_slice(&words[moff..moff + mwc]);
                }
                let term_ii = blk.inst_indices[len - 1];
                let (toff, top, twc) = insts[term_ii];
                let tinst = &words[toff..toff + twc];
                if top == OP_BRANCH_COND
                    && twc >= 4
                    && let Some(&new_cond) = rewrite_branch_cond.get(&toff)
                {
                    blk_out.push(tinst[0]);
                    blk_out.push(new_cond);
                    blk_out.extend_from_slice(&tinst[2..]);
                } else {
                    blk_out.extend_from_slice(tinst);
                }

                let blk_end_off = toff + twc;
                block_exit_label.insert(orig_lbl, cur_lbl);
                fn_split_blocks.push((blk.label_off, blk_end_off, prologue_word_len, blk_out));
            }

            // Update incoming predecessor block labels on all ORIGINAL OpPhi instructions in
            // this function (both in unsplit blocks and in the original prologues of split
            // blocks, never touching newly synthesized atomic OpPhis).
            if !block_exit_label.is_empty() {
                let split_starts: HashSet<usize> =
                    fn_split_blocks.iter().map(|(s, _, _, _)| *s).collect();
                for (start_off, end_off, prologue_word_len, mut blk_out) in fn_split_blocks {
                    let mut p = 2usize; // skip OpLabel
                    while p < prologue_word_len {
                        let w0 = blk_out[p];
                        let op = w0 & 0xFFFF;
                        let wc = (w0 >> 16) as usize;
                        if wc == 0 || p + wc > prologue_word_len {
                            break;
                        }
                        if op == OP_PHI && wc >= 5 {
                            let mut pk = 3usize;
                            while pk + 1 < wc {
                                if let Some(&new_pred) = block_exit_label.get(&blk_out[p + pk + 1])
                                {
                                    blk_out[p + pk + 1] = new_pred;
                                }
                                pk += 2;
                            }
                        }
                        p += wc;
                    }
                    block_rewrites.insert(start_off, (end_off, blk_out));
                }

                for blk in &blocks {
                    if split_starts.contains(&blk.label_off) {
                        continue;
                    }
                    for &ii in &blk.inst_indices {
                        let (off, op, wc) = insts[ii];
                        if op != OP_PHI || wc < 5 {
                            continue;
                        }
                        let inst = &words[off..off + wc];
                        let mut needs_update = false;
                        let mut pk = 3usize;
                        while pk + 1 < wc {
                            if block_exit_label.contains_key(&inst[pk + 1]) {
                                needs_update = true;
                                break;
                            }
                            pk += 2;
                        }
                        if needs_update {
                            let mut updated = inst.to_vec();
                            let mut pk = 3usize;
                            while pk + 1 < wc {
                                if let Some(&new_pred) = block_exit_label.get(&updated[pk + 1]) {
                                    updated[pk + 1] = new_pred;
                                }
                                pk += 2;
                            }
                            rewrite_phi_inst.insert(off, updated);
                        }
                    }
                }
            }
        }
    }

    if downgrade_offsets.is_empty()
        && rewrite_branch_cond.is_empty()
        && block_rewrites.is_empty()
    {
        return (words.to_vec(), 0);
    }

    let synth_words: usize = synth_consts.values().map(|v| v.len() * 3).sum();
    let rewrite_extra: usize = block_rewrites
        .iter()
        .map(|(&start, (end, w))| w.len().saturating_sub(end.saturating_sub(start)))
        .sum();
    let mut out = Vec::with_capacity(
        (words.len() + synth_words + rewrite_extra).saturating_sub(downgrade_offsets.len()),
    );
    out.extend_from_slice(&words[..5]);
    if next_id > out[3] {
        out[3] = next_id;
    }
    let mut pos = 5usize;
    let mut downgraded = downgraded_in_rewrites;
    while pos < words.len() {
        if let Some(entries) = synth_consts.get(&pos) {
            for &(cop, ty_id, cid) in entries {
                out.push((3 << 16) | cop);
                out.push(ty_id);
                out.push(cid);
            }
        }
        if let Some((end_pos, blk_words)) = block_rewrites.get(&pos) {
            out.extend_from_slice(blk_words);
            pos = *end_pos;
            continue;
        }
        let w0 = words[pos];
        let op = w0 & 0xFFFF;
        let wc = (w0 >> 16) as usize;
        if wc == 0 || pos + wc > words.len() {
            out.extend_from_slice(&words[pos..]);
            break;
        }
        let inst = &words[pos..pos + wc];
        if let Some(phi_words) = rewrite_phi_inst.get(&pos) {
            out.extend_from_slice(phi_words);
        } else if op == OP_CONTROL_BARRIER && wc == 4 && downgrade_offsets.contains(&pos) {
            out.push((3 << 16) | OP_MEMORY_BARRIER);
            out.push(inst[2]);
            out.push(inst[3]);
            downgraded += 1;
        } else if op == OP_BRANCH_COND
            && wc >= 4
            && let Some(&new_cond) = rewrite_branch_cond.get(&pos)
        {
            out.push(inst[0]);
            out.push(new_cond);
            out.extend_from_slice(&inst[2..]);
        } else {
            out.extend_from_slice(inst);
        }
        pos += wc;
    }
    (out, downgraded)
}

/// Rewrites descriptor array indices on every `DescriptorSet 0, Binding 0`
/// `StorageBuffer` runtime-array `OpVariable` (`SSBO` / bindless `CBV`) so they
/// index into the upper raw-twin half `[raw_twin_base .. 2 * raw_twin_base - 1]`
/// (`(idx & (raw_twin_base - 1)) | raw_twin_base`).
///
/// In a `VK_DESCRIPTOR_TYPE_MUTABLE_EXT` bindless descriptor buffer where
/// typed `Buffer<T>`/`RWBuffer<T>` descriptors (`UNIFORM_TEXEL_BUFFER` /
/// `STORAGE_TEXEL_BUFFER`) occupy `[0 .. raw_twin_base - 1]` and raw
/// `STORAGE_BUFFER` twins of every buffer/CBV occupy
/// `[raw_twin_base .. 2 * raw_twin_base - 1]`, redirecting all `StorageBuffer`
/// accesses to the twin half eliminates hardware descriptor-type collisions when
/// different shaders view the same slot as both typed and raw buffers.
///
/// `raw_twin_base` must be a non-zero power of two. Returns the number of
/// `OpAccessChain` instructions rewritten.
pub fn rewrite_ssbo_descriptor_indices(words: &mut Vec<u32>, raw_twin_base: u32) -> usize {
    use std::collections::{HashMap, HashSet};

    const SPIRV_MAGIC: u32 = 0x0723_0203;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_CONSTANT: u32 = 43;
    const OP_FUNCTION: u32 = 54;
    const OP_VARIABLE: u32 = 59;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
    const OP_DECORATE: u32 = 71;
    const OP_BITWISE_OR: u32 = 197;
    const OP_BITWISE_AND: u32 = 199;
    const STORAGE_CLASS_STORAGE_BUFFER: u32 = 12;
    const DEC_BINDING: u32 = 33;
    const DEC_DESCRIPTOR_SET: u32 = 34;
    const DEC_NON_UNIFORM: u32 = 5300;

    if words.len() < 5
        || words[0] != SPIRV_MAGIC
        || raw_twin_base == 0
        || !raw_twin_base.is_power_of_two()
    {
        return 0;
    }

    let mut int32_types: HashSet<u32> = HashSet::new();
    let mut u32_ty: Option<u32> = None;
    let mut runtime_arrays: HashSet<u32> = HashSet::new();
    let mut ssbo_rt_ptrs: HashSet<u32> = HashSet::new();
    let mut desc_set: HashMap<u32, u32> = HashMap::new();
    let mut binding: HashMap<u32, u32> = HashMap::new();
    let mut non_uniform: HashSet<u32> = HashSet::new();
    let mut target_vars: HashSet<u32> = HashSet::new();
    let mut id_int_ty: HashMap<u32, u32> = HashMap::new();

    let mut first_type_offset: Option<usize> = None;
    let mut first_func_offset: Option<usize> = None;
    let mut i = 5usize;
    while i < words.len() {
        let w0 = words[i];
        let op = w0 & 0xFFFF;
        let wc = (w0 >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            return 0;
        }
        let inst = &words[i..i + wc];
        match op {
            OP_DECORATE if wc >= 3 => {
                let target = inst[1];
                match inst[2] {
                    DEC_DESCRIPTOR_SET if wc >= 4 => {
                        desc_set.insert(target, inst[3]);
                    }
                    DEC_BINDING if wc >= 4 => {
                        binding.insert(target, inst[3]);
                    }
                    DEC_NON_UNIFORM => {
                        non_uniform.insert(target);
                    }
                    _ => {}
                }
            }
            OP_TYPE_INT if wc >= 4 => {
                first_type_offset.get_or_insert(i);
                if inst[2] == 32 {
                    int32_types.insert(inst[1]);
                    if inst[3] == 0 {
                        u32_ty = Some(inst[1]);
                    }
                }
            }
            19..=39 => {
                first_type_offset.get_or_insert(i);
                if op == OP_TYPE_RUNTIME_ARRAY && wc >= 3 {
                    runtime_arrays.insert(inst[1]);
                } else if op == OP_TYPE_POINTER
                    && wc >= 4
                    && inst[2] == STORAGE_CLASS_STORAGE_BUFFER
                    && runtime_arrays.contains(&inst[3])
                {
                    ssbo_rt_ptrs.insert(inst[1]);
                }
            }
            OP_VARIABLE if wc >= 4 => {
                if inst[3] == STORAGE_CLASS_STORAGE_BUFFER
                    && ssbo_rt_ptrs.contains(&inst[1])
                    && desc_set.get(&inst[2]) == Some(&0)
                    && binding.get(&inst[2]) == Some(&0)
                {
                    target_vars.insert(inst[2]);
                }
            }
            OP_FUNCTION => {
                first_func_offset.get_or_insert(i);
            }
            _ => {
                if wc >= 3
                    && int32_types.contains(&inst[1])
                    && !matches!(
                        op,
                        0..=11 | 13..=40 | 54 | 56 | 59 | 62 | 71..=76 | 246..=255
                    )
                {
                    id_int_ty.insert(inst[2], inst[1]);
                }
            }
        }
        i += wc;
    }

    if target_vars.is_empty() {
        return 0;
    }
    let Some(default_u32_ty) = u32_ty.or_else(|| int32_types.iter().copied().next()) else {
        return 0;
    };
    let (Some(dec_insert_at), Some(const_insert_at)) = (first_type_offset, first_func_offset)
    else {
        return 0;
    };

    // Pass 2: discover which 32-bit integer types are used as base indices.
    let mut used_idx_tys: HashSet<u32> = HashSet::new();
    let mut rewrite_count = 0usize;
    let mut i = const_insert_at;
    while i < words.len() {
        let w0 = words[i];
        let op = w0 & 0xFFFF;
        let wc = (w0 >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            return 0;
        }
        if matches!(op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
            && wc >= 5
            && target_vars.contains(&words[i + 3])
        {
            let idx_ty = id_int_ty
                .get(&words[i + 4])
                .copied()
                .unwrap_or(default_u32_ty);
            used_idx_tys.insert(idx_ty);
            rewrite_count += 1;
        }
        i += wc;
    }
    if rewrite_count == 0 {
        return 0;
    }

    let mut next_id = words[3];
    let mut alloc_id = || -> u32 {
        let id = next_id;
        next_id += 1;
        id
    };

    let mask_val = raw_twin_base - 1;
    let mut ty_consts: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut const_words: Vec<u32> = Vec::new();
    let mut sorted_tys: Vec<u32> = used_idx_tys.into_iter().collect();
    sorted_tys.sort_unstable();
    for ty in sorted_tys {
        let c_mask = alloc_id();
        let c_base = alloc_id();
        ty_consts.insert(ty, (c_mask, c_base));
        const_words.extend_from_slice(&[(4 << 16) | OP_CONSTANT, ty, c_mask, mask_val]);
        const_words.extend_from_slice(&[(4 << 16) | OP_CONSTANT, ty, c_base, raw_twin_base]);
    }

    // Pass 3: build rewritten function bodies and collect any NonUniform decorations.
    let mut func_words: Vec<u32> =
        Vec::with_capacity(words.len() - const_insert_at + rewrite_count * 10);
    let mut extra_decs: Vec<u32> = Vec::new();
    let mut i = const_insert_at;
    while i < words.len() {
        let w0 = words[i];
        let op = w0 & 0xFFFF;
        let wc = (w0 >> 16) as usize;
        let inst = &words[i..i + wc];
        i += wc;
        if matches!(op, OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN)
            && wc >= 5
            && target_vars.contains(&inst[3])
        {
            let idx0 = inst[4];
            let idx_ty = id_int_ty.get(&idx0).copied().unwrap_or(default_u32_ty);
            let (c_mask, c_base) = ty_consts[&idx_ty];
            let masked_id = alloc_id();
            let twin_id = alloc_id();
            if non_uniform.contains(&idx0) || non_uniform.contains(&inst[2]) {
                extra_decs.extend_from_slice(&[(3 << 16) | OP_DECORATE, masked_id, DEC_NON_UNIFORM]);
                extra_decs.extend_from_slice(&[(3 << 16) | OP_DECORATE, twin_id, DEC_NON_UNIFORM]);
            }
            func_words.extend_from_slice(&[
                (5 << 16) | OP_BITWISE_AND,
                idx_ty,
                masked_id,
                idx0,
                c_mask,
            ]);
            func_words.extend_from_slice(&[
                (5 << 16) | OP_BITWISE_OR,
                idx_ty,
                twin_id,
                masked_id,
                c_base,
            ]);
            func_words.extend_from_slice(&inst[..4]);
            func_words.push(twin_id);
            func_words.extend_from_slice(&inst[5..]);
        } else {
            func_words.extend_from_slice(inst);
        }
    }

    let mut out = Vec::with_capacity(
        words.len() + extra_decs.len() + const_words.len() + rewrite_count * 10,
    );
    out.extend_from_slice(&words[..dec_insert_at]);
    out.extend_from_slice(&extra_decs);
    out.extend_from_slice(&words[dec_insert_at..const_insert_at]);
    out.extend_from_slice(&const_words);
    out.extend_from_slice(&func_words);
    out[3] = next_id;
    *words = out;
    rewrite_count
}

#[cfg(test)]
mod barrier_tests {
    use super::{rewrite_ssbo_descriptor_indices, sanitize_divergent_barriers};

    #[test]
    fn rewrites_set0_binding0_ssbo_runtime_array_access_chain() {
        let mut words: Vec<u32> = vec![
            0x0723_0203,
            0x0001_0600,
            0,
            20,
            0,
            // Decorations on %10 (DescriptorSet 0, Binding 0)
            (4 << 16) | 71,
            10,
            34,
            0,
            (4 << 16) | 71,
            10,
            33,
            0,
            // %2 = OpTypeInt 32 0
            (4 << 16) | 21,
            2,
            32,
            0,
            // %3 = OpTypeStruct %2
            (3 << 16) | 30,
            3,
            2,
            // %4 = OpTypeRuntimeArray %3
            (3 << 16) | 29,
            4,
            3,
            // %5 = OpTypePointer StorageBuffer %4
            (4 << 16) | 32,
            5,
            12,
            4,
            // %6 = OpTypePointer StorageBuffer %3
            (4 << 16) | 32,
            6,
            12,
            3,
            // %10 = OpVariable %5 StorageBuffer
            (4 << 16) | 59,
            5,
            10,
            12,
            // %11 = OpConstant %2 42
            (4 << 16) | 43,
            2,
            11,
            42,
            // Function with OpAccessChain %6 %12 %10 %11
            (5 << 16) | 54,
            1,
            15,
            0,
            1,
            (5 << 16) | 65,
            6,
            12,
            10,
            11,
            (1 << 16) | 56,
        ];
        let rewritten = rewrite_ssbo_descriptor_indices(&mut words, 1 << 20);
        assert_eq!(rewritten, 1);
        assert_eq!(words[3], 24);
        assert!(words.windows(4).any(|w| w == [(4 << 16) | 43, 2, 20, (1 << 20) - 1]));
        assert!(words.windows(4).any(|w| w == [(4 << 16) | 43, 2, 21, 1 << 20]));
        assert!(words.windows(5).any(|w| w == [(5 << 16) | 65, 6, 12, 10, 23]));
    }

    #[test]
    fn preserves_top_level_and_downgrades_divergent_control_barrier() {
        // Minimal synthetic SPIR-V word stream covering all four cases:
        // 1. Top-level ControlBarrier before any merge/return -> preserved
        // 2. ControlBarrier inside OpSelectionMerge(%99) -> downgraded
        // 3. ControlBarrier inside OpLoopMerge(%98, %97) -> downgraded
        // 4. Top-level ControlBarrier after an early OpReturn -> downgraded
        let words: Vec<u32> = vec![
            0x0723_0203,
            0x0001_0600,
            0,
            100,
            0,
            // 1. Top-level barrier (preserved)
            (4 << 16) | 224,
            2,
            2,
            264,
            // 2. Selection-divergent barrier (downgraded)
            (3 << 16) | 247,
            99,
            0,
            (4 << 16) | 224,
            2,
            2,
            2376,
            (2 << 16) | 248,
            99,
            // 3. Loop-divergent barrier (downgraded)
            (4 << 16) | 246,
            98,
            97,
            0,
            (4 << 16) | 224,
            2,
            2,
            264,
            (2 << 16) | 248,
            98,
            // 4. Early OpReturn followed by top-level barrier (downgraded)
            (1 << 16) | 253,
            (4 << 16) | 224,
            2,
            2,
            264,
            (1 << 16) | 56,
        ];
        let (out, downgraded) = sanitize_divergent_barriers(&words);
        assert_eq!(downgraded, 3);
        assert_eq!(out.len(), words.len() - 3);
        // First barrier remains OpControlBarrier (224).
        assert_eq!(out[5], (4 << 16) | 224);
        // Second barrier (inside selection) became OpMemoryBarrier (225) with (2, 2376).
        assert_eq!(&out[12..15], &[(3 << 16) | 225, 2, 2376]);
        // Third barrier (inside loop) became OpMemoryBarrier (225) with (2, 264).
        assert_eq!(&out[21..24], &[(3 << 16) | 225, 2, 264]);
        // Fourth barrier (after early OpReturn) became OpMemoryBarrier (225) with (2, 264).
        assert_eq!(&out[27..30], &[(3 << 16) | 225, 2, 264]);
    }

    #[test]
    fn uniformity_analysis_preserves_uniform_and_downgrades_divergent_barriers() {
        // Real structured SPIR-V function with LocalSize (64, 1, 1):
        // - %10: BuiltIn WorkgroupId (uniform)
        // - %11: BuiltIn LocalInvocationId (divergent)
        // 1. Selection on WorkgroupId-derived cond (%22) -> barrier PRESERVED
        // 2. Selection on LocalInvocationId-derived cond (%32) -> barrier DOWNGRADED
        // 3. Divergent early OpReturn on %32 -> subsequent barrier DOWNGRADED
        let words: Vec<u32> = vec![
            0x0723_0203,
            0x0001_0600,
            0,
            100,
            0,
            // OpExecutionMode %1 LocalSize 64 1 1
            (6 << 16) | 16,
            1,
            17,
            64,
            1,
            1,
            // OpDecorate %10 BuiltIn WorkgroupId(26)
            (4 << 16) | 71,
            10,
            11,
            26,
            // OpDecorate %11 BuiltIn LocalInvocationId(27)
            (4 << 16) | 71,
            11,
            11,
            27,
            // Constants: %2 = u32(2), %3 = u32(264), %4 = u32(0)
            (4 << 16) | 43,
            5,
            2,
            2,
            (4 << 16) | 43,
            5,
            3,
            264,
            (4 << 16) | 43,
            5,
            4,
            0,
            // Variables %10 (WorkgroupId) and %11 (LocalInvocationId), StorageClass Input(1)
            (4 << 16) | 59,
            6,
            10,
            1,
            (4 << 16) | 59,
            6,
            11,
            1,
            // OpFunction %1
            (5 << 16) | 54,
            7,
            1,
            0,
            8,
            // Block 50 (entry): load uniform %21 and divergent %31, branch on uniform %22
            (2 << 16) | 248,
            50,
            (4 << 16) | 61,
            5,
            21,
            10, // %21 = OpLoad %10 (uniform)
            (5 << 16) | 170,
            9,
            22,
            21,
            4, // %22 = OpIEqual %21 %0 (uniform)
            (4 << 16) | 61,
            5,
            31,
            11, // %31 = OpLoad %11 (divergent)
            (5 << 16) | 170,
            9,
            32,
            31,
            4, // %32 = OpIEqual %31 %0 (divergent)
            (3 << 16) | 247,
            52,
            0, // OpSelectionMerge %52
            (4 << 16) | 250,
            22,
            51,
            52, // OpBranchConditional %22 %51 %52 (UNIFORM)
            // Block 51 (uniform arm): barrier MUST be preserved
            (2 << 16) | 248,
            51,
            (4 << 16) | 224,
            2,
            2,
            3,
            (2 << 16) | 249,
            52,
            // Block 52 (merge): branch on divergent %32
            (2 << 16) | 248,
            52,
            (3 << 16) | 247,
            54,
            0, // OpSelectionMerge %54
            (4 << 16) | 250,
            32,
            53,
            54, // OpBranchConditional %32 %53 %54 (DIVERGENT)
            // Block 53 (divergent arm): barrier MUST be downgraded
            (2 << 16) | 248,
            53,
            (4 << 16) | 224,
            2,
            2,
            3,
            (2 << 16) | 249,
            54,
            // Block 54 (merge): divergent early OpReturn
            (2 << 16) | 248,
            54,
            (3 << 16) | 247,
            56,
            0,
            (4 << 16) | 250,
            32,
            55,
            56, // if (%32) return; else continue to %56
            // Block 55: OpReturn
            (2 << 16) | 248,
            55,
            (1 << 16) | 253,
            // Block 56: barrier after divergent early OpReturn -> MUST be downgraded
            (2 << 16) | 248,
            56,
            (4 << 16) | 224,
            2,
            2,
            3,
            (1 << 16) | 253,
            (1 << 16) | 56, // OpFunctionEnd
        ];
        let (out, downgraded) = sanitize_divergent_barriers(&words);
        assert_eq!(downgraded, 2, "only the 2 divergent barriers should be downgraded");
        // Exactly 1 OpControlBarrier preserved (in uniform block 51) and 2 OpMemoryBarrier emitted.
        let mut ctrl = 0usize;
        let mut mem = 0usize;
        let mut i = 5usize;
        while i < out.len() {
            let op = out[i] & 0xFFFF;
            let wc = (out[i] >> 16) as usize;
            if op == 224 {
                ctrl += 1;
            } else if op == 225 {
                mem += 1;
            }
            i += wc;
        }
        assert_eq!(ctrl, 1);
        assert_eq!(mem, 2);
    }

    #[test]
    fn preserves_barriers_guarded_by_wave64_ballot_and_synthetic_4096_abort() {
        // LocalSize (64, 1, 1):
        // 1. Wave64 tid = %base + ExclusiveScan; wave64_id = tid >> 6 (identically 0 -> uniform!)
        //    Selection on wave64_id == 0 preserves its OpControlBarrier.
        // 2. Loop with synthetic victory-shader `(iter + 1) < 4096` abort branch to OpReturn:
        //    Post-loop OpControlBarrier is preserved because normal execution never takes >=4096.
        let words: Vec<u32> = vec![
            0x0723_0203,
            0x0001_0600,
            0,
            100,
            0,
            (6 << 16) | 16,
            1,
            17,
            64,
            1,
            1, // LocalSize 64 1 1
            // Constants
            (4 << 16) | 43,
            5,
            2,
            2, // %2 = 2 (Workgroup scope)
            (4 << 16) | 43,
            5,
            3,
            3, // %3 = 3 (Subgroup scope)
            (4 << 16) | 43,
            5,
            4,
            1, // %4 = 1
            (4 << 16) | 43,
            5,
            6,
            6, // %6 = 6
            (4 << 16) | 43,
            5,
            7,
            4096, // %7 = 4096
            (4 << 16) | 43,
            5,
            8,
            0, // %8 = 0
            (3 << 16) | 41,
            9,
            10, // %10 = true
            (3 << 16) | 42,
            9,
            11, // %11 = false
            // OpFunction %1
            (5 << 16) | 54,
            12,
            1,
            0,
            13,
            // Block 50: Wave64 tid >> 6 -> uniform branch -> barrier in 51
            (2 << 16) | 248,
            50,
            (6 << 16) | 349,
            5,
            20,
            3,
            2,
            4, // %20 = OpGroupNonUniformIAdd Subgroup ExclusiveScan %1
            (5 << 16) | 128,
            5,
            21,
            8,
            20, // %21 = OpIAdd %0 %20 (tid in 0..63)
            (5 << 16) | 194,
            5,
            22,
            21,
            6, // %22 = tid >> 6 (identically 0 -> uniform!)
            (5 << 16) | 170,
            9,
            23,
            22,
            8, // %23 = (%22 == 0)
            (3 << 16) | 247,
            52,
            0,
            (4 << 16) | 250,
            23,
            51,
            52,
            // Block 51: barrier inside Wave64-uniform selection -> PRESERVED
            (2 << 16) | 248,
            51,
            (4 << 16) | 224,
            2,
            2,
            264,
            (2 << 16) | 249,
            52,
            // Block 52: loop header (divergent exit + synthetic 4096 guard)
            (2 << 16) | 248,
            52,
            (7 << 16) | 245,
            5,
            30,
            8,
            50,
            31,
            54, // %30 = phi(0 from 50, %31 from 54) (wait: simplified pred 51/50 -> 52)
            (4 << 16) | 246,
            55,
            54,
            0,
            (5 << 16) | 170,
            9,
            32,
            20,
            8, // %32 = (lane == 0) (divergent!)
            (4 << 16) | 250,
            32,
            53,
            54, // normal exit -> 53, continue -> 54
            // Block 53: normal loop exit -> 55
            (2 << 16) | 248,
            53,
            (2 << 16) | 249,
            55,
            // Block 54: backedge with synthetic `(iter + 1) < 4096` guard
            (2 << 16) | 248,
            54,
            (5 << 16) | 128,
            5,
            31,
            30,
            4, // %31 = %30 + 1
            (5 << 16) | 176,
            9,
            33,
            31,
            7, // %33 = %31 < 4096
            (4 << 16) | 250,
            33,
            52,
            55, // backedge 52 or abort 55
            // Block 55: merge with abort phi (%true from 53, %false from 54)
            (2 << 16) | 248,
            55,
            (7 << 16) | 245,
            9,
            34,
            10,
            53,
            11,
            54,
            (3 << 16) | 247,
            57,
            0,
            (4 << 16) | 250,
            34,
            57,
            56, // if (%34) continue 57 else abort 56
            // Block 56: synthetic abort OpReturn
            (2 << 16) | 248,
            56,
            (1 << 16) | 253,
            // Block 57: post-loop barrier -> PRESERVED
            (2 << 16) | 248,
            57,
            (4 << 16) | 224,
            2,
            2,
            264,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ];
        let (_out, downgraded) = sanitize_divergent_barriers(&words);
        assert_eq!(downgraded, 0, "both uniform Wave64-ballot and post-4096 barriers must be preserved");
    }

    #[test]
    fn sanitize_neutralizes_subgroup_all_early_return_and_prunes_wave64_timeout_abort() {
        // 1) Multi-subgroup (LocalSize 512) OpGroupNonUniformAll(Subgroup) early-return skip
        //    around a barrier body: the skip branch must be neutralized to OpConstantFalse and
        //    the barrier must be preserved (0 downgraded).
        let words_skip: Vec<u32> = vec![
            0x0723_0203, 0x0001_0500, 0, 100, 0,
            (6 << 16) | 16, 1, 17, 512, 1, 1, // OpExecutionMode LocalSize 512 1 1
            (2 << 16) | 20, 9,                // %9 = OpTypeBool
            (4 << 16) | 43, 5, 3, 3,          // %3 = const 3 (Subgroup scope)
            (4 << 16) | 43, 5, 2, 2,          // %2 = const 2 (Workgroup scope)
            (4 << 16) | 43, 5, 264, 264,      // %264 = const 264
            (3 << 16) | 42, 9, 11,            // %11 = OpConstantFalse %9
            (5 << 16) | 54, 1, 1, 0, 1,       // OpFunction
            (2 << 16) | 248, 50,              // Label %50
            (5 << 16) | 334, 9, 20, 3, 11,    // %20 = OpGroupNonUniformAll %9 Subgroup %11
            (3 << 16) | 247, 52, 0,           // OpSelectionMerge %52 None
            (4 << 16) | 250, 20, 52, 51,      // OpBranchConditional %20 %52 %51
            (2 << 16) | 248, 51,              // Label %51 (body with barrier)
            (4 << 16) | 224, 2, 2, 264,       // OpControlBarrier
            (2 << 16) | 249, 52,              // OpBranch %52
            (2 << 16) | 248, 52,              // Label %52 (pure early-return merge)
            (1 << 16) | 253,                  // OpReturn
            (1 << 16) | 56,                   // OpFunctionEnd
        ];
        let (out_skip, downgraded_skip) = sanitize_divergent_barriers(&words_skip);
        assert_eq!(downgraded_skip, 0, "barrier inside neutralized OpGroupNonUniformAll body must be preserved");
        // Verify OpBranchConditional condition was rewritten from %20 to %11 (OpConstantFalse).
        assert!(
            out_skip.windows(4).any(|w| w == [(4 << 16) | 250, 11, 52, 51]),
            "OpBranchConditional must use OpConstantFalse (%11)"
        );

        // 2) Wave64-spinlock timeout panic-abort `OpLogicalOr(OpLogicalAnd(..., iter+1 >= 4096), partner_aborted)`:
        //    the panic abort edge must be pruned so the subsequent barrier is preserved.
        let words_abort: Vec<u32> = vec![
            0x0723_0203, 0x0001_0500, 0, 100, 0,
            (6 << 16) | 16, 1, 17, 1024, 1, 1, // LocalSize 1024 1 1
            (2 << 16) | 20, 9,                 // %9 = OpTypeBool
            (4 << 16) | 43, 5, 2, 2,           // %2 = const 2
            (4 << 16) | 43, 5, 3, 3,           // %3 = const 3 (Subgroup)
            (4 << 16) | 43, 5, 4, 1,           // %4 = const 1
            (4 << 16) | 43, 5, 7, 4096,        // %7 = const 4096
            (4 << 16) | 43, 5, 8, 0,           // %8 = const 0
            (4 << 16) | 43, 5, 264, 264,       // %264 = const 264
            (5 << 16) | 54, 1, 1, 0, 1,        // OpFunction
            (2 << 16) | 248, 50,               // Label %50
            (4 << 16) | 61, 5, 21, 19,         // %21 = OpLoad %19 (partner abort flag)
            (5 << 16) | 338, 5, 22, 3, 21,     // %22 = OpGroupNonUniformBroadcastFirst Subgroup %21
            (5 << 16) | 171, 9, 23, 22, 8,     // %23 = OpINotEqual %22 0 (partner_aborted)
            (5 << 16) | 128, 5, 24, 21, 4,     // %24 = OpIAdd iter 1
            (5 << 16) | 174, 9, 25, 24, 7,     // %25 = OpUGreaterThanEqual %24 4096
            (5 << 16) | 167, 9, 26, 23, 25,    // %26 = OpLogicalAnd ... %25
            (5 << 16) | 166, 9, 27, 26, 23,    // %27 = OpLogicalOr %26 %23
            (3 << 16) | 247, 52, 0,            // OpSelectionMerge %52 None
            (4 << 16) | 250, 27, 51, 52,       // OpBranchConditional %27 abort(%51) cont(%52)
            (2 << 16) | 248, 51,               // Label %51 (panic abort return)
            (1 << 16) | 253,                   // OpReturn
            (2 << 16) | 248, 52,               // Label %52 (post-spinlock barrier)
            (4 << 16) | 224, 2, 2, 264,        // OpControlBarrier
            (1 << 16) | 253,                   // OpReturn
            (1 << 16) | 56,                    // OpFunctionEnd
        ];
        let (_out_abort, downgraded_abort) = sanitize_divergent_barriers(&words_abort);
        assert_eq!(downgraded_abort, 0, "post-Wave64-timeout-abort barrier must be preserved");
    }

    #[cfg(unix)]
    fn run_spirv_val(words: &[u32], label: &str) {
        let val_path = std::path::Path::new("/usr/bin/spirv-val");
        if !val_path.exists() {
            return;
        }
        let mut child = std::process::Command::new(val_path)
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("failed to spawn /usr/bin/spirv-val");
        {
            use std::io::Write;
            let stdin = child.stdin.as_mut().expect("spirv-val stdin");
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            stdin.write_all(&bytes).expect("failed writing spirv-val stdin");
        }
        let output = child.wait_with_output().expect("failed waiting on spirv-val");
        assert!(
            output.status.success(),
            "spirv-val failed for {label}:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    fn count_opcode(words: &[u32], target_op: u32) -> usize {
        let mut count = 0usize;
        let mut i = 5usize;
        while i < words.len() {
            let op = words[i] & 0xFFFF;
            let wc = (words[i] >> 16) as usize;
            if wc == 0 || i + wc > words.len() {
                break;
            }
            if op == target_op {
                count += 1;
            }
            i += wc;
        }
        count
    }

    #[test]
    fn sanitize_neutralizes_divergent_early_return_and_predicates_side_effects() {
        // Complete valid SPIR-V 1.6 compute shader (LocalSize 256x1x1) with a per-lane
        // divergent bounds early return (`lid.x >= 100 -> return`) before a Workgroup
        // OpControlBarrier. The body exercises:
        // - Function OpStore (must NOT be predicated)
        // - Workgroup OpStore (MUST be predicated)
        // - OpControlBarrier (MUST be preserved, 0 downgraded)
        // - StorageBuffer OpStore (MUST be predicated)
        // - OpImageWrite (MUST be predicated)
        // - Value-returning OpAtomicIAdd whose result is used in the same block AND
        //   flows into a successor block's OpPhi (testing both SSA dominance via
        //   synthesized OpPhi and rewriting original OpPhi predecessor labels).
        let words: Vec<u32> = vec![
            0x0723_0203, 0x0001_0600, 0, 100, 0,
            // Capabilities & MemoryModel
            (2 << 16) | 17, 1,  // OpCapability Shader
            (2 << 16) | 17, 56, // OpCapability StorageImageWriteWithoutFormat
            (3 << 16) | 14, 0, 1, // OpMemoryModel Logical GLSL450
            // OpEntryPoint GLCompute %1 "main" %10 %11 %12 %13
            (9 << 16) | 15, 5, 1, 0x6E69_616D, 0, 10, 11, 12, 13,
            // OpExecutionMode %1 LocalSize 256 1 1
            (6 << 16) | 16, 1, 17, 256, 1, 1,
            // Decorations
            (4 << 16) | 71, 10, 11, 27, // %10 BuiltIn LocalInvocationId
            (4 << 16) | 71, 25, 6, 4,   // %25 ArrayStride 4
            (5 << 16) | 72, 26, 0, 35, 0, // %26 member 0 Offset 0
            (3 << 16) | 71, 26, 2,      // %26 Block
            (4 << 16) | 71, 12, 34, 0,  // %12 DescriptorSet 0
            (4 << 16) | 71, 12, 33, 0,  // %12 Binding 0
            (4 << 16) | 71, 13, 34, 0,  // %13 DescriptorSet 0
            (4 << 16) | 71, 13, 33, 1,  // %13 Binding 1
            // Types & Constants
            (2 << 16) | 19, 2,             // %2 = OpTypeVoid
            (3 << 16) | 33, 3, 2,          // %3 = OpTypeFunction %2
            (2 << 16) | 20, 4,             // %4 = OpTypeBool
            (4 << 16) | 21, 5, 32, 0,      // %5 = OpTypeInt 32 0 (uint)
            (3 << 16) | 22, 6, 32,         // %6 = OpTypeFloat 32
            (4 << 16) | 23, 7, 5, 3,       // %7 = v3uint
            (4 << 16) | 23, 8, 5, 2,       // %8 = v2uint
            (4 << 16) | 23, 9, 6, 4,       // %9 = v4float
            (4 << 16) | 32, 14, 1, 7,      // %14 = ptr Input v3uint
            (4 << 16) | 32, 15, 1, 5,      // %15 = ptr Input uint
            (4 << 16) | 43, 5, 16, 0,      // %16 = uint 0 (Semantics None)
            (4 << 16) | 43, 5, 17, 1,      // %17 = uint 1 (Scope Device)
            (4 << 16) | 43, 5, 18, 2,      // %18 = uint 2 (Scope Workgroup)
            (4 << 16) | 43, 5, 19, 264,    // %19 = uint 264 (AcquireRelease|WorkgroupMemory)
            (4 << 16) | 43, 5, 20, 256,    // %20 = uint 256
            (4 << 16) | 43, 5, 21, 100,    // %21 = uint 100
            (4 << 16) | 28, 23, 5, 20,     // %23 = uint[256]
            (4 << 16) | 32, 24, 4, 23,     // %24 = ptr Workgroup uint[256]
            (3 << 16) | 29, 25, 5,         // %25 = RuntimeArray uint
            (3 << 16) | 30, 26, 25,        // %26 = struct { RuntimeArray uint }
            (4 << 16) | 32, 27, 12, 26,    // %27 = ptr StorageBuffer %26
            (4 << 16) | 32, 28, 12, 5,     // %28 = ptr StorageBuffer uint
            (4 << 16) | 32, 29, 4, 5,      // %29 = ptr Workgroup uint
            (4 << 16) | 32, 30, 7, 5,      // %30 = ptr Function uint
            (9 << 16) | 25, 31, 6, 1, 0, 0, 0, 2, 0, // %31 = OpTypeImage float 2D 0 0 0 2 Unknown
            (4 << 16) | 32, 32, 0, 31,     // %32 = ptr UniformConstant %31
            (3 << 16) | 46, 9, 33,         // %33 = OpConstantNull v4float
            (3 << 16) | 46, 8, 34,         // %34 = OpConstantNull v2uint
            // Global Variables
            (4 << 16) | 59, 14, 10, 1,     // %10 = LocalInvocationId
            (4 << 16) | 59, 24, 11, 4,     // %11 = Workgroup LDS
            (4 << 16) | 59, 27, 12, 12,    // %12 = StorageBuffer
            (4 << 16) | 59, 32, 13, 0,     // %13 = StorageImage
            // OpFunction %1
            (5 << 16) | 54, 2, 1, 0, 3,
            // Block %50 (entry)
            (2 << 16) | 248, 50,
            (4 << 16) | 59, 30, 51, 7,     // %51 = OpVariable Function uint
            (5 << 16) | 65, 15, 52, 10, 16, // %52 = &gl_LocalInvocationID.x
            (4 << 16) | 61, 5, 53, 52,     // %53 = lid_x
            (5 << 16) | 174, 4, 54, 53, 21, // %54 = (lid_x >= 100) [DIVERGENT]
            (3 << 16) | 247, 58, 0,        // OpSelectionMerge %58 None
            (4 << 16) | 250, 54, 58, 55,   // if (%54) return(%58) else body(%55)
            // Block %55 (body)
            (2 << 16) | 248, 55,
            (3 << 16) | 62, 51, 53,        // Function OpStore (NOT predicated)
            (5 << 16) | 65, 29, 60, 11, 53, // %60 = &lds[lid_x]
            (3 << 16) | 62, 60, 53,        // Workgroup OpStore (predicated)
            (4 << 16) | 224, 18, 18, 19,   // OpControlBarrier Workgroup (PRESERVED)
            (6 << 16) | 65, 28, 61, 12, 16, 53, // %61 = &ssbo[lid_x]
            (3 << 16) | 62, 61, 53,        // StorageBuffer OpStore (predicated)
            (4 << 16) | 61, 31, 62, 13,    // %62 = OpLoad image
            (4 << 16) | 99, 62, 34, 33,    // OpImageWrite (predicated)
            (7 << 16) | 234, 5, 63, 61, 17, 16, 17, // %63 = OpAtomicIAdd (predicated + OpPhi)
            (5 << 16) | 128, 5, 64, 63, 17, // %64 = %63 + 1 (uses atomic result)
            (3 << 16) | 247, 57, 0,        // OpSelectionMerge %57 None
            (4 << 16) | 250, 54, 56, 57,   // branch so %57 has an OpPhi referencing %55
            // Block %56
            (2 << 16) | 248, 56,
            (2 << 16) | 249, 57,
            // Block %57 (merge with OpPhi from %55 and %56)
            (2 << 16) | 248, 57,
            (7 << 16) | 245, 5, 65, 64, 55, 16, 56, // %65 = OpPhi(%64 from %55, %16 from %56)
            (3 << 16) | 62, 51, 65,        // Function OpStore (NOT predicated)
            (2 << 16) | 249, 58,
            // Block %58 (pure early-return merge)
            (2 << 16) | 248, 58,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ];

        #[cfg(unix)]
        run_spirv_val(&words, "synthetic divergent early-return input");

        let (out, downgraded) = sanitize_divergent_barriers(&words);
        assert_eq!(downgraded, 0, "OpControlBarrier must be preserved, not downgraded");
        assert_eq!(count_opcode(&out, 224), 1, "OpControlBarrier must remain intact");
        assert_eq!(count_opcode(&out, 225), 0, "no OpMemoryBarrier should be emitted");
        // Expect 4 new guarded OpSelectionMerge splits inside block %55 (LDS store, SSBO store,
        // OpImageWrite, OpAtomicIAdd) on top of the original 2 OpSelectionMerge instructions.
        assert_eq!(count_opcode(&out, 247), 6);
        // Original OpPhi %65 in block %57 must NO LONGER reference %55 as predecessor.
        assert!(
            !out.windows(7).any(|w| w == [(7 << 16) | 245, 5, 65, 64, 55, 16, 56]),
            "OpPhi %65 must have predecessor %55 updated to post-split exit label"
        );
        // Synthesized OpPhi for %63 (OpAtomicIAdd result) must exist.
        assert!(
            out.windows(3).any(|w| w == [(7 << 16) | 245, 5, 63]),
            "OpAtomicIAdd result %63 must be merged via OpPhi"
        );

        #[cfg(unix)]
        run_spirv_val(&out, "synthetic divergent early-return sanitized");

        // Second pass must be strictly idempotent.
        let (out2, downgraded2) = sanitize_divergent_barriers(&out);
        assert_eq!(downgraded2, 0);
        assert_eq!(out2, out, "sanitize_divergent_barriers must be idempotent");
    }

    #[test]
    fn sanitize_predicates_psb_convert_and_load_in_early_return_body() {
        // Multi-warp (LocalSize 256) shader with divergent early return before barrier whose
        // body computes a PhysicalStorageBuffer pointer via OpConvertUToPtr (pure) and loads
        // a u32 Aligned 4 from PSB. The early return MUST be neutralized so all warps converge
        // at OpControlBarrier (downgraded == 0), while the PSB OpLoad is predicated inside
        // `if (active)` with OpPhi(fresh, null) so OOB lanes never dereference the BDA pointer.
        let words: Vec<u32> = vec![
            0x0723_0203, 0x0001_0600, 0, 100, 0,
            (2 << 16) | 17, 1,    // OpCapability Shader
            (2 << 16) | 17, 5347, // OpCapability PhysicalStorageBufferAddresses
            (2 << 16) | 17, 11,   // OpCapability Int64
            (3 << 16) | 14, 5348, 1, // OpMemoryModel PhysicalStorageBuffer64 GLSL450
            (6 << 16) | 15, 5, 1, 0x6E69_616D, 0, 10, // OpEntryPoint GLCompute %1 "main" %10
            (6 << 16) | 16, 1, 17, 256, 1, 1, // LocalSize 256 1 1
            (4 << 16) | 71, 10, 11, 27, // %10 BuiltIn LocalInvocationId
            (2 << 16) | 19, 2,          // %2 = void
            (3 << 16) | 33, 3, 2,       // %3 = fn() -> void
            (2 << 16) | 20, 4,          // %4 = bool
            (4 << 16) | 21, 5, 32, 0,   // %5 = u32
            (4 << 16) | 21, 6, 64, 0,   // %6 = u64
            (4 << 16) | 23, 7, 5, 3,    // %7 = v3uint
            (4 << 16) | 32, 14, 1, 7,   // %14 = ptr Input v3uint
            (4 << 16) | 32, 15, 1, 5,   // %15 = ptr Input u32
            (4 << 16) | 32, 16, 5349, 5, // %16 = ptr PhysicalStorageBuffer u32
            (4 << 16) | 43, 5, 20, 0,   // %20 = u32 0
            (4 << 16) | 43, 5, 21, 2,   // %21 = u32 2
            (4 << 16) | 43, 5, 22, 264, // %22 = u32 264
            (4 << 16) | 43, 5, 23, 100, // %23 = u32 100
            (5 << 16) | 43, 6, 24, 0x1000, 0, // %24 = u64 0x1000
            (4 << 16) | 59, 14, 10, 1,  // %10 = LocalInvocationId
            (5 << 16) | 54, 2, 1, 0, 3, // OpFunction
            (2 << 16) | 248, 50,
            (5 << 16) | 65, 15, 51, 10, 20,
            (4 << 16) | 61, 5, 52, 51,
            (5 << 16) | 174, 4, 53, 52, 23, // %53 = (lid.x >= 100)
            (3 << 16) | 247, 56, 0,
            (4 << 16) | 250, 53, 56, 55,
            (2 << 16) | 248, 55,
            (4 << 16) | 120, 16, 57, 24, // %57 = OpConvertUToPtr PSB %24
            (6 << 16) | 61, 5, 58, 57, 2, 4, // OpLoad Aligned 4 from PSB
            (4 << 16) | 224, 21, 21, 22, // OpControlBarrier -> MUST be preserved!
            (2 << 16) | 249, 56,
            (2 << 16) | 248, 56,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ];

        #[cfg(unix)]
        run_spirv_val(&words, "synthetic PSB early-return input");

        let (out, downgraded) = sanitize_divergent_barriers(&words);
        assert_eq!(downgraded, 0, "PSB OpLoad must be predicated so OpControlBarrier is preserved");
        assert_eq!(count_opcode(&out, 224), 1);
        assert_eq!(count_opcode(&out, 225), 0);
        // Entry branch must be neutralized (no longer branches on %53 to %56/%55).
        assert!(!out.windows(4).any(|w| w == [(4 << 16) | 250, 53, 56, 55]));
        // PSB OpLoad %58 must be merged via OpPhi and preserve `Aligned 4`.
        assert!(out.windows(3).any(|w| w == [(7 << 16) | 245, 5, 58]));
        assert!(out.windows(3).any(|w| w == [57, 2, 4]));
        // 1 original OpSelectionMerge + 1 guarded split for the PSB OpLoad.
        assert_eq!(count_opcode(&out, 247), 2);

        #[cfg(unix)]
        run_spirv_val(&out, "synthetic PSB early-return sanitized");

        let (out2, downgraded2) = sanitize_divergent_barriers(&out);
        assert_eq!(downgraded2, 0);
        assert_eq!(out2, out, "PSB load predication must be idempotent");
    }

    #[test]
    fn sanitize_predicates_psb_bitcast_access_chain_load_and_preserves_reduction_barriers() {
        // Complete valid SPIR-V 1.6 compute shader matching the facial-reduction shader shape:
        // - LocalSize 4 64 1 (256 threads / 8 warps), Workgroup [512 x u32] shared memory
        // - Per-thread bounds early-return (`lid.y >= 48 -> return`)
        // - PushConstant BDA (v2uint) -> OpBitcast to PSB RuntimeArray struct ->
        //   OpInBoundsAccessChain -> TWO OpLoad %float Aligned 4 in the same block
        // - Inner OpSelectionMerge whose merge block has an OpPhi referencing the split block
        // - Workgroup OpStore/OpLoad + 2 OpControlBarriers (Workgroup)
        let words: Vec<u32> = vec![
            0x0723_0203, 0x0001_0600, 0, 120, 0,
            (2 << 16) | 17, 1,    // OpCapability Shader
            (2 << 16) | 17, 5347, // OpCapability PhysicalStorageBufferAddresses
            (3 << 16) | 14, 5348, 1, // OpMemoryModel PhysicalStorageBuffer64 GLSL450
            (8 << 16) | 15, 5, 1, 0x6E69_616D, 0, 10, 11, 12, // EntryPoint main %10 %11 %12
            (6 << 16) | 16, 1, 17, 4, 64, 1, // LocalSize 4 64 1
            // Decorations
            (4 << 16) | 71, 10, 11, 27,   // %10 BuiltIn LocalInvocationId
            (3 << 16) | 71, 20, 2,        // %20 Block (PushConstant struct)
            (5 << 16) | 72, 20, 0, 35, 0, // %20 member 0 Offset 0
            (4 << 16) | 71, 22, 6, 4,     // %22 ArrayStride 4 (RuntimeArray float)
            (3 << 16) | 71, 23, 2,        // %23 Block (PSB float array struct)
            (5 << 16) | 72, 23, 0, 35, 0, // %23 member 0 Offset 0
            // Types
            (2 << 16) | 19, 2,              // %2 = void
            (3 << 16) | 33, 3, 2,           // %3 = fn() -> void
            (2 << 16) | 20, 4,              // %4 = bool
            (4 << 16) | 21, 5, 32, 0,       // %5 = u32
            (3 << 16) | 22, 6, 32,          // %6 = f32
            (4 << 16) | 23, 7, 5, 3,        // %7 = v3uint
            (4 << 16) | 23, 8, 5, 2,        // %8 = v2uint
            (4 << 16) | 32, 14, 1, 7,       // %14 = ptr Input v3uint
            (4 << 16) | 32, 15, 1, 5,       // %15 = ptr Input u32
            (4 << 16) | 43, 5, 30, 0,       // %30 = u32 0
            (4 << 16) | 43, 5, 31, 1,       // %31 = u32 1
            (4 << 16) | 43, 5, 32, 2,       // %32 = u32 2 (Scope Workgroup)
            (4 << 16) | 43, 5, 33, 264,     // %33 = u32 264 (AcquireRelease|WorkgroupMemory)
            (4 << 16) | 43, 5, 34, 512,     // %34 = u32 512
            (4 << 16) | 43, 5, 35, 48,      // %35 = u32 48
            (4 << 16) | 43, 6, 36, 0,       // %36 = f32 0.0
            (4 << 16) | 28, 16, 5, 34,      // %16 = u32[512]
            (4 << 16) | 32, 17, 4, 16,      // %17 = ptr Workgroup u32[512]
            (4 << 16) | 32, 18, 4, 5,       // %18 = ptr Workgroup u32
            (3 << 16) | 30, 20, 8,          // %20 = struct { v2uint } (PushConstant)
            (4 << 16) | 32, 21, 9, 20,      // %21 = ptr PushConstant %20
            (4 << 16) | 32, 19, 9, 8,       // %19 = ptr PushConstant v2uint
            (3 << 16) | 29, 22, 6,          // %22 = RuntimeArray f32
            (3 << 16) | 30, 23, 22,         // %23 = struct { RuntimeArray f32 }
            (4 << 16) | 32, 24, 5349, 23,   // %24 = ptr PhysicalStorageBuffer %23
            (4 << 16) | 32, 25, 5349, 6,    // %25 = ptr PhysicalStorageBuffer f32
            // Global variables
            (4 << 16) | 59, 14, 10, 1,      // %10 = LocalInvocationId
            (4 << 16) | 59, 17, 11, 4,      // %11 = Workgroup LDS [512 x u32]
            (4 << 16) | 59, 21, 12, 9,      // %12 = PushConstant BDA
            // OpFunction %1
            (5 << 16) | 54, 2, 1, 0, 3,
            // Block %50 (entry): early-return if lid.y >= 48
            (2 << 16) | 248, 50,
            (5 << 16) | 65, 15, 51, 10, 31, // &lid.y
            (4 << 16) | 61, 5, 52, 51,      // %52 = lid.y
            (5 << 16) | 174, 4, 53, 52, 35, // %53 = (lid.y >= 48) [DIVERGENT]
            (5 << 16) | 65, 19, 54, 12, 30, // &push_const.bda
            (4 << 16) | 61, 8, 55, 54,      // %55 = v2uint BDA
            (3 << 16) | 247, 70, 0,         // OpSelectionMerge %70 None
            (4 << 16) | 250, 53, 70, 56,    // if (%53) return(%70) else body(%56)
            // Block %56 (body): 2 PSB OpLoads in the same block + inner selection + OpPhi
            (2 << 16) | 248, 56,
            (4 << 16) | 124, 24, 57, 55,    // %57 = OpBitcast PSB %55
            (6 << 16) | 66, 25, 58, 57, 30, 30, // %58 = OpInBoundsAccessChain %57 0 0
            (6 << 16) | 61, 6, 59, 58, 2, 4, // %59 = OpLoad %f32 %58 Aligned 4 (PSB load #1)
            (6 << 16) | 66, 25, 60, 57, 30, 31, // %60 = OpInBoundsAccessChain %57 0 1
            (6 << 16) | 61, 6, 61, 60, 2, 4, // %61 = OpLoad %f32 %60 Aligned 4 (PSB load #2)
            (5 << 16) | 129, 6, 62, 59, 61,  // %62 = OpFAdd %59 %61
            (5 << 16) | 184, 4, 63, 62, 36,  // %63 = OpFOrdGreaterThan %62 0.0
            (3 << 16) | 247, 65, 0,          // inner OpSelectionMerge %65 None
            (4 << 16) | 250, 63, 64, 65,     // if (%63) %64 else %65
            // Block %64
            (2 << 16) | 248, 64,
            (5 << 16) | 129, 6, 66, 62, 59,  // %66 = %62 + %59
            (2 << 16) | 249, 65,
            // Block %65 (inner merge with OpPhi referencing %56 and %64, then LDS + 2 barriers)
            (2 << 16) | 248, 65,
            (7 << 16) | 245, 6, 67, 62, 56, 66, 64, // %67 = OpPhi(%62 from %56, %66 from %64)
            (4 << 16) | 124, 5, 68, 67,      // %68 = OpBitcast %u32 %67
            (5 << 16) | 65, 18, 69, 11, 52,  // %69 = &lds[lid.y]
            (3 << 16) | 62, 69, 68,          // Workgroup OpStore (predicated)
            (4 << 16) | 224, 32, 32, 33,     // OpControlBarrier #1 (PRESERVED)
            (4 << 16) | 61, 5, 71, 69,       // Workgroup OpLoad
            (3 << 16) | 62, 69, 71,          // Workgroup OpStore (predicated)
            (4 << 16) | 224, 32, 32, 33,     // OpControlBarrier #2 (PRESERVED)
            (2 << 16) | 249, 70,
            // Block %70 (early-return merge)
            (2 << 16) | 248, 70,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ];

        #[cfg(unix)]
        run_spirv_val(&words, "LocalSize 4x64x1 PSB reduction input");

        let (out, downgraded) = sanitize_divergent_barriers(&words);
        assert_eq!(downgraded, 0, "both reduction barriers must be preserved");
        assert_eq!(count_opcode(&out, 224), 2, "expected 2 OpControlBarriers");
        assert_eq!(count_opcode(&out, 225), 0, "expected 0 OpMemoryBarriers");
        // Both PSB OpLoads (%59, %61) must be predicated with OpPhi and retain Aligned 4.
        assert!(out.windows(3).any(|w| w == [(7 << 16) | 245, 6, 59]));
        assert!(out.windows(3).any(|w| w == [(7 << 16) | 245, 6, 61]));
        assert!(out.windows(3).any(|w| w == [58, 2, 4]));
        assert!(out.windows(3).any(|w| w == [60, 2, 4]));
        // Inner merge OpPhi %67 must have predecessor %56 updated to post-split exit label.
        assert!(
            !out.windows(7).any(|w| w == [(7 << 16) | 245, 6, 67, 62, 56, 66, 64]),
            "OpPhi %67 must update predecessor %56 after splitting block %56"
        );
        // 2 original selections + 2 PSB loads + 2 Workgroup stores = 6 OpSelectionMerge.
        assert_eq!(count_opcode(&out, 247), 6);

        #[cfg(unix)]
        run_spirv_val(&out, "LocalSize 4x64x1 PSB reduction sanitized");

        let (out2, downgraded2) = sanitize_divergent_barriers(&out);
        assert_eq!(downgraded2, 0);
        assert_eq!(out2, out, "LocalSize 4x64x1 PSB reduction sanitize must be idempotent");
    }

    #[test]
    fn sanitize_disqualifies_psb_load_returning_pointer_or_non_null_struct_or_impure_helper() {
        // Case A: PSB OpLoad returning a PhysicalStorageBuffer pointer type.
        // OpConstantNull is illegal for PhysicalStorageBuffer pointers in Vulkan 1.3, so the
        // sanitizer MUST disqualify cleanly and fall back to downgrading OpControlBarrier.
        let ptr_load_words: Vec<u32> = vec![
            0x0723_0203, 0x0001_0600, 0, 100, 0,
            (2 << 16) | 17, 1,    // OpCapability Shader
            (2 << 16) | 17, 5347, // OpCapability PhysicalStorageBufferAddresses
            (2 << 16) | 17, 11,   // OpCapability Int64
            (3 << 16) | 14, 5348, 1, // OpMemoryModel PhysicalStorageBuffer64 GLSL450
            (6 << 16) | 15, 5, 1, 0x6E69_616D, 0, 10,
            (6 << 16) | 16, 1, 17, 256, 1, 1,
            (4 << 16) | 71, 10, 11, 27,
            (2 << 16) | 19, 2,
            (3 << 16) | 33, 3, 2,
            (2 << 16) | 20, 4,
            (4 << 16) | 21, 5, 32, 0,
            (4 << 16) | 21, 6, 64, 0,
            (4 << 16) | 23, 7, 5, 3,
            (4 << 16) | 32, 14, 1, 7,
            (4 << 16) | 32, 15, 1, 5,
            (4 << 16) | 32, 16, 5349, 5,  // %16 = ptr PSB u32
            (4 << 16) | 32, 17, 5349, 16, // %17 = ptr PSB (ptr PSB u32)
            (4 << 16) | 43, 5, 20, 0,
            (4 << 16) | 43, 5, 21, 2,
            (4 << 16) | 43, 5, 22, 264,
            (4 << 16) | 43, 5, 23, 100,
            (5 << 16) | 43, 6, 24, 0x1000, 0,
            (4 << 16) | 59, 14, 10, 1,
            (5 << 16) | 54, 2, 1, 0, 3,
            (2 << 16) | 248, 50,
            (5 << 16) | 65, 15, 51, 10, 20,
            (4 << 16) | 61, 5, 52, 51,
            (5 << 16) | 174, 4, 53, 52, 23,
            (3 << 16) | 247, 56, 0,
            (4 << 16) | 250, 53, 56, 55,
            (2 << 16) | 248, 55,
            (4 << 16) | 120, 17, 57, 24,     // %57 = OpConvertUToPtr (ptr PSB (ptr PSB u32))
            (6 << 16) | 61, 16, 58, 57, 2, 8, // %58 = OpLoad (ptr PSB u32) Aligned 8 -> DISQUALIFY
            (4 << 16) | 224, 21, 21, 22,
            (2 << 16) | 249, 56,
            (2 << 16) | 248, 56,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ];

        #[cfg(unix)]
        run_spirv_val(&ptr_load_words, "PSB pointer-returning load input");

        let (out_ptr, dg_ptr) = sanitize_divergent_barriers(&ptr_load_words);
        assert_eq!(dg_ptr, 1, "PSB load returning pointer must disqualify cleanly");
        assert_eq!(count_opcode(&out_ptr, 224), 0);
        assert_eq!(count_opcode(&out_ptr, 225), 1);
        assert!(out_ptr.windows(4).any(|w| w == [(4 << 16) | 250, 53, 56, 55]));
        #[cfg(unix)]
        run_spirv_val(&out_ptr, "PSB pointer-returning load sanitized");

        // Case B: PSB OpLoad returning a struct that contains a PSB pointer member.
        // OpConstantNull on such a struct is also illegal in Vulkan 1.3 -> MUST disqualify.
        let struct_ptr_load_words: Vec<u32> = vec![
            0x0723_0203, 0x0001_0600, 0, 100, 0,
            (2 << 16) | 17, 1,
            (2 << 16) | 17, 5347,
            (2 << 16) | 17, 11,
            (3 << 16) | 14, 5348, 1,
            (6 << 16) | 15, 5, 1, 0x6E69_616D, 0, 10,
            (6 << 16) | 16, 1, 17, 256, 1, 1,
            (4 << 16) | 71, 10, 11, 27,
            (3 << 16) | 71, 18, 2,        // %18 Block
            (5 << 16) | 72, 18, 0, 35, 0, // %18 member 0 Offset 0
            (2 << 16) | 19, 2,
            (3 << 16) | 33, 3, 2,
            (2 << 16) | 20, 4,
            (4 << 16) | 21, 5, 32, 0,
            (4 << 16) | 21, 6, 64, 0,
            (4 << 16) | 23, 7, 5, 3,
            (4 << 16) | 32, 14, 1, 7,
            (4 << 16) | 32, 15, 1, 5,
            (4 << 16) | 32, 16, 5349, 5,  // %16 = ptr PSB u32
            (3 << 16) | 30, 18, 16,       // %18 = struct { ptr PSB u32 }
            (4 << 16) | 32, 19, 5349, 18, // %19 = ptr PSB %18
            (4 << 16) | 43, 5, 20, 0,
            (4 << 16) | 43, 5, 21, 2,
            (4 << 16) | 43, 5, 22, 264,
            (4 << 16) | 43, 5, 23, 100,
            (5 << 16) | 43, 6, 24, 0x1000, 0,
            (4 << 16) | 59, 14, 10, 1,
            (5 << 16) | 54, 2, 1, 0, 3,
            (2 << 16) | 248, 50,
            (5 << 16) | 65, 15, 51, 10, 20,
            (4 << 16) | 61, 5, 52, 51,
            (5 << 16) | 174, 4, 53, 52, 23,
            (3 << 16) | 247, 56, 0,
            (4 << 16) | 250, 53, 56, 55,
            (2 << 16) | 248, 55,
            (4 << 16) | 120, 19, 57, 24,      // %57 = OpConvertUToPtr (ptr PSB %18)
            (6 << 16) | 61, 18, 58, 57, 2, 8, // %58 = OpLoad %18 Aligned 8 -> DISQUALIFY
            (4 << 16) | 224, 21, 21, 22,
            (2 << 16) | 249, 56,
            (2 << 16) | 248, 56,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ];

        #[cfg(unix)]
        run_spirv_val(&struct_ptr_load_words, "PSB struct-with-ptr load input");

        let (out_st, dg_st) = sanitize_divergent_barriers(&struct_ptr_load_words);
        assert_eq!(dg_st, 1, "PSB load returning struct-with-ptr must disqualify cleanly");
        assert_eq!(count_opcode(&out_st, 224), 0);
        assert_eq!(count_opcode(&out_st, 225), 1);
        #[cfg(unix)]
        run_spirv_val(&out_st, "PSB struct-with-ptr load sanitized");

        // Case C: Helper function containing PSB ops must remain marked `fn_impure` and
        // disqualify early-return neutralization.
        let helper_psb_words: Vec<u32> = vec![
            0x0723_0203, 0x0001_0600, 0, 100, 0,
            (2 << 16) | 17, 1,
            (2 << 16) | 17, 5347,
            (2 << 16) | 17, 11,
            (3 << 16) | 14, 5348, 1,
            (6 << 16) | 15, 5, 1, 0x6E69_616D, 0, 10,
            (6 << 16) | 16, 1, 17, 256, 1, 1,
            (4 << 16) | 71, 10, 11, 27,
            (2 << 16) | 19, 2,
            (3 << 16) | 33, 3, 2,
            (2 << 16) | 20, 4,
            (4 << 16) | 21, 5, 32, 0,
            (4 << 16) | 21, 6, 64, 0,
            (4 << 16) | 23, 7, 5, 3,
            (4 << 16) | 33, 8, 5, 6,      // %8 = fn(u64) -> u32
            (4 << 16) | 32, 14, 1, 7,
            (4 << 16) | 32, 15, 1, 5,
            (4 << 16) | 32, 16, 5349, 5,
            (4 << 16) | 43, 5, 20, 0,
            (4 << 16) | 43, 5, 21, 2,
            (4 << 16) | 43, 5, 22, 264,
            (4 << 16) | 43, 5, 23, 100,
            (5 << 16) | 43, 6, 24, 0x1000, 0,
            (4 << 16) | 59, 14, 10, 1,
            // Helper function %30 doing PSB load
            (5 << 16) | 54, 5, 30, 0, 8,
            (3 << 16) | 55, 6, 31,          // %31 = param u64
            (2 << 16) | 248, 32,
            (4 << 16) | 120, 16, 33, 31,    // %33 = OpConvertUToPtr PSB
            (6 << 16) | 61, 5, 34, 33, 2, 4, // %34 = OpLoad u32 Aligned 4
            (2 << 16) | 254, 34,            // OpReturnValue %34
            (1 << 16) | 56,
            // Entry main %1
            (5 << 16) | 54, 2, 1, 0, 3,
            (2 << 16) | 248, 50,
            (5 << 16) | 65, 15, 51, 10, 20,
            (4 << 16) | 61, 5, 52, 51,
            (5 << 16) | 174, 4, 53, 52, 23,
            (3 << 16) | 247, 56, 0,
            (4 << 16) | 250, 53, 56, 55,
            (2 << 16) | 248, 55,
            (5 << 16) | 57, 5, 58, 30, 24,  // OpFunctionCall %30(%24) -> IMPURE!
            (4 << 16) | 224, 21, 21, 22,
            (2 << 16) | 249, 56,
            (2 << 16) | 248, 56,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ];

        #[cfg(unix)]
        run_spirv_val(&helper_psb_words, "PSB helper-function call input");

        let (out_hlp, dg_hlp) = sanitize_divergent_barriers(&helper_psb_words);
        assert_eq!(dg_hlp, 1, "call to helper with PSB ops must remain impure and disqualify");
        assert_eq!(count_opcode(&out_hlp, 224), 0);
        assert_eq!(count_opcode(&out_hlp, 225), 1);
        #[cfg(unix)]
        run_spirv_val(&out_hlp, "PSB helper-function call sanitized");
    }

    #[test]
    fn sanitize_predicates_psb_copy_memory_and_taints_uniform_psb_load_guarding_barrier() {
        // Case A: OpCopyMemory from PSB source into a Function variable must be predicated
        // inside `if (active)` so inactive lanes never dereference the PSB source pointer.
        let copy_mem_words: Vec<u32> = vec![
            0x0723_0203, 0x0001_0600, 0, 100, 0,
            (2 << 16) | 17, 1,
            (2 << 16) | 17, 5347,
            (2 << 16) | 17, 11,
            (3 << 16) | 14, 5348, 1,
            (6 << 16) | 15, 5, 1, 0x6E69_616D, 0, 10,
            (6 << 16) | 16, 1, 17, 256, 1, 1,
            (4 << 16) | 71, 10, 11, 27,
            (2 << 16) | 19, 2,
            (3 << 16) | 33, 3, 2,
            (2 << 16) | 20, 4,
            (4 << 16) | 21, 5, 32, 0,
            (4 << 16) | 21, 6, 64, 0,
            (4 << 16) | 23, 7, 5, 3,
            (4 << 16) | 32, 14, 1, 7,
            (4 << 16) | 32, 15, 1, 5,
            (4 << 16) | 32, 16, 5349, 5, // ptr PSB u32
            (4 << 16) | 32, 17, 7, 5,    // ptr Function u32
            (4 << 16) | 43, 5, 20, 0,
            (4 << 16) | 43, 5, 21, 2,
            (4 << 16) | 43, 5, 22, 264,
            (4 << 16) | 43, 5, 23, 100,
            (5 << 16) | 43, 6, 24, 0x1000, 0,
            (4 << 16) | 59, 14, 10, 1,
            (5 << 16) | 54, 2, 1, 0, 3,
            (2 << 16) | 248, 50,
            (4 << 16) | 59, 17, 49, 7,     // %49 = OpVariable Function u32
            (5 << 16) | 65, 15, 51, 10, 20,
            (4 << 16) | 61, 5, 52, 51,
            (5 << 16) | 174, 4, 53, 52, 23,
            (3 << 16) | 247, 56, 0,
            (4 << 16) | 250, 53, 56, 55,
            (2 << 16) | 248, 55,
            (4 << 16) | 120, 16, 57, 24,        // %57 = OpConvertUToPtr PSB
            (5 << 16) | 63, 49, 57, 2, 4,       // OpCopyMemory %49(Func) %57(PSB) Aligned 4
            (4 << 16) | 224, 21, 21, 22,        // OpControlBarrier (PRESERVED)
            (2 << 16) | 249, 56,
            (2 << 16) | 248, 56,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ];

        #[cfg(unix)]
        run_spirv_val(&copy_mem_words, "PSB OpCopyMemory to Function var input");

        let (out_cm, dg_cm) = sanitize_divergent_barriers(&copy_mem_words);
        assert_eq!(dg_cm, 0);
        assert_eq!(count_opcode(&out_cm, 224), 1);
        assert_eq!(count_opcode(&out_cm, 225), 0);
        // 1 original OpSelectionMerge + 1 guarded split around OpCopyMemory.
        assert_eq!(count_opcode(&out_cm, 247), 2);
        #[cfg(unix)]
        run_spirv_val(&out_cm, "PSB OpCopyMemory to Function var sanitized");
        let (out_cm2, dg_cm2) = sanitize_divergent_barriers(&out_cm);
        assert_eq!(dg_cm2, 0);
        assert_eq!(out_cm2, out_cm);

        // Case B: A uniform PSB OpLoad inside a neutralized divergent early-return becomes
        // divergent after OpPhi(fresh, null) predication. If its result gates an inner branch
        // containing an OpControlBarrier, the sanitizer MUST taint it as divergent and
        // downgrade that inner barrier on Pass 1 (preventing GPU deadlock) and stay idempotent.
        let uniform_psb_branch_words: Vec<u32> = vec![
            0x0723_0203, 0x0001_0600, 0, 100, 0,
            (2 << 16) | 17, 1,
            (2 << 16) | 17, 5347,
            (2 << 16) | 17, 11,
            (3 << 16) | 14, 5348, 1,
            (6 << 16) | 15, 5, 1, 0x6E69_616D, 0, 10,
            (6 << 16) | 16, 1, 17, 256, 1, 1,
            (4 << 16) | 71, 10, 11, 27,
            (2 << 16) | 19, 2,
            (3 << 16) | 33, 3, 2,
            (2 << 16) | 20, 4,
            (4 << 16) | 21, 5, 32, 0,
            (4 << 16) | 21, 6, 64, 0,
            (4 << 16) | 23, 7, 5, 3,
            (4 << 16) | 32, 14, 1, 7,
            (4 << 16) | 32, 15, 1, 5,
            (4 << 16) | 32, 16, 5349, 5,
            (4 << 16) | 43, 5, 20, 0,
            (4 << 16) | 43, 5, 21, 2,
            (4 << 16) | 43, 5, 22, 264,
            (4 << 16) | 43, 5, 23, 100,
            (5 << 16) | 43, 6, 24, 0x1000, 0,
            (4 << 16) | 59, 14, 10, 1,
            (5 << 16) | 54, 2, 1, 0, 3,
            (2 << 16) | 248, 50,
            (5 << 16) | 65, 15, 51, 10, 20,
            (4 << 16) | 61, 5, 52, 51,
            (5 << 16) | 174, 4, 53, 52, 23, // %53 = (lid.x >= 100) [DIVERGENT]
            (3 << 16) | 247, 62, 0,
            (4 << 16) | 250, 53, 62, 55,
            (2 << 16) | 248, 55,
            (4 << 16) | 120, 16, 57, 24,      // uniform PSB ptr
            (6 << 16) | 61, 5, 58, 57, 2, 4,  // predicated PSB OpLoad -> becomes DIVERGENT!
            (5 << 16) | 171, 4, 59, 58, 20,   // %59 = (%58 != 0)
            (3 << 16) | 247, 61, 0,
            (4 << 16) | 250, 59, 60, 61,      // inner branch controlled by predicated PSB load
            (2 << 16) | 248, 60,
            (4 << 16) | 224, 21, 21, 22,      // inner barrier -> MUST downgrade (not deadlock)!
            (2 << 16) | 249, 61,
            (2 << 16) | 248, 61,
            (4 << 16) | 224, 21, 21, 22,      // post-merge barrier -> PRESERVED (makes %61 non-return-chain)
            (2 << 16) | 249, 62,
            (2 << 16) | 248, 62,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ];

        #[cfg(unix)]
        run_spirv_val(&uniform_psb_branch_words, "predicated uniform PSB load barrier input");

        let (out_ub, dg_ub) = sanitize_divergent_barriers(&uniform_psb_branch_words);
        assert_eq!(dg_ub, 1, "inner barrier gated by predicated PSB load must be downgraded");
        assert_eq!(count_opcode(&out_ub, 224), 1, "post-merge barrier must remain preserved");
        assert_eq!(count_opcode(&out_ub, 225), 1, "inner barrier must downgrade to OpMemoryBarrier");
        #[cfg(unix)]
        run_spirv_val(&out_ub, "predicated uniform PSB load barrier sanitized");
        let (out_ub2, dg_ub2) = sanitize_divergent_barriers(&out_ub);
        assert_eq!(dg_ub2, 0);
        assert_eq!(out_ub2, out_ub, "predicated uniform PSB load sanitize must be idempotent");
    }

    #[test]
    fn sanitize_preserves_all_6_barriers_in_real_d16_psb_facial_shaders() {
        let cache_dir = std::path::Path::new(
            "/mnt/nvme2/home/cdmonio/projects/games/GTA.6.Recomp-InsaneRamZes/Launcher/rtx-profile/broadside-rt/vk-spv-cache",
        );
        if !cache_dir.exists() {
            return;
        }
        // Live d16-lowered facial reduction shaders (7de0f9db96ddd295 & 3d65925d7cd4a39a)
        // captured with the old blanket PSB disqualification (`cb=0, mb=6`). Restoring their
        // 6 OpMemoryBarriers back to OpControlBarriers yields the exact pre-sanitizer SPIR-V.
        let targets = [
            (
                "7de0f9db96ddd295 (d16 PSB)",
                "1e7f607a7f117b65b242f5815f82e8774316d560019a684167e14b8284a46aad.spv",
                6usize,
            ),
            (
                "3d65925d7cd4a39a (d16 PSB)",
                "00da5696502c51c1a28b80c2d91fa21a66edf3a219fd8b67c5b1bfcbcabaf1f3.spv",
                6usize,
            ),
            (
                "0aa7934094794dbf (CS_FormulaOperation)",
                "fde514fe06ee9cd33acdf49a4d995cd73fce1615df144a13c26327e8c813d459.spv",
                1usize,
            ),
        ];
        for (label, filename, expected_barriers) in targets {
            let path = cache_dir.join(filename);
            if !path.exists() {
                continue;
            }
            let bytes = std::fs::read(&path).expect("read cached d16 spv");
            assert_eq!(bytes.len() % 4, 0);
            let cached_words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            // Reconstruct pre-sanitizer SPIR-V: OpMemoryBarrier(scope, sem) ->
            // OpControlBarrier(scope, scope, sem).
            let mut raw_words: Vec<u32> = Vec::with_capacity(cached_words.len() + expected_barriers);
            raw_words.extend_from_slice(&cached_words[..5]);
            let mut i = 5usize;
            while i < cached_words.len() {
                let w0 = cached_words[i];
                let op = w0 & 0xFFFF;
                let wc = (w0 >> 16) as usize;
                assert!(wc > 0 && i + wc <= cached_words.len());
                if op == 225 && wc == 3 {
                    raw_words.push((4 << 16) | 224);
                    raw_words.push(cached_words[i + 1]);
                    raw_words.push(cached_words[i + 1]);
                    raw_words.push(cached_words[i + 2]);
                } else {
                    raw_words.extend_from_slice(&cached_words[i..i + wc]);
                }
                i += wc;
            }
            assert_eq!(count_opcode(&raw_words, 224), expected_barriers, "{label} raw cb");
            assert_eq!(count_opcode(&raw_words, 225), 0, "{label} raw mb");

            #[cfg(unix)]
            run_spirv_val(&raw_words, &format!("{label} pre-sanitizer"));

            let (out, downgraded) = sanitize_divergent_barriers(&raw_words);
            assert_eq!(downgraded, 0, "{label} must downgrade 0 barriers");
            assert_eq!(count_opcode(&out, 224), expected_barriers, "{label} sanitized cb");
            assert_eq!(count_opcode(&out, 225), 0, "{label} sanitized mb");

            #[cfg(unix)]
            run_spirv_val(&out, &format!("{label} sanitized"));

            let (out2, downgraded2) = sanitize_divergent_barriers(&out);
            assert_eq!(downgraded2, 0, "{label} pass 2 downgrade");
            assert_eq!(out2, out, "{label} must be idempotent");
        }
    }

    #[test]
    fn sanitize_preserves_all_barriers_and_validates_real_gta6_compute_shaders() {
        let cache_dir = std::path::Path::new(
            "/mnt/nvme2/home/cdmonio/projects/games/GTA.6.Recomp-InsaneRamZes/Launcher/rtx-profile/broadside-rt/vk-spv-cache",
        );
        if !cache_dir.exists() {
            return;
        }
        let targets = [
            ("e3730d3d043e0d90.compute.spv", 5usize),
            ("3d65925d7cd4a39a.compute.spv", 6usize),
            ("7de0f9db96ddd295.compute.spv", 6usize),
            ("e4a7e088c7780ce8.compute.spv", 1usize),
        ];
        for (name, expected_barriers) in targets {
            let path = cache_dir.join(name);
            if !path.exists() {
                continue;
            }
            let bytes = std::fs::read(&path).expect("read cached spv");
            assert_eq!(bytes.len() % 4, 0);
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let orig_bars = count_opcode(&words, 224);
            assert_eq!(orig_bars, expected_barriers, "{name} original barrier count");

            let (out, downgraded) = sanitize_divergent_barriers(&words);
            assert_eq!(downgraded, 0, "{name} must preserve 100% of OpControlBarriers");
            assert_eq!(
                count_opcode(&out, 224),
                expected_barriers,
                "{name} sanitized OpControlBarrier count"
            );

            #[cfg(unix)]
            run_spirv_val(&out, name);

            let (out2, downgraded2) = sanitize_divergent_barriers(&out);
            assert_eq!(downgraded2, 0, "{name} idempotency downgrade count");
            assert_eq!(out2, out, "{name} sanitize must be idempotent");
        }
    }

    #[test]
    fn sanitize_handles_nested_early_returns_and_loop_header_side_effects() {
        // Complete valid SPIR-V 1.6 compute shader (LocalSize 128x1x1) exercising:
        // 1. Two nested per-lane divergent early returns with opposite polarities:
        //    - outer: `if (lid.x >= 100) return;` (skip_is_true = true)
        //    - inner: `if (lid.x < 64) { body } else return;` (skip_is_true = false)
        //    Tests multi-guard combination (`OpLogicalNot` + `OpLogicalAnd`).
        // 2. A loop header (`OpLoopMerge`) inside the nested body that itself contains
        //    a StorageBuffer `OpStore` before the `OpLoopMerge` AND an `OpControlBarrier`
        //    inside the loop, plus a loop-header `OpPhi` whose backedge predecessor is
        //    the split continue block.
        let words: Vec<u32> = vec![
            0x0723_0203, 0x0001_0600, 0, 100, 0,
            (2 << 16) | 17, 1,    // OpCapability Shader
            (3 << 16) | 14, 0, 1, // OpMemoryModel Logical GLSL450
            (7 << 16) | 15, 5, 1, 0x6E69_616D, 0, 10, 12, // OpEntryPoint GLCompute %1 "main" %10 %12
            (6 << 16) | 16, 1, 17, 128, 1, 1, // LocalSize 128 1 1
            (4 << 16) | 71, 10, 11, 27,   // %10 BuiltIn LocalInvocationId
            (4 << 16) | 71, 25, 6, 4,     // %25 ArrayStride 4
            (5 << 16) | 72, 26, 0, 35, 0, // %26 member 0 Offset 0
            (3 << 16) | 71, 26, 2,        // %26 Block
            (4 << 16) | 71, 12, 34, 0,    // %12 DescriptorSet 0
            (4 << 16) | 71, 12, 33, 0,    // %12 Binding 0
            (2 << 16) | 19, 2,            // %2 = void
            (3 << 16) | 33, 3, 2,         // %3 = fn() -> void
            (2 << 16) | 20, 4,            // %4 = bool
            (4 << 16) | 21, 5, 32, 0,     // %5 = u32
            (4 << 16) | 23, 7, 5, 3,      // %7 = v3uint
            (4 << 16) | 32, 14, 1, 7,     // %14 = ptr Input v3uint
            (4 << 16) | 32, 15, 1, 5,     // %15 = ptr Input u32
            (4 << 16) | 43, 5, 16, 0,     // %16 = u32 0
            (4 << 16) | 43, 5, 17, 1,     // %17 = u32 1
            (4 << 16) | 43, 5, 18, 2,     // %18 = u32 2 (Workgroup scope)
            (4 << 16) | 43, 5, 19, 264,   // %19 = u32 264
            (4 << 16) | 43, 5, 20, 4,     // %20 = u32 4 (uniform trip count)
            (4 << 16) | 43, 5, 21, 100,   // %21 = u32 100
            (4 << 16) | 43, 5, 22, 64,    // %22 = u32 64
            (3 << 16) | 29, 25, 5,        // %25 = RuntimeArray u32
            (3 << 16) | 30, 26, 25,       // %26 = struct { RuntimeArray u32 }
            (4 << 16) | 32, 27, 12, 26,   // %27 = ptr StorageBuffer %26
            (4 << 16) | 32, 28, 12, 5,    // %28 = ptr StorageBuffer u32
            (4 << 16) | 59, 14, 10, 1,    // %10 = LocalInvocationId
            (4 << 16) | 59, 27, 12, 12,   // %12 = StorageBuffer
            (5 << 16) | 54, 2, 1, 0, 3,   // OpFunction
            // Block %50 (entry): outer divergent early return (`lid_x >= 100 -> %60`)
            (2 << 16) | 248, 50,
            (5 << 16) | 65, 15, 51, 10, 16,
            (4 << 16) | 61, 5, 52, 51,
            (5 << 16) | 174, 4, 53, 52, 21, // %53 = (lid_x >= 100)
            (3 << 16) | 247, 60, 0,
            (4 << 16) | 250, 53, 60, 54,
            // Block %54: inner divergent early return (`lid_x < 64 -> %55 else %59`)
            (2 << 16) | 248, 54,
            (5 << 16) | 176, 4, 55, 52, 22, // %55 = (lid_x < 64)
            (6 << 16) | 65, 28, 56, 12, 16, 52, // %56 = &ssbo[lid_x]
            (3 << 16) | 247, 59, 0,
            (4 << 16) | 250, 55, 70, 59,
            // Block %70 (loop header containing a StorageBuffer OpStore before OpLoopMerge!)
            (2 << 16) | 248, 70,
            (7 << 16) | 245, 5, 71, 16, 54, 75, 72, // %71 = phi(0 from %54, %75 from %72)
            (3 << 16) | 62, 56, 71,         // StorageBuffer OpStore inside loop header!
            (5 << 16) | 176, 4, 73, 71, 20, // %73 = (i < 4) [UNIFORM]
            (4 << 16) | 246, 74, 72, 0,     // OpLoopMerge %74 %72 None
            (4 << 16) | 250, 73, 72, 74,
            // Block %72 (loop continue target with barrier + StorageBuffer OpStore + backedge)
            (2 << 16) | 248, 72,
            (4 << 16) | 224, 18, 18, 19,    // OpControlBarrier (PRESERVED!)
            (5 << 16) | 128, 5, 75, 71, 17, // %75 = i + 1
            (3 << 16) | 62, 56, 75,         // StorageBuffer OpStore in continue block!
            (2 << 16) | 249, 70,
            // Block %74 (loop merge)
            (2 << 16) | 248, 74,
            (2 << 16) | 249, 59,
            // Block %59 (inner return merge -> %60)
            (2 << 16) | 248, 59,
            (2 << 16) | 249, 60,
            // Block %60 (outer return merge)
            (2 << 16) | 248, 60,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ];

        #[cfg(unix)]
        run_spirv_val(&words, "nested early-return + loop-header input");

        let (out, downgraded) = sanitize_divergent_barriers(&words);
        assert_eq!(downgraded, 0, "barrier inside uniform loop under nested early returns must be preserved");
        assert_eq!(count_opcode(&out, 224), 1);
        assert_eq!(count_opcode(&out, 225), 0);
        // Combined 2-guard predicate must emit OpLogicalNot (168) + OpLogicalAnd (167).
        assert!(count_opcode(&out, 168) >= 2);
        assert!(count_opcode(&out, 167) >= 2);

        #[cfg(unix)]
        run_spirv_val(&out, "nested early-return + loop-header sanitized");

        let (out2, downgraded2) = sanitize_divergent_barriers(&out);
        assert_eq!(downgraded2, 0);
        assert_eq!(out2, out, "nested early-return sanitize must be idempotent");
    }

    #[test]
    fn sanitize_sweep_cached_compute_and_mesh_shaders_validates_zero_regressions() {
        let cache_dir = std::path::Path::new(
            "/mnt/nvme2/home/cdmonio/projects/games/GTA.6.Recomp-InsaneRamZes/Launcher/rtx-profile/broadside-rt/vk-spv-cache",
        );
        if !cache_dir.exists() {
            return;
        }
        let mut paths: Vec<std::path::PathBuf> = std::fs::read_dir(cache_dir)
            .expect("read vk-spv-cache")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".compute.spv") || n.ends_with(".mesh.spv"))
            })
            .collect();
        paths.sort();

        let mut total = 0usize;
        let mut with_barriers = 0usize;
        let mut modified = 0usize;
        let mut total_orig_bars = 0usize;
        let mut total_preserved_bars = 0usize;
        let mut total_downgraded = 0usize;
        let mut to_validate: Vec<(String, Vec<u32>)> = Vec::new();
        let mut modified_list: Vec<(String, usize, usize, usize)> = Vec::new();

        for path in &paths {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown");
            let bytes = std::fs::read(path).expect("read cached spv");
            if bytes.len() < 20 || bytes.len() % 4 != 0 {
                continue;
            }
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            total += 1;
            let orig_bars = count_opcode(&words, 224);
            if orig_bars > 0 {
                with_barriers += 1;
                total_orig_bars += orig_bars;
            }
            let (out, downgraded) = sanitize_divergent_barriers(&words);
            let out_bars = count_opcode(&out, 224);
            total_preserved_bars += out_bars;
            total_downgraded += downgraded;

            if out != words {
                modified += 1;
                modified_list.push((name.to_owned(), orig_bars, out_bars, downgraded));
                // Idempotency check on every modified shader.
                let (out2, downgraded2) = sanitize_divergent_barriers(&out);
                assert_eq!(downgraded2, 0, "{name} must have 0 downgrades on second pass");
                assert_eq!(out2, out, "{name} must be idempotent");
            }
            // Validate every compute shader and every barrier-bearing/modified mesh shader.
            if name.ends_with(".compute.spv") || orig_bars > 0 || out != words {
                to_validate.push((name.to_owned(), out));
            }
        }

        let validated = to_validate.len();
        #[cfg(unix)]
        {
            let workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(validated.max(1));
            let chunk_size = validated.div_ceil(workers);
            std::thread::scope(|s| {
                for chunk in to_validate.chunks(chunk_size) {
                    s.spawn(move || {
                        for (name, words) in chunk {
                            run_spirv_val(words, name);
                        }
                    });
                }
            });
        }

        eprintln!(
            "sweep: total={total} with_barriers={with_barriers} modified={modified} \
             orig_bars={total_orig_bars} preserved_bars={total_preserved_bars} \
             downgraded={total_downgraded} spirv_val_passed={validated}"
        );
        for (name, ob, pb, dg) in &modified_list {
            eprintln!("  modified: {name} orig_bars={ob} preserved={pb} downgraded={dg}");
        }
    }

    #[test]
    fn shader_compile_caps_roundtrip() {
        let orig = super::default_compile_caps();
        let caps = super::ShaderCompileCaps {
            subgroup_min_size: 32,
            subgroup_max_size: 32,
            supports_maximal_reconvergence: true,
            supports_quad_control: true,
            supports_float_controls2: true,
        };
        super::set_default_compile_caps(caps);
        assert_eq!(super::default_compile_caps(), caps);
        super::set_default_compile_caps(orig);
    }

    #[test]
    fn sanitize_neutralizes_unreachable_merge_divergent_early_return() {
        // Complete valid SPIR-V 1.6 compute shader (LocalSize 256x1x1) matching dxil-spirv's
        // CFG structurizer pattern:
        //   OpSelectionMerge %59 None
        //   OpBranchConditional %54 %58 %55
        //   %59 = OpLabel; OpUnreachable
        //   %58 = OpLabel; OpReturn
        //   %55 = OpLabel; <Workgroup/SSBO stores + OpControlBarrier + OpImageWrite> OpReturn
        // Must neutralize the divergent early return at %58, preserve the OpControlBarrier
        // (0 downgraded), predicate all external/workgroup side effects, and pass spirv-val.
        let words: Vec<u32> = vec![
            0x0723_0203, 0x0001_0600, 0, 100, 0,
            (2 << 16) | 17, 1,    // OpCapability Shader
            (2 << 16) | 17, 56,   // OpCapability StorageImageWriteWithoutFormat
            (3 << 16) | 14, 0, 1, // OpMemoryModel Logical GLSL450
            (9 << 16) | 15, 5, 1, 0x6E69_616D, 0, 10, 11, 12, 13,
            (6 << 16) | 16, 1, 17, 256, 1, 1, // LocalSize 256 1 1
            (4 << 16) | 71, 10, 11, 27,       // %10 BuiltIn LocalInvocationId
            (4 << 16) | 71, 25, 6, 4,         // %25 ArrayStride 4
            (5 << 16) | 72, 26, 0, 35, 0,     // %26 member 0 Offset 0
            (3 << 16) | 71, 26, 2,            // %26 Block
            (4 << 16) | 71, 12, 34, 0,        // %12 DescriptorSet 0
            (4 << 16) | 71, 12, 33, 0,        // %12 Binding 0
            (4 << 16) | 71, 13, 34, 0,        // %13 DescriptorSet 0
            (4 << 16) | 71, 13, 33, 1,        // %13 Binding 1
            (2 << 16) | 19, 2,                // %2 = void
            (3 << 16) | 33, 3, 2,             // %3 = fn() -> void
            (2 << 16) | 20, 4,                // %4 = bool
            (4 << 16) | 21, 5, 32, 0,         // %5 = u32
            (3 << 16) | 22, 6, 32,            // %6 = f32
            (4 << 16) | 23, 7, 5, 3,          // %7 = v3uint
            (4 << 16) | 23, 8, 5, 2,          // %8 = v2uint
            (4 << 16) | 23, 9, 6, 4,          // %9 = v4float
            (4 << 16) | 32, 14, 1, 7,         // %14 = ptr Input v3uint
            (4 << 16) | 32, 15, 1, 5,         // %15 = ptr Input uint
            (4 << 16) | 43, 5, 16, 0,         // %16 = uint 0
            (4 << 16) | 43, 5, 18, 2,         // %18 = uint 2 (Scope Workgroup)
            (4 << 16) | 43, 5, 19, 264,       // %19 = uint 264
            (4 << 16) | 43, 5, 20, 256,       // %20 = uint 256
            (4 << 16) | 43, 5, 21, 100,       // %21 = uint 100
            (4 << 16) | 28, 23, 5, 20,        // %23 = uint[256]
            (4 << 16) | 32, 24, 4, 23,        // %24 = ptr Workgroup uint[256]
            (3 << 16) | 29, 25, 5,            // %25 = RuntimeArray uint
            (3 << 16) | 30, 26, 25,           // %26 = struct { RuntimeArray uint }
            (4 << 16) | 32, 27, 12, 26,       // %27 = ptr StorageBuffer %26
            (4 << 16) | 32, 28, 12, 5,        // %28 = ptr StorageBuffer uint
            (4 << 16) | 32, 29, 4, 5,         // %29 = ptr Workgroup uint
            (9 << 16) | 25, 31, 6, 1, 0, 0, 0, 2, 0, // %31 = Image 2D float storage
            (4 << 16) | 32, 32, 0, 31,        // %32 = ptr UniformConstant %31
            (3 << 16) | 46, 9, 33,            // %33 = null v4float
            (3 << 16) | 46, 8, 34,            // %34 = null v2uint
            (4 << 16) | 59, 14, 10, 1,        // %10 = LocalInvocationId
            (4 << 16) | 59, 24, 11, 4,        // %11 = Workgroup LDS
            (4 << 16) | 59, 27, 12, 12,       // %12 = StorageBuffer
            (4 << 16) | 59, 32, 13, 0,        // %13 = StorageImage
            (5 << 16) | 54, 2, 1, 0, 3,       // OpFunction
            // Block %50: OpSelectionMerge %59(OpUnreachable) / OpBranchConditional %54 %58(OpReturn) %55(body)
            (2 << 16) | 248, 50,
            (5 << 16) | 65, 15, 52, 10, 16,
            (4 << 16) | 61, 5, 53, 52,
            (5 << 16) | 174, 4, 54, 53, 21,   // %54 = (lid.x >= 100) [DIVERGENT]
            (3 << 16) | 247, 59, 0,           // OpSelectionMerge %59 None
            (4 << 16) | 250, 54, 58, 55,      // OpBranchConditional %54 %58 %55
            // Block %59: OpUnreachable merge
            (2 << 16) | 248, 59,
            (1 << 16) | 255,                  // OpUnreachable
            // Block %58: early OpReturn
            (2 << 16) | 248, 58,
            (1 << 16) | 253,                  // OpReturn
            // Block %55: body with OpControlBarrier + side effects + final OpReturn
            (2 << 16) | 248, 55,
            (5 << 16) | 65, 29, 60, 11, 53,   // &lds[lid.x]
            (3 << 16) | 62, 60, 53,           // Workgroup OpStore (predicated)
            (4 << 16) | 224, 18, 18, 19,      // OpControlBarrier (PRESERVED!)
            (6 << 16) | 65, 28, 61, 12, 16, 53, // &ssbo[lid.x]
            (3 << 16) | 62, 61, 53,           // StorageBuffer OpStore (predicated)
            (4 << 16) | 61, 31, 62, 13,       // OpLoad image
            (4 << 16) | 99, 62, 34, 33,       // OpImageWrite (predicated)
            (1 << 16) | 253,                  // OpReturn
            (1 << 16) | 56,                   // OpFunctionEnd
        ];

        #[cfg(unix)]
        run_spirv_val(&words, "unreachable-merge divergent early-return input");

        let (out, downgraded) = sanitize_divergent_barriers(&words);
        assert_eq!(downgraded, 0, "OpControlBarrier must be preserved, not downgraded");
        assert_eq!(count_opcode(&out, 224), 1, "OpControlBarrier must remain intact");
        assert_eq!(count_opcode(&out, 225), 0, "no OpMemoryBarrier should be emitted");
        // Entry branch %50 must NO LONGER branch on %54 to %58/%55 (it was neutralized to OpConstantFalse).
        assert!(
            !out.windows(4).any(|w| w == [(4 << 16) | 250, 54, 58, 55]),
            "divergent early-return branch %50 -> %58/%55 must be neutralized"
        );
        // Side effects in %55 (LDS store, SSBO store, OpImageWrite) must add 3 guarded selections.
        assert_eq!(count_opcode(&out, 247), 4);

        #[cfg(unix)]
        run_spirv_val(&out, "unreachable-merge divergent early-return sanitized");

        let (out2, downgraded2) = sanitize_divergent_barriers(&out);
        assert_eq!(downgraded2, 0);
        assert_eq!(out2, out, "sanitize must be idempotent on unreachable-merge early return");
    }

    #[test]
    fn sanitize_preserves_all_barriers_in_b8f3f7979d6bbc50() {
        let path = std::path::Path::new(
            "/mnt/nvme2/home/cdmonio/projects/games/GTA.6.Recomp-InsaneRamZes/Launcher/rtx-profile/broadside-rt/vk-spv-cache/b8f3f7979d6bbc50.compute.spv",
        );
        if !path.exists() {
            return;
        }
        let bytes = std::fs::read(path).expect("read b8f3f7979d6bbc50.compute.spv");
        assert_eq!(bytes.len() % 4, 0);
        let words: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let orig_bars = count_opcode(&words, 224);
        assert!(orig_bars > 400, "expected 416 barriers in b8f3f7979d6bbc50, got {orig_bars}");

        let (out, downgraded) = sanitize_divergent_barriers(&words);
        assert_eq!(
            downgraded, 0,
            "b8f3f7979d6bbc50 must downgrade 0 OpControlBarriers (all {orig_bars} preserved)"
        );
        assert_eq!(count_opcode(&out, 224), orig_bars);
        assert_eq!(count_opcode(&out, 225), 0);

        #[cfg(unix)]
        run_spirv_val(&out, "b8f3f7979d6bbc50.compute.spv");

        let (out2, downgraded2) = sanitize_divergent_barriers(&out);
        assert_eq!(downgraded2, 0);
        assert_eq!(out2, out);
    }

    #[test]
    fn sanitize_ignores_image_read_literal_operands_mask_collision() {
        // Complete valid SPIR-V 1.6 compute shader (LocalSize 1024x1x1) where:
        // - SSA ID %1536 is thread-divergent (loaded from LocalInvocationId.x).
        // - A workgroup-uniform OpImageRead carries literal ImageOperands = 0x600 (1536)
        //   (`MakeTexelVisible | NonPrivateTexel`) at inst[5] with uniform Scope %uint_2.
        // - A uniform loop conditioned on the loaded texel executes OpControlBarrier.
        // sanitize_divergent_barriers MUST NOT match literal inst[5] == 1536 against div_ids,
        // so the OpControlBarrier MUST be preserved untouched (0 downgrades).
        let words: Vec<u32> = vec![
            0x0723_0203, 0x0001_0600, 0, 1600, 0,
            (2 << 16) | 17, 1,       // OpCapability Shader
            (2 << 16) | 17, 47,      // OpCapability ImageBuffer
            (2 << 16) | 17, 55,      // OpCapability StorageImageReadWithoutFormat
            (2 << 16) | 17, 5345,    // OpCapability VulkanMemoryModel
            (3 << 16) | 14, 0, 3,    // OpMemoryModel Logical Vulkan
            (7 << 16) | 15, 5, 1, 0x6E69_616D, 0, 10, 11, // OpEntryPoint GLCompute %1 "main" %10 %11
            (6 << 16) | 16, 1, 17, 1024, 1, 1, // LocalSize 1024 1 1
            (4 << 16) | 71, 10, 11, 27, // %10 BuiltIn LocalInvocationId
            (4 << 16) | 71, 11, 34, 0,  // %11 DescriptorSet 0
            (4 << 16) | 71, 11, 33, 0,  // %11 Binding 0
            (2 << 16) | 19, 2,          // %2 = void
            (3 << 16) | 33, 3, 2,       // %3 = fn() -> void
            (2 << 16) | 20, 4,          // %4 = bool
            (4 << 16) | 21, 5, 32, 0,   // %5 = u32
            (4 << 16) | 23, 6, 5, 3,    // %6 = v3uint
            (4 << 16) | 23, 7, 5, 4,    // %7 = v4uint
            (4 << 16) | 32, 8, 1, 6,    // %8 = ptr Input v3uint
            (4 << 16) | 32, 9, 1, 5,    // %9 = ptr Input u32
            // %12 = OpTypeImage %5(u32) Buffer(5) 0 0 0 2(Storage) Unknown(0)
            (9 << 16) | 25, 12, 5, 5, 0, 0, 0, 2, 0,
            (4 << 16) | 32, 13, 0, 12,  // %13 = ptr UniformConstant %12
            (4 << 16) | 43, 5, 16, 0,   // %16 = u32 0
            (4 << 16) | 43, 5, 17, 1,   // %17 = u32 1
            (4 << 16) | 43, 5, 18, 2,   // %18 = u32 2 (Scope Workgroup)
            (4 << 16) | 43, 5, 19, 264, // %19 = u32 264 (AcquireRelease | WorkgroupMemory)
            (4 << 16) | 59, 8, 10, 1,   // %10 = OpVariable Input LocalInvocationId
            (4 << 16) | 59, 13, 11, 0,  // %11 = OpVariable UniformConstant StorageImage
            (5 << 16) | 54, 2, 1, 0, 3, // OpFunction
            // Block %50 (entry): load divergent lid.x into SSA ID %1536, then read uniform header
            (2 << 16) | 248, 50,
            (5 << 16) | 65, 9, 51, 10, 16,           // %51 = &lid.x
            (4 << 16) | 61, 5, 1536, 51,             // %1536 = lid.x [DIVERGENT!]
            (4 << 16) | 61, 12, 52, 11,              // %52 = OpLoad image
            // %53 = OpImageRead %v4uint %52 %16(0) 0x600(1536: MakeTexelVisible|NonPrivateTexel) %18(Workgroup)
            (7 << 16) | 98, 7, 53, 52, 16, 0x600, 18,
            (5 << 16) | 81, 5, 54, 53, 0,            // %54 = %53.x (uniform round count)
            (2 << 16) | 249, 60,                     // OpBranch %60
            // Block %60 (loop header): for (i = 0; i < %54; ++i)
            (2 << 16) | 248, 60,
            (7 << 16) | 245, 5, 61, 16, 50, 64, 62,  // %61 = phi(0 from %50, %64 from %62)
            (5 << 16) | 176, 4, 63, 61, 54,          // %63 = (i < rounds)
            (4 << 16) | 246, 70, 62, 0,              // OpLoopMerge %70 %62 None
            (4 << 16) | 250, 63, 62, 70,             // OpBranchConditional %63 %62 %70
            // Block %62 (loop body + continue): OpControlBarrier
            (2 << 16) | 248, 62,
            (4 << 16) | 224, 18, 18, 19,             // OpControlBarrier (MUST BE PRESERVED!)
            (5 << 16) | 128, 5, 64, 61, 17,          // %64 = i + 1
            (2 << 16) | 249, 60,                     // OpBranch %60
            // Block %70 (exit)
            (2 << 16) | 248, 70,
            (1 << 16) | 253,                         // OpReturn
            (1 << 16) | 56,                          // OpFunctionEnd
        ];

        #[cfg(unix)]
        run_spirv_val(&words, "image_read literal 0x600 input");

        let (out, downgraded) = sanitize_divergent_barriers(&words);
        assert_eq!(
            downgraded, 0,
            "OpImageRead literal ImageOperands 0x600 (1536) must not collide with divergent %1536"
        );
        assert_eq!(count_opcode(&out, 224), 1);
        assert_eq!(count_opcode(&out, 225), 0);
        assert_eq!(out, words);

        #[cfg(unix)]
        run_spirv_val(&out, "image_read literal 0x600 sanitized");
    }

    #[test]
    fn sanitize_ignores_image_gather_literal_operands_mask_collision() {
        // Compute shader (LocalSize 1024x1x1) where SSA ID %1536 is thread-divergent and
        // a uniform OpImageGather (op=96) carries literal ImageOperands = 0x600 (1536) at
        // inst[6] (after SampledImage inst[3], Coord inst[4], Component inst[5]).
        // sanitize_divergent_barriers MUST skip literal inst[6] and preserve OpControlBarrier.
        let words: Vec<u32> = vec![
            0x0723_0203, 0x0001_0600, 0, 1600, 0,
            (2 << 16) | 17, 1,       // OpCapability Shader
            (2 << 16) | 17, 5345,    // OpCapability VulkanMemoryModel
            (3 << 16) | 14, 0, 3,    // OpMemoryModel Logical Vulkan
            (7 << 16) | 15, 5, 1, 0x6E69_616D, 0, 10, 11,
            (6 << 16) | 16, 1, 17, 1024, 1, 1, // LocalSize 1024 1 1
            (4 << 16) | 71, 10, 11, 27, // %10 BuiltIn LocalInvocationId
            (4 << 16) | 71, 11, 34, 0,  // %11 DescriptorSet 0
            (4 << 16) | 71, 11, 33, 0,  // %11 Binding 0
            (2 << 16) | 19, 2,          // %2 = void
            (3 << 16) | 33, 3, 2,       // %3 = fn() -> void
            (2 << 16) | 20, 4,          // %4 = bool
            (4 << 16) | 21, 5, 32, 0,   // %5 = u32
            (3 << 16) | 22, 6, 32,      // %6 = f32
            (4 << 16) | 23, 7, 5, 3,    // %7 = v3uint
            (4 << 16) | 23, 8, 6, 2,    // %8 = v2float
            (4 << 16) | 23, 9, 6, 4,    // %9 = v4float
            (4 << 16) | 32, 14, 1, 7,   // %14 = ptr Input v3uint
            (4 << 16) | 32, 15, 1, 5,   // %15 = ptr Input u32
            // %20 = OpTypeImage %6(f32) 2D(1) 0 0 0 1(Sampled) Unknown(0)
            (9 << 16) | 25, 20, 6, 1, 0, 0, 0, 1, 0,
            (3 << 16) | 27, 21, 20,     // %21 = OpTypeSampledImage %20
            (4 << 16) | 32, 22, 0, 21,  // %22 = ptr UniformConstant %21
            (4 << 16) | 43, 5, 16, 0,   // %16 = u32 0
            (4 << 16) | 43, 5, 17, 1,   // %17 = u32 1
            (4 << 16) | 43, 5, 18, 2,   // %18 = u32 2 (Scope Workgroup)
            (4 << 16) | 43, 5, 19, 264, // %19 = u32 264
            (3 << 16) | 46, 8, 23,      // %23 = null v2float (0.0, 0.0)
            (4 << 16) | 43, 6, 24, 0,   // %24 = f32 0.0
            (4 << 16) | 59, 14, 10, 1,  // %10 = LocalInvocationId
            (4 << 16) | 59, 22, 11, 0,  // %11 = SampledImage
            (5 << 16) | 54, 2, 1, 0, 3, // OpFunction
            // Block %50 (entry): load divergent lid.x into %1536, uniform OpImageGather with 0x600 at inst[6]
            (2 << 16) | 248, 50,
            (5 << 16) | 65, 15, 51, 10, 16,                // %51 = &lid.x
            (4 << 16) | 61, 5, 1536, 51,                   // %1536 = lid.x [DIVERGENT!]
            (4 << 16) | 61, 21, 52, 11,                    // %52 = OpLoad sampled image
            // %53 = OpImageGather %v4float %52 %23 %16(comp 0) 0x600(1536) %18(Workgroup)
            (8 << 16) | 96, 9, 53, 52, 23, 16, 0x600, 18,
            (5 << 16) | 81, 6, 54, 53, 0,                  // %54 = %53.x
            (5 << 16) | 184, 4, 55, 54, 24,                // %55 = OpFOrdGreaterThan %54 0.0 (uniform!)
            (3 << 16) | 247, 70, 0,                        // OpSelectionMerge %70 None
            (4 << 16) | 250, 55, 60, 61,                   // OpBranchConditional %55 %60 %61
            // Block %60 (then): barrier
            (2 << 16) | 248, 60,
            (4 << 16) | 224, 18, 18, 19,                   // OpControlBarrier (MUST BE PRESERVED!)
            (2 << 16) | 249, 70,
            // Block %61 (else): non-return branch to merge so it cannot be early-return neutralized
            (2 << 16) | 248, 61,
            (2 << 16) | 249, 70,
            // Block %70 (merge)
            (2 << 16) | 248, 70,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ];

        let (out, downgraded) = sanitize_divergent_barriers(&words);
        assert_eq!(
            downgraded, 0,
            "OpImageGather literal ImageOperands 0x600 (1536) at inst[6] must not collide with divergent %1536"
        );
        assert_eq!(count_opcode(&out, 224), 1);
        assert_eq!(count_opcode(&out, 225), 0);
        assert_eq!(out, words);
    }

    #[test]
    fn sanitize_detects_divergent_image_read_coordinate() {
        // Same OpImageRead shader as above, except inst[4] (Coordinate) is the genuinely
        // thread-divergent SSA ID %1536 (LocalInvocationId.x). sanitize_divergent_barriers
        // MUST still taint the OpImageRead result and downgrade the loop OpControlBarrier
        // to OpMemoryBarrier.
        let words: Vec<u32> = vec![
            0x0723_0203, 0x0001_0600, 0, 1600, 0,
            (2 << 16) | 17, 1,       // OpCapability Shader
            (2 << 16) | 17, 47,      // OpCapability ImageBuffer
            (2 << 16) | 17, 55,      // OpCapability StorageImageReadWithoutFormat
            (2 << 16) | 17, 5345,    // OpCapability VulkanMemoryModel
            (3 << 16) | 14, 0, 3,    // OpMemoryModel Logical Vulkan
            (7 << 16) | 15, 5, 1, 0x6E69_616D, 0, 10, 11,
            (6 << 16) | 16, 1, 17, 1024, 1, 1, // LocalSize 1024 1 1
            (4 << 16) | 71, 10, 11, 27, // %10 BuiltIn LocalInvocationId
            (4 << 16) | 71, 11, 34, 0,  // %11 DescriptorSet 0
            (4 << 16) | 71, 11, 33, 0,  // %11 Binding 0
            (2 << 16) | 19, 2,          // %2 = void
            (3 << 16) | 33, 3, 2,       // %3 = fn() -> void
            (2 << 16) | 20, 4,          // %4 = bool
            (4 << 16) | 21, 5, 32, 0,   // %5 = u32
            (4 << 16) | 23, 6, 5, 3,    // %6 = v3uint
            (4 << 16) | 23, 7, 5, 4,    // %7 = v4uint
            (4 << 16) | 32, 8, 1, 6,    // %8 = ptr Input v3uint
            (4 << 16) | 32, 9, 1, 5,    // %9 = ptr Input u32
            (9 << 16) | 25, 12, 5, 5, 0, 0, 0, 2, 0,
            (4 << 16) | 32, 13, 0, 12,  // %13 = ptr UniformConstant %12
            (4 << 16) | 43, 5, 16, 0,   // %16 = u32 0
            (4 << 16) | 43, 5, 17, 1,   // %17 = u32 1
            (4 << 16) | 43, 5, 18, 2,   // %18 = u32 2 (Scope Workgroup)
            (4 << 16) | 43, 5, 19, 264, // %19 = u32 264
            (4 << 16) | 59, 8, 10, 1,   // %10 = LocalInvocationId
            (4 << 16) | 59, 13, 11, 0,  // %11 = StorageImage
            (5 << 16) | 54, 2, 1, 0, 3, // OpFunction
            (2 << 16) | 248, 50,
            (5 << 16) | 65, 9, 51, 10, 16,             // %51 = &lid.x
            (4 << 16) | 61, 5, 1536, 51,               // %1536 = lid.x [DIVERGENT!]
            (4 << 16) | 61, 12, 52, 11,                // %52 = OpLoad image
            // %53 = OpImageRead %v4uint %52 %1536(DIVERGENT coord!) 0x600 %18(Workgroup)
            (7 << 16) | 98, 7, 53, 52, 1536, 0x600, 18,
            (5 << 16) | 81, 5, 54, 53, 0,              // %54 = %53.x (DIVERGENT!)
            (2 << 16) | 249, 60,
            // Block %60 (loop header with divergent trip count)
            (2 << 16) | 248, 60,
            (7 << 16) | 245, 5, 61, 16, 50, 64, 62,
            (5 << 16) | 176, 4, 63, 61, 54,            // %63 = (i < divergent_rounds)
            (4 << 16) | 246, 70, 62, 0,
            (4 << 16) | 250, 63, 62, 70,
            // Block %62 (loop body): OpControlBarrier MUST be downgraded
            (2 << 16) | 248, 62,
            (4 << 16) | 224, 18, 18, 19,
            (5 << 16) | 128, 5, 64, 61, 17,
            (2 << 16) | 249, 60,
            (2 << 16) | 248, 70,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ];

        #[cfg(unix)]
        run_spirv_val(&words, "image_read divergent coord input");

        let (out, downgraded) = sanitize_divergent_barriers(&words);
        assert_eq!(
            downgraded, 1,
            "OpImageRead with genuinely divergent coordinate inst[4] must still downgrade divergent loop barrier"
        );
        assert_eq!(count_opcode(&out, 224), 0);
        assert_eq!(count_opcode(&out, 225), 1);

        #[cfg(unix)]
        run_spirv_val(&out, "image_read divergent coord sanitized");
    }

    #[cfg(feature = "dxil-spirv")]
    #[test]
    fn compile_victory_shader_v2_options_emits_reconvergence_and_validates() {
        let dxil_dir = std::path::Path::new(
            "/mnt/nvme2/home/cdmonio/projects/games/GTA.6.Recomp-InsaneRamZes/Launcher/rtx-profile/broadside-rt/cache/shaders/00",
        );
        if !dxil_dir.exists() {
            return;
        }
        let orig_caps = super::default_compile_caps();
        super::set_default_compile_caps(super::ShaderCompileCaps {
            subgroup_min_size: 32,
            subgroup_max_size: 32,
            supports_maximal_reconvergence: true,
            supports_quad_control: true,
            supports_float_controls2: true,
        });
        unsafe {
            std::env::set_var("VICTORY_VK_SPV_EXTRAS", "1");
            std::env::set_var("VICTORY_VK_FORCE_RECONVERGENCE", "1");
        }

        let spec = super::VictoryAbiSpec {
            user_data_word_offset: 0,
            total_root_constant_words: 32,
            root_descriptors: Vec::new(),
            reserved_root_descriptors: 8,
            auto_assign_root_descriptors: true,
            static_sampler_binding_base: 0,
        };

        let mut compiled_count = 0usize;
        let mut reconv_count = 0usize;
        for entry in std::fs::read_dir(dxil_dir).expect("read cache/shaders/00").flatten() {
            if compiled_count >= 16 {
                break;
            }
            let Ok(raw) = std::fs::read(entry.path()) else {
                continue;
            };
            let Some(pos) = raw.windows(4).position(|w| w == b"DXBC") else {
                continue;
            };
            let compiled = super::DxilConverter::compile_victory_shader(&raw[pos..], &spec)
                .expect("compile_victory_shader with V2 options failed");
            compiled_count += 1;

            // ExecutionMode MaximallyReconvergesKHR = 6023
            let mut has_reconv = false;
            let mut i = 5usize;
            while i < compiled.words.len() {
                let op = compiled.words[i] & 0xFFFF;
                let wc = (compiled.words[i] >> 16) as usize;
                if wc == 0 || i + wc > compiled.words.len() {
                    break;
                }
                if op == 16 && wc >= 3 && compiled.words[i + 2] == 6023 {
                    has_reconv = true;
                }
                i += wc;
            }
            if has_reconv {
                reconv_count += 1;
            }

            #[cfg(unix)]
            run_spirv_val(
                &compiled.words,
                &format!("v2-options {:?} {:?}", compiled.stage, entry.file_name()),
            );
        }

        unsafe {
            std::env::remove_var("VICTORY_VK_SPV_EXTRAS");
            std::env::remove_var("VICTORY_VK_FORCE_RECONVERGENCE");
        }
        super::set_default_compile_caps(orig_caps);
        assert!(compiled_count > 0, "expected real DXIL shaders in cache/shaders/00");
        assert_eq!(
            reconv_count, compiled_count,
            "all compiled shaders should emit ExecutionMode MaximallyReconvergesKHR"
        );
        eprintln!(
            "V2 dxil-spirv options check: compiled={compiled_count} reconvergence={reconv_count} spirv_val=PASS"
        );
    }
}
