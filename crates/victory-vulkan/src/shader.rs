//! DXIL -> SPIR-V 1.6 shader compiler FFI (`HansKristian-Work/dxil-spirv`)
//! and Vulkan `VkShaderModule` / `VkComputePipeline` helpers.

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

/// Output of translating a DXIL container/bitcode blob into SPIR-V 1.6 words.
#[derive(Debug, Clone)]
pub struct CompiledSpirv {
    pub stage: ShaderStage,
    pub entry_point: String,
    pub words: Vec<u32>,
    pub workgroup_size: Option<[u32; 3]>,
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
const DXIL_SPV_OPTION_DEAD_CODE_ELIMINATE: c_int = 29;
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
                    ty: DXIL_SPV_OPTION_SCALAR_BLOCK_LAYOUT,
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
}

impl<'a> VictoryRemapState<'a> {
    fn new(spec: &'a VictoryAbiSpec) -> Self {
        let rd_limit = (spec.root_descriptors.len() as u32).max(spec.reserved_root_descriptors);
        Self {
            spec,
            assigned: spec.root_descriptors.clone(),
            rd_limit,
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

impl DxilConverter {
    /// Compiles a `victory-shader` DXIL shader onto the exact Vulkan 1.4 root-signature ABI
    /// (`USER_DATA_SPACE` push constants, `ROOT_CBV_SPACE` 64-bit BDA root descriptors,
    /// `SAMPLER_SPACE` set-2 static samplers, and SM 6.6 `DescriptorBufferHeap` sets 0 & 1).
    pub fn compile_victory_shader(
        dxil_bytes: &[u8],
        spec: &VictoryAbiSpec,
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

        let mut state = VictoryRemapState::new(spec);
        let rd_count = state.rd_limit;
        let ud = std::ptr::from_mut(&mut state).cast::<c_void>();
        unsafe {
            dxil_spv_converter_set_srv_remapper(conv_guard.0, remap_srv_victory, ud);
            dxil_spv_converter_set_uav_remapper(conv_guard.0, remap_uav_victory, ud);
            dxil_spv_converter_set_cbv_remapper(conv_guard.0, remap_cbv_victory, ud);
            dxil_spv_converter_set_sampler_remapper(conv_guard.0, remap_sampler_victory, ud);
            dxil_spv_converter_set_root_descriptor_count(conv_guard.0, rd_count);
            dxil_spv_converter_set_root_constant_word_count(
                conv_guard.0,
                spec.total_root_constant_words,
            );
        }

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
                    ty: DXIL_SPV_OPTION_SCALAR_BLOCK_LAYOUT,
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
        let words =
            unsafe { std::slice::from_raw_parts(compiled.data.cast::<u32>(), word_count) }.to_vec();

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
