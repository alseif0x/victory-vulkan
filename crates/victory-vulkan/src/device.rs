//! Vulkan 1.3/1.4 instance and logical device setup for native zero-copy + BDA execution,
//! multi-queue hardware parallelism (Graphics + Async DMA + Async Compute + Optical Flow),
//! `VK_EXT_host_image_copy`, `VK_NV_low_latency2`, and `VK_KHR_present_wait`/`present_wait2`.

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::pipeline::{PipelineLayoutKey, SharedPipelineLayout};
use crate::vram::{DEFAULT_BLOCK_SIZE, VramAllocator};

static NEXT_DEVICE_ID: AtomicU64 = AtomicU64::new(1);
const FORMAT_FEATURE_CACHED_BIT: u64 = 1u64 << 32;
const FORMAT_FEATURE_FAST_TABLE_LEN: usize = 256;

/// Extension name for `VK_KHR_present_id2` (Vulkan 1.4 / driver 620+).
pub const KHR_PRESENT_ID2_NAME: &CStr = c"VK_KHR_present_id2";
/// Extension name for `VK_KHR_present_wait2` (Vulkan 1.4 / driver 620+).
pub const KHR_PRESENT_WAIT2_NAME: &CStr = c"VK_KHR_present_wait2";

const STYPE_PHYSICAL_DEVICE_PRESENT_ID2_FEATURES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_479_002);
const STYPE_PHYSICAL_DEVICE_PRESENT_WAIT2_FEATURES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_480_001);
const STYPE_PRESENT_WAIT2_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_480_002);

#[repr(C)]
#[derive(Clone, Copy)]
struct PhysicalDevicePresentId2FeaturesKHR {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    present_id2: vk::Bool32,
}

impl Default for PhysicalDevicePresentId2FeaturesKHR {
    fn default() -> Self {
        Self {
            s_type: STYPE_PHYSICAL_DEVICE_PRESENT_ID2_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            present_id2: vk::FALSE,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PhysicalDevicePresentWait2FeaturesKHR {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    present_wait2: vk::Bool32,
}

impl Default for PhysicalDevicePresentWait2FeaturesKHR {
    fn default() -> Self {
        Self {
            s_type: STYPE_PHYSICAL_DEVICE_PRESENT_WAIT2_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            present_wait2: vk::FALSE,
        }
    }
}

/// Raw `VkPresentWait2InfoKHR` layout from `VK_KHR_present_wait2`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PresentWait2InfoKHR {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub present_id: u64,
    pub timeout: u64,
}

type PfnVkWaitForPresent2Khr = unsafe extern "system" fn(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    p_present_wait2_info: *const PresentWait2InfoKHR,
) -> vk::Result;

/// Safe raw-function-pointer wrapper for `VK_KHR_present_wait2` (`vkWaitForPresent2KHR`).
#[derive(Clone, Copy)]
pub struct PresentWait2Device {
    handle: vk::Device,
    wait_for_present2_khr: PfnVkWaitForPresent2Khr,
}

unsafe impl Send for PresentWait2Device {}
unsafe impl Sync for PresentWait2Device {}

impl PresentWait2Device {
    /// Loads `vkWaitForPresent2KHR` from the device; returns `None` if unresolved.
    pub fn load(instance: &ash::Instance, device: &ash::Device) -> Option<Self> {
        let handle = device.handle();
        let fp = unsafe {
            instance.get_device_proc_addr(handle, c"vkWaitForPresent2KHR".as_ptr())
        }?;
        // SAFETY: Vulkan guarantees `vkWaitForPresent2KHR` has `PfnVkWaitForPresent2Khr` ABI.
        let wait_for_present2_khr: PfnVkWaitForPresent2Khr = unsafe { std::mem::transmute(fp) };
        Some(Self {
            handle,
            wait_for_present2_khr,
        })
    }

    /// Calls `vkWaitForPresent2KHR` on `swapchain` for `present_id` with `timeout_ns`.
    ///
    /// # Safety
    /// `swapchain` must be a valid `VkSwapchainKHR` created from this device with
    /// `VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR` / `VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR`.
    pub unsafe fn wait_for_present2(
        &self,
        swapchain: vk::SwapchainKHR,
        present_id: u64,
        timeout_ns: u64,
    ) -> ash::prelude::VkResult<()> {
        let info = PresentWait2InfoKHR {
            s_type: STYPE_PRESENT_WAIT2_INFO_KHR,
            p_next: std::ptr::null(),
            present_id,
            timeout: timeout_ns,
        };
        unsafe { (self.wait_for_present2_khr)(self.handle, swapchain, &info).result() }
    }
}

/// Parses an environment toggle that defaults to enabled (`true`) unless explicitly
/// set to `"0"`, `"false"`, `"no"`, or `"off"` (case-insensitive).
pub(crate) fn env_flag_default_on(name: &str) -> bool {
    match std::env::var(name) {
        Ok(val) => {
            let trimmed = val.trim();
            !(trimmed == "0"
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("no")
                || trimmed.eq_ignore_ascii_case("off"))
        }
        Err(_) => true,
    }
}

/// Hardware capabilities exposed by `VK_NV_optical_flow` (`VkPhysicalDeviceOpticalFlowPropertiesNV`).
#[derive(Debug, Clone, Default)]
pub struct OpticalFlowCapabilities {
    pub supported_output_grid_sizes: vk::OpticalFlowGridSizeFlagsNV,
    pub supported_hint_grid_sizes: vk::OpticalFlowGridSizeFlagsNV,
    pub hint_supported: bool,
    pub cost_supported: bool,
    pub bidirectional_flow_supported: bool,
    pub global_flow_supported: bool,
    pub min_width: u32,
    pub min_height: u32,
    pub max_width: u32,
    pub max_height: u32,
    pub max_num_regions_of_interest: u32,
}

/// Verified hardware capabilities exposed by the selected Vulkan GPU.
#[derive(Debug, Clone)]
pub struct DeviceCapabilities {
    pub device_name: String,
    pub api_version: u32,
    pub max_push_constants_size: u32,
    pub timestamp_period_ns: f32,
    pub min_imported_host_pointer_alignment: u64,
    pub descriptor_buffer_offset_alignment: u64,
    pub max_resource_descriptor_size: usize,
    pub storage_buffer_descriptor_size: usize,
    pub uniform_buffer_descriptor_size: usize,
    pub sampled_image_descriptor_size: usize,
    pub storage_image_descriptor_size: usize,
    pub uniform_texel_buffer_descriptor_size: usize,
    pub storage_texel_buffer_descriptor_size: usize,
    pub acceleration_structure_descriptor_size: usize,
    pub sampler_descriptor_size: usize,
    pub min_acceleration_structure_scratch_offset_alignment: u32,
    pub has_external_memory_host: bool,
    pub has_buffer_device_address: bool,
    pub has_descriptor_buffer: bool,
    pub has_descriptor_indexing: bool,
    pub has_mutable_descriptor_type: bool,
    pub has_null_descriptor: bool,
    pub has_dynamic_rendering: bool,
    pub has_timeline_semaphore: bool,
    pub has_mesh_shader: bool,
    pub has_fragment_shader_barycentric: bool,
    pub has_shader_image_atomic_int64: bool,
    pub has_acceleration_structure: bool,
    pub has_ray_query: bool,
    pub has_ray_traversal_primitive_culling: bool,
    pub has_push_descriptor: bool,
    pub has_swapchain: bool,
    pub has_xlib_surface: bool,
    pub has_wayland_surface: bool,
    pub has_win32_surface: bool,
    pub has_maximal_reconvergence: bool,
    pub has_quad_control: bool,
    pub has_float_controls2: bool,
    pub has_image_sliced_view_of_3d: bool,
    pub has_sparse_buffer: bool,
    pub has_host_image_copy: bool,
    pub host_copy_identical_memory_type_requirements: bool,
    pub host_copy_src_layouts: Vec<vk::ImageLayout>,
    pub host_copy_dst_layouts: Vec<vk::ImageLayout>,
    pub has_low_latency2: bool,
    pub has_present_id: bool,
    pub has_present_wait: bool,
    pub has_present_wait2: bool,
    pub has_optical_flow: bool,
    pub optical_flow: OpticalFlowCapabilities,
    pub has_dedicated_transfer_queue: bool,
    pub has_dedicated_async_compute_queue: bool,
    pub has_dedicated_optical_flow_queue: bool,
    pub subgroup_min_size: u32,
    pub subgroup_max_size: u32,
}

/// Core Vulkan device state shared across memory pools, command rings, and pipelines.
pub struct VulkanDevice {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: ash::Device,
    pub ext_memory_host: ash::ext::external_memory_host::Device,
    pub ext_descriptor_buffer: Option<ash::ext::descriptor_buffer::Device>,
    pub ext_mesh_shader: Option<ash::ext::mesh_shader::Device>,
    pub ext_acceleration_structure: Option<ash::khr::acceleration_structure::Device>,
    pub ext_host_image_copy: Option<ash::ext::host_image_copy::Device>,
    /// `VK_EXT_device_fault`, for [`VulkanDevice::fault_report`].
    pub ext_device_fault: Option<ash::ext::device_fault::Device>,
    /// `VK_NV_device_diagnostic_checkpoints`, for `CommandRecorder::checkpoint` and
    /// [`VulkanDevice::checkpoints_reached`].
    pub ext_checkpoints: Option<ash::nv::device_diagnostic_checkpoints::Device>,
    pub ext_low_latency2: Option<ash::nv::low_latency2::Device>,
    pub ext_present_wait: Option<ash::khr::present_wait::Device>,
    pub ext_present_wait2: Option<PresentWait2Device>,
    pub ext_optical_flow_instance: Option<ash::nv::optical_flow::Instance>,
    pub ext_optical_flow: Option<ash::nv::optical_flow::Device>,
    pub compute_queue_family: u32,
    pub compute_queue: vk::Queue,
    pub graphics_queue_family: u32,
    pub graphics_queue: vk::Queue,
    pub transfer_queue_family: Option<u32>,
    pub transfer_queue: Option<Mutex<vk::Queue>>,
    pub async_compute_queue_family: Option<u32>,
    pub async_compute_queue: Option<Mutex<vk::Queue>>,
    pub optical_flow_queue_family: Option<u32>,
    pub optical_flow_queue: Option<Mutex<vk::Queue>>,
    pub(crate) graphics_queue_lock: Mutex<()>,
    pub(crate) device_id: u64,
    pub(crate) pipeline_layout_cache: Mutex<HashMap<PipelineLayoutKey, Weak<SharedPipelineLayout>>>,
    format_features_fast: Box<[AtomicU64]>,
    format_features_ext: RwLock<HashMap<vk::Format, vk::FormatFeatureFlags>>,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub vram: VramAllocator,
    pub caps: DeviceCapabilities,
}

/// Selected queue families for 3-engine + OFA hardware parallelism.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SelectedQueueFamilies {
    pub graphics: u32,
    pub transfer: Option<u32>,
    pub async_compute: Option<u32>,
    pub optical_flow: Option<u32>,
}

/// Discovers distinct queue families for Graphics (`Fam 0`), Dedicated DMA Transfer (`Fam 1`),
/// Dedicated Async Compute (`Fam 2`), and Hardware Optical Flow (`Fam 5`) from raw queue family flags.
pub(crate) fn select_queue_families(
    qfams: &[vk::QueueFamilyProperties],
    want_async_dma: bool,
    want_async_compute: bool,
    want_optical_flow: bool,
) -> Option<SelectedQueueFamilies> {
    let graphics = qfams
        .iter()
        .position(|q| {
            q.queue_count > 0
                && q.queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
        })? as u32;

    let excluded_for_dma = vk::QueueFlags::GRAPHICS
        | vk::QueueFlags::COMPUTE
        | vk::QueueFlags::VIDEO_DECODE_KHR
        | vk::QueueFlags::VIDEO_ENCODE_KHR
        | vk::QueueFlags::OPTICAL_FLOW_NV;

    let transfer = if want_async_dma {
        qfams.iter().enumerate().find_map(|(idx, q)| {
            let i = idx as u32;
            (i != graphics
                && q.queue_count > 0
                && q.queue_flags.contains(vk::QueueFlags::TRANSFER)
                && !q.queue_flags.intersects(excluded_for_dma))
            .then_some(i)
        })
    } else {
        None
    };

    let async_compute = if want_async_compute {
        qfams.iter().enumerate().find_map(|(idx, q)| {
            let i = idx as u32;
            (i != graphics
                && q.queue_count > 0
                && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .then_some(i)
        })
    } else {
        None
    };

    let optical_flow = if want_optical_flow {
        qfams.iter().enumerate().find_map(|(idx, q)| {
            let i = idx as u32;
            (q.queue_count > 0
                && q.queue_flags.contains(vk::QueueFlags::OPTICAL_FLOW_NV))
            .then_some(i)
        })
    } else {
        None
    };

    Some(SelectedQueueFamilies {
        graphics,
        transfer,
        async_compute,
        optical_flow,
    })
}

impl VulkanDevice {
    /// Creates a Vulkan 1.3/1.4 device on the first discrete (or available) GPU,
    /// enabling `VK_EXT_external_memory_host`, `VK_KHR_buffer_device_address`,
    /// `VK_KHR_timeline_semaphore`, `VK_KHR_dynamic_rendering`, and optional
    /// next-gen extensions (`descriptor_buffer`, `mesh_shader`, `ray_query`, etc.).
    pub fn new() -> Result<Arc<Self>> {
        // SAFETY: loads the system Vulkan loader (libvulkan.so.1 / vulkan-1.dll).
        let entry = unsafe { ash::Entry::load().context("Failed to load Vulkan loader")? };

        let app_name = CString::new("victory-vulkan")?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .engine_name(&app_name)
            .api_version(vk::API_VERSION_1_3);

        // Enable WSI surface instance extensions when available (X11 / Wayland).
        let inst_ext_props = unsafe { entry.enumerate_instance_extension_properties(None)? };
        let has_inst_ext = |name: &CStr| -> bool {
            inst_ext_props.iter().any(|e| {
                let ename = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
                ename == name
            })
        };
        let has_surface = has_inst_ext(ash::khr::surface::NAME);
        let has_get_surface_caps2 =
            has_surface && has_inst_ext(ash::khr::get_surface_capabilities2::NAME);
        let has_surface_maint1_khr = has_get_surface_caps2
            && has_inst_ext(c"VK_KHR_surface_maintenance1");
        let has_xlib_surface = has_surface && has_inst_ext(ash::khr::xlib_surface::NAME);
        let has_wayland_surface = has_surface && has_inst_ext(ash::khr::wayland_surface::NAME);
        let has_win32_surface = has_surface && has_inst_ext(ash::khr::win32_surface::NAME);

        let mut enabled_inst_exts: Vec<*const i8> = Vec::new();
        if has_surface {
            enabled_inst_exts.push(ash::khr::surface::NAME.as_ptr());
        }
        if has_get_surface_caps2 {
            enabled_inst_exts.push(ash::khr::get_surface_capabilities2::NAME.as_ptr());
        }
        if has_surface_maint1_khr {
            enabled_inst_exts.push(c"VK_KHR_surface_maintenance1".as_ptr());
        }
        if has_xlib_surface {
            enabled_inst_exts.push(ash::khr::xlib_surface::NAME.as_ptr());
        }
        if has_wayland_surface {
            enabled_inst_exts.push(ash::khr::wayland_surface::NAME.as_ptr());
        }
        if has_win32_surface {
            enabled_inst_exts.push(ash::khr::win32_surface::NAME.as_ptr());
        }

        let inst_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&enabled_inst_exts);
        // SAFETY: valid create info.
        let instance = unsafe {
            entry
                .create_instance(&inst_info, None)
                .context("vkCreateInstance failed")?
        };

        // SAFETY: valid instance.
        let pdevs = unsafe { instance.enumerate_physical_devices()? };
        if pdevs.is_empty() {
            bail!("No Vulkan physical devices found");
        }

        // Prefer a discrete GPU (e.g., NVIDIA RTX / AMD RDNA).
        let physical_device = pdevs
            .iter()
            .copied()
            .find(|&pd| {
                let p = unsafe { instance.get_physical_device_properties(pd) };
                p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
            })
            .unwrap_or(pdevs[0]);

        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        let device_name = unsafe {
            CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned()
        };

        // Inspect supported device extensions.
        let ext_props = unsafe { instance.enumerate_device_extension_properties(physical_device)? };
        let has_ext = |name: &CStr| -> bool {
            ext_props.iter().any(|e| {
                let ename = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
                ename == name
            })
        };

        let has_external_memory_host = has_ext(ash::ext::external_memory_host::NAME);
        let has_descriptor_buffer = has_ext(ash::ext::descriptor_buffer::NAME);
        let has_mutable_descriptor_type = has_ext(ash::ext::mutable_descriptor_type::NAME);
        let has_mesh_shader = has_ext(ash::ext::mesh_shader::NAME);
        let has_fragment_shader_barycentric = has_ext(ash::khr::fragment_shader_barycentric::NAME);
        let has_shader_image_atomic_int64 = has_ext(ash::ext::shader_image_atomic_int64::NAME);
        let has_robustness2 = has_ext(ash::ext::robustness2::NAME);
        let has_deferred_host_ops = has_ext(ash::khr::deferred_host_operations::NAME);
        let has_accel_struct = has_ext(ash::khr::acceleration_structure::NAME);
        let has_ray_query = has_ext(ash::khr::ray_query::NAME);
        let has_ray_tracing_pipeline = has_ext(ash::khr::ray_tracing_pipeline::NAME);
        let has_push_descriptor = has_ext(ash::khr::push_descriptor::NAME);
        let has_swapchain = has_surface && has_ext(ash::khr::swapchain::NAME);
        let has_maximal_reconvergence = has_ext(ash::khr::shader_maximal_reconvergence::NAME);
        let has_quad_control = has_ext(ash::khr::shader_quad_control::NAME);
        let has_float_controls2 = has_ext(ash::khr::shader_float_controls2::NAME);
        let has_image_sliced_view_of_3d = has_ext(ash::ext::image_sliced_view_of_3d::NAME);
        let has_host_image_copy_ext = has_ext(ash::ext::host_image_copy::NAME);
        let has_low_latency2_ext = has_swapchain && has_ext(ash::nv::low_latency2::NAME);
        let has_present_id_ext = has_swapchain && has_ext(ash::khr::present_id::NAME);
        let has_present_wait_ext =
            has_present_id_ext && has_ext(ash::khr::present_wait::NAME);
        let has_present_id2_ext = has_swapchain
            && has_get_surface_caps2
            && has_surface_maint1_khr
            && has_ext(KHR_PRESENT_ID2_NAME);
        let has_present_wait2_ext =
            has_present_id2_ext && has_ext(KHR_PRESENT_WAIT2_NAME);
        let has_optical_flow_ext = has_ext(ash::nv::optical_flow::NAME);
        let has_device_fault_ext = has_ext(ash::ext::device_fault::NAME);
        // Marks in the command stream that a lost device can be asked about, to know which
        // command it was at: only for the breadcrumbs that leave them
        // (`VICTORY_VK_BREADCRUMBS=3`), so a device made without them is as it always was.
        let enable_checkpoints = has_ext(ash::nv::device_diagnostic_checkpoints::NAME)
            && std::env::var_os("VICTORY_VK_BREADCRUMBS").is_some_and(|v| v == "3");

        if !has_external_memory_host {
            bail!("GPU '{device_name}' lacks required VK_EXT_external_memory_host");
        }

        // Query host-pointer alignment, subgroup bounds, descriptor buffer, acceleration structure,
        // host image copy, and optical flow properties.
        let mut host_mem_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut subgroup_size_ctrl_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut desc_buf_props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut accel_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        let mut hic_props = vk::PhysicalDeviceHostImageCopyPropertiesEXT::default();
        let mut ofa_props = vk::PhysicalDeviceOpticalFlowPropertiesNV::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut host_mem_props)
            .push_next(&mut subgroup_props);
        if props.api_version >= vk::API_VERSION_1_3
            || has_ext(ash::ext::subgroup_size_control::NAME)
        {
            props2 = props2.push_next(&mut subgroup_size_ctrl_props);
        }
        if has_descriptor_buffer {
            props2 = props2.push_next(&mut desc_buf_props);
        }
        if has_accel_struct {
            props2 = props2.push_next(&mut accel_props);
        }
        if has_host_image_copy_ext {
            props2 = props2.push_next(&mut hic_props);
        }
        if has_optical_flow_ext {
            props2 = props2.push_next(&mut ofa_props);
        }
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };

        // Second pass for `VK_EXT_host_image_copy` supported src/dst layout lists.
        let mut host_copy_src_layouts = Vec::new();
        let mut host_copy_dst_layouts = Vec::new();
        if has_host_image_copy_ext
            && (hic_props.copy_src_layout_count > 0 || hic_props.copy_dst_layout_count > 0)
        {
            host_copy_src_layouts =
                vec![vk::ImageLayout::UNDEFINED; hic_props.copy_src_layout_count as usize];
            host_copy_dst_layouts =
                vec![vk::ImageLayout::UNDEFINED; hic_props.copy_dst_layout_count as usize];
            let (src_len, dst_len) = {
                let mut hic_layouts_props = vk::PhysicalDeviceHostImageCopyPropertiesEXT::default();
                if !host_copy_src_layouts.is_empty() {
                    hic_layouts_props =
                        hic_layouts_props.copy_src_layouts(&mut host_copy_src_layouts);
                }
                if !host_copy_dst_layouts.is_empty() {
                    hic_layouts_props =
                        hic_layouts_props.copy_dst_layouts(&mut host_copy_dst_layouts);
                }
                let mut hic_props2 =
                    vk::PhysicalDeviceProperties2::default().push_next(&mut hic_layouts_props);
                unsafe {
                    instance.get_physical_device_properties2(physical_device, &mut hic_props2)
                };
                (
                    hic_layouts_props.copy_src_layout_count as usize,
                    hic_layouts_props.copy_dst_layout_count as usize,
                )
            };
            host_copy_src_layouts.truncate(src_len);
            host_copy_dst_layouts.truncate(dst_len);
        }

        let (subgroup_min_size, subgroup_max_size) = if subgroup_size_ctrl_props.min_subgroup_size
            > 0
            && subgroup_size_ctrl_props.max_subgroup_size
                >= subgroup_size_ctrl_props.min_subgroup_size
        {
            (
                subgroup_size_ctrl_props.min_subgroup_size,
                subgroup_size_ctrl_props.max_subgroup_size,
            )
        } else if subgroup_props.subgroup_size > 0 {
            (subgroup_props.subgroup_size, subgroup_props.subgroup_size)
        } else {
            (32, 32)
        };

        // Query Vulkan 1.0 + 1.1 + 1.2 + 1.3 + Mesh Shader + Ray Tracing + 1.4/ext + HIC/PresentWait/OFA features.
        let mut feat11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut feat12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut feat13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut feat_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut feat_bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        let mut feat_img_atomic_i64 =
            vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        let mut feat_robust2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut feat_accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut feat_ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        let mut feat_rt_pipeline = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default();
        let mut feat_max_reconv =
            vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
        let mut feat_quad_ctrl = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default();
        let mut feat_float_ctrl2 = vk::PhysicalDeviceShaderFloatControls2FeaturesKHR::default();
        let mut feat_sliced_3d = vk::PhysicalDeviceImageSlicedViewOf3DFeaturesEXT::default();
        let mut feat_hic = vk::PhysicalDeviceHostImageCopyFeaturesEXT::default();
        let mut feat_present_id = vk::PhysicalDevicePresentIdFeaturesKHR::default();
        let mut feat_present_wait = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
        let mut feat_present_id2 = PhysicalDevicePresentId2FeaturesKHR::default();
        let mut feat_present_wait2 = PhysicalDevicePresentWait2FeaturesKHR::default();
        let mut feat_ofa = vk::PhysicalDeviceOpticalFlowFeaturesNV::default();
        let mut feat_fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
        let supported_base = {
            let mut feat2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut feat11)
                .push_next(&mut feat12)
                .push_next(&mut feat13);
            if has_mesh_shader {
                feat2 = feat2.push_next(&mut feat_mesh);
            }
            if has_fragment_shader_barycentric {
                feat2 = feat2.push_next(&mut feat_bary);
            }
            if has_shader_image_atomic_int64 {
                feat2 = feat2.push_next(&mut feat_img_atomic_i64);
            }
            if has_robustness2 {
                feat2 = feat2.push_next(&mut feat_robust2);
            }
            if has_accel_struct {
                feat2 = feat2.push_next(&mut feat_accel);
            }
            if has_ray_query {
                feat2 = feat2.push_next(&mut feat_ray_query);
            }
            if has_ray_tracing_pipeline {
                feat2 = feat2.push_next(&mut feat_rt_pipeline);
            }
            if has_maximal_reconvergence {
                feat2 = feat2.push_next(&mut feat_max_reconv);
            }
            if has_quad_control {
                feat2 = feat2.push_next(&mut feat_quad_ctrl);
            }
            if has_float_controls2 {
                feat2 = feat2.push_next(&mut feat_float_ctrl2);
            }
            if has_image_sliced_view_of_3d {
                feat2 = feat2.push_next(&mut feat_sliced_3d);
            }
            if has_host_image_copy_ext {
                feat2 = feat2.push_next(&mut feat_hic);
            }
            if has_present_id_ext {
                feat2 = feat2.push_next(&mut feat_present_id);
            }
            if has_present_wait_ext {
                feat2 = feat2.push_next(&mut feat_present_wait);
            }
            if has_optical_flow_ext {
                feat2 = feat2.push_next(&mut feat_ofa);
            }
            if has_device_fault_ext {
                feat2 = feat2.push_next(&mut feat_fault);
            }
            if has_present_id2_ext {
                feat_present_id2.p_next = feat2.p_next;
                feat2.p_next = (&mut feat_present_id2 as *mut PhysicalDevicePresentId2FeaturesKHR).cast();
            }
            if has_present_wait2_ext {
                feat_present_wait2.p_next = feat2.p_next;
                feat2.p_next = (&mut feat_present_wait2 as *mut PhysicalDevicePresentWait2FeaturesKHR).cast();
            }
            unsafe { instance.get_physical_device_features2(physical_device, &mut feat2) };
            feat2.features
        };
        let enable_mesh_shader = has_mesh_shader && feat_mesh.mesh_shader == vk::TRUE;
        // What the driver knows of a lost device (`VulkanDevice::fault_report`): asked only
        // then, costs nothing until then.
        let enable_device_fault = has_device_fault_ext && feat_fault.device_fault == vk::TRUE;
        let enable_barycentric =
            has_fragment_shader_barycentric && feat_bary.fragment_shader_barycentric == vk::TRUE;
        let enable_shader_image_atomic_int64 = has_shader_image_atomic_int64
            && feat_img_atomic_i64.shader_image_int64_atomics == vk::TRUE;
        let enable_robustness2 = has_robustness2
            && (feat_robust2.robust_buffer_access2 == vk::TRUE
                || feat_robust2.robust_image_access2 == vk::TRUE
                || feat_robust2.null_descriptor == vk::TRUE);
        let enable_null_descriptor = enable_robustness2 && feat_robust2.null_descriptor == vk::TRUE;
        let enable_accel_struct = has_deferred_host_ops
            && has_accel_struct
            && feat_accel.acceleration_structure == vk::TRUE;
        let enable_ray_query =
            enable_accel_struct && has_ray_query && feat_ray_query.ray_query == vk::TRUE;
        let enable_ray_traversal_primitive_culling = enable_ray_query
            && has_ray_tracing_pipeline
            && feat_rt_pipeline.ray_traversal_primitive_culling == vk::TRUE;
        let spv_extras_enabled =
            std::env::var_os("VICTORY_VK_SPV_EXTRAS").is_some_and(|v| v == "1");
        let enable_maximal_reconvergence = spv_extras_enabled
            && has_maximal_reconvergence
            && feat_max_reconv.shader_maximal_reconvergence == vk::TRUE;
        // VK_KHR_shader_quad_control depends on VK_KHR_shader_maximal_reconvergence + vulkanMemoryModel.
        let enable_quad_control = spv_extras_enabled
            && has_quad_control
            && enable_maximal_reconvergence
            && feat12.vulkan_memory_model == vk::TRUE
            && feat_quad_ctrl.shader_quad_control == vk::TRUE;
        let enable_float_controls2 = spv_extras_enabled
            && has_float_controls2
            && feat_float_ctrl2.shader_float_controls2 == vk::TRUE;
        let sliced_3d_enabled = spv_extras_enabled
            || std::env::var_os("VICTORY_VK_SLICED_3D").is_some_and(|v| v == "1");
        let enable_image_sliced_view_of_3d = sliced_3d_enabled
            && has_image_sliced_view_of_3d
            && feat_sliced_3d.image_sliced_view_of3_d == vk::TRUE;

        let enable_host_image_copy =
            has_host_image_copy_ext && feat_hic.host_image_copy == vk::TRUE;
        let enable_present_id = has_present_id_ext && feat_present_id.present_id == vk::TRUE;
        let enable_present_wait =
            enable_present_id && has_present_wait_ext && feat_present_wait.present_wait == vk::TRUE;
        let enable_present_id2 = has_present_id2_ext && feat_present_id2.present_id2 == vk::TRUE;
        let enable_present_wait2 = enable_present_id2
            && has_present_wait2_ext
            && feat_present_wait2.present_wait2 == vk::TRUE;
        let enable_low_latency2 = has_low_latency2_ext;

        let want_async_dma = env_flag_default_on("VICTORY_VK_ASYNC_DMA");
        let want_async_compute = env_flag_default_on("VICTORY_VK_ASYNC_COMPUTE");
        let want_ofa_fg = env_flag_default_on("VICTORY_VK_OFA_FG");

        if feat12.buffer_device_address == vk::FALSE {
            bail!("GPU '{device_name}' lacks required bufferDeviceAddress");
        }
        if feat12.timeline_semaphore == vk::FALSE {
            bail!("GPU '{device_name}' lacks required timelineSemaphore");
        }
        if feat13.dynamic_rendering == vk::FALSE {
            bail!("GPU '{device_name}' lacks required dynamicRendering");
        }

        // Queue families: Graphics (Fam 0) + optional Dedicated DMA (Fam 1),
        // Dedicated Async Compute (Fam 2), and Hardware Optical Flow (Fam 5).
        let qfams = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let ofa_feature_ok = has_optical_flow_ext && feat_ofa.optical_flow == vk::TRUE;
        let selected_qfams = select_queue_families(
            &qfams,
            want_async_dma,
            want_async_compute,
            want_ofa_fg && ofa_feature_ok,
        )
        .context("No graphics+compute queue family found")?;

        let graphics_queue_family = selected_qfams.graphics;
        let compute_queue_family = graphics_queue_family;
        let transfer_queue_family = selected_qfams.transfer;
        let async_compute_queue_family = selected_qfams.async_compute;
        let optical_flow_queue_family = selected_qfams.optical_flow;
        let enable_optical_flow = ofa_feature_ok && optical_flow_queue_family.is_some();

        let priorities = [1.0f32];
        let mut distinct_families: Vec<u32> = vec![graphics_queue_family];
        for fam in [
            transfer_queue_family,
            async_compute_queue_family,
            optical_flow_queue_family,
        ]
        .into_iter()
        .flatten()
        {
            if !distinct_families.contains(&fam) {
                distinct_families.push(fam);
            }
        }
        let queue_infos: Vec<vk::DeviceQueueCreateInfo<'_>> = distinct_families
            .iter()
            .map(|&fam| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(fam)
                    .queue_priorities(&priorities)
            })
            .collect();

        let mut enabled_exts: Vec<*const i8> = vec![ash::ext::external_memory_host::NAME.as_ptr()];
        if has_push_descriptor {
            enabled_exts.push(ash::khr::push_descriptor::NAME.as_ptr());
        }
        if has_descriptor_buffer {
            enabled_exts.push(ash::ext::descriptor_buffer::NAME.as_ptr());
        }
        if has_mutable_descriptor_type {
            enabled_exts.push(ash::ext::mutable_descriptor_type::NAME.as_ptr());
        }
        if has_swapchain {
            enabled_exts.push(ash::khr::swapchain::NAME.as_ptr());
        }
        if enable_mesh_shader {
            enabled_exts.push(ash::ext::mesh_shader::NAME.as_ptr());
        }
        if enable_barycentric {
            enabled_exts.push(ash::khr::fragment_shader_barycentric::NAME.as_ptr());
        }
        if enable_shader_image_atomic_int64 {
            enabled_exts.push(ash::ext::shader_image_atomic_int64::NAME.as_ptr());
        }
        if enable_robustness2 {
            enabled_exts.push(ash::ext::robustness2::NAME.as_ptr());
        }
        if enable_device_fault {
            enabled_exts.push(ash::ext::device_fault::NAME.as_ptr());
        }
        if enable_checkpoints {
            enabled_exts.push(ash::nv::device_diagnostic_checkpoints::NAME.as_ptr());
        }
        if enable_accel_struct {
            enabled_exts.push(ash::khr::deferred_host_operations::NAME.as_ptr());
            enabled_exts.push(ash::khr::acceleration_structure::NAME.as_ptr());
        }
        if enable_ray_query {
            enabled_exts.push(ash::khr::ray_query::NAME.as_ptr());
        }
        if enable_ray_traversal_primitive_culling {
            enabled_exts.push(ash::khr::ray_tracing_pipeline::NAME.as_ptr());
        }
        if enable_maximal_reconvergence {
            enabled_exts.push(ash::khr::shader_maximal_reconvergence::NAME.as_ptr());
        }
        if enable_quad_control {
            enabled_exts.push(ash::khr::shader_quad_control::NAME.as_ptr());
        }
        if enable_float_controls2 {
            enabled_exts.push(ash::khr::shader_float_controls2::NAME.as_ptr());
        }
        if enable_image_sliced_view_of_3d {
            enabled_exts.push(ash::ext::image_sliced_view_of_3d::NAME.as_ptr());
        }
        if enable_host_image_copy {
            enabled_exts.push(ash::ext::host_image_copy::NAME.as_ptr());
        }
        if enable_low_latency2 {
            enabled_exts.push(ash::nv::low_latency2::NAME.as_ptr());
        }
        if enable_present_id {
            enabled_exts.push(ash::khr::present_id::NAME.as_ptr());
        }
        if enable_present_wait {
            enabled_exts.push(ash::khr::present_wait::NAME.as_ptr());
        }
        if enable_present_id2 {
            enabled_exts.push(KHR_PRESENT_ID2_NAME.as_ptr());
        }
        if enable_present_wait2 {
            enabled_exts.push(KHR_PRESENT_WAIT2_NAME.as_ptr());
        }
        if enable_optical_flow {
            enabled_exts.push(ash::nv::optical_flow::NAME.as_ptr());
        }

        let mut enable11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(feat11.storage_buffer16_bit_access == vk::TRUE)
            .uniform_and_storage_buffer16_bit_access(
                feat11.uniform_and_storage_buffer16_bit_access == vk::TRUE,
            )
            .shader_draw_parameters(feat11.shader_draw_parameters == vk::TRUE);
        let mut enable12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .timeline_semaphore(true)
            .draw_indirect_count(feat12.draw_indirect_count == vk::TRUE)
            .scalar_block_layout(feat12.scalar_block_layout == vk::TRUE)
            .shader_float16(feat12.shader_float16 == vk::TRUE)
            .shader_int8(feat12.shader_int8 == vk::TRUE)
            .storage_buffer8_bit_access(feat12.storage_buffer8_bit_access == vk::TRUE)
            .uniform_and_storage_buffer8_bit_access(
                feat12.uniform_and_storage_buffer8_bit_access == vk::TRUE,
            )
            .vulkan_memory_model(feat12.vulkan_memory_model == vk::TRUE)
            .vulkan_memory_model_device_scope(feat12.vulkan_memory_model_device_scope == vk::TRUE)
            .subgroup_broadcast_dynamic_id(feat12.subgroup_broadcast_dynamic_id == vk::TRUE)
            .shader_subgroup_extended_types(feat12.shader_subgroup_extended_types == vk::TRUE)
            .shader_output_viewport_index(feat12.shader_output_viewport_index == vk::TRUE)
            .shader_output_layer(feat12.shader_output_layer == vk::TRUE)
            .descriptor_indexing(feat12.descriptor_indexing == vk::TRUE)
            .runtime_descriptor_array(feat12.runtime_descriptor_array == vk::TRUE)
            .descriptor_binding_partially_bound(feat12.descriptor_binding_partially_bound == vk::TRUE)
            .descriptor_binding_variable_descriptor_count(
                feat12.descriptor_binding_variable_descriptor_count == vk::TRUE,
            )
            .shader_uniform_buffer_array_non_uniform_indexing(
                feat12.shader_uniform_buffer_array_non_uniform_indexing == vk::TRUE,
            )
            .shader_sampled_image_array_non_uniform_indexing(
                feat12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE,
            )
            .shader_storage_buffer_array_non_uniform_indexing(
                feat12.shader_storage_buffer_array_non_uniform_indexing == vk::TRUE,
            )
            .shader_storage_image_array_non_uniform_indexing(
                feat12.shader_storage_image_array_non_uniform_indexing == vk::TRUE,
            )
            .shader_uniform_texel_buffer_array_non_uniform_indexing(
                feat12.shader_uniform_texel_buffer_array_non_uniform_indexing == vk::TRUE,
            )
            .shader_storage_texel_buffer_array_non_uniform_indexing(
                feat12.shader_storage_texel_buffer_array_non_uniform_indexing == vk::TRUE,
            );
        let mut enable13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(feat13.synchronization2 == vk::TRUE)
            .shader_demote_to_helper_invocation(feat13.shader_demote_to_helper_invocation == vk::TRUE)
            .shader_integer_dot_product(feat13.shader_integer_dot_product == vk::TRUE)
            .maintenance4(feat13.maintenance4 == vk::TRUE)
            .subgroup_size_control(feat13.subgroup_size_control == vk::TRUE)
            .compute_full_subgroups(feat13.compute_full_subgroups == vk::TRUE);
        let mut enable_desc_buf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default()
            .descriptor_buffer(true);
        let mut enable_mutable = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default()
            .mutable_descriptor_type(true);
        let mut enable_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
            .mesh_shader(true)
            .task_shader(feat_mesh.task_shader == vk::TRUE);
        let mut enable_bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default()
            .fragment_shader_barycentric(true);
        let mut enable_img_atomic_i64 =
            vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default()
                .shader_image_int64_atomics(true)
                .sparse_image_int64_atomics(
                    feat_img_atomic_i64.sparse_image_int64_atomics == vk::TRUE,
                );
        let mut enable_robust2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
            .robust_buffer_access2(feat_robust2.robust_buffer_access2 == vk::TRUE)
            .robust_image_access2(feat_robust2.robust_image_access2 == vk::TRUE)
            .null_descriptor(feat_robust2.null_descriptor == vk::TRUE);
        let mut enable_accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
            .acceleration_structure(true)
            .descriptor_binding_acceleration_structure_update_after_bind(
                feat_accel.descriptor_binding_acceleration_structure_update_after_bind == vk::TRUE,
            );
        let mut enable_rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        let mut enable_rt_pipeline = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default()
            .ray_tracing_pipeline(feat_rt_pipeline.ray_tracing_pipeline == vk::TRUE)
            .ray_traversal_primitive_culling(
                feat_rt_pipeline.ray_traversal_primitive_culling == vk::TRUE,
            );
        let mut enable_max_reconv =
            vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default()
                .shader_maximal_reconvergence(true);
        let mut enable_quad_ctrl = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default()
            .shader_quad_control(true);
        let mut enable_float_ctrl2 = vk::PhysicalDeviceShaderFloatControls2FeaturesKHR::default()
            .shader_float_controls2(true);
        let mut enable_sliced_3d = vk::PhysicalDeviceImageSlicedViewOf3DFeaturesEXT::default()
            .image_sliced_view_of3_d(true);
        let mut enable_hic = vk::PhysicalDeviceHostImageCopyFeaturesEXT::default()
            .host_image_copy(true);
        let mut enable_pid = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
        let mut enable_pwait =
            vk::PhysicalDevicePresentWaitFeaturesKHR::default().present_wait(true);
        let mut enable_pid2 = PhysicalDevicePresentId2FeaturesKHR {
            present_id2: vk::TRUE,
            ..Default::default()
        };
        let mut enable_pwait2 = PhysicalDevicePresentWait2FeaturesKHR {
            present_wait2: vk::TRUE,
            ..Default::default()
        };
        let mut enable_ofa =
            vk::PhysicalDeviceOpticalFlowFeaturesNV::default().optical_flow(true);
        let base_features = vk::PhysicalDeviceFeatures::default()
            .robust_buffer_access(supported_base.robust_buffer_access == vk::TRUE)
            .multi_draw_indirect(supported_base.multi_draw_indirect == vk::TRUE)
            .independent_blend(supported_base.independent_blend == vk::TRUE)
            .dual_src_blend(supported_base.dual_src_blend == vk::TRUE)
            .geometry_shader(supported_base.geometry_shader == vk::TRUE)
            .depth_bounds(supported_base.depth_bounds == vk::TRUE)
            .depth_clamp(supported_base.depth_clamp == vk::TRUE)
            .fill_mode_non_solid(supported_base.fill_mode_non_solid == vk::TRUE)
            .sampler_anisotropy(supported_base.sampler_anisotropy == vk::TRUE)
            .fragment_stores_and_atomics(supported_base.fragment_stores_and_atomics == vk::TRUE)
            .vertex_pipeline_stores_and_atomics(
                supported_base.vertex_pipeline_stores_and_atomics == vk::TRUE,
            )
            .shader_storage_image_extended_formats(
                supported_base.shader_storage_image_extended_formats == vk::TRUE,
            )
            .shader_storage_image_read_without_format(
                supported_base.shader_storage_image_read_without_format == vk::TRUE,
            )
            .shader_storage_image_write_without_format(
                supported_base.shader_storage_image_write_without_format == vk::TRUE,
            )
            .shader_image_gather_extended(supported_base.shader_image_gather_extended == vk::TRUE)
            .shader_clip_distance(supported_base.shader_clip_distance == vk::TRUE)
            .shader_cull_distance(supported_base.shader_cull_distance == vk::TRUE)
            .shader_resource_min_lod(supported_base.shader_resource_min_lod == vk::TRUE)
            .shader_int16(supported_base.shader_int16 == vk::TRUE)
            .shader_int64(supported_base.shader_int64 == vk::TRUE)
            .shader_float64(supported_base.shader_float64 == vk::TRUE)
            .sparse_binding(
                supported_base.sparse_binding == vk::TRUE
                    && supported_base.sparse_residency_buffer == vk::TRUE
                    && qfams[graphics_queue_family as usize]
                        .queue_flags
                        .contains(vk::QueueFlags::SPARSE_BINDING),
            )
            .sparse_residency_buffer(
                supported_base.sparse_binding == vk::TRUE
                    && supported_base.sparse_residency_buffer == vk::TRUE
                    && qfams[graphics_queue_family as usize]
                        .queue_flags
                        .contains(vk::QueueFlags::SPARSE_BINDING),
            );
        let enable_sparse_buffer = base_features.sparse_binding == vk::TRUE
            && base_features.sparse_residency_buffer == vk::TRUE;

        let mut dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&enabled_exts)
            .enabled_features(&base_features)
            .push_next(&mut enable11)
            .push_next(&mut enable12)
            .push_next(&mut enable13);
        if has_descriptor_buffer {
            dev_info = dev_info.push_next(&mut enable_desc_buf);
        }
        if has_mutable_descriptor_type {
            dev_info = dev_info.push_next(&mut enable_mutable);
        }
        if enable_mesh_shader {
            dev_info = dev_info.push_next(&mut enable_mesh);
        }
        if enable_barycentric {
            dev_info = dev_info.push_next(&mut enable_bary);
        }
        if enable_shader_image_atomic_int64 {
            dev_info = dev_info.push_next(&mut enable_img_atomic_i64);
        }
        if enable_robustness2 {
            dev_info = dev_info.push_next(&mut enable_robust2);
        }
        let mut enable_fault = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
        if enable_device_fault {
            dev_info = dev_info.push_next(&mut enable_fault);
        }
        if enable_accel_struct {
            dev_info = dev_info.push_next(&mut enable_accel);
        }
        if enable_ray_query {
            dev_info = dev_info.push_next(&mut enable_rq);
        }
        if enable_ray_traversal_primitive_culling {
            dev_info = dev_info.push_next(&mut enable_rt_pipeline);
        }
        if enable_maximal_reconvergence {
            dev_info = dev_info.push_next(&mut enable_max_reconv);
        }
        if enable_quad_control {
            dev_info = dev_info.push_next(&mut enable_quad_ctrl);
        }
        if enable_float_controls2 {
            dev_info = dev_info.push_next(&mut enable_float_ctrl2);
        }
        if enable_image_sliced_view_of_3d {
            dev_info = dev_info.push_next(&mut enable_sliced_3d);
        }
        if enable_host_image_copy {
            dev_info = dev_info.push_next(&mut enable_hic);
        }
        if enable_present_id {
            dev_info = dev_info.push_next(&mut enable_pid);
        }
        if enable_present_wait {
            dev_info = dev_info.push_next(&mut enable_pwait);
        }
        if enable_optical_flow {
            dev_info = dev_info.push_next(&mut enable_ofa);
        }
        if enable_present_id2 {
            enable_pid2.p_next = dev_info.p_next.cast_mut();
            dev_info.p_next = (&enable_pid2 as *const PhysicalDevicePresentId2FeaturesKHR).cast();
        }
        if enable_present_wait2 {
            enable_pwait2.p_next = dev_info.p_next.cast_mut();
            dev_info.p_next = (&enable_pwait2 as *const PhysicalDevicePresentWait2FeaturesKHR).cast();
        }

        let device = unsafe {
            instance
                .create_device(physical_device, &dev_info, None)
                .context("vkCreateDevice failed")?
        };
        let ext_memory_host = ash::ext::external_memory_host::Device::new(&instance, &device);
        let ext_descriptor_buffer = has_descriptor_buffer
            .then(|| ash::ext::descriptor_buffer::Device::new(&instance, &device));
        let ext_mesh_shader = enable_mesh_shader
            .then(|| ash::ext::mesh_shader::Device::new(&instance, &device));
        let ext_acceleration_structure = enable_accel_struct
            .then(|| ash::khr::acceleration_structure::Device::new(&instance, &device));
        let ext_host_image_copy = enable_host_image_copy
            .then(|| ash::ext::host_image_copy::Device::new(&instance, &device));
        let ext_device_fault =
            enable_device_fault.then(|| ash::ext::device_fault::Device::new(&instance, &device));
        let ext_checkpoints = enable_checkpoints
            .then(|| ash::nv::device_diagnostic_checkpoints::Device::new(&instance, &device));
        let ext_low_latency2 = enable_low_latency2
            .then(|| ash::nv::low_latency2::Device::new(&instance, &device));
        let ext_present_wait = enable_present_wait
            .then(|| ash::khr::present_wait::Device::new(&instance, &device));
        let ext_present_wait2 = if enable_present_wait2 {
            PresentWait2Device::load(&instance, &device)
        } else {
            None
        };
        let ext_optical_flow_instance = enable_optical_flow
            .then(|| ash::nv::optical_flow::Instance::new(&entry, &instance));
        let ext_optical_flow = enable_optical_flow
            .then(|| ash::nv::optical_flow::Device::new(&instance, &device));

        let graphics_queue = unsafe { device.get_device_queue(graphics_queue_family, 0) };
        let compute_queue = graphics_queue;
        let transfer_queue = transfer_queue_family
            .map(|fam| Mutex::new(unsafe { device.get_device_queue(fam, 0) }));
        let async_compute_queue = async_compute_queue_family
            .map(|fam| Mutex::new(unsafe { device.get_device_queue(fam, 0) }));
        let optical_flow_queue = optical_flow_queue_family
            .map(|fam| Mutex::new(unsafe { device.get_device_queue(fam, 0) }));
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };

        let accel_desc_size = if enable_accel_struct {
            desc_buf_props.acceleration_structure_descriptor_size
        } else {
            0
        };
        let max_resource_descriptor_size = [
            desc_buf_props.storage_buffer_descriptor_size,
            desc_buf_props.uniform_buffer_descriptor_size,
            desc_buf_props.sampled_image_descriptor_size,
            desc_buf_props.storage_image_descriptor_size,
            desc_buf_props.uniform_texel_buffer_descriptor_size,
            desc_buf_props.storage_texel_buffer_descriptor_size,
            accel_desc_size,
        ]
        .into_iter()
        .max()
        .unwrap_or(0);

        let optical_flow_caps = if enable_optical_flow {
            OpticalFlowCapabilities {
                supported_output_grid_sizes: ofa_props.supported_output_grid_sizes,
                supported_hint_grid_sizes: ofa_props.supported_hint_grid_sizes,
                hint_supported: ofa_props.hint_supported == vk::TRUE,
                cost_supported: ofa_props.cost_supported == vk::TRUE,
                bidirectional_flow_supported: ofa_props.bidirectional_flow_supported == vk::TRUE,
                global_flow_supported: ofa_props.global_flow_supported == vk::TRUE,
                min_width: ofa_props.min_width,
                min_height: ofa_props.min_height,
                max_width: ofa_props.max_width,
                max_height: ofa_props.max_height,
                max_num_regions_of_interest: ofa_props.max_num_regions_of_interest,
            }
        } else {
            OpticalFlowCapabilities::default()
        };

        let has_present_wait2 = ext_present_wait2.is_some();
        let caps = DeviceCapabilities {
            device_name,
            api_version: props.api_version,
            max_push_constants_size: props.limits.max_push_constants_size,
            timestamp_period_ns: props.limits.timestamp_period,
            min_imported_host_pointer_alignment: host_mem_props.min_imported_host_pointer_alignment,
            descriptor_buffer_offset_alignment: desc_buf_props.descriptor_buffer_offset_alignment,
            max_resource_descriptor_size,
            storage_buffer_descriptor_size: desc_buf_props.storage_buffer_descriptor_size,
            uniform_buffer_descriptor_size: desc_buf_props.uniform_buffer_descriptor_size,
            sampled_image_descriptor_size: desc_buf_props.sampled_image_descriptor_size,
            storage_image_descriptor_size: desc_buf_props.storage_image_descriptor_size,
            uniform_texel_buffer_descriptor_size: desc_buf_props
                .uniform_texel_buffer_descriptor_size,
            storage_texel_buffer_descriptor_size: desc_buf_props
                .storage_texel_buffer_descriptor_size,
            acceleration_structure_descriptor_size: accel_desc_size,
            sampler_descriptor_size: desc_buf_props.sampler_descriptor_size,
            min_acceleration_structure_scratch_offset_alignment: accel_props
                .min_acceleration_structure_scratch_offset_alignment
                .max(256),
            has_external_memory_host,
            has_buffer_device_address: true,
            has_descriptor_buffer,
            has_descriptor_indexing: feat12.descriptor_indexing == vk::TRUE,
            has_mutable_descriptor_type,
            has_null_descriptor: enable_null_descriptor,
            has_dynamic_rendering: true,
            has_timeline_semaphore: true,
            has_mesh_shader: enable_mesh_shader,
            has_fragment_shader_barycentric: enable_barycentric,
            has_shader_image_atomic_int64: enable_shader_image_atomic_int64,
            has_acceleration_structure: enable_accel_struct,
            has_ray_query: enable_ray_query,
            has_ray_traversal_primitive_culling: enable_ray_traversal_primitive_culling,
            has_push_descriptor,
            has_swapchain,
            has_xlib_surface,
            has_wayland_surface,
            has_win32_surface,
            has_maximal_reconvergence: enable_maximal_reconvergence,
            has_quad_control: enable_quad_control,
            has_float_controls2: enable_float_controls2,
            has_image_sliced_view_of_3d: enable_image_sliced_view_of_3d,
            has_sparse_buffer: enable_sparse_buffer,
            has_host_image_copy: enable_host_image_copy,
            host_copy_identical_memory_type_requirements: enable_host_image_copy
                && hic_props.identical_memory_type_requirements == vk::TRUE,
            host_copy_src_layouts,
            host_copy_dst_layouts,
            has_low_latency2: enable_low_latency2,
            has_present_id: enable_present_id,
            has_present_wait: enable_present_wait,
            has_present_wait2,
            has_optical_flow: enable_optical_flow,
            optical_flow: optical_flow_caps,
            has_dedicated_transfer_queue: transfer_queue.is_some(),
            has_dedicated_async_compute_queue: async_compute_queue.is_some(),
            has_dedicated_optical_flow_queue: optical_flow_queue.is_some(),
            subgroup_min_size,
            subgroup_max_size,
        };

        let vram = VramAllocator::new(DEFAULT_BLOCK_SIZE, props.limits.buffer_image_granularity);

        let dev = Arc::new(Self {
            entry,
            instance,
            physical_device,
            device,
            ext_memory_host,
            ext_descriptor_buffer,
            ext_mesh_shader,
            ext_acceleration_structure,
            ext_host_image_copy,
            ext_device_fault,
            ext_checkpoints,
            ext_low_latency2,
            ext_present_wait,
            ext_present_wait2,
            ext_optical_flow_instance,
            ext_optical_flow,
            compute_queue_family,
            compute_queue,
            graphics_queue_family,
            graphics_queue,
            transfer_queue_family,
            transfer_queue,
            async_compute_queue_family,
            async_compute_queue,
            optical_flow_queue_family,
            optical_flow_queue,
            graphics_queue_lock: Mutex::new(()),
            device_id: NEXT_DEVICE_ID.fetch_add(1, Ordering::Relaxed),
            pipeline_layout_cache: Mutex::new(HashMap::new()),
            format_features_fast: (0..FORMAT_FEATURE_FAST_TABLE_LEN)
                .map(|_| AtomicU64::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            format_features_ext: RwLock::new(HashMap::new()),
            memory_properties,
            vram,
            caps,
        });

        crate::shader::set_default_compile_caps(dev.shader_compile_caps());
        tracing::info!(
            device = %dev.caps.device_name,
            graphics_fam = dev.graphics_queue_family,
            transfer_fam = ?dev.transfer_queue_family,
            async_compute_fam = ?dev.async_compute_queue_family,
            optical_flow_fam = ?dev.optical_flow_queue_family,
            host_image_copy = dev.caps.has_host_image_copy,
            low_latency2 = dev.caps.has_low_latency2,
            present_wait = dev.caps.has_present_wait,
            present_wait2 = dev.caps.has_present_wait2,
            optical_flow = dev.caps.has_optical_flow,
            subgroup_min = dev.caps.subgroup_min_size,
            subgroup_max = dev.caps.subgroup_max_size,
            "[victory-vulkan] device queues and next-gen capabilities"
        );

        Ok(dev)
    }

    pub fn supports_maximal_reconvergence(&self) -> bool {
        self.caps.has_maximal_reconvergence
    }

    pub fn supports_quad_control(&self) -> bool {
        self.caps.has_quad_control
    }

    pub fn supports_float_controls2(&self) -> bool {
        self.caps.has_float_controls2
    }

    pub fn supports_image_sliced_view_of_3d(&self) -> bool {
        self.caps.has_image_sliced_view_of_3d
    }

    pub fn supports_host_image_copy(&self) -> bool {
        self.caps.has_host_image_copy && self.ext_host_image_copy.is_some()
    }

    pub fn supports_low_latency2(&self) -> bool {
        self.caps.has_low_latency2 && self.ext_low_latency2.is_some()
    }

    pub fn supports_present_wait(&self) -> bool {
        self.caps.has_present_wait && self.ext_present_wait.is_some()
    }

    pub fn supports_present_wait2(&self) -> bool {
        self.caps.has_present_wait2 && self.ext_present_wait2.is_some()
    }

    pub fn supports_optical_flow(&self) -> bool {
        self.caps.has_optical_flow
            && self.ext_optical_flow.is_some()
            && self.optical_flow_queue.is_some()
            && self.optical_flow_queue_family.is_some()
    }

    /// Returns cached `optimal_tiling_features` from `vkGetPhysicalDeviceFormatProperties`
    /// for `format`.
    ///
    /// Standard Vulkan format enum values (`0..256`) are served by a single relaxed atomic
    /// load with zero locks and zero FFI calls after first query; extended format enum values
    /// fall back to an `RwLock<HashMap>`.
    pub fn format_optimal_tiling_features(&self, format: vk::Format) -> vk::FormatFeatureFlags {
        let raw = format.as_raw();
        if let Ok(idx) = usize::try_from(raw)
            && let Some(slot) = self.format_features_fast.get(idx)
        {
            let cached = slot.load(Ordering::Relaxed);
            if cached != 0 {
                return vk::FormatFeatureFlags::from_raw(cached as u32);
            }
            let feat = unsafe {
                self.instance
                    .get_physical_device_format_properties(self.physical_device, format)
            }
            .optimal_tiling_features;
            slot.store(
                u64::from(feat.as_raw()) | FORMAT_FEATURE_CACHED_BIT,
                Ordering::Relaxed,
            );
            return feat;
        }
        {
            let guard = self
                .format_features_ext
                .read()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(&feat) = guard.get(&format) {
                return feat;
            }
        }
        let feat = unsafe {
            self.instance
                .get_physical_device_format_properties(self.physical_device, format)
        }
        .optimal_tiling_features;
        let mut guard = self
            .format_features_ext
            .write()
            .unwrap_or_else(|e| e.into_inner());
        guard.insert(format, feat);
        feat
    }

    /// Returns the number of live deduplicated canonical `VkPipelineLayout` entries
    /// currently referenced by active `VulkanPipeline`s on this device.
    pub fn cached_pipeline_layout_count(&self) -> usize {
        let cache = self
            .pipeline_layout_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        cache.values().filter(|w| w.strong_count() > 0).count()
    }

    /// Returns `true` if `format` supports optimal-tiling `VK_EXT_host_image_copy` transfers.
    pub fn format_supports_host_image_copy(&self, format: vk::Format) -> bool {
        if !self.supports_host_image_copy() {
            return false;
        }
        let mut fmt3 = vk::FormatProperties3::default();
        let mut fmt2 = vk::FormatProperties2::default().push_next(&mut fmt3);
        unsafe {
            self.instance.get_physical_device_format_properties2(
                self.physical_device,
                format,
                &mut fmt2,
            );
        }
        fmt3.optimal_tiling_features
            .contains(vk::FormatFeatureFlags2::HOST_IMAGE_TRANSFER_EXT)
    }

    /// Returns `true` if `layout` is listed in the GPU's `VK_EXT_host_image_copy` `copy_dst_layouts`.
    pub fn layout_supports_host_copy_dst(&self, layout: vk::ImageLayout) -> bool {
        self.caps.host_copy_dst_layouts.contains(&layout)
    }

    /// Returns `true` if `layout` is listed in the GPU's `VK_EXT_host_image_copy` `copy_src_layouts`.
    pub fn layout_supports_host_copy_src(&self, layout: vk::ImageLayout) -> bool {
        self.caps.host_copy_src_layouts.contains(&layout)
    }

    /// Safe wrapper for `vkGetPhysicalDeviceOpticalFlowImageFormatsNV`.
    pub fn query_optical_flow_image_formats(
        &self,
        usage: vk::OpticalFlowUsageFlagsNV,
    ) -> Result<Vec<vk::Format>> {
        let Some(ext_inst) = self.ext_optical_flow_instance.as_ref() else {
            return Ok(Vec::new());
        };
        let info = vk::OpticalFlowImageFormatInfoNV::default().usage(usage);
        let mut count = 0u32;
        unsafe {
            (ext_inst.fp().get_physical_device_optical_flow_image_formats_nv)(
                self.physical_device,
                &info,
                &mut count,
                std::ptr::null_mut(),
            )
            .result()
            .context("vkGetPhysicalDeviceOpticalFlowImageFormatsNV(count) failed")?;
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut props = vec![vk::OpticalFlowImageFormatPropertiesNV::default(); count as usize];
        unsafe {
            (ext_inst.fp().get_physical_device_optical_flow_image_formats_nv)(
                self.physical_device,
                &info,
                &mut count,
                props.as_mut_ptr(),
            )
            .result()
            .context("vkGetPhysicalDeviceOpticalFlowImageFormatsNV(list) failed")?;
        }
        props.truncate(count as usize);
        Ok(props.into_iter().map(|p| p.format).collect())
    }

    /// Safe wrapper for `vkQueueNotifyOutOfBandNV` (`VK_NV_low_latency2`), no-op when unsupported.
    pub fn queue_notify_out_of_band(
        &self,
        queue: vk::Queue,
        queue_type: vk::OutOfBandQueueTypeNV,
    ) {
        if let Some(ext) = self.ext_low_latency2.as_ref() {
            let info = vk::OutOfBandQueueTypeInfoNV::default().queue_type(queue_type);
            unsafe {
                ext.queue_notify_out_of_band(queue, &info);
            }
        }
    }

    /// Safe wrapper for `vkWaitForPresentKHR` (no-op returning `Ok(false)` when unsupported).
    ///
    /// # Safety
    /// `swapchain` must be a valid `VkSwapchainKHR` owned by this device.
    pub unsafe fn wait_for_present(
        &self,
        swapchain: vk::SwapchainKHR,
        present_id: u64,
        timeout_ns: u64,
    ) -> Result<bool> {
        if present_id == 0 {
            return Ok(false);
        }
        let Some(ext) = self.ext_present_wait.as_ref() else {
            return Ok(false);
        };
        match unsafe { ext.wait_for_present(swapchain, present_id, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(e) => Err(e).context("vkWaitForPresentKHR failed"),
        }
    }

    /// Safe wrapper for `vkWaitForPresent2KHR` (no-op returning `Ok(false)` when unsupported).
    ///
    /// # Safety
    /// `swapchain` must be a valid `VkSwapchainKHR` created with `VK_KHR_present_wait2` flags.
    pub unsafe fn wait_for_present2(
        &self,
        swapchain: vk::SwapchainKHR,
        present_id: u64,
        timeout_ns: u64,
    ) -> Result<bool> {
        if present_id == 0 {
            return Ok(false);
        }
        let Some(ext) = self.ext_present_wait2.as_ref() else {
            return Ok(false);
        };
        match unsafe { ext.wait_for_present2(swapchain, present_id, timeout_ns) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(e) => Err(e).context("vkWaitForPresent2KHR failed"),
        }
    }

    /// Submits `submits` to `self.graphics_queue` while holding `self.graphics_queue_lock`,
    /// guaranteeing thread safety when fallback transfer/compute rings share the graphics queue.
    pub(crate) fn submit_graphics_queue2(
        &self,
        submits: &[vk::SubmitInfo2<'_>],
        fence: vk::Fence,
    ) -> Result<()> {
        let _guard = self
            .graphics_queue_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        unsafe {
            self.device
                .queue_submit2(self.graphics_queue, submits, fence)
                .context("vkQueueSubmit2(graphics) failed")
        }
    }

    pub(crate) fn bind_sparse_graphics_queue(
        &self,
        binds: &[vk::BindSparseInfo<'_>],
        fence: vk::Fence,
    ) -> Result<()> {
        let _guard = self
            .graphics_queue_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        unsafe {
            self.device
                .queue_bind_sparse(self.graphics_queue, binds, fence)
                .context("vkQueueBindSparse(graphics) failed")
        }
    }

    /// Submits `submits` to the dedicated DMA transfer queue (`Fam 1`) when present,
    /// cleanly falling back to `graphics_queue` (`Fam 0`) otherwise.
    pub(crate) fn submit_transfer_queue2(
        &self,
        submits: &[vk::SubmitInfo2<'_>],
        fence: vk::Fence,
    ) -> Result<()> {
        if let Some(q_mutex) = self.transfer_queue.as_ref() {
            let queue = q_mutex.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                self.device
                    .queue_submit2(*queue, submits, fence)
                    .context("vkQueueSubmit2(transfer) failed")
            }
        } else {
            self.submit_graphics_queue2(submits, fence)
        }
    }

    /// Submits `submits` to the dedicated Async Compute queue (`Fam 2`) when present,
    /// cleanly falling back to `graphics_queue` (`Fam 0`) otherwise.
    pub(crate) fn submit_async_compute_queue2(
        &self,
        submits: &[vk::SubmitInfo2<'_>],
        fence: vk::Fence,
    ) -> Result<()> {
        if let Some(q_mutex) = self.async_compute_queue.as_ref() {
            let queue = q_mutex.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                self.device
                    .queue_submit2(*queue, submits, fence)
                    .context("vkQueueSubmit2(async_compute) failed")
            }
        } else {
            self.submit_graphics_queue2(submits, fence)
        }
    }

    /// Submits `submits` to the dedicated Hardware Optical Flow queue (`Fam 5`).
    pub(crate) fn submit_optical_flow_queue2(
        &self,
        submits: &[vk::SubmitInfo2<'_>],
        fence: vk::Fence,
    ) -> Result<()> {
        let Some(q_mutex) = self.optical_flow_queue.as_ref() else {
            bail!("Device has no dedicated VK_NV_optical_flow queue");
        };
        let queue = q_mutex.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            self.device
                .queue_submit2(*queue, submits, fence)
                .context("vkQueueSubmit2(optical_flow) failed")
        }
    }

    pub fn subgroup_size_bounds(&self) -> (u32, u32) {
        (self.caps.subgroup_min_size, self.caps.subgroup_max_size)
    }

    pub fn shader_compile_caps(&self) -> crate::shader::ShaderCompileCaps {
        crate::shader::ShaderCompileCaps {
            subgroup_min_size: self.caps.subgroup_min_size,
            subgroup_max_size: self.caps.subgroup_max_size,
            supports_maximal_reconvergence: self.caps.has_maximal_reconvergence,
            supports_quad_control: self.caps.has_quad_control,
            supports_float_controls2: self.caps.has_float_controls2,
        }
    }

    /// What the driver says of the fault that lost this device (`VK_EXT_device_fault`): its
    /// description, then the addresses it names (kind, address, precision) and its own codes.
    /// `None` without the extension, or if the driver has nothing to say. To be asked once
    /// the device is lost, not before.
    pub fn fault_report(&self) -> Option<String> {
        use std::fmt::Write as _;
        let ext = self.ext_device_fault.as_ref()?;
        let ask = ext.fp().get_device_fault_info_ext;
        let mut counts = vk::DeviceFaultCountsEXT::default();
        // SAFETY: a counts-only query; the device handle is live.
        let got = unsafe { ask(self.device.handle(), &mut counts, std::ptr::null_mut()) };
        if got != vk::Result::SUCCESS && got != vk::Result::INCOMPLETE {
            return Some(format!("no fault information ({got:?})"));
        }
        // (The vendor's binary dump is not asked for: the feature is not enabled.)
        counts.vendor_binary_size = 0;
        let mut addresses = vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
        let mut vendor = vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
        let mut info = vk::DeviceFaultInfoEXT::default();
        info.p_address_infos = if addresses.is_empty() { std::ptr::null_mut() } else { addresses.as_mut_ptr() };
        info.p_vendor_infos = if vendor.is_empty() { std::ptr::null_mut() } else { vendor.as_mut_ptr() };
        // SAFETY: the arrays are as long as the counts say.
        let got = unsafe { ask(self.device.handle(), &mut counts, &mut info) };
        if got != vk::Result::SUCCESS && got != vk::Result::INCOMPLETE {
            return Some(format!("no fault information ({got:?})"));
        }
        let text = |chars: &[std::ffi::c_char]| {
            let bytes: Vec<u8> = chars.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
            String::from_utf8_lossy(&bytes).into_owned()
        };
        let mut out = text(&info.description);
        for a in addresses.iter().take(counts.address_info_count as usize) {
            let _ = write!(
                out,
                " | {:?} at {:#x} (to {:#x}): {}",
                a.address_type,
                a.reported_address,
                a.address_precision,
                crate::addresses::said_of(a.reported_address & !a.address_precision.saturating_sub(1), a.address_precision)
            );
        }
        for v in vendor.iter().take(counts.vendor_info_count as usize) {
            let _ = write!(
                out,
                " | vendor: {} code {:#x} data {:#x}",
                text(&v.description),
                v.vendor_fault_code,
                v.vendor_fault_data
            );
        }
        Some(out)
    }

    /// The last mark (`CommandRecorder::checkpoint`) each pipeline stage of the graphics queue
    /// got to, as the driver says once the device is lost
    /// (`VK_NV_device_diagnostic_checkpoints`): the command it was at lies after the mark the
    /// end of the pipeline reached and no later than the one its start reached. Empty
    /// without the extension, or when the driver has none to give.
    pub fn checkpoints_reached(&self) -> Vec<(vk::PipelineStageFlags, u64)> {
        let Some(ext) = self.ext_checkpoints.as_ref() else {
            return Vec::new();
        };
        let _guard = self
            .graphics_queue_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let ask = ext.fp().get_queue_checkpoint_data_nv;
        let mut count = 0u32;
        // SAFETY: a count-only query on a live queue handle, serialized with queue submissions.
        unsafe { ask(self.graphics_queue, &mut count, std::ptr::null_mut()) };
        let mut data = vec![vk::CheckpointDataNV::default(); count as usize];
        if data.is_empty() {
            return Vec::new();
        }
        // SAFETY: the array is as long as the count says, and `graphics_queue_lock` is held.
        unsafe { ask(self.graphics_queue, &mut count, data.as_mut_ptr()) };
        data.iter().take(count as usize).map(|c| (c.stage, c.p_checkpoint_marker as u64)).collect()
    }

    /// Selects a `HOST_COHERENT` memory type matching `type_bits` (falling back to any matching type).
    pub fn find_host_memory_type(&self, type_bits: u32) -> Option<u32> {
        let count = self.memory_properties.memory_type_count;
        for i in 0..count {
            if (type_bits & (1u32 << i)) != 0
                && self.memory_properties.memory_types[i as usize]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            {
                return Some(i);
            }
        }
        (0..count).find(|&i| (type_bits & (1u32 << i)) != 0)
    }

    /// Selects a `DEVICE_LOCAL` VRAM memory type matching `type_bits`.
    pub fn find_device_local_memory_type(&self, type_bits: u32) -> Option<u32> {
        let count = self.memory_properties.memory_type_count;
        for i in 0..count {
            if (type_bits & (1u32 << i)) != 0
                && self.memory_properties.memory_types[i as usize]
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            {
                return Some(i);
            }
        }
        (0..count).find(|&i| (type_bits & (1u32 << i)) != 0)
    }

    /// Selects a `HOST_VISIBLE | HOST_COHERENT` memory type matching `type_bits`.
    pub fn find_host_visible_coherent_memory_type(&self, type_bits: u32) -> Option<u32> {
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let count = self.memory_properties.memory_type_count;
        for i in 0..count {
            if (type_bits & (1u32 << i)) != 0
                && self.memory_properties.memory_types[i as usize]
                    .property_flags
                    .contains(want)
            {
                return Some(i);
            }
        }
        self.find_host_memory_type(type_bits)
    }

    /// Selects a `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` memory type (CPU-cached system
    /// RAM, avoiding uncached ~20 MB/s Write-Combining stalls when the CPU reads back or diffs
    /// against mapped slabs), falling back to `HOST_VISIBLE | HOST_COHERENT`.
    pub fn find_host_visible_cached_coherent_memory_type(&self, type_bits: u32) -> Option<u32> {
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let count = self.memory_properties.memory_type_count;
        for i in 0..count {
            if (type_bits & (1u32 << i)) != 0
                && self.memory_properties.memory_types[i as usize]
                    .property_flags
                    .contains(want)
            {
                return Some(i);
            }
        }
        self.find_host_visible_coherent_memory_type(type_bits)
    }

    /// Returns the total free bytes inside pooled (non-dedicated) `VramAllocator` blocks
    /// backed by `DEVICE_LOCAL` memory types (excluding any `HOST_VISIBLE` spill blocks).
    pub fn device_local_vram_free_bytes(&self) -> u64 {
        let count = self
            .memory_properties
            .memory_type_count
            .min(self.memory_properties.memory_types.len() as u32);
        let mut total = 0u64;
        for i in 0..count {
            if self.memory_properties.memory_types[i as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            {
                total = total.saturating_add(self.vram.free_bytes_for_mem_type(i));
            }
        }
        total
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.vram.destroy_all(&self.device);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_qfam(flags: vk::QueueFlags, count: u32) -> vk::QueueFamilyProperties {
        vk::QueueFamilyProperties::default()
            .queue_flags(flags)
            .queue_count(count)
    }

    #[test]
    fn select_queue_families_matches_rtx_3070_ti_layout() {
        // Exact RTX 3070 Ti GA104 queue layout (driver 620.73.04).
        let qfams = [
            make_qfam(
                vk::QueueFlags::GRAPHICS
                    | vk::QueueFlags::COMPUTE
                    | vk::QueueFlags::TRANSFER
                    | vk::QueueFlags::SPARSE_BINDING,
                16,
            ),
            make_qfam(
                vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING,
                2,
            ),
            make_qfam(
                vk::QueueFlags::COMPUTE
                    | vk::QueueFlags::TRANSFER
                    | vk::QueueFlags::SPARSE_BINDING,
                8,
            ),
            make_qfam(
                vk::QueueFlags::TRANSFER
                    | vk::QueueFlags::SPARSE_BINDING
                    | vk::QueueFlags::VIDEO_DECODE_KHR,
                1,
            ),
            make_qfam(
                vk::QueueFlags::TRANSFER
                    | vk::QueueFlags::SPARSE_BINDING
                    | vk::QueueFlags::VIDEO_ENCODE_KHR,
                1,
            ),
            make_qfam(
                vk::QueueFlags::TRANSFER
                    | vk::QueueFlags::SPARSE_BINDING
                    | vk::QueueFlags::OPTICAL_FLOW_NV,
                1,
            ),
        ];

        let sel = select_queue_families(&qfams, true, true, true).expect("must find queues");
        assert_eq!(sel.graphics, 0);
        assert_eq!(sel.transfer, Some(1));
        assert_eq!(sel.async_compute, Some(2));
        assert_eq!(sel.optical_flow, Some(5));

        // Respect toggles independently.
        let sel_no_dma = select_queue_families(&qfams, false, true, true).unwrap();
        assert_eq!(sel_no_dma.transfer, None);
        assert_eq!(sel_no_dma.async_compute, Some(2));
        assert_eq!(sel_no_dma.optical_flow, Some(5));

        let sel_none = select_queue_families(&qfams, false, false, false).unwrap();
        assert_eq!(sel_none.graphics, 0);
        assert_eq!(sel_none.transfer, None);
        assert_eq!(sel_none.async_compute, None);
        assert_eq!(sel_none.optical_flow, None);
    }

    #[test]
    fn select_queue_families_avoids_video_and_ofa_for_dma_and_handles_single_queue_fallback() {
        let qfams_no_dma = [
            make_qfam(
                vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER,
                1,
            ),
            make_qfam(
                vk::QueueFlags::TRANSFER | vk::QueueFlags::VIDEO_DECODE_KHR,
                1,
            ),
            make_qfam(
                vk::QueueFlags::TRANSFER | vk::QueueFlags::OPTICAL_FLOW_NV,
                1,
            ),
        ];
        let sel = select_queue_families(&qfams_no_dma, true, true, true).unwrap();
        assert_eq!(sel.graphics, 0);
        assert_eq!(
            sel.transfer, None,
            "VIDEO_DECODE and OPTICAL_FLOW families must not be chosen as DMA engine"
        );
        assert_eq!(sel.async_compute, None);
        assert_eq!(sel.optical_flow, Some(2));
    }

    #[test]
    fn vulkan_device_discovers_multiqueue_and_extensions_on_live_gpu() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        assert_eq!(dev.graphics_queue_family, dev.compute_queue_family);
        assert_eq!(dev.caps.has_dedicated_transfer_queue, dev.transfer_queue.is_some());
        assert_eq!(
            dev.caps.has_dedicated_async_compute_queue,
            dev.async_compute_queue.is_some()
        );
        assert_eq!(
            dev.caps.has_dedicated_optical_flow_queue,
            dev.optical_flow_queue.is_some()
        );
        if dev.caps.has_host_image_copy {
            assert!(dev.ext_host_image_copy.is_some());
            assert!(!dev.caps.host_copy_dst_layouts.is_empty());
        }
        if dev.caps.has_optical_flow {
            assert!(dev.supports_optical_flow());
            let in_fmts = dev
                .query_optical_flow_image_formats(vk::OpticalFlowUsageFlagsNV::INPUT)
                .expect("query OFA input formats");
            let out_fmts = dev
                .query_optical_flow_image_formats(vk::OpticalFlowUsageFlagsNV::OUTPUT)
                .expect("query OFA output formats");
            assert!(!in_fmts.is_empty());
            assert!(!out_fmts.is_empty());
        }
    }

    #[test]
    fn format_optimal_tiling_features_cache_matches_vulkan_for_standard_and_extended_formats() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let test_formats = [
            vk::Format::UNDEFINED, // empty features must still set CACHED sentinel bit
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R8G8B8A8_SRGB,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::R32_UINT,
            vk::Format::D32_SFLOAT,
            vk::Format::D24_UNORM_S8_UINT,
            vk::Format::BC1_RGBA_UNORM_BLOCK,
            vk::Format::BC7_UNORM_BLOCK,
            // Extended enum values outside 0..256 (RwLock<HashMap> fallback):
            vk::Format::G8B8G8R8_422_UNORM,
            vk::Format::ASTC_4X4_SFLOAT_BLOCK,
        ];

        for fmt in test_formats {
            let expected = unsafe {
                dev.instance
                    .get_physical_device_format_properties(dev.physical_device, fmt)
            }
            .optimal_tiling_features;
            let first = dev.format_optimal_tiling_features(fmt);
            let second = dev.format_optimal_tiling_features(fmt);
            assert_eq!(first, expected, "first query mismatch for {fmt:?}");
            assert_eq!(second, expected, "cached query mismatch for {fmt:?}");
        }

        // Verify fast-path atomic sentinel is set even for UNDEFINED (empty feature flags).
        let undef_slot = dev.format_features_fast[vk::Format::UNDEFINED.as_raw() as usize]
            .load(Ordering::Relaxed);
        assert_ne!(undef_slot, 0, "UNDEFINED must be marked cached via sentinel bit");
        assert_eq!(
            vk::FormatFeatureFlags::from_raw(undef_slot as u32),
            vk::FormatFeatureFlags::empty()
        );

        // Verify extended formats populated the RwLock<HashMap> fallback table.
        let ext = dev.format_features_ext.read().unwrap();
        assert!(ext.contains_key(&vk::Format::G8B8G8R8_422_UNORM));
        assert!(ext.contains_key(&vk::Format::ASTC_4X4_SFLOAT_BLOCK));
    }

    #[test]
    fn device_local_vram_free_bytes_excludes_host_visible_spill_blocks() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let Some(dev_mt) = dev.find_device_local_memory_type(u32::MAX) else {
            return;
        };
        assert_eq!(dev.device_local_vram_free_bytes(), 0);

        let dev_alloc = dev
            .vram
            .allocate(&dev.device, dev_mt, 1 << 20, 4096)
            .expect("DEVICE_LOCAL pooled alloc");
        let after_dev_alloc = dev.device_local_vram_free_bytes();
        assert_eq!(after_dev_alloc, DEFAULT_BLOCK_SIZE - (1 << 20));
        assert_eq!(after_dev_alloc, dev.vram.free_bytes_for_mem_type(dev_mt));

        // Allocate a HOST_VISIBLE (non-DEVICE_LOCAL) spill block: must NOT be counted as free VRAM!
        let host_only_mt = (0..dev.memory_properties.memory_type_count).find(|&i| {
            let flags = dev.memory_properties.memory_types[i as usize].property_flags;
            flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                && !flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        });
        if let Some(hmt) = host_only_mt {
            let host_alloc = dev
                .vram
                .allocate(&dev.device, hmt, 1 << 20, 4096)
                .expect("HOST_VISIBLE spill pooled alloc");
            assert_eq!(
                dev.vram.free_bytes_for_mem_type(hmt),
                DEFAULT_BLOCK_SIZE - (1 << 20)
            );
            assert_eq!(
                dev.device_local_vram_free_bytes(),
                after_dev_alloc,
                "HOST_VISIBLE spill blocks must never be counted in device_local_vram_free_bytes"
            );
            dev.vram.free(&dev.device, host_alloc);
        }

        dev.vram.free(&dev.device, dev_alloc);
        assert_eq!(dev.device_local_vram_free_bytes(), DEFAULT_BLOCK_SIZE);
    }
}
