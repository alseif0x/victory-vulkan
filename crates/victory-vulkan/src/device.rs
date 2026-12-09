//! Vulkan 1.3/1.4 instance and logical device setup for native zero-copy + BDA execution.

use std::ffi::{CStr, CString};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::vram::{DEFAULT_BLOCK_SIZE, VramAllocator};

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
    pub has_dynamic_rendering: bool,
    pub has_timeline_semaphore: bool,
    pub has_mesh_shader: bool,
    pub has_fragment_shader_barycentric: bool,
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
    pub compute_queue_family: u32,
    pub compute_queue: vk::Queue,
    pub graphics_queue_family: u32,
    pub graphics_queue: vk::Queue,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub vram: VramAllocator,
    pub caps: DeviceCapabilities,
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
        let has_xlib_surface = has_surface && has_inst_ext(ash::khr::xlib_surface::NAME);
        let has_wayland_surface = has_surface && has_inst_ext(ash::khr::wayland_surface::NAME);
        let has_win32_surface = has_surface && has_inst_ext(ash::khr::win32_surface::NAME);

        let mut enabled_inst_exts: Vec<*const i8> = Vec::new();
        if has_surface {
            enabled_inst_exts.push(ash::khr::surface::NAME.as_ptr());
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

        if !has_external_memory_host {
            bail!("GPU '{device_name}' lacks required VK_EXT_external_memory_host");
        }

        // Query host-pointer alignment, subgroup bounds, descriptor buffer, and acceleration structure properties.
        let mut host_mem_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut subgroup_size_ctrl_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut desc_buf_props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut accel_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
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
        unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };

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

        // Query Vulkan 1.0 + 1.1 + 1.2 + 1.3 + Mesh Shader + Ray Tracing + 1.4/ext features.
        let mut feat11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut feat12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut feat13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut feat_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut feat_bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        let mut feat_robust2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut feat_accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut feat_ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        let mut feat_rt_pipeline = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default();
        let mut feat_max_reconv =
            vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
        let mut feat_quad_ctrl = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default();
        let mut feat_float_ctrl2 = vk::PhysicalDeviceShaderFloatControls2FeaturesKHR::default();
        let mut feat_sliced_3d = vk::PhysicalDeviceImageSlicedViewOf3DFeaturesEXT::default();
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
            unsafe { instance.get_physical_device_features2(physical_device, &mut feat2) };
            feat2.features
        };
        let enable_mesh_shader = has_mesh_shader && feat_mesh.mesh_shader == vk::TRUE;
        let enable_barycentric =
            has_fragment_shader_barycentric && feat_bary.fragment_shader_barycentric == vk::TRUE;
        let enable_robustness2 = has_robustness2
            && (feat_robust2.robust_buffer_access2 == vk::TRUE
                || feat_robust2.robust_image_access2 == vk::TRUE
                || feat_robust2.null_descriptor == vk::TRUE);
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

        if feat12.buffer_device_address == vk::FALSE {
            bail!("GPU '{device_name}' lacks required bufferDeviceAddress");
        }
        if feat12.timeline_semaphore == vk::FALSE {
            bail!("GPU '{device_name}' lacks required timelineSemaphore");
        }
        if feat13.dynamic_rendering == vk::FALSE {
            bail!("GPU '{device_name}' lacks required dynamicRendering");
        }

        // Queue families: graphics+compute queue.
        let qfams = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let graphics_queue_family = qfams
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
            .context("No graphics+compute queue family found")? as u32;
        let compute_queue_family = graphics_queue_family;

        let priorities = [1.0f32];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(graphics_queue_family)
            .queue_priorities(&priorities)];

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
        if enable_robustness2 {
            enabled_exts.push(ash::ext::robustness2::NAME.as_ptr());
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
        if enable_robustness2 {
            dev_info = dev_info.push_next(&mut enable_robust2);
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
        let graphics_queue = unsafe { device.get_device_queue(graphics_queue_family, 0) };
        let compute_queue = graphics_queue;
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
            has_dynamic_rendering: true,
            has_timeline_semaphore: true,
            has_mesh_shader: enable_mesh_shader,
            has_fragment_shader_barycentric: enable_barycentric,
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
            compute_queue_family,
            compute_queue,
            graphics_queue_family,
            graphics_queue,
            memory_properties,
            vram,
            caps,
        });

        crate::shader::set_default_compile_caps(dev.shader_compile_caps());
        tracing::info!(
            device = %dev.caps.device_name,
            subgroup_min = dev.caps.subgroup_min_size,
            subgroup_max = dev.caps.subgroup_max_size,
            maximal_reconvergence = dev.caps.has_maximal_reconvergence,
            quad_control = dev.caps.has_quad_control,
            float_controls2 = dev.caps.has_float_controls2,
            image_sliced_view_of_3d = dev.caps.has_image_sliced_view_of_3d,
            "[victory-vulkan] device shader/view features"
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
