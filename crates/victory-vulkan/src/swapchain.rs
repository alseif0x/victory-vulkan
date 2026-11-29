//! Native Linux X11 (`VK_KHR_xlib_surface`) and Wayland (`VK_KHR_wayland_surface`)
//! `VK_KHR_swapchain` presentation using `VK_KHR_dynamic_rendering` (zero `VkRenderPass`).

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::cmd::MeshDrawParams;
use crate::device::VulkanDevice;
use crate::sync::TimelineFence;

/// Native Vulkan swapchain presenting directly to an X11 or Wayland surface.
pub struct VulkanSwapchain {
    dev: Arc<VulkanDevice>,
    khr_surface: ash::khr::surface::Instance,
    khr_swapchain: ash::khr::swapchain::Device,
    pub surface: vk::SurfaceKHR,
    pub swapchain: vk::SwapchainKHR,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub images: Vec<vk::Image>,
    pub views: Vec<vk::ImageView>,
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    image_available: vk::Semaphore,
    render_finished: vk::Semaphore,
    fence: TimelineFence,
}

impl VulkanSwapchain {
    /// Creates a `VK_KHR_swapchain` targeting an existing X11 `Display*` + `Window`.
    ///
    /// # Safety
    /// `dpy` must be a valid open Xlib `Display*` and `window` a valid X11 `Window`
    /// that outlives the returned `VulkanSwapchain`.
    pub unsafe fn from_xlib(
        dev: Arc<VulkanDevice>,
        dpy: *mut vk::Display,
        window: vk::Window,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        if !dev.caps.has_xlib_surface || !dev.caps.has_swapchain {
            bail!("Device/instance lacks VK_KHR_xlib_surface or VK_KHR_swapchain");
        }
        let xlib = ash::khr::xlib_surface::Instance::new(&dev.entry, &dev.instance);
        let create_info = vk::XlibSurfaceCreateInfoKHR::default()
            .dpy(dpy)
            .window(window);
        let surface = unsafe {
            xlib.create_xlib_surface(&create_info, None)
                .context("vkCreateXlibSurfaceKHR failed")?
        };
        Self::from_surface(dev, surface, width, height)
    }

    /// Creates a `VK_KHR_swapchain` targeting an existing Wayland `wl_display*` + `wl_surface*`.
    ///
    /// # Safety
    /// `display` and `wl_surface` must be valid Wayland pointers outliving the swapchain.
    pub unsafe fn from_wayland(
        dev: Arc<VulkanDevice>,
        display: *mut vk::wl_display,
        wl_surface: *mut vk::wl_surface,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        if !dev.caps.has_wayland_surface || !dev.caps.has_swapchain {
            bail!("Device/instance lacks VK_KHR_wayland_surface or VK_KHR_swapchain");
        }
        let wayland = ash::khr::wayland_surface::Instance::new(&dev.entry, &dev.instance);
        let create_info = vk::WaylandSurfaceCreateInfoKHR::default()
            .display(display)
            .surface(wl_surface);
        let surface = unsafe {
            wayland
                .create_wayland_surface(&create_info, None)
                .context("vkCreateWaylandSurfaceKHR failed")?
        };
        Self::from_surface(dev, surface, width, height)
    }

    /// Creates a `VK_KHR_swapchain` targeting an existing Win32 `HINSTANCE` + `HWND`
    /// (works on native Windows and under Wine/Proton `winevulkan`).
    ///
    /// # Safety
    /// `hinstance` and `hwnd` must be valid Win32 handles outliving the swapchain.
    pub unsafe fn from_win32(
        dev: Arc<VulkanDevice>,
        hinstance: vk::HINSTANCE,
        hwnd: vk::HWND,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        if !dev.caps.has_win32_surface || !dev.caps.has_swapchain {
            bail!("Device/instance lacks VK_KHR_win32_surface or VK_KHR_swapchain");
        }
        let win32 = ash::khr::win32_surface::Instance::new(&dev.entry, &dev.instance);
        let create_info = vk::Win32SurfaceCreateInfoKHR::default()
            .hinstance(hinstance)
            .hwnd(hwnd);
        let surface = unsafe {
            win32
                .create_win32_surface(&create_info, None)
                .context("vkCreateWin32SurfaceKHR failed")?
        };
        Self::from_surface(dev, surface, width, height)
    }

    fn from_surface(
        dev: Arc<VulkanDevice>,
        surface: vk::SurfaceKHR,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let khr_surface = ash::khr::surface::Instance::new(&dev.entry, &dev.instance);
        let khr_swapchain = ash::khr::swapchain::Device::new(&dev.instance, &dev.device);

        let supported = unsafe {
            khr_surface
                .get_physical_device_surface_support(
                    dev.physical_device,
                    dev.graphics_queue_family,
                    surface,
                )
                .context("vkGetPhysicalDeviceSurfaceSupportKHR failed")?
        };
        if !supported {
            unsafe { khr_surface.destroy_surface(surface, None) };
            bail!("Graphics queue family does not support presentation to this surface");
        }

        let surf_caps = unsafe {
            khr_surface
                .get_physical_device_surface_capabilities(dev.physical_device, surface)
                .context("vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed")?
        };
        let formats = unsafe {
            khr_surface
                .get_physical_device_surface_formats(dev.physical_device, surface)
                .context("vkGetPhysicalDeviceSurfaceFormatsKHR failed")?
        };
        let modes = unsafe {
            khr_surface
                .get_physical_device_surface_present_modes(dev.physical_device, surface)
                .context("vkGetPhysicalDeviceSurfacePresentModesKHR failed")?
        };

        let surface_format = formats
            .iter()
            .copied()
            .find(|f| {
                (f.format == vk::Format::B8G8R8A8_UNORM || f.format == vk::Format::R8G8B8A8_UNORM)
                    && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
            .or_else(|| formats.first().copied())
            .context("Surface reported no supported formats")?;

        let present_mode = if modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else if modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
            vk::PresentModeKHR::IMMEDIATE
        } else {
            vk::PresentModeKHR::FIFO
        };

        let extent = if surf_caps.current_extent.width != u32::MAX {
            surf_caps.current_extent
        } else {
            vk::Extent2D {
                width: width.clamp(surf_caps.min_image_extent.width, surf_caps.max_image_extent.width),
                height: height.clamp(
                    surf_caps.min_image_extent.height,
                    surf_caps.max_image_extent.height,
                ),
            }
        };

        let mut image_count = surf_caps.min_image_count.saturating_add(1).max(2);
        if surf_caps.max_image_count > 0 && image_count > surf_caps.max_image_count {
            image_count = surf_caps.max_image_count;
        }

        let sc_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(image_count)
            .image_format(surface_format.format)
            .image_color_space(surface_format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(surf_caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .clipped(true);

        let swapchain = match unsafe { khr_swapchain.create_swapchain(&sc_info, None) } {
            Ok(sc) => sc,
            Err(e) => {
                unsafe { khr_surface.destroy_surface(surface, None) };
                return Err(e).context("vkCreateSwapchainKHR failed");
            }
        };

        let images = unsafe { khr_swapchain.get_swapchain_images(swapchain)? };
        let mut views = Vec::with_capacity(images.len());
        for &img in &images {
            let view_info = vk::ImageViewCreateInfo::default()
                .image(img)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(surface_format.format)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1),
                );
            let view = unsafe { dev.device.create_image_view(&view_info, None)? };
            views.push(view);
        }

        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(dev.graphics_queue_family);
        let cmd_pool = unsafe { dev.device.create_command_pool(&pool_info, None)? };
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { dev.device.allocate_command_buffers(&alloc_info)?[0] };

        let sem_info = vk::SemaphoreCreateInfo::default();
        let image_available = unsafe { dev.device.create_semaphore(&sem_info, None)? };
        let render_finished = unsafe { dev.device.create_semaphore(&sem_info, None)? };
        let fence = TimelineFence::new(dev.clone(), 0)?;

        Ok(Self {
            dev,
            khr_surface,
            khr_swapchain,
            surface,
            swapchain,
            format: surface_format.format,
            extent,
            images,
            views,
            cmd_pool,
            cmd,
            image_available,
            render_finished,
            fence,
        })
    }

    /// Acquires the next swapchain image, renders a `VK_EXT_mesh_shader` pass via
    /// `VK_KHR_dynamic_rendering` (zero `VkRenderPass`), and presents it via `vkQueuePresentKHR`.
    pub fn present_mesh_frame(&mut self, draw: &MeshDrawParams<'_>) -> Result<u32> {
        let Some(ext_mesh) = self.dev.ext_mesh_shader.as_ref() else {
            bail!("Device does not support VK_EXT_mesh_shader");
        };
        let (image_index, _suboptimal) = unsafe {
            self.khr_swapchain
                .acquire_next_image(
                    self.swapchain,
                    u64::MAX,
                    self.image_available,
                    vk::Fence::null(),
                )
                .context("vkAcquireNextImageKHR failed")?
        };

        let image = self.images[image_index as usize];
        let view = self.views[image_index as usize];
        let d = &self.dev.device;
        let signal_val = self.fence.reserve_signal();
        let subresource = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);

        unsafe {
            d.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            d.begin_command_buffer(self.cmd, &begin)?;

            let to_color = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(image)
                .subresource_range(subresource);
            let dep_color =
                vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_color));
            d.cmd_pipeline_barrier2(self.cmd, &dep_color);

            let color_att = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: draw.clear_color,
                    },
                });
            let render_area = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.extent,
            };
            let rendering_info = vk::RenderingInfo::default()
                .render_area(render_area)
                .layer_count(1)
                .color_attachments(std::slice::from_ref(&color_att));

            d.cmd_begin_rendering(self.cmd, &rendering_info);
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: self.extent.width as f32,
                height: self.extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            d.cmd_set_viewport(self.cmd, 0, &[viewport]);
            d.cmd_set_scissor(self.cmd, 0, &[render_area]);
            d.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::GRAPHICS, draw.pipeline);
            if let Some(heap) = draw.heap {
                heap.bind(self.cmd, vk::PipelineBindPoint::GRAPHICS, draw.layout, 0)?;
            }
            if !draw.push_constants.is_empty() {
                d.cmd_push_constants(
                    self.cmd,
                    draw.layout,
                    vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    draw.push_constants,
                );
            }
            ext_mesh.cmd_draw_mesh_tasks(self.cmd, draw.groups[0], draw.groups[1], draw.groups[2]);
            d.cmd_end_rendering(self.cmd);

            let to_present = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(image)
                .subresource_range(subresource);
            let dep_present = vk::DependencyInfo::default()
                .image_memory_barriers(std::slice::from_ref(&to_present));
            d.cmd_pipeline_barrier2(self.cmd, &dep_present);
            d.end_command_buffer(self.cmd)?;

            let wait_info = vk::SemaphoreSubmitInfo::default()
                .semaphore(self.image_available)
                .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT);
            let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(self.cmd);
            let sig_infos = [
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(self.render_finished)
                    .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT),
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(self.fence.semaphore)
                    .value(signal_val)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            ];
            let submit = vk::SubmitInfo2::default()
                .wait_semaphore_infos(std::slice::from_ref(&wait_info))
                .command_buffer_infos(std::slice::from_ref(&cmd_info))
                .signal_semaphore_infos(&sig_infos);
            d.queue_submit2(self.dev.graphics_queue, &[submit], vk::Fence::null())
                .context("vkQueueSubmit2(swapchain present) failed")?;

            let wait_sems = [self.render_finished];
            let swapchains = [self.swapchain];
            let indices = [image_index];
            let present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(&wait_sems)
                .swapchains(&swapchains)
                .image_indices(&indices);
            self.khr_swapchain
                .queue_present(self.dev.graphics_queue, &present_info)
                .context("vkQueuePresentKHR failed")?;
        }
        self.fence.wait_host(signal_val, u64::MAX)?;
        Ok(image_index)
    }
}

impl Drop for VulkanSwapchain {
    fn drop(&mut self) {
        unsafe {
            let _ = self.dev.device.device_wait_idle();
            self.dev.device.destroy_semaphore(self.render_finished, None);
            self.dev.device.destroy_semaphore(self.image_available, None);
            self.dev.device.destroy_command_pool(self.cmd_pool, None);
            for &v in &self.views {
                self.dev.device.destroy_image_view(v, None);
            }
            self.khr_swapchain.destroy_swapchain(self.swapchain, None);
            self.khr_surface.destroy_surface(self.surface, None);
        }
    }
}
