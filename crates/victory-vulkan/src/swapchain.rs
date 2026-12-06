//! Native X11 (`VK_KHR_xlib_surface`), Wayland (`VK_KHR_wayland_surface`), and
//! Win32 (`VK_KHR_win32_surface`) `VK_KHR_swapchain` presentation using
//! `VK_KHR_dynamic_rendering` (zero `VkRenderPass`).

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::cmd::MeshDrawParams;
use crate::device::VulkanDevice;
use crate::sync::TimelineFence;

/// Non-destructive surface capability probe result for a native window handle.
#[derive(Clone, Debug)]
pub struct SurfaceProbe {
    pub supported: bool,
    pub current_extent: vk::Extent2D,
    pub format_count: usize,
    pub present_modes: Vec<vk::PresentModeKHR>,
}

/// An acquired swapchain image and its paired binary synchronization semaphores.
#[derive(Clone, Copy, Debug)]
pub struct AcquiredImage {
    pub image_index: u32,
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub extent: vk::Extent2D,
    pub format: vk::Format,
    pub image_available: vk::Semaphore,
    pub render_finished: vk::Semaphore,
}

/// Native Vulkan swapchain presenting directly to an X11, Wayland, or Win32 surface.
pub struct VulkanSwapchain {
    dev: Arc<VulkanDevice>,
    khr_surface: ash::khr::surface::Instance,
    khr_swapchain: ash::khr::swapchain::Device,
    pub surface: vk::SurfaceKHR,
    pub swapchain: vk::SwapchainKHR,
    pub format: vk::Format,
    pub color_space: vk::ColorSpaceKHR,
    pub extent: vk::Extent2D,
    pub images: Vec<vk::Image>,
    pub views: Vec<vk::ImageView>,
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    image_available: Vec<vk::Semaphore>,
    render_finished: Vec<vk::Semaphore>,
    sem_cursor: usize,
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

    /// Non-destructively probes a Win32 `HINSTANCE` + `HWND` for Vulkan surface
    /// presentation support without creating a swapchain (safe alongside DXGI in shadow mode).
    ///
    /// # Safety
    /// `hinstance` and `hwnd` must be valid Win32 handles for the duration of the call.
    pub unsafe fn probe_win32_surface(
        dev: &VulkanDevice,
        hinstance: vk::HINSTANCE,
        hwnd: vk::HWND,
    ) -> Result<SurfaceProbe> {
        if !dev.caps.has_win32_surface {
            bail!("Instance lacks VK_KHR_win32_surface");
        }
        let win32 = ash::khr::win32_surface::Instance::new(&dev.entry, &dev.instance);
        let khr_surface = ash::khr::surface::Instance::new(&dev.entry, &dev.instance);
        let create_info = vk::Win32SurfaceCreateInfoKHR::default()
            .hinstance(hinstance)
            .hwnd(hwnd);
        let surface = unsafe {
            win32
                .create_win32_surface(&create_info, None)
                .context("vkCreateWin32SurfaceKHR probe failed")?
        };
        let supported = unsafe {
            khr_surface
                .get_physical_device_surface_support(
                    dev.physical_device,
                    dev.graphics_queue_family,
                    surface,
                )
                .unwrap_or(false)
        };
        let current_extent = unsafe {
            khr_surface
                .get_physical_device_surface_capabilities(dev.physical_device, surface)
                .map(|c| c.current_extent)
                .unwrap_or_default()
        };
        let format_count = unsafe {
            khr_surface
                .get_physical_device_surface_formats(dev.physical_device, surface)
                .map(|f| f.len())
                .unwrap_or(0)
        };
        let present_modes = unsafe {
            khr_surface
                .get_physical_device_surface_present_modes(dev.physical_device, surface)
                .unwrap_or_default()
        };
        unsafe { khr_surface.destroy_surface(surface, None) };
        Ok(SurfaceProbe {
            supported,
            current_extent,
            format_count,
            present_modes,
        })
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

    #[allow(clippy::type_complexity)]
    fn create_swapchain_objects(
        dev: &VulkanDevice,
        khr_surface: &ash::khr::surface::Instance,
        khr_swapchain: &ash::khr::swapchain::Device,
        surface: vk::SurfaceKHR,
        width: u32,
        height: u32,
        old_swapchain: vk::SwapchainKHR,
    ) -> Result<(
        vk::SwapchainKHR,
        vk::SurfaceFormatKHR,
        vk::Extent2D,
        Vec<vk::Image>,
        Vec<vk::ImageView>,
    )> {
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
            .image_usage(
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
            )
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(surf_caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_swapchain);

        let swapchain = unsafe {
            khr_swapchain
                .create_swapchain(&sc_info, None)
                .context("vkCreateSwapchainKHR failed")?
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
        Ok((swapchain, surface_format, extent, images, views))
    }

    /// Number of `image_available` binary semaphores to allocate for a swapchain
    /// with `image_count` images.
    ///
    /// Sizing to `(image_count + 1).max(3)` guarantees 2-frame CPU/GPU overlap
    /// (`VICTORY_VK_PIPELINED=1`) never reuses an `image_available` semaphore
    /// while an earlier frame's acquire or GPU wait is still in flight, even on
    /// 2-image swapchains or out-of-order `vkAcquireNextImageKHR` delivery.
    #[inline]
    fn image_available_sem_count(image_count: usize) -> usize {
        image_count.saturating_add(1).max(3)
    }

    /// Number of `render_finished` binary semaphores to allocate for a swapchain
    /// with `image_count` images.
    ///
    /// Strictly 1:1 with swapchain images (indexed by `image_index as usize`),
    /// per Vulkan WSI semaphore reuse rules: `vkQueuePresentKHR` only guarantees
    /// a `render_finished` semaphore is idle once `vkAcquireNextImageKHR` returns
    /// that exact same `image_index` again.
    #[inline]
    fn render_finished_sem_count(image_count: usize) -> usize {
        image_count
    }

    /// Selects `(slot, next_cursor)` for the next `vkAcquireNextImageKHR` call.
    #[inline]
    fn select_acquire_slot(sem_cursor: usize, avail_len: usize) -> (usize, usize) {
        debug_assert!(avail_len > 0);
        let slot = sem_cursor % avail_len;
        let next = (slot + 1) % avail_len;
        (slot, next)
    }

    /// Returns the `render_finished` semaphore dedicated to `image_index`.
    #[inline]
    fn pick_render_finished(
        render_finished: &[vk::Semaphore],
        image_index: u32,
    ) -> Result<vk::Semaphore> {
        let idx = image_index as usize;
        render_finished.get(idx).copied().ok_or_else(|| {
            anyhow::anyhow!(
                "vkAcquireNextImageKHR returned out-of-range image_index {idx} (render_finished={})",
                render_finished.len()
            )
        })
    }

    fn create_semaphores(
        dev: &VulkanDevice,
        image_count: usize,
    ) -> Result<(Vec<vk::Semaphore>, Vec<vk::Semaphore>)> {
        if image_count == 0 {
            bail!("Swapchain reported 0 images");
        }
        let avail_count = Self::image_available_sem_count(image_count);
        let finished_count = Self::render_finished_sem_count(image_count);
        let sem_info = vk::SemaphoreCreateInfo::default();
        let mut image_available = Vec::with_capacity(avail_count);
        let mut render_finished = Vec::with_capacity(finished_count);

        let res: Result<()> = (|| {
            for _ in 0..avail_count {
                image_available.push(unsafe {
                    dev.device
                        .create_semaphore(&sem_info, None)
                        .context("vkCreateSemaphore(image_available) failed")?
                });
            }
            for _ in 0..finished_count {
                render_finished.push(unsafe {
                    dev.device
                        .create_semaphore(&sem_info, None)
                        .context("vkCreateSemaphore(render_finished) failed")?
                });
            }
            Ok(())
        })();

        if let Err(e) = res {
            unsafe {
                Self::destroy_semaphores(&dev.device, &image_available, &render_finished);
            }
            return Err(e);
        }
        Ok((image_available, render_finished))
    }

    unsafe fn destroy_semaphores(
        device: &ash::Device,
        image_available: &[vk::Semaphore],
        render_finished: &[vk::Semaphore],
    ) {
        for &s in render_finished {
            unsafe { device.destroy_semaphore(s, None) };
        }
        for &s in image_available {
            unsafe { device.destroy_semaphore(s, None) };
        }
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

        let (swapchain, surface_format, extent, images, views) = match Self::create_swapchain_objects(
            &dev,
            &khr_surface,
            &khr_swapchain,
            surface,
            width,
            height,
            vk::SwapchainKHR::null(),
        ) {
            Ok(v) => v,
            Err(e) => {
                unsafe { khr_surface.destroy_surface(surface, None) };
                return Err(e);
            }
        };

        let cleanup_swapchain = || unsafe {
            for &v in &views {
                dev.device.destroy_image_view(v, None);
            }
            khr_swapchain.destroy_swapchain(swapchain, None);
            khr_surface.destroy_surface(surface, None);
        };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(dev.graphics_queue_family);
        let cmd_pool = match unsafe { dev.device.create_command_pool(&pool_info, None) } {
            Ok(p) => p,
            Err(e) => {
                cleanup_swapchain();
                return Err(e.into());
            }
        };
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = match unsafe { dev.device.allocate_command_buffers(&alloc_info) } {
            Ok(cmds) => cmds[0],
            Err(e) => {
                unsafe { dev.device.destroy_command_pool(cmd_pool, None) };
                cleanup_swapchain();
                return Err(e.into());
            }
        };

        let (image_available, render_finished) = match Self::create_semaphores(&dev, images.len()) {
            Ok(sems) => sems,
            Err(e) => {
                unsafe { dev.device.destroy_command_pool(cmd_pool, None) };
                cleanup_swapchain();
                return Err(e);
            }
        };
        let fence = match TimelineFence::new(dev.clone(), 0) {
            Ok(f) => f,
            Err(e) => {
                unsafe {
                    Self::destroy_semaphores(&dev.device, &image_available, &render_finished);
                    dev.device.destroy_command_pool(cmd_pool, None);
                }
                cleanup_swapchain();
                return Err(e);
            }
        };

        Ok(Self {
            dev,
            khr_surface,
            khr_swapchain,
            surface,
            swapchain,
            format: surface_format.format,
            color_space: surface_format.color_space,
            extent,
            images,
            views,
            cmd_pool,
            cmd,
            image_available,
            render_finished,
            sem_cursor: 0,
            fence,
        })
    }

    /// Recreates the swapchain for a new surface extent (e.g. window resize).
    pub fn recreate(&mut self, width: u32, height: u32) -> Result<()> {
        unsafe {
            self.dev
                .device
                .device_wait_idle()
                .context("vkDeviceWaitIdle before swapchain recreate failed")?;
        }
        let old = self.swapchain;
        let (swapchain, surface_format, extent, images, views) = Self::create_swapchain_objects(
            &self.dev,
            &self.khr_surface,
            &self.khr_swapchain,
            self.surface,
            width,
            height,
            old,
        )?;
        let (image_available, render_finished) =
            match Self::create_semaphores(&self.dev, images.len()) {
                Ok(sems) => sems,
                Err(e) => {
                    unsafe {
                        for &v in &views {
                            self.dev.device.destroy_image_view(v, None);
                        }
                        self.khr_swapchain.destroy_swapchain(swapchain, None);
                    }
                    return Err(e);
                }
            };
        unsafe {
            Self::destroy_semaphores(
                &self.dev.device,
                &self.image_available,
                &self.render_finished,
            );
            for &v in &self.views {
                self.dev.device.destroy_image_view(v, None);
            }
            self.khr_swapchain.destroy_swapchain(old, None);
        }
        self.swapchain = swapchain;
        self.format = surface_format.format;
        self.color_space = surface_format.color_space;
        self.extent = extent;
        self.images = images;
        self.views = views;
        self.image_available = image_available;
        self.render_finished = render_finished;
        self.sem_cursor = 0;
        Ok(())
    }

    /// Acquires the next presentable swapchain image and returns it along with
    /// the binary semaphores to pass into `CommandRecorder::submit_with_semaphores`.
    ///
    /// `image_available` is cycled across `(images.len() + 1).max(3)` semaphores
    /// via `sem_cursor`, while `render_finished` is indexed strictly by
    /// `image_index as usize` (one per swapchain image) to satisfy Vulkan WSI
    /// semaphore reuse VUIDs under out-of-order acquire and 2-frame pipelining.
    pub fn acquire_next(&mut self) -> Result<AcquiredImage> {
        let (slot, next_cursor) =
            Self::select_acquire_slot(self.sem_cursor, self.image_available.len());
        let img_avail = self.image_available[slot];

        let (image_index, _suboptimal) = unsafe {
            self.khr_swapchain
                .acquire_next_image(self.swapchain, u64::MAX, img_avail, vk::Fence::null())
                .context("vkAcquireNextImageKHR failed")?
        };
        self.sem_cursor = next_cursor;

        let idx = image_index as usize;
        if idx >= self.images.len() || idx >= self.views.len() {
            bail!(
                "vkAcquireNextImageKHR returned out-of-range image_index {idx} \
                 (images={}, views={})",
                self.images.len(),
                self.views.len()
            );
        }
        let ren_done = Self::pick_render_finished(&self.render_finished, image_index)?;
        Ok(AcquiredImage {
            image_index,
            image: self.images[idx],
            view: self.views[idx],
            extent: self.extent,
            format: self.format,
            image_available: img_avail,
            render_finished: ren_done,
        })
    }

    /// Presents a previously acquired swapchain image after `render_finished` is signalled.
    /// Returns `Ok(true)` if the swapchain reported suboptimal (caller should `recreate`).
    pub fn present(&mut self, image_index: u32, render_finished: vk::Semaphore) -> Result<bool> {
        let wait_sems = [render_finished];
        let swapchains = [self.swapchain];
        let indices = [image_index];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_sems)
            .swapchains(&swapchains)
            .image_indices(&indices);
        unsafe {
            self.khr_swapchain
                .queue_present(self.dev.graphics_queue, &present_info)
                .context("vkQueuePresentKHR failed")
        }
    }

    /// Acquires the next swapchain image, renders a `VK_EXT_mesh_shader` pass via
    /// `VK_KHR_dynamic_rendering` (zero `VkRenderPass`), and presents it via `vkQueuePresentKHR`.
    pub fn present_mesh_frame(&mut self, draw: &MeshDrawParams<'_>) -> Result<u32> {
        if self.dev.ext_mesh_shader.is_none() {
            bail!("Device does not support VK_EXT_mesh_shader");
        }
        let acquired = self.acquire_next()?;
        let ext_mesh = self
            .dev
            .ext_mesh_shader
            .as_ref()
            .expect("checked ext_mesh_shader above");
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
                .image(acquired.image)
                .subresource_range(subresource);
            let dep_color =
                vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_color));
            d.cmd_pipeline_barrier2(self.cmd, &dep_color);

            let color_att = vk::RenderingAttachmentInfo::default()
                .image_view(acquired.view)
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
                extent: acquired.extent,
            };
            let rendering_info = vk::RenderingInfo::default()
                .render_area(render_area)
                .layer_count(1)
                .color_attachments(std::slice::from_ref(&color_att));

            d.cmd_begin_rendering(self.cmd, &rendering_info);
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: acquired.extent.width as f32,
                height: acquired.extent.height as f32,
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
                .image(acquired.image)
                .subresource_range(subresource);
            let dep_present = vk::DependencyInfo::default()
                .image_memory_barriers(std::slice::from_ref(&to_present));
            d.cmd_pipeline_barrier2(self.cmd, &dep_present);
            d.end_command_buffer(self.cmd)?;

            let wait_info = vk::SemaphoreSubmitInfo::default()
                .semaphore(acquired.image_available)
                .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT);
            let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(self.cmd);
            let sig_infos = [
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(acquired.render_finished)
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
        }
        let _ = self.present(acquired.image_index, acquired.render_finished)?;
        self.fence.wait_host(signal_val, u64::MAX)?;
        Ok(acquired.image_index)
    }
}

impl Drop for VulkanSwapchain {
    fn drop(&mut self) {
        unsafe {
            let _ = self.dev.device.device_wait_idle();
            Self::destroy_semaphores(
                &self.dev.device,
                &self.image_available,
                &self.render_finished,
            );
            self.dev.device.destroy_command_pool(self.cmd_pool, None);
            for &v in &self.views {
                self.dev.device.destroy_image_view(v, None);
            }
            self.khr_swapchain.destroy_swapchain(self.swapchain, None);
            self.khr_surface.destroy_surface(self.surface, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn semaphore_counts_satisfy_wsi_and_pipelining_invariants() {
        for image_count in [1usize, 2, 3, 4, 8] {
            let avail = VulkanSwapchain::image_available_sem_count(image_count);
            let finished = VulkanSwapchain::render_finished_sem_count(image_count);
            assert_eq!(finished, image_count, "render_finished must be 1:1 with swapchain images");
            assert!(
                avail >= 3 && avail >= image_count + 1,
                "image_available ({avail}) must be >= max(3, images+1) for image_count={image_count}"
            );
        }
    }

    #[test]
    fn acquire_slot_cycles_full_image_available_ring() {
        for image_count in [2usize, 3, 4] {
            let avail_len = VulkanSwapchain::image_available_sem_count(image_count);
            let mut cursor = 0usize;
            let mut seen = Vec::new();
            for _ in 0..(avail_len * 3) {
                let (slot, next) = VulkanSwapchain::select_acquire_slot(cursor, avail_len);
                seen.push(slot);
                cursor = next;
            }
            for (i, &slot) in seen.iter().enumerate() {
                assert_eq!(slot, i % avail_len);
            }
        }
    }

    #[test]
    fn render_finished_indexed_by_image_index_not_cursor() {
        // Simulate 3-image swapchain with out-of-order vkAcquireNextImageKHR delivery
        // and 2-image swapchain under 2-frame pipelining.
        for (image_count, acquire_seq) in [
            (2usize, vec![0u32, 1, 0, 0, 1, 1, 0]),
            (3usize, vec![0u32, 1, 2, 1, 0, 2, 0, 1]),
        ] {
            let avail_len = VulkanSwapchain::image_available_sem_count(image_count);
            let fin_len = VulkanSwapchain::render_finished_sem_count(image_count);
            let render_finished: Vec<vk::Semaphore> = (0..fin_len)
                .map(|i| vk::Semaphore::from_raw((i as u64) + 100))
                .collect();

            let mut cursor = 0usize;
            let mut recent_avail_slots: Vec<usize> = Vec::new();
            for &img_idx in &acquire_seq {
                let (slot, next) = VulkanSwapchain::select_acquire_slot(cursor, avail_len);
                cursor = next;

                // With 2-frame overlap, no image_available slot may repeat within the last 2 frames.
                for &prev_slot in recent_avail_slots.iter().rev().take(2) {
                    assert_ne!(
                        slot, prev_slot,
                        "image_available slot {slot} reused within 2-frame pipeline window"
                    );
                }
                recent_avail_slots.push(slot);

                let ren_done =
                    VulkanSwapchain::pick_render_finished(&render_finished, img_idx).unwrap();
                assert_eq!(ren_done, render_finished[img_idx as usize]);
            }

            // Out-of-range image_index must return Err instead of panicking.
            assert!(VulkanSwapchain::pick_render_finished(&render_finished, image_count as u32).is_err());
        }
    }
}
