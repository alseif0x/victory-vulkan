//! Native X11 (`VK_KHR_xlib_surface`), Wayland (`VK_KHR_wayland_surface`), and
//! Win32 (`VK_KHR_win32_surface`) `VK_KHR_swapchain` presentation using
//! `VK_KHR_dynamic_rendering` (zero `VkRenderPass`).

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::cmd::MeshDrawParams;
use crate::device::{VulkanDevice, env_flag_default_on};
use crate::sync::TimelineFence;

/// High-level frame-pipeline marker for `VK_NV_low_latency2` (`vkSetLatencyMarkerNV`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatencyMarker {
    SimulationStart,
    SimulationEnd,
    RenderSubmitStart,
    RenderSubmitEnd,
    PresentStart,
    PresentEnd,
    InputSample,
    TriggerFlash,
    OutOfBandRenderSubmitStart,
    OutOfBandRenderSubmitEnd,
    OutOfBandPresentStart,
    OutOfBandPresentEnd,
}

impl LatencyMarker {
    /// Converts to the raw Vulkan `VkLatencyMarkerNV` enum value.
    pub const fn to_vk(self) -> vk::LatencyMarkerNV {
        match self {
            Self::SimulationStart => vk::LatencyMarkerNV::SIMULATION_START,
            Self::SimulationEnd => vk::LatencyMarkerNV::SIMULATION_END,
            Self::RenderSubmitStart => vk::LatencyMarkerNV::RENDERSUBMIT_START,
            Self::RenderSubmitEnd => vk::LatencyMarkerNV::RENDERSUBMIT_END,
            Self::PresentStart => vk::LatencyMarkerNV::PRESENT_START,
            Self::PresentEnd => vk::LatencyMarkerNV::PRESENT_END,
            Self::InputSample => vk::LatencyMarkerNV::INPUT_SAMPLE,
            Self::TriggerFlash => vk::LatencyMarkerNV::TRIGGER_FLASH,
            Self::OutOfBandRenderSubmitStart => vk::LatencyMarkerNV::OUT_OF_BAND_RENDERSUBMIT_START,
            Self::OutOfBandRenderSubmitEnd => vk::LatencyMarkerNV::OUT_OF_BAND_RENDERSUBMIT_END,
            Self::OutOfBandPresentStart => vk::LatencyMarkerNV::OUT_OF_BAND_PRESENT_START,
            Self::OutOfBandPresentEnd => vk::LatencyMarkerNV::OUT_OF_BAND_PRESENT_END,
        }
    }
}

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PresentModeOverride {
    Auto,
    Explicit(vk::PresentModeKHR),
}

fn parse_present_mode_override(raw: Option<&str>) -> PresentModeOverride {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return PresentModeOverride::Auto;
    };
    match val.to_ascii_lowercase().as_str() {
        "auto" => PresentModeOverride::Auto,
        "fifo" => PresentModeOverride::Explicit(vk::PresentModeKHR::FIFO),
        "fifo_relaxed" | "fifo-relaxed" | "fiforelaxed" => {
            PresentModeOverride::Explicit(vk::PresentModeKHR::FIFO_RELAXED)
        }
        "immediate" => PresentModeOverride::Explicit(vk::PresentModeKHR::IMMEDIATE),
        "mailbox" => PresentModeOverride::Explicit(vk::PresentModeKHR::MAILBOX),
        other => {
            tracing::warn!(
                value = other,
                "[victory-vulkan] unrecognized VICTORY_VK_PRESENT_MODE; falling back to auto"
            );
            PresentModeOverride::Auto
        }
    }
}

fn parse_framegen_multiplier(
    vk_fg: Option<&str>,
    fg_alias: Option<&str>,
    larp_alias: Option<&str>,
) -> u32 {
    fn non_empty(v: Option<&str>) -> Option<&str> {
        v.map(str::trim).filter(|s| !s.is_empty())
    }
    let Some(val) = non_empty(vk_fg)
        .or_else(|| non_empty(fg_alias))
        .or_else(|| non_empty(larp_alias))
    else {
        return 0;
    };
    let lower = val.to_ascii_lowercase();
    match lower.as_str() {
        "0" | "off" | "false" | "no" | "disabled" => 0,
        "1" | "2" | "2x" | "on" | "true" | "yes" => 2,
        "3" | "3x" => 3,
        _ => {
            let trimmed = lower.strip_suffix('x').unwrap_or(&lower);
            match trimmed.parse::<u32>() {
                Ok(n) if n >= 2 => n,
                _ => 0,
            }
        }
    }
}

#[cfg(test)]
fn parse_framegen_active(
    vk_fg: Option<&str>,
    fg_alias: Option<&str>,
    larp_alias: Option<&str>,
) -> bool {
    parse_framegen_multiplier(vk_fg, fg_alias, larp_alias) >= 2
}

#[inline]
fn prefer_fifo_for_framegen_mult(framegen_mult: u32) -> bool {
    framegen_mult >= 2
}

fn env_present_mode_override() -> PresentModeOverride {
    let raw = std::env::var("VICTORY_VK_PRESENT_MODE").ok();
    parse_present_mode_override(raw.as_deref())
}

fn env_framegen_multiplier() -> u32 {
    let vk = std::env::var("VICTORY_VK_FRAMEGEN").ok();
    let fg = std::env::var("VICTORY_FRAMEGEN").ok();
    let larp = std::env::var("LARP_MVFG").ok();
    parse_framegen_multiplier(vk.as_deref(), fg.as_deref(), larp.as_deref())
}

fn env_framegen_active() -> bool {
    env_framegen_multiplier() >= 2
}

fn select_swapchain_image_count(
    min_image_count: u32,
    max_image_count: u32,
    framegen_mult: u32,
) -> u32 {
    let fg_min = if framegen_mult >= 3 {
        5
    } else if framegen_mult == 2 {
        4
    } else {
        2
    };
    let mut image_count = min_image_count.saturating_add(1).max(fg_min);
    if max_image_count > 0 && image_count > max_image_count {
        image_count = max_image_count;
    }
    image_count.max(min_image_count)
}

fn select_present_mode(
    modes: &[vk::PresentModeKHR],
    mode_override: PresentModeOverride,
    prefer_fifo: bool,
) -> vk::PresentModeKHR {
    match mode_override {
        PresentModeOverride::Explicit(requested) => {
            if modes.contains(&requested) {
                requested
            } else {
                vk::PresentModeKHR::FIFO
            }
        }
        PresentModeOverride::Auto if prefer_fifo => {
            for cand in [
                vk::PresentModeKHR::FIFO_RELAXED,
                vk::PresentModeKHR::FIFO,
                vk::PresentModeKHR::MAILBOX,
                vk::PresentModeKHR::IMMEDIATE,
            ] {
                if modes.contains(&cand) {
                    return cand;
                }
            }
            vk::PresentModeKHR::FIFO
        }
        PresentModeOverride::Auto => {
            if modes.contains(&vk::PresentModeKHR::MAILBOX) {
                vk::PresentModeKHR::MAILBOX
            } else if modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
                vk::PresentModeKHR::IMMEDIATE
            } else {
                vk::PresentModeKHR::FIFO
            }
        }
    }
}

/// Native Vulkan swapchain presenting directly to an X11, Wayland, or Win32 surface,
/// with optional `VK_NV_low_latency2` (Reflex-class sleep/markers) and `VK_KHR_present_wait`.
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
    present_mode: vk::PresentModeKHR,
    prefer_fifo_for_fg: bool,
    framegen_mult: u32,
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    image_available: Vec<vk::Semaphore>,
    render_finished: Vec<vk::Semaphore>,
    sem_cursor: usize,
    fence: TimelineFence,
    low_latency_active: bool,
    low_latency_mode: bool,
    low_latency_boost: bool,
    minimum_interval_us: u32,
    latency_sleep_fence: Option<TimelineFence>,
    next_present_id: u64,
    last_present_id: u64,
    generation: u64,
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

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn create_swapchain_objects(
        dev: &VulkanDevice,
        khr_surface: &ash::khr::surface::Instance,
        khr_swapchain: &ash::khr::swapchain::Device,
        surface: vk::SurfaceKHR,
        width: u32,
        height: u32,
        old_swapchain: vk::SwapchainKHR,
        enable_low_latency: bool,
        prefer_fifo_for_fg: bool,
        framegen_mult: u32,
    ) -> Result<(
        vk::SwapchainKHR,
        vk::SurfaceFormatKHR,
        vk::Extent2D,
        vk::PresentModeKHR,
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

        let mode_override = env_present_mode_override();
        let present_mode = select_present_mode(&modes, mode_override, prefer_fifo_for_fg);
        tracing::info!(
            ?present_mode,
            ?mode_override,
            prefer_fifo_for_fg,
            available_modes = ?modes,
            "[victory-vulkan] swapchain present mode selected"
        );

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

        let image_count = select_swapchain_image_count(
            surf_caps.min_image_count,
            surf_caps.max_image_count,
            framegen_mult,
        );
        tracing::info!(
            image_count,
            min_image_count = surf_caps.min_image_count,
            max_image_count = surf_caps.max_image_count,
            framegen_mult,
            "[victory-vulkan] swapchain image count selected"
        );

        let mut latency_create =
            vk::SwapchainLatencyCreateInfoNV::default().latency_mode_enable(true);
        let mut sc_info = vk::SwapchainCreateInfoKHR::default()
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
        if enable_low_latency {
            sc_info = sc_info.push_next(&mut latency_create);
        }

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
        Ok((swapchain, surface_format, extent, present_mode, images, views))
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

        let low_latency_active =
            dev.supports_low_latency2() && env_flag_default_on("VICTORY_VK_LOW_LATENCY");
        let framegen_mult = env_framegen_multiplier();
        let prefer_fifo_for_fg = env_framegen_active();

        let (swapchain, surface_format, extent, present_mode, images, views) =
            match Self::create_swapchain_objects(
                &dev,
                &khr_surface,
                &khr_swapchain,
                surface,
                width,
                height,
                vk::SwapchainKHR::null(),
                low_latency_active,
                prefer_fifo_for_fg,
                framegen_mult,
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

        let latency_sleep_fence = if low_latency_active {
            TimelineFence::new(dev.clone(), 0).ok()
        } else {
            None
        };
        let mut sc = Self {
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
            present_mode,
            prefer_fifo_for_fg,
            framegen_mult,
            cmd_pool,
            cmd,
            image_available,
            render_finished,
            sem_cursor: 0,
            fence,
            low_latency_active: low_latency_active && latency_sleep_fence.is_some(),
            low_latency_mode: true,
            low_latency_boost: true,
            minimum_interval_us: 0,
            latency_sleep_fence,
            next_present_id: 1,
            last_present_id: 0,
            generation: 1,
        };
        if sc.low_latency_active {
            if let Err(err) = sc.set_latency_sleep_mode(true, true, 0) {
                tracing::warn!(
                    ?err,
                    "[victory-vulkan] VK_NV_low_latency2 sleep mode init failed; disabling low-latency"
                );
                sc.low_latency_active = false;
            }
        }
        Ok(sc)
    }

    /// Recreates the swapchain for a new surface extent (e.g. window resize),
    /// preserving the current MVFG frame-generation multiplier and present-mode preference.
    pub fn recreate(&mut self, width: u32, height: u32) -> Result<()> {
        self.recreate_inner(width, height, self.prefer_fifo_for_fg, self.framegen_mult)
    }

    /// Recreates the swapchain for a new surface extent and explicit MVFG frame-generation
    /// multiplier (`0`/`1` = off, `2` = 2x, `3` = 3x).
    ///
    /// Updates `prefer_fifo_for_fg` (`framegen_mult >= 2`) and passes `framegen_mult` directly
    /// into `select_swapchain_image_count`, committing both on success so subsequent
    /// [`Self::recreate`] calls retain the active runtime MVFG configuration.
    pub fn recreate_for_framegen(
        &mut self,
        width: u32,
        height: u32,
        framegen_mult: u32,
    ) -> Result<()> {
        self.recreate_inner(
            width,
            height,
            prefer_fifo_for_framegen_mult(framegen_mult),
            framegen_mult,
        )
    }

    fn recreate_inner(
        &mut self,
        width: u32,
        height: u32,
        prefer_fifo_for_fg: bool,
        framegen_mult: u32,
    ) -> Result<()> {
        unsafe {
            self.dev
                .device
                .device_wait_idle()
                .context("vkDeviceWaitIdle before swapchain recreate failed")?;
        }
        let old = self.swapchain;
        let (swapchain, surface_format, extent, present_mode, images, views) =
            Self::create_swapchain_objects(
                &self.dev,
                &self.khr_surface,
                &self.khr_swapchain,
                self.surface,
                width,
                height,
                old,
                self.low_latency_active,
                prefer_fifo_for_fg,
                framegen_mult,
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
        self.present_mode = present_mode;
        self.prefer_fifo_for_fg = prefer_fifo_for_fg;
        self.framegen_mult = framegen_mult;
        self.images = images;
        self.views = views;
        self.image_available = image_available;
        self.render_finished = render_finished;
        self.sem_cursor = 0;
        self.next_present_id = 1;
        self.last_present_id = 0;
        self.generation = Self::advance_generation(self.generation);
        if self.low_latency_active {
            if let Err(err) = self.set_latency_sleep_mode(
                self.low_latency_mode,
                self.low_latency_boost,
                self.minimum_interval_us,
            ) {
                tracing::warn!(
                    ?err,
                    "[victory-vulkan] VK_NV_low_latency2 sleep mode re-apply failed on recreate"
                );
                self.low_latency_active = false;
            }
        }
        Ok(())
    }

    /// Returns the active `VkPresentModeKHR` selected for this swapchain.
    #[inline]
    pub fn present_mode(&self) -> vk::PresentModeKHR {
        self.present_mode
    }

    /// Returns the active MVFG frame-generation multiplier configured on this swapchain
    /// (`0` = off, `2` = 2x, `3` = 3x).
    #[inline]
    pub fn framegen_multiplier(&self) -> u32 {
        self.framegen_mult
    }

    /// Monotonic swapchain generation counter (starts at `1` on creation and
    /// increments via `wrapping_add(1).max(1)` on every successful [`Self::recreate`] /
    /// [`Self::recreate_for_framegen`], never returning `0`).
    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[inline]
    fn advance_generation(current: u64) -> u64 {
        current.wrapping_add(1).max(1)
    }

    /// Configures whether auto present-mode selection prefers VBlank-paced FIFO modes
    /// (`FIFO_RELAXED -> FIFO -> MAILBOX -> IMMEDIATE`) for MVFG frame generation.
    ///
    /// Initial swapchain creation already auto-detects `VICTORY_VK_FRAMEGEN` /
    /// `VICTORY_FRAMEGEN` / `LARP_MVFG`; calling this updates the preference for
    /// subsequent `recreate()` calls (unless `VICTORY_VK_PRESENT_MODE` overrides).
    #[inline]
    pub fn set_prefer_fifo_for_fg(&mut self, prefer: bool) {
        self.prefer_fifo_for_fg = prefer;
    }

    /// Returns `true` when `VK_NV_low_latency2` is active on this swapchain.
    pub fn is_low_latency_enabled(&self) -> bool {
        self.low_latency_active
    }

    /// Returns `true` when `VK_KHR_present_wait` is supported on this device/swapchain.
    pub fn is_present_wait_enabled(&self) -> bool {
        self.dev.supports_present_wait()
    }

    /// Returns the monotonic `present_id` assigned to the upcoming frame (starts at `1`).
    pub fn current_present_id(&self) -> u64 {
        self.next_present_id
    }

    /// Returns the `present_id` just submitted by `present` / `present_out_of_band`
    /// (`0` before the first present or after `recreate`).
    #[inline]
    pub fn last_present_id(&self) -> u64 {
        self.last_present_id
    }

    /// Returns the most recently presented `present_id` (`0` before the first present or after `recreate`).
    pub fn last_presented_id(&self) -> u64 {
        self.last_present_id
    }

    #[inline]
    fn advance_present_id(current: u64) -> u64 {
        current.wrapping_add(1).max(1)
    }

    /// Configures `VK_NV_low_latency2` sleep mode (`vkSetLatencySleepModeNV`).
    /// Zero-overhead no-op returning `Ok(())` when unsupported or disabled.
    pub fn set_latency_sleep_mode(
        &mut self,
        low_latency_mode: bool,
        low_latency_boost: bool,
        minimum_interval_us: u32,
    ) -> Result<()> {
        self.low_latency_mode = low_latency_mode;
        self.low_latency_boost = low_latency_boost;
        self.minimum_interval_us = minimum_interval_us;
        if !self.low_latency_active {
            return Ok(());
        }
        let Some(ext) = self.dev.ext_low_latency2.as_ref() else {
            return Ok(());
        };
        let info = vk::LatencySleepModeInfoNV::default()
            .low_latency_mode(low_latency_mode)
            .low_latency_boost(low_latency_boost)
            .minimum_interval_us(minimum_interval_us);
        unsafe {
            ext.set_latency_sleep_mode(self.swapchain, Some(&info))
                .context("vkSetLatencySleepModeNV failed")
        }
    }

    /// Performs the driver-paced Reflex low-latency sleep (`vkLatencySleepNV` + timeline wait)
    /// right before beginning the next frame's simulation/input sampling.
    /// Zero-overhead no-op returning `Ok(())` when unsupported or disabled.
    pub fn latency_sleep(&mut self) -> Result<()> {
        if !self.low_latency_active {
            return Ok(());
        }
        let (Some(ext), Some(fence)) = (
            self.dev.ext_low_latency2.as_ref(),
            self.latency_sleep_fence.as_ref(),
        ) else {
            return Ok(());
        };
        let sig_val = fence.reserve_signal();
        let sleep_info = vk::LatencySleepInfoNV::default()
            .signal_semaphore(fence.semaphore)
            .value(sig_val);
        unsafe {
            ext.latency_sleep(self.swapchain, &sleep_info)
                .context("vkLatencySleepNV failed")?;
        }
        fence.wait_host(sig_val, u64::MAX)
    }

    /// Records a `VK_NV_low_latency2` marker (`vkSetLatencyMarkerNV`) for the current frame's
    /// `present_id`. Zero-overhead no-op when unsupported or disabled.
    #[inline]
    pub fn set_latency_marker(&self, marker: LatencyMarker) {
        self.set_latency_marker_for_id(self.next_present_id, marker);
    }

    /// Records a `VK_NV_low_latency2` marker (`vkSetLatencyMarkerNV`) for an explicit `present_id`.
    /// Zero-overhead no-op when unsupported or disabled.
    #[inline]
    pub fn set_latency_marker_for_id(&self, present_id: u64, marker: LatencyMarker) {
        if !self.low_latency_active || present_id == 0 {
            return;
        }
        if let Some(ext) = self.dev.ext_low_latency2.as_ref() {
            let info = vk::SetLatencyMarkerInfoNV::default()
                .present_id(present_id)
                .marker(marker.to_vk());
            unsafe {
                ext.set_latency_marker(self.swapchain, &info);
            }
        }
    }

    #[inline]
    pub fn mark_simulation_start(&self) {
        self.set_latency_marker(LatencyMarker::SimulationStart);
    }

    #[inline]
    pub fn mark_simulation_end(&self) {
        self.set_latency_marker(LatencyMarker::SimulationEnd);
    }

    #[inline]
    pub fn mark_render_submit_start(&self) {
        self.set_latency_marker(LatencyMarker::RenderSubmitStart);
    }

    #[inline]
    pub fn mark_render_submit_end(&self) {
        self.set_latency_marker(LatencyMarker::RenderSubmitEnd);
    }

    #[inline]
    pub fn mark_present_start(&self) {
        self.set_latency_marker(LatencyMarker::PresentStart);
    }

    #[inline]
    pub fn mark_present_end(&self) {
        self.set_latency_marker(LatencyMarker::PresentEnd);
    }

    /// Waits via `VK_KHR_present_wait` (`vkWaitForPresentKHR`) until the display engine has
    /// begun scanning out `present_id`, or `timeout_ns` elapses.
    ///
    /// Returns `Ok(true)` if the present completed, `Ok(false)` on timeout or when
    /// `VK_KHR_present_wait` is unsupported (zero-overhead no-op).
    pub fn wait_for_present(&self, present_id: u64, timeout_ns: u64) -> Result<bool> {
        unsafe { self.dev.wait_for_present(self.swapchain, present_id, timeout_ns) }
    }

    #[inline]
    fn classify_present_wait_result(res: ash::prelude::VkResult<()>) -> bool {
        matches!(res, Ok(()) | Err(vk::Result::SUBOPTIMAL_KHR))
    }

    /// Waits via `VK_KHR_present_wait` (`vkWaitForPresentKHR`) up to `timeout_ns` for `present_id`
    /// to begin scanout.
    ///
    /// Uses `VK_KHR_present_wait` when `self.dev.caps.has_present_wait && present_id > 0`;
    /// returns `true` on `VK_SUCCESS` or `VK_SUBOPTIMAL_KHR` (both indicate scanout started),
    /// and `false` on `VK_TIMEOUT`, when unsupported, or on any error without panicking or
    /// heap-allocating.
    pub fn wait_for_present_timeout(&self, present_id: u64, timeout_ns: u64) -> bool {
        if !self.dev.caps.has_present_wait || present_id == 0 {
            return false;
        }
        let Some(ext) = self.dev.ext_present_wait.as_ref() else {
            return false;
        };
        Self::classify_present_wait_result(unsafe {
            ext.wait_for_present(self.swapchain, present_id, timeout_ns)
        })
    }

    /// Waits via `VK_KHR_present_wait` for the most recently presented frame (`last_presented_id`).
    pub fn wait_for_last_present(&self, timeout_ns: u64) -> Result<bool> {
        self.wait_for_present(self.last_present_id, timeout_ns)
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

    fn present_with_markers(
        &mut self,
        image_index: u32,
        render_finished: vk::Semaphore,
        start_marker: LatencyMarker,
        end_marker: LatencyMarker,
    ) -> Result<bool> {
        let pid = self.next_present_id;
        let wait_sems = [render_finished];
        let swapchains = [self.swapchain];
        let indices = [image_index];
        let present_ids = [pid];
        let mut present_id_info = vk::PresentIdKHR::default().present_ids(&present_ids);
        let mut present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_sems)
            .swapchains(&swapchains)
            .image_indices(&indices);
        if self.dev.caps.has_present_id {
            present_info = present_info.push_next(&mut present_id_info);
        }

        self.set_latency_marker_for_id(pid, start_marker);
        let res = {
            let _guard = self
                .dev
                .graphics_queue_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            unsafe {
                self.khr_swapchain
                    .queue_present(self.dev.graphics_queue, &present_info)
                    .context("vkQueuePresentKHR failed")
            }
        };
        self.set_latency_marker_for_id(pid, end_marker);

        self.last_present_id = pid;
        self.next_present_id = Self::advance_present_id(pid);
        res
    }

    /// Presents a previously acquired swapchain image after `render_finished` is signalled.
    /// Automatically attaches `VkPresentIdKHR` (when `VK_KHR_present_id` / `VK_KHR_present_wait`
    /// is enabled) and emits `PRESENT_START` / `PRESENT_END` (`VK_NV_low_latency2`) markers.
    /// Returns `Ok(true)` if the swapchain reported suboptimal (caller should `recreate`).
    pub fn present(&mut self, image_index: u32, render_finished: vk::Semaphore) -> Result<bool> {
        self.present_with_markers(
            image_index,
            render_finished,
            LatencyMarker::PresentStart,
            LatencyMarker::PresentEnd,
        )
    }

    /// Presents an out-of-band (e.g. MVFG generated) swapchain image after `render_finished` is
    /// signalled.
    ///
    /// Identical to [`Self::present`] except it emits `OUT_OF_BAND_PRESENT_START` /
    /// `OUT_OF_BAND_PRESENT_END` (`VK_NV_low_latency2`) instead of `PRESENT_START` /
    /// `PRESENT_END`, preserving the real game frame's `SimulationStart`/`PresentStart` LL2 tracking.
    pub fn present_out_of_band(
        &mut self,
        image_index: u32,
        render_finished: vk::Semaphore,
    ) -> Result<bool> {
        self.present_with_markers(
            image_index,
            render_finished,
            LatencyMarker::OutOfBandPresentStart,
            LatencyMarker::OutOfBandPresentEnd,
        )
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
            let mut latency_pid = self
                .low_latency_active
                .then(|| vk::LatencySubmissionPresentIdNV::default().present_id(self.next_present_id));
            let mut submit = vk::SubmitInfo2::default()
                .wait_semaphore_infos(std::slice::from_ref(&wait_info))
                .command_buffer_infos(std::slice::from_ref(&cmd_info))
                .signal_semaphore_infos(&sig_infos);
            if let Some(ref mut pid_info) = latency_pid {
                submit = submit.push_next(pid_info);
            }
            self.mark_render_submit_start();
            let submit_res = self
                .dev
                .submit_graphics_queue2(std::slice::from_ref(&submit), vk::Fence::null())
                .context("vkQueueSubmit2(swapchain present) failed");
            self.mark_render_submit_end();
            submit_res?;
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

    #[test]
    fn latency_markers_map_to_expected_vk_constants() {
        assert_eq!(
            LatencyMarker::SimulationStart.to_vk(),
            vk::LatencyMarkerNV::SIMULATION_START
        );
        assert_eq!(
            LatencyMarker::SimulationEnd.to_vk(),
            vk::LatencyMarkerNV::SIMULATION_END
        );
        assert_eq!(
            LatencyMarker::RenderSubmitStart.to_vk(),
            vk::LatencyMarkerNV::RENDERSUBMIT_START
        );
        assert_eq!(
            LatencyMarker::RenderSubmitEnd.to_vk(),
            vk::LatencyMarkerNV::RENDERSUBMIT_END
        );
        assert_eq!(
            LatencyMarker::PresentStart.to_vk(),
            vk::LatencyMarkerNV::PRESENT_START
        );
        assert_eq!(
            LatencyMarker::PresentEnd.to_vk(),
            vk::LatencyMarkerNV::PRESENT_END
        );
        assert_eq!(
            LatencyMarker::OutOfBandPresentStart.to_vk(),
            vk::LatencyMarkerNV::OUT_OF_BAND_PRESENT_START
        );
        assert_eq!(
            LatencyMarker::OutOfBandPresentEnd.to_vk(),
            vk::LatencyMarkerNV::OUT_OF_BAND_PRESENT_END
        );
    }

    #[test]
    fn present_id_advances_monotonically_and_never_yields_zero() {
        assert_eq!(VulkanSwapchain::advance_present_id(1), 2);
        assert_eq!(VulkanSwapchain::advance_present_id(42), 43);
        assert_eq!(VulkanSwapchain::advance_present_id(u64::MAX), 1);
    }

    #[test]
    fn parse_present_mode_override_handles_all_variants() {
        assert_eq!(parse_present_mode_override(None), PresentModeOverride::Auto);
        assert_eq!(parse_present_mode_override(Some("")), PresentModeOverride::Auto);
        assert_eq!(parse_present_mode_override(Some("  auto ")), PresentModeOverride::Auto);
        assert_eq!(
            parse_present_mode_override(Some("FIFO")),
            PresentModeOverride::Explicit(vk::PresentModeKHR::FIFO)
        );
        assert_eq!(
            parse_present_mode_override(Some("fifo_relaxed")),
            PresentModeOverride::Explicit(vk::PresentModeKHR::FIFO_RELAXED)
        );
        assert_eq!(
            parse_present_mode_override(Some("FIFO-RELAXED")),
            PresentModeOverride::Explicit(vk::PresentModeKHR::FIFO_RELAXED)
        );
        assert_eq!(
            parse_present_mode_override(Some("immediate")),
            PresentModeOverride::Explicit(vk::PresentModeKHR::IMMEDIATE)
        );
        assert_eq!(
            parse_present_mode_override(Some("Mailbox")),
            PresentModeOverride::Explicit(vk::PresentModeKHR::MAILBOX)
        );
        assert_eq!(parse_present_mode_override(Some("bogus")), PresentModeOverride::Auto);
    }

    #[test]
    fn parse_framegen_active_respects_precedence_and_values() {
        assert!(!parse_framegen_active(None, None, None));
        assert!(!parse_framegen_active(Some("0"), None, None));
        assert!(!parse_framegen_active(Some("off"), None, None));
        assert!(!parse_framegen_active(Some("FALSE"), None, None));
        assert!(parse_framegen_active(Some("1"), None, None));
        assert!(parse_framegen_active(Some("2"), None, None));
        assert!(parse_framegen_active(Some("2x"), None, None));
        assert!(parse_framegen_active(Some("3X"), None, None));
        assert!(parse_framegen_active(Some("on"), None, None));
        // Precedence: VICTORY_VK_FRAMEGEN > VICTORY_FRAMEGEN > LARP_MVFG
        assert!(parse_framegen_active(Some("2"), Some("0"), Some("0")));
        assert!(!parse_framegen_active(Some("0"), Some("2"), Some("3x")));
        assert!(parse_framegen_active(Some(""), Some("2x"), Some("0")));
        assert!(parse_framegen_active(None, Some(""), Some("3")));
    }

    #[test]
    fn select_present_mode_covers_auto_fg_legacy_and_explicit_overrides() {
        let wine_60hz = [
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::FIFO_RELAXED,
            vk::PresentModeKHR::IMMEDIATE,
        ];
        let full = [
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::FIFO_RELAXED,
            vk::PresentModeKHR::MAILBOX,
            vk::PresentModeKHR::IMMEDIATE,
        ];
        let no_relaxed = [
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::MAILBOX,
            vk::PresentModeKHR::IMMEDIATE,
        ];

        // Legacy (MVFG OFF) auto order unchanged: MAILBOX -> IMMEDIATE -> FIFO
        assert_eq!(
            select_present_mode(&wine_60hz, PresentModeOverride::Auto, false),
            vk::PresentModeKHR::IMMEDIATE
        );
        assert_eq!(
            select_present_mode(&full, PresentModeOverride::Auto, false),
            vk::PresentModeKHR::MAILBOX
        );
        assert_eq!(
            select_present_mode(&[vk::PresentModeKHR::FIFO], PresentModeOverride::Auto, false),
            vk::PresentModeKHR::FIFO
        );

        // MVFG ON auto order: FIFO_RELAXED -> FIFO -> MAILBOX -> IMMEDIATE
        assert_eq!(
            select_present_mode(&wine_60hz, PresentModeOverride::Auto, true),
            vk::PresentModeKHR::FIFO_RELAXED
        );
        assert_eq!(
            select_present_mode(&full, PresentModeOverride::Auto, true),
            vk::PresentModeKHR::FIFO_RELAXED
        );
        assert_eq!(
            select_present_mode(&no_relaxed, PresentModeOverride::Auto, true),
            vk::PresentModeKHR::FIFO
        );
        assert_eq!(
            select_present_mode(
                &[vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::IMMEDIATE],
                PresentModeOverride::Auto,
                true
            ),
            vk::PresentModeKHR::MAILBOX
        );
        assert_eq!(
            select_present_mode(
                &[vk::PresentModeKHR::IMMEDIATE],
                PresentModeOverride::Auto,
                true
            ),
            vk::PresentModeKHR::IMMEDIATE
        );

        // Explicit overrides win over prefer_fifo, falling back cleanly to FIFO if absent
        assert_eq!(
            select_present_mode(
                &wine_60hz,
                PresentModeOverride::Explicit(vk::PresentModeKHR::IMMEDIATE),
                true
            ),
            vk::PresentModeKHR::IMMEDIATE
        );
        assert_eq!(
            select_present_mode(
                &wine_60hz,
                PresentModeOverride::Explicit(vk::PresentModeKHR::MAILBOX),
                true
            ),
            vk::PresentModeKHR::FIFO
        );
        assert_eq!(
            select_present_mode(
                &full,
                PresentModeOverride::Explicit(vk::PresentModeKHR::FIFO),
                false
            ),
            vk::PresentModeKHR::FIFO
        );
        assert_eq!(
            select_present_mode(
                &no_relaxed,
                PresentModeOverride::Explicit(vk::PresentModeKHR::FIFO_RELAXED),
                true
            ),
            vk::PresentModeKHR::FIFO
        );
    }

    #[test]
    fn classify_present_wait_result_handles_success_suboptimal_timeout_and_errors() {
        assert!(VulkanSwapchain::classify_present_wait_result(Ok(())));
        assert!(VulkanSwapchain::classify_present_wait_result(Err(
            vk::Result::SUBOPTIMAL_KHR
        )));
        assert!(!VulkanSwapchain::classify_present_wait_result(Err(
            vk::Result::TIMEOUT
        )));
        assert!(!VulkanSwapchain::classify_present_wait_result(Err(
            vk::Result::ERROR_OUT_OF_DATE_KHR
        )));
        assert!(!VulkanSwapchain::classify_present_wait_result(Err(
            vk::Result::ERROR_DEVICE_LOST
        )));
    }

    #[test]
    fn generation_advances_monotonically_and_never_yields_zero() {
        let mut cur_gen = 1u64;
        for expected in 2u64..=16 {
            let next = VulkanSwapchain::advance_generation(cur_gen);
            assert!(next > cur_gen, "generation must advance monotonically");
            assert_eq!(next, expected);
            cur_gen = next;
        }
        assert_eq!(VulkanSwapchain::advance_generation(0), 1);
        assert_eq!(VulkanSwapchain::advance_generation(u64::MAX), 1);
    }

    #[test]
    fn parse_framegen_multiplier_handles_aliases_and_modes() {
        assert_eq!(parse_framegen_multiplier(None, None, None), 0);
        assert_eq!(parse_framegen_multiplier(Some("0"), None, None), 0);
        assert_eq!(parse_framegen_multiplier(Some("off"), None, None), 0);
        assert_eq!(parse_framegen_multiplier(Some("bogus"), None, None), 0);
        assert_eq!(parse_framegen_multiplier(Some("1"), None, None), 2);
        assert_eq!(parse_framegen_multiplier(Some("2"), None, None), 2);
        assert_eq!(parse_framegen_multiplier(Some("2x"), None, None), 2);
        assert_eq!(parse_framegen_multiplier(Some("on"), None, None), 2);
        assert_eq!(parse_framegen_multiplier(Some("3"), None, None), 3);
        assert_eq!(parse_framegen_multiplier(Some("3X"), None, None), 3);
        assert_eq!(parse_framegen_multiplier(Some("4"), None, None), 4);
        assert_eq!(parse_framegen_multiplier(Some("4x"), None, None), 4);
        // Precedence: VICTORY_VK_FRAMEGEN > VICTORY_FRAMEGEN > LARP_MVFG
        assert_eq!(parse_framegen_multiplier(Some("3"), Some("2"), Some("0")), 3);
        assert_eq!(parse_framegen_multiplier(Some("0"), Some("3"), Some("2")), 0);
        assert_eq!(parse_framegen_multiplier(Some(""), Some("3x"), Some("2")), 3);
        assert_eq!(parse_framegen_multiplier(None, Some(""), Some("3")), 3);
    }

    #[test]
    fn select_swapchain_image_count_scales_for_framegen_and_clamps_to_caps() {
        // RTX 3070 Ti surface caps: min=3, max=8
        assert_eq!(select_swapchain_image_count(3, 8, 0), 4);
        assert_eq!(select_swapchain_image_count(3, 8, 2), 4);
        assert_eq!(select_swapchain_image_count(3, 8, 3), 5);
        assert_eq!(select_swapchain_image_count(3, 8, 4), 5);

        // Tighter surface caps: min=3, max=4 (clamped cleanly to max=4)
        assert_eq!(select_swapchain_image_count(3, 4, 0), 4);
        assert_eq!(select_swapchain_image_count(3, 4, 2), 4);
        assert_eq!(select_swapchain_image_count(3, 4, 3), 4);

        // 2-min-image surface with headroom: min=2, max=8
        assert_eq!(select_swapchain_image_count(2, 8, 0), 3);
        assert_eq!(select_swapchain_image_count(2, 8, 2), 4);
        assert_eq!(select_swapchain_image_count(2, 8, 3), 5);

        // Unbounded max_image_count (0 per Vulkan spec)
        assert_eq!(select_swapchain_image_count(2, 0, 0), 3);
        assert_eq!(select_swapchain_image_count(2, 0, 2), 4);
        assert_eq!(select_swapchain_image_count(2, 0, 3), 5);

        // High min_image_count preserved above fg target
        assert_eq!(select_swapchain_image_count(6, 8, 0), 7);
        assert_eq!(select_swapchain_image_count(6, 8, 2), 7);
        assert_eq!(select_swapchain_image_count(6, 8, 3), 7);
    }

    #[test]
    fn recreate_for_framegen_selection_transitions_off_2x_3x_off() {
        let full_modes = [
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::FIFO_RELAXED,
            vk::PresentModeKHR::MAILBOX,
            vk::PresentModeKHR::IMMEDIATE,
        ];
        let wine_60hz_modes = [
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::FIFO_RELAXED,
            vk::PresentModeKHR::IMMEDIATE,
        ];

        // Sequence: 0 (Off) -> 2 (2x) -> 3 (3x) -> 0 (Off)
        let steps = [
            (
                0u32,
                false,
                3u32,
                4u32,
                vk::PresentModeKHR::MAILBOX,
                vk::PresentModeKHR::IMMEDIATE,
            ),
            (
                2u32,
                true,
                4u32,
                4u32,
                vk::PresentModeKHR::FIFO_RELAXED,
                vk::PresentModeKHR::FIFO_RELAXED,
            ),
            (
                3u32,
                true,
                5u32,
                5u32,
                vk::PresentModeKHR::FIFO_RELAXED,
                vk::PresentModeKHR::FIFO_RELAXED,
            ),
            (
                0u32,
                false,
                3u32,
                4u32,
                vk::PresentModeKHR::MAILBOX,
                vk::PresentModeKHR::IMMEDIATE,
            ),
        ];

        for (mult, exp_fifo, exp_min2_imgs, exp_min3_imgs, exp_full_pm, exp_wine_pm) in steps {
            let prefer_fifo = prefer_fifo_for_framegen_mult(mult);
            assert_eq!(
                prefer_fifo, exp_fifo,
                "prefer_fifo mismatch for framegen_mult={mult}"
            );
            assert_eq!(
                select_present_mode(&full_modes, PresentModeOverride::Auto, prefer_fifo),
                exp_full_pm,
                "full present mode mismatch for framegen_mult={mult}"
            );
            assert_eq!(
                select_present_mode(&wine_60hz_modes, PresentModeOverride::Auto, prefer_fifo),
                exp_wine_pm,
                "wine present mode mismatch for framegen_mult={mult}"
            );

            let imgs_min2 = select_swapchain_image_count(2, 8, mult);
            let imgs_min3 = select_swapchain_image_count(3, 8, mult);
            assert_eq!(imgs_min2, exp_min2_imgs);
            assert_eq!(imgs_min3, exp_min3_imgs);
            assert_eq!(
                VulkanSwapchain::render_finished_sem_count(imgs_min3 as usize),
                imgs_min3 as usize
            );
            assert_eq!(
                VulkanSwapchain::image_available_sem_count(imgs_min3 as usize),
                (imgs_min3 as usize + 1).max(3)
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn recreate_for_framegen_live_x11_transitions_off_2x_3x_off() {
        use std::ffi::c_void;

        if std::env::var_os("DISPLAY").is_none() {
            return;
        }
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        if !dev.caps.has_xlib_surface || !dev.caps.has_swapchain {
            return;
        }

        #[link(name = "X11")]
        unsafe extern "C" {
            fn XOpenDisplay(display_name: *const std::ffi::c_char) -> *mut c_void;
            fn XDefaultScreen(display: *mut c_void) -> i32;
            fn XRootWindow(display: *mut c_void, screen: i32) -> u64;
            fn XCreateSimpleWindow(
                display: *mut c_void,
                parent: u64,
                x: i32,
                y: i32,
                width: u32,
                height: u32,
                border_width: u32,
                border: u64,
                background: u64,
            ) -> u64;
            fn XMapWindow(display: *mut c_void, window: u64) -> i32;
            fn XFlush(display: *mut c_void) -> i32;
            fn XDestroyWindow(display: *mut c_void, window: u64) -> i32;
            fn XCloseDisplay(display: *mut c_void) -> i32;
        }

        let dpy = unsafe { XOpenDisplay(std::ptr::null()) };
        if dpy.is_null() {
            return;
        }
        let screen = unsafe { XDefaultScreen(dpy) };
        let root = unsafe { XRootWindow(dpy, screen) };
        let win = unsafe { XCreateSimpleWindow(dpy, root, 0, 0, 256, 256, 0, 0, 0) };
        unsafe {
            XMapWindow(dpy, win);
            XFlush(dpy);
        }

        let mut sc = unsafe { VulkanSwapchain::from_xlib(dev.clone(), dpy.cast(), win, 256, 256) }
            .expect("VulkanSwapchain::from_xlib");
        assert_eq!(sc.generation(), 1);

        let surf_caps = unsafe {
            sc.khr_surface
                .get_physical_device_surface_capabilities(dev.physical_device, sc.surface)
                .expect("surface caps")
        };
        let surf_modes = unsafe {
            sc.khr_surface
                .get_physical_device_surface_present_modes(dev.physical_device, sc.surface)
                .expect("surface modes")
        };
        let mode_override = env_present_mode_override();

        let mut expected_gen = 1u64;
        for mult in [0u32, 2, 3, 0] {
            sc.recreate_for_framegen(256, 256, mult)
                .expect("recreate_for_framegen");
            expected_gen = VulkanSwapchain::advance_generation(expected_gen);
            assert_eq!(sc.generation(), expected_gen);
            assert_eq!(sc.framegen_multiplier(), mult);
            assert_eq!(sc.prefer_fifo_for_fg, mult >= 2);

            let expected_min_imgs = select_swapchain_image_count(
                surf_caps.min_image_count,
                surf_caps.max_image_count,
                mult,
            );
            assert!(
                sc.images.len() as u32 >= expected_min_imgs,
                "swapchain image count {} < expected min {} for framegen_mult={mult}",
                sc.images.len(),
                expected_min_imgs
            );
            assert_eq!(sc.render_finished.len(), sc.images.len());
            assert_eq!(
                sc.image_available.len(),
                VulkanSwapchain::image_available_sem_count(sc.images.len())
            );
            assert_eq!(
                sc.present_mode(),
                select_present_mode(&surf_modes, mode_override, mult >= 2)
            );
        }

        // Switch back to 3x, then verify plain `recreate()` preserves framegen_mult == 3!
        sc.recreate_for_framegen(256, 256, 3)
            .expect("recreate_for_framegen(3)");
        expected_gen = VulkanSwapchain::advance_generation(expected_gen);
        assert_eq!(sc.generation(), expected_gen);
        assert_eq!(sc.framegen_multiplier(), 3);
        assert!(sc.prefer_fifo_for_fg);

        sc.recreate(320, 240).expect("recreate preserves framegen_mult");
        expected_gen = VulkanSwapchain::advance_generation(expected_gen);
        assert_eq!(sc.generation(), expected_gen);
        assert_eq!(sc.framegen_multiplier(), 3);
        assert!(sc.prefer_fifo_for_fg);
        let expected_3x_imgs = select_swapchain_image_count(
            surf_caps.min_image_count,
            surf_caps.max_image_count,
            3,
        );
        assert!(sc.images.len() as u32 >= expected_3x_imgs);

        drop(sc);
        unsafe {
            XDestroyWindow(dpy, win);
            XCloseDisplay(dpy);
        }
    }
}
