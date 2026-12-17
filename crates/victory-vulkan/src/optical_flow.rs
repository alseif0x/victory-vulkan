//! Hardware Optical Flow Accelerator (OFA) wrapper around `VK_NV_optical_flow`
//! targeting the dedicated `Fam 5` (`QUEUE_OPTICAL_FLOW_BIT_NV`) hardware engine on
//! NVIDIA RTX GPUs (Turing/Ampere/Ada/Blackwell) for Phase I4 Frame Generation.
//!
//! Computes dense hardware motion vectors (`R16G16_SFLOAT` / `R16G16_SNORM` / `R16G16_SINT`)
//! from `(prev_image, curr_image)` completely off the Graphics (`Fam 0`) and Async Compute
//! (`Fam 2`) pipelines, synchronized in GPU hardware via `VK_KHR_timeline_semaphore`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::cmd::TimelineWait;
use crate::device::{OpticalFlowCapabilities, VulkanDevice, env_flag_default_on};
use crate::sync::TimelineFence;
use crate::vram::VramAllocation;

/// Hardware optical flow output grid granularity (pixels per flow vector texel).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpticalFlowGridSize {
    Grid1x1,
    Grid2x2,
    Grid4x4,
    Grid8x8,
}

impl OpticalFlowGridSize {
    /// Grid cell size in pixels along both X and Y axes.
    pub const fn pixels(self) -> u32 {
        match self {
            Self::Grid1x1 => 1,
            Self::Grid2x2 => 2,
            Self::Grid4x4 => 4,
            Self::Grid8x8 => 8,
        }
    }

    /// Corresponding `VkOpticalFlowGridSizeFlagsNV` bit.
    pub const fn to_vk_flag(self) -> vk::OpticalFlowGridSizeFlagsNV {
        match self {
            Self::Grid1x1 => vk::OpticalFlowGridSizeFlagsNV::TYPE_1X1,
            Self::Grid2x2 => vk::OpticalFlowGridSizeFlagsNV::TYPE_2X2,
            Self::Grid4x4 => vk::OpticalFlowGridSizeFlagsNV::TYPE_4X4,
            Self::Grid8x8 => vk::OpticalFlowGridSizeFlagsNV::TYPE_8X8,
        }
    }

    /// Computes `(flow_width, flow_height)` for an input frame of `(width, height)`.
    pub const fn output_extent(self, width: u32, height: u32) -> (u32, u32) {
        let g = self.pixels();
        (width.div_ceil(g), height.div_ceil(g))
    }

    /// Selects `requested` if supported by hardware, otherwise falls back cleanly to the
    /// best supported grid size (`4x4 -> 2x2 -> 1x1 -> 8x8`), or `None` if empty.
    pub fn select_best(
        requested: Self,
        supported: vk::OpticalFlowGridSizeFlagsNV,
    ) -> Option<Self> {
        if supported.contains(requested.to_vk_flag()) {
            return Some(requested);
        }
        [Self::Grid4x4, Self::Grid2x2, Self::Grid1x1, Self::Grid8x8]
            .into_iter()
            .find(|g| supported.contains(g.to_vk_flag()))
    }
}

/// Quality/latency tradeoff preset for the hardware OFA engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpticalFlowPerformanceLevel {
    Slow,
    Medium,
    Fast,
}

impl OpticalFlowPerformanceLevel {
    pub const fn to_vk(self) -> vk::OpticalFlowPerformanceLevelNV {
        match self {
            Self::Slow => vk::OpticalFlowPerformanceLevelNV::SLOW,
            Self::Medium => vk::OpticalFlowPerformanceLevelNV::MEDIUM,
            Self::Fast => vk::OpticalFlowPerformanceLevelNV::FAST,
        }
    }
}

/// User-facing configuration for creating an [`OpticalFlowEngine`] session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpticalFlowConfig {
    pub width: u32,
    pub height: u32,
    pub input_format: vk::Format,
    /// Optional preferred flow vector output format (`None` auto-selects `R16G16_SFLOAT` ->
    /// `R16G16_SNORM` -> `R16G16_SINT` -> first driver-supported output format).
    pub preferred_flow_format: Option<vk::Format>,
    pub grid_size: OpticalFlowGridSize,
    pub performance_level: OpticalFlowPerformanceLevel,
    pub bidirectional: bool,
    pub slot_count: usize,
}

impl OpticalFlowConfig {
    /// Standard Frame-Gen preset: `4x4` grid, `Medium` performance, `R8G8B8A8_UNORM` input,
    /// auto-negotiated `R16G16_SFLOAT`/`R16G16_SNORM`/`R16G16_SINT` output.
    pub const fn frame_gen(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            input_format: vk::Format::R8G8B8A8_UNORM,
            preferred_flow_format: None,
            grid_size: OpticalFlowGridSize::Grid4x4,
            performance_level: OpticalFlowPerformanceLevel::Medium,
            bidirectional: false,
            slot_count: 2,
        }
    }

    /// Validates and resolves this configuration against physical device OFA capabilities
    /// and supported input/output image formats.
    pub fn resolve(
        &self,
        caps: &OpticalFlowCapabilities,
        supported_inputs: &[vk::Format],
        supported_outputs: &[vk::Format],
    ) -> Result<ResolvedOpticalFlowConfig> {
        if self.width == 0 || self.height == 0 {
            bail!(
                "Invalid optical flow dimensions {}x{}",
                self.width,
                self.height
            );
        }
        if caps.min_width > 0 && self.width < caps.min_width {
            bail!(
                "Optical flow width {} is below hardware minimum {}",
                self.width,
                caps.min_width
            );
        }
        if caps.min_height > 0 && self.height < caps.min_height {
            bail!(
                "Optical flow height {} is below hardware minimum {}",
                self.height,
                caps.min_height
            );
        }
        if caps.max_width > 0 && self.width > caps.max_width {
            bail!(
                "Optical flow width {} exceeds hardware maximum {}",
                self.width,
                caps.max_width
            );
        }
        if caps.max_height > 0 && self.height > caps.max_height {
            bail!(
                "Optical flow height {} exceeds hardware maximum {}",
                self.height,
                caps.max_height
            );
        }

        let Some(grid_size) =
            OpticalFlowGridSize::select_best(self.grid_size, caps.supported_output_grid_sizes)
        else {
            bail!("Hardware OFA reported no supported output grid sizes");
        };

        let input_format = select_supported_format(
            Some(self.input_format),
            &[
                vk::Format::R8G8B8A8_UNORM,
                vk::Format::B8G8R8A8_UNORM,
                vk::Format::R8_UNORM,
                vk::Format::G8_B8R8_2PLANE_420_UNORM,
            ],
            supported_inputs,
        )
        .context("Hardware OFA reported no supported input image formats")?;

        let flow_vector_format = select_supported_format(
            self.preferred_flow_format,
            &[
                vk::Format::R16G16_SFLOAT,
                vk::Format::R16G16_SNORM,
                vk::Format::R16G16_SINT,
            ],
            supported_outputs,
        )
        .context("Hardware OFA reported no supported output flow vector formats")?;

        let (flow_width, flow_height) = grid_size.output_extent(self.width, self.height);
        let bidirectional = self.bidirectional && caps.bidirectional_flow_supported;

        Ok(ResolvedOpticalFlowConfig {
            width: self.width,
            height: self.height,
            flow_width,
            flow_height,
            input_format,
            flow_vector_format,
            grid_size,
            performance_level: self.performance_level,
            bidirectional,
            slot_count: self.slot_count.max(1),
        })
    }
}

fn select_supported_format(
    preferred: Option<vk::Format>,
    fallbacks: &[vk::Format],
    supported: &[vk::Format],
) -> Option<vk::Format> {
    if let Some(pref) = preferred
        && supported.contains(&pref)
    {
        return Some(pref);
    }
    for &cand in fallbacks {
        if supported.contains(&cand) {
            return Some(cand);
        }
    }
    supported.first().copied()
}

/// Hardware-validated, resolved optical flow session configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedOpticalFlowConfig {
    pub width: u32,
    pub height: u32,
    pub flow_width: u32,
    pub flow_height: u32,
    pub input_format: vk::Format,
    pub flow_vector_format: vk::Format,
    pub grid_size: OpticalFlowGridSize,
    pub performance_level: OpticalFlowPerformanceLevel,
    pub bidirectional: bool,
    pub slot_count: usize,
}

/// `DEVICE_LOCAL` 2D `VkImage` + `VkImageView` created with `VkOpticalFlowImageFormatInfoNV`
/// so it can be bound directly to a `VK_NV_optical_flow` session (`INPUT` / `REFERENCE` /
/// `FLOW_VECTOR`) and sampled/copied across Graphics, Async Compute, and OFA queues.
pub struct OpticalFlowImage {
    dev: Arc<VulkanDevice>,
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub usage: vk::ImageUsageFlags,
    pub ofa_usage: vk::OpticalFlowUsageFlagsNV,
    sharing_mode: vk::SharingMode,
    queue_families: Vec<u32>,
    alloc: VramAllocation,
}

impl OpticalFlowImage {
    /// Returns the `VkSharingMode` configured for this image (`CONCURRENT` when Graphics
    /// and Optical Flow / Async Compute occupy distinct queue families).
    pub fn sharing_mode(&self) -> vk::SharingMode {
        self.sharing_mode
    }

    /// Returns the distinct queue family indices allowed to access this image without QFOT barriers.
    pub fn queue_families(&self) -> &[u32] {
        &self.queue_families
    }

    /// Allocates an OFA-compatible 2D `DEVICE_LOCAL` image and view.
    ///
    /// Automatically configures `SHARING_MODE_CONCURRENT` across distinct Graphics / Async
    /// Compute / Optical Flow queue families when available so Graphics/Compute shaders can
    /// read flow vectors or populate input frames without explicit QFOT ownership barriers.
    pub fn new(
        dev: Arc<VulkanDevice>,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        ofa_usage: vk::OpticalFlowUsageFlagsNV,
    ) -> Result<Self> {
        let mut qfam_indices = vec![dev.graphics_queue_family];
        for fam in [
            dev.async_compute_queue_family,
            dev.optical_flow_queue_family,
        ]
        .into_iter()
        .flatten()
        {
            if !qfam_indices.contains(&fam) {
                qfam_indices.push(fam);
            }
        }
        let sharing_mode = if qfam_indices.len() > 1 {
            vk::SharingMode::CONCURRENT
        } else {
            vk::SharingMode::EXCLUSIVE
        };

        let mut ofa_fmt_info = vk::OpticalFlowImageFormatInfoNV::default().usage(ofa_usage);
        let mut img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: width.max(1),
                height: height.max(1),
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(sharing_mode)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ofa_fmt_info);
        if sharing_mode == vk::SharingMode::CONCURRENT {
            img_info = img_info.queue_family_indices(&qfam_indices);
        }

        let image = unsafe {
            dev.device
                .create_image(&img_info, None)
                .context("vkCreateImage(OpticalFlowImage) failed")?
        };
        let req = unsafe { dev.device.get_image_memory_requirements(image) };
        let Some(mem_type) = dev.find_device_local_memory_type(req.memory_type_bits) else {
            unsafe { dev.device.destroy_image(image, None) };
            bail!("No DEVICE_LOCAL memory type for OpticalFlowImage");
        };
        let alloc = match dev
            .vram
            .allocate(&dev.device, mem_type, req.size, req.alignment)
        {
            Ok(a) => a,
            Err(e) => {
                unsafe { dev.device.destroy_image(image, None) };
                return Err(e);
            }
        };
        if let Err(e) = unsafe { dev.device.bind_image_memory(image, alloc.memory, alloc.offset) } {
            unsafe { dev.device.destroy_image(image, None) };
            dev.vram.free(&dev.device, alloc);
            return Err(e).context("vkBindImageMemory(OpticalFlowImage) failed");
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = match unsafe { dev.device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                unsafe { dev.device.destroy_image(image, None) };
                dev.vram.free(&dev.device, alloc);
                return Err(e).context("vkCreateImageView(OpticalFlowImage) failed");
            }
        };

        Ok(Self {
            dev,
            image,
            view,
            format,
            width: width.max(1),
            height: height.max(1),
            usage,
            ofa_usage,
            sharing_mode,
            queue_families: qfam_indices,
            alloc,
        })
    }
}

fn supports_ofa_image_usage(
    dev: &VulkanDevice,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
    ofa_usage: vk::OpticalFlowUsageFlagsNV,
) -> bool {
    let mut ofa_fmt_info = vk::OpticalFlowImageFormatInfoNV::default().usage(ofa_usage);
    let fmt_info = vk::PhysicalDeviceImageFormatInfo2::default()
        .format(format)
        .ty(vk::ImageType::TYPE_2D)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .push_next(&mut ofa_fmt_info);
    let mut props = vk::ImageFormatProperties2::default();
    unsafe {
        dev.instance
            .get_physical_device_image_format_properties2(dev.physical_device, &fmt_info, &mut props)
            .is_ok()
    }
}

fn coalesce_timeline_waits(waits: &[TimelineWait]) -> Vec<(vk::Semaphore, u64)> {
    let mut merged: Vec<(vk::Semaphore, u64)> = Vec::with_capacity(waits.len());
    for w in waits {
        if w.value == 0 || w.semaphore == vk::Semaphore::null() {
            continue;
        }
        if let Some(existing) = merged.iter_mut().find(|(sem, _)| *sem == w.semaphore) {
            existing.1 = existing.1.max(w.value);
        } else {
            merged.push((w.semaphore, w.value));
        }
    }
    merged
}

impl Drop for OpticalFlowImage {
    fn drop(&mut self) {
        unsafe {
            self.dev.device.destroy_image_view(self.view, None);
            self.dev.device.destroy_image(self.image, None);
        }
        self.dev.vram.free(&self.dev.device, self.alloc);
    }
}

struct OfaCommandSlot {
    cmd: vk::CommandBuffer,
    last_timeline_value: u64,
}

/// Safe hardware Optical Flow engine wrapping `VK_NV_optical_flow` on the dedicated
/// `Fam 5` (`QUEUE_OPTICAL_FLOW_BIT_NV`) queue + `VK_KHR_timeline_semaphore`.
pub struct OpticalFlowEngine {
    dev: Arc<VulkanDevice>,
    session: vk::OpticalFlowSessionNV,
    queue_family: u32,
    pool: vk::CommandPool,
    slots: Vec<OfaCommandSlot>,
    cursor: usize,
    fence: TimelineFence,
    config: ResolvedOpticalFlowConfig,
    flow_vector: OpticalFlowImage,
    backward_flow_vector: Option<OpticalFlowImage>,
    flow_initialized: bool,
    last_submitted_value: u64,
    last_host_wait_us: AtomicU64,
}

impl OpticalFlowEngine {
    /// Returns `true` when `VICTORY_VK_OFA_FG` (default `1`) is enabled and `dev` has
    /// `VK_NV_optical_flow` + a dedicated `OPTICAL_FLOW_NV` queue (`Fam 5`).
    pub fn is_supported(dev: &VulkanDevice) -> bool {
        env_flag_default_on("VICTORY_VK_OFA_FG") && dev.supports_optical_flow()
    }

    /// Attempts to create a hardware [`OpticalFlowEngine`], returning `Ok(None)` cleanly
    /// when hardware optical flow is unsupported or disabled via `VICTORY_VK_OFA_FG=0`.
    pub fn try_new(dev: Arc<VulkanDevice>, config: OpticalFlowConfig) -> Result<Option<Self>> {
        if !Self::is_supported(&dev) {
            return Ok(None);
        }
        Self::new(dev, config).map(Some)
    }

    /// Creates a hardware [`OpticalFlowEngine`] session and allocates its output flow
    /// vector texture(s) + dedicated `Fam 5` command pool and timeline semaphore.
    pub fn new(dev: Arc<VulkanDevice>, config: OpticalFlowConfig) -> Result<Self> {
        if !Self::is_supported(&dev) {
            bail!(
                "VK_NV_optical_flow is unavailable (supported={}, env VICTORY_VK_OFA_FG={})",
                dev.supports_optical_flow(),
                env_flag_default_on("VICTORY_VK_OFA_FG")
            );
        }
        let Some(queue_family) = dev.optical_flow_queue_family else {
            bail!("Device has no OPTICAL_FLOW_NV queue family");
        };
        let Some(ext_ofa) = dev.ext_optical_flow.as_ref() else {
            bail!("Device missing VK_NV_optical_flow device dispatch table");
        };

        let supported_inputs =
            dev.query_optical_flow_image_formats(vk::OpticalFlowUsageFlagsNV::INPUT)?;
        let supported_outputs =
            dev.query_optical_flow_image_formats(vk::OpticalFlowUsageFlagsNV::OUTPUT)?;
        let resolved = config.resolve(&dev.caps.optical_flow, &supported_inputs, &supported_outputs)?;

        let mut session_flags = vk::OpticalFlowSessionCreateFlagsNV::empty();
        if resolved.bidirectional {
            session_flags |= vk::OpticalFlowSessionCreateFlagsNV::BOTH_DIRECTIONS;
        }
        let create_info = vk::OpticalFlowSessionCreateInfoNV::default()
            .width(resolved.width)
            .height(resolved.height)
            .image_format(resolved.input_format)
            .flow_vector_format(resolved.flow_vector_format)
            .output_grid_size(resolved.grid_size.to_vk_flag())
            .performance_level(resolved.performance_level.to_vk())
            .flags(session_flags);

        let mut session = vk::OpticalFlowSessionNV::null();
        unsafe {
            (ext_ofa.fp().create_optical_flow_session_nv)(
                dev.device.handle(),
                &create_info,
                std::ptr::null(),
                &mut session,
            )
            .result()
            .context("vkCreateOpticalFlowSessionNV failed")?;
        }

        let destroy_session = |dev: &VulkanDevice, s: vk::OpticalFlowSessionNV| {
            if let Some(ext) = dev.ext_optical_flow.as_ref() {
                unsafe {
                    (ext.fp().destroy_optical_flow_session_nv)(
                        dev.device.handle(),
                        s,
                        std::ptr::null(),
                    );
                }
            }
        };

        let mut out_usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC;
        if supports_ofa_image_usage(
            &dev,
            resolved.flow_vector_format,
            out_usage | vk::ImageUsageFlags::STORAGE,
            vk::OpticalFlowUsageFlagsNV::OUTPUT,
        ) {
            out_usage |= vk::ImageUsageFlags::STORAGE;
        }
        let flow_vector = match OpticalFlowImage::new(
            dev.clone(),
            resolved.flow_width,
            resolved.flow_height,
            resolved.flow_vector_format,
            out_usage,
            vk::OpticalFlowUsageFlagsNV::OUTPUT,
        ) {
            Ok(img) => img,
            Err(e) => {
                destroy_session(&dev, session);
                return Err(e);
            }
        };

        let backward_flow_vector = if resolved.bidirectional {
            match OpticalFlowImage::new(
                dev.clone(),
                resolved.flow_width,
                resolved.flow_height,
                resolved.flow_vector_format,
                out_usage,
                vk::OpticalFlowUsageFlagsNV::OUTPUT,
            ) {
                Ok(img) => Some(img),
                Err(e) => {
                    destroy_session(&dev, session);
                    return Err(e);
                }
            }
        } else {
            None
        };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(queue_family);
        let pool = match unsafe { dev.device.create_command_pool(&pool_info, None) } {
            Ok(p) => p,
            Err(e) => {
                destroy_session(&dev, session);
                return Err(e).context("vkCreateCommandPool(OpticalFlowEngine) failed");
            }
        };

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(resolved.slot_count as u32);
        let cmds = match unsafe { dev.device.allocate_command_buffers(&alloc_info) } {
            Ok(c) => c,
            Err(e) => {
                unsafe { dev.device.destroy_command_pool(pool, None) };
                destroy_session(&dev, session);
                return Err(e).context("vkAllocateCommandBuffers(OpticalFlowEngine) failed");
            }
        };

        let fence = match TimelineFence::new(dev.clone(), 0) {
            Ok(f) => f,
            Err(e) => {
                unsafe { dev.device.destroy_command_pool(pool, None) };
                destroy_session(&dev, session);
                return Err(e);
            }
        };

        let slots = cmds
            .into_iter()
            .map(|cmd| OfaCommandSlot {
                cmd,
                last_timeline_value: 0,
            })
            .collect();

        tracing::info!(
            width = resolved.width,
            height = resolved.height,
            flow_w = resolved.flow_width,
            flow_h = resolved.flow_height,
            input_format = ?resolved.input_format,
            flow_format = ?resolved.flow_vector_format,
            grid = ?resolved.grid_size,
            bidirectional = resolved.bidirectional,
            queue_family,
            "[victory-vulkan] VK_NV_optical_flow hardware engine initialized"
        );

        Ok(Self {
            dev,
            session,
            queue_family,
            pool,
            slots,
            cursor: 0,
            fence,
            config: resolved,
            flow_vector,
            backward_flow_vector,
            flow_initialized: false,
            last_submitted_value: 0,
            last_host_wait_us: AtomicU64::new(0),
        })
    }

    /// Creates an OFA `INPUT`-compatible 2D image matching this session's dimensions and
    /// negotiated `input_format` (usable as `TRANSFER_DST | SAMPLED` for populating frames).
    pub fn create_input_image(&self) -> Result<OpticalFlowImage> {
        OpticalFlowImage::new(
            self.dev.clone(),
            self.config.width,
            self.config.height,
            self.config.input_format,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            vk::OpticalFlowUsageFlagsNV::INPUT,
        )
    }

    /// Resolved session configuration (dimensions, negotiated formats, grid size).
    pub fn config(&self) -> &ResolvedOpticalFlowConfig {
        &self.config
    }

    /// Dedicated hardware OFA queue family index (`Fam 5`).
    pub fn queue_family(&self) -> u32 {
        self.queue_family
    }

    /// Primary optical flow vector output image (`VK_OPTICAL_FLOW_SESSION_BINDING_POINT_FLOW_VECTOR_NV`).
    ///
    /// Per `VK_NV_optical_flow` (and verified on RTX `Fam 5` silicon), when `execute(prev, curr, ...)`
    /// binds `prev` as `REFERENCE` and `curr` as `INPUT`, this map stores flow vectors from
    /// `INPUT (curr)` -> `REFERENCE (prev)` (`-dx` for a feature moving by `+dx` from `prev` to `curr`).
    pub fn flow_vector_image(&self) -> &OpticalFlowImage {
        &self.flow_vector
    }

    /// Backward optical flow vector output image (`VK_OPTICAL_FLOW_SESSION_BINDING_POINT_BACKWARD_FLOW_VECTOR_NV`)
    /// when `bidirectional == true`.
    ///
    /// Per `VK_NV_optical_flow` (and verified on RTX `Fam 5` silicon), when `execute(prev, curr, ...)`
    /// binds `prev` as `REFERENCE` and `curr` as `INPUT`, this map stores flow vectors from
    /// `REFERENCE (prev)` -> `INPUT (curr)` (`+dx` for a feature moving by `+dx` from `prev` to `curr`).
    pub fn backward_flow_vector_image(&self) -> Option<&OpticalFlowImage> {
        self.backward_flow_vector.as_ref()
    }

    /// Negotiated output flow vector format.
    pub fn flow_vector_format(&self) -> vk::Format {
        self.config.flow_vector_format
    }

    /// Output flow vector grid resolution `(flow_width, flow_height)`.
    pub fn flow_vector_extent(&self) -> (u32, u32) {
        (self.config.flow_width, self.config.flow_height)
    }

    /// Negotiated input frame format.
    pub fn input_format(&self) -> vk::Format {
        self.config.input_format
    }

    /// Raw `VK_KHR_timeline_semaphore` handle monotonically signaled by OFA executions.
    pub fn timeline_semaphore(&self) -> vk::Semaphore {
        self.fence.semaphore
    }

    /// Latest completed OFA timeline value without blocking.
    pub fn completed_value(&self) -> Result<u64> {
        self.fence.current_value()
    }

    /// Builds a [`TimelineWait`] targeting `timeline_value` on this OFA engine so Graphics
    /// (`Fam 0`) or Async Compute (`Fam 2`) can consume flow vectors in hardware with zero CPU stalls.
    pub fn timeline_wait(
        &self,
        timeline_value: u64,
        dst_stage: vk::PipelineStageFlags2,
    ) -> TimelineWait {
        TimelineWait::new(self.fence.semaphore, timeline_value, dst_stage)
    }

    /// Blocks the host until `timeline_value` finishes on the OFA queue.
    pub fn wait_host(&self, timeline_value: u64, timeout_ns: u64) -> Result<()> {
        if timeline_value == 0 {
            return Ok(());
        }
        self.fence.wait_host(timeline_value, timeout_ns)
    }

    /// Waits on the host for all in-flight OFA executions to complete.
    pub fn wait_idle(&self) -> Result<()> {
        self.wait_host(self.last_submitted_value, u64::MAX)
    }

    /// Returns and clears the host-side `vkWaitSemaphores` wait duration (in microseconds)
    /// spent inside the most recent [`Self::execute`] call.
    #[inline]
    pub fn take_last_host_wait_us(&self) -> u64 {
        self.last_host_wait_us.swap(0, Ordering::Relaxed)
    }

    fn bind_image(
        &self,
        binding_point: vk::OpticalFlowSessionBindingPointNV,
        view: vk::ImageView,
        layout: vk::ImageLayout,
    ) -> Result<()> {
        let Some(ext_ofa) = self.dev.ext_optical_flow.as_ref() else {
            bail!("Missing VK_NV_optical_flow dispatch table");
        };
        unsafe {
            (ext_ofa.fp().bind_optical_flow_session_image_nv)(
                self.dev.device.handle(),
                self.session,
                binding_point,
                view,
                layout,
            )
            .result()
            .with_context(|| format!("vkBindOpticalFlowSessionImageNV({binding_point:?}) failed"))
        }
    }

    /// Executes hardware optical flow estimation from `(prev_image_view, curr_image_view)` on
    /// the dedicated `Fam 5` OFA queue via `vkQueueSubmit2` + `VK_KHR_timeline_semaphore`.
    ///
    /// Both `prev_image_view` (`REFERENCE`) and `curr_image_view` (`INPUT`) must belong to
    /// OFA-compatible images (created with `VkOpticalFlowImageFormatInfoNV(INPUT)`) currently
    /// in `VK_IMAGE_LAYOUT_GENERAL`.
    ///
    /// `waits` may include Graphics (`Fam 0`) or Async Compute (`Fam 2`) timeline wait points
    /// so OFA begins automatically in hardware the instant the frame images are ready.
    /// Returns the signaled OFA timeline semaphore value.
    pub fn execute(
        &mut self,
        prev_image_view: vk::ImageView,
        curr_image_view: vk::ImageView,
        waits: &[TimelineWait],
        disable_temporal_hints: bool,
    ) -> Result<u64> {
        self.last_host_wait_us.store(0, Ordering::Relaxed);

        // Per VK_NV_optical_flow, session bindings must not be modified while an earlier
        // vkCmdOpticalFlowExecuteNV on the same session is still executing.
        if self.last_submitted_value > 0 {
            let done = self.fence.current_value()?;
            if done < self.last_submitted_value {
                let wait_start = Instant::now();
                let wait_res = self.fence.wait_host(self.last_submitted_value, u64::MAX);
                let wait_us = u64::try_from(wait_start.elapsed().as_micros()).unwrap_or(u64::MAX);
                self.last_host_wait_us.fetch_add(wait_us, Ordering::Relaxed);
                wait_res?;
            }
        }

        let slot_idx = self.cursor % self.slots.len();
        self.cursor = self.cursor.wrapping_add(1);
        let prev_slot_val = self.slots[slot_idx].last_timeline_value;
        if prev_slot_val > 0 {
            let done = self.fence.current_value()?;
            if done < prev_slot_val {
                let wait_start = Instant::now();
                let wait_res = self.fence.wait_host(prev_slot_val, u64::MAX);
                let wait_us = u64::try_from(wait_start.elapsed().as_micros()).unwrap_or(u64::MAX);
                self.last_host_wait_us.fetch_add(wait_us, Ordering::Relaxed);
                wait_res?;
            }
        }

        // Bind REFERENCE (prev), INPUT (curr), FLOW_VECTOR (forward), and optional BACKWARD_FLOW_VECTOR.
        self.bind_image(
            vk::OpticalFlowSessionBindingPointNV::REFERENCE,
            prev_image_view,
            vk::ImageLayout::GENERAL,
        )?;
        self.bind_image(
            vk::OpticalFlowSessionBindingPointNV::INPUT,
            curr_image_view,
            vk::ImageLayout::GENERAL,
        )?;
        self.bind_image(
            vk::OpticalFlowSessionBindingPointNV::FLOW_VECTOR,
            self.flow_vector.view,
            vk::ImageLayout::GENERAL,
        )?;
        if let Some(ref bwd) = self.backward_flow_vector {
            self.bind_image(
                vk::OpticalFlowSessionBindingPointNV::BACKWARD_FLOW_VECTOR,
                bwd.view,
                vk::ImageLayout::GENERAL,
            )?;
        }

        let Some(ext_ofa) = self.dev.ext_optical_flow.as_ref() else {
            bail!("Missing VK_NV_optical_flow dispatch table");
        };
        let cmd = self.slots[slot_idx].cmd;
        let d = &self.dev.device;
        let subresource = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let (old_flow_layout, pre_src_stage, pre_src_access) = if self.flow_initialized {
            (
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::OPTICAL_FLOW_NV,
                vk::AccessFlags2::OPTICAL_FLOW_WRITE_NV,
            )
        } else {
            (
                vk::ImageLayout::UNDEFINED,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
            )
        };

        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .context("vkResetCommandBuffer(OpticalFlowEngine) failed")?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            d.begin_command_buffer(cmd, &begin)
                .context("vkBeginCommandBuffer(OpticalFlowEngine) failed")?;

            let mut pre_barriers = Vec::with_capacity(2);
            pre_barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(pre_src_stage)
                    .src_access_mask(pre_src_access)
                    .dst_stage_mask(vk::PipelineStageFlags2::OPTICAL_FLOW_NV)
                    .dst_access_mask(vk::AccessFlags2::OPTICAL_FLOW_WRITE_NV)
                    .old_layout(old_flow_layout)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(self.flow_vector.image)
                    .subresource_range(subresource),
            );
            if let Some(ref bwd) = self.backward_flow_vector {
                pre_barriers.push(
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(pre_src_stage)
                        .src_access_mask(pre_src_access)
                        .dst_stage_mask(vk::PipelineStageFlags2::OPTICAL_FLOW_NV)
                        .dst_access_mask(vk::AccessFlags2::OPTICAL_FLOW_WRITE_NV)
                        .old_layout(old_flow_layout)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(bwd.image)
                        .subresource_range(subresource),
                );
            }
            let pre_dep = vk::DependencyInfo::default().image_memory_barriers(&pre_barriers);
            d.cmd_pipeline_barrier2(cmd, &pre_dep);

            let exec_flags = if disable_temporal_hints {
                vk::OpticalFlowExecuteFlagsNV::DISABLE_TEMPORAL_HINTS
            } else {
                vk::OpticalFlowExecuteFlagsNV::empty()
            };
            let exec_info = vk::OpticalFlowExecuteInfoNV::default().flags(exec_flags);
            (ext_ofa.fp().cmd_optical_flow_execute_nv)(cmd, self.session, &exec_info);

            // Make OFA writes available in VK_IMAGE_LAYOUT_GENERAL for cross-queue
            // consumption by Graphics (`Fam 0`) / Async Compute (`Fam 2`) before signaling `self.fence`.
            let post_mem_barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::OPTICAL_FLOW_NV)
                .src_access_mask(vk::AccessFlags2::OPTICAL_FLOW_WRITE_NV)
                .dst_stage_mask(vk::PipelineStageFlags2::NONE)
                .dst_access_mask(vk::AccessFlags2::NONE);
            let mut post_img_barriers = Vec::with_capacity(2);
            post_img_barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::OPTICAL_FLOW_NV)
                    .src_access_mask(vk::AccessFlags2::OPTICAL_FLOW_WRITE_NV)
                    .dst_stage_mask(vk::PipelineStageFlags2::NONE)
                    .dst_access_mask(vk::AccessFlags2::NONE)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .image(self.flow_vector.image)
                    .subresource_range(subresource),
            );
            if let Some(ref bwd) = self.backward_flow_vector {
                post_img_barriers.push(
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::OPTICAL_FLOW_NV)
                        .src_access_mask(vk::AccessFlags2::OPTICAL_FLOW_WRITE_NV)
                        .dst_stage_mask(vk::PipelineStageFlags2::NONE)
                        .dst_access_mask(vk::AccessFlags2::NONE)
                        .old_layout(vk::ImageLayout::GENERAL)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(bwd.image)
                        .subresource_range(subresource),
                );
            }
            let post_dep = vk::DependencyInfo::default()
                .memory_barriers(std::slice::from_ref(&post_mem_barrier))
                .image_memory_barriers(&post_img_barriers);
            d.cmd_pipeline_barrier2(cmd, &post_dep);

            d.end_command_buffer(cmd)
                .context("vkEndCommandBuffer(OpticalFlowEngine) failed")?;
        }

        let signal_val = self.fence.reserve_signal();
        let merged_waits = coalesce_timeline_waits(waits);
        let vk_waits: Vec<vk::SemaphoreSubmitInfo<'_>> = merged_waits
            .into_iter()
            .map(|(semaphore, value)| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(semaphore)
                    .value(value)
                    .stage_mask(vk::PipelineStageFlags2::OPTICAL_FLOW_NV)
            })
            .collect();
        let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
        let sig_info = vk::SemaphoreSubmitInfo::default()
            .semaphore(self.fence.semaphore)
            .value(signal_val)
            .stage_mask(vk::PipelineStageFlags2::OPTICAL_FLOW_NV);
        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&vk_waits)
            .command_buffer_infos(std::slice::from_ref(&cmd_info))
            .signal_semaphore_infos(std::slice::from_ref(&sig_info));

        self.dev
            .submit_optical_flow_queue2(std::slice::from_ref(&submit), vk::Fence::null())?;

        self.slots[slot_idx].last_timeline_value = signal_val;
        self.last_submitted_value = signal_val;
        self.flow_initialized = true;
        Ok(signal_val)
    }

    /// Executes hardware optical flow and blocks the host until completion.
    pub fn execute_and_wait(
        &mut self,
        prev_image_view: vk::ImageView,
        curr_image_view: vk::ImageView,
        waits: &[TimelineWait],
        disable_temporal_hints: bool,
    ) -> Result<u64> {
        let val = self.execute(prev_image_view, curr_image_view, waits, disable_temporal_hints)?;
        self.wait_host(val, u64::MAX)?;
        Ok(val)
    }
}

impl Drop for OpticalFlowEngine {
    fn drop(&mut self) {
        let _ = self.wait_idle();
        if let Some(ext_ofa) = self.dev.ext_optical_flow.as_ref() {
            unsafe {
                (ext_ofa.fp().destroy_optical_flow_session_nv)(
                    self.dev.device.handle(),
                    self.session,
                    std::ptr::null(),
                );
            }
        }
        unsafe {
            self.dev.device.destroy_command_pool(self.pool, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::{AsyncTransferRing, CommandRing};

    fn sample_caps() -> OpticalFlowCapabilities {
        OpticalFlowCapabilities {
            supported_output_grid_sizes: vk::OpticalFlowGridSizeFlagsNV::TYPE_1X1
                | vk::OpticalFlowGridSizeFlagsNV::TYPE_2X2
                | vk::OpticalFlowGridSizeFlagsNV::TYPE_4X4,
            supported_hint_grid_sizes: vk::OpticalFlowGridSizeFlagsNV::TYPE_4X4
                | vk::OpticalFlowGridSizeFlagsNV::TYPE_8X8,
            hint_supported: true,
            cost_supported: true,
            bidirectional_flow_supported: true,
            global_flow_supported: false,
            min_width: 32,
            min_height: 32,
            max_width: 4096,
            max_height: 4096,
            max_num_regions_of_interest: 0,
        }
    }

    #[test]
    fn grid_sizing_and_fallback_selection() {
        assert_eq!(OpticalFlowGridSize::Grid1x1.output_extent(1920, 1080), (1920, 1080));
        assert_eq!(OpticalFlowGridSize::Grid2x2.output_extent(1920, 1080), (960, 540));
        assert_eq!(OpticalFlowGridSize::Grid4x4.output_extent(1920, 1080), (480, 270));
        assert_eq!(OpticalFlowGridSize::Grid4x4.output_extent(1921, 1081), (481, 271));
        assert_eq!(OpticalFlowGridSize::Grid8x8.output_extent(1920, 1080), (240, 135));

        let amp_grids = vk::OpticalFlowGridSizeFlagsNV::TYPE_1X1
            | vk::OpticalFlowGridSizeFlagsNV::TYPE_2X2
            | vk::OpticalFlowGridSizeFlagsNV::TYPE_4X4;
        assert_eq!(
            OpticalFlowGridSize::select_best(OpticalFlowGridSize::Grid4x4, amp_grids),
            Some(OpticalFlowGridSize::Grid4x4)
        );
        // Unsupported 8x8 cleanly falls back to 4x4.
        assert_eq!(
            OpticalFlowGridSize::select_best(OpticalFlowGridSize::Grid8x8, amp_grids),
            Some(OpticalFlowGridSize::Grid4x4)
        );
        // Empty supported mask returns None.
        assert_eq!(
            OpticalFlowGridSize::select_best(
                OpticalFlowGridSize::Grid4x4,
                vk::OpticalFlowGridSizeFlagsNV::empty()
            ),
            None
        );
    }

    #[test]
    fn session_config_negotiates_formats_bounds_and_fallback() {
        let caps = sample_caps();
        let inputs = [vk::Format::B8G8R8A8_UNORM, vk::Format::R8_UNORM];
        let outputs_sfloat = [vk::Format::R16G16_SFLOAT, vk::Format::R16G16_SINT];
        let outputs_snorm = [vk::Format::R16G16_SNORM];

        // Prefers R16G16_SFLOAT when available; falls back input RGBA8 -> BGRA8 cleanly.
        let cfg = OpticalFlowConfig::frame_gen(1920, 1080);
        let res = cfg.resolve(&caps, &inputs, &outputs_sfloat).unwrap();
        assert_eq!(res.input_format, vk::Format::B8G8R8A8_UNORM);
        assert_eq!(res.flow_vector_format, vk::Format::R16G16_SFLOAT);
        assert_eq!((res.flow_width, res.flow_height), (480, 270));
        assert_eq!(res.grid_size, OpticalFlowGridSize::Grid4x4);
        assert!(!res.bidirectional);

        // Falls back to R16G16_SNORM when SFLOAT is absent.
        let res_snorm = cfg.resolve(&caps, &inputs, &outputs_snorm).unwrap();
        assert_eq!(res_snorm.flow_vector_format, vk::Format::R16G16_SNORM);

        // Clamps bidirectional to false when hardware lacks bidirectional support.
        let mut caps_no_bwd = caps.clone();
        caps_no_bwd.bidirectional_flow_supported = false;
        let mut cfg_bwd = cfg;
        cfg_bwd.bidirectional = true;
        let res_bwd = cfg_bwd.resolve(&caps_no_bwd, &inputs, &outputs_sfloat).unwrap();
        assert!(!res_bwd.bidirectional);

        // Rejects out-of-range dimensions cleanly.
        assert!(OpticalFlowConfig::frame_gen(16, 16).resolve(&caps, &inputs, &outputs_sfloat).is_err());
        assert!(OpticalFlowConfig::frame_gen(8192, 4320).resolve(&caps, &inputs, &outputs_sfloat).is_err());
        assert!(OpticalFlowConfig::frame_gen(0, 1080).resolve(&caps, &inputs, &outputs_sfloat).is_err());
        assert!(cfg.resolve(&caps, &[], &outputs_sfloat).is_err());
        assert!(cfg.resolve(&caps, &inputs, &[]).is_err());
    }

    #[test]
    fn optical_flow_executes_on_live_rtx_fam5_hardware() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let cfg = OpticalFlowConfig::frame_gen(256, 256);
        let Some(mut ofa) = OpticalFlowEngine::try_new(dev.clone(), cfg).expect("OFA try_new") else {
            return;
        };

        assert_eq!(ofa.queue_family(), dev.optical_flow_queue_family.unwrap());
        let (fw, fh) = ofa.flow_vector_extent();
        assert!(fw > 0 && fh > 0);

        // Create two OFA-compatible input frames (prev + curr), transition them to GENERAL
        // on the Graphics queue, and run real hardware optical flow on Fam 5 chained via timeline!
        let prev_img = ofa.create_input_image().expect("create prev OFA input image");
        let curr_img = ofa.create_input_image().expect("create curr OFA input image");

        let mut gfx = CommandRing::with_slots(dev.clone(), 2).expect("create gfx ring");
        let sub = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let prep_val = {
            let mut rec = gfx.begin().expect("gfx begin");
            rec.image_barrier(
                prev_img.image,
                sub,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE,
            );
            rec.image_barrier(
                curr_img.image,
                sub,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE,
            );
            rec.submit().expect("gfx prep submit")
        };

        // Run OFA on Fam 5 waiting in hardware on Graphics prep timeline!
        let ofa_val = ofa
            .execute(
                prev_img.view,
                curr_img.view,
                &[TimelineWait::all_commands(gfx.timeline_semaphore(), prep_val)],
                true,
            )
            .expect("OFA execute on Fam 5");
        assert!(ofa_val >= 1);

        // Also test Graphics waiting on OFA timeline via submit_with_waits (zero CPU stalls)
        // and verify DMA ring + OFA coexist cleanly.
        let _dma = AsyncTransferRing::new(dev.clone()).expect("DMA ring alongside OFA");
        let consume_val = {
            let mut rec = gfx.begin().expect("gfx consume begin");
            rec.memory_barrier(
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
            rec.submit_with_waits(
                &[ofa.timeline_wait(ofa_val, vk::PipelineStageFlags2::COMPUTE_SHADER)],
                None,
                None,
            )
            .expect("gfx submit waiting on OFA timeline")
        };
        gfx.wait(consume_val).expect("wait consume_val");
        assert!(ofa.completed_value().expect("ofa completed_value") >= ofa_val);
    }

    #[test]
    fn coalesce_timeline_waits_merges_duplicates_and_filters_empty() {
        use ash::vk::Handle;

        let sem_a = vk::Semaphore::from_raw(11);
        let sem_b = vk::Semaphore::from_raw(22);
        let waits = [
            TimelineWait::all_commands(vk::Semaphore::null(), 5),
            TimelineWait::all_commands(sem_a, 0),
            TimelineWait::all_commands(sem_a, 7),
            TimelineWait::all_commands(sem_b, 3),
            TimelineWait::all_commands(sem_a, 12),
            TimelineWait::all_commands(sem_a, 9),
            TimelineWait::all_commands(sem_b, 2),
        ];
        let merged = coalesce_timeline_waits(&waits);
        assert_eq!(merged, vec![(sem_a, 12), (sem_b, 3)]);
    }

    struct TestHostBuffer {
        dev: Arc<VulkanDevice>,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        ptr: *mut u8,
        size: usize,
    }

    impl TestHostBuffer {
        fn new(dev: Arc<VulkanDevice>, size: usize, usage: vk::BufferUsageFlags) -> Result<Self> {
            let info = vk::BufferCreateInfo::default()
                .size(size as u64)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = unsafe { dev.device.create_buffer(&info, None)? };
            let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
            let want =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let mem_type = (0..dev.memory_properties.memory_type_count)
                .find(|&i| {
                    (req.memory_type_bits & (1u32 << i)) != 0
                        && dev.memory_properties.memory_types[i as usize]
                            .property_flags
                            .contains(want)
                })
                .context("No HOST_VISIBLE | HOST_COHERENT memory type")?;
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            let memory = unsafe { dev.device.allocate_memory(&alloc_info, None)? };
            unsafe {
                dev.device.bind_buffer_memory(buffer, memory, 0)?;
            }
            let ptr = unsafe {
                dev.device
                    .map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty())?
            } as *mut u8;
            Ok(Self {
                dev,
                buffer,
                memory,
                ptr,
                size,
            })
        }

        fn as_mut_slice(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size) }
        }

        fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.size) }
        }
    }

    impl Drop for TestHostBuffer {
        fn drop(&mut self) {
            unsafe {
                self.dev.device.unmap_memory(self.memory);
                self.dev.device.destroy_buffer(self.buffer, None);
                self.dev.device.free_memory(self.memory, None);
            }
        }
    }

    #[test]
    fn optical_flow_bidirectional_and_timeline_chain_on_live_rtx_fam5() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        if !OpticalFlowEngine::is_supported(&dev) {
            return;
        }
        let width = 256u32;
        let height = 256u32;
        let mut cfg = OpticalFlowConfig::frame_gen(width, height);
        cfg.bidirectional = true;
        let Some(mut ofa) = OpticalFlowEngine::try_new(dev.clone(), cfg).expect("OFA try_new") else {
            return;
        };

        assert!(
            dev.caps.optical_flow.bidirectional_flow_supported,
            "Expected live RTX hardware OFA to support bidirectional flow"
        );
        assert!(ofa.config().bidirectional);
        let fwd_img = ofa.flow_vector_image();
        let bwd_img = ofa
            .backward_flow_vector_image()
            .expect("backward_flow_vector_image must be Some when bidirectional=true");

        let ofa_fam = dev.optical_flow_queue_family.unwrap();
        let distinct_qfams = dev.graphics_queue_family != ofa_fam;
        assert!(fwd_img.usage.contains(vk::ImageUsageFlags::SAMPLED));
        assert!(bwd_img.usage.contains(vk::ImageUsageFlags::SAMPLED));
        if distinct_qfams {
            assert_eq!(fwd_img.sharing_mode(), vk::SharingMode::CONCURRENT);
            assert_eq!(bwd_img.sharing_mode(), vk::SharingMode::CONCURRENT);
            assert!(fwd_img.queue_families().contains(&dev.graphics_queue_family));
            assert!(fwd_img.queue_families().contains(&ofa_fam));
            assert!(bwd_img.queue_families().contains(&dev.graphics_queue_family));
            assert!(bwd_img.queue_families().contains(&ofa_fam));
        }

        let prev_img = ofa.create_input_image().expect("create prev OFA input image");
        let curr_img = ofa.create_input_image().expect("create curr OFA input image");
        assert!(
            prev_img
                .usage
                .contains(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
        );
        assert!(
            curr_img
                .usage
                .contains(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
        );
        if distinct_qfams {
            assert_eq!(prev_img.sharing_mode(), vk::SharingMode::CONCURRENT);
            assert_eq!(curr_img.sharing_mode(), vk::SharingMode::CONCURRENT);
            assert!(prev_img.queue_families().contains(&dev.graphics_queue_family));
            assert!(prev_img.queue_families().contains(&ofa_fam));
        }

        let (fw, fh) = ofa.flow_vector_extent();
        let flow_fmt = ofa.flow_vector_format();
        eprintln!(
            "[OFA live test] input_fmt={:?} flow_fmt={:?} flow_extent={}x{} out_usage={:?} fwd_qfam={:?}",
            ofa.input_format(),
            flow_fmt,
            fw,
            fh,
            fwd_img.usage,
            fwd_img.queue_families(),
        );

        // Synthesize two 256x256 textured RGBA8 frames where every feature at (x, y) in `prev`
        // moves rigidly to (x + SHIFT_X, y) in `curr` (dx = +8 px, dy = 0 px).
        const SHIFT_X: i32 = 8;
        let sample_pattern = |x: i32, y: i32| -> [u8; 4] {
            let gx = x.rem_euclid(32);
            let gy = y.rem_euclid(32);
            let checker = ((x.div_euclid(16) ^ y.div_euclid(16)) & 1) as u8;
            let wave_x = (((x as f32) * 0.27).sin() * 55.0 + 128.0) as u8;
            let wave_y = (((y as f32) * 0.31).cos() * 55.0 + 128.0) as u8;
            let ring = if (gx - 16) * (gx - 16) + (gy - 16) * (gy - 16) < 49 {
                235u8
            } else {
                30u8
            };
            let luma = if checker != 0 {
                wave_x.saturating_add(ring / 3)
            } else {
                wave_y.saturating_sub(ring / 4)
            };
            [luma, luma, luma, 255]
        };

        let frame_bytes = (width * height * 4) as usize;
        let mut prev_stage =
            TestHostBuffer::new(dev.clone(), frame_bytes, vk::BufferUsageFlags::TRANSFER_SRC)
                .expect("prev_stage");
        let mut curr_stage =
            TestHostBuffer::new(dev.clone(), frame_bytes, vk::BufferUsageFlags::TRANSFER_SRC)
                .expect("curr_stage");
        {
            let p_buf = prev_stage.as_mut_slice();
            let c_buf = curr_stage.as_mut_slice();
            for y in 0..height as i32 {
                for x in 0..width as i32 {
                    let off = ((y as u32 * width + x as u32) * 4) as usize;
                    let p_px = sample_pattern(x, y);
                    let c_px = sample_pattern(x - SHIFT_X, y);
                    p_buf[off..off + 4].copy_from_slice(&p_px);
                    c_buf[off..off + 4].copy_from_slice(&c_px);
                }
            }
        }

        let flow_bytes = (fw * fh * 4) as usize;
        let fwd_readback =
            TestHostBuffer::new(dev.clone(), flow_bytes, vk::BufferUsageFlags::TRANSFER_DST)
                .expect("fwd_readback");
        let bwd_readback =
            TestHostBuffer::new(dev.clone(), flow_bytes, vk::BufferUsageFlags::TRANSFER_DST)
                .expect("bwd_readback");

        let mut gfx = CommandRing::with_slots(dev.clone(), 4).expect("create gfx ring");
        let sub = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let sub_layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let copy_in = vk::BufferImageCopy::default()
            .image_subresource(sub_layers)
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });

        // 1. Fam 0: copy synthetic prev & curr frames into OFA inputs and transition -> GENERAL.
        let prior_seq = {
            let rec = gfx.begin().expect("prior begin");
            rec.submit().expect("prior submit")
        };
        let copy_seq = {
            let mut rec = gfx.begin().expect("copy begin");
            for img in [prev_img.image, curr_img.image] {
                rec.image_barrier(
                    img,
                    sub,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
            }
            rec.copy_buffer_to_image(
                prev_stage.buffer,
                prev_img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                std::slice::from_ref(&copy_in),
            );
            rec.copy_buffer_to_image(
                curr_stage.buffer,
                curr_img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                std::slice::from_ref(&copy_in),
            );
            for img in [prev_img.image, curr_img.image] {
                rec.image_barrier(
                    img,
                    sub,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_READ,
                );
            }
            rec.submit().expect("copy submit")
        };

        // 2. Fam 5: chain OFA waiting on BOTH copy_seq and prior_seq (zero CPU wait!).
        let ofa_seq1 = ofa
            .execute(
                prev_img.view,
                curr_img.view,
                &[
                    TimelineWait::all_commands(gfx.timeline_semaphore(), copy_seq),
                    TimelineWait::all_commands(gfx.timeline_semaphore(), prior_seq),
                ],
                true,
            )
            .expect("bidirectional OFA execute #1");
        assert!(ofa_seq1 >= 1);

        // 3. Fam 0: wait on Fam 5 via timeline semaphore and read back both flow images directly
        //    from VK_IMAGE_LAYOUT_GENERAL (zero QFOT barrier!).
        let copy_flow = vk::BufferImageCopy::default()
            .image_subresource(sub_layers)
            .image_extent(vk::Extent3D {
                width: fw,
                height: fh,
                depth: 1,
            });
        let fwd_raw_img = ofa.flow_vector_image().image;
        let bwd_raw_img = ofa.backward_flow_vector_image().unwrap().image;
        let readback_seq = {
            let mut rec = gfx.begin().expect("readback begin");
            rec.memory_barrier(
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            );
            rec.copy_image_to_buffer(
                fwd_raw_img,
                vk::ImageLayout::GENERAL,
                fwd_readback.buffer,
                std::slice::from_ref(&copy_flow),
            );
            rec.copy_image_to_buffer(
                bwd_raw_img,
                vk::ImageLayout::GENERAL,
                bwd_readback.buffer,
                std::slice::from_ref(&copy_flow),
            );
            rec.host_readback_barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            rec.submit_with_waits(
                &[ofa.timeline_wait(ofa_seq1, vk::PipelineStageFlags2::TRANSFER)],
                None,
                None,
            )
            .expect("readback submit_with_waits")
        };

        gfx.wait(readback_seq).expect("wait readback_seq");
        assert!(ofa.completed_value().expect("ofa completed") >= ofa_seq1);

        // 4. Decode interior S10.5 flow vectors (skipping 16px border = 4 flow cells).
        assert_eq!(
            flow_fmt,
            vk::Format::R16G16_S10_5_NV,
            "Expected NVIDIA RTX OFA output format R16G16_S10_5_NV"
        );
        let decode_mean_px = |bytes: &[u8]| -> (f64, f64, usize) {
            let mut sum_x = 0.0f64;
            let mut sum_y = 0.0f64;
            let mut count = 0usize;
            let margin_x = (fw / 4).max(4);
            let margin_y = (fh / 4).max(4);
            for y in margin_y..(fh - margin_y) {
                for x in margin_x..(fw - margin_x) {
                    let off = ((y * fw + x) * 4) as usize;
                    let fx = i16::from_le_bytes([bytes[off], bytes[off + 1]]) as f64 / 32.0;
                    let fy = i16::from_le_bytes([bytes[off + 2], bytes[off + 3]]) as f64 / 32.0;
                    sum_x += fx;
                    sum_y += fy;
                    count += 1;
                }
            }
            (sum_x / count.max(1) as f64, sum_y / count.max(1) as f64, count)
        };

        let (fwd_mx, fwd_my, n_cells) = decode_mean_px(fwd_readback.as_slice());
        let (bwd_mx, bwd_my, _) = decode_mean_px(bwd_readback.as_slice());
        eprintln!(
            "[OFA live test] shift=(+{SHIFT_X}, 0) px over {n_cells} interior cells: \
             FLOW_VECTOR(mean)=({fwd_mx:+.2}, {fwd_my:+.2}) px, \
             BACKWARD_FLOW_VECTOR(mean)=({bwd_mx:+.2}, {bwd_my:+.2}) px"
        );
        // Per VK_NV_optical_flow spec (verified on live RTX Fam 5):
        //   FLOW_VECTOR          = INPUT (curr) -> REFERENCE (prev) = -SHIFT_X (-8.0 px)
        //   BACKWARD_FLOW_VECTOR = REFERENCE (prev) -> INPUT (curr) = +SHIFT_X (+8.0 px)
        assert!(
            fwd_mx < -4.0 && fwd_mx > -12.0,
            "Expected FLOW_VECTOR.x (INPUT->REFERENCE) near -{SHIFT_X}.0 px, got ({fwd_mx:.2}, {fwd_my:.2})"
        );
        assert!(
            bwd_mx > 4.0 && bwd_mx < 12.0,
            "Expected BACKWARD_FLOW_VECTOR.x (REFERENCE->INPUT) near +{SHIFT_X}.0 px, got ({bwd_mx:.2}, {bwd_my:.2})"
        );
        assert!(
            fwd_my.abs() < 2.0 && bwd_my.abs() < 2.0,
            "Expected near-zero vertical flow, got fwd_y={fwd_my:.2} bwd_y={bwd_my:.2}"
        );
        assert!(
            (fwd_mx + bwd_mx).abs() < 2.0,
            "Expected forward and backward OFA vectors to have opposite signs: fwd={fwd_mx:.2}, bwd={bwd_mx:.2}"
        );

        // 5. Execute a second steady-state frame with temporal hints enabled (`disable_temporal_hints=false`),
        //    waiting on `readback_seq` on Fam 5, and verify Fam 0 consumes it cleanly.
        let ofa_seq2 = ofa
            .execute(
                prev_img.view,
                curr_img.view,
                &[TimelineWait::all_commands(gfx.timeline_semaphore(), readback_seq)],
                false,
            )
            .expect("bidirectional OFA execute #2 (temporal hints enabled)");
        assert!(ofa_seq2 > ofa_seq1);
        let consume2 = {
            let mut rec = gfx.begin().expect("consume2 begin");
            rec.memory_barrier(
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
            rec.submit_with_waits(
                &[ofa.timeline_wait(ofa_seq2, vk::PipelineStageFlags2::COMPUTE_SHADER)],
                None,
                None,
            )
            .expect("consume2 submit")
        };
        gfx.wait(consume2).expect("wait consume2");
        assert!(ofa.completed_value().expect("ofa completed #2") >= ofa_seq2);
    }

    #[test]
    fn optical_flow_tracks_host_wait_us_in_execute() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let mut cfg = OpticalFlowConfig::frame_gen(1920, 1080);
        cfg.performance_level = OpticalFlowPerformanceLevel::Slow;
        let Some(mut ofa) = OpticalFlowEngine::try_new(dev.clone(), cfg).expect("OFA try_new")
        else {
            return;
        };

        assert_eq!(ofa.take_last_host_wait_us(), 0);

        // Verify take_last_host_wait_us returns and atomically clears stored microseconds.
        ofa.last_host_wait_us.store(1234, Ordering::Relaxed);
        assert_eq!(ofa.take_last_host_wait_us(), 1234);
        assert_eq!(ofa.take_last_host_wait_us(), 0);

        let prev_img = ofa.create_input_image().expect("create prev OFA input image");
        let curr_img = ofa.create_input_image().expect("create curr OFA input image");

        let mut gfx = CommandRing::with_slots(dev.clone(), 2).expect("create gfx ring");
        let sub = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let prep_val = {
            let mut rec = gfx.begin().expect("gfx begin");
            for img in [prev_img.image, curr_img.image] {
                rec.image_barrier(
                    img,
                    sub,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_WRITE,
                );
            }
            rec.submit().expect("gfx prep submit")
        };

        // Execute #1: no prior OFA submission -> must not block and must record 0 us.
        let val1 = ofa
            .execute(
                prev_img.view,
                curr_img.view,
                &[TimelineWait::all_commands(gfx.timeline_semaphore(), prep_val)],
                true,
            )
            .expect("OFA execute #1");
        assert!(val1 >= 1);
        assert_eq!(
            ofa.take_last_host_wait_us(),
            0,
            "first execute must not wait on any prior OFA submission"
        );

        // Execute #2 immediately back-to-back while 1080p Slow OFA #1 is still in flight on Fam 5:
        // exercises the `self.fence.wait_host(...)` timing path with zero wait-before-signal risk.
        let val2 = ofa
            .execute(prev_img.view, curr_img.view, &[], false)
            .expect("OFA execute #2");
        assert!(val2 > val1);

        let waited_us = ofa.take_last_host_wait_us();
        eprintln!("[OFA wait test] back-to-back 1080p Slow execute #2 host_wait_us={waited_us}");
        assert!(
            waited_us > 0,
            "expected back-to-back 1080p Slow OFA execute #2 to record non-zero host wait"
        );
        assert_eq!(
            ofa.take_last_host_wait_us(),
            0,
            "take_last_host_wait_us must reset counter to 0 after taking"
        );

        // Once idle, a non-blocking execute must reset any unconsumed prior wait value to 0.
        ofa.wait_idle().expect("ofa wait_idle");
        ofa.last_host_wait_us.store(999, Ordering::Relaxed);
        let val3 = ofa
            .execute(prev_img.view, curr_img.view, &[], false)
            .expect("OFA execute #3");
        assert!(val3 > val2);
        assert_eq!(
            ofa.take_last_host_wait_us(),
            0,
            "non-blocking execute after idle must reset and record 0 us"
        );
        ofa.wait_idle().expect("final ofa wait_idle");
    }
}
