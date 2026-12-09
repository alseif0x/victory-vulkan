//! Hardware Optical Flow Accelerator (OFA) wrapper around `VK_NV_optical_flow`
//! targeting the dedicated `Fam 5` (`QUEUE_OPTICAL_FLOW_BIT_NV`) hardware engine on
//! NVIDIA RTX GPUs (Turing/Ampere/Ada/Blackwell) for Phase I4 Frame Generation.
//!
//! Computes dense hardware motion vectors (`R16G16_SFLOAT` / `R16G16_SNORM` / `R16G16_SINT`)
//! from `(prev_image, curr_image)` completely off the Graphics (`Fam 0`) and Async Compute
//! (`Fam 2`) pipelines, synchronized in GPU hardware via `VK_KHR_timeline_semaphore`.

use std::sync::Arc;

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
    alloc: VramAllocation,
}

impl OpticalFlowImage {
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
            alloc,
        })
    }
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

        let out_usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC;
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

    /// Forward optical flow vector output image (`R16G16_SFLOAT` / `R16G16_SNORM` / `R16G16_SINT`).
    pub fn flow_vector_image(&self) -> &OpticalFlowImage {
        &self.flow_vector
    }

    /// Backward optical flow vector output image when `bidirectional == true`.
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
        // Per VK_NV_optical_flow, session bindings must not be modified while an earlier
        // vkCmdOpticalFlowExecuteNV on the same session is still executing.
        if self.last_submitted_value > 0 {
            let done = self.fence.current_value()?;
            if done < self.last_submitted_value {
                self.fence.wait_host(self.last_submitted_value, u64::MAX)?;
            }
        }

        let slot_idx = self.cursor % self.slots.len();
        self.cursor = self.cursor.wrapping_add(1);
        let prev_slot_val = self.slots[slot_idx].last_timeline_value;
        if prev_slot_val > 0 {
            let done = self.fence.current_value()?;
            if done < prev_slot_val {
                self.fence.wait_host(prev_slot_val, u64::MAX)?;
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
        let old_flow_layout = if self.flow_initialized {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::UNDEFINED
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
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .src_access_mask(vk::AccessFlags2::NONE)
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
                        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                        .src_access_mask(vk::AccessFlags2::NONE)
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

            // Flush OFA writes for cross-queue consumption by Graphics / Async Compute.
            let post_barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::OPTICAL_FLOW_NV)
                .src_access_mask(vk::AccessFlags2::OPTICAL_FLOW_WRITE_NV)
                .dst_stage_mask(vk::PipelineStageFlags2::NONE)
                .dst_access_mask(vk::AccessFlags2::NONE);
            let post_dep = vk::DependencyInfo::default()
                .memory_barriers(std::slice::from_ref(&post_barrier));
            d.cmd_pipeline_barrier2(cmd, &post_dep);

            d.end_command_buffer(cmd)
                .context("vkEndCommandBuffer(OpticalFlowEngine) failed")?;
        }

        let signal_val = self.fence.reserve_signal();
        let vk_waits: Vec<vk::SemaphoreSubmitInfo<'_>> = waits
            .iter()
            .filter(|w| w.value > 0 && w.semaphore != vk::Semaphore::null())
            .map(|w| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(w.semaphore)
                    .value(w.value)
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
}
