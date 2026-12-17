//! Device-local `VkImage` management, zero-copy host->VRAM transfers (bypassing
//! CPU staging buffers via `HostImportRegion`), and `VK_KHR_dynamic_rendering`.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::device::VulkanDevice;
use crate::formats::{has_stencil_aspect, is_depth_format};
use crate::memory::HostImportRegion;
use crate::sync::TimelineFence;
use crate::vram::VramAllocation;

/// Dimensionality / view layout of a `VulkanTexture`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureKind {
    Tex1D,
    Tex1DArray,
    Tex2D,
    Tex2DArray,
    Cube,
    CubeArray,
    Tex3D,
}

/// Full creation descriptor for 2D, 2D-Array, Cube, Cube-Array, 3D, and Depth/Stencil textures.
#[derive(Debug, Clone, Copy)]
pub struct TextureDesc {
    pub kind: TextureKind,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub format: vk::Format,
    pub usage: vk::ImageUsageFlags,
    pub samples: vk::SampleCountFlags,
    pub mutable_format: bool,
}

impl TextureDesc {
    /// Convenience constructor for a standard 2D texture (1 mip, 1 layer, 1x MSAA).
    pub fn tex_2d(width: u32, height: u32, format: vk::Format, usage: vk::ImageUsageFlags) -> Self {
        Self {
            kind: TextureKind::Tex2D,
            width,
            height,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            format,
            usage,
            samples: vk::SampleCountFlags::TYPE_1,
            mutable_format: false,
        }
    }

    /// Opts into `VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT` when `dev` supports
    /// `VK_EXT_host_image_copy` for this descriptor's format and 1x MSAA.
    pub fn with_host_transfer(mut self, dev: &VulkanDevice) -> Self {
        if self.samples == vk::SampleCountFlags::TYPE_1
            && crate::host_copy::is_host_image_copy_enabled(dev)
            && dev.format_supports_host_image_copy(self.format)
        {
            self.usage |= vk::ImageUsageFlags::HOST_TRANSFER_EXT;
        }
        self
    }
}

pub struct VulkanTexture {
    dev: Arc<VulkanDevice>,
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub memory_offset: u64,
    alloc: VramAllocation,
    pub view: vk::ImageView,
    /// Depth/stencil attachment view (`DEPTH | STENCIL`, mip 0, layer 0) for
    /// `VK_KHR_dynamic_rendering`; equals `view` for ordinary single-mip images.
    pub ds_view: vk::ImageView,
    pub format: vk::Format,
    pub usage: vk::ImageUsageFlags,
    pub kind: TextureKind,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
}

/// Selects the `VramAllocator` pool class for a texture based on its usage flags:
/// - `pool_class = 0`: permanent / attachment / storage textures (RT, DSV, UAV).
/// - `pool_class = 1`: evictable non-RT sampled-only streamed textures.
#[inline]
fn texture_pool_class(usage: vk::ImageUsageFlags) -> u8 {
    let is_transient_sampled = !usage.intersects(
        vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
            | vk::ImageUsageFlags::STORAGE,
    );
    if is_transient_sampled { 1 } else { 0 }
}

impl VulkanTexture {
    /// Creates a `DEVICE_LOCAL` VRAM texture matching `desc` (2D, 2D-Array, Cube, Cube-Array,
    /// 3D, or Depth/Stencil) together with a default full-range `VkImageView`.
    pub fn new(dev: Arc<VulkanDevice>, desc: &TextureDesc) -> Result<Self> {
        let image_type = match desc.kind {
            TextureKind::Tex1D | TextureKind::Tex1DArray => vk::ImageType::TYPE_1D,
            TextureKind::Tex3D => vk::ImageType::TYPE_3D,
            _ => vk::ImageType::TYPE_2D,
        };
        let view_type = match desc.kind {
            TextureKind::Tex1D => vk::ImageViewType::TYPE_1D,
            TextureKind::Tex1DArray => vk::ImageViewType::TYPE_1D_ARRAY,
            TextureKind::Tex2D => vk::ImageViewType::TYPE_2D,
            TextureKind::Tex2DArray => vk::ImageViewType::TYPE_2D_ARRAY,
            TextureKind::Cube => vk::ImageViewType::CUBE,
            TextureKind::CubeArray => vk::ImageViewType::CUBE_ARRAY,
            TextureKind::Tex3D => vk::ImageViewType::TYPE_3D,
        };
        let mip_levels = desc.mip_levels.max(1);
        let array_layers = match desc.kind {
            TextureKind::Cube => desc.array_layers.max(6),
            TextureKind::CubeArray => desc.array_layers.max(6),
            TextureKind::Tex3D => 1,
            _ => desc.array_layers.max(1),
        };
        let height = if matches!(desc.kind, TextureKind::Tex1D | TextureKind::Tex1DArray) {
            1
        } else {
            desc.height.max(1)
        };
        let depth = if desc.kind == TextureKind::Tex3D {
            desc.depth.max(1)
        } else {
            1
        };

        let mut flags = vk::ImageCreateFlags::empty();
        if desc.kind == TextureKind::Tex3D {
            flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
        }
        if matches!(desc.kind, TextureKind::Cube | TextureKind::CubeArray)
            || (desc.kind == TextureKind::Tex2DArray
                && array_layers >= 6
                && desc.width == desc.height
                && desc.samples == vk::SampleCountFlags::TYPE_1)
        {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        if desc.mutable_format {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        }

        let img_info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(image_type)
            .format(desc.format)
            .extent(vk::Extent3D {
                width: desc.width.max(1),
                height,
                depth,
            })
            .mip_levels(mip_levels)
            .array_layers(array_layers)
            .samples(desc.samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(desc.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = unsafe {
            dev.device
                .create_image(&img_info, None)
                .context("vkCreateImage failed")?
        };
        let req = unsafe { dev.device.get_image_memory_requirements(image) };
        let Some(mem_type) = dev.find_device_local_memory_type(req.memory_type_bits) else {
            unsafe { dev.device.destroy_image(image, None) };
            bail!("No DEVICE_LOCAL memory type for VkImage");
        };

        // Separate evictable non-RT sampled textures into `pool_class = 1` so evicting stale
        // streamed textures allows 64 MiB `VkDeviceMemory` blocks to drain to `live_count == 0`
        // and call `vkFreeMemory` instead of staying pinned behind permanent RTs/DSVs/UAVs in
        // `pool_class = 0`.
        let pool_class = texture_pool_class(desc.usage);
        let alloc = match dev.vram.allocate_in_pool(
            &dev.device,
            req.size,
            req.alignment,
            mem_type,
            pool_class,
        ) {
            Ok(a) => a,
            Err(primary_err) => {
                // Under heavy VRAM oversubscription, gracefully spill to HOST_VISIBLE system RAM
                // (still sub-allocated through `VramAllocator`) instead of failing texture creation.
                if let Some(fallback_type) = dev
                    .find_host_visible_coherent_memory_type(req.memory_type_bits)
                    .filter(|&ft| ft != mem_type)
                    && let Ok(a) = dev.vram.allocate_in_pool(
                        &dev.device,
                        req.size,
                        req.alignment,
                        fallback_type,
                        pool_class,
                    )
                {
                    a
                } else {
                    unsafe { dev.device.destroy_image(image, None) };
                    return Err(primary_err);
                }
            }
        };

        if let Err(e) = unsafe { dev.device.bind_image_memory(image, alloc.memory, alloc.offset) } {
            unsafe { dev.device.destroy_image(image, None) };
            dev.vram.free(&dev.device, alloc);
            return Err(e).context("vkBindImageMemory failed");
        }

        let aspect = if is_depth_format(desc.format) {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let mut default_usage_override = view_usage_override_for(&dev, desc.usage, desc.format);
        let mut view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(desc.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: array_layers,
            });
        if let Some(ref mut u) = default_usage_override {
            view_info = view_info.push_next(u);
        }
        let view = match unsafe { dev.device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                unsafe { dev.device.destroy_image(image, None) };
                dev.vram.free(&dev.device, alloc);
                return Err(e).context("vkCreateImageView failed");
            }
        };

        let ds_view = if is_depth_format(desc.format)
            && (has_stencil_aspect(desc.format) || mip_levels > 1 || array_layers > 1)
        {
            let ds_aspect = if has_stencil_aspect(desc.format) {
                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
            } else {
                vk::ImageAspectFlags::DEPTH
            };
            let ds_view_info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(desc.format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: ds_aspect,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            match unsafe { dev.device.create_image_view(&ds_view_info, None) } {
                Ok(v) => v,
                Err(e) => {
                    unsafe {
                        dev.device.destroy_image_view(view, None);
                        dev.device.destroy_image(image, None);
                    }
                    dev.vram.free(&dev.device, alloc);
                    return Err(e).context("vkCreateImageView(ds_view) failed");
                }
            }
        } else {
            view
        };

        Ok(Self {
            dev,
            image,
            memory: alloc.memory,
            memory_offset: alloc.offset,
            alloc,
            view,
            ds_view,
            format: desc.format,
            usage: desc.usage,
            kind: desc.kind,
            width: desc.width.max(1),
            height: desc.height.max(1),
            depth,
            mip_levels,
            array_layers,
        })
    }

    /// Creates a 2D `DEVICE_LOCAL` VRAM texture suitable for sampling,
    /// transfer src/dst, and `VK_KHR_dynamic_rendering` color attachments.
    pub fn new_2d(
        dev: Arc<VulkanDevice>,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<Self> {
        Self::new(dev, &TextureDesc::tex_2d(width, height, format, usage))
    }

    /// Creates an auxiliary `VkImageView` (e.g. single mip, slice, SRGB alias, or stencil-only view).
    /// Caller owns the returned handle and must destroy it via `dev.device.destroy_image_view`.
    pub fn create_subresource_view(
        &self,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        subresource: vk::ImageSubresourceRange,
    ) -> Result<vk::ImageView> {
        self.create_subresource_view_swizzled(
            view_type,
            format,
            aspect,
            subresource,
            vk::ComponentMapping::default(),
        )
    }

    fn compute_view_usage_override(
        &self,
        format: vk::Format,
    ) -> Option<vk::ImageViewUsageCreateInfo<'static>> {
        view_usage_override_for(&self.dev, self.usage, format)
    }

    pub fn create_subresource_view_swizzled(
        &self,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        subresource: vk::ImageSubresourceRange,
        components: vk::ComponentMapping,
    ) -> Result<vk::ImageView> {
        let mut range = subresource;
        range.aspect_mask = aspect;
        let mut usage_override = self.compute_view_usage_override(format);
        let mut info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(view_type)
            .format(format)
            .components(components)
            .subresource_range(range);
        if let Some(ref mut u) = usage_override {
            info = info.push_next(u);
        }
        unsafe {
            self.dev
                .device
                .create_image_view(&info, None)
                .context("vkCreateImageView(subresource) failed")
        }
    }

    /// Creates a 3D `VkImageView` covering depth slices `[first_w_slice .. first_w_slice + w_size)`
    /// via `VK_EXT_image_sliced_view_of_3d` (`VkImageViewSlicedCreateInfoEXT`) when supported and
    /// selecting a strict sub-slice of a single mip level (`mip_count == 1`).
    ///
    /// Falls back cleanly to a standard unsliced `TYPE_3D` view otherwise.
    /// Caller owns the returned handle and must destroy it via `dev.device.destroy_image_view`.
    pub fn create_view_sliced_3d(
        &self,
        format: vk::Format,
        base_mip: u32,
        mip_count: u32,
        first_w_slice: u32,
        w_size: u32,
    ) -> Result<vk::ImageView> {
        let clamped_base_mip = base_mip.min(self.mip_levels.saturating_sub(1));
        let max_mips = self.mip_levels.saturating_sub(clamped_base_mip).max(1);
        let clamped_mip_count = if mip_count == 0 || mip_count == u32::MAX {
            max_mips
        } else {
            mip_count.min(max_mips).max(1)
        };
        let aspect = if is_depth_format(format) {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let range = vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: clamped_base_mip,
            level_count: clamped_mip_count,
            base_array_layer: 0,
            layer_count: 1,
        };

        let mip_depth = (self.depth >> clamped_base_mip).max(1);
        let clamped_first = first_w_slice.min(mip_depth - 1);
        let avail_slices = mip_depth - clamped_first;
        let clamped_w_size = if w_size == 0 || w_size == u32::MAX {
            avail_slices
        } else {
            w_size.min(avail_slices).max(1)
        };

        let use_sliced = self.kind == TextureKind::Tex3D
            && self.dev.supports_image_sliced_view_of_3d()
            && self.usage.contains(vk::ImageUsageFlags::STORAGE)
            && clamped_mip_count == 1
            && (clamped_first > 0 || clamped_w_size < mip_depth)
            && {
                let feat = self.dev.format_optimal_tiling_features(format);
                feat.contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
            };

        if !use_sliced {
            return self.create_subresource_view(vk::ImageViewType::TYPE_3D, format, aspect, range);
        }

        // Per VK_EXT_image_sliced_view_of_3d (VUID-VkImageViewCreateInfo-pNext-06787), a sliced
        // 3D image view MUST restrict its view usage exclusively to `VK_IMAGE_USAGE_STORAGE_BIT`.
        let mut usage_override =
            vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
        let mut sliced_info = vk::ImageViewSlicedCreateInfoEXT::default()
            .slice_offset(clamped_first)
            .slice_count(clamped_w_size);
        let info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(vk::ImageViewType::TYPE_3D)
            .format(format)
            .subresource_range(range)
            .push_next(&mut sliced_info)
            .push_next(&mut usage_override);
        unsafe {
            self.dev
                .device
                .create_image_view(&info, None)
                .context("vkCreateImageView(sliced_3d) failed")
        }
    }

    /// Uploads a 2D subresource directly from host RAM into this `VulkanTexture` using
    /// `VK_EXT_host_image_copy` without touching any GPU queue.
    ///
    /// Returns `Ok(true)` if uploaded directly on CPU, or `Ok(false)` when ineligible so
    /// callers can fall back cleanly to GPU DMA/graphics transfer.
    pub fn upload_from_host_memory_direct(
        &self,
        mip_level: u32,
        array_layer: u32,
        old_layout: vk::ImageLayout,
        final_layout: vk::ImageLayout,
        memory_row_length: u32,
        data: &[u8],
    ) -> Result<bool> {
        if !matches!(
            self.kind,
            TextureKind::Tex2D | TextureKind::Tex2DArray | TextureKind::Cube | TextureKind::CubeArray
        ) {
            return Ok(false);
        }
        if mip_level >= self.mip_levels || array_layer >= self.array_layers {
            return Ok(false);
        }
        let mip_w = (self.width >> mip_level).max(1);
        let mip_h = (self.height >> mip_level).max(1);
        let region = crate::host_copy::HostImageCopyRegion {
            mip_level,
            array_layer,
            offset_x: 0,
            offset_y: 0,
            width: mip_w,
            height: mip_h,
            memory_row_length,
            memory_image_height: 0,
            aspect_mask: if is_depth_format(self.format) {
                vk::ImageAspectFlags::DEPTH
            } else {
                vk::ImageAspectFlags::COLOR
            },
        };
        crate::host_copy::copy_memory_to_image_host(
            &self.dev,
            self.image,
            self.format,
            self.usage,
            old_layout,
            final_layout,
            region,
            data,
        )
    }

    /// Uploads texels directly from a `VK_EXT_external_memory_host`-imported
    /// `HostImportRegion` into this `DEVICE_LOCAL` `VkImage` with **0 CPU staging copies**,
    /// then transitions the image to `final_layout`.
    pub fn upload_from_host_region(
        &self,
        host_region: &HostImportRegion,
        buffer_offset: u64,
        final_layout: vk::ImageLayout,
    ) -> Result<()> {
        self.run_one_shot(|d, cmd| unsafe {
            Self::transition_image(
                d,
                cmd,
                self.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            let copy = vk::BufferImageCopy::default()
                .buffer_offset(buffer_offset)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: self.width,
                    height: self.height,
                    depth: self.depth.max(1),
                });
            d.cmd_copy_buffer_to_image(
                cmd,
                host_region.buffer,
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy],
            );
            Self::transition_image(
                d,
                cmd,
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                final_layout,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            );
        })
    }

    /// Runs a `VK_KHR_dynamic_rendering` pass clearing this color attachment to
    /// `clear_rgba` (zero `VkRenderPass`, zero `VkFramebuffer`) and copies the
    /// rendered pixels directly back into `dst_host_region` (`HOST_COHERENT` zero-copy).
    pub fn dynamic_render_clear_and_readback(
        &self,
        clear_rgba: [f32; 4],
        dst_host_region: &HostImportRegion,
        dst_offset: u64,
    ) -> Result<()> {
        self.run_one_shot(|d, cmd| unsafe {
            Self::transition_image(
                d,
                cmd,
                self.image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );

            let att = vk::RenderingAttachmentInfo::default()
                .image_view(self.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: clear_rgba,
                    },
                });
            let render_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: self.width,
                        height: self.height,
                    },
                })
                .layer_count(1)
                .color_attachments(std::slice::from_ref(&att));

            d.cmd_begin_rendering(cmd, &render_info);
            d.cmd_end_rendering(cmd);

            Self::transition_image(
                d,
                cmd,
                self.image,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            );

            let copy = vk::BufferImageCopy::default()
                .buffer_offset(dst_offset)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: self.width,
                    height: self.height,
                    depth: 1,
                });
            d.cmd_copy_image_to_buffer(
                cmd,
                self.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst_host_region.buffer,
                &[copy],
            );

            let barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ);
            let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
            d.cmd_pipeline_barrier2(cmd, &dep);
        })
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn transition_image(
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        let barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .old_layout(old_layout)
            .new_layout(new_layout)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let dep = vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier));
        unsafe { d.cmd_pipeline_barrier2(cmd, &dep) };
    }

    fn run_one_shot<F: FnOnce(&ash::Device, vk::CommandBuffer)>(&self, record: F) -> Result<()> {
        let d = &self.dev.device;
        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(self.dev.graphics_queue_family);
        let pool = unsafe { d.create_command_pool(&pool_info, None)? };
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { d.allocate_command_buffers(&alloc)?[0] };
        let fence = TimelineFence::new(self.dev.clone(), 0)?;
        let sig_val = fence.reserve_signal();

        unsafe {
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            record(d, cmd);
            d.end_command_buffer(cmd)?;

            let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
            let sig_info = vk::SemaphoreSubmitInfo::default()
                .semaphore(fence.semaphore)
                .value(sig_val)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            let submit = vk::SubmitInfo2::default()
                .command_buffer_infos(std::slice::from_ref(&cmd_info))
                .signal_semaphore_infos(std::slice::from_ref(&sig_info));
            self.dev
                .submit_graphics_queue2(&[submit], vk::Fence::null())?;
        }
        fence.wait_host(sig_val, u64::MAX)?;
        unsafe { d.destroy_command_pool(pool, None) };
        Ok(())
    }
}

impl Drop for VulkanTexture {
    fn drop(&mut self) {
        unsafe {
            if self.ds_view != self.view {
                self.dev.device.destroy_image_view(self.ds_view, None);
            }
            self.dev.device.destroy_image_view(self.view, None);
            self.dev.device.destroy_image(self.image, None);
        }
        self.dev.vram.free(&self.dev.device, self.alloc);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::vram::DEFAULT_BLOCK_SIZE;

    #[test]
    fn texture_pool_class_separates_sampled_from_rt_dsv_uav() {
        assert_eq!(texture_pool_class(vk::ImageUsageFlags::SAMPLED), 1);
        assert_eq!(
            texture_pool_class(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST),
            1
        );
        assert_eq!(
            texture_pool_class(
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::HOST_TRANSFER_EXT
            ),
            1
        );

        assert_eq!(texture_pool_class(vk::ImageUsageFlags::COLOR_ATTACHMENT), 0);
        assert_eq!(
            texture_pool_class(
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED
            ),
            0
        );
        assert_eq!(
            texture_pool_class(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT),
            0
        );
        assert_eq!(
            texture_pool_class(
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED
            ),
            0
        );
        assert_eq!(texture_pool_class(vk::ImageUsageFlags::STORAGE), 0);
        assert_eq!(
            texture_pool_class(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED),
            0
        );
        assert_eq!(
            texture_pool_class(
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::SAMPLED
            ),
            0
        );
    }

    #[test]
    fn sampled_textures_use_pool_1_and_release_blocks_while_rts_stay_live() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };

        let rt = VulkanTexture::new(
            dev.clone(),
            &TextureDesc::tex_2d(
                64,
                64,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            ),
        )
        .expect("RT texture");
        let dsv = VulkanTexture::new(
            dev.clone(),
            &TextureDesc::tex_2d(
                64,
                64,
                vk::Format::D32_SFLOAT,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            ),
        )
        .expect("DSV texture");
        let uav = VulkanTexture::new(
            dev.clone(),
            &TextureDesc::tex_2d(
                64,
                64,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            ),
        )
        .expect("UAV texture");

        assert_eq!(rt.alloc.pool_class, 0, "RT must route to pool_class = 0");
        assert_eq!(dsv.alloc.pool_class, 0, "DSV must route to pool_class = 0");
        assert_eq!(uav.alloc.pool_class, 0, "UAV must route to pool_class = 0");
        assert_eq!(
            dev.vram.free_bytes_in_pool(1),
            0,
            "RT/DSV/UAV textures must not allocate any pool_class = 1 blocks"
        );

        let rt_stats = dev.vram.stats();
        let free_0_after_rt = dev.vram.free_bytes_in_pool(0);
        assert!(free_0_after_rt > 0, "RT/DSV/UAV must reside in a pooled pool 0 block");
        let rt_block_ids: HashSet<u64> =
            [rt.alloc.block_id, dsv.alloc.block_id, uav.alloc.block_id]
                .into_iter()
                .collect();

        // Allocate 2048x2048 RGBA8 (16 MiB, pooled <= 32 MiB) sampled-only textures until
        // pool_class = 1 spans at least 2x 64 MiB VkDeviceMemory blocks.
        let sampled_desc = TextureDesc::tex_2d(
            2048,
            2048,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        );
        let mut sampled_textures = Vec::new();
        let mut pool1_block_ids = HashSet::new();
        for _ in 0..8 {
            let tex = VulkanTexture::new(dev.clone(), &sampled_desc).expect("sampled texture");
            assert_eq!(
                tex.alloc.pool_class, 1,
                "sampled-only texture must route to pool_class = 1"
            );
            assert!(
                !rt_block_ids.contains(&tex.alloc.block_id),
                "sampled-only pool_class = 1 texture must never share a block with pool_class = 0 RTs"
            );
            pool1_block_ids.insert(tex.alloc.block_id);
            sampled_textures.push(tex);
            if pool1_block_ids.len() >= 2 {
                break;
            }
        }
        assert!(
            pool1_block_ids.len() >= 2,
            "expected >= 2 pooled 64 MiB blocks in pool_class = 1, got {}",
            pool1_block_ids.len()
        );
        let peak_stats = dev.vram.stats();
        assert_eq!(
            peak_stats.block_count,
            rt_stats.block_count + pool1_block_ids.len(),
            "pool_class = 1 blocks must be counted in VramAllocator::stats().block_count"
        );
        assert_eq!(
            dev.vram.free_bytes_in_pool(0),
            free_0_after_rt,
            "sampled-only allocations must not consume pool_class = 0 space"
        );

        // Free ALL sampled-only textures while RT, DSV, and UAV remain live in pool_class = 0.
        // VramAllocator retains at most 1 spare empty pooled block per (mem_type, pool_class)
        // and calls vkFreeMemory on all excess empty 64 MiB blocks.
        drop(sampled_textures);

        let after_evict = dev.vram.stats();
        assert_eq!(
            after_evict.live_allocations, 3,
            "only RT, DSV, and UAV should remain live"
        );
        assert_eq!(
            after_evict.block_count,
            rt_stats.block_count + 1,
            "evicting all pool_class = 1 textures must release excess 64 MiB blocks down to 1 spare"
        );
        let released_bytes = peak_stats
            .total_block_bytes
            .saturating_sub(after_evict.total_block_bytes);
        assert!(
            released_bytes >= DEFAULT_BLOCK_SIZE,
            "expected at least one 64 MiB VkDeviceMemory block freed, released {released_bytes} bytes"
        );
        assert_eq!(
            dev.vram.free_bytes_in_pool(1),
            DEFAULT_BLOCK_SIZE,
            "the single retained spare pool_class = 1 block must be completely free"
        );
        assert_eq!(
            dev.vram.free_bytes_in_pool(0),
            free_0_after_rt,
            "pool_class = 0 RTs must remain live and unaffected"
        );

        drop(uav);
        drop(dsv);
        drop(rt);
        assert_eq!(dev.vram.stats().live_allocations, 0);
    }

    #[test]
    fn srgb_mutable_storage_image_and_unorm_uav_view() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let desc = TextureDesc {
            kind: TextureKind::Tex2D,
            width: 64,
            height: 64,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            format: vk::Format::R8G8B8A8_SRGB,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            samples: vk::SampleCountFlags::TYPE_1,
            mutable_format: true,
        };
        let tex = VulkanTexture::new(dev.clone(), &desc)
            .expect("R8G8B8A8_SRGB image with MUTABLE_FORMAT|EXTENDED_USAGE + STORAGE must succeed");
        let uav_view = tex
            .create_subresource_view(
                vk::ImageViewType::TYPE_2D,
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageAspectFlags::COLOR,
                vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                },
            )
            .expect("R8G8B8A8_UNORM UAV view on R8G8B8A8_SRGB image must succeed");
        unsafe { dev.device.destroy_image_view(uav_view, None) };
        drop(tex);
    }
}

fn view_usage_override_for(
    dev: &VulkanDevice,
    image_usage: vk::ImageUsageFlags,
    view_format: vk::Format,
) -> Option<vk::ImageViewUsageCreateInfo<'static>> {
    let feat = dev.format_optimal_tiling_features(view_format);
    let mut allowed = vk::ImageUsageFlags::empty();
    if feat.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) {
        allowed |= vk::ImageUsageFlags::SAMPLED;
    }
    if feat.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) {
        allowed |= vk::ImageUsageFlags::STORAGE;
    }
    if feat.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
        allowed |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if feat.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
        allowed |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    }
    if feat.contains(vk::FormatFeatureFlags::TRANSFER_SRC) {
        allowed |= vk::ImageUsageFlags::TRANSFER_SRC;
    }
    if feat.contains(vk::FormatFeatureFlags::TRANSFER_DST) {
        allowed |= vk::ImageUsageFlags::TRANSFER_DST;
    }
    if image_usage.contains(vk::ImageUsageFlags::HOST_TRANSFER_EXT) {
        allowed |= vk::ImageUsageFlags::HOST_TRANSFER_EXT;
    }
    let masked = image_usage & allowed;
    if !masked.is_empty() && masked != image_usage {
        Some(vk::ImageViewUsageCreateInfo::default().usage(masked))
    } else {
        None
    }
}
