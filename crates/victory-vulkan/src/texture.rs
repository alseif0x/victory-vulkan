//! Device-local `VkImage` management, zero-copy host->VRAM transfers (bypassing
//! CPU staging buffers via `HostImportRegion`), and `VK_KHR_dynamic_rendering`.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::device::VulkanDevice;
use crate::memory::HostImportRegion;
use crate::sync::TimelineFence;

pub struct VulkanTexture {
    dev: Arc<VulkanDevice>,
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
}

impl VulkanTexture {
    /// Creates a 2D `DEVICE_LOCAL` VRAM texture suitable for sampling,
    /// transfer src/dst, and `VK_KHR_dynamic_rendering` color attachments.
    pub fn new_2d(
        dev: Arc<VulkanDevice>,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<Self> {
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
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

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = match unsafe { dev.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { dev.device.destroy_image(image, None) };
                return Err(e).context("vkAllocateMemory for VkImage failed");
            }
        };

        if let Err(e) = unsafe { dev.device.bind_image_memory(image, memory, 0) } {
            unsafe {
                dev.device.destroy_image(image, None);
                dev.device.free_memory(memory, None);
            }
            return Err(e).context("vkBindImageMemory failed");
        }

        let aspect = if matches!(
            format,
            vk::Format::D32_SFLOAT | vk::Format::D16_UNORM | vk::Format::D24_UNORM_S8_UINT
        ) {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = match unsafe { dev.device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    dev.device.destroy_image(image, None);
                    dev.device.free_memory(memory, None);
                }
                return Err(e).context("vkCreateImageView failed");
            }
        };

        Ok(Self {
            dev,
            image,
            memory,
            view,
            format,
            width,
            height,
        })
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
                    depth: 1,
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
            d.queue_submit2(self.dev.graphics_queue, &[submit], vk::Fence::null())?;
        }
        fence.wait_host(sig_val, u64::MAX)?;
        unsafe { d.destroy_command_pool(pool, None) };
        Ok(())
    }
}

impl Drop for VulkanTexture {
    fn drop(&mut self) {
        unsafe {
            self.dev.device.destroy_image_view(self.view, None);
            self.dev.device.destroy_image(self.image, None);
            self.dev.device.free_memory(self.memory, None);
        }
    }
}
