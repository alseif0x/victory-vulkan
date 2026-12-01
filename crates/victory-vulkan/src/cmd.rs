//! Minimal compute/transfer command ring synchronized with `TimelineFence`.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::descriptors::DescriptorBufferHeap;
use crate::device::VulkanDevice;
use crate::memory::HostImportRegion;
use crate::sync::TimelineFence;
use crate::texture::VulkanTexture;

/// Parameters for a `VK_EXT_mesh_shader` + `VK_KHR_dynamic_rendering` draw call.
pub struct MeshDrawParams<'a> {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub heap: Option<&'a DescriptorBufferHeap>,
    pub push_constants: &'a [u8],
    pub clear_color: [f32; 4],
    pub groups: [u32; 3],
}

pub struct CommandRing {
    dev: Arc<VulkanDevice>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: TimelineFence,
}

impl CommandRing {
    pub fn new(dev: Arc<VulkanDevice>) -> Result<Self> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(dev.compute_queue_family);
        let pool = unsafe {
            dev.device
                .create_command_pool(&pool_info, None)
                .context("vkCreateCommandPool failed")?
        };
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe {
            dev.device
                .allocate_command_buffers(&alloc_info)
                .context("vkAllocateCommandBuffers failed")?[0]
        };
        let fence = TimelineFence::new(dev.clone(), 0)?;
        Ok(Self {
            dev,
            pool,
            cmd,
            fence,
        })
    }

    /// Records a compute dispatch with push constants, submits with a timeline
    /// semaphore signal, and waits for completion on the host.
    pub fn dispatch_compute_sync(
        &mut self,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        push_constants: &[u8],
        groups: [u32; 3],
    ) -> Result<u64> {
        let d = &self.dev.device;
        let signal_val = self.fence.reserve_signal();
        unsafe {
            d.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            d.begin_command_buffer(self.cmd, &begin)?;
            d.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            if !push_constants.is_empty() {
                d.cmd_push_constants(
                    self.cmd,
                    layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants,
                );
            }
            d.cmd_dispatch(self.cmd, groups[0], groups[1], groups[2]);

            // Make GPU shader writes visible to HOST_COHERENT zero-copy memory.
            let barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ);
            let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
            d.cmd_pipeline_barrier2(self.cmd, &dep);
            d.end_command_buffer(self.cmd)?;

            let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(self.cmd);
            let sig_info = vk::SemaphoreSubmitInfo::default()
                .semaphore(self.fence.semaphore)
                .value(signal_val)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            let submit = vk::SubmitInfo2::default()
                .command_buffer_infos(std::slice::from_ref(&cmd_info))
                .signal_semaphore_infos(std::slice::from_ref(&sig_info));
            d.queue_submit2(self.dev.compute_queue, &[submit], vk::Fence::null())
                .context("vkQueueSubmit2 failed")?;
        }
        self.fence.wait_host(signal_val, u64::MAX)?;
        Ok(signal_val)
    }

    /// Records a compute dispatch bound to a `DescriptorBufferHeap` at set 0,
    /// submits with a timeline semaphore signal, and waits for completion.
    pub fn dispatch_descriptor_buffer_compute_sync(
        &mut self,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        heap: &crate::descriptors::DescriptorBufferHeap,
        push_constants: &[u8],
        groups: [u32; 3],
    ) -> Result<u64> {
        let d = &self.dev.device;
        let signal_val = self.fence.reserve_signal();
        unsafe {
            d.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            d.begin_command_buffer(self.cmd, &begin)?;
            d.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            heap.bind(self.cmd, vk::PipelineBindPoint::COMPUTE, layout, 0)?;
            if !push_constants.is_empty() {
                d.cmd_push_constants(
                    self.cmd,
                    layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants,
                );
            }
            d.cmd_dispatch(self.cmd, groups[0], groups[1], groups[2]);

            let barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ);
            let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
            d.cmd_pipeline_barrier2(self.cmd, &dep);
            d.end_command_buffer(self.cmd)?;

            let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(self.cmd);
            let sig_info = vk::SemaphoreSubmitInfo::default()
                .semaphore(self.fence.semaphore)
                .value(signal_val)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            let submit = vk::SubmitInfo2::default()
                .command_buffer_infos(std::slice::from_ref(&cmd_info))
                .signal_semaphore_infos(std::slice::from_ref(&sig_info));
            d.queue_submit2(self.dev.compute_queue, &[submit], vk::Fence::null())
                .context("vkQueueSubmit2(descriptor_buffer) failed")?;
        }
        self.fence.wait_host(signal_val, u64::MAX)?;
        Ok(signal_val)
    }

    /// Dispatches a compute shader bound to BOTH Set 0 (`res_heap`) and Set 1 (`samp_heap`)
    /// `VK_EXT_descriptor_buffer` heaps, then waits on the timeline semaphore.
    pub fn dispatch_dual_heap_compute_sync(
        &mut self,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        res_heap: &DescriptorBufferHeap,
        samp_heap: &DescriptorBufferHeap,
        push_constants: &[u8],
        groups: [u32; 3],
    ) -> Result<u64> {
        let d = &self.dev.device;
        let signal_val = self.fence.reserve_signal();
        unsafe {
            d.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            d.begin_command_buffer(self.cmd, &begin)?;
            d.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            DescriptorBufferHeap::bind_resource_and_sampler(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                res_heap,
                samp_heap,
            )?;
            if !push_constants.is_empty() {
                d.cmd_push_constants(
                    self.cmd,
                    layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants,
                );
            }
            d.cmd_dispatch(self.cmd, groups[0], groups[1], groups[2]);

            let barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ);
            let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
            d.cmd_pipeline_barrier2(self.cmd, &dep);
            d.end_command_buffer(self.cmd)?;

            let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(self.cmd);
            let sig_info = vk::SemaphoreSubmitInfo::default()
                .semaphore(self.fence.semaphore)
                .value(signal_val)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            let submit = vk::SubmitInfo2::default()
                .command_buffer_infos(std::slice::from_ref(&cmd_info))
                .signal_semaphore_infos(std::slice::from_ref(&sig_info));
            d.queue_submit2(self.dev.compute_queue, &[submit], vk::Fence::null())
                .context("vkQueueSubmit2(dual_heap_compute) failed")?;
        }
        self.fence.wait_host(signal_val, u64::MAX)?;
        Ok(signal_val)
    }

    /// Renders a `VK_EXT_mesh_shader` pass into `target` using `VK_KHR_dynamic_rendering`
    /// (zero `VkRenderPass`), then copies the result directly into zero-copy `readback_dst`
    /// host RAM and waits on the timeline semaphore.
    pub fn draw_mesh_to_texture_and_readback(
        &mut self,
        target: &VulkanTexture,
        draw: &MeshDrawParams<'_>,
        readback_dst: &HostImportRegion,
        dst_offset: u64,
    ) -> Result<u64> {
        let Some(ext_mesh) = self.dev.ext_mesh_shader.as_ref() else {
            bail!("Device does not support VK_EXT_mesh_shader");
        };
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

            // Transition UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL.
            let to_color = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(target.image)
                .subresource_range(subresource);
            let dep_color =
                vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_color));
            d.cmd_pipeline_barrier2(self.cmd, &dep_color);

            let color_att = vk::RenderingAttachmentInfo::default()
                .image_view(target.view)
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
                extent: vk::Extent2D {
                    width: target.width,
                    height: target.height,
                },
            };
            let rendering_info = vk::RenderingInfo::default()
                .render_area(render_area)
                .layer_count(1)
                .color_attachments(std::slice::from_ref(&color_att));

            d.cmd_begin_rendering(self.cmd, &rendering_info);
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: target.width as f32,
                height: target.height as f32,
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

            // Transition COLOR_ATTACHMENT_OPTIMAL -> TRANSFER_SRC_OPTIMAL.
            let to_src = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(target.image)
                .subresource_range(subresource);
            let dep_src =
                vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_src));
            d.cmd_pipeline_barrier2(self.cmd, &dep_src);

            let copy = vk::BufferImageCopy::default()
                .buffer_offset(dst_offset)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: target.width,
                    height: target.height,
                    depth: 1,
                });
            d.cmd_copy_image_to_buffer(
                self.cmd,
                target.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback_dst.buffer,
                &[copy],
            );

            let host_barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ);
            let dep_host = vk::DependencyInfo::default()
                .memory_barriers(std::slice::from_ref(&host_barrier));
            d.cmd_pipeline_barrier2(self.cmd, &dep_host);
            d.end_command_buffer(self.cmd)?;

            let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(self.cmd);
            let sig_info = vk::SemaphoreSubmitInfo::default()
                .semaphore(self.fence.semaphore)
                .value(signal_val)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            let submit = vk::SubmitInfo2::default()
                .command_buffer_infos(std::slice::from_ref(&cmd_info))
                .signal_semaphore_infos(std::slice::from_ref(&sig_info));
            d.queue_submit2(self.dev.graphics_queue, &[submit], vk::Fence::null())
                .context("vkQueueSubmit2(mesh+dynamic_rendering) failed")?;
        }
        self.fence.wait_host(signal_val, u64::MAX)?;
        Ok(signal_val)
    }
}

impl Drop for CommandRing {
    fn drop(&mut self) {
        unsafe {
            let _ = self.dev.device.device_wait_idle();
            self.dev.device.destroy_command_pool(self.pool, None);
        }
    }
}
