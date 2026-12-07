//! Multi-frame-in-flight command ring and unified graphics/mesh/compute/transfer
//! command recorder synchronized via `VK_KHR_timeline_semaphore`.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::descriptors::DescriptorBufferHeap;
use crate::device::VulkanDevice;
use crate::memory::HostImportRegion;
use crate::pipeline::VulkanPipeline;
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

/// Color attachment descriptor for `VK_KHR_dynamic_rendering`.
#[derive(Clone, Copy, Debug)]
pub struct ColorAttachment {
    pub view: vk::ImageView,
    pub load_op: vk::AttachmentLoadOp,
    pub store_op: vk::AttachmentStoreOp,
    pub clear_color: [f32; 4],
}

impl ColorAttachment {
    pub fn clear(view: vk::ImageView, clear_color: [f32; 4]) -> Self {
        Self {
            view,
            load_op: vk::AttachmentLoadOp::CLEAR,
            store_op: vk::AttachmentStoreOp::STORE,
            clear_color,
        }
    }

    pub fn load(view: vk::ImageView) -> Self {
        Self {
            view,
            load_op: vk::AttachmentLoadOp::LOAD,
            store_op: vk::AttachmentStoreOp::STORE,
            clear_color: [0.0; 4],
        }
    }
}

/// Depth/stencil attachment descriptor for `VK_KHR_dynamic_rendering`.
#[derive(Clone, Copy, Debug)]
pub struct DepthAttachment {
    pub view: vk::ImageView,
    pub load_op: vk::AttachmentLoadOp,
    pub stencil_load_op: vk::AttachmentLoadOp,
    pub store_op: vk::AttachmentStoreOp,
    pub clear_depth: f32,
    pub clear_stencil: u32,
    pub has_stencil: bool,
    pub read_only: bool,
}

impl DepthAttachment {
    pub fn clear(view: vk::ImageView, clear_depth: f32, has_stencil: bool) -> Self {
        Self {
            view,
            load_op: vk::AttachmentLoadOp::CLEAR,
            stencil_load_op: vk::AttachmentLoadOp::CLEAR,
            store_op: vk::AttachmentStoreOp::STORE,
            clear_depth,
            clear_stencil: 0,
            has_stencil,
            read_only: false,
        }
    }

    pub fn load(view: vk::ImageView, has_stencil: bool) -> Self {
        Self {
            view,
            load_op: vk::AttachmentLoadOp::LOAD,
            stencil_load_op: vk::AttachmentLoadOp::LOAD,
            store_op: vk::AttachmentStoreOp::STORE,
            clear_depth: 1.0,
            clear_stencil: 0,
            has_stencil,
            read_only: false,
        }
    }

    pub fn load_read_only(view: vk::ImageView, has_stencil: bool) -> Self {
        Self {
            view,
            load_op: vk::AttachmentLoadOp::LOAD,
            stencil_load_op: vk::AttachmentLoadOp::LOAD,
            store_op: vk::AttachmentStoreOp::NONE,
            clear_depth: 1.0,
            clear_stencil: 0,
            has_stencil,
            read_only: true,
        }
    }
}

struct CommandSlot {
    cmd: vk::CommandBuffer,
    last_timeline_value: u64,
}

/// Reusable multi-slot command ring synchronized by a single `TimelineFence`.
pub struct CommandRing {
    dev: Arc<VulkanDevice>,
    pool: vk::CommandPool,
    slots: Vec<CommandSlot>,
    cursor: usize,
    fence: TimelineFence,
}

impl CommandRing {
    /// Creates a 1-slot command ring (suitable for synchronous or simple helpers).
    pub fn new(dev: Arc<VulkanDevice>) -> Result<Self> {
        Self::with_slots(dev, 1)
    }

    /// Creates an N-slot command ring enabling up to `slot_count` concurrent
    /// GPU submissions in flight without CPU-side pipeline stalls.
    pub fn with_slots(dev: Arc<VulkanDevice>, slot_count: usize) -> Result<Self> {
        let count = slot_count.max(1);
        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(dev.graphics_queue_family);
        let pool = unsafe {
            dev.device
                .create_command_pool(&pool_info, None)
                .context("vkCreateCommandPool failed")?
        };
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(count as u32);
        let cmds = unsafe {
            dev.device
                .allocate_command_buffers(&alloc_info)
                .context("vkAllocateCommandBuffers failed")?
        };
        let slots = cmds
            .into_iter()
            .map(|cmd| CommandSlot {
                cmd,
                last_timeline_value: 0,
            })
            .collect();
        let fence = TimelineFence::new(dev.clone(), 0)?;
        Ok(Self {
            dev,
            pool,
            slots,
            cursor: 0,
            fence,
        })
    }

    /// Number of command buffer slots in this ring.
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Blocks the host until `timeline_value` has completed on the GPU.
    pub fn wait(&self, timeline_value: u64) -> Result<()> {
        if timeline_value == 0 {
            return Ok(());
        }
        self.fence.wait_host(timeline_value, u64::MAX)
    }

    /// Blocks the host until `timeline_value` has completed on the GPU or `timeout_ns` elapses.
    pub fn wait_timeout(&self, timeline_value: u64, timeout_ns: u64) -> Result<()> {
        if timeline_value == 0 {
            return Ok(());
        }
        self.fence.wait_host(timeline_value, timeout_ns)
    }

    /// Reads the latest completed timeline value from the GPU without blocking.
    pub fn completed_value(&self) -> Result<u64> {
        self.fence.current_value()
    }

    /// Raw `VK_KHR_timeline_semaphore` handle monotonically signaled by submissions on this ring.
    pub fn timeline_semaphore(&self) -> vk::Semaphore {
        self.fence.semaphore
    }

    /// Waits for all in-flight submissions recorded on this ring to complete.
    pub fn wait_idle(&self) -> Result<()> {
        let max_val = self
            .slots
            .iter()
            .map(|s| s.last_timeline_value)
            .max()
            .unwrap_or(0);
        self.wait(max_val)
    }

    /// Begins recording into the next available ring slot.
    ///
    /// If that slot's previous submission is still in flight on the GPU, waits
    /// only for that slot's timeline value before resetting its command buffer.
    pub fn begin(&mut self) -> Result<CommandRecorder<'_>> {
        let slot_idx = self.cursor % self.slots.len();
        self.cursor = self.cursor.wrapping_add(1);
        let prev_val = self.slots[slot_idx].last_timeline_value;
        if prev_val > 0 {
            let done = self.fence.current_value()?;
            if done < prev_val {
                self.fence.wait_host(prev_val, u64::MAX)?;
            }
        }
        let cmd = self.slots[slot_idx].cmd;
        let d = &self.dev.device;
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .context("vkResetCommandBuffer failed")?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            d.begin_command_buffer(cmd, &begin)
                .context("vkBeginCommandBuffer failed")?;
        }
        Ok(CommandRecorder {
            ring: self,
            slot_idx,
            cmd,
            in_render_pass: false,
            submitted: false,
            bound_res_addr: 0,
            bound_samp_addr: 0,
            last_compute_pso: vk::Pipeline::null(),
            last_graphics_pso: vk::Pipeline::null(),
            last_compute_desc_layout: vk::PipelineLayout::null(),
            last_graphics_desc_layout: vk::PipelineLayout::null(),
            last_compute_embedded_layout: vk::PipelineLayout::null(),
            last_graphics_embedded_layout: vk::PipelineLayout::null(),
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
        let mut rec = self.begin()?;
        rec.bind_pipeline(vk::PipelineBindPoint::COMPUTE, pipeline);
        if !push_constants.is_empty() {
            rec.push_constants(layout, vk::ShaderStageFlags::COMPUTE, 0, push_constants);
        }
        rec.dispatch(groups[0], groups[1], groups[2]);
        rec.host_readback_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
        );
        rec.submit_and_wait()
    }

    /// Records a compute dispatch bound to a `DescriptorBufferHeap` at set 0,
    /// submits with a timeline semaphore signal, and waits for completion.
    pub fn dispatch_descriptor_buffer_compute_sync(
        &mut self,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        heap: &DescriptorBufferHeap,
        push_constants: &[u8],
        groups: [u32; 3],
    ) -> Result<u64> {
        let mut rec = self.begin()?;
        rec.bind_pipeline(vk::PipelineBindPoint::COMPUTE, pipeline);
        rec.bind_resource_heap(vk::PipelineBindPoint::COMPUTE, layout, heap)?;
        if !push_constants.is_empty() {
            rec.push_constants(layout, vk::ShaderStageFlags::COMPUTE, 0, push_constants);
        }
        rec.dispatch(groups[0], groups[1], groups[2]);
        rec.host_readback_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
        );
        rec.submit_and_wait()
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
        let mut rec = self.begin()?;
        rec.bind_pipeline(vk::PipelineBindPoint::COMPUTE, pipeline);
        rec.bind_descriptor_heaps(vk::PipelineBindPoint::COMPUTE, layout, res_heap, samp_heap)?;
        if !push_constants.is_empty() {
            rec.push_constants(layout, vk::ShaderStageFlags::COMPUTE, 0, push_constants);
        }
        rec.dispatch(groups[0], groups[1], groups[2]);
        rec.host_readback_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
        );
        rec.submit_and_wait()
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
        let subresource = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: target.width,
                height: target.height,
            },
        };
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: target.width as f32,
            height: target.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };

        let mut rec = self.begin()?;
        rec.image_barrier(
            target.image,
            subresource,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );
        rec.begin_rendering(
            render_area,
            &[ColorAttachment::clear(target.view, draw.clear_color)],
            None,
        );
        rec.set_viewport(viewport);
        rec.set_scissor(render_area);
        rec.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, draw.pipeline);
        if let Some(heap) = draw.heap {
            rec.bind_resource_heap(vk::PipelineBindPoint::GRAPHICS, draw.layout, heap)?;
        }
        if !draw.push_constants.is_empty() {
            rec.push_constants(
                draw.layout,
                vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT,
                0,
                draw.push_constants,
            );
        }
        rec.draw_mesh_tasks(draw.groups[0], draw.groups[1], draw.groups[2])?;
        rec.end_rendering();

        rec.image_barrier(
            target.image,
            subresource,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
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
        rec.copy_image_to_buffer(
            target.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            readback_dst.buffer,
            &[copy],
        );
        rec.host_readback_barrier(
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
        rec.submit_and_wait()
    }
}

/// Active command buffer recording handle borrowed from a `CommandRing`.
///
/// Supports arbitrary combinations of Compute, Vertex+Pixel Graphics, Mesh+Pixel
/// (`VK_EXT_mesh_shader`), `VK_KHR_dynamic_rendering`, `VK_EXT_descriptor_buffer`
/// dual heaps, transfers, and Synchronization2 barriers within a single submission.
pub struct CommandRecorder<'a> {
    ring: &'a mut CommandRing,
    slot_idx: usize,
    cmd: vk::CommandBuffer,
    in_render_pass: bool,
    submitted: bool,
    bound_res_addr: u64,
    bound_samp_addr: u64,
    last_compute_pso: vk::Pipeline,
    last_graphics_pso: vk::Pipeline,
    last_compute_desc_layout: vk::PipelineLayout,
    last_graphics_desc_layout: vk::PipelineLayout,
    last_compute_embedded_layout: vk::PipelineLayout,
    last_graphics_embedded_layout: vk::PipelineLayout,
}

impl<'a> CommandRecorder<'a> {
    /// Returns the underlying raw Vulkan command buffer handle.
    pub fn raw(&self) -> vk::CommandBuffer {
        self.cmd
    }

    /// Returns the owning Vulkan device for inspecting device capabilities while recording.
    pub fn device(&self) -> &VulkanDevice {
        &self.ring.dev
    }

    /// Invalidates cached pipeline and descriptor-offset state after an external
    /// pass binds its own raw pipelines or legacy descriptor sets on `self.raw()`.
    pub fn invalidate_external_bindings(&mut self) {
        self.bound_res_addr = 0;
        self.bound_samp_addr = 0;
        self.last_compute_pso = vk::Pipeline::null();
        self.last_graphics_pso = vk::Pipeline::null();
        self.last_compute_desc_layout = vk::PipelineLayout::null();
        self.last_graphics_desc_layout = vk::PipelineLayout::null();
        self.last_compute_embedded_layout = vk::PipelineLayout::null();
        self.last_graphics_embedded_layout = vk::PipelineLayout::null();
    }

    /// Invalidates cached compute descriptor-buffer layout state after pushing
    /// constants with an internal descriptor-free compute pipeline layout.
    pub(crate) fn invalidate_compute_descriptor_layout(&mut self) {
        self.last_compute_desc_layout = vk::PipelineLayout::null();
        self.last_compute_embedded_layout = vk::PipelineLayout::null();
    }

    pub fn bind_pipeline(&mut self, bind_point: vk::PipelineBindPoint, pipeline: vk::Pipeline) {
        match bind_point {
            vk::PipelineBindPoint::COMPUTE => {
                if self.last_compute_pso == pipeline {
                    return;
                }
                self.last_compute_pso = pipeline;
            }
            vk::PipelineBindPoint::GRAPHICS => {
                if self.last_graphics_pso == pipeline {
                    return;
                }
                self.last_graphics_pso = pipeline;
            }
            _ => {}
        }
        unsafe {
            self.ring
                .dev
                .device
                .cmd_bind_pipeline(self.cmd, bind_point, pipeline);
        }
    }

    pub fn bind_compute_pipeline(&mut self, pso: &VulkanPipeline) {
        self.bind_pipeline(vk::PipelineBindPoint::COMPUTE, pso.pipeline);
    }

    pub fn bind_graphics_pipeline(&mut self, pso: &VulkanPipeline) {
        self.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, pso.pipeline);
    }

    /// Binds Set 0 (`ResourceDescriptorHeap`) via `VK_EXT_descriptor_buffer`.
    pub fn bind_resource_heap(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        res_heap: &DescriptorBufferHeap,
    ) -> Result<()> {
        self.bound_res_addr = 0;
        self.bound_samp_addr = 0;
        match bind_point {
            vk::PipelineBindPoint::COMPUTE => {
                self.last_compute_desc_layout = vk::PipelineLayout::null();
                self.last_compute_embedded_layout = vk::PipelineLayout::null();
            }
            vk::PipelineBindPoint::GRAPHICS => {
                self.last_graphics_desc_layout = vk::PipelineLayout::null();
                self.last_graphics_embedded_layout = vk::PipelineLayout::null();
            }
            _ => {}
        }
        unsafe { res_heap.bind(self.cmd, bind_point, layout, 0) }
    }

    /// Pre-binds BOTH Set 0 (`ResourceDescriptorHeap`) and Set 1 (`SamplerDescriptorHeap`)
    /// descriptor buffers via `vkCmdBindDescriptorBuffersEXT` outside any render pass.
    ///
    /// Per `VUID-vkCmdBindDescriptorBuffersEXT-renderpass`, descriptor buffers must only be
    /// bound outside a render pass; subsequent `bind_descriptor_heaps` calls inside a render
    /// pass then only issue `vkCmdSetDescriptorBufferOffsetsEXT`.
    pub fn bind_descriptor_buffers(
        &mut self,
        res_heap: &DescriptorBufferHeap,
        samp_heap: &DescriptorBufferHeap,
    ) -> Result<()> {
        if self.in_render_pass {
            bail!("vkCmdBindDescriptorBuffersEXT must be called outside a render pass");
        }
        if self.bound_res_addr != res_heap.device_address
            || self.bound_samp_addr != samp_heap.device_address
        {
            unsafe {
                DescriptorBufferHeap::bind_descriptor_buffers_pair(self.cmd, res_heap, samp_heap)?;
            }
            self.bound_res_addr = res_heap.device_address;
            self.bound_samp_addr = samp_heap.device_address;
            self.last_compute_desc_layout = vk::PipelineLayout::null();
            self.last_graphics_desc_layout = vk::PipelineLayout::null();
            self.last_compute_embedded_layout = vk::PipelineLayout::null();
            self.last_graphics_embedded_layout = vk::PipelineLayout::null();
        }
        Ok(())
    }

    /// Binds BOTH Set 0 (`ResourceDescriptorHeap`) and Set 1 (`SamplerDescriptorHeap`)
    /// via `VK_EXT_descriptor_buffer`, skipping redundant `vkCmdBindDescriptorBuffersEXT`
    /// and `vkCmdSetDescriptorBufferOffsetsEXT` calls within the same command buffer.
    pub fn bind_descriptor_heaps(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        res_heap: &DescriptorBufferHeap,
        samp_heap: &DescriptorBufferHeap,
    ) -> Result<()> {
        let mut rebound_bufs = false;
        if self.bound_res_addr != res_heap.device_address
            || self.bound_samp_addr != samp_heap.device_address
        {
            if self.in_render_pass {
                bail!("bind_descriptor_buffers must be called before begin_rendering");
            }
            unsafe {
                DescriptorBufferHeap::bind_descriptor_buffers_pair(self.cmd, res_heap, samp_heap)?;
            }
            self.bound_res_addr = res_heap.device_address;
            self.bound_samp_addr = samp_heap.device_address;
            self.last_compute_desc_layout = vk::PipelineLayout::null();
            self.last_graphics_desc_layout = vk::PipelineLayout::null();
            self.last_compute_embedded_layout = vk::PipelineLayout::null();
            self.last_graphics_embedded_layout = vk::PipelineLayout::null();
            rebound_bufs = true;
        }
        let (cached, embedded) = match bind_point {
            vk::PipelineBindPoint::COMPUTE => (
                &mut self.last_compute_desc_layout,
                &mut self.last_compute_embedded_layout,
            ),
            vk::PipelineBindPoint::GRAPHICS => (
                &mut self.last_graphics_desc_layout,
                &mut self.last_graphics_embedded_layout,
            ),
            _ => {
                return unsafe {
                    DescriptorBufferHeap::set_descriptor_buffer_offsets_pair(
                        self.cmd, bind_point, layout, res_heap,
                    )
                };
            }
        };
        if rebound_bufs || *cached != layout {
            unsafe {
                DescriptorBufferHeap::set_descriptor_buffer_offsets_pair(
                    self.cmd, bind_point, layout, res_heap,
                )?;
            }
            *cached = layout;
            *embedded = vk::PipelineLayout::null();
        }
        Ok(())
    }

    /// Binds an `EMBEDDED_IMMUTABLE_SAMPLERS_EXT` descriptor set (e.g. Set 2 static samplers)
    /// for a pipeline using `VK_EXT_descriptor_buffer`, skipping redundant binds for identical layouts.
    pub fn bind_embedded_samplers(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set: u32,
    ) -> Result<()> {
        if set == 2 {
            let cached = match bind_point {
                vk::PipelineBindPoint::COMPUTE => Some(&mut self.last_compute_embedded_layout),
                vk::PipelineBindPoint::GRAPHICS => Some(&mut self.last_graphics_embedded_layout),
                _ => None,
            };
            if let Some(slot) = cached {
                if *slot == layout {
                    return Ok(());
                }
                *slot = layout;
            }
        }
        let Some(ext_db) = self.ring.dev.ext_descriptor_buffer.as_ref() else {
            bail!("Device does not support VK_EXT_descriptor_buffer");
        };
        unsafe {
            ext_db.cmd_bind_descriptor_buffer_embedded_samplers(self.cmd, bind_point, layout, set);
        }
        Ok(())
    }

    /// Pushes raw constant bytes to `layout`.
    pub fn push_constants(
        &mut self,
        layout: vk::PipelineLayout,
        stages: vk::ShaderStageFlags,
        offset: u32,
        data: &[u8],
    ) {
        if data.is_empty() {
            return;
        }
        unsafe {
            self.ring
                .dev
                .device
                .cmd_push_constants(self.cmd, layout, stages, offset, data);
        }
    }

    /// Packs root descriptors (64-bit `VkDeviceAddress` at `[0 .. 8*N)`) followed by
    /// 32-bit root constants at `[8*N ..)` matching `VictoryAbiSpec` and pushes them
    /// in a single `vkCmdPushConstants` call.
    pub fn push_victory_abi(
        &mut self,
        layout: vk::PipelineLayout,
        stages: vk::ShaderStageFlags,
        root_bdas: &[u64],
        user_data: &[u32],
    ) -> Result<()> {
        let total_bytes = root_bdas.len() * 8 + user_data.len() * 4;
        if total_bytes == 0 {
            return Ok(());
        }
        let max_bytes = self.ring.dev.caps.max_push_constants_size as usize;
        if total_bytes > max_bytes || total_bytes > 256 {
            bail!(
                "push_victory_abi payload ({total_bytes} B) exceeds device push constant limit ({max_bytes} B)"
            );
        }
        let mut buf = [0u8; 256];
        let mut off = 0usize;
        for &bda in root_bdas {
            buf[off..off + 8].copy_from_slice(&bda.to_le_bytes());
            off += 8;
        }
        for &word in user_data {
            buf[off..off + 4].copy_from_slice(&word.to_le_bytes());
            off += 4;
        }
        self.push_constants(layout, stages, 0, &buf[..total_bytes]);
        Ok(())
    }

    /// Begins a `VK_KHR_dynamic_rendering` pass (zero `VkRenderPass` / `VkFramebuffer`).
    pub fn begin_rendering(
        &mut self,
        area: vk::Rect2D,
        colors: &[ColorAttachment],
        depth: Option<&DepthAttachment>,
    ) {
        if self.in_render_pass {
            self.end_rendering();
        }
        let vk_colors: Vec<vk::RenderingAttachmentInfo<'_>> = colors
            .iter()
            .map(|c| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(c.view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(c.load_op)
                    .store_op(c.store_op)
                    .clear_value(vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: c.clear_color,
                        },
                    })
            })
            .collect();

        let depth_info = depth.map(|d| {
            let layout = if d.read_only {
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            };
            vk::RenderingAttachmentInfo::default()
                .image_view(d.view)
                .image_layout(layout)
                .load_op(d.load_op)
                .store_op(d.store_op)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: d.clear_depth,
                        stencil: d.clear_stencil,
                    },
                })
        });
        let stencil_info = depth.filter(|d| d.has_stencil).map(|d| {
            let layout = if d.read_only {
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
            };
            vk::RenderingAttachmentInfo::default()
                .image_view(d.view)
                .image_layout(layout)
                .load_op(d.stencil_load_op)
                .store_op(d.store_op)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: d.clear_depth,
                        stencil: d.clear_stencil,
                    },
                })
        });

        let mut info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&vk_colors);
        if let Some(ref d_info) = depth_info {
            info = info.depth_attachment(d_info);
        }
        if let Some(ref s_info) = stencil_info {
            info = info.stencil_attachment(s_info);
        }
        unsafe {
            self.ring.dev.device.cmd_begin_rendering(self.cmd, &info);
        }
        self.in_render_pass = true;
    }

    /// Ends the currently active `VK_KHR_dynamic_rendering` pass (if any).
    pub fn end_rendering(&mut self) {
        if self.in_render_pass {
            unsafe {
                self.ring.dev.device.cmd_end_rendering(self.cmd);
            }
            self.in_render_pass = false;
        }
    }

    /// Resets timestamp queries outside any render pass before recording timestamps.
    pub fn reset_query_pool(&mut self, pool: vk::QueryPool, first_query: u32, query_count: u32) {
        debug_assert!(!self.in_render_pass);
        unsafe {
            self.ring
                .dev
                .device
                .cmd_reset_query_pool(self.cmd, pool, first_query, query_count);
        }
    }

    /// Writes a Vulkan synchronization2 GPU timestamp into `pool[query]`.
    pub fn write_timestamp(
        &mut self,
        stage: vk::PipelineStageFlags2,
        pool: vk::QueryPool,
        query: u32,
    ) {
        unsafe {
            self.ring
                .dev
                .device
                .cmd_write_timestamp2(self.cmd, stage, pool, query);
        }
    }

    pub fn set_viewport(&mut self, viewport: vk::Viewport) {
        unsafe {
            self.ring
                .dev
                .device
                .cmd_set_viewport(self.cmd, 0, &[viewport]);
        }
    }

    pub fn set_viewports(&mut self, viewports: &[vk::Viewport]) {
        if !viewports.is_empty() {
            unsafe {
                self.ring
                    .dev
                    .device
                    .cmd_set_viewport(self.cmd, 0, viewports);
            }
        }
    }

    pub fn set_scissor(&mut self, scissor: vk::Rect2D) {
        unsafe {
            self.ring
                .dev
                .device
                .cmd_set_scissor(self.cmd, 0, &[scissor]);
        }
    }

    pub fn set_scissors(&mut self, scissors: &[vk::Rect2D]) {
        if !scissors.is_empty() {
            unsafe {
                self.ring.dev.device.cmd_set_scissor(self.cmd, 0, scissors);
            }
        }
    }

    pub fn set_blend_constants(&mut self, constants: [f32; 4]) {
        unsafe {
            self.ring
                .dev
                .device
                .cmd_set_blend_constants(self.cmd, &constants);
        }
    }

    pub fn set_stencil_reference(&mut self, reference: u32) {
        unsafe {
            self.ring.dev.device.cmd_set_stencil_reference(
                self.cmd,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                reference,
            );
        }
    }

    pub fn set_depth_bounds(&mut self, min_depth_bounds: f32, max_depth_bounds: f32) {
        unsafe {
            self.ring
                .dev
                .device
                .cmd_set_depth_bounds(self.cmd, min_depth_bounds, max_depth_bounds);
        }
    }

    pub fn set_primitive_topology(&mut self, topology: vk::PrimitiveTopology) {
        unsafe {
            self.ring
                .dev
                .device
                .cmd_set_primitive_topology(self.cmd, topology);
        }
    }

    pub fn bind_vertex_buffers(
        &mut self,
        first_binding: u32,
        buffers: &[vk::Buffer],
        offsets: &[u64],
    ) {
        if !buffers.is_empty() {
            unsafe {
                self.ring
                    .dev
                    .device
                    .cmd_bind_vertex_buffers(self.cmd, first_binding, buffers, offsets);
            }
        }
    }

    pub fn bind_vertex_buffers_with_strides(
        &mut self,
        first_binding: u32,
        buffers: &[vk::Buffer],
        offsets: &[u64],
        strides: &[u64],
    ) {
        if !buffers.is_empty() {
            unsafe {
                self.ring.dev.device.cmd_bind_vertex_buffers2(
                    self.cmd,
                    first_binding,
                    buffers,
                    offsets,
                    None,
                    Some(strides),
                );
            }
        }
    }

    pub fn bind_index_buffer(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        index_type: vk::IndexType,
    ) {
        unsafe {
            self.ring
                .dev
                .device
                .cmd_bind_index_buffer(self.cmd, buffer, offset, index_type);
        }
    }

    pub fn draw(
        &mut self,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) {
        unsafe {
            self.ring.dev.device.cmd_draw(
                self.cmd,
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            );
        }
    }

    pub fn draw_indexed(
        &mut self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        unsafe {
            self.ring.dev.device.cmd_draw_indexed(
                self.cmd,
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            );
        }
    }

    pub fn draw_mesh_tasks(&mut self, group_x: u32, group_y: u32, group_z: u32) -> Result<()> {
        let Some(ext_mesh) = self.ring.dev.ext_mesh_shader.as_ref() else {
            bail!("Device does not support VK_EXT_mesh_shader");
        };
        unsafe {
            ext_mesh.cmd_draw_mesh_tasks(self.cmd, group_x, group_y, group_z);
        }
        Ok(())
    }

    pub fn draw_indirect(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        draw_count: u32,
        stride: u32,
    ) {
        unsafe {
            self.ring
                .dev
                .device
                .cmd_draw_indirect(self.cmd, buffer, offset, draw_count, stride);
        }
    }

    pub fn draw_indirect_count(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        count_buffer: vk::Buffer,
        count_offset: u64,
        max_draw_count: u32,
        stride: u32,
    ) {
        unsafe {
            self.ring.dev.device.cmd_draw_indirect_count(
                self.cmd,
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
            );
        }
    }

    pub fn draw_indexed_indirect(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        draw_count: u32,
        stride: u32,
    ) {
        unsafe {
            self.ring
                .dev
                .device
                .cmd_draw_indexed_indirect(self.cmd, buffer, offset, draw_count, stride);
        }
    }

    pub fn draw_indexed_indirect_count(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        count_buffer: vk::Buffer,
        count_offset: u64,
        max_draw_count: u32,
        stride: u32,
    ) {
        unsafe {
            self.ring.dev.device.cmd_draw_indexed_indirect_count(
                self.cmd,
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
            );
        }
    }

    pub fn draw_mesh_tasks_indirect(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        draw_count: u32,
        stride: u32,
    ) -> Result<()> {
        let Some(ext_mesh) = self.ring.dev.ext_mesh_shader.as_ref() else {
            bail!("Device does not support VK_EXT_mesh_shader");
        };
        unsafe {
            ext_mesh.cmd_draw_mesh_tasks_indirect(self.cmd, buffer, offset, draw_count, stride);
        }
        Ok(())
    }

    pub fn draw_mesh_tasks_indirect_count(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        count_buffer: vk::Buffer,
        count_offset: u64,
        max_draw_count: u32,
        stride: u32,
    ) -> Result<()> {
        let Some(ext_mesh) = self.ring.dev.ext_mesh_shader.as_ref() else {
            bail!("Device does not support VK_EXT_mesh_shader");
        };
        unsafe {
            ext_mesh.cmd_draw_mesh_tasks_indirect_count(
                self.cmd,
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
            );
        }
        Ok(())
    }

    pub fn dispatch(&mut self, group_x: u32, group_y: u32, group_z: u32) {
        unsafe {
            self.ring
                .dev
                .device
                .cmd_dispatch(self.cmd, group_x, group_y, group_z);
        }
    }

    pub fn dispatch_indirect(&mut self, buffer: vk::Buffer, offset: u64) {
        unsafe {
            self.ring
                .dev
                .device
                .cmd_dispatch_indirect(self.cmd, buffer, offset);
        }
    }

    pub fn copy_buffer(
        &mut self,
        src: vk::Buffer,
        src_offset: u64,
        dst: vk::Buffer,
        dst_offset: u64,
        size: u64,
    ) {
        let region = vk::BufferCopy {
            src_offset,
            dst_offset,
            size,
        };
        unsafe {
            self.ring
                .dev
                .device
                .cmd_copy_buffer(self.cmd, src, dst, &[region]);
        }
    }

    pub fn copy_buffer_regions(
        &mut self,
        src: vk::Buffer,
        dst: vk::Buffer,
        regions: &[vk::BufferCopy],
    ) {
        if regions.is_empty() {
            return;
        }
        unsafe {
            self.ring
                .dev
                .device
                .cmd_copy_buffer(self.cmd, src, dst, regions);
        }
    }

    pub fn copy_buffer_to_image(
        &mut self,
        src: vk::Buffer,
        dst: vk::Image,
        dst_layout: vk::ImageLayout,
        regions: &[vk::BufferImageCopy],
    ) {
        if !regions.is_empty() {
            unsafe {
                self.ring
                    .dev
                    .device
                    .cmd_copy_buffer_to_image(self.cmd, src, dst, dst_layout, regions);
            }
        }
    }

    pub fn copy_image_to_buffer(
        &mut self,
        src: vk::Image,
        src_layout: vk::ImageLayout,
        dst: vk::Buffer,
        regions: &[vk::BufferImageCopy],
    ) {
        if !regions.is_empty() {
            unsafe {
                self.ring
                    .dev
                    .device
                    .cmd_copy_image_to_buffer(self.cmd, src, src_layout, dst, regions);
            }
        }
    }

    pub fn copy_image(
        &mut self,
        src: vk::Image,
        src_layout: vk::ImageLayout,
        dst: vk::Image,
        dst_layout: vk::ImageLayout,
        regions: &[vk::ImageCopy],
    ) {
        if !regions.is_empty() {
            unsafe {
                self.ring
                    .dev
                    .device
                    .cmd_copy_image(self.cmd, src, src_layout, dst, dst_layout, regions);
            }
        }
    }

    pub fn blit_image(
        &mut self,
        src: vk::Image,
        src_layout: vk::ImageLayout,
        dst: vk::Image,
        dst_layout: vk::ImageLayout,
        regions: &[vk::ImageBlit],
        filter: vk::Filter,
    ) {
        if !regions.is_empty() {
            unsafe {
                self.ring
                    .dev
                    .device
                    .cmd_blit_image(self.cmd, src, src_layout, dst, dst_layout, regions, filter);
            }
        }
    }

    pub fn memory_barrier(
        &mut self,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access);
        let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
        unsafe {
            self.ring.dev.device.cmd_pipeline_barrier2(self.cmd, &dep);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn image_barrier(
        &mut self,
        image: vk::Image,
        subresource: vk::ImageSubresourceRange,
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
            .subresource_range(subresource);
        let dep =
            vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier));
        unsafe {
            self.ring.dev.device.cmd_pipeline_barrier2(self.cmd, &dep);
        }
    }

    /// Emits any combination of memory and image barriers in a single `vkCmdPipelineBarrier2` call.
    pub fn pipeline_barriers(
        &mut self,
        memory_barriers: &[vk::MemoryBarrier2],
        image_barriers: &[vk::ImageMemoryBarrier2],
    ) {
        if memory_barriers.is_empty() && image_barriers.is_empty() {
            return;
        }
        let dep = vk::DependencyInfo::default()
            .memory_barriers(memory_barriers)
            .image_memory_barriers(image_barriers);
        unsafe {
            self.ring.dev.device.cmd_pipeline_barrier2(self.cmd, &dep);
        }
    }

    /// Makes prior GPU writes visible to HOST_COHERENT zero-copy memory.
    pub fn host_readback_barrier(
        &mut self,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
    ) {
        self.memory_barrier(
            src_stage,
            src_access,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
    }

    /// Finishes recording and submits asynchronously to the graphics+compute queue,
    /// returning the monotonically increasing timeline value signalled upon completion.
    pub fn submit(self) -> Result<u64> {
        self.submit_with_semaphores(None, None)
    }

    /// Finishes recording and submits asynchronously, waiting on a timeline semaphore
    /// value (e.g. a prior `vkQueueBindSparse` bind signal) before executing any commands.
    pub fn submit_waiting_timeline(
        mut self,
        wait_sem: vk::Semaphore,
        wait_val: u64,
    ) -> Result<u64> {
        self.submit_inner(
            None,
            Some((wait_sem, wait_val, vk::PipelineStageFlags2::ALL_COMMANDS)),
            None,
        )
    }

    /// Finishes recording and submits asynchronously with optional binary wait/signal
    /// semaphores (e.g. swapchain `image_available` and `render_finished`).
    pub fn submit_with_semaphores(
        mut self,
        wait_sem: Option<(vk::Semaphore, vk::PipelineStageFlags2)>,
        signal_sem: Option<(vk::Semaphore, vk::PipelineStageFlags2)>,
    ) -> Result<u64> {
        self.submit_inner(wait_sem, None, signal_sem)
    }

    fn submit_inner(
        &mut self,
        wait_sem: Option<(vk::Semaphore, vk::PipelineStageFlags2)>,
        wait_timeline: Option<(vk::Semaphore, u64, vk::PipelineStageFlags2)>,
        signal_sem: Option<(vk::Semaphore, vk::PipelineStageFlags2)>,
    ) -> Result<u64> {
        if self.in_render_pass {
            self.end_rendering();
        }
        let d = &self.ring.dev.device;
        let signal_val = self.ring.fence.reserve_signal();
        unsafe {
            d.end_command_buffer(self.cmd)
                .context("vkEndCommandBuffer failed")?;

            let mut waits = [vk::SemaphoreSubmitInfo::default(); 2];
            let mut wait_count = 0usize;
            if let Some((sem, stage)) = wait_sem {
                waits[wait_count] = vk::SemaphoreSubmitInfo::default()
                    .semaphore(sem)
                    .stage_mask(stage);
                wait_count += 1;
            }
            if let Some((sem, val, stage)) = wait_timeline {
                waits[wait_count] = vk::SemaphoreSubmitInfo::default()
                    .semaphore(sem)
                    .value(val)
                    .stage_mask(stage);
                wait_count += 1;
            }

            let mut signals = [vk::SemaphoreSubmitInfo::default(); 2];
            signals[0] = vk::SemaphoreSubmitInfo::default()
                .semaphore(self.ring.fence.semaphore)
                .value(signal_val)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
            let sig_count = if let Some((sem, stage)) = signal_sem {
                signals[1] = vk::SemaphoreSubmitInfo::default()
                    .semaphore(sem)
                    .stage_mask(stage);
                2
            } else {
                1
            };

            let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(self.cmd);
            let submit = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&waits[..wait_count])
                .command_buffer_infos(std::slice::from_ref(&cmd_info))
                .signal_semaphore_infos(&signals[..sig_count]);
            d.queue_submit2(self.ring.dev.graphics_queue, &[submit], vk::Fence::null())
                .context("vkQueueSubmit2 failed")?;
        }
        self.ring.slots[self.slot_idx].last_timeline_value = signal_val;
        self.submitted = true;
        Ok(signal_val)
    }

    /// Finishes recording, submits, and waits synchronously on the host for completion.
    pub fn submit_and_wait(mut self) -> Result<u64> {
        let val = self.submit_inner(None, None, None)?;
        self.ring.fence.wait_host(val, u64::MAX)?;
        Ok(val)
    }

    /// Finishes recording, submits, and waits up to `timeout_ns` nanoseconds for completion.
    pub fn submit_and_wait_timeout(mut self, timeout_ns: u64) -> Result<u64> {
        let val = self.submit_inner(None, None, None)?;
        self.ring.fence.wait_host(val, timeout_ns)?;
        Ok(val)
    }

    /// Finishes recording, submits after waiting on a timeline semaphore value,
    /// and waits up to `timeout_ns` nanoseconds for completion.
    pub fn submit_and_wait_timeout_waiting_timeline(
        mut self,
        timeout_ns: u64,
        wait_sem: vk::Semaphore,
        wait_val: u64,
    ) -> Result<u64> {
        let val = self.submit_inner(
            None,
            Some((wait_sem, wait_val, vk::PipelineStageFlags2::ALL_COMMANDS)),
            None,
        )?;
        self.ring.fence.wait_host(val, timeout_ns)?;
        Ok(val)
    }
}

impl Drop for CommandRecorder<'_> {
    fn drop(&mut self) {
        if !self.submitted {
            if self.in_render_pass {
                self.end_rendering();
            }
            unsafe {
                let _ = self.ring.dev.device.end_command_buffer(self.cmd);
            }
        }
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
