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

/// Hardware timeline semaphore wait descriptor for cross-queue `vkQueueSubmit2`
/// synchronization (e.g. Graphics waiting on DMA `Fam 1` and Async Compute `Fam 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimelineWait {
    pub semaphore: vk::Semaphore,
    pub value: u64,
    pub stage_mask: vk::PipelineStageFlags2,
}

impl TimelineWait {
    /// Constructs a timeline wait point at `stage_mask`.
    pub const fn new(
        semaphore: vk::Semaphore,
        value: u64,
        stage_mask: vk::PipelineStageFlags2,
    ) -> Self {
        Self {
            semaphore,
            value,
            stage_mask,
        }
    }

    /// Constructs a timeline wait point blocking `ALL_COMMANDS` until `semaphore >= value`.
    pub const fn all_commands(semaphore: vk::Semaphore, value: u64) -> Self {
        Self {
            semaphore,
            value,
            stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
        }
    }
}

const MAX_TRACKED_VB_SLOTS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq)]
struct BoundVertexBuffer {
    buffer: vk::Buffer,
    offset: u64,
    /// `Some(stride)` when bound via `vkCmdBindVertexBuffers2` with an explicit dynamic stride;
    /// `None` when bound via `vkCmdBindVertexBuffers` or after binding a pipeline without
    /// `VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE`.
    stride: Option<u64>,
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
        let mut completed_val = 0u64;
        if prev_val > 0 {
            let done = self.fence.current_value()?;
            if done < prev_val {
                self.fence.wait_host(prev_val, u64::MAX)?;
                completed_val = prev_val;
            } else {
                completed_val = done;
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
            last_completed_value: completed_val,
            in_render_pass: false,
            submitted: false,
            bound_res_addr: 0,
            bound_samp_addr: 0,
            bound_res_set_layout: vk::DescriptorSetLayout::null(),
            bound_samp_set_layout: vk::DescriptorSetLayout::null(),
            last_compute_pso: vk::Pipeline::null(),
            last_graphics_pso: vk::Pipeline::null(),
            last_compute_victory_layout: None,
            last_graphics_victory_layout: None,
            last_cmp_sets01_bound: false,
            last_gfx_sets01_bound: false,
            last_compute_desc_layout: vk::PipelineLayout::null(),
            last_graphics_desc_layout: vk::PipelineLayout::null(),
            last_cmp_embedded_set2: None,
            last_gfx_embedded_set2: None,
            last_compute_embedded_layout: vk::PipelineLayout::null(),
            last_graphics_embedded_layout: vk::PipelineLayout::null(),
            bound_vbs: [None; MAX_TRACKED_VB_SLOTS],
            bound_vb_stride_mask: 0,
            bound_ib: None,
            last_vp: None,
            last_sc: None,
            last_blend: None,
            last_stencil: None,
            last_db: None,
            last_topo: None,
            #[cfg(test)]
            desc_offset_emits: 0,
            #[cfg(test)]
            embedded_sampler_emits: 0,
            #[cfg(test)]
            vb_bind_emits: 0,
            #[cfg(test)]
            ib_bind_emits: 0,
            #[cfg(test)]
            dyn_state_emits: 0,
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
    last_completed_value: u64,
    in_render_pass: bool,
    submitted: bool,
    bound_res_addr: u64,
    bound_samp_addr: u64,
    bound_res_set_layout: vk::DescriptorSetLayout,
    bound_samp_set_layout: vk::DescriptorSetLayout,
    last_compute_pso: vk::Pipeline,
    last_graphics_pso: vk::Pipeline,
    last_compute_victory_layout: Option<(vk::PipelineLayout, Option<vk::DescriptorSetLayout>)>,
    last_graphics_victory_layout: Option<(vk::PipelineLayout, Option<vk::DescriptorSetLayout>)>,
    last_cmp_sets01_bound: bool,
    last_gfx_sets01_bound: bool,
    last_compute_desc_layout: vk::PipelineLayout,
    last_graphics_desc_layout: vk::PipelineLayout,
    last_cmp_embedded_set2: Option<vk::DescriptorSetLayout>,
    last_gfx_embedded_set2: Option<vk::DescriptorSetLayout>,
    last_compute_embedded_layout: vk::PipelineLayout,
    last_graphics_embedded_layout: vk::PipelineLayout,
    bound_vbs: [Option<BoundVertexBuffer>; MAX_TRACKED_VB_SLOTS],
    bound_vb_stride_mask: u32,
    bound_ib: Option<(vk::Buffer, u64, vk::IndexType)>,
    last_vp: Option<[u32; 6]>,
    last_sc: Option<[i32; 4]>,
    last_blend: Option<[u32; 4]>,
    last_stencil: Option<u32>,
    last_db: Option<[u32; 2]>,
    last_topo: Option<vk::PrimitiveTopology>,
    #[cfg(test)]
    pub(crate) desc_offset_emits: u32,
    #[cfg(test)]
    pub(crate) embedded_sampler_emits: u32,
    #[cfg(test)]
    pub(crate) vb_bind_emits: u32,
    #[cfg(test)]
    pub(crate) ib_bind_emits: u32,
    #[cfg(test)]
    pub(crate) dyn_state_emits: u32,
}

impl<'a> CommandRecorder<'a> {
    /// Returns the underlying raw Vulkan command buffer handle.
    #[inline]
    pub fn raw(&self) -> vk::CommandBuffer {
        self.cmd
    }

    /// Returns the timeline semaphore value already observed during `CommandRing::begin()`
    /// (`0` if the slot had no prior submission yet), avoiding a redundant
    /// `vkGetSemaphoreCounterValue` call before `begin()`.
    #[inline]
    pub fn last_completed_value(&self) -> u64 {
        self.last_completed_value
    }

    /// Returns the owning Vulkan device for inspecting device capabilities while recording.
    #[inline]
    pub fn device(&self) -> &VulkanDevice {
        &self.ring.dev
    }

    /// Returns the canonical push-constant `VkShaderStageFlags` shared by all Victory ABI
    /// pipelines on this recorder's device.
    #[inline]
    pub fn victory_abi_pc_stages(&self) -> vk::ShaderStageFlags {
        VulkanPipeline::victory_abi_pc_stages(&self.ring.dev)
    }

    #[inline]
    fn invalidate_vb_strides(&mut self) {
        let mut mask = self.bound_vb_stride_mask;
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(vb) = self.bound_vbs[slot].as_mut() {
                vb.stride = None;
            }
        }
        self.bound_vb_stride_mask = 0;
    }

    /// Invalidates cached pipeline, descriptor-offset, dynamic-state, and VB/IB state after an
    /// external pass binds its own raw pipelines, vertex/index buffers, dynamic states, or legacy
    /// descriptor sets on `self.raw()`.
    pub fn invalidate_external_bindings(&mut self) {
        self.bound_res_addr = 0;
        self.bound_samp_addr = 0;
        self.bound_res_set_layout = vk::DescriptorSetLayout::null();
        self.bound_samp_set_layout = vk::DescriptorSetLayout::null();
        self.last_compute_pso = vk::Pipeline::null();
        self.last_graphics_pso = vk::Pipeline::null();
        self.last_compute_victory_layout = None;
        self.last_graphics_victory_layout = None;
        self.last_cmp_sets01_bound = false;
        self.last_gfx_sets01_bound = false;
        self.last_compute_desc_layout = vk::PipelineLayout::null();
        self.last_graphics_desc_layout = vk::PipelineLayout::null();
        self.last_cmp_embedded_set2 = None;
        self.last_gfx_embedded_set2 = None;
        self.last_compute_embedded_layout = vk::PipelineLayout::null();
        self.last_graphics_embedded_layout = vk::PipelineLayout::null();
        self.bound_vbs = [None; MAX_TRACKED_VB_SLOTS];
        self.bound_vb_stride_mask = 0;
        self.bound_ib = None;
        self.last_vp = None;
        self.last_sc = None;
        self.last_blend = None;
        self.last_stencil = None;
        self.last_db = None;
        self.last_topo = None;
    }

    /// Invalidates cached compute descriptor-buffer layout state (Sets 0 & 1 and Set 2)
    /// after binding/pushing constants with a non-Victory-ABI compute pipeline layout
    /// (e.g. `IndirectClamper`, RT helpers, or GPU detiler).
    pub fn invalidate_compute_descriptor_layout(&mut self) {
        self.last_cmp_sets01_bound = false;
        self.last_cmp_embedded_set2 = None;
        self.last_compute_desc_layout = vk::PipelineLayout::null();
        self.last_compute_embedded_layout = vk::PipelineLayout::null();
    }

    /// Invalidates cached graphics descriptor-buffer layout state (Sets 0 & 1 and Set 2)
    /// after binding/pushing constants with a non-Victory-ABI graphics pipeline layout.
    pub fn invalidate_graphics_descriptor_layout(&mut self) {
        self.last_gfx_sets01_bound = false;
        self.last_gfx_embedded_set2 = None;
        self.last_graphics_desc_layout = vk::PipelineLayout::null();
        self.last_graphics_embedded_layout = vk::PipelineLayout::null();
    }

    #[inline]
    pub fn bind_pipeline(&mut self, bind_point: vk::PipelineBindPoint, pipeline: vk::Pipeline) {
        match bind_point {
            vk::PipelineBindPoint::COMPUTE => {
                self.last_compute_victory_layout = None;
                if self.last_compute_pso == pipeline {
                    return;
                }
                self.last_compute_pso = pipeline;
            }
            vk::PipelineBindPoint::GRAPHICS => {
                self.last_graphics_victory_layout = None;
                if self.last_graphics_pso == pipeline {
                    return;
                }
                self.last_graphics_pso = pipeline;
                // Raw graphics pipeline may have static viewport/scissor/blend/stencil/depth-bounds/
                // topology/vertex-stride state that disturbs dynamic state per Vulkan spec.
                self.invalidate_vb_strides();
                self.last_vp = None;
                self.last_sc = None;
                self.last_blend = None;
                self.last_stencil = None;
                self.last_db = None;
                self.last_topo = None;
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

    #[inline]
    pub fn bind_compute_pipeline(&mut self, pso: &VulkanPipeline) {
        self.last_compute_victory_layout = Some((pso.layout, pso.static_sampler_set_layout()));
        if self.last_compute_pso == pso.pipeline {
            return;
        }
        self.emit_bind_compute_pipeline(pso.pipeline);
    }

    #[cold]
    #[inline(never)]
    fn emit_bind_compute_pipeline(&mut self, pipeline: vk::Pipeline) {
        self.last_compute_pso = pipeline;
        unsafe {
            self.ring.dev.device.cmd_bind_pipeline(
                self.cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipeline,
            );
        }
    }

    #[inline]
    pub fn bind_graphics_pipeline(&mut self, pso: &VulkanPipeline) {
        self.last_graphics_victory_layout = Some((pso.layout, pso.static_sampler_set_layout()));
        if self.last_graphics_pso == pso.pipeline {
            return;
        }
        self.emit_bind_graphics_pipeline(pso);
    }

    #[cold]
    #[inline(never)]
    fn emit_bind_graphics_pipeline(&mut self, pso: &VulkanPipeline) {
        self.last_graphics_pso = pso.pipeline;
        if !pso.is_mesh && !pso.has_dynamic_vertex_stride {
            // Binding a vertex-input graphics pipeline without
            // VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE sets static vertex binding
            // strides and disturbs dynamic stride state; keep buffer/offset intact and
            // clear cached strides.
            //
            // Per Vulkan 1.3+ spec (Dynamic State / Pipeline Binding), mesh-shader
            // pipelines omit pVertexInputState and pInputAssemblyState (NULL / ignored),
            // so binding a mesh pipeline does NOT disturb dynamic primitive topology or
            // dynamic vertex input binding stride state.
            self.invalidate_vb_strides();
        }
        unsafe {
            self.ring.dev.device.cmd_bind_pipeline(
                self.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pso.pipeline,
            );
        }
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
        self.bound_res_set_layout = vk::DescriptorSetLayout::null();
        self.bound_samp_set_layout = vk::DescriptorSetLayout::null();
        self.last_cmp_sets01_bound = false;
        self.last_gfx_sets01_bound = false;
        self.last_cmp_embedded_set2 = None;
        self.last_gfx_embedded_set2 = None;
        self.last_compute_desc_layout = vk::PipelineLayout::null();
        self.last_graphics_desc_layout = vk::PipelineLayout::null();
        self.last_compute_embedded_layout = vk::PipelineLayout::null();
        self.last_graphics_embedded_layout = vk::PipelineLayout::null();
        unsafe { res_heap.bind(self.cmd, bind_point, layout, 0) }
    }

    #[inline]
    fn ensure_descriptor_buffers_bound(
        &mut self,
        res_heap: &DescriptorBufferHeap,
        samp_heap: &DescriptorBufferHeap,
    ) -> Result<bool> {
        if self.bound_res_addr == res_heap.device_address
            && self.bound_samp_addr == samp_heap.device_address
            && self.bound_res_set_layout == res_heap.set_layout
            && self.bound_samp_set_layout == samp_heap.set_layout
        {
            return Ok(false);
        }
        self.emit_bind_descriptor_buffers_pair(res_heap, samp_heap)
    }

    #[cold]
    #[inline(never)]
    fn emit_bind_descriptor_buffers_pair(
        &mut self,
        res_heap: &DescriptorBufferHeap,
        samp_heap: &DescriptorBufferHeap,
    ) -> Result<bool> {
        if self.in_render_pass {
            bail!("bind_descriptor_buffers must be called before begin_rendering");
        }
        unsafe {
            DescriptorBufferHeap::bind_descriptor_buffers_pair(self.cmd, res_heap, samp_heap)?;
        }
        self.bound_res_addr = res_heap.device_address;
        self.bound_samp_addr = samp_heap.device_address;
        self.bound_res_set_layout = res_heap.set_layout;
        self.bound_samp_set_layout = samp_heap.set_layout;
        self.last_cmp_sets01_bound = false;
        self.last_gfx_sets01_bound = false;
        self.last_cmp_embedded_set2 = None;
        self.last_gfx_embedded_set2 = None;
        self.last_compute_desc_layout = vk::PipelineLayout::null();
        self.last_graphics_desc_layout = vk::PipelineLayout::null();
        self.last_compute_embedded_layout = vk::PipelineLayout::null();
        self.last_graphics_embedded_layout = vk::PipelineLayout::null();
        Ok(true)
    }

    #[inline]
    fn bind_victory_abi_sets01(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        res_heap: &DescriptorBufferHeap,
        samp_heap: &DescriptorBufferHeap,
    ) -> Result<()> {
        let rebound_bufs = self.ensure_descriptor_buffers_bound(res_heap, samp_heap)?;
        let already_bound = match bind_point {
            vk::PipelineBindPoint::COMPUTE => self.last_cmp_sets01_bound,
            vk::PipelineBindPoint::GRAPHICS => self.last_gfx_sets01_bound,
            _ => false,
        };
        if !rebound_bufs && already_bound {
            return Ok(());
        }
        self.emit_bind_victory_abi_sets01(bind_point, layout, res_heap)
    }

    #[cold]
    #[inline(never)]
    fn emit_bind_victory_abi_sets01(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        res_heap: &DescriptorBufferHeap,
    ) -> Result<()> {
        let (sets01_bound, raw_desc, embedded_set2, raw_embedded) = match bind_point {
            vk::PipelineBindPoint::COMPUTE => (
                &mut self.last_cmp_sets01_bound,
                &mut self.last_compute_desc_layout,
                &mut self.last_cmp_embedded_set2,
                &mut self.last_compute_embedded_layout,
            ),
            vk::PipelineBindPoint::GRAPHICS => (
                &mut self.last_gfx_sets01_bound,
                &mut self.last_graphics_desc_layout,
                &mut self.last_gfx_embedded_set2,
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
        unsafe {
            DescriptorBufferHeap::set_descriptor_buffer_offsets_pair(
                self.cmd, bind_point, layout, res_heap,
            )?;
        }
        *sets01_bound = true;
        *raw_desc = vk::PipelineLayout::null();
        *embedded_set2 = None;
        *raw_embedded = vk::PipelineLayout::null();
        #[cfg(test)]
        {
            self.desc_offset_emits += 1;
        }
        Ok(())
    }

    #[inline]
    fn bind_victory_abi_embedded_set2(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set2_layout: vk::DescriptorSetLayout,
    ) -> Result<()> {
        let already_bound = match bind_point {
            vk::PipelineBindPoint::COMPUTE => self.last_cmp_embedded_set2 == Some(set2_layout),
            vk::PipelineBindPoint::GRAPHICS => self.last_gfx_embedded_set2 == Some(set2_layout),
            _ => false,
        };
        if already_bound {
            return Ok(());
        }
        self.emit_bind_victory_abi_embedded_set2(bind_point, layout, set2_layout)
    }

    #[cold]
    #[inline(never)]
    fn emit_bind_victory_abi_embedded_set2(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set2_layout: vk::DescriptorSetLayout,
    ) -> Result<()> {
        let Some(ext_db) = self.ring.dev.ext_descriptor_buffer.as_ref() else {
            bail!("Device does not support VK_EXT_descriptor_buffer");
        };
        unsafe {
            ext_db.cmd_bind_descriptor_buffer_embedded_samplers(self.cmd, bind_point, layout, 2);
        }
        match bind_point {
            vk::PipelineBindPoint::COMPUTE => {
                self.last_cmp_embedded_set2 = Some(set2_layout);
                self.last_compute_embedded_layout = vk::PipelineLayout::null();
            }
            vk::PipelineBindPoint::GRAPHICS => {
                self.last_gfx_embedded_set2 = Some(set2_layout);
                self.last_graphics_embedded_layout = vk::PipelineLayout::null();
            }
            _ => {}
        }
        #[cfg(test)]
        {
            self.embedded_sampler_emits += 1;
        }
        Ok(())
    }

    /// Pre-binds BOTH Set 0 (`ResourceDescriptorHeap`) and Set 1 (`SamplerDescriptorHeap`)
    /// descriptor buffers via `vkCmdBindDescriptorBuffersEXT` outside any render pass.
    ///
    /// Per `VUID-vkCmdBindDescriptorBuffersEXT-renderpass`, descriptor buffers must only be
    /// bound outside a render pass; subsequent descriptor-heap binds inside a render pass
    /// then only issue `vkCmdSetDescriptorBufferOffsetsEXT` (once per CB per bind point for
    /// Victory ABI pipelines).
    #[inline]
    pub fn bind_descriptor_buffers(
        &mut self,
        res_heap: &DescriptorBufferHeap,
        samp_heap: &DescriptorBufferHeap,
    ) -> Result<()> {
        if self.in_render_pass {
            bail!("vkCmdBindDescriptorBuffersEXT must be called outside a render pass");
        }
        let _ = self.ensure_descriptor_buffers_bound(res_heap, samp_heap)?;
        Ok(())
    }

    /// Binds Sets 0 & 1 (`res_heap` + `samp_heap`) and any Set 2 embedded static samplers
    /// for a Victory ABI [`VulkanPipeline`] (Compute or Graphics).
    ///
    /// Because all Victory ABI layouts share identical canonical push-constant ranges and
    /// Sets 0 & 1 layouts (Vulkan §14.2.2), `vkCmdSetDescriptorBufferOffsetsEXT` for Sets 0 & 1
    /// is emitted at most ONCE per command buffer per bind point (until invalidated), and
    /// `vkCmdBindDescriptorBufferEmbeddedSamplersEXT` for Set 2 is emitted ONLY when
    /// `pso.static_sampler_set_layout()` actually changes.
    #[inline]
    pub fn bind_pipeline_descriptors(
        &mut self,
        pso: &VulkanPipeline,
        res_heap: &DescriptorBufferHeap,
        samp_heap: &DescriptorBufferHeap,
    ) -> Result<()> {
        let bind_point = if pso.is_compute {
            vk::PipelineBindPoint::COMPUTE
        } else {
            vk::PipelineBindPoint::GRAPHICS
        };
        self.bind_victory_abi_sets01(bind_point, pso.layout, res_heap, samp_heap)?;
        if let Some(set2_dsl) = pso.static_sampler_set_layout() {
            self.bind_victory_abi_embedded_set2(bind_point, pso.layout, set2_dsl)?;
        }
        Ok(())
    }

    /// Binds BOTH Set 0 (`ResourceDescriptorHeap`) and Set 1 (`SamplerDescriptorHeap`)
    /// via `VK_EXT_descriptor_buffer`, skipping redundant `vkCmdBindDescriptorBuffersEXT`
    /// and `vkCmdSetDescriptorBufferOffsetsEXT` calls within the same command buffer.
    ///
    /// When `layout` belongs to the currently bound Victory ABI [`VulkanPipeline`] (bound via
    /// [`Self::bind_compute_pipeline`] or [`Self::bind_graphics_pipeline`]), Sets 0 & 1 offsets
    /// are emitted at most once per command buffer per bind point across ALL Victory ABI layouts
    /// (even across distinct Set 2 static-sampler sets) without disturbing Set 2.
    #[inline]
    pub fn bind_descriptor_heaps(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        res_heap: &DescriptorBufferHeap,
        samp_heap: &DescriptorBufferHeap,
    ) -> Result<()> {
        let is_victory_abi = match bind_point {
            vk::PipelineBindPoint::COMPUTE => self
                .last_compute_victory_layout
                .is_some_and(|(l, _)| l == layout),
            vk::PipelineBindPoint::GRAPHICS => self
                .last_graphics_victory_layout
                .is_some_and(|(l, _)| l == layout),
            _ => false,
        };
        if is_victory_abi {
            return self.bind_victory_abi_sets01(bind_point, layout, res_heap, samp_heap);
        }

        let rebound_bufs = self.ensure_descriptor_buffers_bound(res_heap, samp_heap)?;
        let (sets01_bound, cached, embedded_set2, embedded) = match bind_point {
            vk::PipelineBindPoint::COMPUTE => (
                &mut self.last_cmp_sets01_bound,
                &mut self.last_compute_desc_layout,
                &mut self.last_cmp_embedded_set2,
                &mut self.last_compute_embedded_layout,
            ),
            vk::PipelineBindPoint::GRAPHICS => (
                &mut self.last_gfx_sets01_bound,
                &mut self.last_graphics_desc_layout,
                &mut self.last_gfx_embedded_set2,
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
            *sets01_bound = false;
            *cached = layout;
            *embedded_set2 = None;
            *embedded = vk::PipelineLayout::null();
            #[cfg(test)]
            {
                self.desc_offset_emits += 1;
            }
        }
        Ok(())
    }

    /// Binds an `EMBEDDED_IMMUTABLE_SAMPLERS_EXT` descriptor set (e.g. Set 2 static samplers)
    /// for a pipeline using `VK_EXT_descriptor_buffer`, skipping redundant binds when Set 2
    /// has not changed.
    #[inline]
    pub fn bind_embedded_samplers(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set: u32,
    ) -> Result<()> {
        if set == 2 {
            let victory_set2 = match bind_point {
                vk::PipelineBindPoint::COMPUTE => self
                    .last_compute_victory_layout
                    .and_then(|(l, s2)| (l == layout).then_some(s2).flatten()),
                vk::PipelineBindPoint::GRAPHICS => self
                    .last_graphics_victory_layout
                    .and_then(|(l, s2)| (l == layout).then_some(s2).flatten()),
                _ => None,
            };
            if let Some(set2_dsl) = victory_set2 {
                return self.bind_victory_abi_embedded_set2(bind_point, layout, set2_dsl);
            }
            let cached = match bind_point {
                vk::PipelineBindPoint::COMPUTE => Some((
                    &mut self.last_cmp_sets01_bound,
                    &mut self.last_cmp_embedded_set2,
                    &mut self.last_compute_embedded_layout,
                )),
                vk::PipelineBindPoint::GRAPHICS => Some((
                    &mut self.last_gfx_sets01_bound,
                    &mut self.last_gfx_embedded_set2,
                    &mut self.last_graphics_embedded_layout,
                )),
                _ => None,
            };
            if let Some((sets01_bound, embedded_set2, slot)) = cached {
                if *slot == layout {
                    return Ok(());
                }
                *sets01_bound = false;
                *embedded_set2 = None;
                *slot = layout;
            }
        }
        let Some(ext_db) = self.ring.dev.ext_descriptor_buffer.as_ref() else {
            bail!("Device does not support VK_EXT_descriptor_buffer");
        };
        unsafe {
            ext_db.cmd_bind_descriptor_buffer_embedded_samplers(self.cmd, bind_point, layout, set);
        }
        #[cfg(test)]
        {
            self.embedded_sampler_emits += 1;
        }
        Ok(())
    }

    /// Pushes raw constant bytes to `layout`.
    #[inline]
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

    /// Pushes raw constant bytes using `pso`'s canonical Victory ABI layout and canonical
    /// push-constant stage flags ([`VulkanPipeline::victory_abi_pc_stages`]).
    #[inline]
    pub fn push_constants_victory_abi(
        &mut self,
        pso: &VulkanPipeline,
        offset: u32,
        data: &[u8],
    ) {
        self.push_constants(pso.layout, pso.push_constant_stages, offset, data);
    }

    /// Packs root descriptors (64-bit `VkDeviceAddress` at `[0 .. 8*N)`) followed by
    /// 32-bit root constants at `[8*N ..)` matching `VictoryAbiSpec` and pushes them
    /// in a single `vkCmdPushConstants` call.
    #[inline]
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
        let make_color = |c: &ColorAttachment| {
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
        };
        let mut stack_colors = [vk::RenderingAttachmentInfo::default(); 8];
        let heap_colors: Vec<vk::RenderingAttachmentInfo<'_>>;
        let vk_colors: &[vk::RenderingAttachmentInfo<'_>] = if colors.len() <= stack_colors.len() {
            for (dst, src) in stack_colors.iter_mut().zip(colors.iter()) {
                *dst = make_color(src);
            }
            &stack_colors[..colors.len()]
        } else {
            heap_colors = colors.iter().map(make_color).collect();
            &heap_colors
        };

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

    #[inline]
    pub fn set_viewport(&mut self, viewport: vk::Viewport) {
        let key = [
            viewport.x.to_bits(),
            viewport.y.to_bits(),
            viewport.width.to_bits(),
            viewport.height.to_bits(),
            viewport.min_depth.to_bits(),
            viewport.max_depth.to_bits(),
        ];
        if self.last_vp == Some(key) {
            return;
        }
        self.emit_set_viewport(key, viewport);
    }

    #[cold]
    #[inline(never)]
    fn emit_set_viewport(&mut self, key: [u32; 6], viewport: vk::Viewport) {
        self.last_vp = Some(key);
        unsafe {
            self.ring
                .dev
                .device
                .cmd_set_viewport(self.cmd, 0, &[viewport]);
        }
        #[cfg(test)]
        {
            self.dyn_state_emits += 1;
        }
    }

    #[inline]
    pub fn set_viewports(&mut self, viewports: &[vk::Viewport]) {
        if viewports.len() == 1 {
            self.set_viewport(viewports[0]);
            return;
        }
        if !viewports.is_empty() {
            self.emit_set_viewports(viewports);
        }
    }

    #[cold]
    #[inline(never)]
    fn emit_set_viewports(&mut self, viewports: &[vk::Viewport]) {
        self.last_vp = None;
        unsafe {
            self.ring
                .dev
                .device
                .cmd_set_viewport(self.cmd, 0, viewports);
        }
        #[cfg(test)]
        {
            self.dyn_state_emits += 1;
        }
    }

    #[inline]
    pub fn set_scissor(&mut self, scissor: vk::Rect2D) {
        let key = [
            scissor.offset.x,
            scissor.offset.y,
            scissor.extent.width as i32,
            scissor.extent.height as i32,
        ];
        if self.last_sc == Some(key) {
            return;
        }
        self.emit_set_scissor(key, scissor);
    }

    #[cold]
    #[inline(never)]
    fn emit_set_scissor(&mut self, key: [i32; 4], scissor: vk::Rect2D) {
        self.last_sc = Some(key);
        unsafe {
            self.ring
                .dev
                .device
                .cmd_set_scissor(self.cmd, 0, &[scissor]);
        }
        #[cfg(test)]
        {
            self.dyn_state_emits += 1;
        }
    }

    #[inline]
    pub fn set_scissors(&mut self, scissors: &[vk::Rect2D]) {
        if scissors.len() == 1 {
            self.set_scissor(scissors[0]);
            return;
        }
        if !scissors.is_empty() {
            self.emit_set_scissors(scissors);
        }
    }

    #[cold]
    #[inline(never)]
    fn emit_set_scissors(&mut self, scissors: &[vk::Rect2D]) {
        self.last_sc = None;
        unsafe {
            self.ring.dev.device.cmd_set_scissor(self.cmd, 0, scissors);
        }
        #[cfg(test)]
        {
            self.dyn_state_emits += 1;
        }
    }

    #[inline]
    pub fn set_blend_constants(&mut self, constants: [f32; 4]) {
        let key = [
            constants[0].to_bits(),
            constants[1].to_bits(),
            constants[2].to_bits(),
            constants[3].to_bits(),
        ];
        if self.last_blend == Some(key) {
            return;
        }
        self.emit_set_blend_constants(key, constants);
    }

    #[cold]
    #[inline(never)]
    fn emit_set_blend_constants(&mut self, key: [u32; 4], constants: [f32; 4]) {
        self.last_blend = Some(key);
        unsafe {
            self.ring
                .dev
                .device
                .cmd_set_blend_constants(self.cmd, &constants);
        }
        #[cfg(test)]
        {
            self.dyn_state_emits += 1;
        }
    }

    #[inline]
    pub fn set_stencil_reference(&mut self, reference: u32) {
        if self.last_stencil == Some(reference) {
            return;
        }
        self.emit_set_stencil_reference(reference);
    }

    #[cold]
    #[inline(never)]
    fn emit_set_stencil_reference(&mut self, reference: u32) {
        self.last_stencil = Some(reference);
        unsafe {
            self.ring.dev.device.cmd_set_stencil_reference(
                self.cmd,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                reference,
            );
        }
        #[cfg(test)]
        {
            self.dyn_state_emits += 1;
        }
    }

    #[inline]
    pub fn set_depth_bounds(&mut self, min_depth_bounds: f32, max_depth_bounds: f32) {
        let key = [min_depth_bounds.to_bits(), max_depth_bounds.to_bits()];
        if self.last_db == Some(key) {
            return;
        }
        self.emit_set_depth_bounds(key, min_depth_bounds, max_depth_bounds);
    }

    #[cold]
    #[inline(never)]
    fn emit_set_depth_bounds(
        &mut self,
        key: [u32; 2],
        min_depth_bounds: f32,
        max_depth_bounds: f32,
    ) {
        self.last_db = Some(key);
        unsafe {
            self.ring
                .dev
                .device
                .cmd_set_depth_bounds(self.cmd, min_depth_bounds, max_depth_bounds);
        }
        #[cfg(test)]
        {
            self.dyn_state_emits += 1;
        }
    }

    #[inline]
    pub fn set_primitive_topology(&mut self, topology: vk::PrimitiveTopology) {
        if self.last_topo == Some(topology) {
            return;
        }
        self.emit_set_primitive_topology(topology);
    }

    #[cold]
    #[inline(never)]
    fn emit_set_primitive_topology(&mut self, topology: vk::PrimitiveTopology) {
        self.last_topo = Some(topology);
        unsafe {
            self.ring
                .dev
                .device
                .cmd_set_primitive_topology(self.cmd, topology);
        }
        #[cfg(test)]
        {
            self.dyn_state_emits += 1;
        }
    }

    #[inline]
    pub fn bind_vertex_buffers(
        &mut self,
        first_binding: u32,
        buffers: &[vk::Buffer],
        offsets: &[u64],
    ) {
        if buffers.is_empty() {
            return;
        }
        let n = buffers.len();
        if offsets.len() == n {
            let mut lo = 0usize;
            while lo < n {
                let slot = (first_binding as usize).saturating_add(lo);
                if slot < MAX_TRACKED_VB_SLOTS
                    && self.bound_vbs[slot]
                        .is_some_and(|b| b.buffer == buffers[lo] && b.offset == offsets[lo])
                {
                    lo += 1;
                } else {
                    break;
                }
            }
            if lo == n {
                return;
            }
            self.emit_bind_vertex_buffers_range(first_binding, buffers, offsets, lo);
            return;
        }
        self.emit_bind_vertex_buffers_raw(first_binding, buffers, offsets);
    }

    #[cold]
    #[inline(never)]
    fn emit_bind_vertex_buffers_range(
        &mut self,
        first_binding: u32,
        buffers: &[vk::Buffer],
        offsets: &[u64],
        lo: usize,
    ) {
        let mut hi = buffers.len();
        while hi > lo {
            let idx = hi - 1;
            let slot = (first_binding as usize).saturating_add(idx);
            if slot < MAX_TRACKED_VB_SLOTS
                && self.bound_vbs[slot]
                    .is_some_and(|b| b.buffer == buffers[idx] && b.offset == offsets[idx])
            {
                hi -= 1;
            } else {
                break;
            }
        }
        for idx in lo..hi {
            let slot = (first_binding as usize).saturating_add(idx);
            if slot < MAX_TRACKED_VB_SLOTS {
                self.bound_vbs[slot] = Some(BoundVertexBuffer {
                    buffer: buffers[idx],
                    offset: offsets[idx],
                    stride: None,
                });
                self.bound_vb_stride_mask &= !(1u32 << slot);
            }
        }
        unsafe {
            self.ring.dev.device.cmd_bind_vertex_buffers(
                self.cmd,
                first_binding + lo as u32,
                &buffers[lo..hi],
                &offsets[lo..hi],
            );
        }
        #[cfg(test)]
        {
            self.vb_bind_emits += 1;
        }
    }

    #[cold]
    #[inline(never)]
    fn emit_bind_vertex_buffers_raw(
        &mut self,
        first_binding: u32,
        buffers: &[vk::Buffer],
        offsets: &[u64],
    ) {
        for idx in 0..buffers.len() {
            let slot = (first_binding as usize).saturating_add(idx);
            if slot < MAX_TRACKED_VB_SLOTS {
                self.bound_vbs[slot] = None;
                self.bound_vb_stride_mask &= !(1u32 << slot);
            }
        }
        unsafe {
            self.ring
                .dev
                .device
                .cmd_bind_vertex_buffers(self.cmd, first_binding, buffers, offsets);
        }
        #[cfg(test)]
        {
            self.vb_bind_emits += 1;
        }
    }

    /// Fast single-slot path equivalent to `bind_vertex_buffers_with_strides(slot, &[buffer], &[offset], &[stride])`,
    /// sharing the exact same `bound_vbs` / `bound_vb_stride_mask` deduplication state.
    #[inline]
    pub fn bind_vertex_buffer_with_stride(
        &mut self,
        slot: u32,
        buffer: vk::Buffer,
        offset: u64,
        stride: u64,
    ) {
        let idx = slot as usize;
        let entry = BoundVertexBuffer {
            buffer,
            offset,
            stride: Some(stride),
        };
        if idx < MAX_TRACKED_VB_SLOTS && self.bound_vbs[idx] == Some(entry) {
            return;
        }
        self.emit_bind_vertex_buffer_with_stride(slot, entry, stride);
    }

    #[cold]
    #[inline(never)]
    fn emit_bind_vertex_buffer_with_stride(
        &mut self,
        slot: u32,
        entry: BoundVertexBuffer,
        stride: u64,
    ) {
        let idx = slot as usize;
        if idx < MAX_TRACKED_VB_SLOTS {
            self.bound_vbs[idx] = Some(entry);
            self.bound_vb_stride_mask |= 1u32 << idx;
        }
        unsafe {
            self.ring.dev.device.cmd_bind_vertex_buffers2(
                self.cmd,
                slot,
                std::slice::from_ref(&entry.buffer),
                std::slice::from_ref(&entry.offset),
                None,
                Some(std::slice::from_ref(&stride)),
            );
        }
        #[cfg(test)]
        {
            self.vb_bind_emits += 1;
        }
    }

    #[inline]
    pub fn bind_vertex_buffers_with_strides(
        &mut self,
        first_binding: u32,
        buffers: &[vk::Buffer],
        offsets: &[u64],
        strides: &[u64],
    ) {
        if buffers.is_empty() {
            return;
        }
        let n = buffers.len();
        if n == 1 && offsets.len() == 1 && strides.len() == 1 {
            self.bind_vertex_buffer_with_stride(first_binding, buffers[0], offsets[0], strides[0]);
            return;
        }
        if offsets.len() == n && strides.len() == n {
            let mut lo = 0usize;
            while lo < n {
                let slot = (first_binding as usize).saturating_add(lo);
                if slot < MAX_TRACKED_VB_SLOTS
                    && self.bound_vbs[slot]
                        == Some(BoundVertexBuffer {
                            buffer: buffers[lo],
                            offset: offsets[lo],
                            stride: Some(strides[lo]),
                        })
                {
                    lo += 1;
                } else {
                    break;
                }
            }
            if lo == n {
                return;
            }
            self.emit_bind_vertex_buffers_with_strides_range(
                first_binding,
                buffers,
                offsets,
                strides,
                lo,
            );
            return;
        }
        self.emit_bind_vertex_buffers_with_strides_raw(first_binding, buffers, offsets, strides);
    }

    #[cold]
    #[inline(never)]
    fn emit_bind_vertex_buffers_with_strides_range(
        &mut self,
        first_binding: u32,
        buffers: &[vk::Buffer],
        offsets: &[u64],
        strides: &[u64],
        lo: usize,
    ) {
        let mut hi = buffers.len();
        while hi > lo {
            let idx = hi - 1;
            let slot = (first_binding as usize).saturating_add(idx);
            if slot < MAX_TRACKED_VB_SLOTS
                && self.bound_vbs[slot]
                    == Some(BoundVertexBuffer {
                        buffer: buffers[idx],
                        offset: offsets[idx],
                        stride: Some(strides[idx]),
                    })
            {
                hi -= 1;
            } else {
                break;
            }
        }
        for idx in lo..hi {
            let slot = (first_binding as usize).saturating_add(idx);
            if slot < MAX_TRACKED_VB_SLOTS {
                self.bound_vbs[slot] = Some(BoundVertexBuffer {
                    buffer: buffers[idx],
                    offset: offsets[idx],
                    stride: Some(strides[idx]),
                });
                self.bound_vb_stride_mask |= 1u32 << slot;
            }
        }
        unsafe {
            self.ring.dev.device.cmd_bind_vertex_buffers2(
                self.cmd,
                first_binding + lo as u32,
                &buffers[lo..hi],
                &offsets[lo..hi],
                None,
                Some(&strides[lo..hi]),
            );
        }
        #[cfg(test)]
        {
            self.vb_bind_emits += 1;
        }
    }

    #[cold]
    #[inline(never)]
    fn emit_bind_vertex_buffers_with_strides_raw(
        &mut self,
        first_binding: u32,
        buffers: &[vk::Buffer],
        offsets: &[u64],
        strides: &[u64],
    ) {
        for idx in 0..buffers.len() {
            let slot = (first_binding as usize).saturating_add(idx);
            if slot < MAX_TRACKED_VB_SLOTS {
                self.bound_vbs[slot] = None;
                self.bound_vb_stride_mask &= !(1u32 << slot);
            }
        }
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
        #[cfg(test)]
        {
            self.vb_bind_emits += 1;
        }
    }

    #[inline]
    pub fn bind_index_buffer(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        index_type: vk::IndexType,
    ) {
        let key = (buffer, offset, index_type);
        if self.bound_ib == Some(key) {
            return;
        }
        self.emit_bind_index_buffer(key);
    }

    #[cold]
    #[inline(never)]
    fn emit_bind_index_buffer(&mut self, key: (vk::Buffer, u64, vk::IndexType)) {
        self.bound_ib = Some(key);
        unsafe {
            self.ring
                .dev
                .device
                .cmd_bind_index_buffer(self.cmd, key.0, key.1, key.2);
        }
        #[cfg(test)]
        {
            self.ib_bind_emits += 1;
        }
    }

    #[inline]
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

    #[inline]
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

    #[inline]
    pub fn draw_mesh_tasks(&mut self, group_x: u32, group_y: u32, group_z: u32) -> Result<()> {
        let Some(ext_mesh) = self.ring.dev.ext_mesh_shader.as_ref() else {
            bail!("Device does not support VK_EXT_mesh_shader");
        };
        unsafe {
            ext_mesh.cmd_draw_mesh_tasks(self.cmd, group_x, group_y, group_z);
        }
        Ok(())
    }

    #[inline]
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

    #[inline]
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

    #[inline]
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

    #[inline]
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

    #[inline]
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

    #[inline]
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

    /// Whether [`CommandRecorder::checkpoint`] leaves a mark (the device has
    /// `VK_NV_device_diagnostic_checkpoints`).
    pub fn has_checkpoints(&self) -> bool {
        self.ring.dev.ext_checkpoints.is_some()
    }

    /// Leaves `marker` at this place of the list: once the device is lost,
    /// `VulkanDevice::checkpoints_reached` says the last marks the card got to. Nothing
    /// without the extension.
    pub fn checkpoint(&mut self, marker: u64) {
        if let Some(ext) = self.ring.dev.ext_checkpoints.as_ref() {
            // SAFETY: a list being recorded; the marker is a number, never read as a pointer.
            unsafe { ext.cmd_set_checkpoint(self.cmd, marker as usize as *const std::ffi::c_void) };
        }
    }

    #[inline]
    pub fn dispatch(&mut self, group_x: u32, group_y: u32, group_z: u32) {
        unsafe {
            self.ring
                .dev
                .device
                .cmd_dispatch(self.cmd, group_x, group_y, group_z);
        }
    }

    #[inline]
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

    #[inline]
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

    #[inline]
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
    #[inline]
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
        let waits = [TimelineWait::all_commands(wait_sem, wait_val)];
        self.submit_inner_multi(None, &waits, None, None)
    }

    /// Finishes recording and submits asynchronously with optional binary wait/signal
    /// semaphores (e.g. swapchain `image_available` and `render_finished`).
    pub fn submit_with_semaphores(
        mut self,
        wait_sem: Option<(vk::Semaphore, vk::PipelineStageFlags2)>,
        signal_sem: Option<(vk::Semaphore, vk::PipelineStageFlags2)>,
    ) -> Result<u64> {
        self.submit_inner_multi(wait_sem, &[], signal_sem, None)
    }

    /// Finishes recording and submits asynchronously on Graphics (`Fam 0`) while waiting
    /// in hardware (ZERO CPU stalls) on arbitrary cross-queue `timeline_waits` (such as
    /// `AsyncTransferRing` `Fam 1` and `AsyncComputeRing` `Fam 2` timeline values) plus
    /// optional binary WSI semaphores (`image_available` / `render_finished`).
    pub fn submit_with_waits(
        mut self,
        timeline_waits: &[TimelineWait],
        wait_sem: Option<(vk::Semaphore, vk::PipelineStageFlags2)>,
        signal_sem: Option<(vk::Semaphore, vk::PipelineStageFlags2)>,
    ) -> Result<u64> {
        self.submit_inner_multi(wait_sem, timeline_waits, signal_sem, None)
    }

    /// Variant of [`Self::submit_with_waits`] that additionally attaches
    /// `VkLatencySubmissionPresentIdNV` (`VK_NV_low_latency2`) when `latency_present_id`
    /// is `Some(id)` (`id > 0`) and the device supports `VK_NV_low_latency2`.
    pub fn submit_with_waits_and_present_id(
        mut self,
        timeline_waits: &[TimelineWait],
        wait_sem: Option<(vk::Semaphore, vk::PipelineStageFlags2)>,
        signal_sem: Option<(vk::Semaphore, vk::PipelineStageFlags2)>,
        latency_present_id: Option<u64>,
    ) -> Result<u64> {
        self.submit_inner_multi(wait_sem, timeline_waits, signal_sem, latency_present_id)
    }

    fn submit_inner_multi(
        &mut self,
        wait_sem: Option<(vk::Semaphore, vk::PipelineStageFlags2)>,
        timeline_waits: &[TimelineWait],
        signal_sem: Option<(vk::Semaphore, vk::PipelineStageFlags2)>,
        latency_present_id: Option<u64>,
    ) -> Result<u64> {
        if self.in_render_pass {
            self.end_rendering();
        }
        let d = &self.ring.dev.device;
        let signal_val = self.ring.fence.reserve_signal();
        unsafe {
            d.end_command_buffer(self.cmd)
                .context("vkEndCommandBuffer failed")?;
        }

        let mut waits = Vec::with_capacity(timeline_waits.len() + usize::from(wait_sem.is_some()));
        if let Some((sem, stage)) = wait_sem {
            waits.push(
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(sem)
                    .stage_mask(stage),
            );
        }
        for tw in timeline_waits {
            if tw.value > 0 && tw.semaphore != vk::Semaphore::null() {
                waits.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(tw.semaphore)
                        .value(tw.value)
                        .stage_mask(tw.stage_mask),
                );
            }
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
        let mut latency_pid = latency_present_id
            .filter(|&id| id > 0 && self.ring.dev.caps.has_low_latency2)
            .map(|id| vk::LatencySubmissionPresentIdNV::default().present_id(id));
        let mut submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&waits)
            .command_buffer_infos(std::slice::from_ref(&cmd_info))
            .signal_semaphore_infos(&signals[..sig_count]);
        if let Some(ref mut pid_info) = latency_pid {
            submit = submit.push_next(pid_info);
        }
        self.ring
            .dev
            .submit_graphics_queue2(std::slice::from_ref(&submit), vk::Fence::null())?;

        self.ring.slots[self.slot_idx].last_timeline_value = signal_val;
        self.submitted = true;
        Ok(signal_val)
    }

    /// Finishes recording, submits, and waits synchronously on the host for completion.
    pub fn submit_and_wait(mut self) -> Result<u64> {
        let val = self.submit_inner_multi(None, &[], None, None)?;
        self.ring.fence.wait_host(val, u64::MAX)?;
        Ok(val)
    }

    /// Finishes recording, submits, and waits up to `timeout_ns` nanoseconds for completion.
    pub fn submit_and_wait_timeout(mut self, timeout_ns: u64) -> Result<u64> {
        let val = self.submit_inner_multi(None, &[], None, None)?;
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
        let waits = [TimelineWait::all_commands(wait_sem, wait_val)];
        let val = self.submit_inner_multi(None, &waits, None, None)?;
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

/// Dedicated Async DMA Transfer command ring targeting `Fam 1` (dedicated `TRANSFER`-only
/// copy engine), cleanly falling back to the Graphics queue (`Fam 0`) on single-queue GPUs.
///
/// Synchronizes with Graphics (`Fam 0`) and Async Compute (`Fam 2`) purely in GPU hardware
/// via `VK_KHR_timeline_semaphore` + `vkQueueSubmit2` with ZERO CPU stalls.
pub struct AsyncTransferRing {
    dev: Arc<VulkanDevice>,
    queue_family: u32,
    dedicated: bool,
    pool: vk::CommandPool,
    slots: Vec<CommandSlot>,
    cursor: usize,
    fence: TimelineFence,
}

impl AsyncTransferRing {
    /// Creates a 4-slot async DMA transfer ring on the dedicated DMA queue family (`Fam 1`)
    /// when available, or falls back cleanly to `graphics_queue_family`.
    pub fn new(dev: Arc<VulkanDevice>) -> Result<Self> {
        Self::with_slots(dev, 4)
    }

    /// Creates an N-slot async DMA transfer ring.
    pub fn with_slots(dev: Arc<VulkanDevice>, slot_count: usize) -> Result<Self> {
        let count = slot_count.max(1);
        let dedicated = dev.transfer_queue.is_some() && dev.transfer_queue_family.is_some();
        let queue_family = dev
            .transfer_queue_family
            .unwrap_or(dev.graphics_queue_family);
        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(queue_family);
        let pool = unsafe {
            dev.device
                .create_command_pool(&pool_info, None)
                .context("vkCreateCommandPool(AsyncTransferRing) failed")?
        };
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(count as u32);
        let cmds = match unsafe { dev.device.allocate_command_buffers(&alloc_info) } {
            Ok(c) => c,
            Err(e) => {
                unsafe { dev.device.destroy_command_pool(pool, None) };
                return Err(e).context("vkAllocateCommandBuffers(AsyncTransferRing) failed");
            }
        };
        let fence = match TimelineFence::new(dev.clone(), 0) {
            Ok(f) => f,
            Err(e) => {
                unsafe { dev.device.destroy_command_pool(pool, None) };
                return Err(e);
            }
        };
        let slots = cmds
            .into_iter()
            .map(|cmd| CommandSlot {
                cmd,
                last_timeline_value: 0,
            })
            .collect();
        Ok(Self {
            dev,
            queue_family,
            dedicated,
            pool,
            slots,
            cursor: 0,
            fence,
        })
    }

    /// Returns `true` when backed by a dedicated DMA queue (`Fam 1`), `false` on Graphics fallback.
    pub fn is_dedicated(&self) -> bool {
        self.dedicated
    }

    /// Queue family index owning this ring's command pool.
    pub fn queue_family(&self) -> u32 {
        self.queue_family
    }

    /// Number of command buffer slots in this ring.
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Raw `VK_KHR_timeline_semaphore` handle signaled monotonically by every DMA submission.
    pub fn timeline_semaphore(&self) -> vk::Semaphore {
        self.fence.semaphore
    }

    /// Latest GPU-completed timeline value on this DMA ring without blocking.
    pub fn completed_value(&self) -> Result<u64> {
        self.fence.current_value()
    }

    /// Blocks the host until `timeline_value` finishes on the DMA engine.
    pub fn wait_host(&self, timeline_value: u64, timeout_ns: u64) -> Result<()> {
        if timeline_value == 0 {
            return Ok(());
        }
        self.fence.wait_host(timeline_value, timeout_ns)
    }

    /// Waits on the host for all in-flight DMA submissions recorded on this ring.
    pub fn wait_idle(&self) -> Result<()> {
        let max_val = self
            .slots
            .iter()
            .map(|s| s.last_timeline_value)
            .max()
            .unwrap_or(0);
        self.wait_host(max_val, u64::MAX)
    }

    /// Builds a [`TimelineWait`] targeting `timeline_value` on this DMA ring for fusing into
    /// `CommandRecorder::submit_with_waits` or `AsyncComputeRing::submit_compute_2`.
    pub fn timeline_wait(
        &self,
        timeline_value: u64,
        dst_stage: vk::PipelineStageFlags2,
    ) -> TimelineWait {
        TimelineWait::new(self.fence.semaphore, timeline_value, dst_stage)
    }

    /// Records transfer commands into the next ring slot and submits via `vkQueueSubmit2`
    /// on the dedicated DMA queue (`Fam 1`, or Graphics fallback), optionally waiting on
    /// `waits` in hardware and returning the signaled timeline semaphore value.
    pub fn submit_transfer_2<F>(&mut self, waits: &[TimelineWait], record: F) -> Result<u64>
    where
        F: FnOnce(&ash::Device, vk::CommandBuffer),
    {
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
                .context("vkResetCommandBuffer(AsyncTransferRing) failed")?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            d.begin_command_buffer(cmd, &begin)
                .context("vkBeginCommandBuffer(AsyncTransferRing) failed")?;
            record(d, cmd);
            d.end_command_buffer(cmd)
                .context("vkEndCommandBuffer(AsyncTransferRing) failed")?;
        }

        let signal_val = self.fence.reserve_signal();
        let vk_waits: Vec<vk::SemaphoreSubmitInfo<'_>> = waits
            .iter()
            .filter(|w| w.value > 0 && w.semaphore != vk::Semaphore::null())
            .map(|w| {
                // Clamp wait stage to transfer-valid stages on dedicated transfer-only queues.
                let stage = if self.dedicated {
                    let masked = w.stage_mask
                        & (vk::PipelineStageFlags2::TOP_OF_PIPE
                            | vk::PipelineStageFlags2::TRANSFER
                            | vk::PipelineStageFlags2::COPY
                            | vk::PipelineStageFlags2::ALL_TRANSFER
                            | vk::PipelineStageFlags2::ALL_COMMANDS
                            | vk::PipelineStageFlags2::BOTTOM_OF_PIPE);
                    if masked.is_empty() {
                        vk::PipelineStageFlags2::ALL_TRANSFER
                    } else {
                        masked
                    }
                } else {
                    w.stage_mask
                };
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(w.semaphore)
                    .value(w.value)
                    .stage_mask(stage)
            })
            .collect();
        let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
        let sig_stage = if self.dedicated {
            vk::PipelineStageFlags2::ALL_TRANSFER
        } else {
            vk::PipelineStageFlags2::ALL_COMMANDS
        };
        let sig_info = vk::SemaphoreSubmitInfo::default()
            .semaphore(self.fence.semaphore)
            .value(signal_val)
            .stage_mask(sig_stage);
        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&vk_waits)
            .command_buffer_infos(std::slice::from_ref(&cmd_info))
            .signal_semaphore_infos(std::slice::from_ref(&sig_info));

        self.dev
            .submit_transfer_queue2(std::slice::from_ref(&submit), vk::Fence::null())?;
        self.slots[slot_idx].last_timeline_value = signal_val;
        Ok(signal_val)
    }

    /// Inserts a hardware-only timeline wait on the Graphics queue (`Fam 0`) for
    /// `timeline_value` via a zero-command-buffer `vkQueueSubmit2` (ZERO CPU stalls!).
    ///
    /// For zero extra queue submissions, callers can alternatively pass
    /// [`Self::timeline_wait`] directly into [`CommandRecorder::submit_with_waits`].
    pub fn wait_for_transfer_on_graphics(
        &self,
        timeline_value: u64,
        dst_stage: vk::PipelineStageFlags2,
    ) -> Result<()> {
        if timeline_value == 0 {
            return Ok(());
        }
        let wait_info = vk::SemaphoreSubmitInfo::default()
            .semaphore(self.fence.semaphore)
            .value(timeline_value)
            .stage_mask(dst_stage);
        let submit =
            vk::SubmitInfo2::default().wait_semaphore_infos(std::slice::from_ref(&wait_info));
        self.dev
            .submit_graphics_queue2(std::slice::from_ref(&submit), vk::Fence::null())
    }

    /// Submits an async buffer-to-buffer copy on the DMA engine and returns its timeline value.
    pub fn copy_buffer_async(
        &mut self,
        src: vk::Buffer,
        src_offset: u64,
        dst: vk::Buffer,
        dst_offset: u64,
        size: u64,
        waits: &[TimelineWait],
    ) -> Result<u64> {
        let region = vk::BufferCopy {
            src_offset,
            dst_offset,
            size,
        };
        self.copy_buffer_regions_async(src, dst, &[region], waits)
    }

    /// Submits an async multi-region buffer copy on the DMA engine and returns its timeline value.
    pub fn copy_buffer_regions_async(
        &mut self,
        src: vk::Buffer,
        dst: vk::Buffer,
        regions: &[vk::BufferCopy],
        waits: &[TimelineWait],
    ) -> Result<u64> {
        self.submit_transfer_2(waits, |d, cmd| {
            if !regions.is_empty() {
                unsafe {
                    d.cmd_copy_buffer(cmd, src, dst, regions);
                }
            }
        })
    }

    /// Submits an async buffer-to-image upload on the DMA engine (`Fam 1`) using
    /// transfer-queue-legal Synchronization2 barriers and returns its timeline value.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_buffer_to_image_async(
        &mut self,
        src: vk::Buffer,
        dst: vk::Image,
        subresource: vk::ImageSubresourceRange,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        regions: &[vk::BufferImageCopy],
        waits: &[TimelineWait],
    ) -> Result<u64> {
        self.submit_transfer_2(waits, |d, cmd| unsafe {
            if old_layout != vk::ImageLayout::TRANSFER_DST_OPTIMAL {
                let to_dst = vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(old_layout)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .image(dst)
                    .subresource_range(subresource);
                let dep = vk::DependencyInfo::default()
                    .image_memory_barriers(std::slice::from_ref(&to_dst));
                d.cmd_pipeline_barrier2(cmd, &dep);
            }
            if !regions.is_empty() {
                d.cmd_copy_buffer_to_image(
                    cmd,
                    src,
                    dst,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    regions,
                );
            }
            if new_layout != vk::ImageLayout::TRANSFER_DST_OPTIMAL {
                // On dedicated TRANSFER-only queues, dst_stage=NONE / dst_access=NONE is
                // always spec-legal; the cross-queue timeline semaphore provides execution +
                // memory ordering to the receiving Graphics/Compute queue.
                let to_final = vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::NONE)
                    .dst_access_mask(vk::AccessFlags2::NONE)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(new_layout)
                    .image(dst)
                    .subresource_range(subresource);
                let dep = vk::DependencyInfo::default()
                    .image_memory_barriers(std::slice::from_ref(&to_final));
                d.cmd_pipeline_barrier2(cmd, &dep);
            }
        })
    }
}

impl Drop for AsyncTransferRing {
    fn drop(&mut self) {
        let _ = self.wait_idle();
        unsafe {
            self.dev.device.destroy_command_pool(self.pool, None);
        }
    }
}

/// Dedicated Async Compute command ring targeting `Fam 2` (`COMPUTE | TRANSFER`, no `GRAPHICS`),
/// cleanly falling back to the Graphics queue (`Fam 0`) on single-queue GPUs.
///
/// Overlaps compute workloads (e.g. RT BVH builds, culling, post-FX, frame-gen) concurrently
/// with Graphics rasterization (`Fam 0`) and DMA copies (`Fam 1`) using `vkQueueSubmit2` +
/// `VK_KHR_timeline_semaphore`.
pub struct AsyncComputeRing {
    dev: Arc<VulkanDevice>,
    queue_family: u32,
    dedicated: bool,
    pool: vk::CommandPool,
    slots: Vec<CommandSlot>,
    cursor: usize,
    fence: TimelineFence,
}

impl AsyncComputeRing {
    /// Creates a 4-slot async compute ring on the dedicated compute queue family (`Fam 2`)
    /// when available, or falls back cleanly to `graphics_queue_family`.
    pub fn new(dev: Arc<VulkanDevice>) -> Result<Self> {
        Self::with_slots(dev, 4)
    }

    /// Creates an N-slot async compute ring.
    pub fn with_slots(dev: Arc<VulkanDevice>, slot_count: usize) -> Result<Self> {
        let count = slot_count.max(1);
        let dedicated =
            dev.async_compute_queue.is_some() && dev.async_compute_queue_family.is_some();
        let queue_family = dev
            .async_compute_queue_family
            .unwrap_or(dev.graphics_queue_family);
        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(queue_family);
        let pool = unsafe {
            dev.device
                .create_command_pool(&pool_info, None)
                .context("vkCreateCommandPool(AsyncComputeRing) failed")?
        };
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(count as u32);
        let cmds = match unsafe { dev.device.allocate_command_buffers(&alloc_info) } {
            Ok(c) => c,
            Err(e) => {
                unsafe { dev.device.destroy_command_pool(pool, None) };
                return Err(e).context("vkAllocateCommandBuffers(AsyncComputeRing) failed");
            }
        };
        let fence = match TimelineFence::new(dev.clone(), 0) {
            Ok(f) => f,
            Err(e) => {
                unsafe { dev.device.destroy_command_pool(pool, None) };
                return Err(e);
            }
        };
        let slots = cmds
            .into_iter()
            .map(|cmd| CommandSlot {
                cmd,
                last_timeline_value: 0,
            })
            .collect();
        Ok(Self {
            dev,
            queue_family,
            dedicated,
            pool,
            slots,
            cursor: 0,
            fence,
        })
    }

    /// Returns `true` when backed by a dedicated Async Compute queue (`Fam 2`),
    /// `false` on Graphics queue fallback.
    pub fn is_dedicated(&self) -> bool {
        self.dedicated
    }

    /// Queue family index owning this ring's command pool.
    pub fn queue_family(&self) -> u32 {
        self.queue_family
    }

    /// Number of command buffer slots in this ring.
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Raw `VK_KHR_timeline_semaphore` handle signaled monotonically by every compute submission.
    pub fn timeline_semaphore(&self) -> vk::Semaphore {
        self.fence.semaphore
    }

    /// Latest GPU-completed timeline value on this async compute ring without blocking.
    pub fn completed_value(&self) -> Result<u64> {
        self.fence.current_value()
    }

    /// Blocks the host until `timeline_value` completes on the async compute queue.
    pub fn wait_host(&self, timeline_value: u64, timeout_ns: u64) -> Result<()> {
        if timeline_value == 0 {
            return Ok(());
        }
        self.fence.wait_host(timeline_value, timeout_ns)
    }

    /// Waits on the host for all in-flight compute submissions recorded on this ring.
    pub fn wait_idle(&self) -> Result<()> {
        let max_val = self
            .slots
            .iter()
            .map(|s| s.last_timeline_value)
            .max()
            .unwrap_or(0);
        self.wait_host(max_val, u64::MAX)
    }

    /// Builds a [`TimelineWait`] targeting `timeline_value` on this async compute ring for
    /// fusing into `CommandRecorder::submit_with_waits` or `AsyncTransferRing::submit_transfer_2`.
    pub fn timeline_wait(
        &self,
        timeline_value: u64,
        dst_stage: vk::PipelineStageFlags2,
    ) -> TimelineWait {
        TimelineWait::new(self.fence.semaphore, timeline_value, dst_stage)
    }

    /// Records compute commands into the next ring slot and submits via `vkQueueSubmit2`
    /// on the dedicated Async Compute queue (`Fam 2`, or Graphics fallback), waiting in
    /// hardware on optional Graphics/Transfer timeline semaphores (`waits`) and returning
    /// the newly signaled timeline value.
    pub fn submit_compute_2<F>(&mut self, waits: &[TimelineWait], record: F) -> Result<u64>
    where
        F: FnOnce(&ash::Device, vk::CommandBuffer),
    {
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
                .context("vkResetCommandBuffer(AsyncComputeRing) failed")?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            d.begin_command_buffer(cmd, &begin)
                .context("vkBeginCommandBuffer(AsyncComputeRing) failed")?;
            record(d, cmd);
            d.end_command_buffer(cmd)
                .context("vkEndCommandBuffer(AsyncComputeRing) failed")?;
        }

        let signal_val = self.fence.reserve_signal();
        let vk_waits: Vec<vk::SemaphoreSubmitInfo<'_>> = waits
            .iter()
            .filter(|w| w.value > 0 && w.semaphore != vk::Semaphore::null())
            .map(|w| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(w.semaphore)
                    .value(w.value)
                    .stage_mask(w.stage_mask)
            })
            .collect();
        let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
        let sig_stage = if self.dedicated {
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_TRANSFER
        } else {
            vk::PipelineStageFlags2::ALL_COMMANDS
        };
        let sig_info = vk::SemaphoreSubmitInfo::default()
            .semaphore(self.fence.semaphore)
            .value(signal_val)
            .stage_mask(sig_stage);
        let submit = vk::SubmitInfo2::default()
            .wait_semaphore_infos(&vk_waits)
            .command_buffer_infos(std::slice::from_ref(&cmd_info))
            .signal_semaphore_infos(std::slice::from_ref(&sig_info));

        self.dev
            .submit_async_compute_queue2(std::slice::from_ref(&submit), vk::Fence::null())?;
        self.slots[slot_idx].last_timeline_value = signal_val;
        Ok(signal_val)
    }

    /// Convenience helper dispatching a single compute pipeline asynchronously on `Fam 2`
    /// with optional cross-queue timeline waits.
    pub fn dispatch_compute_async(
        &mut self,
        pipeline: vk::Pipeline,
        layout: vk::PipelineLayout,
        push_constants: &[u8],
        groups: [u32; 3],
        waits: &[TimelineWait],
    ) -> Result<u64> {
        self.submit_compute_2(waits, |d, cmd| unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            if !push_constants.is_empty() {
                d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, push_constants);
            }
            d.cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
        })
    }
}

impl Drop for AsyncComputeRing {
    fn drop(&mut self) {
        let _ = self.wait_idle();
        unsafe {
            self.dev.device.destroy_command_pool(self.pool, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiqueue_dma_async_compute_and_graphics_timeline_chain_on_live_gpu() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let mut dma = AsyncTransferRing::new(dev.clone()).expect("create AsyncTransferRing");
        let mut async_compute =
            AsyncComputeRing::new(dev.clone()).expect("create AsyncComputeRing");
        let mut gfx = CommandRing::with_slots(dev.clone(), 2).expect("create CommandRing");

        assert_eq!(dma.is_dedicated(), dev.transfer_queue.is_some());
        assert_eq!(async_compute.is_dedicated(), dev.async_compute_queue.is_some());

        // Allocate 3 host-visible coherent buffers (src -> mid -> dst) so we can verify
        // a 3-engine hardware pipeline:
        //   Fam 1 (DMA): src -> mid
        //   Fam 2 (Async Compute): waits on DMA timeline, copies mid -> tmp
        //   Fam 0 (Graphics): waits on DMA + Async Compute timelines via submit_with_waits, copies tmp -> dst
        let size = 4096u64;
        let create_buf = || -> (vk::Buffer, vk::DeviceMemory, *mut u8) {
            let info = vk::BufferCreateInfo::default()
                .size(size)
                .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buf = unsafe { dev.device.create_buffer(&info, None).unwrap() };
            let req = unsafe { dev.device.get_buffer_memory_requirements(buf) };
            let mem_type = dev
                .find_host_visible_coherent_memory_type(req.memory_type_bits)
                .unwrap();
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            let mem = unsafe { dev.device.allocate_memory(&alloc, None).unwrap() };
            unsafe { dev.device.bind_buffer_memory(buf, mem, 0).unwrap() };
            let ptr = unsafe {
                dev.device
                    .map_memory(mem, 0, size, vk::MemoryMapFlags::empty())
                    .unwrap() as *mut u8
            };
            (buf, mem, ptr)
        };

        let (src_buf, src_mem, src_ptr) = create_buf();
        let (mid_buf, mid_mem, _mid_ptr) = create_buf();
        let (tmp_buf, tmp_mem, _tmp_ptr) = create_buf();
        let (dst_buf, dst_mem, dst_ptr) = create_buf();

        unsafe {
            for i in 0..(size as usize) {
                *src_ptr.add(i) = ((i * 37 + 13) & 0xFF) as u8;
                *dst_ptr.add(i) = 0;
            }
        }

        // Stage 1: DMA engine (Fam 1) copies src -> mid
        let dma_val = dma
            .copy_buffer_async(src_buf, 0, mid_buf, 0, size, &[])
            .expect("DMA copy_buffer_async");
        assert!(dma_val >= 1);

        // Stage 2: Async Compute engine (Fam 2) waits on DMA timeline in hardware, copies mid -> tmp
        let ac_val = async_compute
            .submit_compute_2(
                &[dma.timeline_wait(dma_val, vk::PipelineStageFlags2::COPY)],
                |d, cmd| unsafe {
                    let region = vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size,
                    };
                    d.cmd_copy_buffer(cmd, mid_buf, tmp_buf, &[region]);
                },
            )
            .expect("AsyncCompute submit_compute_2");
        assert!(ac_val >= 1);

        // Stage 3: Graphics engine (Fam 0) waits on BOTH DMA and Async Compute timelines via
        // submit_with_waits (zero CPU stalls!), copies tmp -> dst, and signals Graphics timeline.
        dma.wait_for_transfer_on_graphics(dma_val, vk::PipelineStageFlags2::TRANSFER)
            .expect("wait_for_transfer_on_graphics");

        let gfx_val = {
            let mut rec = gfx.begin().expect("gfx.begin");
            rec.copy_buffer(tmp_buf, 0, dst_buf, 0, size);
            rec.host_readback_barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            rec.submit_with_waits(
                &[
                    dma.timeline_wait(dma_val, vk::PipelineStageFlags2::TRANSFER),
                    async_compute.timeline_wait(ac_val, vk::PipelineStageFlags2::TRANSFER),
                ],
                None,
                None,
            )
            .expect("gfx submit_with_waits")
        };

        gfx.wait(gfx_val).expect("gfx wait");

        unsafe {
            for i in 0..(size as usize) {
                let expected = ((i * 37 + 13) & 0xFF) as u8;
                let got = *dst_ptr.add(i);
                assert_eq!(got, expected, "mismatch at byte {i}");
            }
            for (buf, mem) in [
                (src_buf, src_mem),
                (mid_buf, mid_mem),
                (tmp_buf, tmp_mem),
                (dst_buf, dst_mem),
            ] {
                dev.device.unmap_memory(mem);
                dev.device.destroy_buffer(buf, None);
                dev.device.free_memory(mem, None);
            }
        }
    }

    #[test]
    fn command_recorder_vb_ib_dedup_and_zero_alloc_rendering() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let mut ring = CommandRing::with_slots(dev.clone(), 2).expect("CommandRing");

        let make_buf = || -> (vk::Buffer, vk::DeviceMemory) {
            let info = vk::BufferCreateInfo::default()
                .size(4096)
                .usage(vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buf = unsafe { dev.device.create_buffer(&info, None).unwrap() };
            let req = unsafe { dev.device.get_buffer_memory_requirements(buf) };
            let mem_type = dev
                .find_host_visible_coherent_memory_type(req.memory_type_bits)
                .unwrap();
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            let mem = unsafe { dev.device.allocate_memory(&alloc, None).unwrap() };
            unsafe { dev.device.bind_buffer_memory(buf, mem, 0).unwrap() };
            (buf, mem)
        };
        let (b1, m1) = make_buf();
        let (b2, m2) = make_buf();

        let rt0 = VulkanTexture::new_2d(
            dev.clone(),
            32,
            32,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        )
        .expect("rt0");
        let rt1 = VulkanTexture::new_2d(
            dev.clone(),
            32,
            32,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        )
        .expect("rt1");

        let sub = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 32,
                height: 32,
            },
        };

        {
            let mut rec = ring.begin().expect("begin 1");
            for img in [rt0.image, rt1.image] {
                rec.image_barrier(
                    img,
                    sub,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                );
            }
            // Stack-backed multi-MRT begin_rendering (<= 8 attachments -> 0 heap alloc).
            rec.begin_rendering(
                area,
                &[
                    ColorAttachment::clear(rt0.view, [0.1, 0.2, 0.3, 1.0]),
                    ColorAttachment::clear(rt1.view, [0.4, 0.5, 0.6, 1.0]),
                ],
                None,
            );

            // VB dedup with strides.
            rec.bind_vertex_buffers_with_strides(0, &[b1], &[0], &[32]);
            rec.bind_vertex_buffers_with_strides(0, &[b1], &[0], &[32]);
            assert_eq!(rec.vb_bind_emits, 1, "identical VB+stride must dedup");

            rec.bind_vertex_buffers_with_strides(0, &[b1], &[0], &[64]);
            rec.bind_vertex_buffers_with_strides(0, &[b1], &[0], &[64]);
            assert_eq!(rec.vb_bind_emits, 2, "stride change must re-emit once");

            rec.bind_vertex_buffers_with_strides(0, &[b1, b2], &[0, 16], &[64, 16]);
            rec.bind_vertex_buffers_with_strides(0, &[b1, b2], &[0, 16], &[64, 16]);
            assert_eq!(rec.vb_bind_emits, 3, "multi-slot VB+stride must dedup");

            // IB dedup.
            rec.bind_index_buffer(b1, 0, vk::IndexType::UINT16);
            rec.bind_index_buffer(b1, 0, vk::IndexType::UINT16);
            assert_eq!(rec.ib_bind_emits, 1, "identical IB must dedup");

            rec.bind_index_buffer(b1, 0, vk::IndexType::UINT32);
            rec.bind_index_buffer(b1, 0, vk::IndexType::UINT32);
            assert_eq!(rec.ib_bind_emits, 2, "index_type change must re-emit once");

            // Dynamic state dedup within a pass.
            let vp = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: 32.0,
                height: 32.0,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            rec.set_viewport(vp);
            rec.set_viewport(vp);
            rec.set_scissor(area);
            rec.set_scissor(area);
            rec.set_blend_constants([0.25, 0.5, 0.75, 1.0]);
            rec.set_blend_constants([0.25, 0.5, 0.75, 1.0]);
            rec.set_stencil_reference(7);
            rec.set_stencil_reference(7);
            rec.set_depth_bounds(0.1, 0.9);
            rec.set_depth_bounds(0.1, 0.9);
            rec.set_primitive_topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            rec.set_primitive_topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            assert_eq!(rec.dyn_state_emits, 6, "identical dynamic state must dedup");

            // Dynamic state persists across end_rendering() -> begin_rendering() per Vulkan 1.3 spec.
            rec.end_rendering();
            rec.begin_rendering(
                area,
                &[
                    ColorAttachment::load(rt0.view),
                    ColorAttachment::load(rt1.view),
                ],
                None,
            );
            rec.set_viewport(vp);
            rec.set_scissor(area);
            rec.set_blend_constants([0.25, 0.5, 0.75, 1.0]);
            rec.set_stencil_reference(7);
            rec.set_depth_bounds(0.1, 0.9);
            rec.set_primitive_topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            assert_eq!(
                rec.dyn_state_emits, 6,
                "dynamic state must persist across end_rendering()/begin_rendering()"
            );

            // invalidate_external_bindings must reset VB, IB, and all dynamic state caches.
            rec.invalidate_external_bindings();
            rec.bind_vertex_buffers_with_strides(0, &[b1], &[0], &[64]);
            rec.bind_index_buffer(b1, 0, vk::IndexType::UINT32);
            rec.set_viewport(vp);
            rec.set_scissor(area);
            rec.set_blend_constants([0.25, 0.5, 0.75, 1.0]);
            rec.set_stencil_reference(7);
            rec.set_depth_bounds(0.1, 0.9);
            rec.set_primitive_topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            assert_eq!(rec.vb_bind_emits, 4);
            assert_eq!(rec.ib_bind_emits, 3);
            assert_eq!(rec.dyn_state_emits, 12);

            rec.end_rendering();
            rec.submit_and_wait().expect("submit 1");
        }

        // Fresh CommandRing::begin() must also start with clean VB/IB/dynamic-state dedup state.
        {
            let mut rec = ring.begin().expect("begin 2");
            rec.bind_vertex_buffers_with_strides(0, &[b1], &[0], &[64]);
            rec.bind_index_buffer(b1, 0, vk::IndexType::UINT32);
            rec.set_stencil_reference(7);
            assert_eq!(rec.vb_bind_emits, 1);
            assert_eq!(rec.ib_bind_emits, 1);
            assert_eq!(rec.dyn_state_emits, 1);
            rec.submit_and_wait().expect("submit 2");
        }

        drop(rt1);
        drop(rt0);
        unsafe {
            dev.device.destroy_buffer(b1, None);
            dev.device.free_memory(m1, None);
            dev.device.destroy_buffer(b2, None);
            dev.device.free_memory(m2, None);
        }
    }

    #[test]
    fn descriptor_layout_invalidation_and_indirect_clamper_isolation() {
        use crate::indirect_clamp::{IndirectClamper, IndirectKind};
        use crate::pipeline::tests::{MINIMAL_FRAG_SPV, MINIMAL_VERT_SPV, minimal_compute_spirv};
        use crate::pipeline::{
            ComputePipelineCreate, GeometryStage, GraphicsPipelineCreate, GraphicsPipelineState,
            StaticSamplerDesc,
        };

        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        if !dev.caps.has_descriptor_buffer {
            return;
        }
        let res_heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::MUTABLE_EXT, 64)
            .expect("res_heap");
        let samp_heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::SAMPLER, 16)
            .expect("samp_heap");
        let cs_spv = minimal_compute_spirv();
        let samplers = [StaticSamplerDesc::default()];

        let cs_pso = VulkanPipeline::new_compute(
            dev.clone(),
            None,
            res_heap.set_layout,
            samp_heap.set_layout,
            &ComputePipelineCreate {
                spirv: &cs_spv,
                entry_point: "main",
                push_constant_bytes: 16,
                static_samplers: &samplers,
            },
        )
        .expect("cs_pso");
        let gfx_state = GraphicsPipelineState {
            color_formats: vec![vk::Format::R8G8B8A8_UNORM],
            ..Default::default()
        };
        let gfx_pso = VulkanPipeline::new_graphics(
            dev.clone(),
            None,
            res_heap.set_layout,
            samp_heap.set_layout,
            &GraphicsPipelineCreate {
                geometry: GeometryStage::Vertex {
                    spirv: MINIMAL_VERT_SPV,
                    entry_point: "main",
                },
                pixel: Some((MINIMAL_FRAG_SPV, "main")),
                push_constant_bytes: 16,
                static_samplers: &samplers,
                state: &gfx_state,
            },
        )
        .expect("gfx_pso");

        // Allocate a tiny BDA buffer for IndirectClamper::record_clamp.
        let bda_buf_info = vk::BufferCreateInfo::default()
            .size(256)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let bda_buf = unsafe { dev.device.create_buffer(&bda_buf_info, None).unwrap() };
        let req = unsafe { dev.device.get_buffer_memory_requirements(bda_buf) };
        let mem_type = dev
            .find_host_visible_coherent_memory_type(req.memory_type_bits)
            .unwrap();
        let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type)
            .push_next(&mut alloc_flags);
        let bda_mem = unsafe { dev.device.allocate_memory(&alloc, None).unwrap() };
        unsafe { dev.device.bind_buffer_memory(bda_buf, bda_mem, 0).unwrap() };
        let ptr = unsafe {
            dev.device
                .map_memory(bda_mem, 0, 256, vk::MemoryMapFlags::empty())
                .unwrap() as *mut u8
        };
        unsafe { std::ptr::write_bytes(ptr, 0, 256) };
        let base_bda = unsafe {
            dev.device
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(bda_buf))
        };

        let clamper = IndirectClamper::new(dev.clone()).expect("IndirectClamper");
        let mut ring = CommandRing::new(dev.clone()).expect("ring");
        {
            let mut rec = ring.begin().expect("begin");
            rec.bind_descriptor_buffers(&res_heap, &samp_heap)
                .expect("prebind buffers");

            // Bind Compute Sets 0&1 + Set 2.
            rec.bind_compute_pipeline(&cs_pso);
            rec.bind_pipeline_descriptors(&cs_pso, &res_heap, &samp_heap)
                .expect("cs bind 1");
            rec.dispatch(1, 1, 1);
            assert_eq!(rec.desc_offset_emits, 1);
            assert_eq!(rec.embedded_sampler_emits, 1);

            // Bind Graphics Sets 0&1 + Set 2.
            rec.bind_graphics_pipeline(&gfx_pso);
            rec.bind_pipeline_descriptors(&gfx_pso, &res_heap, &samp_heap)
                .expect("gfx bind 1");
            assert_eq!(rec.desc_offset_emits, 2);
            assert_eq!(rec.embedded_sampler_emits, 2);

            // Direct invalidate_compute_descriptor_layout() must force rebind of Compute
            // Sets 0&1 + Set 2 while keeping Graphics cached.
            rec.invalidate_compute_descriptor_layout();
            rec.bind_graphics_pipeline(&gfx_pso);
            rec.bind_pipeline_descriptors(&gfx_pso, &res_heap, &samp_heap)
                .expect("gfx bind after cmp invalidate");
            assert_eq!(rec.desc_offset_emits, 2, "Graphics Sets 0&1 must survive cmp invalidate");
            assert_eq!(rec.embedded_sampler_emits, 2, "Graphics Set 2 must survive cmp invalidate");

            rec.bind_compute_pipeline(&cs_pso);
            rec.bind_pipeline_descriptors(&cs_pso, &res_heap, &samp_heap)
                .expect("cs bind after cmp invalidate");
            rec.dispatch(1, 1, 1);
            assert_eq!(rec.desc_offset_emits, 3, "Compute Sets 0&1 must rebind");
            assert_eq!(rec.embedded_sampler_emits, 3, "Compute Set 2 must rebind");

            // IndirectClamper::record_clamp invalidates Compute descriptors (leaving Graphics intact).
            clamper.record_clamp(
                &mut rec,
                base_bda,
                base_bda + 64,
                0,
                IndirectKind::Dispatch,
                12,
                12,
                1,
            );
            let clamp_bar = IndirectClamper::barrier_after_clamp_memory_barrier();
            rec.pipeline_barriers(std::slice::from_ref(&clamp_bar), &[]);

            rec.bind_graphics_pipeline(&gfx_pso);
            rec.bind_pipeline_descriptors(&gfx_pso, &res_heap, &samp_heap)
                .expect("gfx bind after clamp");
            assert_eq!(rec.desc_offset_emits, 3, "Graphics Sets 0&1 must survive IndirectClamper");
            assert_eq!(rec.embedded_sampler_emits, 3, "Graphics Set 2 must survive IndirectClamper");

            rec.bind_compute_pipeline(&cs_pso);
            rec.bind_pipeline_descriptors(&cs_pso, &res_heap, &samp_heap)
                .expect("cs bind after clamp");
            rec.dispatch(1, 1, 1);
            assert_eq!(rec.desc_offset_emits, 4, "Compute Sets 0&1 must rebind after clamp");
            assert_eq!(rec.embedded_sampler_emits, 4, "Compute Set 2 must rebind after clamp");

            // invalidate_graphics_descriptor_layout() must force rebind of Graphics while keeping Compute.
            rec.invalidate_graphics_descriptor_layout();
            rec.bind_compute_pipeline(&cs_pso);
            rec.bind_pipeline_descriptors(&cs_pso, &res_heap, &samp_heap)
                .expect("cs bind after gfx invalidate");
            assert_eq!(rec.desc_offset_emits, 4, "Compute Sets 0&1 must survive gfx invalidate");
            assert_eq!(rec.embedded_sampler_emits, 4, "Compute Set 2 must survive gfx invalidate");

            rec.bind_graphics_pipeline(&gfx_pso);
            rec.bind_pipeline_descriptors(&gfx_pso, &res_heap, &samp_heap)
                .expect("gfx bind after gfx invalidate");
            assert_eq!(rec.desc_offset_emits, 5, "Graphics Sets 0&1 must rebind");
            assert_eq!(rec.embedded_sampler_emits, 5, "Graphics Set 2 must rebind");

            rec.submit_and_wait().expect("submit invalidation test");
        }

        drop(clamper);
        unsafe {
            dev.device.unmap_memory(bda_mem);
            dev.device.destroy_buffer(bda_buf, None);
            dev.device.free_memory(bda_mem, None);
        }
    }

    #[test]
    fn mesh_pipeline_preserves_dynamic_topology_and_vertex_stride_on_live_gpu() {
        use crate::pipeline::tests::{MINIMAL_FRAG_SPV, MINIMAL_MESH_SPV, MINIMAL_VERT_SPV};
        use crate::pipeline::{GeometryStage, GraphicsPipelineCreate, GraphicsPipelineState};

        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        if !dev.caps.has_descriptor_buffer || !dev.caps.has_mesh_shader {
            return;
        }
        let res_heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::MUTABLE_EXT, 64)
            .expect("res_heap");
        let samp_heap = DescriptorBufferHeap::new(dev.clone(), vk::DescriptorType::SAMPLER, 16)
            .expect("samp_heap");

        // Static stride in pipeline state is 8 B, while runtime dynamic stride is 16 B!
        // If binding `ms_pso` disturbed dynamic vertex stride back to 8 B (or disturbed
        // TRIANGLE_LIST topology), the second VS draw would read corrupted coordinates.
        let vs_state = GraphicsPipelineState {
            color_formats: vec![vk::Format::R8G8B8A8_UNORM],
            vertex_bindings: vec![vk::VertexInputBindingDescription {
                binding: 0,
                stride: 8,
                input_rate: vk::VertexInputRate::VERTEX,
            }],
            vertex_attributes: vec![vk::VertexInputAttributeDescription {
                location: 0,
                binding: 0,
                format: vk::Format::R32G32_SFLOAT,
                offset: 0,
            }],
            dynamic_vertex_stride: true,
            ..Default::default()
        };
        let vs_pso = VulkanPipeline::new_graphics(
            dev.clone(),
            None,
            res_heap.set_layout,
            samp_heap.set_layout,
            &GraphicsPipelineCreate {
                geometry: GeometryStage::Vertex {
                    spirv: MINIMAL_VERT_SPV,
                    entry_point: "main",
                },
                pixel: Some((MINIMAL_FRAG_SPV, "main")),
                push_constant_bytes: 16,
                static_samplers: &[],
                state: &vs_state,
            },
        )
        .expect("vs_pso");

        let ms_state = GraphicsPipelineState {
            color_formats: vec![vk::Format::R8G8B8A8_UNORM],
            ..Default::default()
        };
        let ms_pso = VulkanPipeline::new_graphics(
            dev.clone(),
            None,
            res_heap.set_layout,
            samp_heap.set_layout,
            &GraphicsPipelineCreate {
                geometry: GeometryStage::Mesh {
                    spirv: MINIMAL_MESH_SPV,
                    entry_point: "main",
                },
                pixel: Some((MINIMAL_FRAG_SPV, "main")),
                push_constant_bytes: 16,
                static_samplers: &[],
                state: &ms_state,
            },
        )
        .expect("ms_pso");

        // 3 fullscreen-covering triangle vertices with 16-byte stride: [x, y, pad0, pad1].
        let verts: [[f32; 4]; 3] = [
            [-1.0, -1.0, 99.0, 99.0],
            [3.0, -1.0, 99.0, 99.0],
            [-1.0, 3.0, 99.0, 99.0],
        ];
        let vb_bytes = std::mem::size_of_val(&verts) as u64;
        let rb_bytes = (16 * 16 * 4) as u64;

        let make_host_buf = |size: u64, usage: vk::BufferUsageFlags| -> (vk::Buffer, vk::DeviceMemory, *mut u8) {
            let info = vk::BufferCreateInfo::default()
                .size(size)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buf = unsafe { dev.device.create_buffer(&info, None).unwrap() };
            let req = unsafe { dev.device.get_buffer_memory_requirements(buf) };
            let mem_type = dev
                .find_host_visible_coherent_memory_type(req.memory_type_bits)
                .unwrap();
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            let mem = unsafe { dev.device.allocate_memory(&alloc, None).unwrap() };
            unsafe { dev.device.bind_buffer_memory(buf, mem, 0).unwrap() };
            let ptr = unsafe {
                dev.device
                    .map_memory(mem, 0, size, vk::MemoryMapFlags::empty())
                    .unwrap() as *mut u8
            };
            (buf, mem, ptr)
        };
        let (vb, vb_mem, vb_ptr) = make_host_buf(vb_bytes, vk::BufferUsageFlags::VERTEX_BUFFER);
        let (rb, rb_mem, rb_ptr) = make_host_buf(rb_bytes, vk::BufferUsageFlags::TRANSFER_DST);
        unsafe {
            std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), vb_ptr, vb_bytes as usize);
            std::ptr::write_bytes(rb_ptr, 0, rb_bytes as usize);
        }

        let rt = VulkanTexture::new_2d(
            dev.clone(),
            16,
            16,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        )
        .expect("rt");
        let sub = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let full = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 16,
                height: 16,
            },
        };
        let left_sc = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 8,
                height: 16,
            },
        };
        let right_sc = vk::Rect2D {
            offset: vk::Offset2D { x: 8, y: 0 },
            extent: vk::Extent2D {
                width: 8,
                height: 16,
            },
        };
        let bot_left_sc = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 8 },
            extent: vk::Extent2D {
                width: 8,
                height: 8,
            },
        };
        let vp = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let red: [u8; 16] = unsafe { std::mem::transmute([1.0f32, 0.0, 0.0, 1.0]) };
        let green: [u8; 16] = unsafe { std::mem::transmute([0.0f32, 1.0, 0.0, 1.0]) };
        let blue: [u8; 16] = unsafe { std::mem::transmute([0.0f32, 0.0, 1.0, 1.0]) };

        let mut ring = CommandRing::new(dev.clone()).expect("ring");
        {
            let mut rec = ring.begin().expect("begin");
            rec.bind_descriptor_buffers(&res_heap, &samp_heap)
                .expect("prebind");
            rec.image_barrier(
                rt.image,
                sub,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
            rec.begin_rendering(full, &[ColorAttachment::clear(rt.view, [0.0; 4])], None);
            rec.set_viewport(vp);

            // Draw 1: VS (left half RED) with dynamic topology TRIANGLE_LIST and dynamic stride 16.
            rec.set_scissor(left_sc);
            rec.bind_graphics_pipeline(&vs_pso);
            rec.bind_pipeline_descriptors(&vs_pso, &res_heap, &samp_heap)
                .expect("vs desc");
            rec.set_primitive_topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            rec.bind_vertex_buffers_with_strides(0, &[vb], &[0], &[16]);
            rec.push_constants_victory_abi(&vs_pso, 0, &red);
            rec.draw(3, 1, 0, 0);
            assert_eq!(rec.vb_bind_emits, 1);
            let dyn_after_draw1 = rec.dyn_state_emits;

            // Draw 2: MS (right half GREEN). Must NOT disturb last_topo or vb_strides!
            rec.set_scissor(right_sc);
            rec.bind_graphics_pipeline(&ms_pso);
            rec.bind_pipeline_descriptors(&ms_pso, &res_heap, &samp_heap)
                .expect("ms desc");
            rec.push_constants_victory_abi(&ms_pso, 0, &green);
            rec.draw_mesh_tasks(1, 1, 1).expect("draw_mesh_tasks");
            assert_eq!(rec.desc_offset_emits, 1, "MS must reuse Graphics Sets 0 & 1");

            // Draw 3: VS again (bottom-left BLUE). Both topology AND VB stride 16 MUST dedup!
            rec.set_scissor(bot_left_sc);
            let dyn_before_topo = rec.dyn_state_emits;
            rec.bind_graphics_pipeline(&vs_pso);
            rec.bind_pipeline_descriptors(&vs_pso, &res_heap, &samp_heap)
                .expect("vs desc 2");
            rec.set_primitive_topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            rec.bind_vertex_buffers_with_strides(0, &[vb], &[0], &[16]);
            assert_eq!(
                rec.dyn_state_emits, dyn_before_topo,
                "MS pipeline bind must NOT disturb dynamic PRIMITIVE_TOPOLOGY"
            );
            assert_eq!(
                rec.vb_bind_emits, 1,
                "MS pipeline bind must NOT disturb dynamic VERTEX_INPUT_BINDING_STRIDE"
            );
            assert_eq!(dyn_before_topo, dyn_after_draw1 + 2);
            rec.push_constants_victory_abi(&vs_pso, 0, &blue);
            rec.draw(3, 1, 0, 0);

            rec.end_rendering();
            rec.image_barrier(
                rt.image,
                sub,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            );
            let copy = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: 16,
                    height: 16,
                    depth: 1,
                });
            rec.copy_image_to_buffer(rt.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, rb, &[copy]);
            rec.host_readback_barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            rec.submit_and_wait().expect("submit render test");
        }

        let pixels = unsafe { std::slice::from_raw_parts(rb_ptr, rb_bytes as usize) };
        let px = |x: usize, y: usize| -> [u8; 4] {
            let off = (y * 16 + x) * 4;
            [pixels[off], pixels[off + 1], pixels[off + 2], pixels[off + 3]]
        };
        assert_eq!(px(2, 2), [255, 0, 0, 255], "top-left must be RED from VS draw 1");
        assert_eq!(px(12, 2), [0, 255, 0, 255], "top-right must be GREEN from MS draw 2");
        assert_eq!(
            px(2, 12),
            [0, 0, 255, 255],
            "bottom-left must be BLUE from VS draw 3 (proving topology + stride 16 survived MS bind)"
        );

        drop(rt);
        unsafe {
            dev.device.unmap_memory(vb_mem);
            dev.device.destroy_buffer(vb, None);
            dev.device.free_memory(vb_mem, None);
            dev.device.unmap_memory(rb_mem);
            dev.device.destroy_buffer(rb, None);
            dev.device.free_memory(rb_mem, None);
        }
    }

    #[test]
    fn bind_vertex_buffer_with_stride_matches_multi_vb_dedup_state() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        let mut ring = CommandRing::new(dev.clone()).expect("CommandRing");

        let make_vb = || -> (vk::Buffer, vk::DeviceMemory) {
            let info = vk::BufferCreateInfo::default()
                .size(4096)
                .usage(vk::BufferUsageFlags::VERTEX_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buf = unsafe { dev.device.create_buffer(&info, None).unwrap() };
            let req = unsafe { dev.device.get_buffer_memory_requirements(buf) };
            let mem_type = dev
                .find_host_visible_coherent_memory_type(req.memory_type_bits)
                .unwrap();
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            let mem = unsafe { dev.device.allocate_memory(&alloc, None).unwrap() };
            unsafe { dev.device.bind_buffer_memory(buf, mem, 0).unwrap() };
            (buf, mem)
        };
        let (b1, m1) = make_vb();
        let (b2, m2) = make_vb();

        {
            let mut rec = ring.begin().expect("begin");

            // 1. Single-VB bind followed by identical single-VB and multi-VB calls must dedup.
            rec.bind_vertex_buffer_with_stride(0, b1, 16, 32);
            assert_eq!(rec.vb_bind_emits, 1);
            assert_eq!(rec.bound_vb_stride_mask, 1 << 0);
            rec.bind_vertex_buffer_with_stride(0, b1, 16, 32);
            rec.bind_vertex_buffers_with_strides(0, &[b1], &[16], &[32]);
            assert_eq!(
                rec.vb_bind_emits, 1,
                "single-VB and 1-element multi-VB must share dedup state"
            );

            // 2. Bind slot 1 via single-VB, then verify multi-VB over [0, 1] fully dedups.
            rec.bind_vertex_buffer_with_stride(1, b2, 64, 48);
            assert_eq!(rec.vb_bind_emits, 2);
            assert_eq!(rec.bound_vb_stride_mask, (1 << 0) | (1 << 1));
            rec.bind_vertex_buffers_with_strides(0, &[b1, b2], &[16, 64], &[32, 48]);
            assert_eq!(
                rec.vb_bind_emits, 2,
                "multi-VB over slots populated by single-VB must dedup"
            );

            // 3. Multi-VB update of slot 0 + slot 1, then single-VB reads of each must dedup.
            rec.bind_vertex_buffers_with_strides(0, &[b2, b1], &[0, 32], &[16, 64]);
            assert_eq!(rec.vb_bind_emits, 3);
            rec.bind_vertex_buffer_with_stride(0, b2, 0, 16);
            rec.bind_vertex_buffer_with_stride(1, b1, 32, 64);
            assert_eq!(
                rec.vb_bind_emits, 3,
                "single-VB over slots populated by multi-VB must dedup"
            );

            // 4. Stride, offset, or buffer changes must re-emit exactly once each.
            rec.bind_vertex_buffer_with_stride(0, b2, 0, 24);
            assert_eq!(rec.vb_bind_emits, 4, "stride change must emit");
            rec.bind_vertex_buffer_with_stride(0, b2, 8, 24);
            assert_eq!(rec.vb_bind_emits, 5, "offset change must emit");
            rec.bind_vertex_buffer_with_stride(0, b1, 8, 24);
            assert_eq!(rec.vb_bind_emits, 6, "buffer change must emit");

            // 5. Non-dynamic-stride bind clears stride mask bit; next single-VB with stride re-emits.
            rec.bind_vertex_buffers(0, &[b2], &[0]);
            assert_eq!(rec.vb_bind_emits, 7);
            assert_eq!(rec.bound_vb_stride_mask & (1 << 0), 0);
            rec.bind_vertex_buffer_with_stride(0, b2, 0, 16);
            assert_eq!(
                rec.vb_bind_emits, 8,
                "single-VB with stride must emit after stride-less bind"
            );
            assert_ne!(rec.bound_vb_stride_mask & (1 << 0), 0);

            // 6. invalidate_vb_strides (triggered by non-dynamic-stride pipelines) must invalidate
            //    single-VB stride state while preserving buffer/offset.
            rec.invalidate_vb_strides();
            assert_eq!(rec.bound_vb_stride_mask, 0);
            rec.bind_vertex_buffers(0, &[b2], &[0]);
            assert_eq!(rec.vb_bind_emits, 8, "buffer/offset still cached after stride invalidation");
            rec.bind_vertex_buffer_with_stride(0, b2, 0, 16);
            assert_eq!(rec.vb_bind_emits, 9, "stride must re-emit after invalidate_vb_strides");

            // 7. invalidate_external_bindings resets single-VB cache.
            rec.invalidate_external_bindings();
            rec.bind_vertex_buffer_with_stride(0, b2, 0, 16);
            assert_eq!(rec.vb_bind_emits, 10);

            rec.submit_and_wait().expect("submit single-VB dedup test");
        }

        unsafe {
            dev.device.destroy_buffer(b1, None);
            dev.device.free_memory(m1, None);
            dev.device.destroy_buffer(b2, None);
            dev.device.free_memory(m2, None);
        }
    }
}
