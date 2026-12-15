//! Native Vulkan 1.3 two-plane presentation compositor.
//!
//! Alpha-composites an optional premultiplied-alpha UI/HUD overlay plane over an
//! optional base scene plane directly onto a dynamic-rendering color attachment
//! (typically a swapchain image), with bilinear resampling and NaN-safe clamping.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use ash::vk;

use crate::cmd::{ColorAttachment, CommandRecorder, DepthAttachment};
use crate::device::VulkanDevice;

const RING_SETS: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
struct ComposePushConstants {
    base_rect: [f32; 4],
    over_rect: [f32; 4],
    flags: u32,
}

/// Reusable Vulkan 1.3 dynamic-rendering two-plane compositor.
pub struct PlaneCompositor {
    device: Arc<VulkanDevice>,
    target_format: vk::Format,
    sampler: vk::Sampler,
    set_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    cursor: usize,
}

impl PlaneCompositor {
    /// Number of descriptor sets in the compositor's rotation ring (sized for
    /// 2-frame pipelining × 2×/3× frame generation with ample headroom).
    pub const RING_SETS: usize = RING_SETS;

    /// Creates a compositor pipeline targeting `target_format`.
    pub fn new(device: Arc<VulkanDevice>, target_format: vk::Format) -> Result<Self> {
        let raw = &device.device;

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(0.0);
        let sampler = unsafe { raw.create_sampler(&sampler_info, None) }
            .context("vkCreateSampler for PlaneCompositor")?;

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let set_layout = unsafe { raw.create_descriptor_set_layout(&dsl_info, None) }
            .context("vkCreateDescriptorSetLayout for PlaneCompositor")?;

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: (RING_SETS * 2) as u32,
        }];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(RING_SETS as u32)
            .pool_sizes(&pool_sizes);
        let desc_pool = unsafe { raw.create_descriptor_pool(&pool_info, None) }
            .context("vkCreateDescriptorPool for PlaneCompositor")?;

        let layouts = vec![set_layout; RING_SETS];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(desc_pool)
            .set_layouts(&layouts);
        let sets = unsafe { raw.allocate_descriptor_sets(&alloc_info) }
            .context("vkAllocateDescriptorSets for PlaneCompositor")?;

        let pc_range = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: std::mem::size_of::<ComposePushConstants>() as u32,
        }];
        let set_layouts = [set_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&pc_range);
        let layout = unsafe { raw.create_pipeline_layout(&pl_info, None) }
            .context("vkCreatePipelineLayout for PlaneCompositor")?;

        let vs_mod = unsafe {
            raw.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(COMPOSE_VS_SPV),
                None,
            )
        }
        .context("vkCreateShaderModule (compose VS)")?;
        let fs_mod = unsafe {
            raw.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(COMPOSE_FS_SPV),
                None,
            )
        }
        .context("vkCreateShaderModule (compose FS)")?;

        let entry = c"main";
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs_mod)
                .name(entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs_mod)
                .name(entry),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let att_blend = [vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att_blend);
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let color_fmts = [target_format];
        let mut rendering =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_fmts);
        let gp_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .color_blend_state(&cb)
            .dynamic_state(&ds)
            .layout(layout)
            .push_next(&mut rendering);

        let pipeline_res = unsafe {
            raw.create_graphics_pipelines(vk::PipelineCache::null(), &[gp_info], None)
        };
        unsafe {
            raw.destroy_shader_module(vs_mod, None);
            raw.destroy_shader_module(fs_mod, None);
        }
        let pipeline = pipeline_res
            .map_err(|(_, e)| anyhow::anyhow!("vkCreateGraphicsPipelines (PlaneCompositor): {e:?}"))?
            .into_iter()
            .next()
            .context("empty pipeline list")?;

        Ok(Self {
            device,
            target_format,
            sampler,
            set_layout,
            desc_pool,
            sets,
            layout,
            pipeline,
            cursor: 0,
        })
    }

    /// Target color attachment format this compositor was compiled for.
    pub fn target_format(&self) -> vk::Format {
        self.target_format
    }

    /// Records a fullscreen two-plane composite into `dst_view` (`COLOR_ATTACHMENT_OPTIMAL`).
    ///
    /// Both `base_view` and `over_view` (when `Some`) must already be in
    /// `SHADER_READ_ONLY_OPTIMAL`. At least one of the two must be `Some`.
    #[allow(clippy::too_many_arguments)]
    pub fn compose(
        &mut self,
        rec: &mut CommandRecorder<'_>,
        dst_view: vk::ImageView,
        dst_extent: vk::Extent2D,
        base_view: Option<vk::ImageView>,
        base_rect: [f32; 4],
        over_view: Option<vk::ImageView>,
        over_rect: [f32; 4],
    ) {
        let Some(fallback) = base_view.or(over_view) else {
            return;
        };
        let set = self.sets[self.cursor];
        self.cursor = (self.cursor + 1) % self.sets.len();

        let base_info = [vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: base_view.unwrap_or(fallback),
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }];
        let over_info = [vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: over_view.unwrap_or(fallback),
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&base_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&over_info),
        ];
        unsafe {
            self.device.device.update_descriptor_sets(&writes, &[]);
        }

        let flags = u32::from(base_view.is_some()) | (u32::from(over_view.is_some()) << 1);
        let pc = ComposePushConstants {
            base_rect,
            over_rect,
            flags,
        };
        let pc_bytes = unsafe {
            std::slice::from_raw_parts(
                (&pc as *const ComposePushConstants).cast::<u8>(),
                std::mem::size_of::<ComposePushConstants>(),
            )
        };

        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: dst_extent,
        };
        rec.begin_rendering(area, &[ColorAttachment::clear(dst_view, [0.0, 0.0, 0.0, 1.0])], None);
        rec.set_viewport(vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: dst_extent.width as f32,
            height: dst_extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        });
        rec.set_scissor(area);
        let raw = &self.device.device;
        let cmd = rec.raw();
        unsafe {
            raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            raw.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[set],
                &[],
            );
            raw.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::FRAGMENT, 0, pc_bytes);
        }
        rec.draw(3, 1, 0, 0);
        rec.end_rendering();
        rec.invalidate_external_bindings();
    }
}

impl Drop for PlaneCompositor {
    fn drop(&mut self) {
        let raw = &self.device.device;
        unsafe {
            raw.destroy_pipeline(self.pipeline, None);
            raw.destroy_pipeline_layout(self.layout, None);
            raw.destroy_descriptor_pool(self.desc_pool, None);
            raw.destroy_descriptor_set_layout(self.set_layout, None);
            raw.destroy_sampler(self.sampler, None);
        }
    }
}

const COMPOSE_VS_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x0000002b, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x0000001d,
    0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00040005,
    0x00000009, 0x76755f76, 0x00000000, 0x00060005, 0x0000000c, 0x565f6c67, 0x65747265, 0x646e4978,
    0x00007865, 0x00060005, 0x0000001b, 0x505f6c67, 0x65567265, 0x78657472, 0x00000000, 0x00060006,
    0x0000001b, 0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006, 0x0000001b, 0x00000001,
    0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000, 0x00070006, 0x0000001b, 0x00000002, 0x435f6c67,
    0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x0000001b, 0x00000003, 0x435f6c67, 0x446c6c75,
    0x61747369, 0x0065636e, 0x00030005, 0x0000001d, 0x00000000, 0x00040047, 0x00000009, 0x0000001e,
    0x00000000, 0x00040047, 0x0000000c, 0x0000000b, 0x0000002a, 0x00030047, 0x0000001b, 0x00000002,
    0x00050048, 0x0000001b, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000001b, 0x00000001,
    0x0000000b, 0x00000001, 0x00050048, 0x0000001b, 0x00000002, 0x0000000b, 0x00000003, 0x00050048,
    0x0000001b, 0x00000003, 0x0000000b, 0x00000004, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002,
    0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003,
    0x00040015, 0x0000000a, 0x00000020, 0x00000001, 0x00040020, 0x0000000b, 0x00000001, 0x0000000a,
    0x0004003b, 0x0000000b, 0x0000000c, 0x00000001, 0x0004002b, 0x0000000a, 0x0000000e, 0x00000001,
    0x0004002b, 0x0000000a, 0x00000010, 0x00000002, 0x00040017, 0x00000017, 0x00000006, 0x00000004,
    0x00040015, 0x00000018, 0x00000020, 0x00000000, 0x0004002b, 0x00000018, 0x00000019, 0x00000001,
    0x0004001c, 0x0000001a, 0x00000006, 0x00000019, 0x0006001e, 0x0000001b, 0x00000017, 0x00000006,
    0x0000001a, 0x0000001a, 0x00040020, 0x0000001c, 0x00000003, 0x0000001b, 0x0004003b, 0x0000001c,
    0x0000001d, 0x00000003, 0x0004002b, 0x0000000a, 0x0000001e, 0x00000000, 0x0004002b, 0x00000006,
    0x00000020, 0x40000000, 0x0004002b, 0x00000006, 0x00000022, 0x3f800000, 0x0004002b, 0x00000006,
    0x00000025, 0x00000000, 0x00040020, 0x00000029, 0x00000003, 0x00000017, 0x00050036, 0x00000002,
    0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x0000000a, 0x0000000d,
    0x0000000c, 0x000500c4, 0x0000000a, 0x0000000f, 0x0000000d, 0x0000000e, 0x000500c7, 0x0000000a,
    0x00000011, 0x0000000f, 0x00000010, 0x0004006f, 0x00000006, 0x00000012, 0x00000011, 0x0004003d,
    0x0000000a, 0x00000013, 0x0000000c, 0x000500c7, 0x0000000a, 0x00000014, 0x00000013, 0x00000010,
    0x0004006f, 0x00000006, 0x00000015, 0x00000014, 0x00050050, 0x00000007, 0x00000016, 0x00000012,
    0x00000015, 0x0003003e, 0x00000009, 0x00000016, 0x0004003d, 0x00000007, 0x0000001f, 0x00000009,
    0x0005008e, 0x00000007, 0x00000021, 0x0000001f, 0x00000020, 0x00050050, 0x00000007, 0x00000023,
    0x00000022, 0x00000022, 0x00050083, 0x00000007, 0x00000024, 0x00000021, 0x00000023, 0x00050051,
    0x00000006, 0x00000026, 0x00000024, 0x00000000, 0x00050051, 0x00000006, 0x00000027, 0x00000024,
    0x00000001, 0x00070050, 0x00000017, 0x00000028, 0x00000026, 0x00000027, 0x00000025, 0x00000022,
    0x00050041, 0x00000029, 0x0000002a, 0x0000001d, 0x0000001e, 0x0003003e, 0x0000002a, 0x00000028,
    0x000100fd, 0x00010038,
];

const COMPOSE_FS_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000095, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x000a000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000021, 0x00000039, 0x0000003f,
    0x0000006a, 0x0000008f, 0x00030010, 0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001c2,
    0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00050005, 0x0000000a, 0x61656c63, 0x6628316e,
    0x00003b31, 0x00030005, 0x00000009, 0x00000078, 0x00030005, 0x0000001c, 0x00000073, 0x00030005,
    0x0000001f, 0x00004350, 0x00060006, 0x0000001f, 0x00000000, 0x65736162, 0x6365725f, 0x00000074,
    0x00060006, 0x0000001f, 0x00000001, 0x7265766f, 0x6365725f, 0x00000074, 0x00050006, 0x0000001f,
    0x00000002, 0x67616c66, 0x00000073, 0x00030005, 0x00000021, 0x00006370, 0x00030005, 0x0000002f,
    0x00767562, 0x00040005, 0x00000039, 0x76755f76, 0x00000000, 0x00040005, 0x0000003f, 0x61625f75,
    0x00006573, 0x00040005, 0x00000043, 0x61726170, 0x0000006d, 0x00040005, 0x00000047, 0x61726170,
    0x0000006d, 0x00040005, 0x0000004b, 0x61726170, 0x0000006d, 0x00030005, 0x00000058, 0x0000006f,
    0x00030005, 0x00000060, 0x0076756f, 0x00040005, 0x0000006a, 0x766f5f75, 0x00007265, 0x00040005,
    0x0000006e, 0x61726170, 0x0000006d, 0x00040005, 0x00000072, 0x61726170, 0x0000006d, 0x00040005,
    0x00000076, 0x61726170, 0x0000006d, 0x00040005, 0x0000007a, 0x61726170, 0x0000006d, 0x00030005,
    0x00000081, 0x00626772, 0x00040005, 0x0000008f, 0x6f635f6f, 0x00726f6c, 0x00030047, 0x0000001f,
    0x00000002, 0x00050048, 0x0000001f, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000001f,
    0x00000001, 0x00000023, 0x00000010, 0x00050048, 0x0000001f, 0x00000002, 0x00000023, 0x00000020,
    0x00040047, 0x00000039, 0x0000001e, 0x00000000, 0x00040047, 0x0000003f, 0x00000021, 0x00000000,
    0x00040047, 0x0000003f, 0x00000022, 0x00000000, 0x00040047, 0x0000006a, 0x00000021, 0x00000001,
    0x00040047, 0x0000006a, 0x00000022, 0x00000000, 0x00040047, 0x0000008f, 0x0000001e, 0x00000000,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040020, 0x00000007, 0x00000007, 0x00000006, 0x00040021, 0x00000008, 0x00000006, 0x00000007,
    0x00020014, 0x0000000d, 0x0004002b, 0x00000006, 0x00000012, 0x00000000, 0x0004002b, 0x00000006,
    0x00000015, 0x3f800000, 0x00040017, 0x0000001a, 0x00000006, 0x00000004, 0x00040020, 0x0000001b,
    0x00000007, 0x0000001a, 0x0007002c, 0x0000001a, 0x0000001d, 0x00000012, 0x00000012, 0x00000012,
    0x00000015, 0x00040015, 0x0000001e, 0x00000020, 0x00000000, 0x0005001e, 0x0000001f, 0x0000001a,
    0x0000001a, 0x0000001e, 0x00040020, 0x00000020, 0x00000009, 0x0000001f, 0x0004003b, 0x00000020,
    0x00000021, 0x00000009, 0x00040015, 0x00000022, 0x00000020, 0x00000001, 0x0004002b, 0x00000022,
    0x00000023, 0x00000002, 0x00040020, 0x00000024, 0x00000009, 0x0000001e, 0x0004002b, 0x0000001e,
    0x00000027, 0x00000001, 0x0004002b, 0x0000001e, 0x00000029, 0x00000000, 0x00040017, 0x0000002d,
    0x00000006, 0x00000002, 0x00040020, 0x0000002e, 0x00000007, 0x0000002d, 0x0004002b, 0x00000022,
    0x00000030, 0x00000000, 0x00040020, 0x00000031, 0x00000009, 0x0000001a, 0x00040020, 0x00000038,
    0x00000001, 0x0000002d, 0x0004003b, 0x00000038, 0x00000039, 0x00000001, 0x00090019, 0x0000003c,
    0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0003001b,
    0x0000003d, 0x0000003c, 0x00040020, 0x0000003e, 0x00000000, 0x0000003d, 0x0004003b, 0x0000003e,
    0x0000003f, 0x00000000, 0x0004002b, 0x0000001e, 0x0000004c, 0x00000002, 0x00040017, 0x00000050,
    0x00000006, 0x00000003, 0x0007002c, 0x0000001a, 0x00000059, 0x00000012, 0x00000012, 0x00000012,
    0x00000012, 0x0004002b, 0x00000022, 0x00000061, 0x00000001, 0x0004003b, 0x0000003e, 0x0000006a,
    0x00000000, 0x0004002b, 0x0000001e, 0x0000007b, 0x00000003, 0x00040020, 0x00000080, 0x00000007,
    0x00000050, 0x00040020, 0x0000008e, 0x00000003, 0x0000001a, 0x0004003b, 0x0000008e, 0x0000008f,
    0x00000003, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003b, 0x0000001b, 0x0000001c, 0x00000007, 0x0004003b, 0x0000002e, 0x0000002f, 0x00000007,
    0x0004003b, 0x00000007, 0x00000043, 0x00000007, 0x0004003b, 0x00000007, 0x00000047, 0x00000007,
    0x0004003b, 0x00000007, 0x0000004b, 0x00000007, 0x0004003b, 0x0000001b, 0x00000058, 0x00000007,
    0x0004003b, 0x0000002e, 0x00000060, 0x00000007, 0x0004003b, 0x00000007, 0x0000006e, 0x00000007,
    0x0004003b, 0x00000007, 0x00000072, 0x00000007, 0x0004003b, 0x00000007, 0x00000076, 0x00000007,
    0x0004003b, 0x00000007, 0x0000007a, 0x00000007, 0x0004003b, 0x00000080, 0x00000081, 0x00000007,
    0x0003003e, 0x0000001c, 0x0000001d, 0x00050041, 0x00000024, 0x00000025, 0x00000021, 0x00000023,
    0x0004003d, 0x0000001e, 0x00000026, 0x00000025, 0x000500c7, 0x0000001e, 0x00000028, 0x00000026,
    0x00000027, 0x000500ab, 0x0000000d, 0x0000002a, 0x00000028, 0x00000029, 0x000300f7, 0x0000002c,
    0x00000000, 0x000400fa, 0x0000002a, 0x0000002b, 0x0000002c, 0x000200f8, 0x0000002b, 0x00050041,
    0x00000031, 0x00000032, 0x00000021, 0x00000030, 0x0004003d, 0x0000001a, 0x00000033, 0x00000032,
    0x0007004f, 0x0000002d, 0x00000034, 0x00000033, 0x00000033, 0x00000000, 0x00000001, 0x00050041,
    0x00000031, 0x00000035, 0x00000021, 0x00000030, 0x0004003d, 0x0000001a, 0x00000036, 0x00000035,
    0x0007004f, 0x0000002d, 0x00000037, 0x00000036, 0x00000036, 0x00000002, 0x00000003, 0x0004003d,
    0x0000002d, 0x0000003a, 0x00000039, 0x0008000c, 0x0000002d, 0x0000003b, 0x00000001, 0x0000002e,
    0x00000034, 0x00000037, 0x0000003a, 0x0003003e, 0x0000002f, 0x0000003b, 0x0004003d, 0x0000003d,
    0x00000040, 0x0000003f, 0x0004003d, 0x0000002d, 0x00000041, 0x0000002f, 0x00070058, 0x0000001a,
    0x00000042, 0x00000040, 0x00000041, 0x00000002, 0x00000012, 0x0003003e, 0x0000001c, 0x00000042,
    0x00050041, 0x00000007, 0x00000044, 0x0000001c, 0x00000029, 0x0004003d, 0x00000006, 0x00000045,
    0x00000044, 0x0003003e, 0x00000043, 0x00000045, 0x00050039, 0x00000006, 0x00000046, 0x0000000a,
    0x00000043, 0x00050041, 0x00000007, 0x00000048, 0x0000001c, 0x00000027, 0x0004003d, 0x00000006,
    0x00000049, 0x00000048, 0x0003003e, 0x00000047, 0x00000049, 0x00050039, 0x00000006, 0x0000004a,
    0x0000000a, 0x00000047, 0x00050041, 0x00000007, 0x0000004d, 0x0000001c, 0x0000004c, 0x0004003d,
    0x00000006, 0x0000004e, 0x0000004d, 0x0003003e, 0x0000004b, 0x0000004e, 0x00050039, 0x00000006,
    0x0000004f, 0x0000000a, 0x0000004b, 0x00060050, 0x00000050, 0x00000051, 0x00000046, 0x0000004a,
    0x0000004f, 0x00050041, 0x00000007, 0x00000052, 0x0000001c, 0x00000029, 0x00050051, 0x00000006,
    0x00000053, 0x00000051, 0x00000000, 0x0003003e, 0x00000052, 0x00000053, 0x00050041, 0x00000007,
    0x00000054, 0x0000001c, 0x00000027, 0x00050051, 0x00000006, 0x00000055, 0x00000051, 0x00000001,
    0x0003003e, 0x00000054, 0x00000055, 0x00050041, 0x00000007, 0x00000056, 0x0000001c, 0x0000004c,
    0x00050051, 0x00000006, 0x00000057, 0x00000051, 0x00000002, 0x0003003e, 0x00000056, 0x00000057,
    0x000200f9, 0x0000002c, 0x000200f8, 0x0000002c, 0x0003003e, 0x00000058, 0x00000059, 0x00050041,
    0x00000024, 0x0000005a, 0x00000021, 0x00000023, 0x0004003d, 0x0000001e, 0x0000005b, 0x0000005a,
    0x000500c7, 0x0000001e, 0x0000005c, 0x0000005b, 0x0000004c, 0x000500ab, 0x0000000d, 0x0000005d,
    0x0000005c, 0x00000029, 0x000300f7, 0x0000005f, 0x00000000, 0x000400fa, 0x0000005d, 0x0000005e,
    0x0000005f, 0x000200f8, 0x0000005e, 0x00050041, 0x00000031, 0x00000062, 0x00000021, 0x00000061,
    0x0004003d, 0x0000001a, 0x00000063, 0x00000062, 0x0007004f, 0x0000002d, 0x00000064, 0x00000063,
    0x00000063, 0x00000000, 0x00000001, 0x00050041, 0x00000031, 0x00000065, 0x00000021, 0x00000061,
    0x0004003d, 0x0000001a, 0x00000066, 0x00000065, 0x0007004f, 0x0000002d, 0x00000067, 0x00000066,
    0x00000066, 0x00000002, 0x00000003, 0x0004003d, 0x0000002d, 0x00000068, 0x00000039, 0x0008000c,
    0x0000002d, 0x00000069, 0x00000001, 0x0000002e, 0x00000064, 0x00000067, 0x00000068, 0x0003003e,
    0x00000060, 0x00000069, 0x0004003d, 0x0000003d, 0x0000006b, 0x0000006a, 0x0004003d, 0x0000002d,
    0x0000006c, 0x00000060, 0x00070058, 0x0000001a, 0x0000006d, 0x0000006b, 0x0000006c, 0x00000002,
    0x00000012, 0x0003003e, 0x00000058, 0x0000006d, 0x00050041, 0x00000007, 0x0000006f, 0x00000058,
    0x00000029, 0x0004003d, 0x00000006, 0x00000070, 0x0000006f, 0x0003003e, 0x0000006e, 0x00000070,
    0x00050039, 0x00000006, 0x00000071, 0x0000000a, 0x0000006e, 0x00050041, 0x00000007, 0x00000073,
    0x00000058, 0x00000027, 0x0004003d, 0x00000006, 0x00000074, 0x00000073, 0x0003003e, 0x00000072,
    0x00000074, 0x00050039, 0x00000006, 0x00000075, 0x0000000a, 0x00000072, 0x00050041, 0x00000007,
    0x00000077, 0x00000058, 0x0000004c, 0x0004003d, 0x00000006, 0x00000078, 0x00000077, 0x0003003e,
    0x00000076, 0x00000078, 0x00050039, 0x00000006, 0x00000079, 0x0000000a, 0x00000076, 0x00050041,
    0x00000007, 0x0000007c, 0x00000058, 0x0000007b, 0x0004003d, 0x00000006, 0x0000007d, 0x0000007c,
    0x0003003e, 0x0000007a, 0x0000007d, 0x00050039, 0x00000006, 0x0000007e, 0x0000000a, 0x0000007a,
    0x00070050, 0x0000001a, 0x0000007f, 0x00000071, 0x00000075, 0x00000079, 0x0000007e, 0x0003003e,
    0x00000058, 0x0000007f, 0x000200f9, 0x0000005f, 0x000200f8, 0x0000005f, 0x0004003d, 0x0000001a,
    0x00000082, 0x00000058, 0x0008004f, 0x00000050, 0x00000083, 0x00000082, 0x00000082, 0x00000000,
    0x00000001, 0x00000002, 0x0004003d, 0x0000001a, 0x00000084, 0x0000001c, 0x0008004f, 0x00000050,
    0x00000085, 0x00000084, 0x00000084, 0x00000000, 0x00000001, 0x00000002, 0x00050041, 0x00000007,
    0x00000086, 0x00000058, 0x0000007b, 0x0004003d, 0x00000006, 0x00000087, 0x00000086, 0x00050083,
    0x00000006, 0x00000088, 0x00000015, 0x00000087, 0x0005008e, 0x00000050, 0x00000089, 0x00000085,
    0x00000088, 0x00050081, 0x00000050, 0x0000008a, 0x00000083, 0x00000089, 0x00060050, 0x00000050,
    0x0000008b, 0x00000012, 0x00000012, 0x00000012, 0x00060050, 0x00000050, 0x0000008c, 0x00000015,
    0x00000015, 0x00000015, 0x0008000c, 0x00000050, 0x0000008d, 0x00000001, 0x0000002b, 0x0000008a,
    0x0000008b, 0x0000008c, 0x0003003e, 0x00000081, 0x0000008d, 0x0004003d, 0x00000050, 0x00000090,
    0x00000081, 0x00050051, 0x00000006, 0x00000091, 0x00000090, 0x00000000, 0x00050051, 0x00000006,
    0x00000092, 0x00000090, 0x00000001, 0x00050051, 0x00000006, 0x00000093, 0x00000090, 0x00000002,
    0x00070050, 0x0000001a, 0x00000094, 0x00000091, 0x00000092, 0x00000093, 0x00000015, 0x0003003e,
    0x0000008f, 0x00000094, 0x000100fd, 0x00010038, 0x00050036, 0x00000006, 0x0000000a, 0x00000000,
    0x00000008, 0x00030037, 0x00000007, 0x00000009, 0x000200f8, 0x0000000b, 0x0004003b, 0x00000007,
    0x0000000f, 0x00000007, 0x0004003d, 0x00000006, 0x0000000c, 0x00000009, 0x0004009c, 0x0000000d,
    0x0000000e, 0x0000000c, 0x000300f7, 0x00000011, 0x00000000, 0x000400fa, 0x0000000e, 0x00000010,
    0x00000013, 0x000200f8, 0x00000010, 0x0003003e, 0x0000000f, 0x00000012, 0x000200f9, 0x00000011,
    0x000200f8, 0x00000013, 0x0004003d, 0x00000006, 0x00000014, 0x00000009, 0x0008000c, 0x00000006,
    0x00000016, 0x00000001, 0x0000002b, 0x00000014, 0x00000012, 0x00000015, 0x0003003e, 0x0000000f,
    0x00000016, 0x000200f9, 0x00000011, 0x000200f8, 0x00000011, 0x0004003d, 0x00000006, 0x00000017,
    0x0000000f, 0x000200fe, 0x00000017, 0x00010038,
];

const DEPTH_BLIT_RING_SETS: usize = 32;

/// Reusable Vulkan 1.3 dynamic-rendering blitter that copies a colour-format
/// depth-UAV twin (`R16_UNORM` or `R32_SFLOAT`) into a depth or depth-stencil
/// attachment (`D16_UNORM`, `D24_UNORM_S8_UINT`, `D32_SFLOAT`, `D32_SFLOAT_S8_UINT`)
/// via `gl_FragDepth`, leaving any stencil plane intact.
pub struct DepthPlaneBlitter {
    device: Arc<VulkanDevice>,
    sampler: vk::Sampler,
    set_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    layout: vk::PipelineLayout,
    pipelines: HashMap<(vk::Format, bool), vk::Pipeline>,
    cursor: usize,
}

impl DepthPlaneBlitter {
    /// Creates a new depth-plane blitter on `device`.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self> {
        let raw = &device.device;
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(0.0);
        let sampler = unsafe { raw.create_sampler(&sampler_info, None) }
            .context("vkCreateSampler for DepthPlaneBlitter")?;

        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let set_layout = unsafe { raw.create_descriptor_set_layout(&dsl_info, None) }
            .context("vkCreateDescriptorSetLayout for DepthPlaneBlitter")?;

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: DEPTH_BLIT_RING_SETS as u32,
        }];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(DEPTH_BLIT_RING_SETS as u32)
            .pool_sizes(&pool_sizes);
        let desc_pool = unsafe { raw.create_descriptor_pool(&pool_info, None) }
            .context("vkCreateDescriptorPool for DepthPlaneBlitter")?;

        let layouts = vec![set_layout; DEPTH_BLIT_RING_SETS];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(desc_pool)
            .set_layouts(&layouts);
        let sets = unsafe { raw.allocate_descriptor_sets(&alloc_info) }
            .context("vkAllocateDescriptorSets for DepthPlaneBlitter")?;

        let set_layouts = [set_layout];
        let pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        let layout = unsafe { raw.create_pipeline_layout(&pl_info, None) }
            .context("vkCreatePipelineLayout for DepthPlaneBlitter")?;

        Ok(Self {
            device,
            sampler,
            set_layout,
            desc_pool,
            sets,
            layout,
            pipelines: HashMap::new(),
            cursor: 0,
        })
    }

    fn get_or_create_pipeline(
        &mut self,
        depth_format: vk::Format,
        has_stencil: bool,
    ) -> Result<vk::Pipeline> {
        let key = (depth_format, has_stencil);
        if let Some(&p) = self.pipelines.get(&key) {
            return Ok(p);
        }
        let raw = &self.device.device;
        let vs_mod = unsafe {
            raw.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(COMPOSE_VS_SPV),
                None,
            )
        }
        .context("vkCreateShaderModule (depth blit VS)")?;
        let fs_mod = unsafe {
            raw.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(DEPTH_BLIT_FS_SPV),
                None,
            )
        }
        .context("vkCreateShaderModule (depth blit FS)")?;

        let entry = c"main";
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs_mod)
                .name(entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs_mod)
                .name(entry),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::ALWAYS)
            .stencil_test_enable(false);
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default();
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .depth_attachment_format(depth_format)
            .stencil_attachment_format(if has_stencil {
                depth_format
            } else {
                vk::Format::UNDEFINED
            });

        let gp_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic_state)
            .layout(self.layout)
            .push_next(&mut rendering);

        let result = unsafe {
            raw.create_graphics_pipelines(vk::PipelineCache::null(), &[gp_info], None)
        };
        unsafe {
            raw.destroy_shader_module(vs_mod, None);
            raw.destroy_shader_module(fs_mod, None);
        }
        let pipeline = result
            .map_err(|(_, e)| anyhow::anyhow!("vkCreateGraphicsPipelines (DepthPlaneBlitter): {e}"))?
            [0];
        self.pipelines.insert(key, pipeline);
        Ok(pipeline)
    }

    /// Blits `src_view` (must be in `SHADER_READ_ONLY_OPTIMAL`) into `dst_ds_view`
    /// (must be in `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`) via `gl_FragDepth`, leaving
    /// any stencil plane intact.
    pub fn record_blit_depth(
        &mut self,
        rec: &mut CommandRecorder<'_>,
        src_view: vk::ImageView,
        dst_ds_view: vk::ImageView,
        dst_format: vk::Format,
        dst_has_stencil: bool,
        extent: vk::Extent2D,
    ) -> Result<()> {
        let pipeline = self.get_or_create_pipeline(dst_format, dst_has_stencil)?;
        let set = self.sets[self.cursor];
        self.cursor = (self.cursor + 1) % self.sets.len();

        let src_info = [vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: src_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&src_info)];
        unsafe {
            self.device.device.update_descriptor_sets(&writes, &[]);
        }

        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        };
        let depth_att = DepthAttachment::load(dst_ds_view, dst_has_stencil);
        rec.begin_rendering(area, &[], Some(&depth_att));
        rec.set_viewport(vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        });
        rec.set_scissor(area);
        let raw = &self.device.device;
        let cmd = rec.raw();
        unsafe {
            raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            raw.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[set],
                &[],
            );
        }
        rec.draw(3, 1, 0, 0);
        rec.end_rendering();
        rec.invalidate_external_bindings();
        Ok(())
    }
}

impl Drop for DepthPlaneBlitter {
    fn drop(&mut self) {
        let raw = &self.device.device;
        unsafe {
            for (_, p) in self.pipelines.drain() {
                raw.destroy_pipeline(p, None);
            }
            raw.destroy_pipeline_layout(self.layout, None);
            raw.destroy_descriptor_pool(self.desc_pool, None);
            raw.destroy_descriptor_set_layout(self.set_layout, None);
            raw.destroy_sampler(self.sampler, None);
        }
    }
}

// Vulkan 1.3 fragment shader: gl_FragDepth = texelFetch(u_src, ivec2(gl_FragCoord.xy), 0).r
const DEPTH_BLIT_FS_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x00070000, 0x0000001c, 0x00000000, 0x00020011,
    0x00000001, 0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000004,
    0x00000001, 0x6e69616d, 0x00000000, 0x00000002, 0x00000003, 0x00000004,
    0x00030010, 0x00000001, 0x00000007, 0x00030010, 0x00000001, 0x0000000c,
    0x00040047, 0x00000002, 0x0000000b, 0x0000000f, 0x00040047, 0x00000003,
    0x0000000b, 0x00000016, 0x00040047, 0x00000004, 0x00000022, 0x00000000,
    0x00040047, 0x00000004, 0x00000021, 0x00000000, 0x00020013, 0x00000005,
    0x00030021, 0x00000006, 0x00000005, 0x00030016, 0x00000007, 0x00000020,
    0x00040015, 0x00000008, 0x00000020, 0x00000001, 0x00040017, 0x00000009,
    0x00000007, 0x00000004, 0x00040017, 0x0000000a, 0x00000008, 0x00000002,
    0x0004002b, 0x00000008, 0x0000000b, 0x00000000, 0x00090019, 0x0000000c,
    0x00000007, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001,
    0x00000000, 0x0003001b, 0x0000000d, 0x0000000c, 0x00040020, 0x0000000e,
    0x00000000, 0x0000000d, 0x00040020, 0x0000000f, 0x00000001, 0x00000009,
    0x00040020, 0x00000010, 0x00000003, 0x00000007, 0x0004003b, 0x0000000e,
    0x00000004, 0x00000000, 0x0004003b, 0x0000000f, 0x00000002, 0x00000001,
    0x0004003b, 0x00000010, 0x00000003, 0x00000003, 0x00050036, 0x00000005,
    0x00000001, 0x00000000, 0x00000006, 0x000200f8, 0x00000011, 0x0004003d,
    0x00000009, 0x00000012, 0x00000002, 0x00050051, 0x00000007, 0x00000013,
    0x00000012, 0x00000000, 0x00050051, 0x00000007, 0x00000014, 0x00000012,
    0x00000001, 0x0004006e, 0x00000008, 0x00000015, 0x00000013, 0x0004006e,
    0x00000008, 0x00000016, 0x00000014, 0x00050050, 0x0000000a, 0x00000017,
    0x00000015, 0x00000016, 0x0004003d, 0x0000000d, 0x00000018, 0x00000004,
    0x00040064, 0x0000000c, 0x00000019, 0x00000018, 0x0007005f, 0x00000009,
    0x0000001a, 0x00000019, 0x00000017, 0x00000002, 0x0000000b, 0x00050051,
    0x00000007, 0x0000001b, 0x0000001a, 0x00000000, 0x0003003e, 0x00000003,
    0x0000001b, 0x000100fd, 0x00010038,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compositor_ring_sets_has_framegen_headroom() {
        assert_eq!(PlaneCompositor::RING_SETS, 32);
        assert_eq!(RING_SETS, 32);
    }
}
