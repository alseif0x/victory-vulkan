//! Pure-Rust Vulkan 1.3 spatial indirect-lighting and volumetric-air filter passes.
//!
//! When hardware ray-tracing acceleration structures are disabled, screen-space
//! probe resolve passes, volumetric inscattering volumes, and missed reflection
//! rays can contain stale high-chroma spikes, unbounded outdoor sky radiance
//! indoors, or black indoor regions.
//!
//! [`IndirectLightFilter`] averages visible surface radiance into a 64x36 spatial
//! cell grid, tracks a guarded global temporal EMA, projects cells into 3D view
//! space from scene depth, gathers 160x90 directional first-order spherical
//! harmonics points with inverse-square distance weighting, and resolves diffuse
//! indirect light, volumetric air inscattering, and missed-ray specular light.

use std::sync::Arc;

use anyhow::{Context, Result};
use ash::vk;

use crate::ambient_spv::{
    AMBIENT_AIR_SPV, AMBIENT_GATHER_SPV, AMBIENT_KEEP_SPV, AMBIENT_MEAN_SPV, AMBIENT_PLACE_SPV,
    AMBIENT_RAISE_SPV, AMBIENT_REFLECT_SPV,
};
use crate::cmd::CommandRecorder;
use crate::device::VulkanDevice;
use crate::texture::{TextureDesc, TextureKind, VulkanTexture};
use crate::vram::VramAllocation;

const RING_SETS: usize = 64;
const CX: u32 = 64;
const CY: u32 = 36;
const CELLS: u64 = (CX * CY) as u64;
const PX: u32 = 160;
const PY: u32 = 90;
/// `cells[0..CELLS]` radiance, `cells[CELLS]` global EMA, `cells[CELLS+1..2*CELLS+1]`
/// view-space positions, `cells[2*CELLS+1..]` 25 single-bounce shares per cell.
const CELL_BYTES: u64 = (2 * CELLS + 1 + 25 * CELLS) * 16;
const EMA_CELL_OFFSET: u64 = CELLS * 16;
/// Three vec4 SH moments (R, G, B) per 160x90 point.
const POINT_BYTES: u64 = (PX as u64) * (PY as u64) * 3 * 16;
const DEFAULT_RADIUS: f32 = 0.6;
const DEFAULT_TAN_Y: f32 = 0.577_350_26;
const MIN_EMA_INIT_SUM: f32 = 0.005;

struct ComputePass {
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    sets: Vec<vk::DescriptorSet>,
    cursor: usize,
}

impl ComputePass {
    fn next_set(&mut self) -> vk::DescriptorSet {
        let s = self.sets[self.cursor];
        self.cursor = (self.cursor + 1) % self.sets.len();
        s
    }
}

/// Reusable Vulkan 1.3 spatial compute filter for indirect lighting, volumetric air,
/// and missed-ray specular reflections.
pub struct IndirectLightFilter {
    device: Arc<VulkanDevice>,
    sampler: vk::Sampler,
    cells_buffer: vk::Buffer,
    cells_alloc: VramAllocation,
    points_buffer: vk::Buffer,
    points_alloc: VramAllocation,
    ema_buffer: vk::Buffer,
    ema_memory: vk::DeviceMemory,
    ema_ptr: *mut f32,
    dummy_depth: VulkanTexture,
    dummy_ready: bool,
    dummy_trans: VulkanTexture,
    dummy_trans_ready: bool,
    buffers_ready: bool,
    need_ema_cell_clear: bool,
    has_points: bool,
    desc_pool: vk::DescriptorPool,
    keep: ComputePass,
    mean: ComputePass,
    place: ComputePass,
    gather: ComputePass,
    raise: ComputePass,
    air: ComputePass,
    reflect: ComputePass,
}

struct InitGuard<'a> {
    device: &'a VulkanDevice,
    sampler: Option<vk::Sampler>,
    cells: Option<(vk::Buffer, VramAllocation)>,
    points: Option<(vk::Buffer, VramAllocation)>,
    ema_buffer: Option<vk::Buffer>,
    ema_memory: Option<vk::DeviceMemory>,
    ema_mapped: bool,
    desc_pool: Option<vk::DescriptorPool>,
    passes: Vec<ComputePass>,
}

impl Drop for InitGuard<'_> {
    fn drop(&mut self) {
        let raw = &self.device.device;
        unsafe {
            for p in &self.passes {
                raw.destroy_pipeline(p.pipeline, None);
                raw.destroy_pipeline_layout(p.layout, None);
                raw.destroy_descriptor_set_layout(p.dsl, None);
            }
            if let Some(pool) = self.desc_pool.take() {
                raw.destroy_descriptor_pool(pool, None);
            }
            if let Some(mem) = self.ema_memory.take() {
                if self.ema_mapped {
                    raw.unmap_memory(mem);
                }
                if let Some(buf) = self.ema_buffer.take() {
                    raw.destroy_buffer(buf, None);
                }
                raw.free_memory(mem, None);
            } else if let Some(buf) = self.ema_buffer.take() {
                raw.destroy_buffer(buf, None);
            }
            if let Some((buf, alloc)) = self.points.take() {
                raw.destroy_buffer(buf, None);
                self.device.vram.free(raw, alloc);
            }
            if let Some((buf, alloc)) = self.cells.take() {
                raw.destroy_buffer(buf, None);
                self.device.vram.free(raw, alloc);
            }
            if let Some(sampler) = self.sampler.take() {
                raw.destroy_sampler(sampler, None);
            }
        }
    }
}

// SAFETY: `IndirectLightFilter` owns its persistently mapped `ema_ptr` and Vulkan handles,
// and all mutations occur behind `&mut self` (e.g. a mutex).
unsafe impl Send for IndirectLightFilter {}

impl IndirectLightFilter {
    /// Creates the 7 compute filter pipelines, device-local spatial cell/point buffers,
    /// host-coherent EMA buffer, and descriptor rings.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self> {
        let raw = &device.device;
        let mut guard = InitGuard {
            device: &device,
            sampler: None,
            cells: None,
            points: None,
            ema_buffer: None,
            ema_memory: None,
            ema_mapped: false,
            desc_pool: None,
            passes: Vec::with_capacity(7),
        };

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(0.0);
        let sampler = unsafe { raw.create_sampler(&sampler_info, None) }
            .context("vkCreateSampler for IndirectLightFilter")?;
        guard.sampler = Some(sampler);

        guard.cells = Some(
            create_device_storage_buffer(&device, CELL_BYTES)
                .context("allocate device-local cells buffer for IndirectLightFilter")?,
        );
        guard.points = Some(
            create_device_storage_buffer(&device, POINT_BYTES)
                .context("allocate device-local points buffer for IndirectLightFilter")?,
        );

        // 64-byte HOST_VISIBLE | HOST_COHERENT buffer zero-initialized for temporal EMA vec4.
        let buf_info = vk::BufferCreateInfo::default()
            .size(64)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let ema_buffer = unsafe { raw.create_buffer(&buf_info, None) }
            .context("vkCreateBuffer for IndirectLightFilter EMA")?;
        guard.ema_buffer = Some(ema_buffer);
        let req = unsafe { raw.get_buffer_memory_requirements(ema_buffer) };
        let mem_type = device
            .find_host_memory_type(req.memory_type_bits)
            .context("no HOST_VISIBLE|HOST_COHERENT memory type for IndirectLightFilter EMA")?;
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let ema_memory = unsafe { raw.allocate_memory(&alloc_info, None) }
            .context("vkAllocateMemory for IndirectLightFilter EMA")?;
        guard.ema_memory = Some(ema_memory);
        let ema_ptr = unsafe {
            raw.bind_buffer_memory(ema_buffer, ema_memory, 0)
                .context("vkBindBufferMemory for IndirectLightFilter EMA")?;
            let ptr = raw
                .map_memory(ema_memory, 0, 64, vk::MemoryMapFlags::empty())
                .context("vkMapMemory for IndirectLightFilter EMA")?;
            guard.ema_mapped = true;
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, 64);
            ptr.cast::<f32>()
        };

        let dummy_depth = VulkanTexture::new(
            device.clone(),
            &TextureDesc {
                kind: TextureKind::Tex2D,
                width: 1,
                height: 1,
                depth: 1,
                mip_levels: 1,
                array_layers: 1,
                format: vk::Format::R32_SFLOAT,
                usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                samples: vk::SampleCountFlags::TYPE_1,
                mutable_format: false,
            },
        )
        .context("create 1x1 dummy depth texture for IndirectLightFilter")?;

        let dummy_trans = VulkanTexture::new(
            device.clone(),
            &TextureDesc {
                kind: TextureKind::Tex3D,
                width: 1,
                height: 1,
                depth: 1,
                mip_levels: 1,
                array_layers: 1,
                format: vk::Format::R8G8B8A8_UNORM,
                usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                samples: vk::SampleCountFlags::TYPE_1,
                mutable_format: false,
            },
        )
        .context("create 1x1x1 dummy 3D transmittance texture for IndirectLightFilter")?;

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: (RING_SETS * 6) as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: (RING_SETS * 3) as u32,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: (RING_SETS * 12) as u32,
            },
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets((RING_SETS * 7) as u32)
            .pool_sizes(&pool_sizes);
        let desc_pool = unsafe { raw.create_descriptor_pool(&pool_info, None) }
            .context("vkCreateDescriptorPool for IndirectLightFilter")?;
        guard.desc_pool = Some(desc_pool);

        guard.passes.push(
            build_pass(
                raw,
                desc_pool,
                &[
                    binding(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
                    binding(1, vk::DescriptorType::STORAGE_BUFFER),
                ],
                8,
                AMBIENT_KEEP_SPV,
            )
            .context("build ambient_keep pipeline")?,
        );

        guard.passes.push(
            build_pass(
                raw,
                desc_pool,
                &[
                    binding(0, vk::DescriptorType::STORAGE_BUFFER),
                    binding(1, vk::DescriptorType::STORAGE_BUFFER),
                ],
                8,
                AMBIENT_MEAN_SPV,
            )
            .context("build ambient_mean pipeline")?,
        );

        guard.passes.push(
            build_pass(
                raw,
                desc_pool,
                &[
                    binding(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
                    binding(1, vk::DescriptorType::STORAGE_BUFFER),
                ],
                16,
                AMBIENT_PLACE_SPV,
            )
            .context("build ambient_place pipeline")?,
        );

        guard.passes.push(
            build_pass(
                raw,
                desc_pool,
                &[
                    binding(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
                    binding(1, vk::DescriptorType::STORAGE_BUFFER),
                    binding(2, vk::DescriptorType::STORAGE_BUFFER),
                ],
                16,
                AMBIENT_GATHER_SPV,
            )
            .context("build ambient_gather pipeline")?,
        );

        guard.passes.push(
            build_pass(
                raw,
                desc_pool,
                &[
                    binding(0, vk::DescriptorType::STORAGE_IMAGE),
                    binding(1, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
                    binding(2, vk::DescriptorType::STORAGE_BUFFER),
                    binding(3, vk::DescriptorType::STORAGE_BUFFER),
                ],
                40,
                AMBIENT_RAISE_SPV,
            )
            .context("build ambient_raise pipeline")?,
        );

        guard.passes.push(
            build_pass(
                raw,
                desc_pool,
                &[
                    binding(0, vk::DescriptorType::STORAGE_IMAGE),
                    binding(1, vk::DescriptorType::STORAGE_BUFFER),
                    binding(2, vk::DescriptorType::STORAGE_BUFFER),
                    binding(3, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
                ],
                24,
                AMBIENT_AIR_SPV,
            )
            .context("build ambient_air pipeline")?,
        );

        guard.passes.push(
            build_pass(
                raw,
                desc_pool,
                &[
                    binding(0, vk::DescriptorType::STORAGE_IMAGE),
                    binding(1, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
                    binding(2, vk::DescriptorType::STORAGE_BUFFER),
                    binding(3, vk::DescriptorType::STORAGE_BUFFER),
                ],
                40,
                AMBIENT_REFLECT_SPV,
            )
            .context("build ambient_reflect pipeline")?,
        );

        let sampler = guard.sampler.take().unwrap();
        let (cells_buffer, cells_alloc) = guard.cells.take().unwrap();
        let (points_buffer, points_alloc) = guard.points.take().unwrap();
        let ema_buffer = guard.ema_buffer.take().unwrap();
        let ema_memory = guard.ema_memory.take().unwrap();
        let desc_pool = guard.desc_pool.take().unwrap();
        let mut passes = guard.passes.drain(..);
        let keep = passes.next().unwrap();
        let mean = passes.next().unwrap();
        let place = passes.next().unwrap();
        let gather = passes.next().unwrap();
        let raise = passes.next().unwrap();
        let air = passes.next().unwrap();
        let reflect = passes.next().unwrap();
        drop(passes);
        drop(guard);

        Ok(Self {
            device,
            sampler,
            cells_buffer,
            cells_alloc,
            points_buffer,
            points_alloc,
            ema_buffer,
            ema_memory,
            ema_ptr,
            dummy_depth,
            dummy_ready: false,
            dummy_trans,
            dummy_trans_ready: false,
            buffers_ready: false,
            need_ema_cell_clear: false,
            has_points: false,
            desc_pool,
            keep,
            mean,
            place,
            gather,
            raise,
            air,
            reflect,
        })
    }

    /// Reads the current `[r, g, b, initialized]` global temporal EMA radiance values
    /// from coherent host memory.
    pub fn read_ema(&self) -> [f32; 4] {
        // SAFETY: `ema_ptr` points to 64 bytes of persistently mapped HOST_COHERENT memory.
        unsafe {
            [
                std::ptr::read_volatile(self.ema_ptr),
                std::ptr::read_volatile(self.ema_ptr.add(1)),
                std::ptr::read_volatile(self.ema_ptr.add(2)),
                std::ptr::read_volatile(self.ema_ptr.add(3)),
            ]
        }
    }

    /// Resets the EMA initialized flag if the tracked scene radiance is effectively black
    /// (for example, when first sampled during a black fade-in), preventing the diffuse/air
    /// upper-bound clamp from locking subsequent bright frames near zero.
    pub fn reset_ema_if_black(&mut self, min_sum: f32) -> bool {
        let ema = self.read_ema();
        let sum = ema[0] + ema[1] + ema[2];
        if ema[3] >= 0.5 && (!sum.is_finite() || sum < min_sum) {
            // SAFETY: `ema_ptr` is persistently mapped HOST_COHERENT memory; `&mut self` ensures exclusive CPU access.
            unsafe {
                std::ptr::write_volatile(self.ema_ptr, 0.0);
                std::ptr::write_volatile(self.ema_ptr.add(1), 0.0);
                std::ptr::write_volatile(self.ema_ptr.add(2), 0.0);
                std::ptr::write_volatile(self.ema_ptr.add(3), 0.0);
            }
            self.need_ema_cell_clear = true;
            return true;
        }
        false
    }

    fn ensure_buffers_ready(&mut self, rec: &mut CommandRecorder<'_>) {
        let raw = &self.device.device;
        let cmd = rec.raw();
        if !self.buffers_ready {
            unsafe {
                raw.cmd_fill_buffer(cmd, self.cells_buffer, 0, CELL_BYTES, 0);
                raw.cmd_fill_buffer(cmd, self.points_buffer, 0, POINT_BYTES, 0);
            }
            rec.memory_barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            );
            self.buffers_ready = true;
            self.need_ema_cell_clear = false;
        } else if self.need_ema_cell_clear {
            unsafe {
                raw.cmd_fill_buffer(cmd, self.cells_buffer, EMA_CELL_OFFSET, 16, 0);
            }
            rec.memory_barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            );
            self.need_ema_cell_clear = false;
        }
    }

    fn ensure_dummy_depth(&mut self, rec: &mut CommandRecorder<'_>) -> vk::ImageView {
        if !self.dummy_ready {
            rec.image_barrier(
                self.dummy_depth.image,
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
            self.dummy_ready = true;
        }
        self.dummy_depth.view
    }

    fn ensure_dummy_trans(&mut self, rec: &mut CommandRecorder<'_>) -> vk::ImageView {
        if !self.dummy_trans_ready {
            rec.image_barrier(
                self.dummy_trans.image,
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
            self.dummy_trans_ready = true;
        }
        self.dummy_trans.view
    }

    /// Samples visible surface radiance (`SHADER_READ_ONLY_OPTIMAL`) into the 64x36 spatial
    /// cell grid and updates the guarded global temporal EMA.
    pub fn record_radiance_ema(
        &mut self,
        rec: &mut CommandRecorder<'_>,
        rad_view: vk::ImageView,
        follow: f32,
        max_sample: f32,
    ) {
        self.record_radiance_cells(rec, rad_view, follow, max_sample, false);
    }

    /// Samples visible surface radiance (`SHADER_READ_ONLY_OPTIMAL`) into the 64x36 spatial
    /// cell grid (`keep`) and reduces it into the global temporal EMA (`mean`).
    pub fn record_radiance_cells(
        &mut self,
        rec: &mut CommandRecorder<'_>,
        rad_view: vk::ImageView,
        follow: f32,
        max_sample: f32,
        once: bool,
    ) {
        self.ensure_buffers_ready(rec);

        let keep_set = self.keep.next_set();
        let img_info = [vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: rad_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }];
        let cells_info = [vk::DescriptorBufferInfo {
            buffer: self.cells_buffer,
            offset: 0,
            range: CELL_BYTES,
        }];
        let keep_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(keep_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&img_info),
            vk::WriteDescriptorSet::default()
                .dst_set(keep_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&cells_info),
        ];
        let keep_pc = [
            max_sample.max(0.1).to_bits(),
            if once { 1.0f32 } else { 0.0f32 }.to_bits(),
        ];

        let mean_set = self.mean.next_set();
        let ema_info = [vk::DescriptorBufferInfo {
            buffer: self.ema_buffer,
            offset: 0,
            range: 16,
        }];
        let mean_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(mean_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&cells_info),
            vk::WriteDescriptorSet::default()
                .dst_set(mean_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&ema_info),
        ];
        let mean_pc = [follow.clamp(0.0, 1.0).to_bits(), MIN_EMA_INIT_SUM.to_bits()];

        let raw = &self.device.device;
        let cmd = rec.raw();
        unsafe {
            raw.update_descriptor_sets(&keep_writes, &[]);
            raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.keep.pipeline);
            raw.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.keep.layout,
                0,
                &[keep_set],
                &[],
            );
            raw.cmd_push_constants(
                cmd,
                self.keep.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                std::slice::from_raw_parts(
                    keep_pc.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(&keep_pc),
                ),
            );
            raw.cmd_dispatch(cmd, CX / 8, CY / 4, 1);
        }
        rec.memory_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );
        unsafe {
            raw.update_descriptor_sets(&mean_writes, &[]);
            raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.mean.pipeline);
            raw.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.mean.layout,
                0,
                &[mean_set],
                &[],
            );
            raw.cmd_push_constants(
                cmd,
                self.mean.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                std::slice::from_raw_parts(
                    mean_pc.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(&mean_pc),
                ),
            );
            raw.cmd_dispatch(cmd, 1, 1, 1);
        }
        rec.invalidate_external_bindings();
        rec.memory_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );
    }

    /// Runs spatial `place` + `gather` (when depth is available) followed by directional SH
    /// `raise` on diffuse indirect light (`R32_UINT` packed RGB9E5 in `GENERAL` layout).
    #[allow(clippy::too_many_arguments)]
    pub fn record_resolve_diffuse(
        &mut self,
        rec: &mut CommandRecorder<'_>,
        light_view: vk::ImageView,
        depth_view: Option<vk::ImageView>,
        width: u32,
        height: u32,
        level: f32,
        most: f32,
        strength: f32,
        near_plane: f32,
    ) {
        self.record_resolve_diffuse_ex(
            rec,
            light_view,
            depth_view,
            width,
            height,
            level,
            most,
            strength,
            DEFAULT_RADIUS,
            near_plane,
            DEFAULT_TAN_Y,
            false,
        );
    }

    /// Full parameterized spatial diffuse indirect-light resolve (`place` -> `gather` -> `raise`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_resolve_diffuse_ex(
        &mut self,
        rec: &mut CommandRecorder<'_>,
        light_view: vk::ImageView,
        depth_view: Option<vk::ImageView>,
        width: u32,
        height: u32,
        level: f32,
        most: f32,
        strength: f32,
        radius: f32,
        near_plane: f32,
        tan_y: f32,
        once: bool,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        self.ensure_buffers_ready(rec);

        let cells_info = [vk::DescriptorBufferInfo {
            buffer: self.cells_buffer,
            offset: 0,
            range: CELL_BYTES,
        }];
        let points_info = [vk::DescriptorBufferInfo {
            buffer: self.points_buffer,
            offset: 0,
            range: POINT_BYTES,
        }];

        let (dview, has_depth, eff_strength) = if let Some(dv) = depth_view {
            let depth_info = [vk::DescriptorImageInfo {
                sampler: self.sampler,
                image_view: dv,
                image_layout: vk::ImageLayout::READ_ONLY_OPTIMAL,
            }];
            let pg_pc = [width, height, near_plane.to_bits(), tan_y.to_bits()];

            let place_set = self.place.next_set();
            let place_writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(place_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&depth_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(place_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&cells_info),
            ];

            let gather_set = self.gather.next_set();
            let gather_writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(gather_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&depth_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(gather_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&cells_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(gather_set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&points_info),
            ];

            let raw = &self.device.device;
            let cmd = rec.raw();
            unsafe {
                raw.update_descriptor_sets(&place_writes, &[]);
                raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.place.pipeline);
                raw.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.place.layout,
                    0,
                    &[place_set],
                    &[],
                );
                raw.cmd_push_constants(
                    cmd,
                    self.place.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    std::slice::from_raw_parts(
                        pg_pc.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(&pg_pc),
                    ),
                );
                raw.cmd_dispatch(cmd, CX / 8, CY / 4, 1);
            }
            rec.memory_barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
            unsafe {
                raw.update_descriptor_sets(&gather_writes, &[]);
                raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.gather.pipeline);
                raw.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gather.layout,
                    0,
                    &[gather_set],
                    &[],
                );
                raw.cmd_push_constants(
                    cmd,
                    self.gather.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    std::slice::from_raw_parts(
                        pg_pc.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(&pg_pc),
                    ),
                );
                raw.cmd_dispatch(cmd, PX / 16, PY / 2, 1);
            }
            rec.memory_barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
            self.has_points = true;
            (dv, 1u32, strength)
        } else {
            let dummy = self.ensure_dummy_depth(rec);
            (dummy, 0u32, 0.0)
        };

        let raise_set = self.raise.next_set();
        let light_info = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: light_view,
            image_layout: vk::ImageLayout::GENERAL,
        }];
        let depth_info = [vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: dview,
            image_layout: vk::ImageLayout::READ_ONLY_OPTIMAL,
        }];
        let raise_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(raise_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&light_info),
            vk::WriteDescriptorSet::default()
                .dst_set(raise_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&depth_info),
            vk::WriteDescriptorSet::default()
                .dst_set(raise_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&cells_info),
            vk::WriteDescriptorSet::default()
                .dst_set(raise_set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&points_info),
        ];
        let raise_pc = [
            width,
            height,
            level.to_bits(),
            most.to_bits(),
            eff_strength.to_bits(),
            radius.max(0.05).to_bits(),
            near_plane.to_bits(),
            tan_y.to_bits(),
            if once { 1.0f32 } else { 0.0f32 }.to_bits(),
            has_depth,
        ];
        let raw = &self.device.device;
        let cmd = rec.raw();
        unsafe {
            raw.update_descriptor_sets(&raise_writes, &[]);
            raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.raise.pipeline);
            raw.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.raise.layout,
                0,
                &[raise_set],
                &[],
            );
            raw.cmd_push_constants(
                cmd,
                self.raise.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                std::slice::from_raw_parts(
                    raise_pc.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(&raise_pc),
                ),
            );
            raw.cmd_dispatch(cmd, width.div_ceil(8), height.div_ceil(8), 1);
        }
        rec.invalidate_external_bindings();
        rec.memory_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        );
    }

    /// Bounds 3D volumetric air inscattering (`GENERAL` layout) using depth-interpolated
    /// global EMA and local 160x90 spatial SH point luminance without a transmittance volume.
    pub fn record_clamp_air(
        &mut self,
        rec: &mut CommandRecorder<'_>,
        air_view: vk::ImageView,
        width: u32,
        height: u32,
        depth: u32,
        air_mult: f32,
    ) {
        self.record_clamp_air_with_trans(rec, air_view, None, width, height, depth, air_mult);
    }

    /// Bounds 3D volumetric air inscattering (`GENERAL` layout) using the physical
    /// radiative-transfer upper bound `(1 - T) * L_env` when a matching 3D transmittance
    /// texture (`SHADER_READ_ONLY_OPTIMAL`) is supplied, or a smooth `far^2` ramp otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn record_clamp_air_with_trans(
        &mut self,
        rec: &mut CommandRecorder<'_>,
        air_view: vk::ImageView,
        trans_view: Option<vk::ImageView>,
        width: u32,
        height: u32,
        depth: u32,
        air_mult: f32,
    ) {
        if width == 0 || height == 0 || depth == 0 {
            return;
        }
        self.ensure_buffers_ready(rec);

        let (tview, has_trans) = if let Some(tv) = trans_view {
            (tv, 1u32)
        } else {
            (self.ensure_dummy_trans(rec), 0u32)
        };

        let set = self.air.next_set();
        let air_info = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: air_view,
            image_layout: vk::ImageLayout::GENERAL,
        }];
        let trans_info = [vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: tview,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }];
        let cells_info = [vk::DescriptorBufferInfo {
            buffer: self.cells_buffer,
            offset: 0,
            range: CELL_BYTES,
        }];
        let points_info = [vk::DescriptorBufferInfo {
            buffer: self.points_buffer,
            offset: 0,
            range: POINT_BYTES,
        }];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&air_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&cells_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&points_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&trans_info),
        ];
        let pc = [
            width,
            height,
            depth,
            air_mult.to_bits(),
            u32::from(self.has_points),
            has_trans,
        ];
        let raw = &self.device.device;
        let cmd = rec.raw();
        unsafe {
            raw.update_descriptor_sets(&writes, &[]);
            raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.air.pipeline);
            raw.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.air.layout,
                0,
                &[set],
                &[],
            );
            raw.cmd_push_constants(
                cmd,
                self.air.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                std::slice::from_raw_parts(pc.as_ptr().cast::<u8>(), std::mem::size_of_val(&pc)),
            );
            raw.cmd_dispatch(cmd, width.div_ceil(8), height.div_ceil(8), depth.div_ceil(2));
        }
        rec.invalidate_external_bindings();
        rec.memory_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        );
    }

    /// Bounds 2D missed-ray specular reflection light (`GENERAL` layout) without a depth buffer
    /// using the gathered 160x90 spatial points and global EMA.
    pub fn record_clamp_specular(
        &mut self,
        rec: &mut CommandRecorder<'_>,
        refl_view: vk::ImageView,
        width: u32,
        height: u32,
        level: f32,
        sky_keep: f32,
    ) {
        self.record_reflect_specular(
            rec,
            refl_view,
            None,
            width,
            height,
            0,
            0,
            level,
            sky_keep,
            0.15,
            DEFAULT_TAN_Y,
        );
    }

    /// Resolves 2D missed-ray specular reflection light (`GENERAL` layout) along the surface
    /// reflected view direction using 160x90 directional SH points (falling back to local point
    /// mean or global EMA when depth is unavailable).
    #[allow(clippy::too_many_arguments)]
    pub fn record_reflect_specular(
        &mut self,
        rec: &mut CommandRecorder<'_>,
        refl_view: vk::ImageView,
        depth_view: Option<vk::ImageView>,
        width: u32,
        height: u32,
        depth_w: u32,
        depth_h: u32,
        level: f32,
        sky_keep: f32,
        near_plane: f32,
        tan_y: f32,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        self.ensure_buffers_ready(rec);

        let (dview, has_depth, dw, dh) = if let Some(dv) = depth_view
            && depth_w > 0
            && depth_h > 0
        {
            (dv, 1u32, depth_w, depth_h)
        } else {
            let dummy = self.ensure_dummy_depth(rec);
            (dummy, 0u32, width, height)
        };

        let set = self.reflect.next_set();
        let refl_info = [vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: refl_view,
            image_layout: vk::ImageLayout::GENERAL,
        }];
        let depth_info = [vk::DescriptorImageInfo {
            sampler: self.sampler,
            image_view: dview,
            image_layout: vk::ImageLayout::READ_ONLY_OPTIMAL,
        }];
        let cells_info = [vk::DescriptorBufferInfo {
            buffer: self.cells_buffer,
            offset: 0,
            range: CELL_BYTES,
        }];
        let points_info = [vk::DescriptorBufferInfo {
            buffer: self.points_buffer,
            offset: 0,
            range: POINT_BYTES,
        }];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&refl_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&depth_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&cells_info),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&points_info),
        ];
        let pc = [
            width,
            height,
            dw,
            dh,
            level.to_bits(),
            sky_keep.to_bits(),
            near_plane.to_bits(),
            tan_y.to_bits(),
            has_depth,
            u32::from(self.has_points),
        ];
        let raw = &self.device.device;
        let cmd = rec.raw();
        unsafe {
            raw.update_descriptor_sets(&writes, &[]);
            raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.reflect.pipeline);
            raw.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.reflect.layout,
                0,
                &[set],
                &[],
            );
            raw.cmd_push_constants(
                cmd,
                self.reflect.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                std::slice::from_raw_parts(pc.as_ptr().cast::<u8>(), std::mem::size_of_val(&pc)),
            );
            raw.cmd_dispatch(cmd, width.div_ceil(8), height.div_ceil(8), 1);
        }
        rec.invalidate_external_bindings();
        rec.memory_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        );
    }
}

impl Drop for IndirectLightFilter {
    fn drop(&mut self) {
        let raw = &self.device.device;
        unsafe {
            for p in [
                &self.keep,
                &self.mean,
                &self.place,
                &self.gather,
                &self.raise,
                &self.air,
                &self.reflect,
            ] {
                raw.destroy_pipeline(p.pipeline, None);
                raw.destroy_pipeline_layout(p.layout, None);
                raw.destroy_descriptor_set_layout(p.dsl, None);
            }
            raw.destroy_descriptor_pool(self.desc_pool, None);
            raw.unmap_memory(self.ema_memory);
            raw.destroy_buffer(self.ema_buffer, None);
            raw.free_memory(self.ema_memory, None);
            raw.destroy_buffer(self.points_buffer, None);
            self.device.vram.free(raw, self.points_alloc);
            raw.destroy_buffer(self.cells_buffer, None);
            self.device.vram.free(raw, self.cells_alloc);
            raw.destroy_sampler(self.sampler, None);
        }
    }
}

fn create_device_storage_buffer(
    device: &VulkanDevice,
    size: u64,
) -> Result<(vk::Buffer, VramAllocation)> {
    let raw = &device.device;
    let buf_info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { raw.create_buffer(&buf_info, None) }.context("vkCreateBuffer")?;
    let req = unsafe { raw.get_buffer_memory_requirements(buffer) };
    let Some(mem_type) = device
        .find_device_local_memory_type(req.memory_type_bits)
        .or_else(|| device.find_host_memory_type(req.memory_type_bits))
    else {
        unsafe { raw.destroy_buffer(buffer, None) };
        anyhow::bail!("no suitable memory type for IndirectLightFilter storage buffer");
    };
    let alloc = match device.vram.allocate(raw, mem_type, req.size, req.alignment) {
        Ok(a) => a,
        Err(primary_err) => {
            if let Some(fallback_type) = device
                .find_host_memory_type(req.memory_type_bits)
                .filter(|&ft| ft != mem_type)
                && let Ok(a) = device
                    .vram
                    .allocate(raw, fallback_type, req.size, req.alignment)
            {
                a
            } else {
                unsafe { raw.destroy_buffer(buffer, None) };
                return Err(primary_err);
            }
        }
    };
    if let Err(e) = unsafe { raw.bind_buffer_memory(buffer, alloc.memory, alloc.offset) } {
        unsafe { raw.destroy_buffer(buffer, None) };
        device.vram.free(raw, alloc);
        return Err(e).context("vkBindBufferMemory");
    }
    Ok((buffer, alloc))
}

fn binding(slot: u32, ty: vk::DescriptorType) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(slot)
        .descriptor_type(ty)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
}

fn build_pass(
    raw: &ash::Device,
    pool: vk::DescriptorPool,
    bindings: &[vk::DescriptorSetLayoutBinding<'_>],
    push_bytes: u32,
    spv: &[u32],
) -> Result<ComputePass> {
    let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
    let dsl = unsafe { raw.create_descriptor_set_layout(&dsl_info, None) }
        .context("vkCreateDescriptorSetLayout")?;

    let pc_ranges = [vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        offset: 0,
        size: push_bytes,
    }];
    let set_layouts = [dsl];
    let pl_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&pc_ranges);
    let layout = match unsafe { raw.create_pipeline_layout(&pl_info, None) } {
        Ok(l) => l,
        Err(e) => {
            unsafe { raw.destroy_descriptor_set_layout(dsl, None) };
            return Err(e).context("vkCreatePipelineLayout");
        }
    };

    let module = match unsafe {
        raw.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spv), None)
    } {
        Ok(m) => m,
        Err(e) => {
            unsafe {
                raw.destroy_pipeline_layout(layout, None);
                raw.destroy_descriptor_set_layout(dsl, None);
            }
            return Err(e).context("vkCreateShaderModule");
        }
    };
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let cp_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let res = unsafe { raw.create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None) };
    unsafe {
        raw.destroy_shader_module(module, None);
    }
    let pipeline = match res {
        Ok(pipelines) => pipelines[0],
        Err((_, e)) => {
            unsafe {
                raw.destroy_pipeline_layout(layout, None);
                raw.destroy_descriptor_set_layout(dsl, None);
            }
            return Err(anyhow::anyhow!("vkCreateComputePipelines: {e}"));
        }
    };

    let alloc_layouts = vec![dsl; RING_SETS];
    let alloc_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&alloc_layouts);
    let sets = match unsafe { raw.allocate_descriptor_sets(&alloc_info) } {
        Ok(s) => s,
        Err(e) => {
            unsafe {
                raw.destroy_pipeline(pipeline, None);
                raw.destroy_pipeline_layout(layout, None);
                raw.destroy_descriptor_set_layout(dsl, None);
            }
            return Err(e).context("vkAllocateDescriptorSets");
        }
    };

    Ok(ComputePass {
        dsl,
        layout,
        pipeline,
        sets,
        cursor: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn indirect_light_filter_suballocates_buffers_via_vram_allocator_and_frees_on_drop() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        assert_eq!(dev.vram.stats().live_allocations, 0);

        let filter = IndirectLightFilter::new(dev.clone()).expect("IndirectLightFilter::new");
        let stats_live = dev.vram.stats();
        // cells_buffer + points_buffer + dummy_depth + dummy_trans all sub-allocated in VramAllocator.
        assert_eq!(stats_live.live_allocations, 4);
        assert_eq!(stats_live.block_count, 1);
        assert!(stats_live.used_bytes >= CELL_BYTES + POINT_BYTES);

        drop(filter);
        let stats_after = dev.vram.stats();
        assert_eq!(stats_after.live_allocations, 0);
        assert_eq!(stats_after.used_bytes, 0);
    }

    #[test]
    fn indirect_light_filter_falls_back_to_host_memory_when_device_local_is_in_oom_cooldown() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        // Trip OOM cooldown on all DEVICE_LOCAL memory types so cells/points/dummies must spill
        // cleanly to HOST_VISIBLE memory with zero retry stalls and zero OOM failures.
        for i in 0..dev.memory_properties.memory_type_count {
            if dev.memory_properties.memory_types[i as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            {
                dev.vram.set_oom_cooldown_for_test(i, Duration::from_secs(5));
            }
        }
        let t0 = Instant::now();
        let filter = IndirectLightFilter::new(dev.clone())
            .expect("IndirectLightFilter::new must succeed via HOST_VISIBLE fallback during DEVICE_LOCAL OOM");
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "HOST_VISIBLE fallback during OOM cooldown must not stall, took {:?}",
            t0.elapsed()
        );
        assert_eq!(dev.vram.stats().live_allocations, 4);
        // Because all 4 allocations spilled to HOST_VISIBLE (non-DEVICE_LOCAL), DEVICE_LOCAL free bytes stay 0.
        assert_eq!(dev.device_local_vram_free_bytes(), 0);

        drop(filter);
        assert_eq!(dev.vram.stats().live_allocations, 0);
        assert_eq!(dev.vram.stats().used_bytes, 0);
    }
}
