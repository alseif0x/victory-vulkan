//! Native Vulkan hardware ray tracing engine (`VK_KHR_acceleration_structure`
//! + `VK_KHR_ray_query`).
//!
//! Provides BLAS (triangle & procedural AABB) and TLAS allocation, build,
//! update, clone, compaction, scratch-ring management, and binary-exact
//! 64-byte `VkAccelerationStructureInstanceKHR` packing (identical to
//! `D3D12_RAYTRACING_INSTANCE_DESC`).

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::cmd::{CommandRecorder, CommandRing};
use crate::device::VulkanDevice;

/// Required byte alignment for `VkAccelerationStructureKHR` storage buffers
/// (`VK_KHR_acceleration_structure` / `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT`).
pub const AS_STORAGE_ALIGN: u64 = 256;

/// Device-addressable GPU buffer used for acceleration structure storage,
/// build scratch memory, or instance/geometry staging.
pub struct RtBuffer {
    dev: Arc<VulkanDevice>,
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub device_address: vk::DeviceAddress,
    pub size: u64,
    pub mapped: *mut u8,
}

// SAFETY: GPU buffer handle and mapped pointer remain valid for `RtBuffer`'s lifetime.
unsafe impl Send for RtBuffer {}
unsafe impl Sync for RtBuffer {}

impl RtBuffer {
    /// Allocates a `DEVICE_LOCAL` BDA buffer (not host-mapped).
    pub fn new_device_local(
        dev: Arc<VulkanDevice>,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self> {
        Self::alloc(dev, size, usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS, false)
    }

    /// Allocates a persistently mapped `HOST_VISIBLE | HOST_COHERENT` BDA buffer.
    pub fn new_host_visible(
        dev: Arc<VulkanDevice>,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self> {
        Self::alloc(dev, size, usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS, true)
    }

    fn alloc(
        dev: Arc<VulkanDevice>,
        size: u64,
        usage: vk::BufferUsageFlags,
        host_visible: bool,
    ) -> Result<Self> {
        let alloc_size = size.max(AS_STORAGE_ALIGN);
        let buf_info = vk::BufferCreateInfo::default()
            .size(alloc_size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe {
            dev.device
                .create_buffer(&buf_info, None)
                .context("vkCreateBuffer(RtBuffer) failed")?
        };
        let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
        let mem_type = if host_visible {
            dev.find_host_visible_coherent_memory_type(req.memory_type_bits)
        } else {
            dev.find_device_local_memory_type(req.memory_type_bits)
        };
        let Some(mem_type) = mem_type else {
            unsafe { dev.device.destroy_buffer(buffer, None) };
            bail!("No suitable Vulkan memory type for RtBuffer (host_visible={host_visible})");
        };
        let mut flags_info = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type)
            .push_next(&mut flags_info);
        let memory = match unsafe { dev.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { dev.device.destroy_buffer(buffer, None) };
                return Err(e).context("vkAllocateMemory(RtBuffer) failed");
            }
        };
        if let Err(e) = unsafe { dev.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                dev.device.destroy_buffer(buffer, None);
                dev.device.free_memory(memory, None);
            }
            return Err(e).context("vkBindBufferMemory(RtBuffer) failed");
        }
        let mapped = if host_visible {
            match unsafe {
                dev.device
                    .map_memory(memory, 0, alloc_size, vk::MemoryMapFlags::empty())
            } {
                Ok(p) => p.cast::<u8>(),
                Err(e) => {
                    unsafe {
                        dev.device.destroy_buffer(buffer, None);
                        dev.device.free_memory(memory, None);
                    }
                    return Err(e).context("vkMapMemory(RtBuffer) failed");
                }
            }
        } else {
            std::ptr::null_mut()
        };
        let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let device_address = unsafe { dev.device.get_buffer_device_address(&bda_info) };
        Ok(Self {
            dev,
            buffer,
            memory,
            device_address,
            size: alloc_size,
            mapped,
        })
    }

    /// Copies `bytes` into this host-visible buffer at `byte_offset`.
    pub fn write_bytes(&self, byte_offset: usize, bytes: &[u8]) -> Result<()> {
        if self.mapped.is_null() {
            bail!("RtBuffer is not host-visible");
        }
        if byte_offset.saturating_add(bytes.len()) > self.size as usize {
            bail!(
                "RtBuffer write out of bounds: offset={byte_offset} len={} size={}",
                bytes.len(),
                self.size
            );
        }
        // SAFETY: bounds checked above against persistently mapped HOST_COHERENT memory.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.mapped.add(byte_offset), bytes.len());
        }
        Ok(())
    }
}

impl Drop for RtBuffer {
    fn drop(&mut self) {
        unsafe {
            if !self.mapped.is_null() {
                self.dev.device.unmap_memory(self.memory);
            }
            self.dev.device.destroy_buffer(self.buffer, None);
            self.dev.device.free_memory(self.memory, None);
        }
    }
}

/// Owned `VkAccelerationStructureKHR` (BLAS or TLAS) with its backing `DEVICE_LOCAL`
/// storage buffer and 64-bit GPU device address.
pub struct AccelerationStructure {
    dev: Arc<VulkanDevice>,
    pub handle: vk::AccelerationStructureKHR,
    pub device_address: vk::DeviceAddress,
    pub size: u64,
    pub ty: vk::AccelerationStructureTypeKHR,
    pub storage: RtBuffer,
}

unsafe impl Send for AccelerationStructure {}
unsafe impl Sync for AccelerationStructure {}

impl Drop for AccelerationStructure {
    fn drop(&mut self) {
        if let Some(ext_as) = self.dev.ext_acceleration_structure.as_ref() {
            unsafe { ext_as.destroy_acceleration_structure(self.handle, None) };
        }
    }
}

/// Triangle geometry input for BLAS size queries and builds.
#[derive(Clone, Copy, Debug)]
pub struct TriangleGeometryDesc {
    pub vertex_format: vk::Format,
    pub vertex_bda: vk::DeviceAddress,
    pub vertex_stride: u64,
    pub max_vertex: u32,
    pub index_type: vk::IndexType,
    pub index_bda: vk::DeviceAddress,
    pub transform_bda: vk::DeviceAddress,
    pub primitive_count: u32,
    pub opaque: bool,
}

/// Procedural AABB geometry input for BLAS builds (e.g. procedural veto boxes).
#[derive(Clone, Copy, Debug)]
pub struct AabbGeometryDesc {
    pub aabb_bda: vk::DeviceAddress,
    pub stride: u64,
    pub primitive_count: u32,
    pub opaque: bool,
}

/// Acceleration structure prebuild memory requirements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildSizes {
    pub acceleration_structure_size: u64,
    pub build_scratch_size: u64,
    pub update_scratch_size: u64,
}

/// Reusable `DEVICE_LOCAL` bump-allocated scratch buffer aligned to
/// `minAccelerationStructureScratchOffsetAlignment`.
pub struct RtScratchRing {
    buf: RtBuffer,
    align: u64,
    cursor: u64,
}

impl RtScratchRing {
    pub fn new(dev: Arc<VulkanDevice>, capacity_bytes: u64) -> Result<Self> {
        let align = u64::from(dev.caps.min_acceleration_structure_scratch_offset_alignment).max(256);
        let cap = capacity_bytes.max(align).next_multiple_of(align);
        let buf = RtBuffer::new_device_local(
            dev,
            cap,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        Ok(Self {
            buf,
            align,
            cursor: 0,
        })
    }

    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    pub fn capacity(&self) -> u64 {
        self.buf.size
    }

    /// Allocates `size` scratch bytes aligned to `minAccelerationStructureScratchOffsetAlignment`.
    pub fn alloc(&mut self, size: u64) -> Option<vk::DeviceAddress> {
        let aligned = self.cursor.next_multiple_of(self.align);
        let req = size.max(self.align);
        if aligned.saturating_add(req) > self.buf.size {
            return None;
        }
        self.cursor = aligned + req;
        Some(self.buf.device_address + aligned)
    }
}

/// Packs one 64-byte `VkAccelerationStructureInstanceKHR` (binary-identical to
/// `D3D12_RAYTRACING_INSTANCE_DESC`).
pub fn pack_instance_desc(
    transform_3x4: [[f32; 4]; 3],
    custom_index: u32,
    mask: u8,
    sbt_offset: u32,
    flags: vk::GeometryInstanceFlagsKHR,
    blas_bda: vk::DeviceAddress,
) -> vk::AccelerationStructureInstanceKHR {
    const _: () = assert!(std::mem::size_of::<vk::AccelerationStructureInstanceKHR>() == 64);
    let mut matrix = [0.0f32; 12];
    matrix[0..4].copy_from_slice(&transform_3x4[0]);
    matrix[4..8].copy_from_slice(&transform_3x4[1]);
    matrix[8..12].copy_from_slice(&transform_3x4[2]);
    vk::AccelerationStructureInstanceKHR {
        transform: vk::TransformMatrixKHR { matrix },
        instance_custom_index_and_mask: vk::Packed24_8::new(custom_index & 0x00FF_FFFF, mask),
        instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
            sbt_offset & 0x00FF_FFFF,
            flags.as_raw() as u8,
        ),
        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
            device_handle: blas_bda,
        },
    }
}

/// Native Vulkan hardware RT acceleration structure builder/copier.
pub struct VulkanRtEngine {
    dev: Arc<VulkanDevice>,
}

impl VulkanRtEngine {
    pub fn new(dev: Arc<VulkanDevice>) -> Result<Self> {
        if !dev.caps.has_acceleration_structure || dev.ext_acceleration_structure.is_none() {
            bail!(
                "GPU '{}' does not support VK_KHR_acceleration_structure",
                dev.caps.device_name
            );
        }
        Ok(Self { dev })
    }

    #[inline]
    fn ext(&self) -> &ash::khr::acceleration_structure::Device {
        self.dev
            .ext_acceleration_structure
            .as_ref()
            .expect("validated in VulkanRtEngine::new")
    }

    pub fn supports_ray_query(&self) -> bool {
        self.dev.caps.has_ray_query
    }

    fn build_tri_vk_geoms(
        geoms: &[TriangleGeometryDesc],
    ) -> (Vec<vk::AccelerationStructureGeometryKHR<'static>>, Vec<u32>) {
        let mut vk_geoms = Vec::with_capacity(geoms.len());
        let mut prim_counts = Vec::with_capacity(geoms.len());
        for g in geoms {
            let tri = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(g.vertex_format)
                .vertex_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: g.vertex_bda,
                })
                .vertex_stride(g.vertex_stride)
                .max_vertex(g.max_vertex)
                .index_type(g.index_type)
                .index_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: if g.index_type == vk::IndexType::NONE_KHR {
                        0
                    } else {
                        g.index_bda
                    },
                })
                .transform_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: g.transform_bda,
                });
            let flags = if g.opaque {
                vk::GeometryFlagsKHR::OPAQUE
            } else {
                vk::GeometryFlagsKHR::empty()
            };
            vk_geoms.push(
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                    .flags(flags)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: tri }),
            );
            prim_counts.push(g.primitive_count);
        }
        (vk_geoms, prim_counts)
    }

    fn build_aabb_vk_geoms(
        geoms: &[AabbGeometryDesc],
    ) -> (Vec<vk::AccelerationStructureGeometryKHR<'static>>, Vec<u32>) {
        let mut vk_geoms = Vec::with_capacity(geoms.len());
        let mut prim_counts = Vec::with_capacity(geoms.len());
        for g in geoms {
            let aabbs = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: g.aabb_bda,
                })
                .stride(g.stride);
            let flags = if g.opaque {
                vk::GeometryFlagsKHR::OPAQUE
            } else {
                vk::GeometryFlagsKHR::empty()
            };
            vk_geoms.push(
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::AABBS)
                    .flags(flags)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs }),
            );
            prim_counts.push(g.primitive_count);
        }
        (vk_geoms, prim_counts)
    }

    pub fn query_blas_triangle_sizes(
        &self,
        geoms: &[TriangleGeometryDesc],
        flags: vk::BuildAccelerationStructureFlagsKHR,
    ) -> Result<BuildSizes> {
        let (vk_geoms, prim_counts) = Self::build_tri_vk_geoms(geoms);
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(flags)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&vk_geoms);
        let mut out = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            self.ext().get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &prim_counts,
                &mut out,
            );
        }
        Ok(BuildSizes {
            acceleration_structure_size: out.acceleration_structure_size,
            build_scratch_size: out.build_scratch_size,
            update_scratch_size: out.update_scratch_size,
        })
    }

    pub fn query_blas_aabb_sizes(
        &self,
        geoms: &[AabbGeometryDesc],
        flags: vk::BuildAccelerationStructureFlagsKHR,
    ) -> Result<BuildSizes> {
        let (vk_geoms, prim_counts) = Self::build_aabb_vk_geoms(geoms);
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(flags)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&vk_geoms);
        let mut out = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            self.ext().get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &prim_counts,
                &mut out,
            );
        }
        Ok(BuildSizes {
            acceleration_structure_size: out.acceleration_structure_size,
            build_scratch_size: out.build_scratch_size,
            update_scratch_size: out.update_scratch_size,
        })
    }

    pub fn query_tlas_sizes(
        &self,
        max_instances: u32,
        flags: vk::BuildAccelerationStructureFlagsKHR,
    ) -> Result<BuildSizes> {
        let instances = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false);
        let geom = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR { instances });
        let geoms = [geom];
        let prim_counts = [max_instances];
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(flags)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geoms);
        let mut out = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            self.ext().get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &build_info,
                &prim_counts,
                &mut out,
            );
        }
        Ok(BuildSizes {
            acceleration_structure_size: out.acceleration_structure_size,
            build_scratch_size: out.build_scratch_size,
            update_scratch_size: out.update_scratch_size,
        })
    }

    fn create_as(
        &self,
        ty: vk::AccelerationStructureTypeKHR,
        size: u64,
    ) -> Result<AccelerationStructure> {
        let aligned_size = size.max(AS_STORAGE_ALIGN).next_multiple_of(AS_STORAGE_ALIGN);
        let storage = RtBuffer::new_device_local(
            self.dev.clone(),
            aligned_size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
        )?;
        let create_info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(storage.buffer)
            .offset(0)
            .size(aligned_size)
            .ty(ty);
        let handle = unsafe {
            self.ext()
                .create_acceleration_structure(&create_info, None)
                .context("vkCreateAccelerationStructureKHR failed")?
        };
        let addr_info =
            vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle);
        let device_address = unsafe { self.ext().get_acceleration_structure_device_address(&addr_info) };
        Ok(AccelerationStructure {
            dev: self.dev.clone(),
            handle,
            device_address,
            size: aligned_size,
            ty,
            storage,
        })
    }

    pub fn create_blas(&self, size: u64) -> Result<AccelerationStructure> {
        self.create_as(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL, size)
    }

    pub fn create_tlas(&self, size: u64) -> Result<AccelerationStructure> {
        self.create_as(vk::AccelerationStructureTypeKHR::TOP_LEVEL, size)
    }

    pub fn cmd_build_blas_triangles(
        &self,
        rec: &mut CommandRecorder<'_>,
        dst: &AccelerationStructure,
        src_update: Option<&AccelerationStructure>,
        geoms: &[TriangleGeometryDesc],
        scratch_bda: vk::DeviceAddress,
        flags: vk::BuildAccelerationStructureFlagsKHR,
    ) {
        let (vk_geoms, prim_counts) = Self::build_tri_vk_geoms(geoms);
        let ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR> = prim_counts
            .iter()
            .map(|&n| {
                vk::AccelerationStructureBuildRangeInfoKHR::default()
                    .primitive_count(n)
                    .primitive_offset(0)
                    .first_vertex(0)
                    .transform_offset(0)
            })
            .collect();
        let mut build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(flags)
            .mode(if src_update.is_some() {
                vk::BuildAccelerationStructureModeKHR::UPDATE
            } else {
                vk::BuildAccelerationStructureModeKHR::BUILD
            })
            .dst_acceleration_structure(dst.handle)
            .geometries(&vk_geoms)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_bda,
            });
        if let Some(src) = src_update {
            build_info = build_info.src_acceleration_structure(src.handle);
        }
        let infos = [build_info];
        let range_slices: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [&ranges];
        unsafe {
            self.ext()
                .cmd_build_acceleration_structures(rec.raw(), &infos, &range_slices);
        }
    }

    pub fn cmd_build_blas_aabbs(
        &self,
        rec: &mut CommandRecorder<'_>,
        dst: &AccelerationStructure,
        geoms: &[AabbGeometryDesc],
        scratch_bda: vk::DeviceAddress,
        flags: vk::BuildAccelerationStructureFlagsKHR,
    ) {
        let (vk_geoms, prim_counts) = Self::build_aabb_vk_geoms(geoms);
        let ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR> = prim_counts
            .iter()
            .map(|&n| {
                vk::AccelerationStructureBuildRangeInfoKHR::default()
                    .primitive_count(n)
                    .primitive_offset(0)
                    .first_vertex(0)
                    .transform_offset(0)
            })
            .collect();
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(flags)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .dst_acceleration_structure(dst.handle)
            .geometries(&vk_geoms)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_bda,
            });
        let infos = [build_info];
        let range_slices: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [&ranges];
        unsafe {
            self.ext()
                .cmd_build_acceleration_structures(rec.raw(), &infos, &range_slices);
        }
    }

    pub fn cmd_build_tlas(
        &self,
        rec: &mut CommandRecorder<'_>,
        dst: &AccelerationStructure,
        src_update: Option<&AccelerationStructure>,
        instances_bda: vk::DeviceAddress,
        instance_count: u32,
        scratch_bda: vk::DeviceAddress,
        flags: vk::BuildAccelerationStructureFlagsKHR,
    ) {
        let instances = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR {
                device_address: instances_bda,
            });
        let geom = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR { instances });
        let geoms = [geom];
        let mut build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(flags)
            .mode(if src_update.is_some() {
                vk::BuildAccelerationStructureModeKHR::UPDATE
            } else {
                vk::BuildAccelerationStructureModeKHR::BUILD
            })
            .dst_acceleration_structure(dst.handle)
            .geometries(&geoms)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_bda,
            });
        if let Some(src) = src_update {
            build_info = build_info.src_acceleration_structure(src.handle);
        }
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default()
            .primitive_count(instance_count)
            .primitive_offset(0)
            .first_vertex(0)
            .transform_offset(0)];
        let infos = [build_info];
        let range_slices: [&[vk::AccelerationStructureBuildRangeInfoKHR]; 1] = [&range];
        unsafe {
            self.ext()
                .cmd_build_acceleration_structures(rec.raw(), &infos, &range_slices);
        }
    }

    /// Clones or compacts an existing acceleration structure on GPU.
    pub fn cmd_copy(
        &self,
        rec: &mut CommandRecorder<'_>,
        src: &AccelerationStructure,
        dst: &AccelerationStructure,
        mode: vk::CopyAccelerationStructureModeKHR,
    ) {
        let info = vk::CopyAccelerationStructureInfoKHR::default()
            .src(src.handle)
            .dst(dst.handle)
            .mode(mode);
        unsafe {
            self.ext().cmd_copy_acceleration_structure(rec.raw(), &info);
        }
    }

    /// Synchronizes BLAS builds/copies before TLAS builds read them.
    pub fn cmd_barrier_build_to_build(rec: &mut CommandRecorder<'_>) {
        rec.memory_barrier(
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
        );
    }

    /// Synchronizes TLAS/BLAS builds before compute or graphics ray queries trace them.
    pub fn cmd_barrier_build_to_trace(rec: &mut CommandRecorder<'_>) {
        rec.memory_barrier(
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::SHADER_READ,
        );
    }

    /// Queries the exact compacted byte size of a BLAS built with `ALLOW_COMPACTION`.
    pub fn query_compacted_size(
        &self,
        ring: &mut CommandRing,
        src: &AccelerationStructure,
    ) -> Result<u64> {
        let pool_info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
            .query_count(1);
        let pool = unsafe {
            self.dev
                .device
                .create_query_pool(&pool_info, None)
                .context("vkCreateQueryPool(AS_COMPACTED_SIZE) failed")?
        };
        let res = (|| -> Result<u64> {
            let rec = ring.begin()?;
            let raw = rec.raw();
            unsafe {
                self.dev.device.cmd_reset_query_pool(raw, pool, 0, 1);
                self.ext().cmd_write_acceleration_structures_properties(
                    raw,
                    &[src.handle],
                    vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                    pool,
                    0,
                );
            }
            rec.submit_and_wait()?;
            let mut size = [0u64; 1];
            unsafe {
                self.dev
                    .device
                    .get_query_pool_results(
                        pool,
                        0,
                        &mut size,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    )
                    .context("vkGetQueryPoolResults(AS_COMPACTED_SIZE) failed")?;
            }
            Ok(size[0])
        })();
        unsafe { self.dev.device.destroy_query_pool(pool, None) };
        res
    }
}
