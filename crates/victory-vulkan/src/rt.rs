//! Native Vulkan hardware ray tracing engine (`VK_KHR_acceleration_structure`
//! + `VK_KHR_ray_query`).
//!
//! Provides BLAS (triangle & procedural AABB) and TLAS allocation, build,
//! update, clone, compaction, scratch-ring management, and binary-exact
//! 64-byte `VkAccelerationStructureInstanceKHR` packing (identical to
//! `D3D12_RAYTRACING_INSTANCE_DESC`).

use std::cell::RefCell;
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

    /// Allocates a `DEVICE_LOCAL` pool buffer suitable for sub-allocating many
    /// [`PooledAccelerationStructure`] handles via [`VulkanRtEngine::create_as_in_buffer`].
    ///
    /// Uses `ACCELERATION_STRUCTURE_STORAGE_KHR | SHADER_DEVICE_ADDRESS` and rounds
    /// `size_bytes` up to [`AS_STORAGE_ALIGN`] (256 bytes).
    pub fn new_as_pool(dev: Arc<VulkanDevice>, size_bytes: u64) -> Result<Self> {
        let aligned = size_bytes
            .max(AS_STORAGE_ALIGN)
            .next_multiple_of(AS_STORAGE_ALIGN);
        Self::new_device_local(
            dev,
            aligned,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR,
        )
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
        let mut memory_res = Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        for attempt in 0..8 {
            if attempt > 0 {
                std::thread::sleep(std::time::Duration::from_millis(15));
            }
            memory_res = unsafe { dev.device.allocate_memory(&alloc_info, None) };
            if memory_res != Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY) {
                break;
            }
        }
        let memory = match memory_res {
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
        crate::addresses::note(device_address, alloc_size, "ray tracing buffer");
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
        crate::addresses::gone(self.device_address);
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

/// `VkAccelerationStructureKHR` sub-allocated inside a caller-owned pool `VkBuffer`
/// (e.g. a 64 MiB [`RtBuffer::new_as_pool`]).
///
/// Dropping destroys **only** the `VkAccelerationStructureKHR` handle; the backing
/// pool buffer remains owned by the caller.
pub struct PooledAccelerationStructure {
    dev: Arc<VulkanDevice>,
    pub handle: vk::AccelerationStructureKHR,
    pub device_address: vk::DeviceAddress,
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub size: u64,
    pub ty: vk::AccelerationStructureTypeKHR,
}

unsafe impl Send for PooledAccelerationStructure {}
unsafe impl Sync for PooledAccelerationStructure {}

impl Drop for PooledAccelerationStructure {
    fn drop(&mut self) {
        if let Some(ext_as) = self.dev.ext_acceleration_structure.as_ref() {
            unsafe { ext_as.destroy_acceleration_structure(self.handle, None) };
        }
    }
}

/// Persistent `VkQueryPool` (`QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR`)
/// for asynchronous batched BLAS compaction queries without CPU/GPU pipeline stalls.
pub struct RtCompactionQueryPool {
    dev: Arc<VulkanDevice>,
    pub pool: vk::QueryPool,
    pub capacity: u32,
}

unsafe impl Send for RtCompactionQueryPool {}
unsafe impl Sync for RtCompactionQueryPool {}

impl RtCompactionQueryPool {
    /// Default compaction query slot capacity (`1024`).
    pub const DEFAULT_CAPACITY: u32 = 1024;

    /// Creates a persistent `ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR` query pool
    /// with `capacity` slots (clamped to at least 1).
    pub fn new(dev: Arc<VulkanDevice>, capacity: u32) -> Result<Self> {
        if !dev.caps.has_acceleration_structure || dev.ext_acceleration_structure.is_none() {
            bail!(
                "GPU '{}' does not support VK_KHR_acceleration_structure",
                dev.caps.device_name
            );
        }
        let count = capacity.max(1);
        let pool_info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
            .query_count(count);
        let pool = unsafe {
            dev.device
                .create_query_pool(&pool_info, None)
                .context("vkCreateQueryPool(AS_COMPACTED_SIZE) failed")?
        };
        Ok(Self {
            dev,
            pool,
            capacity: count,
        })
    }

    #[inline]
    fn ext_as(&self) -> &ash::khr::acceleration_structure::Device {
        self.dev
            .ext_acceleration_structure
            .as_ref()
            .expect("validated in RtCompactionQueryPool::new")
    }

    /// Resets query slots `[first .. first + count)` on the GPU command buffer
    /// before recording compacted-size writes into them.
    pub fn cmd_reset_range(&self, rec: &CommandRecorder<'_>, first: u32, count: u32) {
        if count == 0 {
            return;
        }
        assert!(
            first
                .checked_add(count)
                .is_some_and(|end| end <= self.capacity),
            "RtCompactionQueryPool::cmd_reset_range out of bounds: first={first} count={count} capacity={}",
            self.capacity
        );
        unsafe {
            self.dev
                .device
                .cmd_reset_query_pool(rec.raw(), self.pool, first, count);
        }
    }

    /// Records `vkCmdWriteAccelerationStructuresPropertiesKHR` for a single
    /// acceleration structure handle into slot `query_index`.
    ///
    /// Callers must ensure a barrier (e.g. [`VulkanRtEngine::cmd_barrier_as_build_to_as_build`])
    /// separates the AS build from this query write.
    pub fn cmd_write_compacted_size(
        &self,
        rec: &CommandRecorder<'_>,
        as_handle: vk::AccelerationStructureKHR,
        query_index: u32,
    ) {
        assert!(
            query_index < self.capacity,
            "RtCompactionQueryPool::cmd_write_compacted_size out of bounds: query_index={query_index} capacity={}",
            self.capacity
        );
        unsafe {
            self.ext_as().cmd_write_acceleration_structures_properties(
                rec.raw(),
                &[as_handle],
                vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                self.pool,
                query_index,
            );
        }
    }

    /// Records `vkCmdWriteAccelerationStructuresPropertiesKHR` for a contiguous batch of
    /// acceleration structures into slots `[first_query .. first_query + as_handles.len())`.
    pub fn cmd_write_compacted_sizes(
        &self,
        rec: &CommandRecorder<'_>,
        as_handles: &[vk::AccelerationStructureKHR],
        first_query: u32,
    ) {
        if as_handles.is_empty() {
            return;
        }
        let count = u32::try_from(as_handles.len()).expect("query batch exceeds u32::MAX");
        assert!(
            first_query
                .checked_add(count)
                .is_some_and(|end| end <= self.capacity),
            "RtCompactionQueryPool::cmd_write_compacted_sizes out of bounds: first={first_query} count={count} capacity={}",
            self.capacity
        );
        unsafe {
            self.ext_as().cmd_write_acceleration_structures_properties(
                rec.raw(),
                as_handles,
                vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                self.pool,
                first_query,
            );
        }
    }

    /// Reads compacted byte sizes for `[first .. first + count)` without blocking
    /// (`vk::QueryResultFlags::TYPE_64`, no `WAIT`).
    ///
    /// Callers should first confirm via timeline semaphore that the GPU command
    /// buffer writing these queries has completed; returns an error (including
    /// `vk::Result::NOT_READY`) if any query in the range is not yet available.
    pub fn read_compacted_sizes(&self, first: u32, count: u32) -> Result<Vec<u64>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let Some(end) = first.checked_add(count) else {
            bail!(
                "RtCompactionQueryPool::read_compacted_sizes overflow: first={first} count={count}"
            );
        };
        if end > self.capacity {
            bail!(
                "RtCompactionQueryPool::read_compacted_sizes out of bounds: first={first} count={count} capacity={}",
                self.capacity
            );
        }
        let mut sizes = vec![0u64; count as usize];
        unsafe {
            self.dev
                .device
                .get_query_pool_results(
                    self.pool,
                    first,
                    &mut sizes,
                    vk::QueryResultFlags::TYPE_64,
                )
                .context("vkGetQueryPoolResults(AS_COMPACTED_SIZE) failed")?;
        }
        Ok(sizes)
    }
}

impl Drop for RtCompactionQueryPool {
    fn drop(&mut self) {
        unsafe {
            self.dev.device.destroy_query_pool(self.pool, None);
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
    pub no_duplicate_any_hit: bool,
}

/// Procedural AABB geometry input for BLAS builds (e.g. procedural veto boxes).
#[derive(Clone, Copy, Debug)]
pub struct AabbGeometryDesc {
    pub aabb_bda: vk::DeviceAddress,
    pub stride: u64,
    pub primitive_count: u32,
    pub opaque: bool,
    pub no_duplicate_any_hit: bool,
}

/// Unified geometry entry for batched BLAS builds via [`VulkanRtEngine::cmd_build_blas_batch`].
#[derive(Clone, Copy, Debug)]
pub enum BlasGeometryInput {
    Triangles(TriangleGeometryDesc),
    Aabbs(AabbGeometryDesc),
}

impl From<TriangleGeometryDesc> for BlasGeometryInput {
    fn from(v: TriangleGeometryDesc) -> Self {
        Self::Triangles(v)
    }
}

impl From<AabbGeometryDesc> for BlasGeometryInput {
    fn from(v: AabbGeometryDesc) -> Self {
        Self::Aabbs(v)
    }
}

/// One BLAS build or update entry inside a [`VulkanRtEngine::cmd_build_blas_batch`] call.
#[derive(Clone, Copy, Debug)]
pub struct BlasBatchItem<'a> {
    pub geometries: &'a [BlasGeometryInput],
    pub flags: vk::BuildAccelerationStructureFlagsKHR,
    pub dst: vk::AccelerationStructureKHR,
    pub src: Option<vk::AccelerationStructureKHR>,
    pub scratch_bda: u64,
}

/// One TLAS build or update entry inside a [`VulkanRtEngine::cmd_build_tlas_batch`] call.
#[derive(Clone, Copy, Debug)]
pub struct TlasBatchItem {
    pub dst: vk::AccelerationStructureKHR,
    pub src: Option<vk::AccelerationStructureKHR>,
    pub instances_bda: vk::DeviceAddress,
    pub instance_count: u32,
    pub scratch_bda: vk::DeviceAddress,
    pub flags: vk::BuildAccelerationStructureFlagsKHR,
}

/// Thread-local reusable scratch buffers for zero-allocation batched AS build recording.
#[derive(Default)]
struct RtBatchScratch {
    flat_geoms: Vec<vk::AccelerationStructureGeometryKHR<'static>>,
    flat_ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
    spans: Vec<(usize, usize, usize)>,
    build_infos: Vec<vk::AccelerationStructureBuildGeometryInfoKHR<'static>>,
    range_ptrs: Vec<*const vk::AccelerationStructureBuildRangeInfoKHR>,
}

thread_local! {
    static RT_BATCH_SCRATCH: RefCell<RtBatchScratch> = RefCell::new(RtBatchScratch::default());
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

    fn build_one_tri_vk_geom(
        g: &TriangleGeometryDesc,
    ) -> (vk::AccelerationStructureGeometryKHR<'static>, u32) {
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
        let mut flags = vk::GeometryFlagsKHR::empty();
        if g.opaque {
            flags |= vk::GeometryFlagsKHR::OPAQUE;
        }
        if g.no_duplicate_any_hit {
            flags |= vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION;
        }
        (
            vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                .flags(flags)
                .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: tri }),
            g.primitive_count,
        )
    }

    fn build_one_aabb_vk_geom(
        g: &AabbGeometryDesc,
    ) -> (vk::AccelerationStructureGeometryKHR<'static>, u32) {
        let aabbs = vk::AccelerationStructureGeometryAabbsDataKHR::default()
            .data(vk::DeviceOrHostAddressConstKHR {
                device_address: g.aabb_bda,
            })
            .stride(g.stride);
        let mut flags = vk::GeometryFlagsKHR::empty();
        if g.opaque {
            flags |= vk::GeometryFlagsKHR::OPAQUE;
        }
        if g.no_duplicate_any_hit {
            flags |= vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION;
        }
        (
            vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::AABBS)
                .flags(flags)
                .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs }),
            g.primitive_count,
        )
    }

    fn build_tri_vk_geoms(
        geoms: &[TriangleGeometryDesc],
    ) -> (Vec<vk::AccelerationStructureGeometryKHR<'static>>, Vec<u32>) {
        let mut vk_geoms = Vec::with_capacity(geoms.len());
        let mut prim_counts = Vec::with_capacity(geoms.len());
        for g in geoms {
            let (vk_g, n) = Self::build_one_tri_vk_geom(g);
            vk_geoms.push(vk_g);
            prim_counts.push(n);
        }
        (vk_geoms, prim_counts)
    }

    fn build_aabb_vk_geoms(
        geoms: &[AabbGeometryDesc],
    ) -> (Vec<vk::AccelerationStructureGeometryKHR<'static>>, Vec<u32>) {
        let mut vk_geoms = Vec::with_capacity(geoms.len());
        let mut prim_counts = Vec::with_capacity(geoms.len());
        for g in geoms {
            let (vk_g, n) = Self::build_one_aabb_vk_geom(g);
            vk_geoms.push(vk_g);
            prim_counts.push(n);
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

    /// Creates a [`PooledAccelerationStructure`] inside a caller-owned pool `VkBuffer`
    /// (such as [`RtBuffer::new_as_pool`]) at `[offset .. offset + size)` without
    /// allocating a separate `VkDeviceMemory` object.
    ///
    /// `offset` must be 256-byte aligned ([`AS_STORAGE_ALIGN`]) and `size` must be `> 0`.
    /// Dropping the returned handle destroys **only** the `VkAccelerationStructureKHR`
    /// handle and never destroys the backing pool buffer.
    pub fn create_as_in_buffer(
        &self,
        ty: vk::AccelerationStructureTypeKHR,
        buffer: vk::Buffer,
        offset: u64,
        size: u64,
    ) -> Result<PooledAccelerationStructure> {
        assert_eq!(
            offset % AS_STORAGE_ALIGN,
            0,
            "create_as_in_buffer offset {offset:#x} must be {AS_STORAGE_ALIGN}-byte aligned"
        );
        if size == 0 {
            bail!("create_as_in_buffer size must be > 0");
        }
        let create_info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(buffer)
            .offset(offset)
            .size(size)
            .ty(ty);
        let handle = unsafe {
            self.ext()
                .create_acceleration_structure(&create_info, None)
                .context("vkCreateAccelerationStructureKHR(pooled) failed")?
        };
        let addr_info =
            vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle);
        let device_address =
            unsafe { self.ext().get_acceleration_structure_device_address(&addr_info) };
        Ok(PooledAccelerationStructure {
            dev: self.dev.clone(),
            handle,
            device_address,
            buffer,
            offset,
            size,
            ty,
        })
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
        self.cmd_build_blas_triangles_handle(
            rec,
            dst.handle,
            src_update.map(|s| s.handle),
            geoms,
            scratch_bda,
            flags,
        );
    }

    /// Records a triangle BLAS build/update targeting a raw `VkAccelerationStructureKHR`
    /// handle (works with both [`AccelerationStructure`] and [`PooledAccelerationStructure`]).
    pub fn cmd_build_blas_triangles_handle(
        &self,
        rec: &mut CommandRecorder<'_>,
        dst: vk::AccelerationStructureKHR,
        src_update: Option<vk::AccelerationStructureKHR>,
        geoms: &[TriangleGeometryDesc],
        scratch_bda: vk::DeviceAddress,
        flags: vk::BuildAccelerationStructureFlagsKHR,
    ) {
        if geoms.is_empty() {
            return;
        }
        RT_BATCH_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            scratch.flat_geoms.clear();
            scratch.flat_ranges.clear();
            scratch.flat_geoms.reserve(geoms.len());
            scratch.flat_ranges.reserve(geoms.len());
            for g in geoms {
                let (vk_g, n) = Self::build_one_tri_vk_geom(g);
                scratch.flat_geoms.push(vk_g);
                scratch.flat_ranges.push(
                    vk::AccelerationStructureBuildRangeInfoKHR::default()
                        .primitive_count(n)
                        .primitive_offset(0)
                        .first_vertex(0)
                        .transform_offset(0),
                );
            }
            let mut build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                .flags(flags)
                .mode(if src_update.is_some() {
                    vk::BuildAccelerationStructureModeKHR::UPDATE
                } else {
                    vk::BuildAccelerationStructureModeKHR::BUILD
                })
                .dst_acceleration_structure(dst)
                .geometries(&scratch.flat_geoms)
                .scratch_data(vk::DeviceOrHostAddressKHR {
                    device_address: scratch_bda,
                });
            if let Some(src) = src_update {
                build_info = build_info.src_acceleration_structure(src);
            }
            let range_ptr = scratch.flat_ranges.as_ptr();
            unsafe {
                (self.ext().fp().cmd_build_acceleration_structures_khr)(
                    rec.raw(),
                    1,
                    &build_info,
                    &range_ptr,
                );
            }
            scratch.flat_geoms.clear();
            scratch.flat_ranges.clear();
        });
    }

    pub fn cmd_build_blas_aabbs(
        &self,
        rec: &mut CommandRecorder<'_>,
        dst: &AccelerationStructure,
        geoms: &[AabbGeometryDesc],
        scratch_bda: vk::DeviceAddress,
        flags: vk::BuildAccelerationStructureFlagsKHR,
    ) {
        self.cmd_build_blas_aabbs_handle(rec, dst.handle, geoms, scratch_bda, flags);
    }

    /// Records a procedural AABB BLAS build targeting a raw `VkAccelerationStructureKHR`
    /// handle (works with both [`AccelerationStructure`] and [`PooledAccelerationStructure`]).
    pub fn cmd_build_blas_aabbs_handle(
        &self,
        rec: &mut CommandRecorder<'_>,
        dst: vk::AccelerationStructureKHR,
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
            .dst_acceleration_structure(dst)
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

    /// Records a batch of BLAS builds/updates in a **single** `vkCmdBuildAccelerationStructuresKHR`
    /// call, reusing thread-local scratch buffers for zero per-call heap allocations after warm-up.
    ///
    /// Empty batches or items with empty `geometries` are skipped cleanly. Callers must ensure
    /// scratch buffers across all items in the batch do not overlap.
    pub fn cmd_build_blas_batch(
        &self,
        rec: &mut CommandRecorder<'_>,
        items: &[BlasBatchItem<'_>],
    ) {
        let total_geoms: usize = items.iter().map(|i| i.geometries.len()).sum();
        if total_geoms == 0 {
            return;
        }

        RT_BATCH_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            scratch.flat_geoms.clear();
            scratch.flat_ranges.clear();
            scratch.spans.clear();
            scratch.build_infos.clear();
            scratch.range_ptrs.clear();

            scratch.flat_geoms.reserve(total_geoms);
            scratch.flat_ranges.reserve(total_geoms);
            scratch.spans.reserve(items.len());

            // Flatten all per-item geometry and range arrays into two contiguous Vecs so their
            // pointers remain stable for the duration of `vkCmdBuildAccelerationStructuresKHR`.
            for (item_idx, item) in items.iter().enumerate() {
                if item.geometries.is_empty() {
                    continue;
                }
                let start = scratch.flat_geoms.len();
                for geom in item.geometries {
                    let (vk_geom, prim_count) = match geom {
                        BlasGeometryInput::Triangles(t) => Self::build_one_tri_vk_geom(t),
                        BlasGeometryInput::Aabbs(a) => Self::build_one_aabb_vk_geom(a),
                    };
                    scratch.flat_geoms.push(vk_geom);
                    scratch.flat_ranges.push(
                        vk::AccelerationStructureBuildRangeInfoKHR::default()
                            .primitive_count(prim_count)
                            .primitive_offset(0)
                            .first_vertex(0)
                            .transform_offset(0),
                    );
                }
                let end = scratch.flat_geoms.len();
                scratch.spans.push((item_idx, start, end));
            }

            if scratch.spans.is_empty() {
                return;
            }

            let span_count = scratch.spans.len();
            scratch.build_infos.reserve(span_count);
            scratch.range_ptrs.reserve(span_count);

            let geoms_base = scratch.flat_geoms.as_ptr();
            let ranges_base = scratch.flat_ranges.as_ptr();

            let RtBatchScratch {
                spans,
                build_infos,
                range_ptrs,
                ..
            } = &mut *scratch;

            for &(item_idx, start, end) in spans.iter() {
                let item = &items[item_idx];
                let mut build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                    .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                    .flags(item.flags)
                    .mode(if item.src.is_some() {
                        vk::BuildAccelerationStructureModeKHR::UPDATE
                    } else {
                        vk::BuildAccelerationStructureModeKHR::BUILD
                    })
                    .dst_acceleration_structure(item.dst)
                    .scratch_data(vk::DeviceOrHostAddressKHR {
                        device_address: item.scratch_bda,
                    });
                if let Some(src) = item.src {
                    build_info = build_info.src_acceleration_structure(src);
                }
                build_info.geometry_count = (end - start) as u32;
                // SAFETY: `flat_geoms` and `flat_ranges` are fully populated and not mutated
                // again until after `cmd_build_acceleration_structures_khr` returns.
                build_info.p_geometries = unsafe { geoms_base.add(start) };
                build_infos.push(build_info);
                range_ptrs.push(unsafe { ranges_base.add(start) });
            }

            unsafe {
                (self.ext().fp().cmd_build_acceleration_structures_khr)(
                    rec.raw(),
                    scratch.build_infos.len() as u32,
                    scratch.build_infos.as_ptr(),
                    scratch.range_ptrs.as_ptr(),
                );
            }

            scratch.build_infos.clear();
            scratch.range_ptrs.clear();
            scratch.spans.clear();
            scratch.flat_geoms.clear();
            scratch.flat_ranges.clear();
        });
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
        self.cmd_build_tlas_handle(
            rec,
            dst.handle,
            src_update.map(|s| s.handle),
            instances_bda,
            instance_count,
            scratch_bda,
            flags,
        );
    }

    /// Records a TLAS build/update targeting a raw `VkAccelerationStructureKHR` handle
    /// (works with both [`AccelerationStructure`] and [`PooledAccelerationStructure`]).
    #[allow(clippy::too_many_arguments)]
    pub fn cmd_build_tlas_handle(
        &self,
        rec: &mut CommandRecorder<'_>,
        dst: vk::AccelerationStructureKHR,
        src_update: Option<vk::AccelerationStructureKHR>,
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
            .dst_acceleration_structure(dst)
            .geometries(&geoms)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_bda,
            });
        if let Some(src) = src_update {
            build_info = build_info.src_acceleration_structure(src);
        }
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default()
            .primitive_count(instance_count)
            .primitive_offset(0)
            .first_vertex(0)
            .transform_offset(0)];
        let range_ptr = range.as_ptr();
        unsafe {
            (self.ext().fp().cmd_build_acceleration_structures_khr)(
                rec.raw(),
                1,
                &build_info,
                &range_ptr,
            );
        }
    }

    /// Records a batch of independent TLAS builds/updates in a **single**
    /// `vkCmdBuildAccelerationStructuresKHR` call, reusing thread-local scratch buffers for
    /// zero per-call heap allocations after warm-up.
    ///
    /// Empty batches are skipped cleanly. Callers must ensure scratch buffers and
    /// destination handles across all items in the batch do not overlap.
    pub fn cmd_build_tlas_batch(&self, rec: &mut CommandRecorder<'_>, items: &[TlasBatchItem]) {
        if items.is_empty() {
            return;
        }
        if items.len() == 1 {
            let item = &items[0];
            self.cmd_build_tlas_handle(
                rec,
                item.dst,
                item.src,
                item.instances_bda,
                item.instance_count,
                item.scratch_bda,
                item.flags,
            );
            return;
        }

        RT_BATCH_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            scratch.flat_geoms.clear();
            scratch.flat_ranges.clear();
            scratch.build_infos.clear();
            scratch.range_ptrs.clear();

            let n = items.len();
            scratch.flat_geoms.reserve(n);
            scratch.flat_ranges.reserve(n);
            scratch.build_infos.reserve(n);
            scratch.range_ptrs.reserve(n);

            for item in items {
                let instances = vk::AccelerationStructureGeometryInstancesDataKHR::default()
                    .array_of_pointers(false)
                    .data(vk::DeviceOrHostAddressConstKHR {
                        device_address: item.instances_bda,
                    });
                scratch.flat_geoms.push(
                    vk::AccelerationStructureGeometryKHR::default()
                        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                        .geometry(vk::AccelerationStructureGeometryDataKHR { instances }),
                );
                scratch.flat_ranges.push(
                    vk::AccelerationStructureBuildRangeInfoKHR::default()
                        .primitive_count(item.instance_count)
                        .primitive_offset(0)
                        .first_vertex(0)
                        .transform_offset(0),
                );
            }

            let geoms_base = scratch.flat_geoms.as_ptr();
            let ranges_base = scratch.flat_ranges.as_ptr();

            let RtBatchScratch {
                build_infos,
                range_ptrs,
                ..
            } = &mut *scratch;

            for (i, item) in items.iter().enumerate() {
                let mut build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                    .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
                    .flags(item.flags)
                    .mode(if item.src.is_some() {
                        vk::BuildAccelerationStructureModeKHR::UPDATE
                    } else {
                        vk::BuildAccelerationStructureModeKHR::BUILD
                    })
                    .dst_acceleration_structure(item.dst)
                    .scratch_data(vk::DeviceOrHostAddressKHR {
                        device_address: item.scratch_bda,
                    });
                if let Some(src) = item.src {
                    build_info = build_info.src_acceleration_structure(src);
                }
                build_info.geometry_count = 1;
                // SAFETY: `flat_geoms` and `flat_ranges` have length `items.len()` and are not
                // mutated again until after `cmd_build_acceleration_structures_khr` returns.
                build_info.p_geometries = unsafe { geoms_base.add(i) };
                build_infos.push(build_info);
                range_ptrs.push(unsafe { ranges_base.add(i) });
            }

            unsafe {
                (self.ext().fp().cmd_build_acceleration_structures_khr)(
                    rec.raw(),
                    scratch.build_infos.len() as u32,
                    scratch.build_infos.as_ptr(),
                    scratch.range_ptrs.as_ptr(),
                );
            }

            scratch.build_infos.clear();
            scratch.range_ptrs.clear();
            scratch.flat_geoms.clear();
            scratch.flat_ranges.clear();
        });
    }

    /// Clones or compacts an existing acceleration structure on GPU.
    pub fn cmd_copy(
        &self,
        rec: &mut CommandRecorder<'_>,
        src: &AccelerationStructure,
        dst: &AccelerationStructure,
        mode: vk::CopyAccelerationStructureModeKHR,
    ) {
        self.cmd_copy_handle(rec, src.handle, dst.handle, mode);
    }

    /// Clones or compacts an existing acceleration structure by raw handle
    /// (works with both [`AccelerationStructure`] and [`PooledAccelerationStructure`]).
    pub fn cmd_copy_handle(
        &self,
        rec: &mut CommandRecorder<'_>,
        src: vk::AccelerationStructureKHR,
        dst: vk::AccelerationStructureKHR,
        mode: vk::CopyAccelerationStructureModeKHR,
    ) {
        let info = vk::CopyAccelerationStructureInfoKHR::default()
            .src(src)
            .dst(dst)
            .mode(mode);
        unsafe {
            self.ext().cmd_copy_acceleration_structure(rec.raw(), &info);
        }
    }

    /// Synchronizes compute shader writes (e.g. `rt_decode`, `rt_records`, or guest
    /// `XboxBvhBuilder`) before acceleration structure builds read them.
    pub fn cmd_barrier_compute_to_as_build(rec: &mut CommandRecorder<'_>) {
        rec.memory_barrier(
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::SHADER_READ,
        );
    }

    /// Synchronizes acceleration structure builds before subsequent acceleration
    /// structure builds (intra-batch scratch reuse, BLAS->TLAS, or compacted-size queries).
    pub fn cmd_barrier_as_build_to_as_build(rec: &mut CommandRecorder<'_>) {
        rec.memory_barrier(
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
        );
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
        let mut dst_stage = vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::FRAGMENT_SHADER
            | vk::PipelineStageFlags2::VERTEX_SHADER;
        if rec.device().caps.has_mesh_shader {
            dst_stage |= vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
        rec.memory_barrier(
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
            dst_stage,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_flags_encode_opaque_and_no_duplicate_any_hit() {
        let tris = [
            TriangleGeometryDesc {
                vertex_format: vk::Format::R32G32B32_SFLOAT,
                vertex_bda: 0x1000,
                vertex_stride: 12,
                max_vertex: 2,
                index_type: vk::IndexType::NONE_KHR,
                index_bda: 0,
                transform_bda: 0,
                primitive_count: 1,
                opaque: false,
                no_duplicate_any_hit: false,
            },
            TriangleGeometryDesc {
                vertex_format: vk::Format::R32G32B32_SFLOAT,
                vertex_bda: 0x1000,
                vertex_stride: 12,
                max_vertex: 2,
                index_type: vk::IndexType::UINT32,
                index_bda: 0x2000,
                transform_bda: 0,
                primitive_count: 1,
                opaque: true,
                no_duplicate_any_hit: true,
            },
            TriangleGeometryDesc {
                vertex_format: vk::Format::R32G32B32_SFLOAT,
                vertex_bda: 0x1000,
                vertex_stride: 12,
                max_vertex: 2,
                index_type: vk::IndexType::NONE_KHR,
                index_bda: 0,
                transform_bda: 0,
                primitive_count: 1,
                opaque: false,
                no_duplicate_any_hit: true,
            },
        ];
        let (vk_tris, counts) = VulkanRtEngine::build_tri_vk_geoms(&tris);
        assert_eq!(counts, vec![1, 1, 1]);
        assert_eq!(vk_tris[0].flags, vk::GeometryFlagsKHR::empty());
        assert_eq!(
            vk_tris[1].flags,
            vk::GeometryFlagsKHR::OPAQUE | vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION
        );
        assert_eq!(
            vk_tris[2].flags,
            vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION
        );

        let aabbs = [
            AabbGeometryDesc {
                aabb_bda: 0x3000,
                stride: 24,
                primitive_count: 2,
                opaque: false,
                no_duplicate_any_hit: true,
            },
            AabbGeometryDesc {
                aabb_bda: 0x4000,
                stride: 24,
                primitive_count: 3,
                opaque: true,
                no_duplicate_any_hit: false,
            },
        ];
        let (vk_aabbs, aabb_counts) = VulkanRtEngine::build_aabb_vk_geoms(&aabbs);
        assert_eq!(aabb_counts, vec![2, 3]);
        assert_eq!(
            vk_aabbs[0].flags,
            vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION
        );
        assert_eq!(vk_aabbs[1].flags, vk::GeometryFlagsKHR::OPAQUE);
    }

    #[test]
    fn cmd_build_tlas_batch_and_blas_batch_scratch_reuse_on_live_gpu() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        if !dev.caps.has_acceleration_structure {
            return;
        }
        let engine = VulkanRtEngine::new(dev.clone()).expect("VulkanRtEngine::new");
        let mut ring = CommandRing::new(dev.clone()).expect("CommandRing::new");
        let mut scratch = RtScratchRing::new(dev.clone(), 4 << 20).expect("RtScratchRing::new");

        // Host-visible triangle vertex buffer (2 distinct triangles).
        let verts: [[f32; 3]; 6] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ];
        let vbuf = RtBuffer::new_host_visible(
            dev.clone(),
            std::mem::size_of_val(&verts) as u64,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        )
        .expect("vertex RtBuffer");
        let vbytes = unsafe {
            std::slice::from_raw_parts(verts.as_ptr().cast::<u8>(), std::mem::size_of_val(&verts))
        };
        vbuf.write_bytes(0, vbytes).expect("write verts");

        let tri0 = TriangleGeometryDesc {
            vertex_format: vk::Format::R32G32B32_SFLOAT,
            vertex_bda: vbuf.device_address,
            vertex_stride: 12,
            max_vertex: 2,
            index_type: vk::IndexType::NONE_KHR,
            index_bda: 0,
            transform_bda: 0,
            primitive_count: 1,
            opaque: true,
            no_duplicate_any_hit: false,
        };
        let tri1 = TriangleGeometryDesc {
            vertex_bda: vbuf.device_address + 36,
            ..tri0
        };
        let blas_flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
            | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
        let blas_sizes = engine
            .query_blas_triangle_sizes(&[tri0], blas_flags)
            .expect("query_blas_triangle_sizes");
        let blas0 = engine
            .create_blas(blas_sizes.acceleration_structure_size)
            .expect("create_blas 0");
        let blas1 = engine
            .create_blas(blas_sizes.acceleration_structure_size)
            .expect("create_blas 1");

        let tlas_flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE
            | vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
        let tlas_sizes = engine
            .query_tlas_sizes(2, tlas_flags)
            .expect("query_tlas_sizes");
        let tlas0 = engine
            .create_tlas(tlas_sizes.acceleration_structure_size)
            .expect("create_tlas 0");
        let tlas1 = engine
            .create_tlas(tlas_sizes.acceleration_structure_size)
            .expect("create_tlas 1");
        let tlas_empty = engine
            .create_tlas(tlas_sizes.acceleration_structure_size)
            .expect("create_tlas empty");

        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let inst0 = pack_instance_desc(
            identity,
            0,
            0xFF,
            0,
            vk::GeometryInstanceFlagsKHR::empty(),
            blas0.device_address,
        );
        let inst1 = pack_instance_desc(
            identity,
            1,
            0xFF,
            0,
            vk::GeometryInstanceFlagsKHR::empty(),
            blas1.device_address,
        );
        let inst_buf = RtBuffer::new_host_visible(
            dev.clone(),
            256,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        )
        .expect("instance RtBuffer");
        let inst0_bytes: [u8; 64] = unsafe { std::mem::transmute(inst0) };
        let inst1_bytes: [u8; 64] = unsafe { std::mem::transmute(inst1) };
        inst_buf.write_bytes(0, &inst0_bytes).expect("write inst0");
        inst_buf.write_bytes(64, &inst1_bytes).expect("write inst1");

        let mut rec = ring.begin().expect("ring.begin");

        // Exercise empty batch no-ops.
        engine.cmd_build_blas_batch(&mut rec, &[]);
        engine.cmd_build_tlas_batch(&mut rec, &[]);

        // Build 2 BLASes (plus a 0-geometry item that must be skipped) in one call.
        let geoms0 = [BlasGeometryInput::Triangles(tri0)];
        let geoms1 = [BlasGeometryInput::Triangles(tri1)];
        let blas_s0 = scratch.alloc(blas_sizes.build_scratch_size).expect("s0");
        let blas_s1 = scratch.alloc(blas_sizes.build_scratch_size).expect("s1");
        engine.cmd_build_blas_batch(
            &mut rec,
            &[
                BlasBatchItem {
                    geometries: &geoms0,
                    flags: blas_flags,
                    dst: blas0.handle,
                    src: None,
                    scratch_bda: blas_s0,
                },
                BlasBatchItem {
                    geometries: &[],
                    flags: blas_flags,
                    dst: blas0.handle,
                    src: None,
                    scratch_bda: blas_s0,
                },
                BlasBatchItem {
                    geometries: &geoms1,
                    flags: blas_flags,
                    dst: blas1.handle,
                    src: None,
                    scratch_bda: blas_s1,
                },
            ],
        );
        VulkanRtEngine::cmd_barrier_as_build_to_as_build(&mut rec);

        // Reuse thread-local scratch with a second batched BLAS update call.
        scratch.reset();
        let blas_u0 = scratch.alloc(blas_sizes.update_scratch_size).expect("u0");
        let blas_u1 = scratch.alloc(blas_sizes.update_scratch_size).expect("u1");
        engine.cmd_build_blas_batch(
            &mut rec,
            &[
                BlasBatchItem {
                    geometries: &geoms0,
                    flags: blas_flags,
                    dst: blas0.handle,
                    src: Some(blas0.handle),
                    scratch_bda: blas_u0,
                },
                BlasBatchItem {
                    geometries: &geoms1,
                    flags: blas_flags,
                    dst: blas1.handle,
                    src: Some(blas1.handle),
                    scratch_bda: blas_u1,
                },
            ],
        );
        VulkanRtEngine::cmd_barrier_as_build_to_as_build(&mut rec);

        // Build 3 independent TLASes (1-inst, 2-inst, and 0-inst) in a SINGLE batched call.
        scratch.reset();
        let ts0 = scratch.alloc(tlas_sizes.build_scratch_size).expect("ts0");
        let ts1 = scratch.alloc(tlas_sizes.build_scratch_size).expect("ts1");
        let ts2 = scratch.alloc(tlas_sizes.build_scratch_size).expect("ts2");
        engine.cmd_build_tlas_batch(
            &mut rec,
            &[
                TlasBatchItem {
                    dst: tlas0.handle,
                    src: None,
                    instances_bda: inst_buf.device_address,
                    instance_count: 1,
                    scratch_bda: ts0,
                    flags: tlas_flags,
                },
                TlasBatchItem {
                    dst: tlas1.handle,
                    src: None,
                    instances_bda: inst_buf.device_address,
                    instance_count: 2,
                    scratch_bda: ts1,
                    flags: tlas_flags,
                },
                TlasBatchItem {
                    dst: tlas_empty.handle,
                    src: None,
                    instances_bda: inst_buf.device_address,
                    instance_count: 0,
                    scratch_bda: ts2,
                    flags: tlas_flags,
                },
            ],
        );
        VulkanRtEngine::cmd_barrier_as_build_to_as_build(&mut rec);

        // Reuse scratch for a batched TLAS update call (`src: Some(...)`) + single-item batch.
        scratch.reset();
        let tu0 = scratch.alloc(tlas_sizes.update_scratch_size).expect("tu0");
        let tu1 = scratch.alloc(tlas_sizes.update_scratch_size).expect("tu1");
        engine.cmd_build_tlas_batch(
            &mut rec,
            &[
                TlasBatchItem {
                    dst: tlas0.handle,
                    src: Some(tlas0.handle),
                    instances_bda: inst_buf.device_address,
                    instance_count: 1,
                    scratch_bda: tu0,
                    flags: tlas_flags,
                },
                TlasBatchItem {
                    dst: tlas1.handle,
                    src: Some(tlas1.handle),
                    instances_bda: inst_buf.device_address,
                    instance_count: 2,
                    scratch_bda: tu1,
                    flags: tlas_flags,
                },
            ],
        );
        VulkanRtEngine::cmd_barrier_as_build_to_as_build(&mut rec);
        scratch.reset();
        let t_single = scratch.alloc(tlas_sizes.build_scratch_size).expect("tsingle");
        engine.cmd_build_tlas_batch(
            &mut rec,
            &[TlasBatchItem {
                dst: tlas_empty.handle,
                src: None,
                instances_bda: inst_buf.device_address,
                instance_count: 0,
                scratch_bda: t_single,
                flags: tlas_flags,
            }],
        );
        VulkanRtEngine::cmd_barrier_build_to_trace(&mut rec);

        rec.submit_and_wait()
            .expect("batched BLAS + TLAS GPU submission must succeed");
        assert_ne!(tlas0.device_address, 0);
        assert_ne!(tlas1.device_address, 0);
        assert_ne!(tlas_empty.device_address, 0);
    }
}
