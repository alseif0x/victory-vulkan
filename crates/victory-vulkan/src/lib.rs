//! Native Linux Vulkan 1.3/1.4 backend for VIctory.
//!
//! Designed with zero Windows/D3D12 dependencies so it runs in-process on
//! native x86-64 Linux (`libvulkan.so.1`) and can also be loaded via
//! `vulkan-1.dll` / `winevulkan.so` during staged migration away from Wine.

pub mod addresses;
pub mod ambient;
mod ambient_spv;
pub mod backend;
pub mod cmd;
pub mod compose;
pub mod descriptors;
pub mod device;
pub mod formats;
pub mod host_copy;
pub mod indirect_clamp;
mod indirect_clamp_spv;
pub mod memory;
pub mod optical_flow;
pub mod pipeline;
pub mod rt;
pub mod rt_helpers;
pub mod shader;
pub mod sparse;
pub mod swapchain;
pub mod sync;
pub mod texture;
pub mod vram;

pub use ambient::IndirectLightFilter;
pub use ash::vk;
pub use backend::{BackendKind, GpuBackend, VulkanBackend};
pub use cmd::{
    AsyncComputeRing, AsyncTransferRing, ColorAttachment, CommandRecorder, CommandRing,
    DepthAttachment, MeshDrawParams, TimelineWait,
};
pub use compose::{DepthPlaneBlitter, PlaneCompositor};
pub use descriptors::DescriptorBufferHeap;
pub use device::{
    DeviceCapabilities, KHR_PRESENT_ID2_NAME, KHR_PRESENT_WAIT2_NAME, OpticalFlowCapabilities,
    PresentWait2Device, PresentWait2InfoKHR, VulkanDevice,
};
pub use formats::{dxgi_to_vk_format, has_stencil_aspect, is_depth_format};
pub use host_copy::{
    FormatBlockLayout, HostImageCopyRegion, copy_image_to_memory_host, copy_memory_to_image_host,
    format_block_layout, is_host_image_copy_enabled, required_host_copy_bytes,
    transition_image_layout_host,
};
pub use indirect_clamp::{IndirectClamper, IndirectKind};
pub use memory::{HostImportRegion, HostMemoryPool};
pub use optical_flow::{
    OpticalFlowConfig, OpticalFlowEngine, OpticalFlowGridSize, OpticalFlowImage,
    OpticalFlowPerformanceLevel, ResolvedOpticalFlowConfig,
};
pub use pipeline::{
    ComputePipelineCreate, GeometryStage, GraphicsPipelineCreate, GraphicsPipelineState,
    PipelineCache, StaticSamplerDesc, VulkanPipeline,
};
pub use rt::{
    AS_STORAGE_ALIGN, AabbGeometryDesc, AccelerationStructure, BlasBatchItem, BlasGeometryInput,
    BuildSizes, PooledAccelerationStructure, RtBuffer, RtCompactionQueryPool, RtScratchRing,
    TriangleGeometryDesc, VulkanRtEngine, pack_instance_desc,
};
pub use rt_helpers::{
    DecodeParams, LeavesParams, RecordsParams, SealParams, VulkanRtHelpers, pack_seal_bottom,
    pack_seal_copy, pack_seal_row,
};
pub use shader::{
    CompileOptions, CompiledSpirv, DxilConverter, MeshPipelineDesc, ResourceClass,
    ShaderCompileCaps, ShaderStage, StageIoLinkage, StageIoSlot, VictoryAbiSpec,
    VictoryRootDescriptor, default_compile_caps, rewrite_ssbo_descriptor_indices,
    set_default_compile_caps,
};
pub use sparse::{
    SPARSE_TILE_BYTES, SparseMemoryPool, SparsePoolStats, SparseVramBuffer, TILE_HOST,
    TILE_UNBOUND, TILE_VRAM,
};
pub use swapchain::{AcquiredImage, LatencyMarker, SurfaceProbe, VulkanSwapchain};
pub use sync::TimelineFence;
pub use texture::{TextureDesc, TextureKind, VulkanTexture};
pub use vram::{DEFAULT_BLOCK_SIZE, VramAllocation, VramAllocator, VramStats};
