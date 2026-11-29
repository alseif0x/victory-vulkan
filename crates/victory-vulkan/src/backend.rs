//! Backend selection seam (`VICTORY_BACKEND=d3d12|vulkan`) and core `GpuBackend`
//! contract designed to decouple `victory-hle` / `victory-gpu` from host D3D12.

use std::ffi::c_void;
use std::sync::Arc;

use anyhow::Result;

use crate::descriptors::DescriptorBufferHeap;
use crate::device::{DeviceCapabilities, VulkanDevice};
use crate::memory::{HostImportRegion, HostMemoryPool};
use crate::shader::{CompiledSpirv, DxilConverter};
use crate::sync::TimelineFence;

/// Runtime selector parsed from `VICTORY_BACKEND`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    D3d12,
    Vulkan,
}

impl BackendKind {
    pub fn from_env() -> Self {
        match std::env::var("VICTORY_BACKEND")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("vulkan" | "vk") => Self::Vulkan,
            _ => Self::D3d12,
        }
    }
}

/// Minimal host GPU contract shared between the Proton/Wine D3D12 seam (M2)
/// and the future Wine-free Linux ELF host (M5).
pub trait GpuBackend: Send + Sync {
    fn name(&self) -> &str;
    fn capabilities(&self) -> &DeviceCapabilities;
    /// Registers a committed, page-aligned title memory range for zero-copy GPU access.
    ///
    /// # Safety
    /// Caller must keep `[ptr, ptr + size)` valid while imported.
    unsafe fn register_host_memory(&self, ptr: *mut c_void, size: usize) -> Result<Arc<HostImportRegion>>;
    fn translate_gpu_address(&self, guest_va: usize, len: usize) -> Option<u64>;
    fn create_fence(&self, initial_value: u64) -> Result<TimelineFence>;
    fn compile_dxil(&self, dxil_bytes: &[u8]) -> Result<CompiledSpirv>;
}

/// Native Vulkan 1.3/1.4 implementation of [`GpuBackend`].
pub struct VulkanBackend {
    pub device: Arc<VulkanDevice>,
    pub host_memory: HostMemoryPool,
    pub resource_heap: DescriptorBufferHeap,
}

impl VulkanBackend {
    pub fn new(resource_slots: u32) -> Result<Self> {
        let device = VulkanDevice::new()?;
        let host_memory = HostMemoryPool::new(device.clone());
        let resource_heap = DescriptorBufferHeap::new(
            device.clone(),
            ash::vk::DescriptorType::MUTABLE_EXT,
            resource_slots,
        )?;
        Ok(Self {
            device,
            host_memory,
            resource_heap,
        })
    }
}

impl GpuBackend for VulkanBackend {
    fn name(&self) -> &str {
        &self.device.caps.device_name
    }

    fn capabilities(&self) -> &DeviceCapabilities {
        &self.device.caps
    }

    unsafe fn register_host_memory(&self, ptr: *mut c_void, size: usize) -> Result<Arc<HostImportRegion>> {
        unsafe { self.host_memory.import_host_range(ptr, size) }
    }

    fn translate_gpu_address(&self, guest_va: usize, len: usize) -> Option<u64> {
        self.host_memory.translate_bda(guest_va, len)
    }

    fn create_fence(&self, initial_value: u64) -> Result<TimelineFence> {
        TimelineFence::new(self.device.clone(), initial_value)
    }

    fn compile_dxil(&self, dxil_bytes: &[u8]) -> Result<CompiledSpirv> {
        DxilConverter::compile_dxil_to_spirv(dxil_bytes)
    }
}
