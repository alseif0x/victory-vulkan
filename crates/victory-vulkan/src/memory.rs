//! Zero-copy host memory pool using `VK_EXT_external_memory_host` + `VK_KHR_buffer_device_address`.
//!
//! Imports page-aligned host RAM directly as GPU-addressable `VkBuffer`s with
//! zero copies (`0 memcpy`) and maintains an O(log N) guest-VA -> GPU `VkDeviceAddress`
//! translation table.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Arc, RwLock};

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::device::VulkanDevice;

/// A single imported host RAM region backed by `VK_EXT_external_memory_host`.
pub struct HostImportRegion {
    dev: Arc<VulkanDevice>,
    pub host_ptr: usize,
    pub size: usize,
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub device_address: vk::DeviceAddress,
    pub memory_type_index: u32,
}

impl Drop for HostImportRegion {
    fn drop(&mut self) {
        crate::addresses::gone(self.device_address);
        unsafe {
            self.dev.device.destroy_buffer(self.buffer, None);
            self.dev.device.free_memory(self.memory, None);
        }
    }
}

/// Manages zero-copy imported host RAM allocations and translates guest virtual
/// addresses directly to 64-bit Vulkan `VkDeviceAddress` pointers (BDA).
pub struct HostMemoryPool {
    dev: Arc<VulkanDevice>,
    /// Keyed by starting `host_ptr` -> `Arc<HostImportRegion>`.
    regions: RwLock<BTreeMap<usize, Arc<HostImportRegion>>>,
}

impl HostMemoryPool {
    pub fn new(dev: Arc<VulkanDevice>) -> Self {
        Self {
            dev,
            regions: RwLock::new(BTreeMap::new()),
        }
    }

    /// Imports an existing committed, page-aligned host memory range `[host_ptr, host_ptr + size)`
    /// into Vulkan with zero copying and returns its `HostImportRegion` (including 64-bit BDA).
    ///
    /// # Safety
    /// The caller must guarantee that `[host_ptr, host_ptr + size)` remains mapped and
    /// committed for the entire lifetime of the returned `HostImportRegion` (and while
    /// any GPU command buffer references it).
    pub unsafe fn import_host_range(
        &self,
        host_ptr: *mut c_void,
        size: usize,
    ) -> Result<Arc<HostImportRegion>> {
        let align = self.dev.caps.min_imported_host_pointer_alignment.max(4096) as usize;
        let addr = host_ptr as usize;
        if addr == 0 || size == 0 {
            bail!("Cannot import null or zero-length host range");
        }
        if !addr.is_multiple_of(align) || !size.is_multiple_of(align) {
            bail!(
                "Host range {addr:#x}+{size:#x} is not aligned to minImportedHostPointerAlignment ({align} bytes)"
            );
        }

        let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        if self.dev.caps.has_acceleration_structure {
            usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        }
        let buf_info = vk::BufferCreateInfo::default()
            .size(size as u64)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_buf_info);

        let buffer = unsafe {
            self.dev
                .device
                .create_buffer(&buf_info, None)
                .context("vkCreateBuffer for host import failed")?
        };

        let req = unsafe { self.dev.device.get_buffer_memory_requirements(buffer) };
        let mut hp_props = vk::MemoryHostPointerPropertiesEXT::default();
        let hp_res = unsafe {
            (self.dev.ext_memory_host.fp().get_memory_host_pointer_properties_ext)(
                self.dev.device.handle(),
                vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
                host_ptr,
                &mut hp_props,
            )
            .result()
        };
        if let Err(e) = hp_res {
            unsafe { self.dev.device.destroy_buffer(buffer, None) };
            return Err(e).context("vkGetMemoryHostPointerPropertiesEXT failed");
        }

        let mask = req.memory_type_bits & hp_props.memory_type_bits;
        let Some(memory_type_index) = self.dev.find_host_memory_type(mask) else {
            unsafe { self.dev.device.destroy_buffer(buffer, None) };
            bail!("No compatible Vulkan host memory type for mask {mask:#x}");
        };

        let mut import_info = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
            .host_pointer(host_ptr);
        let mut alloc_flags = vk::MemoryAllocateFlagsInfo::default()
            .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(size as u64)
            .memory_type_index(memory_type_index)
            .push_next(&mut import_info)
            .push_next(&mut alloc_flags);

        let memory = match unsafe { self.dev.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.dev.device.destroy_buffer(buffer, None) };
                return Err(e).context("vkAllocateMemory(HOST_ALLOCATION_EXT) failed");
            }
        };

        if let Err(e) = unsafe { self.dev.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.dev.device.destroy_buffer(buffer, None);
                self.dev.device.free_memory(memory, None);
            }
            return Err(e).context("vkBindBufferMemory failed");
        }

        let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let device_address = unsafe { self.dev.device.get_buffer_device_address(&bda_info) };
        crate::addresses::note(device_address, size as u64, "import of title memory");

        let region = Arc::new(HostImportRegion {
            dev: self.dev.clone(),
            host_ptr: addr,
            size,
            buffer,
            memory,
            device_address,
            memory_type_index,
        });

        self.regions
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(addr, region.clone());
        Ok(region)
    }

    /// Translates any guest/host virtual address inside an imported region into
    /// its exact 64-bit Vulkan `VkDeviceAddress` (`device_address + offset`).
    pub fn translate_bda(&self, guest_va: usize, len: usize) -> Option<vk::DeviceAddress> {
        let map = self.regions.read().unwrap_or_else(|e| e.into_inner());
        let (&base, region) = map.range(..=guest_va).next_back()?;
        let off = guest_va.checked_sub(base)?;
        if off.checked_add(len)? <= region.size {
            Some(region.device_address + off as u64)
        } else {
            None
        }
    }

    /// Translates any guest/host virtual address inside an imported region into
    /// its backing `(vk::Buffer, byte_offset)` for vertex/index buffer binds and transfers.
    pub fn translate_buffer(&self, guest_va: usize, len: usize) -> Option<(vk::Buffer, u64)> {
        let map = self.regions.read().unwrap_or_else(|e| e.into_inner());
        let (&base, region) = map.range(..=guest_va).next_back()?;
        let off = guest_va.checked_sub(base)?;
        if off.checked_add(len)? <= region.size {
            Some((region.buffer, off as u64))
        } else {
            None
        }
    }

    /// Removes a host region from the translation table (caller must ensure no
    /// in-flight GPU work still references it before freeing the underlying RAM).
    pub fn forget(&self, host_ptr: usize) -> Option<Arc<HostImportRegion>> {
        self.regions
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&host_ptr)
    }

    pub fn region_count(&self) -> usize {
        self.regions.read().unwrap_or_else(|e| e.into_inner()).len()
    }
}
