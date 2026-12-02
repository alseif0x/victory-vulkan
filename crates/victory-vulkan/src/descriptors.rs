//! Direct GPU-memory descriptor heap backed by `VK_EXT_descriptor_buffer`.
//!
//! Mirrors Xbox D3D12.X shader-visible descriptor heaps 1:1: descriptors are
//! written straight into persistently mapped `HOST_VISIBLE | HOST_COHERENT`
//! GPU memory via `vkGetDescriptorEXT`, with zero `VkDescriptorPool` /
//! `vkUpdateDescriptorSets` overhead.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use ash::vk;

use crate::device::VulkanDevice;

/// A persistently mapped `VK_EXT_descriptor_buffer` holding an array of
/// resource descriptors (`STORAGE_BUFFER`, `UNIFORM_BUFFER`, `SAMPLED_IMAGE`,
/// `STORAGE_IMAGE`, etc.) indexed directly by shaders.
pub struct DescriptorBufferHeap {
    dev: Arc<VulkanDevice>,
    pub set_layout: vk::DescriptorSetLayout,
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub device_address: vk::DeviceAddress,
    pub mapped: *mut u8,
    pub slot_count: u32,
    pub stride: usize,
    pub binding_offset: u64,
    pub total_bytes: u64,
}

// SAFETY: GPU memory pointer is valid for the lifetime of `DescriptorBufferHeap`;
// slot writes at disjoint indices are safe under external synchronization.
unsafe impl Send for DescriptorBufferHeap {}
unsafe impl Sync for DescriptorBufferHeap {}

impl DescriptorBufferHeap {
    /// Creates a `VK_EXT_descriptor_buffer` heap for `slot_count` descriptors of
    /// `descriptor_type` (e.g. `STORAGE_BUFFER` or `MUTABLE_EXT`).
    pub fn new(
        dev: Arc<VulkanDevice>,
        descriptor_type: vk::DescriptorType,
        slot_count: u32,
    ) -> Result<Self> {
        let Some(ext_db) = dev.ext_descriptor_buffer.as_ref() else {
            bail!("Device does not support VK_EXT_descriptor_buffer");
        };
        if slot_count == 0 {
            bail!("DescriptorBufferHeap slot_count must be > 0");
        }

        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(descriptor_type)
            .descriptor_count(slot_count)
            .stage_flags(vk::ShaderStageFlags::ALL);
        let bindings = [binding];

        let mutable_types = [
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::UNIFORM_BUFFER,
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        ];
        let mutable_lists = [vk::MutableDescriptorTypeListEXT::default()
            .descriptor_types(&mutable_types)];
        let mut mutable_info = vk::MutableDescriptorTypeCreateInfoEXT::default()
            .mutable_descriptor_type_lists(&mutable_lists);

        let mut layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .bindings(&bindings);
        if descriptor_type == vk::DescriptorType::MUTABLE_EXT {
            layout_info = layout_info.push_next(&mut mutable_info);
        }

        let set_layout = unsafe {
            dev.device
                .create_descriptor_set_layout(&layout_info, None)
                .context("vkCreateDescriptorSetLayout(DESCRIPTOR_BUFFER_EXT) failed")?
        };

        let layout_size = unsafe { ext_db.get_descriptor_set_layout_size(set_layout) };
        let binding_offset = unsafe { ext_db.get_descriptor_set_layout_binding_offset(set_layout, 0) };
        let align = dev.caps.descriptor_buffer_offset_alignment.max(64);
        let total_bytes = layout_size.next_multiple_of(align);

        let stride = match descriptor_type {
            vk::DescriptorType::STORAGE_BUFFER => dev.caps.storage_buffer_descriptor_size,
            vk::DescriptorType::UNIFORM_BUFFER => dev.caps.uniform_buffer_descriptor_size,
            vk::DescriptorType::SAMPLED_IMAGE => dev.caps.sampled_image_descriptor_size,
            vk::DescriptorType::STORAGE_IMAGE => dev.caps.storage_image_descriptor_size,
            vk::DescriptorType::SAMPLER => dev.caps.sampler_descriptor_size,
            vk::DescriptorType::MUTABLE_EXT => dev.caps.max_resource_descriptor_size,
            _ => dev.caps.max_resource_descriptor_size,
        };

        let usage = if descriptor_type == vk::DescriptorType::SAMPLER {
            vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        } else {
            vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        };

        let buf_info = vk::BufferCreateInfo::default()
            .size(total_bytes)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = match unsafe { dev.device.create_buffer(&buf_info, None) } {
            Ok(b) => b,
            Err(e) => {
                unsafe { dev.device.destroy_descriptor_set_layout(set_layout, None) };
                return Err(e).context("vkCreateBuffer(DESCRIPTOR_BUFFER_EXT) failed");
            }
        };

        let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
        let Some(mem_type) = dev.find_host_visible_coherent_memory_type(req.memory_type_bits) else {
            unsafe {
                dev.device.destroy_buffer(buffer, None);
                dev.device.destroy_descriptor_set_layout(set_layout, None);
            }
            bail!("No HOST_VISIBLE|HOST_COHERENT memory type for descriptor buffer");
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
                unsafe {
                    dev.device.destroy_buffer(buffer, None);
                    dev.device.destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(e).context("vkAllocateMemory for descriptor buffer failed");
            }
        };

        if let Err(e) = unsafe { dev.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                dev.device.destroy_buffer(buffer, None);
                dev.device.free_memory(memory, None);
                dev.device.destroy_descriptor_set_layout(set_layout, None);
            }
            return Err(e).context("vkBindBufferMemory for descriptor buffer failed");
        }

        let mapped = match unsafe {
            dev.device
                .map_memory(memory, 0, total_bytes, vk::MemoryMapFlags::empty())
        } {
            Ok(p) => p.cast::<u8>(),
            Err(e) => {
                unsafe {
                    dev.device.destroy_buffer(buffer, None);
                    dev.device.free_memory(memory, None);
                    dev.device.destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(e).context("vkMapMemory for descriptor buffer failed");
            }
        };
        unsafe { std::ptr::write_bytes(mapped, 0, total_bytes as usize) };

        let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let device_address = unsafe { dev.device.get_buffer_device_address(&bda_info) };

        Ok(Self {
            dev,
            set_layout,
            buffer,
            memory,
            device_address,
            mapped,
            slot_count,
            stride,
            binding_offset,
            total_bytes,
        })
    }

    /// Writes a `STORAGE_BUFFER` (SRV/UAV) descriptor directly into `slot` in
    /// mapped GPU memory pointing at 64-bit `address` + `range` bytes.
    pub fn write_storage_buffer(
        &self,
        slot: u32,
        address: vk::DeviceAddress,
        range: u64,
    ) -> Result<()> {
        self.write_buffer_desc(
            slot,
            vk::DescriptorType::STORAGE_BUFFER,
            address,
            range,
            vk::Format::UNDEFINED,
        )
    }

    /// Writes a `UNIFORM_BUFFER` (CBV) descriptor directly into `slot`.
    pub fn write_uniform_buffer(
        &self,
        slot: u32,
        address: vk::DeviceAddress,
        range: u64,
    ) -> Result<()> {
        self.write_buffer_desc(slot, vk::DescriptorType::UNIFORM_BUFFER, address, range, vk::Format::UNDEFINED)
    }

    /// Writes a `UNIFORM_TEXEL_BUFFER` (typed buffer SRV) descriptor directly into `slot`.
    pub fn write_uniform_texel_buffer(
        &self,
        slot: u32,
        address: vk::DeviceAddress,
        range: u64,
        format: vk::Format,
    ) -> Result<()> {
        self.write_buffer_desc(slot, vk::DescriptorType::UNIFORM_TEXEL_BUFFER, address, range, format)
    }

    /// Writes a `STORAGE_TEXEL_BUFFER` (typed buffer UAV) descriptor directly into `slot`.
    pub fn write_storage_texel_buffer(
        &self,
        slot: u32,
        address: vk::DeviceAddress,
        range: u64,
        format: vk::Format,
    ) -> Result<()> {
        self.write_buffer_desc(slot, vk::DescriptorType::STORAGE_TEXEL_BUFFER, address, range, format)
    }

    /// Writes a `STORAGE_BUFFER` descriptor into `slot` and optionally mirrors the
    /// identical encoded bytes into `twin_slot` with a single `vkGetDescriptorEXT` call.
    pub fn write_storage_buffer_pair(
        &self,
        slot: u32,
        twin_slot: Option<u32>,
        address: vk::DeviceAddress,
        range: u64,
    ) -> Result<()> {
        if slot >= self.slot_count {
            bail!("Descriptor slot {slot} out of bounds (max {})", self.slot_count);
        }
        let ext_db = self
            .dev
            .ext_descriptor_buffer
            .as_ref()
            .context("VK_EXT_descriptor_buffer unavailable")?;
        let addr_info = vk::DescriptorAddressInfoEXT::default()
            .address(address)
            .range(range)
            .format(vk::Format::UNDEFINED);
        let get_info = vk::DescriptorGetInfoEXT::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .data(vk::DescriptorDataEXT {
                p_storage_buffer: &addr_info,
            });
        let desc_len = self.dev.caps.storage_buffer_descriptor_size;
        self.write_raw_descriptor(ext_db, slot, desc_len, &get_info)?;
        if let Some(ts) = twin_slot
            && ts < self.slot_count
            && ts != slot
        {
            let src_off = self.binding_offset as usize + (slot as usize) * self.stride;
            let dst_off = self.binding_offset as usize + (ts as usize) * self.stride;
            if dst_off + self.stride <= self.total_bytes as usize {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.mapped.add(src_off),
                        self.mapped.add(dst_off),
                        self.stride,
                    );
                }
            }
        }
        Ok(())
    }

    /// Writes a `SAMPLED_IMAGE` (texture SRV) descriptor directly into `slot`.
    pub fn write_sampled_image(
        &self,
        slot: u32,
        image_view: vk::ImageView,
        image_layout: vk::ImageLayout,
    ) -> Result<()> {
        self.write_image_desc(slot, vk::DescriptorType::SAMPLED_IMAGE, image_view, image_layout)
    }

    /// Writes a `STORAGE_IMAGE` (texture UAV) descriptor directly into `slot`.
    pub fn write_storage_image(
        &self,
        slot: u32,
        image_view: vk::ImageView,
        image_layout: vk::ImageLayout,
    ) -> Result<()> {
        self.write_image_desc(slot, vk::DescriptorType::STORAGE_IMAGE, image_view, image_layout)
    }

    /// Writes a `SAMPLER` descriptor directly into `slot` (for a Set 1 sampler heap).
    pub fn write_sampler(&self, slot: u32, sampler: vk::Sampler) -> Result<()> {
        if slot >= self.slot_count {
            bail!("Descriptor slot {slot} out of bounds (max {})", self.slot_count);
        }
        let ext_db = self
            .dev
            .ext_descriptor_buffer
            .as_ref()
            .context("VK_EXT_descriptor_buffer unavailable")?;
        let get_info = vk::DescriptorGetInfoEXT::default()
            .ty(vk::DescriptorType::SAMPLER)
            .data(vk::DescriptorDataEXT {
                p_sampler: &sampler,
            });
        let desc_len = self.dev.caps.sampler_descriptor_size;
        self.write_raw_descriptor(ext_db, slot, desc_len, &get_info)
    }

    /// Zeroes out `slot` in mapped GPU memory (null/cleared descriptor).
    pub fn write_null(&self, slot: u32) -> Result<()> {
        if slot >= self.slot_count {
            bail!("Descriptor slot {slot} out of bounds (max {})", self.slot_count);
        }
        let byte_off = self.binding_offset as usize + (slot as usize) * self.stride;
        if byte_off + self.stride > self.total_bytes as usize {
            bail!(
                "Descriptor null write overflows buffer ({byte_off}+{} > {})",
                self.stride,
                self.total_bytes
            );
        }
        unsafe { std::ptr::write_bytes(self.mapped.add(byte_off), 0, self.stride) };
        Ok(())
    }

    fn write_image_desc(
        &self,
        slot: u32,
        ty: vk::DescriptorType,
        image_view: vk::ImageView,
        image_layout: vk::ImageLayout,
    ) -> Result<()> {
        if slot >= self.slot_count {
            bail!("Descriptor slot {slot} out of bounds (max {})", self.slot_count);
        }
        let ext_db = self
            .dev
            .ext_descriptor_buffer
            .as_ref()
            .context("VK_EXT_descriptor_buffer unavailable")?;
        let img_info = vk::DescriptorImageInfo::default()
            .image_view(image_view)
            .image_layout(image_layout);
        let data = match ty {
            vk::DescriptorType::SAMPLED_IMAGE => vk::DescriptorDataEXT {
                p_sampled_image: &img_info,
            },
            vk::DescriptorType::STORAGE_IMAGE => vk::DescriptorDataEXT {
                p_storage_image: &img_info,
            },
            _ => bail!("Unsupported image descriptor type {ty:?}"),
        };
        let get_info = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
        let desc_len = match ty {
            vk::DescriptorType::SAMPLED_IMAGE => self.dev.caps.sampled_image_descriptor_size,
            vk::DescriptorType::STORAGE_IMAGE => self.dev.caps.storage_image_descriptor_size,
            _ => self.stride,
        };
        self.write_raw_descriptor(ext_db, slot, desc_len, &get_info)
    }

    fn write_buffer_desc(
        &self,
        slot: u32,
        ty: vk::DescriptorType,
        address: vk::DeviceAddress,
        range: u64,
        format: vk::Format,
    ) -> Result<()> {
        if slot >= self.slot_count {
            bail!("Descriptor slot {slot} out of bounds (max {})", self.slot_count);
        }
        let ext_db = self
            .dev
            .ext_descriptor_buffer
            .as_ref()
            .context("VK_EXT_descriptor_buffer unavailable")?;

        let addr_info = vk::DescriptorAddressInfoEXT::default()
            .address(address)
            .range(range)
            .format(format);
        let data = match ty {
            vk::DescriptorType::STORAGE_BUFFER => vk::DescriptorDataEXT {
                p_storage_buffer: &addr_info,
            },
            vk::DescriptorType::UNIFORM_BUFFER => vk::DescriptorDataEXT {
                p_uniform_buffer: &addr_info,
            },
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER => vk::DescriptorDataEXT {
                p_uniform_texel_buffer: &addr_info,
            },
            vk::DescriptorType::STORAGE_TEXEL_BUFFER => vk::DescriptorDataEXT {
                p_storage_texel_buffer: &addr_info,
            },
            _ => bail!("Unsupported buffer descriptor type {ty:?}"),
        };
        let get_info = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
        let desc_len = match ty {
            vk::DescriptorType::STORAGE_BUFFER => self.dev.caps.storage_buffer_descriptor_size,
            vk::DescriptorType::UNIFORM_BUFFER => self.dev.caps.uniform_buffer_descriptor_size,
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER => {
                self.dev.caps.uniform_texel_buffer_descriptor_size
            }
            vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                self.dev.caps.storage_texel_buffer_descriptor_size
            }
            _ => self.stride,
        };
        self.write_raw_descriptor(ext_db, slot, desc_len, &get_info)
    }

    fn write_raw_descriptor(
        &self,
        ext_db: &ash::ext::descriptor_buffer::Device,
        slot: u32,
        desc_len: usize,
        get_info: &vk::DescriptorGetInfoEXT<'_>,
    ) -> Result<()> {
        let byte_off = self.binding_offset as usize + (slot as usize) * self.stride;
        if byte_off + self.stride > self.total_bytes as usize || desc_len > self.stride {
            bail!(
                "Descriptor write overflows buffer ({byte_off}+{} > {}, desc_len={desc_len})",
                self.stride,
                self.total_bytes
            );
        }
        if self.stride <= 64 {
            let mut tmp = [0u8; 64];
            unsafe { ext_db.get_descriptor(get_info, &mut tmp[..desc_len]) };
            unsafe {
                std::ptr::copy_nonoverlapping(
                    tmp.as_ptr(),
                    self.mapped.add(byte_off),
                    self.stride,
                );
            }
        } else {
            let dst = unsafe { std::slice::from_raw_parts_mut(self.mapped.add(byte_off), self.stride) };
            dst[desc_len..].fill(0);
            unsafe { ext_db.get_descriptor(get_info, &mut dst[..desc_len]) };
        }
        Ok(())
    }

    /// Binds the Set 0 resource descriptor buffer and Set 1 sampler descriptor buffer
    /// to `cmd` via `vkCmdBindDescriptorBuffersEXT` (without setting pipeline offsets).
    ///
    /// # Safety
    /// `cmd` must be a recording command buffer from the same Vulkan device.
    pub unsafe fn bind_descriptor_buffers_pair(
        cmd: vk::CommandBuffer,
        res_heap: &Self,
        samp_heap: &Self,
    ) -> Result<()> {
        let ext_db = res_heap
            .dev
            .ext_descriptor_buffer
            .as_ref()
            .context("VK_EXT_descriptor_buffer unavailable")?;
        let bindings = [
            vk::DescriptorBufferBindingInfoEXT::default()
                .address(res_heap.device_address)
                .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
            vk::DescriptorBufferBindingInfoEXT::default()
                .address(samp_heap.device_address)
                .usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
        ];
        unsafe {
            ext_db.cmd_bind_descriptor_buffers(cmd, &bindings);
        }
        Ok(())
    }

    /// Sets descriptor buffer offsets `[0, 0]` for sets 0 and 1 on `bind_point` after
    /// [`Self::bind_descriptor_buffers_pair`] has already bound both buffers on `cmd`.
    ///
    /// # Safety
    /// `cmd` must be a recording command buffer from the same Vulkan device with both
    /// descriptor buffers already bound at indices 0 and 1, and `pipeline_layout` must
    /// match `res_heap.set_layout` at set 0 and `samp_heap.set_layout` at set 1.
    pub unsafe fn set_descriptor_buffer_offsets_pair(
        cmd: vk::CommandBuffer,
        bind_point: vk::PipelineBindPoint,
        pipeline_layout: vk::PipelineLayout,
        res_heap: &Self,
    ) -> Result<()> {
        let ext_db = res_heap
            .dev
            .ext_descriptor_buffer
            .as_ref()
            .context("VK_EXT_descriptor_buffer unavailable")?;
        let indices = [0u32, 1u32];
        let offsets = [0u64, 0u64];
        unsafe {
            ext_db.cmd_set_descriptor_buffer_offsets(
                cmd,
                bind_point,
                pipeline_layout,
                0,
                &indices,
                &offsets,
            );
        }
        Ok(())
    }

    /// Binds BOTH a Set 0 resource descriptor buffer and a Set 1 sampler descriptor buffer
    /// in a single `vkCmdBindDescriptorBuffersEXT` + `vkCmdSetDescriptorBufferOffsetsEXT` pair.
    ///
    /// # Safety
    /// `cmd` must be a recording command buffer from the same Vulkan device, and
    /// `pipeline_layout` must match `res_heap.set_layout` at set 0 and `samp_heap.set_layout` at set 1.
    pub unsafe fn bind_resource_and_sampler(
        cmd: vk::CommandBuffer,
        bind_point: vk::PipelineBindPoint,
        pipeline_layout: vk::PipelineLayout,
        res_heap: &Self,
        samp_heap: &Self,
    ) -> Result<()> {
        unsafe {
            Self::bind_descriptor_buffers_pair(cmd, res_heap, samp_heap)?;
            Self::set_descriptor_buffer_offsets_pair(cmd, bind_point, pipeline_layout, res_heap)
        }
    }

    /// Binds this descriptor buffer to `cmd` and sets descriptor set `set_index` offset 0.
    ///
    /// # Safety
    /// `cmd` must be a valid recording command buffer created from the same Vulkan device,
    /// and `pipeline_layout` must be compatible with `self.set_layout` at `set_index`.
    pub unsafe fn bind(
        &self,
        cmd: vk::CommandBuffer,
        bind_point: vk::PipelineBindPoint,
        pipeline_layout: vk::PipelineLayout,
        set_index: u32,
    ) -> Result<()> {
        let ext_db = self
            .dev
            .ext_descriptor_buffer
            .as_ref()
            .context("VK_EXT_descriptor_buffer unavailable")?;
        let buf_bind = vk::DescriptorBufferBindingInfoEXT::default()
            .address(self.device_address)
            .usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT);
        let indices = [0u32];
        let offsets = [0u64];
        unsafe {
            ext_db.cmd_bind_descriptor_buffers(cmd, std::slice::from_ref(&buf_bind));
            ext_db.cmd_set_descriptor_buffer_offsets(
                cmd,
                bind_point,
                pipeline_layout,
                set_index,
                &indices,
                &offsets,
            );
        }
        Ok(())
    }
}

impl Drop for DescriptorBufferHeap {
    fn drop(&mut self) {
        unsafe {
            self.dev.device.unmap_memory(self.memory);
            self.dev.device.destroy_buffer(self.buffer, None);
            self.dev.device.free_memory(self.memory, None);
            self.dev
                .device
                .destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}
