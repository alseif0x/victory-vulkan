//! Direct GPU-memory descriptor heap backed by `VK_EXT_descriptor_buffer`.
//!
//! Mirrors Xbox D3D12.X shader-visible descriptor heaps 1:1: descriptors are
//! written straight into persistently mapped `HOST_VISIBLE | HOST_COHERENT`
//! GPU memory via `vkGetDescriptorEXT`, with zero `VkDescriptorPool` /
//! `vkUpdateDescriptorSets` overhead.

#[cfg(test)]
use std::cell::Cell;
use std::cell::RefCell;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use ash::vk;
use ash::vk::Handle as _;

use crate::device::VulkanDevice;

const TEXEL_DESC_CACHE_SIZE: usize = 512;
const TEXEL_DESC_CACHE_MASK: usize = TEXEL_DESC_CACHE_SIZE - 1;

#[derive(Clone, Copy)]
struct TexelDescCacheEntry {
    device_id: u64,
    device_raw: u64,
    address: u64,
    range: u64,
    format_raw: i32,
    is_uav: bool,
    bytes: [u8; 64],
}

impl Default for TexelDescCacheEntry {
    fn default() -> Self {
        Self {
            device_id: 0,
            device_raw: 0,
            address: 0,
            range: 0,
            format_raw: 0,
            is_uav: false,
            bytes: [0u8; 64],
        }
    }
}

#[inline]
fn texel_cache_index(
    device_id: u64,
    device_raw: u64,
    is_uav: bool,
    format_raw: i32,
    address: u64,
    range: u64,
) -> usize {
    let mut h = address
        ^ range.rotate_left(17)
        ^ ((format_raw as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ device_id.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ device_raw.rotate_right(11)
        ^ u64::from(is_uav);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    (h as usize) & TEXEL_DESC_CACHE_MASK
}

thread_local! {
    static TEXEL_DESC_CACHE: RefCell<Box<[TexelDescCacheEntry; TEXEL_DESC_CACHE_SIZE]>> =
        RefCell::new(
            vec![TexelDescCacheEntry::default(); TEXEL_DESC_CACHE_SIZE]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
        );
    #[cfg(test)]
    static TEXEL_CACHE_HITS: Cell<u64> = const { Cell::new(0) };
    #[cfg(test)]
    static TEXEL_CACHE_MISSES: Cell<u64> = const { Cell::new(0) };
}

/// Verified formula for encoding 16-byte `STORAGE_BUFFER` descriptors in host RAM
/// without calling `vkGetDescriptorEXT`. Selected only after bit-exact runtime probing.
#[derive(Clone, Copy, Debug)]
enum FastSsboEncoder {
    /// 16-byte `[address: u64, range | hi_mask: u64]`
    AddrRange64 { hi_mask: u64 },
    /// 16-byte `[address: u64, (range - 1) | hi_mask: u64]`
    AddrRange64Minus1 { hi_mask: u64 },
    /// 16-byte `[address: u64, (range as u32) as u64 | (hi_word << 32)]` (for 1 <= range <= u32::MAX)
    AddrRange32 { hi_word: u32 },
    /// 16-byte `[address: u64, ((range - 1) as u32) as u64 | (hi_word << 32)]` (for 1 <= range <= u32::MAX)
    AddrRange32Minus1 { hi_word: u32 },
}

impl FastSsboEncoder {
    fn probe(
        ext_db: &ash::ext::descriptor_buffer::Device,
        base_bda: vk::DeviceAddress,
    ) -> (Option<Self>, String) {
        let probes: [(u64, u64); 6] = [
            (base_bda, 16),
            (base_bda.wrapping_add(16), 256),
            (base_bda.wrapping_add(48), 4096),
            (base_bda.wrapping_add(256), 65_536),
            (base_bda.wrapping_add(512), 16 << 20),
            (base_bda.wrapping_add(1024), 0x0800_0000),
        ];
        let mut samples = [(0u64, 0u64, 0u64, 0u64); 6];
        for (i, &(addr, range)) in probes.iter().enumerate() {
            let mut raw = [0u8; 16];
            let addr_info = vk::DescriptorAddressInfoEXT::default()
                .address(addr)
                .range(range)
                .format(vk::Format::UNDEFINED);
            let get_info = vk::DescriptorGetInfoEXT::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .data(vk::DescriptorDataEXT {
                    p_storage_buffer: &addr_info,
                });
            unsafe { ext_db.get_descriptor(&get_info, &mut raw) };
            let w0 = u64::from_le_bytes(raw[0..8].try_into().unwrap());
            let w1 = u64::from_le_bytes(raw[8..16].try_into().unwrap());
            samples[i] = (addr, range, w0, w1);
        }

        let summary = samples
            .iter()
            .take(2)
            .map(|(a, r, w0, w1)| format!("({a:#x},{r:#x})->[{w0:#018x},{w1:#018x}]"))
            .collect::<Vec<_>>()
            .join(" ");

        if !samples.iter().all(|(a, _, w0, _)| *w0 == *a) {
            return (None, summary);
        }

        let r0 = samples[0].1;
        let w1_0 = samples[0].3;

        let hi_mask_64 = w1_0 & !r0;
        if (hi_mask_64 & 0x0000_FFFF_FFFF_FFFF) == 0
            && samples
                .iter()
                .all(|(_, r, _, w1)| (*r & hi_mask_64) == 0 && (*r | hi_mask_64) == *w1)
        {
            return (Some(Self::AddrRange64 { hi_mask: hi_mask_64 }), summary);
        }

        let hi_mask_64m1 = w1_0 & !(r0 - 1);
        if (hi_mask_64m1 & 0x0000_FFFF_FFFF_FFFF) == 0
            && samples
                .iter()
                .all(|(_, r, _, w1)| ((*r - 1) & hi_mask_64m1) == 0 && ((*r - 1) | hi_mask_64m1) == *w1)
        {
            return (
                Some(Self::AddrRange64Minus1 {
                    hi_mask: hi_mask_64m1,
                }),
                summary,
            );
        }

        let hi_word = (w1_0 >> 32) as u32;
        if samples
            .iter()
            .all(|(_, r, _, w1)| *w1 == ((*r as u32) as u64 | (u64::from(hi_word) << 32)))
        {
            return (Some(Self::AddrRange32 { hi_word }), summary);
        }

        if samples
            .iter()
            .all(|(_, r, _, w1)| *w1 == (((*r - 1) as u32) as u64 | (u64::from(hi_word) << 32)))
        {
            return (Some(Self::AddrRange32Minus1 { hi_word }), summary);
        }

        (None, summary)
    }

    #[inline]
    fn label(self) -> &'static str {
        match self {
            Self::AddrRange64 { .. } => "AddrRange64",
            Self::AddrRange64Minus1 { .. } => "AddrRange64Minus1",
            Self::AddrRange32 { .. } => "AddrRange32",
            Self::AddrRange32Minus1 { .. } => "AddrRange32Minus1",
        }
    }

    #[inline]
    fn encode(self, address: u64, range: u64) -> Option<[u8; 16]> {
        if address == 0 || range == 0 {
            return None;
        }
        let w1 = match self {
            Self::AddrRange64 { hi_mask } => {
                if (range & hi_mask) != 0 {
                    return None;
                }
                range | hi_mask
            }
            Self::AddrRange64Minus1 { hi_mask } => {
                let rm1 = range - 1;
                if (rm1 & hi_mask) != 0 {
                    return None;
                }
                rm1 | hi_mask
            }
            Self::AddrRange32 { hi_word } => {
                if range > u64::from(u32::MAX) {
                    return None;
                }
                range | (u64::from(hi_word) << 32)
            }
            Self::AddrRange32Minus1 { hi_word } => {
                if range > u64::from(u32::MAX) {
                    return None;
                }
                (range - 1) | (u64::from(hi_word) << 32)
            }
        };
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&address.to_le_bytes());
        out[8..16].copy_from_slice(&w1.to_le_bytes());
        Some(out)
    }
}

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
    fast_ssbo: Option<FastSsboEncoder>,
    probe_summary: String,
    null_slot: [u8; 64],
    null_slot_nonzero: bool,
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

        let mut mutable_types = vec![
            vk::DescriptorType::STORAGE_BUFFER,
            vk::DescriptorType::UNIFORM_BUFFER,
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        ];
        if dev.caps.has_acceleration_structure {
            mutable_types.push(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR);
        }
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

        // Probe the driver's exact hardware null descriptor for image slots.
        // On NVIDIA (`VK_EXT_descriptor_buffer` + `nullDescriptor`), a null
        // `SAMPLED_IMAGE` / `STORAGE_IMAGE` handle is `0xFFFFFFFF` (4 bytes),
        // whereas all-zeroes (`0x00000000`) aliases hardware TIC #0 (a real live
        // texture!). Writing `[null_img_bytes, 0..0]` into `MUTABLE_EXT` slots
        // (when `sampled_image_descriptor_size <= 8 && stride >= 16`) yields a
        // true null image descriptor while keeping the upper bytes (`range`/`count`)
        // zero so `STORAGE_BUFFER` and `TEXEL_BUFFER` reads also cleanly return 0
        // under `robustBufferAccess2`.
        let mut null_slot = [0u8; 64];
        let probe_null_img = match descriptor_type {
            vk::DescriptorType::SAMPLED_IMAGE => {
                let len = dev.caps.sampled_image_descriptor_size;
                (len > 0 && len <= stride && stride <= 64)
                    .then_some((vk::DescriptorType::SAMPLED_IMAGE, len))
            }
            vk::DescriptorType::STORAGE_IMAGE => {
                let len = dev.caps.storage_image_descriptor_size;
                (len > 0 && len <= stride && stride <= 64)
                    .then_some((vk::DescriptorType::STORAGE_IMAGE, len))
            }
            vk::DescriptorType::MUTABLE_EXT => {
                let len = dev.caps.sampled_image_descriptor_size;
                (len > 0 && len <= 8 && stride >= 16 && stride <= 64)
                    .then_some((vk::DescriptorType::SAMPLED_IMAGE, len))
            }
            _ => None,
        };
        if let Some((probe_ty, img_desc_len)) = probe_null_img {
            if dev.caps.has_null_descriptor {
                let null_img_info = vk::DescriptorGetInfoEXT::default().ty(probe_ty);
                unsafe { ext_db.get_descriptor(&null_img_info, &mut null_slot[..img_desc_len]) };
            } else if img_desc_len <= 4 {
                // Without `robustness2.nullDescriptor`, calling `vkGetDescriptorEXT` with a null
                // image pointer is invalid; fall back to `0xFF` for compact index handles (leaving
                // trailing bytes `0x00`) and all-zeroes for larger SRD descriptors.
                null_slot[..img_desc_len].fill(0xFF);
            }
        }
        let null_slot_nonzero = null_slot[..stride.min(64)].iter().any(|&b| b != 0);
        if null_slot_nonzero {
            let base = binding_offset as usize;
            let limit = total_bytes as usize;
            for i in 0..(slot_count as usize) {
                let off = base + i * stride;
                if off + stride > limit {
                    break;
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(null_slot.as_ptr(), mapped.add(off), stride);
                }
            }
        }

        let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let device_address = unsafe { dev.device.get_buffer_device_address(&bda_info) };
        crate::addresses::note(device_address, total_bytes as u64, "descriptor heap");

        let (fast_ssbo, probe_summary) = if matches!(
            descriptor_type,
            vk::DescriptorType::STORAGE_BUFFER | vk::DescriptorType::MUTABLE_EXT
        ) && dev.caps.storage_buffer_descriptor_size == 16
            && stride >= 16
            && std::env::var_os("VICTORY_VK_NO_FAST_SSBO").is_none_or(|v| v != "1")
        {
            FastSsboEncoder::probe(ext_db, device_address)
        } else {
            (None, String::from("disabled"))
        };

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
            fast_ssbo,
            probe_summary,
            null_slot,
            null_slot_nonzero,
        })
    }

    pub fn fast_ssbo_active(&self) -> bool {
        self.fast_ssbo.is_some()
    }

    pub fn fast_ssbo_label(&self) -> &'static str {
        self.fast_ssbo.map_or("none", FastSsboEncoder::label)
    }

    pub fn fast_ssbo_probe_summary(&self) -> &str {
        &self.probe_summary
    }

    /// Writes a `STORAGE_BUFFER` (SRV/UAV) descriptor directly into `slot` in
    /// mapped GPU memory pointing at 64-bit `address` + `range` bytes.
    pub fn write_storage_buffer(
        &self,
        slot: u32,
        address: vk::DeviceAddress,
        range: u64,
    ) -> Result<()> {
        self.write_storage_buffer_pair(slot, None, address, range)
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
        self.write_texel_buffer_desc(slot, false, address, range, format)
    }

    /// Writes a `STORAGE_TEXEL_BUFFER` (typed buffer UAV) descriptor directly into `slot`.
    pub fn write_storage_texel_buffer(
        &self,
        slot: u32,
        address: vk::DeviceAddress,
        range: u64,
        format: vk::Format,
    ) -> Result<()> {
        self.write_texel_buffer_desc(slot, true, address, range, format)
    }

    /// Writes an `ACCELERATION_STRUCTURE_KHR` (TLAS) descriptor directly into `slot`
    /// inside this `VK_EXT_descriptor_buffer` heap (`as_bda == 0` writes a null slot).
    pub fn write_acceleration_structure(
        &self,
        slot: u32,
        as_bda: vk::DeviceAddress,
    ) -> Result<()> {
        if slot >= self.slot_count {
            bail!("Descriptor slot {slot} out of bounds (max {})", self.slot_count);
        }
        if !self.dev.caps.has_acceleration_structure {
            bail!("Device does not support VK_KHR_acceleration_structure");
        }
        if as_bda == 0 {
            return self.write_null_zero(slot);
        }
        let ext_db = self
            .dev
            .ext_descriptor_buffer
            .as_ref()
            .context("VK_EXT_descriptor_buffer unavailable")?;
        let get_info = vk::DescriptorGetInfoEXT::default()
            .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .data(vk::DescriptorDataEXT {
                acceleration_structure: as_bda,
            });
        let desc_len = self.dev.caps.acceleration_structure_descriptor_size;
        self.write_raw_descriptor(ext_db, slot, desc_len, &get_info)
    }

    /// Writes a `STORAGE_BUFFER` descriptor into `slot` and optionally mirrors the
    /// identical encoded bytes into `twin_slot` cleanly (using bit-exact fast encoding
    /// when verified, else a single `vkGetDescriptorEXT` call).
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
        if let Some(enc) = self.fast_ssbo
            && let Some(bytes16) = enc.encode(address, range)
            && self.stride <= 64
        {
            let mut tmp = [0u8; 64];
            tmp[..16].copy_from_slice(&bytes16);
            self.write_raw_slot_pair(slot, twin_slot, &tmp, None)?;
            return Ok(());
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

    /// Encodes a `SAMPLED_IMAGE` or `STORAGE_IMAGE` descriptor via `vkGetDescriptorEXT`
    /// into a 64-byte zero-padded array for caching and fast `write_raw_slot` reuse.
    pub fn encode_image_descriptor(
        &self,
        ty: vk::DescriptorType,
        image_view: vk::ImageView,
        image_layout: vk::ImageLayout,
    ) -> Result<[u8; 64]> {
        if self.stride > 64 {
            bail!("Descriptor stride {} exceeds 64-byte cache limit", self.stride);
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
        if desc_len > self.stride {
            bail!("Image descriptor size {desc_len} exceeds stride {}", self.stride);
        }
        let mut out = [0u8; 64];
        unsafe { ext_db.get_descriptor(&get_info, &mut out[..desc_len]) };
        Ok(out)
    }

    /// Writes a pre-encoded `self.stride`-byte descriptor directly into `slot`.
    pub fn write_raw_slot(&self, slot: u32, raw: &[u8; 64]) -> Result<()> {
        if slot >= self.slot_count {
            bail!("Descriptor slot {slot} out of bounds (max {})", self.slot_count);
        }
        if self.stride == 0 || self.stride > 64 {
            bail!("Invalid descriptor stride {}", self.stride);
        }
        let byte_off = self.binding_offset as usize + (slot as usize) * self.stride;
        if byte_off + self.stride > self.total_bytes as usize {
            bail!(
                "Descriptor write overflows buffer ({byte_off}+{} > {})",
                self.stride,
                self.total_bytes
            );
        }
        unsafe {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), self.mapped.add(byte_off), self.stride);
        }
        Ok(())
    }

    /// Reads the currently mapped descriptor bytes from `slot` (up to 64 bytes).
    pub fn read_raw_slot(&self, slot: u32) -> Option<[u8; 64]> {
        if slot >= self.slot_count || self.stride == 0 || self.stride > 64 {
            return None;
        }
        let byte_off = self.binding_offset as usize + (slot as usize) * self.stride;
        if byte_off + self.stride > self.total_bytes as usize {
            return None;
        }
        let mut out = [0u8; 64];
        unsafe {
            std::ptr::copy_nonoverlapping(self.mapped.add(byte_off), out.as_mut_ptr(), self.stride);
        }
        Some(out)
    }

    /// Writes `primary` into `slot` and optionally `raw_twin.unwrap_or(primary)` into `twin_slot`.
    pub fn write_raw_slot_pair(
        &self,
        slot: u32,
        twin_slot: Option<u32>,
        primary: &[u8; 64],
        raw_twin: Option<&[u8; 64]>,
    ) -> Result<()> {
        self.write_raw_slot(slot, primary)?;
        if let Some(ts) = twin_slot
            && ts < self.slot_count
            && ts != slot
        {
            self.write_raw_slot(ts, raw_twin.unwrap_or(primary))?;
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

    /// Writes the probed hardware null descriptor into `slot` (e.g. `0xFFFFFFFF`
    /// + zero tail on NVIDIA `MUTABLE_EXT` so cleared slots neither alias image
    /// TIC #0 nor expose non-zero SSBO/texel range).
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
        if self.null_slot_nonzero {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.null_slot.as_ptr(),
                    self.mapped.add(byte_off),
                    self.stride,
                );
            }
        } else {
            unsafe { std::ptr::write_bytes(self.mapped.add(byte_off), 0, self.stride) };
        }
        Ok(())
    }

    /// Zeroes out `slot` in mapped GPU memory (used for null `ACCELERATION_STRUCTURE_KHR`
    /// where a 64-bit zero device address encodes a null TLAS).
    pub fn write_null_zero(&self, slot: u32) -> Result<()> {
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

    fn write_texel_buffer_desc(
        &self,
        slot: u32,
        is_uav: bool,
        address: vk::DeviceAddress,
        range: u64,
        format: vk::Format,
    ) -> Result<()> {
        if slot >= self.slot_count {
            bail!("Descriptor slot {slot} out of bounds (max {})", self.slot_count);
        }
        let desc_len = if is_uav {
            self.dev.caps.storage_texel_buffer_descriptor_size
        } else {
            self.dev.caps.uniform_texel_buffer_descriptor_size
        };
        let byte_off = self.binding_offset as usize + (slot as usize) * self.stride;
        if byte_off + self.stride > self.total_bytes as usize || desc_len > self.stride {
            bail!(
                "Descriptor write overflows buffer ({byte_off}+{} > {}, desc_len={desc_len})",
                self.stride,
                self.total_bytes
            );
        }
        if self.stride > 64 || desc_len > 64 {
            let ty = if is_uav {
                vk::DescriptorType::STORAGE_TEXEL_BUFFER
            } else {
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER
            };
            return self.write_buffer_desc(slot, ty, address, range, format);
        }

        let device_id = self.dev.device_id;
        let device_raw = self.dev.device.handle().as_raw();
        let format_raw = format.as_raw();
        let idx = texel_cache_index(device_id, device_raw, is_uav, format_raw, address, range);

        let hit = TEXEL_DESC_CACHE.with(|cell| {
            let cache = cell.borrow();
            let entry = &cache[idx];
            if entry.device_id == device_id
                && entry.device_raw == device_raw
                && entry.is_uav == is_uav
                && entry.format_raw == format_raw
                && entry.address == address
                && entry.range == range
            {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        entry.bytes.as_ptr(),
                        self.mapped.add(byte_off),
                        self.stride,
                    );
                }
                true
            } else {
                false
            }
        });
        if hit {
            #[cfg(test)]
            TEXEL_CACHE_HITS.with(|c| c.set(c.get() + 1));
            return Ok(());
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
        let (ty, data) = if is_uav {
            (
                vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                vk::DescriptorDataEXT {
                    p_storage_texel_buffer: &addr_info,
                },
            )
        } else {
            (
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                vk::DescriptorDataEXT {
                    p_uniform_texel_buffer: &addr_info,
                },
            )
        };
        let get_info = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
        let mut tmp = [0u8; 64];
        unsafe { ext_db.get_descriptor(&get_info, &mut tmp[..desc_len]) };
        unsafe {
            std::ptr::copy_nonoverlapping(tmp.as_ptr(), self.mapped.add(byte_off), self.stride);
        }

        TEXEL_DESC_CACHE.with(|cell| {
            let mut cache = cell.borrow_mut();
            cache[idx] = TexelDescCacheEntry {
                device_id,
                device_raw,
                address,
                range,
                format_raw,
                is_uav,
                bytes: tmp,
            };
        });
        #[cfg(test)]
        TEXEL_CACHE_MISSES.with(|c| c.set(c.get() + 1));
        Ok(())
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
        crate::addresses::gone(self.device_address);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn reset_texel_cache_stats() {
        TEXEL_CACHE_HITS.with(|c| c.set(0));
        TEXEL_CACHE_MISSES.with(|c| c.set(0));
    }

    fn texel_cache_stats() -> (u64, u64) {
        (
            TEXEL_CACHE_HITS.with(Cell::get),
            TEXEL_CACHE_MISSES.with(Cell::get),
        )
    }

    fn raw_texel_descriptor(
        dev: &VulkanDevice,
        is_uav: bool,
        address: vk::DeviceAddress,
        range: u64,
        format: vk::Format,
    ) -> [u8; 64] {
        let ext_db = dev.ext_descriptor_buffer.as_ref().expect("ext_db");
        let addr_info = vk::DescriptorAddressInfoEXT::default()
            .address(address)
            .range(range)
            .format(format);
        let (ty, desc_len, data) = if is_uav {
            (
                vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                dev.caps.storage_texel_buffer_descriptor_size,
                vk::DescriptorDataEXT {
                    p_storage_texel_buffer: &addr_info,
                },
            )
        } else {
            (
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                dev.caps.uniform_texel_buffer_descriptor_size,
                vk::DescriptorDataEXT {
                    p_uniform_texel_buffer: &addr_info,
                },
            )
        };
        let get_info = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
        let mut expected = [0u8; 64];
        unsafe { ext_db.get_descriptor(&get_info, &mut expected[..desc_len]) };
        expected
    }

    #[test]
    fn typed_texel_buffer_descriptor_cache_bit_exact_and_isolated() {
        let Ok(dev1) = VulkanDevice::new() else {
            return;
        };
        if !dev1.caps.has_descriptor_buffer {
            return;
        }
        let dev2 = VulkanDevice::new().expect("second VulkanDevice");
        let heap1 = DescriptorBufferHeap::new(dev1.clone(), vk::DescriptorType::MUTABLE_EXT, 32)
            .expect("heap1");
        let heap2 = DescriptorBufferHeap::new(dev2.clone(), vk::DescriptorType::MUTABLE_EXT, 32)
            .expect("heap2");

        reset_texel_cache_stats();

        let bda = heap1.device_address;
        let fmt_u32 = vk::Format::R32_UINT;
        let fmt_f32x4 = vk::Format::R32G32B32A32_SFLOAT;

        // 1. UNIFORM_TEXEL_BUFFER miss -> hit, bit-exact with vkGetDescriptorEXT.
        heap1
            .write_uniform_texel_buffer(0, bda, 256, fmt_u32)
            .expect("srv miss");
        assert_eq!(texel_cache_stats(), (0, 1));
        heap1
            .write_uniform_texel_buffer(1, bda, 256, fmt_u32)
            .expect("srv hit");
        assert_eq!(texel_cache_stats(), (1, 1));
        let exp_srv = raw_texel_descriptor(&dev1, false, bda, 256, fmt_u32);
        assert_eq!(heap1.read_raw_slot(0).unwrap(), exp_srv);
        assert_eq!(heap1.read_raw_slot(1).unwrap(), exp_srv);

        // 2. Same (bda, range, format) with STORAGE_TEXEL_BUFFER (is_uav=true) MUST MISS (no SRV/UAV alias).
        heap1
            .write_storage_texel_buffer(2, bda, 256, fmt_u32)
            .expect("uav miss");
        assert_eq!(texel_cache_stats(), (1, 2));
        heap1
            .write_storage_texel_buffer(3, bda, 256, fmt_u32)
            .expect("uav hit");
        assert_eq!(texel_cache_stats(), (2, 2));
        let exp_uav = raw_texel_descriptor(&dev1, true, bda, 256, fmt_u32);
        assert_eq!(heap1.read_raw_slot(2).unwrap(), exp_uav);
        assert_eq!(heap1.read_raw_slot(3).unwrap(), exp_uav);

        // 3. Distinct format & distinct range MUST MISS, then HIT, and stay bit-exact.
        heap1
            .write_uniform_texel_buffer(4, bda, 256, fmt_f32x4)
            .expect("fmt2 miss");
        assert_eq!(texel_cache_stats(), (2, 3));
        heap1
            .write_uniform_texel_buffer(5, bda, 256, fmt_f32x4)
            .expect("fmt2 hit");
        assert_eq!(texel_cache_stats(), (3, 3));
        assert_eq!(
            heap1.read_raw_slot(5).unwrap(),
            raw_texel_descriptor(&dev1, false, bda, 256, fmt_f32x4)
        );

        heap1
            .write_uniform_texel_buffer(6, bda, 512, fmt_u32)
            .expect("range2 miss");
        assert_eq!(texel_cache_stats(), (3, 4));
        heap1
            .write_uniform_texel_buffer(7, bda, 512, fmt_u32)
            .expect("range2 hit");
        assert_eq!(texel_cache_stats(), (4, 4));
        assert_eq!(
            heap1.read_raw_slot(7).unwrap(),
            raw_texel_descriptor(&dev1, false, bda, 512, fmt_u32)
        );

        // 4. Cross-device isolation: identical (is_uav, format, bda, range) on dev2 MUST MISS!
        heap2
            .write_uniform_texel_buffer(0, bda, 256, fmt_u32)
            .expect("dev2 miss");
        assert_eq!(texel_cache_stats(), (4, 5));
        heap2
            .write_uniform_texel_buffer(1, bda, 256, fmt_u32)
            .expect("dev2 hit");
        assert_eq!(texel_cache_stats(), (5, 5));
        assert_eq!(
            heap2.read_raw_slot(1).unwrap(),
            raw_texel_descriptor(&dev2, false, bda, 256, fmt_u32)
        );
    }
}
