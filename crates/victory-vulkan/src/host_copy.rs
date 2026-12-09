//! Zero-queue direct host-RAM texture upload/readback via `VK_EXT_host_image_copy`
//! (`vkTransitionImageLayoutEXT`, `vkCopyMemoryToImageEXT`, `vkCopyImageToMemoryEXT`).
//!
//! Allows small 2D linear and block-compressed (BC1..BC7) textures to be uploaded directly
//! into `DEVICE_LOCAL` VRAM from CPU memory without recording command buffers, allocating
//! staging buffers, or touching any GPU queue. Toggleable via `VICTORY_VK_HOST_IMAGE_COPY`
//! (default `1`), returning `Ok(false)` cleanly whenever unsupported or ineligible so callers
//! fall back seamlessly to GPU DMA/graphics uploads.

use anyhow::{Context, Result};
use ash::vk;

use crate::device::{VulkanDevice, env_flag_default_on};

/// Format texel/block layout metadata used to validate host-buffer byte footprints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatBlockLayout {
    pub block_width: u32,
    pub block_height: u32,
    pub bytes_per_block: usize,
}

/// Returns block geometry and byte size for formats supported by direct host image copy,
/// covering standard uncompressed 2D color formats and BC1..BC7 4x4 block-compressed formats.
pub fn format_block_layout(format: vk::Format) -> Option<FormatBlockLayout> {
    let uncompressed = |b: usize| {
        Some(FormatBlockLayout {
            block_width: 1,
            block_height: 1,
            bytes_per_block: b,
        })
    };
    let bc4x4 = |b: usize| {
        Some(FormatBlockLayout {
            block_width: 4,
            block_height: 4,
            bytes_per_block: b,
        })
    };
    match format {
        // 8-bit single-channel
        vk::Format::R8_UNORM
        | vk::Format::R8_SNORM
        | vk::Format::R8_UINT
        | vk::Format::R8_SINT
        | vk::Format::R8_SRGB => uncompressed(1),

        // 16-bit formats
        vk::Format::R8G8_UNORM
        | vk::Format::R8G8_SNORM
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8_SINT
        | vk::Format::R8G8_SRGB
        | vk::Format::R16_UNORM
        | vk::Format::R16_SNORM
        | vk::Format::R16_UINT
        | vk::Format::R16_SINT
        | vk::Format::R16_SFLOAT
        | vk::Format::R5G6B5_UNORM_PACK16
        | vk::Format::B5G6R5_UNORM_PACK16
        | vk::Format::A1R5G5B5_UNORM_PACK16 => uncompressed(2),

        // 32-bit formats
        vk::Format::R8G8B8A8_UNORM
        | vk::Format::R8G8B8A8_SNORM
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::R8G8B8A8_SRGB
        | vk::Format::B8G8R8A8_UNORM
        | vk::Format::B8G8R8A8_SNORM
        | vk::Format::B8G8R8A8_UINT
        | vk::Format::B8G8R8A8_SINT
        | vk::Format::B8G8R8A8_SRGB
        | vk::Format::A2B10G10R10_UNORM_PACK32
        | vk::Format::A2B10G10R10_UINT_PACK32
        | vk::Format::A2R10G10B10_UNORM_PACK32
        | vk::Format::B10G11R11_UFLOAT_PACK32
        | vk::Format::E5B9G9R9_UFLOAT_PACK32
        | vk::Format::R16G16_UNORM
        | vk::Format::R16G16_SNORM
        | vk::Format::R16G16_UINT
        | vk::Format::R16G16_SINT
        | vk::Format::R16G16_SFLOAT
        | vk::Format::R32_UINT
        | vk::Format::R32_SINT
        | vk::Format::R32_SFLOAT => uncompressed(4),

        // 64-bit formats
        vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32_SINT
        | vk::Format::R32G32_SFLOAT => uncompressed(8),

        // 128-bit formats
        vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT
        | vk::Format::R32G32B32A32_SFLOAT => uncompressed(16),

        // 4x4 block-compressed 8 bytes/block (BC1 / BC4)
        vk::Format::BC1_RGB_UNORM_BLOCK
        | vk::Format::BC1_RGB_SRGB_BLOCK
        | vk::Format::BC1_RGBA_UNORM_BLOCK
        | vk::Format::BC1_RGBA_SRGB_BLOCK
        | vk::Format::BC4_UNORM_BLOCK
        | vk::Format::BC4_SNORM_BLOCK => bc4x4(8),

        // 4x4 block-compressed 16 bytes/block (BC2 / BC3 / BC5 / BC6H / BC7)
        vk::Format::BC2_UNORM_BLOCK
        | vk::Format::BC2_SRGB_BLOCK
        | vk::Format::BC3_UNORM_BLOCK
        | vk::Format::BC3_SRGB_BLOCK
        | vk::Format::BC5_UNORM_BLOCK
        | vk::Format::BC5_SNORM_BLOCK
        | vk::Format::BC6H_UFLOAT_BLOCK
        | vk::Format::BC6H_SFLOAT_BLOCK
        | vk::Format::BC7_UNORM_BLOCK
        | vk::Format::BC7_SRGB_BLOCK => bc4x4(16),

        _ => None,
    }
}

/// Computes the minimum host byte buffer length required for a 2D `VK_EXT_host_image_copy`
/// region with optional `memory_row_length` (in texels; `0` means tightly packed to `width`).
pub fn required_host_copy_bytes(
    format: vk::Format,
    width: u32,
    height: u32,
    memory_row_length: u32,
) -> Option<usize> {
    if width == 0 || height == 0 {
        return None;
    }
    let layout = format_block_layout(format)?;
    let row_texels = if memory_row_length == 0 {
        width
    } else if memory_row_length < width {
        return None;
    } else {
        memory_row_length
    };
    let blocks_x_row = row_texels.div_ceil(layout.block_width) as usize;
    let blocks_x_last = width.div_ceil(layout.block_width) as usize;
    let blocks_y = height.div_ceil(layout.block_height) as usize;
    let row_bytes = blocks_x_row.checked_mul(layout.bytes_per_block)?;
    let last_row_bytes = blocks_x_last.checked_mul(layout.bytes_per_block)?;
    (blocks_y - 1)
        .checked_mul(row_bytes)?
        .checked_add(last_row_bytes)
}

/// Region parameters for a single 2D subresource `VK_EXT_host_image_copy` transfer.
#[derive(Clone, Copy, Debug)]
pub struct HostImageCopyRegion {
    pub mip_level: u32,
    pub array_layer: u32,
    pub offset_x: i32,
    pub offset_y: i32,
    pub width: u32,
    pub height: u32,
    /// Strided row pitch in texels (`0` = tightly packed to `width`).
    pub memory_row_length: u32,
    /// Strided slice height in texels (`0` = tightly packed to `height`).
    pub memory_image_height: u32,
    pub aspect_mask: vk::ImageAspectFlags,
}

impl HostImageCopyRegion {
    /// Creates a full-subresource 2D color region at `(0, 0)` with tightly packed rows.
    pub const fn full_2d_color(width: u32, height: u32, mip_level: u32, array_layer: u32) -> Self {
        Self {
            mip_level,
            array_layer,
            offset_x: 0,
            offset_y: 0,
            width,
            height,
            memory_row_length: 0,
            memory_image_height: 0,
            aspect_mask: vk::ImageAspectFlags::COLOR,
        }
    }
}

/// Returns `true` when `VICTORY_VK_HOST_IMAGE_COPY` (default `1`) is enabled and the device
/// supports `VK_EXT_host_image_copy`.
pub fn is_host_image_copy_enabled(dev: &VulkanDevice) -> bool {
    dev.supports_host_image_copy() && env_flag_default_on("VICTORY_VK_HOST_IMAGE_COPY")
}

/// Transitions an image subresource layout directly on the CPU via `vkTransitionImageLayoutEXT`
/// without submitting to any GPU queue.
///
/// Returns `Ok(false)` when host image copy is disabled/unsupported or the image lacks
/// `HOST_TRANSFER_EXT` usage.
pub fn transition_image_layout_host(
    dev: &VulkanDevice,
    image: vk::Image,
    image_usage: vk::ImageUsageFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    subresource_range: vk::ImageSubresourceRange,
) -> Result<bool> {
    if old_layout == new_layout {
        return Ok(true);
    }
    if !is_host_image_copy_enabled(dev)
        || !image_usage.contains(vk::ImageUsageFlags::HOST_TRANSFER_EXT)
    {
        return Ok(false);
    }
    let Some(ext_hic) = dev.ext_host_image_copy.as_ref() else {
        return Ok(false);
    };
    let transition = vk::HostImageLayoutTransitionInfoEXT::default()
        .image(image)
        .old_layout(old_layout)
        .new_layout(new_layout)
        .subresource_range(subresource_range);
    unsafe {
        ext_hic
            .transition_image_layout(std::slice::from_ref(&transition))
            .context("vkTransitionImageLayoutEXT failed")?;
    }
    Ok(true)
}

/// Uploads a 2D uncompressed or BC1..BC7 block-compressed texture subresource directly from
/// host RAM (`data`) into `image` via `VK_EXT_host_image_copy` (`vkTransitionImageLayoutEXT`
/// + `vkCopyMemoryToImageEXT`) without touching any GPU queue!
///
/// Returns:
/// - `Ok(true)` when the direct host copy completed (image subresource is in `final_layout`).
/// - `Ok(false)` for clean fallback when `VICTORY_VK_HOST_IMAGE_COPY=0`, the GPU lacks
///   `VK_EXT_host_image_copy`, `image_usage` lacks `HOST_TRANSFER_EXT`, `format` does not
///   support `HOST_IMAGE_TRANSFER_EXT`, `final_layout` is not in `copy_dst_layouts`, or
///   `data` is smaller than the required byte footprint.
/// - `Err(...)` on an unexpected Vulkan driver error during an eligible copy.
#[allow(clippy::too_many_arguments)]
pub fn copy_memory_to_image_host(
    dev: &VulkanDevice,
    image: vk::Image,
    format: vk::Format,
    image_usage: vk::ImageUsageFlags,
    old_layout: vk::ImageLayout,
    final_layout: vk::ImageLayout,
    region: HostImageCopyRegion,
    data: &[u8],
) -> Result<bool> {
    if !is_host_image_copy_enabled(dev)
        || !image_usage.contains(vk::ImageUsageFlags::HOST_TRANSFER_EXT)
        || !dev.format_supports_host_image_copy(format)
        || !dev.layout_supports_host_copy_dst(final_layout)
    {
        return Ok(false);
    }
    if region.offset_x < 0 || region.offset_y < 0 {
        return Ok(false);
    }
    let Some(required_bytes) =
        required_host_copy_bytes(format, region.width, region.height, region.memory_row_length)
    else {
        return Ok(false);
    };
    if data.len() < required_bytes {
        return Ok(false);
    }
    let Some(ext_hic) = dev.ext_host_image_copy.as_ref() else {
        return Ok(false);
    };

    if old_layout != final_layout {
        let range = vk::ImageSubresourceRange {
            aspect_mask: region.aspect_mask,
            base_mip_level: region.mip_level,
            level_count: 1,
            base_array_layer: region.array_layer,
            layer_count: 1,
        };
        let transition = vk::HostImageLayoutTransitionInfoEXT::default()
            .image(image)
            .old_layout(old_layout)
            .new_layout(final_layout)
            .subresource_range(range);
        unsafe {
            ext_hic
                .transition_image_layout(std::slice::from_ref(&transition))
                .context("vkTransitionImageLayoutEXT(copy_memory_to_image_host) failed")?;
        }
    }

    let copy_region = vk::MemoryToImageCopyEXT::default()
        .host_pointer(data.as_ptr().cast())
        .memory_row_length(region.memory_row_length)
        .memory_image_height(region.memory_image_height)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: region.aspect_mask,
            mip_level: region.mip_level,
            base_array_layer: region.array_layer,
            layer_count: 1,
        })
        .image_offset(vk::Offset3D {
            x: region.offset_x,
            y: region.offset_y,
            z: 0,
        })
        .image_extent(vk::Extent3D {
            width: region.width,
            height: region.height,
            depth: 1,
        });
    let copy_info = vk::CopyMemoryToImageInfoEXT::default()
        .dst_image(image)
        .dst_image_layout(final_layout)
        .regions(std::slice::from_ref(&copy_region));

    unsafe {
        ext_hic
            .copy_memory_to_image(&copy_info)
            .context("vkCopyMemoryToImageEXT failed")?;
    }
    Ok(true)
}

/// Reads back a 2D texture subresource directly into host RAM (`dst`) via
/// `vkCopyImageToMemoryEXT` without touching any GPU queue.
///
/// Returns `Ok(false)` cleanly when host image copy is disabled/unsupported, the image/format/
/// layout is ineligible, or `dst` is smaller than the required byte footprint.
#[allow(clippy::too_many_arguments)]
pub fn copy_image_to_memory_host(
    dev: &VulkanDevice,
    image: vk::Image,
    format: vk::Format,
    image_usage: vk::ImageUsageFlags,
    src_layout: vk::ImageLayout,
    region: HostImageCopyRegion,
    dst: &mut [u8],
) -> Result<bool> {
    if !is_host_image_copy_enabled(dev)
        || !image_usage.contains(vk::ImageUsageFlags::HOST_TRANSFER_EXT)
        || !dev.format_supports_host_image_copy(format)
        || !dev.layout_supports_host_copy_src(src_layout)
    {
        return Ok(false);
    }
    if region.offset_x < 0 || region.offset_y < 0 {
        return Ok(false);
    }
    let Some(required_bytes) =
        required_host_copy_bytes(format, region.width, region.height, region.memory_row_length)
    else {
        return Ok(false);
    };
    if dst.len() < required_bytes {
        return Ok(false);
    }
    let Some(ext_hic) = dev.ext_host_image_copy.as_ref() else {
        return Ok(false);
    };

    let copy_region = vk::ImageToMemoryCopyEXT::default()
        .host_pointer(dst.as_mut_ptr().cast())
        .memory_row_length(region.memory_row_length)
        .memory_image_height(region.memory_image_height)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: region.aspect_mask,
            mip_level: region.mip_level,
            base_array_layer: region.array_layer,
            layer_count: 1,
        })
        .image_offset(vk::Offset3D {
            x: region.offset_x,
            y: region.offset_y,
            z: 0,
        })
        .image_extent(vk::Extent3D {
            width: region.width,
            height: region.height,
            depth: 1,
        });
    let copy_info = vk::CopyImageToMemoryInfoEXT::default()
        .src_image(image)
        .src_image_layout(src_layout)
        .regions(std::slice::from_ref(&copy_region));

    unsafe {
        ext_hic
            .copy_image_to_memory(&copy_info)
            .context("vkCopyImageToMemoryEXT failed")?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::texture::{TextureDesc, VulkanTexture};

    #[test]
    fn host_copy_footprint_handles_uncompressed_and_bc_formats() {
        assert_eq!(
            required_host_copy_bytes(vk::Format::R8G8B8A8_UNORM, 16, 8, 0),
            Some(16 * 8 * 4)
        );
        // Strided row_length = 32 texels for 16x8 RGBA8: 7 * 128 + 64 = 960 bytes.
        assert_eq!(
            required_host_copy_bytes(vk::Format::R8G8B8A8_UNORM, 16, 8, 32),
            Some(7 * 32 * 4 + 16 * 4)
        );
        // BC1 (8 B per 4x4 block), 1x1 mip -> 1 block = 8 bytes.
        assert_eq!(
            required_host_copy_bytes(vk::Format::BC1_RGBA_UNORM_BLOCK, 1, 1, 0),
            Some(8)
        );
        // BC7 (16 B per 4x4 block), 16x16 -> 4*4*16 = 256 bytes.
        assert_eq!(
            required_host_copy_bytes(vk::Format::BC7_UNORM_BLOCK, 16, 16, 0),
            Some(256)
        );
        // Non-multiple-of-4 mip (5x7 BC7 -> 2x2 blocks = 64 bytes).
        assert_eq!(
            required_host_copy_bytes(vk::Format::BC7_UNORM_BLOCK, 5, 7, 0),
            Some(64)
        );
        // Reject invalid zero dims or row_length < width.
        assert_eq!(
            required_host_copy_bytes(vk::Format::R8G8B8A8_UNORM, 0, 4, 0),
            None
        );
        assert_eq!(
            required_host_copy_bytes(vk::Format::R8G8B8A8_UNORM, 16, 4, 8),
            None
        );
    }

    #[test]
    fn host_image_copy_roundtrip_rgba8_and_bc7_and_fallback_on_live_gpu() {
        let Ok(dev) = VulkanDevice::new() else {
            return;
        };
        if !is_host_image_copy_enabled(&dev) {
            return;
        }

        // 1. Uncompressed 32x32 RGBA8 direct host upload + readback (ZERO GPU queues touched!).
        let desc = TextureDesc::tex_2d(
            32,
            32,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::HOST_TRANSFER_EXT,
        );
        let tex = VulkanTexture::new(dev.clone(), &desc).expect("create HOST_TRANSFER_EXT RGBA8");
        let src: Vec<u8> = (0..(32 * 32 * 4)).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
        let region = HostImageCopyRegion::full_2d_color(32, 32, 0, 0);

        let copied = copy_memory_to_image_host(
            &dev,
            tex.image,
            tex.format,
            tex.usage,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            region,
            &src,
        )
        .expect("host copy RGBA8");
        assert!(copied, "expected VK_EXT_host_image_copy to succeed on RTX GPU");

        let mut dst = vec![0u8; src.len()];
        let read = copy_image_to_memory_host(
            &dev,
            tex.image,
            tex.format,
            tex.usage,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            region,
            &mut dst,
        )
        .expect("host readback RGBA8");
        assert!(read);
        assert_eq!(dst, src);

        // 2. Block-compressed 16x16 BC7 direct host upload + readback.
        if dev.format_supports_host_image_copy(vk::Format::BC7_UNORM_BLOCK) {
            let bc7_desc = TextureDesc::tex_2d(
                16,
                16,
                vk::Format::BC7_UNORM_BLOCK,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::HOST_TRANSFER_EXT,
            );
            let bc7_tex =
                VulkanTexture::new(dev.clone(), &bc7_desc).expect("create HOST_TRANSFER_EXT BC7");
            let bc7_src: Vec<u8> = (0..256).map(|i| ((i * 53 + 11) & 0xFF) as u8).collect();
            let bc7_region = HostImageCopyRegion::full_2d_color(16, 16, 0, 0);
            let bc7_copied = copy_memory_to_image_host(
                &dev,
                bc7_tex.image,
                bc7_tex.format,
                bc7_tex.usage,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                bc7_region,
                &bc7_src,
            )
            .expect("host copy BC7");
            assert!(bc7_copied);

            let mut bc7_dst = vec![0u8; bc7_src.len()];
            assert!(
                copy_image_to_memory_host(
                    &dev,
                    bc7_tex.image,
                    bc7_tex.format,
                    bc7_tex.usage,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    bc7_region,
                    &mut bc7_dst,
                )
                .expect("host readback BC7")
            );
            assert_eq!(bc7_dst, bc7_src);
        }

        // 3. Fallback behavior when image lacks HOST_TRANSFER_EXT or slice is undersized.
        let no_hic_tex = VulkanTexture::new_2d(
            dev.clone(),
            16,
            16,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        )
        .expect("create non-HIC texture");
        let fallback_usage = copy_memory_to_image_host(
            &dev,
            no_hic_tex.image,
            no_hic_tex.format,
            no_hic_tex.usage,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            HostImageCopyRegion::full_2d_color(16, 16, 0, 0),
            &src[..16 * 16 * 4],
        )
        .expect("fallback on missing HOST_TRANSFER_EXT");
        assert!(!fallback_usage);

        let fallback_small = copy_memory_to_image_host(
            &dev,
            tex.image,
            tex.format,
            tex.usage,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            region,
            &src[..16],
        )
        .expect("fallback on undersized slice");
        assert!(!fallback_small);
    }
}
