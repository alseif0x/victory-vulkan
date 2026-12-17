//! DXGI format -> Vulkan `VkFormat` mapping for Xbox / D3D12.X resources,
//! render targets, depth-stencil buffers, and compressed textures.

use ash::vk;

/// Translates a numeric `DXGI_FORMAT` value (0..=190) to its native `vk::Format`.
///
/// Typeless formats map to their canonical unsigned/float Vulkan equivalents so
/// dynamic rendering and texture views work cleanly with format-mutable images.
pub fn dxgi_to_vk_format(dxgi: u32) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match dxgi {
        // 128-bit
        1 | 2 => F::R32G32B32A32_SFLOAT, // TYPELESS, FLOAT
        3 => F::R32G32B32A32_UINT,
        4 => F::R32G32B32A32_SINT,
        // 96-bit
        5 | 6 => F::R32G32B32_SFLOAT,
        7 => F::R32G32B32_UINT,
        8 => F::R32G32B32_SINT,
        // 64-bit
        9 | 10 => F::R16G16B16A16_SFLOAT,
        11 => F::R16G16B16A16_UNORM,
        12 => F::R16G16B16A16_UINT,
        13 => F::R16G16B16A16_SNORM,
        14 => F::R16G16B16A16_SINT,
        15 | 16 => F::R32G32_SFLOAT,
        17 => F::R32G32_UINT,
        18 => F::R32G32_SINT,
        19 | 20 => F::D32_SFLOAT_S8_UINT, // R32G8X24_TYPELESS / D32_FLOAT_S8X24_UINT
        21 | 22 => F::D32_SFLOAT_S8_UINT,
        // 32-bit packed
        23 | 24 => F::A2B10G10R10_UNORM_PACK32, // R10G10B10A2_TYPELESS / UNORM
        25 => F::A2B10G10R10_UINT_PACK32,
        26 => F::B10G11R11_UFLOAT_PACK32, // R11G11B10_FLOAT
        // 32-bit RGBA8
        27 | 28 => F::R8G8B8A8_UNORM,
        29 => F::R8G8B8A8_SRGB,
        30 => F::R8G8B8A8_UINT,
        31 => F::R8G8B8A8_SNORM,
        32 => F::R8G8B8A8_SINT,
        // 32-bit RG16
        33 | 34 => F::R16G16_SFLOAT,
        35 => F::R16G16_UNORM,
        36 => F::R16G16_UINT,
        37 => F::R16G16_SNORM,
        38 => F::R16G16_SINT,
        // 32-bit R32 / D32
        39 | 41 => F::R32_SFLOAT, // R32_TYPELESS / R32_FLOAT
        40 => F::D32_SFLOAT,
        42 => F::R32_UINT,
        43 => F::R32_SINT,
        // 32-bit D24S8
        44..=47 => F::D24_UNORM_S8_UINT,
        // 16-bit RG8
        48 | 49 => F::R8G8_UNORM,
        50 => F::R8G8_UINT,
        51 => F::R8G8_SNORM,
        52 => F::R8G8_SINT,
        // 16-bit R16 / D16
        53 | 54 => F::R16_SFLOAT,
        55 => F::D16_UNORM,
        56 => F::R16_UNORM,
        57 => F::R16_UINT,
        58 => F::R16_SNORM,
        59 => F::R16_SINT,
        // 8-bit R8 / A8
        60 | 61 => F::R8_UNORM,
        62 => F::R8_UINT,
        63 => F::R8_SNORM,
        64 => F::R8_SINT,
        65 => F::R8_UNORM, // A8_UNORM
        // Shared exponent
        67 => F::E5B9G9R9_UFLOAT_PACK32, // R9G9B9E5_SHAREDEXP
        // Block-compressed BC1..BC7
        70 | 71 => F::BC1_RGBA_UNORM_BLOCK,
        72 => F::BC1_RGBA_SRGB_BLOCK,
        73 | 74 => F::BC2_UNORM_BLOCK,
        75 => F::BC2_SRGB_BLOCK,
        76 | 77 => F::BC3_UNORM_BLOCK,
        78 => F::BC3_SRGB_BLOCK,
        79 | 80 => F::BC4_UNORM_BLOCK,
        81 => F::BC4_SNORM_BLOCK,
        82 | 83 => F::BC5_UNORM_BLOCK,
        84 => F::BC5_SNORM_BLOCK,
        // 16-bit packed
        85 => F::B5G6R5_UNORM_PACK16,
        86 => F::B5G5R5A1_UNORM_PACK16,
        // BGRA8 / BGRX8
        87 | 88 | 90 | 92 => F::B8G8R8A8_UNORM,
        91 | 93 => F::B8G8R8A8_SRGB,
        // BC6H / BC7
        94 | 95 => F::BC6H_UFLOAT_BLOCK,
        96 => F::BC6H_SFLOAT_BLOCK,
        97 | 98 => F::BC7_UNORM_BLOCK,
        99 => F::BC7_SRGB_BLOCK,
        // 16-bit B4G4R4A4
        115 => F::B4G4R4A4_UNORM_PACK16,
        // Console 16-bit depth-stencil aliases (promoted to D24_UNORM_S8_UINT on desktop GPUs)
        118..=120 => F::D24_UNORM_S8_UINT,
        _ => return None,
    })
}

/// Returns `true` if `format` is a depth or depth-stencil Vulkan format.
pub fn is_depth_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::D16_UNORM
            | vk::Format::X8_D24_UNORM_PACK32
            | vk::Format::D32_SFLOAT
            | vk::Format::D16_UNORM_S8_UINT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT
    )
}

/// Returns `true` if `format` includes a stencil aspect.
pub fn has_stencil_aspect(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::S8_UINT
            | vk::Format::D16_UNORM_S8_UINT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT
    )
}
