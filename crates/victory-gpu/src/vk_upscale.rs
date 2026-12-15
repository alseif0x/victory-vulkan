//! Native Vulkan 1.3 NIS Sharpening + `fidelityfx` Vulkan Upscaler Bridge.
//!
//! Two complementary capabilities under `VICTORY_BACKEND=vulkan`:
//!
//! 1. **Post-present NIS Sharpening (`maybe_sharpen_present_base`)**:
//!    Runs NVIDIA Image Scaling SDK v1.0.3 `NVSharpen` (MIT, `nis/NIS_Scaler.h`,
//!    precompiled to verified SPIR-V 1.6 via `glslangValidator` + `spirv-val`)
//!    directly on the base 3D scene plane BEFORE `PlaneCompositor` alpha-composites
//!    the crisp UI/HUD overlay onto the Vulkan swapchain (~0.15 ms cost, zero UI
//!    halos, zero extra swapchain blit).
//!    - Controlled by `VICTORY_VK_SHARPEN` (`0.0..=1.0`).
//!    - Default when unset: `0.35` if `VICTORY_RENDER_SCALE` / `LARP_RENDER_SCALE`
//!      or custom `VICTORY_RESOLUTION` / `LARP_RESOLUTION` is active, else `0.0`.
//!    - `VICTORY_VK_SHARPEN=0` disables completely with 0 allocations and 0 overhead.
//!
//! 2. **Native Vulkan `fidelityfx` (`ffxCreateContext` / `ffxDispatch`) Bridge**:
//!    When `amd_fidelityfx_loader_xbox.dll` is intercepted under
//!    `VICTORY_VK_BYPASS_D3D12=1`:
//!    - Default safe mode (`VICTORY_VK_FSR` unset and `VICTORY_VK_UPSCALE` unset or
//!      `passthrough`): leaves the title's own TAAU / FidelityFX shaders running
//!      natively on Vulkan, paired with post-present NIS sharpening.
//!    - `VICTORY_VK_FSR=1`: dynamically loads AMD FidelityFX FSR 3.1 Vulkan
//!      (`amd_fidelityfx_loader_vk.dll` / `amd_fidelityfx_upscaler_vk.dll` /
//!      `amd_fidelityfx_vk.dll` / `ffx_fsr3upscaler_vk.dll` if present on disk)
//!      and dispatches directly onto our native `VkCommandBuffer` using real
//!      `VkImage` handles (color, depth, motion vectors, exposure, reactive mask,
//!      transparency mask, output).
//!    - `VICTORY_VK_UPSCALE=nis`: built-in single-pass Vulkan compute 5-tap
//!      Catmull-Rom spatial upscaler + HDR-safe Perceptual Reinhard RCAS / SDR CAS
//!      (`vk_upscale_cas.spv`) operating on the render viewport `[0..render_size]`
//!      into `output`.
//!
//! 3. **Auto Texture Mip-Bias (`mip_bias`)**:
//!    Automatic negative texture LOD bias when upscaling is active
//!    (`VICTORY_MIP_BIAS` / `LARP_MIP_BIAS`), returning `0.0` at native 1.0x.

use std::collections::HashMap;
use std::ffi::c_void;
#[cfg(all(windows, feature = "vulkan"))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Default post-present NIS sharpening strength when custom render scale or
/// custom output resolution is active and `VICTORY_VK_SHARPEN` is unset.
pub const DEFAULT_SCALED_SHARPEN: f32 = 0.35;

/// `NVSharpen` compute tile dimensions (NVIDIA `NISOptimizer` optimal config).
pub const NIS_BLOCK_WIDTH: u32 = 32;
pub const NIS_BLOCK_HEIGHT: u32 = 32;
pub const NIS_THREAD_GROUP_SIZE: u32 = 128;

/// `vk_upscale_cas.comp` compute workgroup dimensions.
pub const CAS_GROUP_SIZE: u32 = 16;

/// Precompiled, `spirv-val`-verified Vulkan 1.3 SPIR-V compute shaders.
pub const NIS_SHARPEN_SDR_SPV: &[u8] = include_bytes!("nis/nis_sharpen_sdr.spv");
pub const NIS_SHARPEN_HDR_SPV: &[u8] = include_bytes!("nis/nis_sharpen_hdr.spv");
pub const VK_UPSCALE_CAS_SPV: &[u8] = include_bytes!("nis/vk_upscale_cas.spv");

// FidelityFX API constants (SDK public ABI).
pub const FFX_OK: u32 = 0;
pub const FFX_ERROR: u32 = 1;
pub const FFX_PARAMETER: u32 = 6;
pub const FFX_CREATE_BACKEND_VK: u64 = 0x0000_0003;
pub const FFX_CREATE_UPSCALE: u64 = 0x0001_0000;
pub const FFX_DISPATCH_UPSCALE: u64 = 0x0001_0001;
pub const FFX_QUERY_JITTER_PHASE_COUNT: u64 = 0x0001_0004;
pub const FFX_QUERY_JITTER_OFFSET: u64 = 0x0001_0005;
pub const FFX_QUERY_GPU_MEMORY: u64 = 0x0001_0008;
pub const FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE: u32 = 1 << 0;
pub const FFX_STATE_UNORDERED_ACCESS: u32 = 1 << 1;
pub const FFX_STATE_COMPUTE_READ: u32 = 1 << 2;

/// Tag prefix distinguishing synthetic Vulkan upscaler context handles from
/// title-allocated `amd_fidelityfx_loader_xbox.dll` pointers.
const VK_CTX_TAG: usize = 0x564B_5550_0000_0000;
const VK_CTX_MASK: usize = 0xFFFF_FFFF_0000_0000;

/// Selected `fidelityfx` Vulkan interception mode (`VICTORY_VK_UPSCALE` / `VICTORY_VK_FSR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VkUpscaleMode {
    /// Default safe mode: do not intercept `ffxDispatch`; let the title's own
    /// TAAU / FidelityFX shaders execute natively on Vulkan + optional NIS sharpen.
    Passthrough,
    /// Built-in Vulkan compute Catmull-Rom spatial upscale + CAS sharpen pass.
    Nis,
    /// Dynamic AMD FidelityFX FSR 3.1 Vulkan DLL (falls back to `Nis` or
    /// `Passthrough` if the DLL is absent or refuses context creation).
    Fsr3Vk,
}

/// Parameters captured from `ffxCreateContextDescUpscale`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VkFfxCreateDesc {
    pub flags: u32,
    pub max_render: [u32; 2],
    pub max_output: [u32; 2],
}

/// Complete Vulkan-side upscaling dispatch captured from `ffxDispatchDescUpscale`.
#[derive(Clone, Debug)]
pub struct VkUpscaleDispatch {
    pub context_handle: usize,
    /// `[color, depth, motion_vectors, exposure, reactive, transparency, output]`
    /// as `(guest_resource_ptr, ffx_resource_state)`.
    pub resources: [(usize, u32); 7],
    pub jitter: [f32; 2],
    pub motion_scale: [f32; 2],
    pub render_size: [u32; 2],
    pub upscale_size: [u32; 2],
    pub enable_sharpening: bool,
    pub sharpness: f32,
    pub frame_time_delta: f32,
    pub pre_exposure: f32,
    pub reset: bool,
    pub camera_near: f32,
    pub camera_far: f32,
    pub camera_fov_y: f32,
    pub view_space_to_meters: f32,
    pub create_flags: u32,
    pub dispatch_flags: u32,
}

/// `NISConfig` (`NIS_Config.h`), matching the 112-byte `cb` push-constant block
/// in `nis_sharpen_sdr.comp` and `nis_sharpen_hdr.comp`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NisConfig {
    pub detect_ratio: f32,
    pub detect_thres: f32,
    pub min_contrast_ratio: f32,
    pub ratio_norm: f32,
    pub contrast_boost: f32,
    pub eps: f32,
    pub sharp_start_y: f32,
    pub sharp_scale_y: f32,
    pub sharp_strength_min: f32,
    pub sharp_strength_scale: f32,
    pub sharp_limit_min: f32,
    pub sharp_limit_scale: f32,
    pub scale: [f32; 2],
    pub dst_norm: [f32; 2],
    pub src_norm: [f32; 2],
    pub input_viewport: [u32; 4],
    pub output_viewport: [u32; 4],
    pub reserved: [f32; 2],
}

const _: () = assert!(std::mem::size_of::<NisConfig>() == 112);

impl NisConfig {
    /// Exact `NVSharpenUpdateConfig` (`NIS_Config.h`) for a `width x height`
    /// image at `sharpness` in `0.0..=1.0`, in SDR (`hdr = false`) or Linear HDR
    /// (`hdr = true`) mode.
    pub fn for_sharpen(sharpness: f32, width: u32, height: u32, hdr: bool) -> Self {
        let w = width.max(1);
        let h = height.max(1);
        let slider = sharpness.clamp(0.0, 1.0) - 0.5;
        let (max_scale, min_scale, limit_scale) = if slider >= 0.0 {
            (1.25, 1.25, 1.25)
        } else {
            (1.75, 1.0, 1.0)
        };
        let (detect_thres, min_contrast, max_contrast, start_y, end_y) = if hdr {
            (32.0 / 1024.0, 1.5, 5.0, 0.3, 0.5)
        } else {
            (64.0 / 1024.0, 2.0, 10.0, 0.45, 0.9)
        };
        let (strength_min, strength_max, limit_min, limit_max) = if hdr {
            (
                (0.4 + slider * min_scale * 1.1f32).max(0.0),
                2.2 + slider * max_scale * 1.8,
                (0.10 + slider * limit_scale * 0.28f32).max(0.06),
                0.6 + slider * limit_scale * 0.6,
            )
        } else {
            (
                (0.4 + slider * min_scale * 1.2f32).max(0.0),
                1.6 + slider * max_scale * 1.8,
                (0.14 + slider * limit_scale * 0.32f32).max(0.1),
                0.5 + slider * limit_scale * 0.6,
            )
        };
        let norm = [1.0 / w as f32, 1.0 / h as f32];
        Self {
            detect_ratio: 2.0 * 1127.0 / 1024.0,
            detect_thres,
            min_contrast_ratio: min_contrast,
            ratio_norm: 1.0 / (max_contrast - min_contrast),
            contrast_boost: 1.0,
            eps: 1.0 / 255.0,
            sharp_start_y: start_y,
            sharp_scale_y: 1.0 / (end_y - start_y),
            sharp_strength_min: strength_min,
            sharp_strength_scale: strength_max - strength_min,
            sharp_limit_min: limit_min,
            sharp_limit_scale: limit_max - limit_min,
            scale: [1.0, 1.0],
            dst_norm: norm,
            src_norm: norm,
            input_viewport: [0, 0, w, h],
            output_viewport: [0, 0, w, h],
            reserved: [0.0; 2],
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `NisConfig` is `#[repr(C)]` plain-old-data with no padding bytes.
        unsafe {
            std::slice::from_raw_parts(
                (self as *const Self).cast::<u8>(),
                std::mem::size_of::<Self>(),
            )
        }
    }
}

/// Push constants for `vk_upscale_cas.comp` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct UpscaleCasParams {
    pub uv_scale: [f32; 2],
    pub uv_min: [f32; 2],
    pub uv_max: [f32; 2],
    pub src_texel: [f32; 2],
    pub out_size: [u32; 2],
    pub sharpness: f32,
    pub flags: u32,
}

const _: () = assert!(std::mem::size_of::<UpscaleCasParams>() == 48);

impl UpscaleCasParams {
    pub fn new(
        src_size: [u32; 2],
        render_size: [u32; 2],
        out_size: [u32; 2],
        sharpness: f32,
        hdr: bool,
    ) -> Self {
        let sw = src_size[0].max(1) as f32;
        let sh = src_size[1].max(1) as f32;
        let rw = render_size[0].clamp(1, src_size[0].max(1)) as f32;
        let rh = render_size[1].clamp(1, src_size[1].max(1)) as f32;
        let uv_min = [0.5 / sw, 0.5 / sh];
        let uv_max = [
            ((rw - 0.5) / sw).max(uv_min[0]),
            ((rh - 0.5) / sh).max(uv_min[1]),
        ];
        Self {
            uv_scale: [(rw / sw).clamp(0.0, 1.0), (rh / sh).clamp(0.0, 1.0)],
            uv_min,
            uv_max,
            src_texel: [1.0 / sw, 1.0 / sh],
            out_size: [out_size[0].max(1), out_size[1].max(1)],
            sharpness: if sharpness.is_finite() {
                sharpness.clamp(0.0, 1.0)
            } else {
                0.0
            },
            flags: u32::from(hdr),
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `UpscaleCasParams` is `#[repr(C)]` POD with no padding.
        unsafe {
            std::slice::from_raw_parts(
                (self as *const Self).cast::<u8>(),
                std::mem::size_of::<Self>(),
            )
        }
    }
}

/// Decodes little-endian SPIR-V bytes into 32-bit words.
pub fn spv_bytes_to_words(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0, "SPIR-V byte slice must be 4-byte aligned");
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

// ---------------------------------------------------------------------------
// Environment Parsing & Runtime Controls
// ---------------------------------------------------------------------------

/// Parses `VICTORY_VK_SHARPEN` with automatic `0.35` default when custom render
/// scale or resolution is active (`scaled_or_custom_res == true`), else `0.0`.
pub fn parse_sharpen_env(raw: Option<&str>, scaled_or_custom_res: bool) -> f32 {
    let default = if scaled_or_custom_res {
        DEFAULT_SCALED_SHARPEN
    } else {
        0.0
    };
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return default;
    };
    if s.eq_ignore_ascii_case("off") || s.eq_ignore_ascii_case("false") {
        return 0.0;
    }
    if s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true") {
        return DEFAULT_SCALED_SHARPEN;
    }
    match s.parse::<f32>() {
        Ok(v) if v.is_finite() => v.clamp(0.0, 1.0),
        _ => default,
    }
}

/// Parses `VICTORY_VK_UPSCALE` and `VICTORY_VK_FSR` into the requested mode.
pub fn parse_upscale_mode(vk_upscale: Option<&str>, vk_fsr: Option<&str>) -> VkUpscaleMode {
    let fsr_on = vk_fsr.map(str::trim).is_some_and(|v| {
        v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
    });
    if fsr_on {
        return VkUpscaleMode::Fsr3Vk;
    }
    let Some(u) = vk_upscale.map(str::trim).filter(|s| !s.is_empty()) else {
        return VkUpscaleMode::Passthrough;
    };
    if u.eq_ignore_ascii_case("nis") || u.eq_ignore_ascii_case("cas") {
        VkUpscaleMode::Nis
    } else if u.eq_ignore_ascii_case("fsr") || u.eq_ignore_ascii_case("fsr3") {
        VkUpscaleMode::Fsr3Vk
    } else {
        VkUpscaleMode::Passthrough
    }
}

fn has_nonempty_env(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .is_some_and(|v| !v.trim().is_empty())
}

fn scaled_or_custom_resolution_active() -> bool {
    has_nonempty_env("VICTORY_RENDER_SCALE")
        || has_nonempty_env("LARP_RENDER_SCALE")
        || has_nonempty_env("VICTORY_RESOLUTION")
        || has_nonempty_env("LARP_RESOLUTION")
}

static SHARPEN_INIT: OnceLock<()> = OnceLock::new();
static SHARPEN_BITS: AtomicU32 = AtomicU32::new(0);

/// Returns the current post-present Vulkan NIS sharpening strength (`0.0..=1.0`).
/// `0.0` disables sharpening completely with zero GPU/VRAM overhead.
pub fn sharpen_strength() -> f32 {
    SHARPEN_INIT.get_or_init(|| {
        let scaled = scaled_or_custom_resolution_active();
        let raw = std::env::var("VICTORY_VK_SHARPEN").ok();
        let s = parse_sharpen_env(raw.as_deref(), scaled);
        SHARPEN_BITS.store(s.to_bits(), Relaxed);
        if s > 0.0 {
            tracing::info!(
                strength = s,
                scaled_default = raw.is_none() && scaled,
                "[victory-vulkan] NIS post-present sharpening enabled (VICTORY_VK_SHARPEN)"
            );
        }
    });
    f32::from_bits(SHARPEN_BITS.load(Relaxed))
}

/// Dynamically overrides the post-present NIS sharpening strength (`0.0..=1.0`).
pub fn set_sharpen_strength(strength: f32) {
    let _ = sharpen_strength();
    let s = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    SHARPEN_BITS.store(s.to_bits(), Relaxed);
}

/// Returns the configured Vulkan `fidelityfx` upscaler mode.
pub fn upscale_mode() -> VkUpscaleMode {
    static MODE: OnceLock<VkUpscaleMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = parse_upscale_mode(
            std::env::var("VICTORY_VK_UPSCALE").ok().as_deref(),
            std::env::var("VICTORY_VK_FSR").ok().as_deref(),
        );
        if m != VkUpscaleMode::Passthrough {
            tracing::info!(
                mode = ?m,
                "[victory-vulkan] FidelityFX Vulkan upscaler bridge mode configured"
            );
        }
        m
    })
}

/// Whether `amd_fidelityfx_loader_xbox.dll` should be intercepted by the native
/// Vulkan upscaler bridge (`bypass_d3d12=1` and `VICTORY_VK_FSR=1` or
/// `VICTORY_VK_UPSCALE=nis`).
pub fn intercept_active() -> bool {
    #[cfg(all(windows, feature = "vulkan"))]
    {
        crate::vulkan_bridge::bypass_d3d12() && upscale_mode() != VkUpscaleMode::Passthrough
    }
    #[cfg(not(all(windows, feature = "vulkan")))]
    {
        false
    }
}

/// Whether `handle` is a synthetic Vulkan upscaler context handle created by
/// [`ffx_create_context`].
#[inline]
pub fn ffx_is_vk_context(handle: usize) -> bool {
    handle != 0 && (handle & VK_CTX_MASK) == VK_CTX_TAG
}

// ---------------------------------------------------------------------------
// Auto Texture Mip-Bias (`VICTORY_MIP_BIAS` / `LARP_MIP_BIAS`)
// ---------------------------------------------------------------------------

pub mod mip_bias {
    //! Automatic texture LOD bias adjustment when upscaling is active.
    //!
    //! Ported from VODKA v0.7.1 `mip_bias.rs` for native Vulkan samplers.
    //! Controlled by `VICTORY_MIP_BIAS` (takes precedence) and `LARP_MIP_BIAS`:
    //! - Unset / empty / `auto`: `(render_scale.log2() - 1.0).clamp(-3.0, 0.0)`
    //!   when `render_scale < 0.999` (NVIDIA DLSS Programming Guide 3.5 formula;
    //!   `-1.585` at 720p->1080p, `-2.0` at 50%), and strictly `0.0` at native
    //!   1.0x resolution (zero impact on native rendering).
    //! - `auto-soft`: `render_scale.log2().clamp(-3.0, 0.0)` when
    //!   `render_scale < 0.999`, else `0.0` (AMD FSR / Intel XeSS softer bound).
    //! - `off` / `false` / `0`: disabled (`0.0` delta, samplers untouched).
    //! - Explicit finite float (e.g. `-1.0`, `-1.5`): fixed offset clamped to
    //!   `[-15.0, 15.0]` (within NVIDIA `maxSamplerLodBias = 15.0` and Vulkan/D3D12 limits).

    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

    /// Primary environment variable name (takes precedence over [`LEGACY_ENV`]).
    pub const ENV_VAR: &str = "VICTORY_MIP_BIAS";
    /// Legacy VODKA-compatible environment variable fallback.
    pub const LEGACY_ENV: &str = "LARP_MIP_BIAS";

    /// Minimum sampler mip LOD bias (`-15.0`, safely within NVIDIA `maxSamplerLodBias = 15.0`).
    pub const MIP_LOD_BIAS_MIN: f32 = -15.0;
    /// Maximum sampler mip LOD bias (`15.0`, safely within NVIDIA `maxSamplerLodBias = 15.0`).
    pub const MIP_LOD_BIAS_MAX: f32 = 15.0;

    /// Clamping range for automatic negative mip bias (`[-3.0, 0.0]`).
    pub const AUTO_BIAS_MIN: f32 = -3.0;
    pub const AUTO_BIAS_MAX: f32 = 0.0;

    /// Scale threshold below which upscaling is considered active (`< 0.999`).
    /// At native 1.0x (`>= 0.999`), auto mip bias strictly returns `0.0`.
    pub const NATIVE_SCALE_THRESHOLD: f32 = 0.999;

    /// Configured mip-bias policy.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum Mode {
        Off,
        Auto,
        AutoSoft,
        Offset(f32),
    }

    static MODE: OnceLock<Mode> = OnceLock::new();
    /// Active `render_width / display_width` ratio as `f32::to_bits` (`0` = unset).
    static RENDER_RATIO_BITS: AtomicU32 = AtomicU32::new(0);
    /// Precomputed bias delta as `f32::to_bits` for lock-free single-load reads.
    static BIAS_DELTA_BITS: AtomicU32 = AtomicU32::new(0);

    /// Parses a single mip-bias value (`off`, `0`, `auto`, `auto-soft`, or finite float).
    /// Unreadable or non-finite values fall back to [`Mode::Off`].
    pub fn parse_value(raw: &str) -> Mode {
        let s = raw.trim();
        if s.is_empty() {
            return Mode::Auto;
        }
        if s.eq_ignore_ascii_case("off")
            || s.eq_ignore_ascii_case("false")
            || s.eq_ignore_ascii_case("none")
            || s.eq_ignore_ascii_case("disabled")
        {
            return Mode::Off;
        }
        if s.eq_ignore_ascii_case("auto")
            || s.eq_ignore_ascii_case("on")
            || s.eq_ignore_ascii_case("true")
        {
            return Mode::Auto;
        }
        if s.eq_ignore_ascii_case("auto-soft") || s.eq_ignore_ascii_case("soft") {
            return Mode::AutoSoft;
        }
        match s.parse::<f32>() {
            Ok(v) if v.is_finite() => {
                if v == 0.0 {
                    Mode::Off
                } else {
                    Mode::Offset(v.clamp(MIP_LOD_BIAS_MIN, MIP_LOD_BIAS_MAX))
                }
            }
            _ => Mode::Off,
        }
    }

    /// Parses `(VICTORY_MIP_BIAS, LARP_MIP_BIAS)` with `VICTORY_MIP_BIAS` taking
    /// precedence. When both are unset or empty, defaults to [`Mode::Auto`].
    pub fn parse_env(victory_raw: Option<&str>, larp_raw: Option<&str>) -> Mode {
        if let Some(v) = victory_raw.map(str::trim).filter(|s| !s.is_empty()) {
            return parse_value(v);
        }
        if let Some(v) = larp_raw.map(str::trim).filter(|s| !s.is_empty()) {
            return parse_value(v);
        }
        Mode::Auto
    }

    /// Computes the mip LOD bias delta for `(mode, scale)`. Always finite.
    /// Strictly returns `0.0` at native scale (`scale >= 0.999`) or when `scale` is `None`.
    pub fn compute_offset(mode: Mode, scale: Option<f32>) -> f32 {
        match mode {
            Mode::Off => 0.0,
            Mode::Auto => match scale {
                Some(r) if r.is_finite() && r > 0.0 && r < NATIVE_SCALE_THRESHOLD => {
                    (r.log2() - 1.0).clamp(AUTO_BIAS_MIN, AUTO_BIAS_MAX)
                }
                _ => 0.0,
            },
            Mode::AutoSoft => match scale {
                Some(r) if r.is_finite() && r > 0.0 && r < NATIVE_SCALE_THRESHOLD => {
                    r.log2().clamp(AUTO_BIAS_MIN, AUTO_BIAS_MAX)
                }
                _ => 0.0,
            },
            Mode::Offset(v) => {
                if v.is_finite() {
                    v.clamp(MIP_LOD_BIAS_MIN, MIP_LOD_BIAS_MAX)
                } else {
                    0.0
                }
            }
        }
    }

    /// Parses a single render-scale env value (finite float > 0, optional `%`,
    /// or common preset name) into a render-to-display width ratio.
    pub fn parse_render_scale_value(raw: &str) -> Option<f32> {
        let s = raw.trim();
        if s.is_empty() {
            return None;
        }
        if s.eq_ignore_ascii_case("native") || s.eq_ignore_ascii_case("dlaa") {
            return Some(1.0);
        }
        if s.eq_ignore_ascii_case("quality") {
            return Some(2.0 / 3.0);
        }
        if s.eq_ignore_ascii_case("balanced") {
            return Some(0.58);
        }
        if s.eq_ignore_ascii_case("performance") {
            return Some(0.5);
        }
        if s.eq_ignore_ascii_case("ultra-performance")
            || s.eq_ignore_ascii_case("ultra_performance")
        {
            return Some(1.0 / 3.0);
        }
        if let Some(pct) = s.strip_suffix('%') {
            return pct
                .trim()
                .parse::<f32>()
                .ok()
                .map(|v| v / 100.0)
                .filter(|r| r.is_finite() && *r > 0.0);
        }
        s.parse::<f32>()
            .ok()
            .filter(|r| r.is_finite() && *r > 0.0)
    }

    /// Parses `(VICTORY_RENDER_SCALE, LARP_RENDER_SCALE)` with `VICTORY_RENDER_SCALE`
    /// taking precedence.
    pub fn parse_render_scale_env(
        victory_raw: Option<&str>,
        larp_raw: Option<&str>,
    ) -> Option<f32> {
        if let Some(v) = victory_raw.map(str::trim).filter(|s| !s.is_empty()) {
            return parse_render_scale_value(v);
        }
        if let Some(v) = larp_raw.map(str::trim).filter(|s| !s.is_empty()) {
            return parse_render_scale_value(v);
        }
        None
    }

    /// Returns the active [`Mode`] parsed from `VICTORY_MIP_BIAS` / `LARP_MIP_BIAS`.
    /// On first initialization, also seeds `RENDER_RATIO_BITS` from
    /// `VICTORY_RENDER_SCALE` / `LARP_RENDER_SCALE` (if still unset) so boot-time
    /// samplers and default passthrough mode receive automatic mip-bias without
    /// waiting for Frame 1's `ffx_dispatch`. Native `>= 0.999` or unset still
    /// strictly yields `0.0`.
    pub fn mode() -> Mode {
        *MODE.get_or_init(|| {
            let v = std::env::var(ENV_VAR).ok();
            let l = std::env::var(LEGACY_ENV).ok();
            let m = parse_env(v.as_deref(), l.as_deref());
            let rs_v = std::env::var("VICTORY_RENDER_SCALE").ok();
            let rs_l = std::env::var("LARP_RENDER_SCALE").ok();
            if let Some(seeded) = parse_render_scale_env(rs_v.as_deref(), rs_l.as_deref()) {
                let _ = RENDER_RATIO_BITS.compare_exchange(
                    0,
                    seeded.to_bits(),
                    Relaxed,
                    Relaxed,
                );
            }
            let ratio = render_scale();
            let delta = compute_offset(m, ratio);
            BIAS_DELTA_BITS.store(delta.to_bits(), Relaxed);
            if v.is_some() || l.is_some() || delta != 0.0 {
                tracing::info!(
                    mode = ?m,
                    scale = ?ratio,
                    delta,
                    "[victory-vulkan] texture mip-bias policy initialized (VICTORY_MIP_BIAS)"
                );
            }
            m
        })
    }

    /// Returns the last reported render-to-display scale ratio (`None` if unset).
    #[inline]
    pub fn render_scale() -> Option<f32> {
        let bits = RENDER_RATIO_BITS.load(Relaxed);
        (bits != 0).then(|| f32::from_bits(bits))
    }

    /// Updates the active render-to-display scale (`render_width / upscale_width`)
    /// used by `auto` and `auto-soft`. Pass `None` or `Some(1.0)` when upscaling
    /// is inactive or at native resolution.
    pub fn set_scale(scale: Option<f32>) {
        let bits = scale
            .filter(|r| r.is_finite() && *r > 0.0)
            .map_or(0, f32::to_bits);
        RENDER_RATIO_BITS.store(bits, Relaxed);
        let delta = compute_offset(mode(), render_scale());
        BIAS_DELTA_BITS.store(delta.to_bits(), Relaxed);
    }

    /// Seeds the render-to-display scale only if still unset (`0`), returning
    /// `true` if seeded. Ensures `mode()` (and any `VICTORY_RENDER_SCALE` /
    /// `LARP_RENDER_SCALE` boot seed) runs first.
    pub fn seed_scale_if_unset(scale: Option<f32>) -> bool {
        let _ = mode();
        let Some(r) = scale.filter(|r| r.is_finite() && *r > 0.0) else {
            return false;
        };
        if RENDER_RATIO_BITS
            .compare_exchange(0, r.to_bits(), Relaxed, Relaxed)
            .is_ok()
        {
            let delta = compute_offset(mode(), render_scale());
            BIAS_DELTA_BITS.store(delta.to_bits(), Relaxed);
            true
        } else {
            false
        }
    }

    /// Lock-free read of the current texture mip LOD bias delta (`0.0` at native scale).
    #[inline]
    pub fn bias_delta() -> f32 {
        let _ = mode();
        f32::from_bits(BIAS_DELTA_BITS.load(Relaxed))
    }

    /// Applies an explicit `delta` to `original_bias`, returning `original_bias`
    /// untouched when `delta == 0.0` and clamping to `[-15.0, 15.0]` otherwise.
    #[inline]
    pub fn adjust_sampler_bias_with_delta(original_bias: f32, delta: f32) -> f32 {
        if delta == 0.0 || !delta.is_finite() {
            return original_bias;
        }
        let base = if original_bias.is_finite() {
            original_bias
        } else {
            0.0
        };
        (base + delta).clamp(MIP_LOD_BIAS_MIN, MIP_LOD_BIAS_MAX)
    }

    /// Applies the active [`bias_delta`] to a sampler's `original_bias`.
    /// Returns `original_bias` unchanged when `bias_delta() == 0.0` (native 1.0x
    /// or disabled), else `(original_bias + delta).clamp(-15.0, 15.0)`.
    #[inline]
    pub fn adjust_sampler_bias(original_bias: f32) -> f32 {
        adjust_sampler_bias_with_delta(original_bias, bias_delta())
    }

    /// Returns whether a sampler with the given filter/LOD properties is eligible
    /// for automatic mip-bias adjustment (matches VODKA v0.7.1 `mip_bias::apply`:
    /// leaves comparison samplers, min/max reduction samplers, flat-LOD samplers,
    /// and pure point-filtered samplers untouched).
    #[inline]
    pub fn should_adjust_sampler(
        is_comparison: bool,
        is_min_max_reduction: bool,
        is_point_only: bool,
        min_lod: f32,
        max_lod: f32,
    ) -> bool {
        !is_comparison
            && !is_min_max_reduction
            && !is_point_only
            && min_lod.is_finite()
            && max_lod.is_finite()
            && min_lod < max_lod
    }
}

// ---------------------------------------------------------------------------
// FSR 3.1 Discontinuity Reset Tracking & Parameter Sanitization
// ---------------------------------------------------------------------------

/// Maximum valid `frame_time_delta` (ms) before forcing an FSR history reset.
pub const FSR_MAX_VALID_FRAME_TIME_MS: f32 = 500.0;
/// Maximum wall-clock gap (ms) between FSR dispatches before forcing a reset.
pub const FSR_MAX_DISPATCH_GAP_MS: u64 = 350;
/// Maximum present-frame advance before treating intervening frames as skipped
/// (`delta > 2` triggers a discontinuity reset on menu/loading transitions).
pub const FSR_MAX_SKIPPED_FRAMES: u64 = 2;
/// Nominal 60 FPS fallback frame time delta (ms) when title passes invalid delta.
pub const FSR_DEFAULT_FRAME_TIME_MS: f32 = 16.6667;
/// Default vertical FOV (60 degrees in radians) if title passes invalid FOV.
pub const FSR_DEFAULT_FOV_Y: f32 = std::f32::consts::FRAC_PI_3;

static PRESENT_FRAME_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Returns the monotonic Vulkan present-frame counter used to detect skipped
/// frames across menus, loading screens, or pauses.
#[inline]
pub fn current_present_frame() -> u64 {
    PRESENT_FRAME_COUNTER.load(Relaxed)
}

/// Reason why [`FsrHistoryTracker::evaluate_reset`] requested a temporal reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsrResetReason {
    None,
    TitleRequested,
    FirstFrame,
    PendingGap,
    DimensionChanged,
    InvalidFrameTime,
    FrameGap,
    TimeGap,
}

/// Per-context temporal discontinuity and missed-frame tracker for FSR 3.1 Vulkan.
///
/// Mirrors VODKA v0.7.1 `fsr::Upscaler` (`pending_reset` is only consumed by a
/// successful dispatch so a missed or failed frame guarantees the next valid
/// dispatch resets temporal history) and catches dimension changes, invalid
/// `frame_time_delta`, skipped present frames (`> 2`), and wall-clock pauses
/// (`> 350 ms`).
#[derive(Clone, Debug, Default)]
pub struct FsrHistoryTracker {
    pub last_render_size: Option<[u32; 2]>,
    pub last_upscale_size: Option<[u32; 2]>,
    pub last_dispatch_frame: Option<u64>,
    pub last_dispatch_time: Option<Instant>,
    pub pending_reset: bool,
    pub dispatch_count: u64,
    pub forced_resets: u64,
}

impl FsrHistoryTracker {
    /// Evaluates whether the upcoming FSR dispatch must force `reset = true`.
    pub fn evaluate_reset(
        &self,
        title_reset: bool,
        render_size: [u32; 2],
        upscale_size: [u32; 2],
        frame_time_delta_ms: f32,
        current_frame: Option<u64>,
        now: Instant,
    ) -> (bool, FsrResetReason) {
        if title_reset {
            return (true, FsrResetReason::TitleRequested);
        }
        if self.pending_reset {
            return (true, FsrResetReason::PendingGap);
        }
        if self.dispatch_count == 0 {
            return (true, FsrResetReason::FirstFrame);
        }
        if self.last_render_size != Some(render_size)
            || self.last_upscale_size != Some(upscale_size)
        {
            return (true, FsrResetReason::DimensionChanged);
        }
        if !frame_time_delta_ms.is_finite()
            || frame_time_delta_ms <= 0.0
            || frame_time_delta_ms > FSR_MAX_VALID_FRAME_TIME_MS
        {
            return (true, FsrResetReason::InvalidFrameTime);
        }
        if let (Some(prev), Some(curr)) = (self.last_dispatch_frame, current_frame)
            && (curr < prev || curr.saturating_sub(prev) > FSR_MAX_SKIPPED_FRAMES)
        {
            return (true, FsrResetReason::FrameGap);
        }
        if let Some(prev_t) = self.last_dispatch_time
            && now.saturating_duration_since(prev_t) > Duration::from_millis(FSR_MAX_DISPATCH_GAP_MS)
        {
            return (true, FsrResetReason::TimeGap);
        }
        (false, FsrResetReason::None)
    }

    /// Commits a successful FSR dispatch, consuming any pending reset gap.
    pub fn record_success(
        &mut self,
        render_size: [u32; 2],
        upscale_size: [u32; 2],
        current_frame: Option<u64>,
        now: Instant,
        forced_reset: bool,
    ) {
        self.last_render_size = Some(render_size);
        self.last_upscale_size = Some(upscale_size);
        self.last_dispatch_frame = current_frame;
        self.last_dispatch_time = Some(now);
        self.pending_reset = false;
        self.dispatch_count += 1;
        if forced_reset {
            self.forced_resets += 1;
        }
    }

    /// Marks a skipped or failed FSR dispatch so the next successful dispatch
    /// is guaranteed to reset temporal history.
    pub fn record_missed(&mut self) {
        self.pending_reset = true;
    }
}

/// Sanitized floating-point parameters passed to AMD FidelityFX FSR 3.1 Vulkan
/// so NaN/Inf or out-of-domain camera/frame inputs can never corrupt history.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SanitizedFsrParams {
    pub jitter: [f32; 2],
    pub motion_scale: [f32; 2],
    pub enable_sharpening: bool,
    pub sharpness: f32,
    pub frame_time_delta: f32,
    pub pre_exposure: f32,
    pub camera_near: f32,
    pub camera_far: f32,
    pub camera_fov_y: f32,
    pub view_space_to_meters: f32,
}

#[inline]
fn sanitize_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn sanitize_positive(v: f32, fallback: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { fallback }
}

/// Sanitizes all floating-point fields of a [`VkUpscaleDispatch`] against NaN,
/// Inf, and invalid non-positive values before passing to FSR 3.1 Vulkan DLL.
pub fn sanitize_fsr_dispatch(
    d: &VkUpscaleDispatch,
    fallback_sharpness: f32,
) -> SanitizedFsrParams {
    let title_sharp = if d.enable_sharpening && d.sharpness.is_finite() && d.sharpness > 0.0 {
        d.sharpness.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fb_sharp = if fallback_sharpness.is_finite() && fallback_sharpness > 0.0 {
        fallback_sharpness.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let sharpness = if title_sharp > 0.0 { title_sharp } else { fb_sharp };
    let frame_time_delta = if d.frame_time_delta.is_finite()
        && d.frame_time_delta > 0.0
        && d.frame_time_delta <= FSR_MAX_VALID_FRAME_TIME_MS
    {
        d.frame_time_delta
    } else {
        FSR_DEFAULT_FRAME_TIME_MS
    };
    let camera_fov_y = if d.camera_fov_y.is_finite()
        && d.camera_fov_y > 0.0
        && d.camera_fov_y < std::f32::consts::PI
    {
        d.camera_fov_y.clamp(1e-3, std::f32::consts::PI - 1e-3)
    } else {
        FSR_DEFAULT_FOV_Y
    };
    let mut camera_near = sanitize_positive(d.camera_near, 0.1);
    let mut camera_far = sanitize_positive(d.camera_far, 1000.0);
    if (camera_far - camera_near).abs() <= 1e-6 {
        camera_far = if camera_near < 500.0 { 1000.0 } else { 0.1 };
        if (camera_far - camera_near).abs() <= 1e-6 {
            camera_near = 0.1;
            camera_far = 1000.0;
        }
    }
    SanitizedFsrParams {
        jitter: [
            sanitize_finite(d.jitter[0], 0.0),
            sanitize_finite(d.jitter[1], 0.0),
        ],
        motion_scale: [
            sanitize_finite(d.motion_scale[0], 0.0),
            sanitize_finite(d.motion_scale[1], 0.0),
        ],
        enable_sharpening: sharpness > 0.0,
        sharpness,
        frame_time_delta,
        pre_exposure: sanitize_positive(d.pre_exposure, 1.0),
        camera_near,
        camera_far,
        camera_fov_y,
        view_space_to_meters: sanitize_positive(d.view_space_to_meters, 1.0),
    }
}

// ---------------------------------------------------------------------------
// FidelityFX Jitter Math (SDK-exact formulas for standalone Vulkan contexts)
// ---------------------------------------------------------------------------

/// `ffxFsr3GetJitterPhaseCount`: `floor(8 * (display_width / render_width)^2)`, min 1.
pub fn ffx_jitter_phase_count(render_width: u32, display_width: u32) -> i32 {
    if render_width == 0 {
        return 8;
    }
    let scale = f64::from(display_width) / f64::from(render_width);
    ((8.0 * scale * scale) as i32).max(1)
}

/// Van der Corput / Halton radical inverse in `base` (`index` >= 1).
pub fn halton(mut index: i32, base: i32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let inv_base = 1.0f32 / (base as f32);
    while index > 0 {
        f *= inv_base;
        r += f * ((index % base) as f32);
        index /= base;
    }
    r
}

/// `ffxFsr3GetJitterOffset`: returns `(jitter_x, jitter_y)` in `[-0.5, 0.5]`.
pub fn ffx_jitter_offset(index: i32, phase_count: i32) -> (f32, f32) {
    let pc = phase_count.max(1);
    let idx = index.rem_euclid(pc) + 1;
    (halton(idx, 2) - 0.5, halton(idx, 3) - 0.5)
}

// ---------------------------------------------------------------------------
// FidelityFX Context Registry & Query / Dispatch Entry Points
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct FfxHeader {
    kind: u64,
    next: *mut FfxHeader,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FfxQueryJitterPhaseCount {
    header: FfxHeader,
    render_width: u32,
    display_width: u32,
    phase_count: *mut i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FfxQueryJitterOffset {
    header: FfxHeader,
    index: i32,
    phase_count: i32,
    jitter_x: *mut f32,
    jitter_y: *mut f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FfxQueryGpuMemory {
    header: FfxHeader,
    usage: *mut u64,
}

struct VkFfxContextEntry {
    desc: VkFfxCreateDesc,
    history: FsrHistoryTracker,
    #[cfg(all(windows, feature = "vulkan"))]
    fsr_vk_ctx: Option<fsr_vk::FsrVkContext>,
}

static NEXT_CTX_ID: AtomicU64 = AtomicU64::new(1);
static VK_FFX_CONTEXTS: Mutex<Option<HashMap<usize, VkFfxContextEntry>>> = Mutex::new(None);

fn with_contexts<T>(f: impl FnOnce(&mut HashMap<usize, VkFfxContextEntry>) -> T) -> T {
    let mut g = VK_FFX_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(HashMap::new))
}

/// Creates a native Vulkan upscaler context for `ffxCreateContext`.
/// Returns `Some(handle)` if handled by the Vulkan upscaler bridge, or `None`
/// if the caller should pass through to the title's own loader.
pub fn ffx_create_context(desc: VkFfxCreateDesc) -> Option<usize> {
    if !intercept_active() {
        return None;
    }
    let mode = upscale_mode();
    #[cfg(all(windows, feature = "vulkan"))]
    let fsr_vk_ctx = if mode == VkUpscaleMode::Fsr3Vk {
        match fsr_vk::try_create_context(desc) {
            Ok(ctx) => Some(ctx),
            Err(reason) => {
                static LOGGED_FALLBACK: AtomicBool = AtomicBool::new(false);
                if !LOGGED_FALLBACK.swap(true, Relaxed) {
                    tracing::warn!(
                        reason = %reason,
                        "[victory-vulkan] VICTORY_VK_FSR=1 unavailable; falling back to built-in Vulkan Catmull-Rom+CAS upscaler"
                    );
                }
                None
            }
        }
    } else {
        None
    };

    let id = (NEXT_CTX_ID.fetch_add(1, Relaxed) as usize) & 0xFFFF_FFFF;
    let handle = VK_CTX_TAG | id.max(1);
    #[cfg(all(windows, feature = "vulkan"))]
    let backend_name = if fsr_vk_ctx.is_some() {
        "FSR 3.1 Vulkan DLL"
    } else {
        "built-in Vulkan Catmull-Rom+CAS"
    };
    #[cfg(not(all(windows, feature = "vulkan")))]
    let backend_name = "stub";

    // Seed mip_bias early on context creation (before Frame 1's ffx_dispatch)
    // when no render scale was configured via env yet; native 1.0 still yields 0.0.
    if desc.max_render[0] > 0 && desc.max_output[0] > 0 {
        let _ = mip_bias::seed_scale_if_unset(Some(
            desc.max_render[0] as f32 / desc.max_output[0] as f32,
        ));
    }

    with_contexts(|m| {
        m.insert(
            handle,
            VkFfxContextEntry {
                desc,
                history: FsrHistoryTracker::default(),
                #[cfg(all(windows, feature = "vulkan"))]
                fsr_vk_ctx,
            },
        );
    });
    tracing::info!(
        handle = format_args!("{handle:#x}"),
        mode = ?mode,
        backend = backend_name,
        flags = format_args!("{:#x}", desc.flags),
        max_render = ?desc.max_render,
        max_output = ?desc.max_output,
        "[victory-vulkan] FidelityFX Vulkan upscaler context created"
    );
    Some(handle)
}

/// Destroys a Vulkan upscaler context created by [`ffx_create_context`].
pub fn ffx_destroy_context(handle: usize) -> bool {
    if !ffx_is_vk_context(handle) {
        return false;
    }
    let (removed, empty) = with_contexts(|m| (m.remove(&handle).is_some(), m.is_empty()));
    if removed && empty {
        mip_bias::set_scale(None);
    }
    removed
}

/// Handles `ffxConfigure` for a Vulkan upscaler context.
pub fn ffx_configure(handle: usize, desc: *mut c_void) -> Option<u32> {
    if !ffx_is_vk_context(handle) {
        return None;
    }
    #[cfg(all(windows, feature = "vulkan"))]
    {
        if !desc.is_null() {
            let res = with_contexts(|m| {
                m.get_mut(&handle)
                    .and_then(|e| e.fsr_vk_ctx.as_mut())
                    .map(|c| c.configure(desc))
            });
            if let Some(code) = res {
                return Some(code);
            }
        }
    }
    let _ = desc;
    Some(FFX_OK)
}

/// Handles `ffxQuery` for a Vulkan upscaler context (jitter phase count,
/// jitter offset, GPU memory usage, or forwards to FSR 3.1 Vulkan DLL).
pub fn ffx_query(handle: usize, desc: *mut c_void) -> Option<u32> {
    if !ffx_is_vk_context(handle) {
        return None;
    }
    if desc.is_null() {
        return Some(FFX_PARAMETER);
    }
    #[cfg(all(windows, feature = "vulkan"))]
    {
        let res = with_contexts(|m| {
            m.get_mut(&handle)
                .and_then(|e| e.fsr_vk_ctx.as_mut())
                .map(|c| c.query(desc))
        });
        if let Some(code) = res {
            return Some(code);
        }
    }
    // SAFETY: non-null FidelityFX descriptor header from caller.
    let header = unsafe { desc.cast::<FfxHeader>().read_unaligned() };
    match header.kind {
        FFX_QUERY_JITTER_PHASE_COUNT => {
            // SAFETY: descriptor type checked above.
            let q = unsafe { desc.cast::<FfxQueryJitterPhaseCount>().read_unaligned() };
            if !q.phase_count.is_null() {
                let pc = ffx_jitter_phase_count(q.render_width, q.display_width);
                // SAFETY: caller-provided out pointer.
                unsafe { q.phase_count.write_unaligned(pc) };
            }
            Some(FFX_OK)
        }
        FFX_QUERY_JITTER_OFFSET => {
            // SAFETY: descriptor type checked above.
            let q = unsafe { desc.cast::<FfxQueryJitterOffset>().read_unaligned() };
            let (jx, jy) = ffx_jitter_offset(q.index, q.phase_count);
            if !q.jitter_x.is_null() {
                // SAFETY: caller-provided out pointer.
                unsafe { q.jitter_x.write_unaligned(jx) };
            }
            if !q.jitter_y.is_null() {
                // SAFETY: caller-provided out pointer.
                unsafe { q.jitter_y.write_unaligned(jy) };
            }
            Some(FFX_OK)
        }
        FFX_QUERY_GPU_MEMORY => {
            // SAFETY: descriptor type checked above.
            let q = unsafe { desc.cast::<FfxQueryGpuMemory>().read_unaligned() };
            if !q.usage.is_null() {
                // SAFETY: caller-provided out pointer.
                unsafe { q.usage.write_unaligned(0) };
            }
            Some(FFX_OK)
        }
        _ => Some(FFX_OK),
    }
}

/// Returns the creation descriptor for a live Vulkan upscaler context.
pub fn ffx_context_desc(handle: usize) -> Option<VkFfxCreateDesc> {
    if !ffx_is_vk_context(handle) {
        return None;
    }
    with_contexts(|m| m.get(&handle).map(|e| e.desc))
}

/// Queues a Vulkan upscaling dispatch onto `list_id`'s Vulkan command list.
pub fn ffx_dispatch(list_id: usize, dispatch: VkUpscaleDispatch) -> bool {
    if !ffx_is_vk_context(dispatch.context_handle) {
        return false;
    }
    if list_id == 0 {
        with_contexts(|m| {
            if let Some(entry) = m.get_mut(&dispatch.context_handle) {
                entry.history.record_missed();
            }
        });
        return false;
    }
    if dispatch.render_size[0] > 0 && dispatch.upscale_size[0] > 0 {
        mip_bias::set_scale(Some(
            dispatch.render_size[0] as f32 / dispatch.upscale_size[0] as f32,
        ));
    }
    #[cfg(all(windows, feature = "vulkan"))]
    {
        crate::vulkan_bridge::record_upscale(list_id, dispatch);
        true
    }
    #[cfg(not(all(windows, feature = "vulkan")))]
    {
        let _ = (list_id, dispatch);
        false
    }
}

// ===========================================================================
// Vulkan Implementation (`#[cfg(all(windows, feature = "vulkan"))]`)
// ===========================================================================

#[cfg(all(windows, feature = "vulkan"))]
mod vk_impl {
    use std::collections::VecDeque;
    use std::sync::Arc;

    use anyhow::{Context, Result};
    use victory_vulkan::{
        CommandRecorder, TextureDesc, TextureKind, VulkanDevice, VulkanTexture, vk,
    };

    use super::*;

    const RING_SETS: usize = 32;
    const RETIRE_RING_LEN: usize = 3;

    static GIVEN_UP: AtomicBool = AtomicBool::new(false);
    static SHARPEN_PASSES: AtomicU64 = AtomicU64::new(0);
    static UPSCALE_PASSES: AtomicU64 = AtomicU64::new(0);

    /// Native Vulkan 1.3 NIS sharpening + Catmull-Rom/CAS upscaling compute pass state.
    pub(crate) struct VkUpscaler {
        device: Arc<VulkanDevice>,
        sampler: vk::Sampler,
        dsl: vk::DescriptorSetLayout,
        desc_pool: vk::DescriptorPool,
        sets: Vec<vk::DescriptorSet>,
        cursor: usize,
        nis_layout: vk::PipelineLayout,
        nis_sdr_pipeline: vk::Pipeline,
        nis_hdr_pipeline: vk::Pipeline,
        cas_layout: vk::PipelineLayout,
        cas_pipeline: Option<vk::Pipeline>,
        sharpen_dst: Option<VulkanTexture>,
        sharpen_dst_ready: bool,
        retired_dsts: VecDeque<VulkanTexture>,
    }

    // SAFETY: `VkUpscaler` owns its Vulkan handles and is accessed exclusively under `&mut self`.
    unsafe impl Send for VkUpscaler {}

    impl VkUpscaler {
        pub(crate) fn new(device: Arc<VulkanDevice>) -> Result<Self> {
            let raw = &device.device;

            let sampler_info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .max_lod(0.0);
            let sampler = unsafe { raw.create_sampler(&sampler_info, None) }
                .context("vkCreateSampler for VkUpscaler")?;

            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];
            let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let dsl = unsafe { raw.create_descriptor_set_layout(&dsl_info, None) }
                .context("vkCreateDescriptorSetLayout for VkUpscaler")?;

            let pool_sizes = [
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLER,
                    descriptor_count: RING_SETS as u32,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLED_IMAGE,
                    descriptor_count: RING_SETS as u32,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_IMAGE,
                    descriptor_count: RING_SETS as u32,
                },
            ];
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(RING_SETS as u32)
                .pool_sizes(&pool_sizes);
            let desc_pool = unsafe { raw.create_descriptor_pool(&pool_info, None) }
                .context("vkCreateDescriptorPool for VkUpscaler")?;

            let layouts = vec![dsl; RING_SETS];
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(desc_pool)
                .set_layouts(&layouts);
            let sets = unsafe { raw.allocate_descriptor_sets(&alloc_info) }
                .context("vkAllocateDescriptorSets for VkUpscaler")?;

            let nis_pc = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: std::mem::size_of::<NisConfig>() as u32,
            }];
            let set_layouts = [dsl];
            let nis_layout = unsafe {
                raw.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&set_layouts)
                        .push_constant_ranges(&nis_pc),
                    None,
                )
            }
            .context("vkCreatePipelineLayout(NIS)")?;

            let cas_pc = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: std::mem::size_of::<UpscaleCasParams>() as u32,
            }];
            let cas_layout = unsafe {
                raw.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&set_layouts)
                        .push_constant_ranges(&cas_pc),
                    None,
                )
            }
            .context("vkCreatePipelineLayout(CAS)")?;

            let nis_sdr_pipeline =
                create_compute_pipeline(&device, nis_layout, NIS_SHARPEN_SDR_SPV, "nis_sharpen_sdr")?;
            let nis_hdr_pipeline =
                create_compute_pipeline(&device, nis_layout, NIS_SHARPEN_HDR_SPV, "nis_sharpen_hdr")?;
            let cas_pipeline =
                match create_compute_pipeline(&device, cas_layout, VK_UPSCALE_CAS_SPV, "vk_upscale_cas")
                {
                    Ok(p) => Some(p),
                    Err(e) => {
                        tracing::warn!(
                            error = %format!("{e:#}"),
                            "[victory-vulkan] vk_upscale_cas pipeline creation failed (StorageImageWriteWithoutFormat unavailable?)"
                        );
                        None
                    }
                };

            Ok(Self {
                device,
                sampler,
                dsl,
                desc_pool,
                sets,
                cursor: 0,
                nis_layout,
                nis_sdr_pipeline,
                nis_hdr_pipeline,
                cas_layout,
                cas_pipeline,
                sharpen_dst: None,
                sharpen_dst_ready: false,
                retired_dsts: VecDeque::new(),
            })
        }

        fn next_set(&mut self) -> vk::DescriptorSet {
            let s = self.sets[self.cursor];
            self.cursor = (self.cursor + 1) % self.sets.len();
            s
        }

        fn update_set(
            &self,
            set: vk::DescriptorSet,
            src_view: vk::ImageView,
            dst_view: vk::ImageView,
        ) {
            let samp_info = [vk::DescriptorImageInfo {
                sampler: self.sampler,
                image_view: vk::ImageView::null(),
                image_layout: vk::ImageLayout::UNDEFINED,
            }];
            let src_info = [vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: src_view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            let dst_info = [vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: dst_view,
                image_layout: vk::ImageLayout::GENERAL,
            }];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&samp_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&src_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&dst_info),
            ];
            unsafe {
                self.device.device.update_descriptor_sets(&writes, &[]);
            }
        }

        fn ensure_sharpen_dst(
            &mut self,
            width: u32,
            height: u32,
            format: vk::Format,
        ) -> Result<&VulkanTexture> {
            let need_new = self.sharpen_dst.as_ref().is_none_or(|t| {
                t.width != width || t.height != height || t.format != format
            });
            if need_new {
                if let Some(old) = self.sharpen_dst.take() {
                    self.retired_dsts.push_back(old);
                    while self.retired_dsts.len() > RETIRE_RING_LEN {
                        let _ = self.retired_dsts.pop_front();
                    }
                }
                let desc = TextureDesc {
                    kind: TextureKind::Tex2D,
                    width,
                    height,
                    depth: 1,
                    mip_levels: 1,
                    array_layers: 1,
                    format,
                    usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
                    samples: vk::SampleCountFlags::TYPE_1,
                    mutable_format: false,
                };
                let tex = VulkanTexture::new(self.device.clone(), &desc)
                    .context("allocate VkUpscaler NIS sharpen intermediate texture")?;
                self.sharpen_dst = Some(tex);
                self.sharpen_dst_ready = false;
            }
            Ok(self.sharpen_dst.as_ref().expect("just allocated"))
        }

        /// Runs `NVSharpen` on an arbitrary 2D `src_view` (`SHADER_READ_ONLY_OPTIMAL`),
        /// returning a sharpened `VkImageView` in `SHADER_READ_ONLY_OPTIMAL` ready for
        /// `PlaneCompositor::compose`. Used identically by both real and MVFG-generated
        /// frames to guarantee zero 30 Hz soft/sharp flicker.
        fn sharpen_image_view(
            &mut self,
            rec: &mut CommandRecorder<'_>,
            src_view: vk::ImageView,
            width: u32,
            height: u32,
            src_format: vk::Format,
            strength: f32,
        ) -> Option<vk::ImageView> {
            let is_hdr = is_linear_hdr_format(src_format);
            let dst_format = if is_hdr {
                vk::Format::R16G16B16A16_SFLOAT
            } else {
                vk::Format::R8G8B8A8_UNORM
            };
            let w = width.max(1);
            let h = height.max(1);

            let (dst_img, dst_view, was_ready) = {
                let was_ready = self.sharpen_dst_ready;
                match self.ensure_sharpen_dst(w, h, dst_format) {
                    Ok(t) => (t.image, t.view, was_ready && self.sharpen_dst_ready),
                    Err(e) => {
                        tracing::warn!(
                            error = %format!("{e:#}"),
                            "[victory-vulkan] NIS sharpen intermediate allocation failed; bypassing sharpen"
                        );
                        return None;
                    }
                }
            };
            let sub = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1);
            let old_layout = if was_ready {
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
            } else {
                vk::ImageLayout::UNDEFINED
            };
            let (src_stage, src_access) = if was_ready {
                (
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                )
            } else {
                (
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                )
            };
            rec.image_barrier(
                dst_img,
                sub,
                old_layout,
                vk::ImageLayout::GENERAL,
                src_stage,
                src_access,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
            );

            let set = self.next_set();
            self.update_set(set, src_view, dst_view);
            let pipeline = if is_hdr {
                self.nis_hdr_pipeline
            } else {
                self.nis_sdr_pipeline
            };
            let cfg = NisConfig::for_sharpen(strength, w, h, is_hdr);
            let cmd = rec.raw();
            unsafe {
                let raw = &self.device.device;
                raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                raw.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.nis_layout,
                    0,
                    &[set],
                    &[],
                );
                raw.cmd_push_constants(
                    cmd,
                    self.nis_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    cfg.as_bytes(),
                );
                raw.cmd_dispatch(
                    cmd,
                    w.div_ceil(NIS_BLOCK_WIDTH),
                    h.div_ceil(NIS_BLOCK_HEIGHT),
                    1,
                );
            }
            rec.invalidate_external_bindings();

            rec.image_barrier(
                dst_img,
                sub,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
            self.sharpen_dst_ready = true;

            let n = SHARPEN_PASSES.fetch_add(1, Relaxed) + 1;
            if n == 1 {
                tracing::info!(
                    width = w,
                    height = h,
                    src_fmt = ?src_format,
                    dst_fmt = ?dst_format,
                    hdr = is_hdr,
                    strength,
                    "[victory-vulkan] NIS post-present sharpen pass active"
                );
            }
            Some(dst_view)
        }

        /// Runs `NVSharpen` on `base_tex` (`SHADER_READ_ONLY_OPTIMAL`), returning
        /// a sharpened `VkImageView` in `SHADER_READ_ONLY_OPTIMAL` ready for
        /// `PlaneCompositor::compose`.
        fn sharpen_present_base(
            &mut self,
            rec: &mut CommandRecorder<'_>,
            base_tex: &VulkanTexture,
            strength: f32,
        ) -> Option<vk::ImageView> {
            self.sharpen_image_view(
                rec,
                base_tex.view,
                base_tex.width,
                base_tex.height,
                base_tex.format,
                strength,
            )
        }

        /// Runs the built-in Vulkan compute 5-tap Catmull-Rom + CAS upscale pass.
        fn dispatch_cas_upscale(
            &mut self,
            rec: &mut CommandRecorder<'_>,
            src: &VulkanTexture,
            dst: &VulkanTexture,
            render_size: [u32; 2],
            upscale_size: [u32; 2],
            sharpness: f32,
            hdr: bool,
        ) -> bool {
            let Some(pipeline) = self.cas_pipeline else {
                return false;
            };
            let out_w = upscale_size[0].min(dst.width).max(1);
            let out_h = upscale_size[1].min(dst.height).max(1);
            let params = UpscaleCasParams::new(
                [src.width, src.height],
                render_size,
                [out_w, out_h],
                sharpness,
                hdr,
            );
            let set = self.next_set();
            self.update_set(set, src.view, dst.view);
            let cmd = rec.raw();
            unsafe {
                let raw = &self.device.device;
                raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                raw.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.cas_layout,
                    0,
                    &[set],
                    &[],
                );
                raw.cmd_push_constants(
                    cmd,
                    self.cas_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    params.as_bytes(),
                );
                raw.cmd_dispatch(
                    cmd,
                    out_w.div_ceil(CAS_GROUP_SIZE),
                    out_h.div_ceil(CAS_GROUP_SIZE),
                    1,
                );
            }
            rec.invalidate_external_bindings();
            rec.memory_barrier(
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            );

            let n = UPSCALE_PASSES.fetch_add(1, Relaxed) + 1;
            if n == 1 {
                tracing::info!(
                    render = ?render_size,
                    output = ?[out_w, out_h],
                    src_fmt = ?src.format,
                    dst_fmt = ?dst.format,
                    sharpness,
                    hdr,
                    "[victory-vulkan] built-in Catmull-Rom+CAS upscale pass active"
                );
            }
            true
        }
    }

    impl Drop for VkUpscaler {
        fn drop(&mut self) {
            self.sharpen_dst = None;
            self.retired_dsts.clear();
            let raw = &self.device.device;
            unsafe {
                if let Some(p) = self.cas_pipeline {
                    raw.destroy_pipeline(p, None);
                }
                raw.destroy_pipeline(self.nis_hdr_pipeline, None);
                raw.destroy_pipeline(self.nis_sdr_pipeline, None);
                raw.destroy_pipeline_layout(self.cas_layout, None);
                raw.destroy_pipeline_layout(self.nis_layout, None);
                raw.destroy_descriptor_pool(self.desc_pool, None);
                raw.destroy_descriptor_set_layout(self.dsl, None);
                raw.destroy_sampler(self.sampler, None);
            }
        }
    }

    fn create_compute_pipeline(
        dev: &VulkanDevice,
        layout: vk::PipelineLayout,
        spv_bytes: &[u8],
        label: &str,
    ) -> Result<vk::Pipeline> {
        let raw = &dev.device;
        let words = spv_bytes_to_words(spv_bytes);
        let module = unsafe {
            raw.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        }
        .with_context(|| format!("vkCreateShaderModule({label})"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        let res = unsafe { raw.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
        unsafe { raw.destroy_shader_module(module, None) };
        res.map_err(|(_, e)| anyhow::anyhow!("vkCreateComputePipelines({label}): {e:?}"))?
            .into_iter()
            .next()
            .context("empty compute pipeline list")
    }

    fn is_linear_hdr_format(format: vk::Format) -> bool {
        matches!(
            format,
            vk::Format::R16G16B16A16_SFLOAT
                | vk::Format::R32G32B32A32_SFLOAT
                | vk::Format::B10G11R11_UFLOAT_PACK32
                | vk::Format::R8G8B8A8_SRGB
                | vk::Format::B8G8R8A8_SRGB
        )
    }

    fn ensure_upscaler<'a>(
        dev: &Arc<VulkanDevice>,
        guard: &'a mut Option<VkUpscaler>,
    ) -> Option<&'a mut VkUpscaler> {
        if GIVEN_UP.load(Relaxed) {
            return None;
        }
        if guard.is_none() {
            match VkUpscaler::new(dev.clone()) {
                Ok(u) => *guard = Some(u),
                Err(e) => {
                    GIVEN_UP.store(true, Relaxed);
                    tracing::warn!(
                        error = %format!("{e:#}"),
                        "[victory-vulkan] VkUpscaler initialization failed; sharpening/upscaling disabled for this run"
                    );
                    return None;
                }
            }
        }
        guard.as_mut()
    }

    /// Post-present NIS sharpening hook called from `vulkan_bridge::present_native_frame`.
    /// Returns `Some(sharpened_view)` when sharpening ran, or `None` when disabled
    /// (zero overhead fast path) or skipped.
    pub(crate) fn maybe_sharpen_present_base(
        dev: &Arc<VulkanDevice>,
        upscaler_mu: &Mutex<Option<VkUpscaler>>,
        rec: &mut CommandRecorder<'_>,
        base_tex: Option<&VulkanTexture>,
    ) -> Option<vk::ImageView> {
        // Advance monotonic present-frame counter unconditionally (~1 ns) so
        // FSR discontinuity tracking can detect skipped frames across menus
        // and loading transitions even when post-present NIS is disabled.
        PRESENT_FRAME_COUNTER.fetch_add(1, Relaxed);
        let strength = sharpen_strength();
        if strength <= 0.0 || GIVEN_UP.load(Relaxed) {
            return None;
        }
        let base = base_tex?;
        if base.kind != TextureKind::Tex2D || base.width < 16 || base.height < 16 {
            return None;
        }
        let mut guard = upscaler_mu.lock().unwrap_or_else(|e| e.into_inner());
        let upscaler = ensure_upscaler(dev, &mut guard)?;
        upscaler.sharpen_present_base(rec, base, strength)
    }

    /// Runs the exact same post-present NIS sharpening pass on an arbitrary 2D
    /// `src_view` (`SHADER_READ_ONLY_OPTIMAL`) WITHOUT bumping `PRESENT_FRAME_COUNTER`.
    /// Used by MVFG-generated frames so real and interpolated frames receive identical
    /// `VICTORY_VK_SHARPEN` sharpening (zero 30 Hz soft/sharp flicker).
    pub(crate) fn maybe_sharpen_image_no_counter(
        dev: &Arc<VulkanDevice>,
        upscaler_mu: &Mutex<Option<VkUpscaler>>,
        rec: &mut CommandRecorder<'_>,
        src_view: vk::ImageView,
        width: u32,
        height: u32,
        src_format: vk::Format,
    ) -> Option<vk::ImageView> {
        let strength = sharpen_strength();
        if strength <= 0.0 || GIVEN_UP.load(Relaxed) || width < 16 || height < 16 {
            return None;
        }
        let mut guard = upscaler_mu.lock().unwrap_or_else(|e| e.into_inner());
        let upscaler = ensure_upscaler(dev, &mut guard)?;
        upscaler.sharpen_image_view(rec, src_view, width, height, src_format, strength)
    }

    /// Executes a queued `VkCmd::Upscale` inside the active Vulkan command list.
    /// Attempts AMD FidelityFX FSR 3.1 Vulkan first (when the context has a live
    /// FSR Vulkan runtime handle), then falls back cleanly to our built-in Vulkan
    /// compute 5-tap Catmull-Rom + HDR-safe Perceptual Reinhard RCAS / SDR CAS pass.
    pub(crate) fn execute_upscale(
        dev: &Arc<VulkanDevice>,
        upscaler_mu: &Mutex<Option<VkUpscaler>>,
        rec: &mut CommandRecorder<'_>,
        dispatch: &VkUpscaleDispatch,
        texs: &[Option<Arc<VulkanTexture>>; 7],
    ) -> bool {
        // 1. Try optional native AMD FidelityFX FSR 3.1 Vulkan DLL dispatch.
        let fsr_ran = with_contexts(|m| {
            let Some(entry) = m.get_mut(&dispatch.context_handle) else {
                return false;
            };
            let Some(ctx) = entry.fsr_vk_ctx.as_mut() else {
                return false;
            };
            let now = Instant::now();
            let frame = Some(current_present_frame());
            let (effective_reset, reason) = entry.history.evaluate_reset(
                dispatch.reset,
                dispatch.render_size,
                dispatch.upscale_size,
                dispatch.frame_time_delta,
                frame,
                now,
            );
            let sanitized = sanitize_fsr_dispatch(dispatch, sharpen_strength());
            let ok = ctx.dispatch(rec, dispatch, &sanitized, effective_reset, texs);
            if ok {
                let forced = effective_reset && !dispatch.reset;
                entry.history.record_success(
                    dispatch.render_size,
                    dispatch.upscale_size,
                    frame,
                    now,
                    forced,
                );
                if forced && entry.history.forced_resets <= 8 {
                    tracing::info!(
                        reason = ?reason,
                        render = ?dispatch.render_size,
                        upscale = ?dispatch.upscale_size,
                        frame_time_delta = dispatch.frame_time_delta,
                        "[victory-vulkan] FSR 3.1 Vulkan forced temporal history reset"
                    );
                }
            } else {
                entry.history.record_missed();
            }
            ok
        });
        if fsr_ran {
            return true;
        }

        // 2. Built-in Vulkan compute spatial upscale + HDR Reinhard RCAS / SDR CAS pass.
        let (Some(src), Some(dst)) = (texs[0].as_deref(), texs[6].as_deref()) else {
            return false;
        };
        if !dst.usage.contains(vk::ImageUsageFlags::STORAGE) {
            return false;
        }
        let hdr = (dispatch.create_flags & FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE) != 0
            || is_linear_hdr_format(dst.format);
        let sharp = if dispatch.enable_sharpening
            && dispatch.sharpness.is_finite()
            && dispatch.sharpness > 0.0
        {
            dispatch.sharpness.clamp(0.0, 1.0)
        } else {
            sharpen_strength()
        };
        let mut guard = upscaler_mu.lock().unwrap_or_else(|e| e.into_inner());
        let Some(upscaler) = ensure_upscaler(dev, &mut guard) else {
            return false;
        };
        upscaler.dispatch_cas_upscale(
            rec,
            src,
            dst,
            dispatch.render_size,
            dispatch.upscale_size,
            sharp,
            hdr,
        )
    }
}

#[cfg(all(windows, feature = "vulkan"))]
pub(crate) use vk_impl::{
    VkUpscaler, execute_upscale, maybe_sharpen_image_no_counter, maybe_sharpen_present_base,
};

// ===========================================================================
// Optional AMD FidelityFX FSR 3.1 Vulkan Dynamic Loader
// ===========================================================================

#[cfg(all(windows, feature = "vulkan"))]
mod fsr_vk {
    use std::ffi::CStr;
    use std::path::{Path, PathBuf};
    use std::ptr::{null, null_mut};
    use std::sync::{Arc, OnceLock};

    use victory_vulkan::{CommandRecorder, TextureKind, VulkanTexture, vk};
    use windows_sys::Win32::Foundation::FreeLibrary;
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
        LoadLibraryExW,
    };

    use super::*;

    const CANDIDATE_DLLS: &[&str] = &[
        "amd_fidelityfx_loader_vk.dll",
        "amd_fidelityfx_upscaler_vk.dll",
        "amd_fidelityfx_vk.dll",
        "ffx_fsr3upscaler_vk.dll",
    ];

    type FfxCreate = unsafe extern "C" fn(*mut *mut c_void, *mut FfxHeader, *const c_void) -> u32;
    type FfxDestroy = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> u32;
    type FfxCall = unsafe extern "C" fn(*mut *mut c_void, *mut FfxHeader) -> u32;
    type FfxMessage = unsafe extern "C" fn(u32, *const u16);

    #[repr(C)]
    struct FfxCreateBackendVkDesc {
        header: FfxHeader,
        vk_device: *mut c_void,
        vk_physical_device: *mut c_void,
        vk_device_proc_addr: *mut c_void,
    }

    #[repr(C)]
    struct FfxCreateUpscaleDesc {
        header: FfxHeader,
        flags: u32,
        max_render: [u32; 2],
        max_upscale: [u32; 2],
        message: Option<FfxMessage>,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FfxResourceDesc {
        kind: u32,
        format: u32,
        width: u32,
        height: u32,
        depth: u32,
        mip_count: u32,
        flags: u32,
        usage: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FfxResource {
        resource: *mut c_void,
        description: FfxResourceDesc,
        state: u32,
    }

    impl FfxResource {
        const NONE: Self = Self {
            resource: null_mut(),
            description: FfxResourceDesc {
                kind: 0,
                format: 0,
                width: 0,
                height: 0,
                depth: 0,
                mip_count: 0,
                flags: 0,
                usage: 0,
            },
            state: 0,
        };
    }

    #[repr(C)]
    struct FfxDispatchUpscaleDesc {
        header: FfxHeader,
        command_list: *mut c_void,
        resources: [FfxResource; 7],
        jitter: [f32; 2],
        motion_scale: [f32; 2],
        render_size: [u32; 2],
        upscale_size: [u32; 2],
        enable_sharpening: u8,
        sharpness: f32,
        frame_time_delta: f32,
        pre_exposure: f32,
        reset: u8,
        camera_near: f32,
        camera_far: f32,
        camera_fov_y: f32,
        view_space_to_meters: f32,
        flags: u32,
    }

    const _: () = {
        assert!(std::mem::size_of::<FfxResource>() == 0x30);
        assert!(std::mem::size_of::<FfxCreateUpscaleDesc>() == 0x30);
        assert!(std::mem::size_of::<FfxDispatchUpscaleDesc>() == 0x1B0);
    };

    struct LibHandle(usize);
    impl Drop for LibHandle {
        fn drop(&mut self) {
            if self.0 != 0 {
                unsafe { FreeLibrary(self.0 as _) };
            }
        }
    }

    struct FsrVkApi {
        _lib: LibHandle,
        create: FfxCreate,
        destroy: FfxDestroy,
        configure: FfxCall,
        query: FfxCall,
        dispatch: FfxCall,
    }

    // SAFETY: Loaded FidelityFX DLL function pointers are process-global and immutable.
    unsafe impl Send for FsrVkApi {}
    unsafe impl Sync for FsrVkApi {}

    static FSR_VK_API: OnceLock<Result<FsrVkApi, String>> = OnceLock::new();

    unsafe extern "C" fn ffx_message(kind: u32, text: *const u16) {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        if text.is_null() || COUNT.fetch_add(1, Relaxed) >= 32 {
            return;
        }
        let mut len = 0usize;
        while len < 512 && unsafe { *text.add(len) } != 0 {
            len += 1;
        }
        let msg = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(text, len) });
        let level = if kind == 0 { "error" } else { "warning" };
        tracing::warn!(level, "[victory-vulkan] FSR 3.1 Vulkan: {}", msg.trim_end());
    }

    fn search_dirs() -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        for var in ["VICTORY_VK_FSR_DIR", "VICTORY_FIDELITYFX_DIR"] {
            if let Ok(v) = std::env::var(var) {
                let trimmed = v.trim();
                if !trimmed.is_empty() {
                    dirs.push(PathBuf::from(trimmed));
                }
            }
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            dirs.push(dir.join("fidelityfx"));
            dirs.push(dir.to_path_buf());
        }
        dirs
    }

    fn try_load_dll(path: &Path) -> Result<FsrVkApi, String> {
        use std::os::windows::ffi::OsStrExt;
        let abs = std::path::absolute(path).map_err(|e| e.to_string())?;
        let wide: Vec<u16> = abs.as_os_str().encode_wide().chain([0]).collect();
        let module = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                null_mut(),
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if module.is_null() {
            return Err(format!(
                "LoadLibraryExW({}) failed: {}",
                abs.display(),
                std::io::Error::last_os_error()
            ));
        }
        let lib = LibHandle(module as usize);
        let sym = |name: &CStr| -> Result<*const (), String> {
            unsafe { GetProcAddress(module, name.as_ptr().cast()) }
                .map(|f| f as *const ())
                .ok_or_else(|| format!("{} missing export {}", abs.display(), name.to_string_lossy()))
        };
        let api = unsafe {
            FsrVkApi {
                _lib: lib,
                create: std::mem::transmute::<*const (), FfxCreate>(sym(c"ffxCreateContext")?),
                destroy: std::mem::transmute::<*const (), FfxDestroy>(sym(c"ffxDestroyContext")?),
                configure: std::mem::transmute::<*const (), FfxCall>(sym(c"ffxConfigure")?),
                query: std::mem::transmute::<*const (), FfxCall>(sym(c"ffxQuery")?),
                dispatch: std::mem::transmute::<*const (), FfxCall>(sym(c"ffxDispatch")?),
            }
        };
        tracing::info!(dll = %abs.display(), "[victory-vulkan] loaded AMD FidelityFX FSR Vulkan DLL");
        Ok(api)
    }

    fn api() -> Result<&'static FsrVkApi, String> {
        FSR_VK_API
            .get_or_init(|| {
                let mut last_err = String::from(
                    "no AMD FidelityFX Vulkan DLL found (checked amd_fidelityfx_loader_vk.dll, amd_fidelityfx_upscaler_vk.dll, amd_fidelityfx_vk.dll, ffx_fsr3upscaler_vk.dll)",
                );
                for dir in search_dirs() {
                    for dll in CANDIDATE_DLLS {
                        let candidate = dir.join(dll);
                        if candidate.is_file() {
                            match try_load_dll(&candidate) {
                                Ok(api) => return Ok(api),
                                Err(e) => last_err = e,
                            }
                        }
                    }
                }
                Err(last_err)
            })
            .as_ref()
            .map_err(Clone::clone)
    }

    pub(super) struct FsrVkContext {
        handle: *mut c_void,
    }

    // SAFETY: Access is serialized under `VK_FFX_CONTEXTS` mutex.
    unsafe impl Send for FsrVkContext {}

    impl Drop for FsrVkContext {
        fn drop(&mut self) {
            if !self.handle.is_null()
                && let Ok(api) = api()
            {
                let mut h = self.handle;
                unsafe { (api.destroy)(&mut h, null()) };
                self.handle = null_mut();
            }
        }
    }

    pub(super) fn try_create_context(desc: VkFfxCreateDesc) -> Result<FsrVkContext, String> {
        let api = api()?;
        let dev = crate::vulkan_bridge::vk_device()
            .ok_or_else(|| "no active VulkanDevice for FSR 3.1 Vulkan".to_owned())?;
        let mut backend = FfxCreateBackendVkDesc {
            header: FfxHeader {
                kind: FFX_CREATE_BACKEND_VK,
                next: null_mut(),
            },
            vk_device: victory_vulkan::vk::Handle::as_raw(dev.device.handle()) as *mut c_void,
            vk_physical_device: victory_vulkan::vk::Handle::as_raw(dev.physical_device)
                as *mut c_void,
            vk_device_proc_addr: dev.instance.fp_v1_0().get_device_proc_addr as *const ()
                as *mut c_void,
        };
        let mut create = FfxCreateUpscaleDesc {
            header: FfxHeader {
                kind: FFX_CREATE_UPSCALE,
                next: &mut backend.header,
            },
            flags: desc.flags,
            max_render: desc.max_render,
            max_upscale: desc.max_output,
            message: Some(ffx_message as FfxMessage),
        };
        let mut handle: *mut c_void = null_mut();
        let code = unsafe { (api.create)(&mut handle, &mut create.header, null()) };
        if code != FFX_OK || handle.is_null() {
            return Err(format!("ffxCreateContext(VK) failed with code={code}"));
        }
        Ok(FsrVkContext { handle })
    }

    fn vk_resource(tex: &VulkanTexture, state: u32) -> FfxResource {
        const USAGE_UAV: u32 = 1 << 1;
        const USAGE_DEPTH: u32 = 1 << 2;
        const USAGE_STENCIL: u32 = 1 << 5;
        let mut usage = 0u32;
        if tex.usage.contains(vk::ImageUsageFlags::STORAGE) {
            usage |= USAGE_UAV;
        }
        if victory_vulkan::is_depth_format(tex.format) {
            usage |= USAGE_DEPTH;
            if victory_vulkan::has_stencil_aspect(tex.format) {
                usage |= USAGE_STENCIL;
            }
        }
        let kind = match tex.kind {
            TextureKind::Tex1D | TextureKind::Tex1DArray => 1,
            TextureKind::Cube | TextureKind::CubeArray => 3,
            TextureKind::Tex3D => 4,
            _ => 2,
        };
        FfxResource {
            resource: victory_vulkan::vk::Handle::as_raw(tex.image) as *mut c_void,
            description: FfxResourceDesc {
                kind,
                format: vk_format_to_ffx_surface_format(tex.format),
                width: tex.width,
                height: tex.height,
                depth: tex.depth.max(tex.array_layers).max(1),
                mip_count: tex.mip_levels.max(1),
                flags: 0,
                usage,
            },
            state,
        }
    }

    impl FsrVkContext {
        pub(super) fn configure(&mut self, desc: *mut c_void) -> u32 {
            let Ok(api) = api() else {
                return FFX_ERROR;
            };
            unsafe { (api.configure)(&mut self.handle, desc.cast()) }
        }

        pub(super) fn query(&mut self, desc: *mut c_void) -> u32 {
            let Ok(api) = api() else {
                return FFX_ERROR;
            };
            unsafe { (api.query)(&mut self.handle, desc.cast()) }
        }

        pub(super) fn dispatch(
            &mut self,
            rec: &mut CommandRecorder<'_>,
            d: &VkUpscaleDispatch,
            sanitized: &SanitizedFsrParams,
            effective_reset: bool,
            texs: &[Option<Arc<VulkanTexture>>; 7],
        ) -> bool {
            let Ok(api) = api() else {
                return false;
            };
            if texs[0].is_none() || texs[1].is_none() || texs[2].is_none() || texs[6].is_none() {
                return false;
            }
            let mut resources = [FfxResource::NONE; 7];
            for i in 0..7 {
                if let Some(t) = texs[i].as_deref() {
                    let state = if i == 6 {
                        FFX_STATE_UNORDERED_ACCESS
                    } else {
                        FFX_STATE_COMPUTE_READ
                    };
                    resources[i] = vk_resource(t, state);
                }
            }
            let mut desc = FfxDispatchUpscaleDesc {
                header: FfxHeader {
                    kind: FFX_DISPATCH_UPSCALE,
                    next: null_mut(),
                },
                command_list: victory_vulkan::vk::Handle::as_raw(rec.raw()) as *mut c_void,
                resources,
                jitter: sanitized.jitter,
                motion_scale: sanitized.motion_scale,
                render_size: d.render_size,
                upscale_size: d.upscale_size,
                enable_sharpening: u8::from(sanitized.enable_sharpening),
                sharpness: sanitized.sharpness,
                frame_time_delta: sanitized.frame_time_delta,
                pre_exposure: sanitized.pre_exposure,
                reset: u8::from(effective_reset),
                camera_near: sanitized.camera_near,
                camera_far: sanitized.camera_far,
                camera_fov_y: sanitized.camera_fov_y,
                view_space_to_meters: sanitized.view_space_to_meters,
                flags: d.dispatch_flags,
            };
            let code = unsafe { (api.dispatch)(&mut self.handle, &mut desc.header) };
            rec.invalidate_external_bindings();
            if code != FFX_OK {
                static FAILED_ONCE: AtomicBool = AtomicBool::new(false);
                if !FAILED_ONCE.swap(true, Relaxed) {
                    tracing::warn!(
                        code,
                        "[victory-vulkan] FSR 3.1 Vulkan ffxDispatch failed; falling back to Catmull-Rom+CAS"
                    );
                }
                return false;
            }
            true
        }
    }

    /// Maps a Vulkan `VkFormat` to FidelityFX's `FfxApiSurfaceFormat` enum value.
    pub(super) fn vk_format_to_ffx_surface_format(format: vk::Format) -> u32 {
        match format {
            vk::Format::R32G32B32A32_UINT => 2,
            vk::Format::R32G32B32A32_SFLOAT => 3,
            vk::Format::R16G16B16A16_SFLOAT => 4,
            vk::Format::R32G32_SFLOAT => 6,
            vk::Format::R8_UINT => 7,
            vk::Format::D24_UNORM_S8_UINT | vk::Format::R32_UINT => 8,
            vk::Format::R8G8B8A8_UNORM => 10,
            vk::Format::R8G8B8A8_SNORM => 11,
            vk::Format::R8G8B8A8_SRGB => 12,
            vk::Format::B8G8R8A8_UNORM => 14,
            vk::Format::B8G8R8A8_SRGB => 15,
            vk::Format::B10G11R11_UFLOAT_PACK32 => 16,
            vk::Format::A2B10G10R10_UNORM_PACK32 => 17,
            vk::Format::R16G16_SFLOAT => 18,
            vk::Format::R16G16_UINT => 19,
            vk::Format::R16_SFLOAT => 21,
            vk::Format::R16_UINT => 22,
            vk::Format::D16_UNORM | vk::Format::R16_UNORM => 23,
            vk::Format::R16_SNORM => 24,
            vk::Format::R8_UNORM => 25,
            vk::Format::R8G8_UNORM => 26,
            vk::Format::R8G8_UINT => 27,
            vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT | vk::Format::R32_SFLOAT => 28,
            vk::Format::E5B9G9R9_UFLOAT_PACK32 => 29,
            vk::Format::R8_SNORM => 39,
            _ => 0,
        }
    }
}

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_spirv_binaries_have_valid_headers() {
        for (name, bytes) in [
            ("nis_sharpen_sdr.spv", NIS_SHARPEN_SDR_SPV),
            ("nis_sharpen_hdr.spv", NIS_SHARPEN_HDR_SPV),
            ("vk_upscale_cas.spv", VK_UPSCALE_CAS_SPV),
        ] {
            assert!(bytes.len() >= 20, "{name} too short");
            assert_eq!(bytes.len() % 4, 0, "{name} not 4-byte aligned");
            let words = spv_bytes_to_words(bytes);
            assert_eq!(words[0], 0x0723_0203, "{name} bad SPIR-V magic");
            // Vulkan 1.3 SPIR-V 1.6 (0x00010600)
            assert!(words[1] >= 0x0001_0000, "{name} bad SPIR-V version");
            assert!(words[3] > 0, "{name} zero ID bound");
        }
    }

    #[test]
    fn sharpen_env_parsing_and_scaled_default() {
        // Default off when neither render scale nor custom resolution is active.
        assert_eq!(parse_sharpen_env(None, false), 0.0);
        // Default 0.35 when VICTORY_RENDER_SCALE or VICTORY_RESOLUTION is active.
        assert_eq!(parse_sharpen_env(None, true), DEFAULT_SCALED_SHARPEN);
        // Explicit 0 disables even when scaled.
        assert_eq!(parse_sharpen_env(Some("0"), true), 0.0);
        assert_eq!(parse_sharpen_env(Some("0.0"), true), 0.0);
        assert_eq!(parse_sharpen_env(Some("off"), true), 0.0);
        assert_eq!(parse_sharpen_env(Some("false"), true), 0.0);
        // Explicit values clamp to [0, 1].
        assert_eq!(parse_sharpen_env(Some("0.5"), false), 0.5);
        assert_eq!(parse_sharpen_env(Some(" 1.8 "), false), 1.0);
        assert_eq!(parse_sharpen_env(Some("-0.2"), true), 0.0);
        assert_eq!(parse_sharpen_env(Some("on"), false), DEFAULT_SCALED_SHARPEN);
        // Garbage falls back to default.
        assert_eq!(parse_sharpen_env(Some("NaN"), true), DEFAULT_SCALED_SHARPEN);
        assert_eq!(parse_sharpen_env(Some("nope"), false), 0.0);
    }

    #[test]
    fn upscale_mode_parsing_defaults_to_safe_passthrough() {
        assert_eq!(parse_upscale_mode(None, None), VkUpscaleMode::Passthrough);
        assert_eq!(
            parse_upscale_mode(Some("passthrough"), None),
            VkUpscaleMode::Passthrough
        );
        assert_eq!(parse_upscale_mode(Some("0"), Some("0")), VkUpscaleMode::Passthrough);
        assert_eq!(parse_upscale_mode(Some("nis"), None), VkUpscaleMode::Nis);
        assert_eq!(parse_upscale_mode(Some("CAS"), None), VkUpscaleMode::Nis);
        assert_eq!(parse_upscale_mode(None, Some("1")), VkUpscaleMode::Fsr3Vk);
        assert_eq!(parse_upscale_mode(Some("nis"), Some("1")), VkUpscaleMode::Fsr3Vk);
        assert_eq!(parse_upscale_mode(Some("fsr3"), None), VkUpscaleMode::Fsr3Vk);
    }

    #[test]
    fn nis_config_layout_and_values() {
        assert_eq!(std::mem::size_of::<NisConfig>(), 112);
        let sdr = NisConfig::for_sharpen(0.35, 2560, 1440, false);
        assert_eq!(sdr.input_viewport, [0, 0, 2560, 1440]);
        assert_eq!(sdr.output_viewport, [0, 0, 2560, 1440]);
        assert!((sdr.src_norm[0] - 1.0 / 2560.0).abs() < 1e-7);
        assert!((sdr.src_norm[1] - 1.0 / 1440.0).abs() < 1e-7);
        assert!(sdr.sharp_strength_min >= 0.0);
        assert!(sdr.sharp_strength_scale > 0.0);
        assert!(sdr.sharp_limit_min >= 0.1);
        assert_eq!(sdr.as_bytes().len(), 112);

        let hdr = NisConfig::for_sharpen(0.8, 1920, 1080, true);
        assert!(hdr.sharp_strength_min > sdr.sharp_strength_min);
        assert!((hdr.detect_thres - 32.0 / 1024.0).abs() < 1e-7);
    }

    #[test]
    fn upscale_cas_params_clamps_render_viewport() {
        let p = UpscaleCasParams::new([1920, 1080], [1280, 720], [2560, 1440], 0.4, true);
        assert_eq!(p.out_size, [2560, 1440]);
        assert_eq!(p.flags, 1);
        assert!((p.uv_scale[0] - 1280.0 / 1920.0).abs() < 1e-6);
        assert!((p.uv_scale[1] - 720.0 / 1080.0).abs() < 1e-6);
        assert!(p.uv_min[0] > 0.0 && p.uv_max[0] < p.uv_scale[0]);
        assert!(p.uv_min[1] > 0.0 && p.uv_max[1] < p.uv_scale[1]);
        assert_eq!(p.as_bytes().len(), 48);
    }

    #[test]
    fn ffx_jitter_formulas_match_sdk() {
        assert_eq!(ffx_jitter_phase_count(2560, 2560), 8);
        assert_eq!(ffx_jitter_phase_count(1706, 2560), 18);
        assert_eq!(ffx_jitter_phase_count(1280, 2560), 32);
        assert_eq!(ffx_jitter_phase_count(0, 2560), 8);

        let (x0, y0) = ffx_jitter_offset(0, 8);
        assert!((x0 - 0.0).abs() < 1e-6); // halton(1, 2) - 0.5 = 0.5 - 0.5
        assert!((y0 - (1.0 / 3.0 - 0.5)).abs() < 1e-6);
        for i in 0..32 {
            let (jx, jy) = ffx_jitter_offset(i, 32);
            assert!((-0.5..=0.5).contains(&jx));
            assert!((-0.5..=0.5).contains(&jy));
        }
    }

    #[test]
    fn vk_context_tag_detection() {
        assert!(!ffx_is_vk_context(0));
        assert!(!ffx_is_vk_context(0x0000_7FF6_1234_5678));
        assert!(ffx_is_vk_context(VK_CTX_TAG | 1));
        assert!(ffx_is_vk_context(VK_CTX_TAG | 42));
    }

    #[test]
    fn ffx_query_answers_jitter_and_memory_on_vk_context() {
        let handle = VK_CTX_TAG | 0x7777;
        with_contexts(|m| {
            m.insert(
                handle,
                VkFfxContextEntry {
                    desc: VkFfxCreateDesc {
                        flags: FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE,
                        max_render: [1706, 960],
                        max_output: [2560, 1440],
                    },
                    history: FsrHistoryTracker::default(),
                    #[cfg(all(windows, feature = "vulkan"))]
                    fsr_vk_ctx: None,
                },
            );
        });

        let mut phase_count = 0i32;
        let mut q_phase = FfxQueryJitterPhaseCount {
            header: FfxHeader {
                kind: FFX_QUERY_JITTER_PHASE_COUNT,
                next: std::ptr::null_mut(),
            },
            render_width: 1280,
            display_width: 2560,
            phase_count: &raw mut phase_count,
        };
        assert_eq!(ffx_query(handle, (&raw mut q_phase).cast()), Some(FFX_OK));
        assert_eq!(phase_count, 32);

        let (mut jx, mut jy) = (99.0f32, 99.0f32);
        let mut q_jitter = FfxQueryJitterOffset {
            header: FfxHeader {
                kind: FFX_QUERY_JITTER_OFFSET,
                next: std::ptr::null_mut(),
            },
            index: 0,
            phase_count: 8,
            jitter_x: &raw mut jx,
            jitter_y: &raw mut jy,
        };
        assert_eq!(ffx_query(handle, (&raw mut q_jitter).cast()), Some(FFX_OK));
        assert!((-0.5..=0.5).contains(&jx) && (-0.5..=0.5).contains(&jy));

        let mut mem = 123u64;
        let mut q_mem = FfxQueryGpuMemory {
            header: FfxHeader {
                kind: FFX_QUERY_GPU_MEMORY,
                next: std::ptr::null_mut(),
            },
            usage: &raw mut mem,
        };
        assert_eq!(ffx_query(handle, (&raw mut q_mem).cast()), Some(FFX_OK));
        assert_eq!(mem, 0);

        assert!(ffx_destroy_context(handle));
        assert!(!ffx_destroy_context(handle));
    }

    #[cfg(all(windows, feature = "vulkan"))]
    #[test]
    fn vk_format_to_ffx_surface_format_maps_common_formats() {
        use victory_vulkan::vk;
        assert_eq!(fsr_vk::vk_format_to_ffx_surface_format(vk::Format::R16G16B16A16_SFLOAT), 4);
        assert_eq!(fsr_vk::vk_format_to_ffx_surface_format(vk::Format::R8G8B8A8_UNORM), 10);
        assert_eq!(fsr_vk::vk_format_to_ffx_surface_format(vk::Format::B8G8R8A8_UNORM), 14);
        assert_eq!(fsr_vk::vk_format_to_ffx_surface_format(vk::Format::B10G11R11_UFLOAT_PACK32), 16);
        assert_eq!(fsr_vk::vk_format_to_ffx_surface_format(vk::Format::A2B10G10R10_UNORM_PACK32), 17);
        assert_eq!(fsr_vk::vk_format_to_ffx_surface_format(vk::Format::R16G16_SFLOAT), 18);
        assert_eq!(fsr_vk::vk_format_to_ffx_surface_format(vk::Format::D32_SFLOAT), 28);
        assert_eq!(fsr_vk::vk_format_to_ffx_surface_format(vk::Format::UNDEFINED), 0);
    }

    #[test]
    fn vk_upscale_cas_spv_magic_alignment_and_version() {
        assert!(VK_UPSCALE_CAS_SPV.len() >= 20);
        assert_eq!(VK_UPSCALE_CAS_SPV.len() % 4, 0);
        let words = spv_bytes_to_words(VK_UPSCALE_CAS_SPV);
        assert_eq!(words[0], 0x0723_0203, "SPIR-V magic mismatch");
        // Compiled with --target-env vulkan1.3 (SPIR-V 1.6 = 0x00010600).
        assert!(
            words[1] >= 0x0001_0600,
            "expected SPIR-V 1.6+, got {:#x}",
            words[1]
        );
        assert!(words[3] > 0, "SPIR-V ID bound must be non-zero");
    }

    #[test]
    fn mip_bias_env_parsing_and_precedence() {
        use mip_bias::{MIP_LOD_BIAS_MAX, MIP_LOD_BIAS_MIN, Mode, parse_env};

        // Unset or empty defaults to Auto.
        assert_eq!(parse_env(None, None), Mode::Auto);
        assert_eq!(parse_env(Some(""), Some("  ")), Mode::Auto);

        // VICTORY_MIP_BIAS takes precedence over LARP_MIP_BIAS.
        assert_eq!(parse_env(Some("off"), Some("-1.0")), Mode::Off);
        assert_eq!(parse_env(Some("0"), Some("-1.5")), Mode::Off);
        assert_eq!(parse_env(Some("0.0"), Some("auto")), Mode::Off);
        assert_eq!(parse_env(Some("-0.75"), Some("-1.5")), Mode::Offset(-0.75));
        assert_eq!(parse_env(Some("auto-soft"), Some("off")), Mode::AutoSoft);

        // Falls back to LARP_MIP_BIAS when VICTORY_MIP_BIAS is unset/empty.
        assert_eq!(parse_env(None, Some("-1.25")), Mode::Offset(-1.25));
        assert_eq!(parse_env(Some("  "), Some("off")), Mode::Off);
        assert_eq!(parse_env(None, Some("AUTO")), Mode::Auto);
        assert_eq!(parse_env(None, Some("auto-soft")), Mode::AutoSoft);

        // Clamping & invalid inputs.
        assert_eq!(parse_env(Some("-99.0"), None), Mode::Offset(MIP_LOD_BIAS_MIN));
        assert_eq!(parse_env(Some("99.0"), None), Mode::Offset(MIP_LOD_BIAS_MAX));
        assert_eq!(parse_env(Some("NaN"), None), Mode::Off);
        assert_eq!(parse_env(Some("inf"), None), Mode::Off);
        assert_eq!(parse_env(Some("nonsense"), None), Mode::Off);
    }

    #[test]
    fn mip_bias_formulas_native_zero_and_scaled_curves() {
        use mip_bias::{Mode, compute_offset};

        // Native 1.0x and >= 0.999 strictly return 0.0 (zero impact on native 1080p).
        for native in [None, Some(1.0), Some(0.999), Some(0.9995), Some(1.5), Some(0.0), Some(-1.0), Some(f32::NAN), Some(f32::INFINITY)] {
            assert_eq!(compute_offset(Mode::Auto, native), 0.0, "Auto({native:?})");
            assert_eq!(compute_offset(Mode::AutoSoft, native), 0.0, "AutoSoft({native:?})");
        }

        // Scaled Quality (0.67 / 2/3) and Performance (0.5).
        let q67 = compute_offset(Mode::Auto, Some(0.67));
        let expected_q67 = (0.67f32.log2() - 1.0).clamp(-3.0, 0.0);
        assert!((q67 - expected_q67).abs() < 1e-6);
        assert!((q67 - (-1.5778)).abs() < 1e-3);

        let q_720_1080 = compute_offset(Mode::Auto, Some(1280.0 / 1920.0));
        assert!((q_720_1080 - (-1.585)).abs() < 1e-3);

        let perf_half = compute_offset(Mode::Auto, Some(0.5));
        assert!((perf_half - (-2.0)).abs() < 1e-6);

        let perf_half_soft = compute_offset(Mode::AutoSoft, Some(0.5));
        assert!((perf_half_soft - (-1.0)).abs() < 1e-6);

        // Extreme downscale clamps safely to -3.0.
        assert_eq!(compute_offset(Mode::Auto, Some(0.1)), -3.0);

        // Off and explicit Offset modes.
        assert_eq!(compute_offset(Mode::Off, Some(0.5)), 0.0);
        assert_eq!(compute_offset(Mode::Offset(-1.0), None), -1.0);
        assert_eq!(compute_offset(Mode::Offset(-1.0), Some(1.0)), -1.0);
        assert_eq!(compute_offset(Mode::Offset(f32::NAN), None), 0.0);
    }

    static MIP_BIAS_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn mip_bias_render_scale_boot_seeding_env_and_seed_if_unset() {
        use mip_bias::{
            Mode, bias_delta, compute_offset, mode, parse_render_scale_env, render_scale,
            seed_scale_if_unset, set_scale,
        };

        // Env parsing: VICTORY_RENDER_SCALE takes precedence over LARP_RENDER_SCALE.
        assert_eq!(parse_render_scale_env(None, None), None);
        assert_eq!(parse_render_scale_env(Some(""), Some("  ")), None);
        assert_eq!(parse_render_scale_env(Some("0.67"), Some("0.5")), Some(0.67));
        assert_eq!(parse_render_scale_env(None, Some("0.5")), Some(0.5));
        assert_eq!(parse_render_scale_env(Some("1"), None), Some(1.0));
        assert_eq!(parse_render_scale_env(Some("67%"), None), Some(0.67));
        assert_eq!(parse_render_scale_env(Some("performance"), None), Some(0.5));
        assert_eq!(parse_render_scale_env(Some("native"), None), Some(1.0));
        assert_eq!(parse_render_scale_env(Some("0"), None), None);
        assert_eq!(parse_render_scale_env(Some("-0.5"), None), None);
        assert_eq!(parse_render_scale_env(Some("NaN"), None), None);

        // Seeded native 1.0x still strictly yields 0.0 delta.
        assert_eq!(compute_offset(Mode::Auto, parse_render_scale_env(Some("1"), None)), 0.0);
        // Seeded 0.67 yields expected negative bias in passthrough & before Frame 1.
        let seeded_67 = compute_offset(Mode::Auto, parse_render_scale_env(Some("0.67"), None));
        assert!((seeded_67 - (-1.5778)).abs() < 1e-3);

        // Live compare_exchange seeding path (boot-time / ffx_create_context).
        let _guard = MIP_BIAS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if mode() == Mode::Auto {
            set_scale(None);
            assert_eq!(render_scale(), None);
            assert_eq!(bias_delta(), 0.0);

            // First seed (e.g. Series S 1280x720 -> 1920x1080) takes effect immediately.
            assert!(seed_scale_if_unset(Some(1280.0 / 1920.0)));
            assert!((bias_delta() - (-1.585)).abs() < 1e-3);

            // Second seed does NOT clobber an already-populated scale.
            assert!(!seed_scale_if_unset(Some(0.5)));
            assert!((bias_delta() - (-1.585)).abs() < 1e-3);

            // Native 1.0 seed keeps bias_delta strictly 0.0.
            set_scale(None);
            assert!(seed_scale_if_unset(Some(1.0)));
            assert_eq!(render_scale(), Some(1.0));
            assert_eq!(bias_delta(), 0.0);

            set_scale(None);
        }
    }

    #[test]
    fn mip_bias_adjust_sampler_bias_clamping_and_live_atomic() {
        use mip_bias::{
            MIP_LOD_BIAS_MAX, MIP_LOD_BIAS_MIN, Mode, adjust_sampler_bias,
            adjust_sampler_bias_with_delta, bias_delta, mode, render_scale, set_scale,
            should_adjust_sampler,
        };

        assert_eq!(MIP_LOD_BIAS_MIN, -15.0);
        assert_eq!(MIP_LOD_BIAS_MAX, 15.0);

        // Zero delta returns original bias untouched (including negative/positive/zero).
        assert_eq!(adjust_sampler_bias_with_delta(-0.5, 0.0), -0.5);
        assert_eq!(adjust_sampler_bias_with_delta(0.0, 0.0), 0.0);
        assert_eq!(adjust_sampler_bias_with_delta(2.25, 0.0), 2.25);

        // Non-zero delta sums and clamps to NVIDIA-safe [-15.0, 15.0] sampler limits.
        assert_eq!(adjust_sampler_bias_with_delta(-0.5, -1.5), -2.0);
        assert_eq!(adjust_sampler_bias_with_delta(-10.0, -10.0), MIP_LOD_BIAS_MIN);
        assert_eq!(adjust_sampler_bias_with_delta(12.0, 10.0), MIP_LOD_BIAS_MAX);
        assert_eq!(adjust_sampler_bias_with_delta(f32::NAN, -1.0), -1.0);

        // Sampler filter eligibility mirrors VODKA v0.7.1 rules.
        assert!(should_adjust_sampler(false, false, false, 0.0, 1000.0));
        assert!(!should_adjust_sampler(true, false, false, 0.0, 1000.0));
        assert!(!should_adjust_sampler(false, true, false, 0.0, 1000.0));
        assert!(!should_adjust_sampler(false, false, true, 0.0, 1000.0));
        assert!(!should_adjust_sampler(false, false, false, 3.0, 3.0));

        // Exercise lock-free atomic set_scale / bias_delta / adjust_sampler_bias path.
        let _guard = MIP_BIAS_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if mode() == Mode::Auto {
            set_scale(Some(1.0));
            assert_eq!(render_scale(), Some(1.0));
            assert_eq!(bias_delta(), 0.0);
            assert_eq!(adjust_sampler_bias(-0.25), -0.25);

            set_scale(Some(0.5));
            assert_eq!(render_scale(), Some(0.5));
            assert!((bias_delta() - (-2.0)).abs() < 1e-6);
            assert!((adjust_sampler_bias(-0.25) - (-2.25)).abs() < 1e-6);

            // Invalid scales clear ratio back to None -> 0.0.
            set_scale(Some(f32::NAN));
            assert_eq!(render_scale(), None);
            assert_eq!(bias_delta(), 0.0);

            set_scale(None);
            assert_eq!(bias_delta(), 0.0);
        }
    }

    #[test]
    fn fsr_history_tracker_detects_discontinuities_and_missed_frames() {
        let mut t = FsrHistoryTracker::default();
        let t0 = Instant::now();
        let r = [1280, 720];
        let u = [1920, 1080];

        // 1. First frame always resets.
        assert_eq!(
            t.evaluate_reset(false, r, u, 16.67, Some(10), t0),
            (true, FsrResetReason::FirstFrame)
        );
        t.record_success(r, u, Some(10), t0, true);
        assert_eq!(t.dispatch_count, 1);
        assert_eq!(t.forced_resets, 1);

        // 2. Normal consecutive frame does NOT reset.
        let t1 = t0 + Duration::from_millis(16);
        assert_eq!(
            t.evaluate_reset(false, r, u, 16.67, Some(11), t1),
            (false, FsrResetReason::None)
        );
        t.record_success(r, u, Some(11), t1, false);

        // 3. Render dimension change forces reset.
        let t2 = t1 + Duration::from_millis(16);
        assert_eq!(
            t.evaluate_reset(false, [960, 540], u, 16.67, Some(12), t2),
            (true, FsrResetReason::DimensionChanged)
        );
        // Upscale dimension change also forces reset.
        assert_eq!(
            t.evaluate_reset(false, r, [2560, 1440], 16.67, Some(12), t2),
            (true, FsrResetReason::DimensionChanged)
        );

        // 4. Invalid frame_time_delta (NaN, Inf, <=0, >500ms) forces reset.
        for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -5.0, 500.1, 1200.0] {
            assert_eq!(
                t.evaluate_reset(false, r, u, bad_dt, Some(12), t2),
                (true, FsrResetReason::InvalidFrameTime),
                "bad_dt={bad_dt}"
            );
        }
        // Boundary 500.0ms is still valid.
        assert_eq!(
            t.evaluate_reset(false, r, u, 500.0, Some(12), t2),
            (false, FsrResetReason::None)
        );

        // 5. Skipped frames (> 2) force FrameGap reset; <= 2 does not.
        assert_eq!(
            t.evaluate_reset(false, r, u, 16.67, Some(13), t2),
            (false, FsrResetReason::None)
        );
        assert_eq!(
            t.evaluate_reset(false, r, u, 16.67, Some(14), t2),
            (true, FsrResetReason::FrameGap)
        );
        // Counter regression also forces FrameGap.
        assert_eq!(
            t.evaluate_reset(false, r, u, 16.67, Some(5), t2),
            (true, FsrResetReason::FrameGap)
        );

        // 6. Wall-clock pause (> 350ms) forces TimeGap reset.
        let t_ok = t1 + Duration::from_millis(350);
        assert_eq!(
            t.evaluate_reset(false, r, u, 16.67, Some(12), t_ok),
            (false, FsrResetReason::None)
        );
        let t_pause = t1 + Duration::from_millis(351);
        assert_eq!(
            t.evaluate_reset(false, r, u, 16.67, Some(12), t_pause),
            (true, FsrResetReason::TimeGap)
        );

        // 7. Missed/failed dispatch sets pending_reset; only a successful dispatch clears it
        //    (including retrying a failed title-requested reset, matching VODKA fsr.rs).
        assert_eq!(
            t.evaluate_reset(true, r, u, 16.67, Some(12), t2),
            (true, FsrResetReason::TitleRequested)
        );
        t.record_missed();
        assert!(t.pending_reset);
        assert_eq!(
            t.evaluate_reset(false, r, u, 16.67, Some(12), t2),
            (true, FsrResetReason::PendingGap)
        );
        // Another miss keeps pending_reset armed.
        t.record_missed();
        assert_eq!(
            t.evaluate_reset(false, r, u, 16.67, Some(12), t2),
            (true, FsrResetReason::PendingGap)
        );
        // Successful dispatch clears pending_reset.
        t.record_success(r, u, Some(12), t2, true);
        assert!(!t.pending_reset);
        assert_eq!(
            t.evaluate_reset(false, r, u, 16.67, Some(13), t2 + Duration::from_millis(16)),
            (false, FsrResetReason::None)
        );
    }

    #[test]
    fn fsr_dispatch_sanitization_neutralizes_nan_inf_and_invalid_domain() {
        let dirty = VkUpscaleDispatch {
            context_handle: VK_CTX_TAG | 99,
            resources: [(0, 0); 7],
            jitter: [f32::NAN, f32::NEG_INFINITY],
            motion_scale: [f32::INFINITY, -720.0],
            render_size: [1280, 720],
            upscale_size: [1920, 1080],
            enable_sharpening: true,
            sharpness: f32::NAN,
            frame_time_delta: f32::NAN,
            pre_exposure: -0.5,
            reset: false,
            camera_near: 0.0,
            camera_far: f32::INFINITY,
            camera_fov_y: 4.0, // >= PI
            view_space_to_meters: f32::NAN,
            create_flags: FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE,
            dispatch_flags: 0,
        };
        let s = sanitize_fsr_dispatch(&dirty, 0.35);
        assert_eq!(s.jitter, [0.0, 0.0]);
        assert_eq!(s.motion_scale, [0.0, -720.0]);
        assert!(s.enable_sharpening);
        assert_eq!(s.sharpness, 0.35);
        assert_eq!(s.frame_time_delta, FSR_DEFAULT_FRAME_TIME_MS);
        assert_eq!(s.pre_exposure, 1.0);
        assert_eq!(s.camera_near, 0.1);
        assert_eq!(s.camera_far, 1000.0);
        assert_eq!(s.camera_fov_y, FSR_DEFAULT_FOV_Y);
        assert_eq!(s.view_space_to_meters, 1.0);

        // Valid finite values (including negative motion_scale and reversed-Z) pass through unchanged.
        let clean = VkUpscaleDispatch {
            jitter: [-0.25, 0.1667],
            motion_scale: [-1280.0, -720.0],
            enable_sharpening: true,
            sharpness: 0.6,
            frame_time_delta: 16.67,
            pre_exposure: 2.5,
            camera_near: 10000.0,
            camera_far: 0.05,
            camera_fov_y: 0.85,
            view_space_to_meters: 1.0,
            ..dirty
        };
        let c = sanitize_fsr_dispatch(&clean, 0.35);
        assert_eq!(c.jitter, [-0.25, 0.1667]);
        assert_eq!(c.motion_scale, [-1280.0, -720.0]);
        assert_eq!(c.sharpness, 0.6);
        assert_eq!(c.frame_time_delta, 16.67);
        assert_eq!(c.pre_exposure, 2.5);
        assert_eq!(c.camera_near, 10000.0);
        assert_eq!(c.camera_far, 0.05);
        assert_eq!(c.camera_fov_y, 0.85);
        assert_eq!(c.view_space_to_meters, 1.0);

        // Guard against degenerate camera_near == camera_far after fallback sanitization.
        let collide_far = VkUpscaleDispatch {
            camera_near: 1000.0,
            camera_far: f32::NAN,
            ..clean.clone()
        };
        let cf = sanitize_fsr_dispatch(&collide_far, 0.0);
        assert!((cf.camera_far - cf.camera_near).abs() > 1.0);
        assert_eq!(cf.camera_near, 1000.0);
        assert_eq!(cf.camera_far, 0.1);

        let collide_near = VkUpscaleDispatch {
            camera_near: f32::NAN,
            camera_far: 0.1,
            ..clean.clone()
        };
        let cn = sanitize_fsr_dispatch(&collide_near, 0.0);
        assert!((cn.camera_far - cn.camera_near).abs() > 1.0);
        assert_eq!(cn.camera_near, 0.1);
        assert_eq!(cn.camera_far, 1000.0);

        let equal_planes = VkUpscaleDispatch {
            camera_near: 50.0,
            camera_far: 50.0,
            ..clean
        };
        let eqp = sanitize_fsr_dispatch(&equal_planes, 0.0);
        assert!((eqp.camera_far - eqp.camera_near).abs() > 1.0);
    }
}
