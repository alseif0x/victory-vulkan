//! Native Vulkan 1.3 Motion-Vector Frame Generation (MVFG) with HUD-less
//! UI Re-Compositing and optional NVIDIA `VK_NV_optical_flow` (OFA) input.
//!
//! Ported from `larp-upstream`'s `mvfg.rs` + `mvfg.hlsl` + `hudless.rs` to
//! zero-Streamline, zero-Wine/NGX native Vulkan 1.3 compute shaders:
//!
//! 1. **`mvfg_luma_down.spv`**: builds a 5-level perceptual luma + gradient
//!    pyramid starting at quarter resolution (`w/4 × h/4`, matching NVIDIA
//!    `VK_NV_optical_flow`'s native 4×4 grid; PQ-encoded for linear HDR).
//! 2. **`mvfg_scene_cut.spv`**: single-workgroup GPU scene-cut detector over
//!    the coarsest pyramid level (`prev_luma[4]` vs `curr_luma[4]`, zero CPU
//!    sync stall). On a sudden scene cut (`metric > VICTORY_VK_MVFG_CUT_THRESH`,
//!    default `0.18`), `mvfg_resolve` falls back cleanly to frame B repeat.
//! 3. **`mvfg_flow_est.spv`**: coarse-to-fine bidirectional optical flow
//!    estimator (`B -> A` and `A -> B`) with optional external
//!    `ofa_flow_image: Option<vk::ImageView>` input slot ready to blend RTX
//!    3070 Ti `VK_NV_optical_flow` (`Fam 5`) hardware motion vectors.
//! 4. **`mvfg_scatter.spv`**: clears scatter keys / `warp_pyr[0]`, dilates
//!    edge flow, and splats B's texels to interpolated time `alpha` with a
//!    2×2 footprint using `imageAtomicMax` priority (`mvfg.hlsl` passes 0–3).
//! 5. **`mvfg_pyramid_fill.spv`**: background-preferring pyramid downsample
//!    and hole-filling upsample (`mvfg.hlsl` passes 4–5).
//! 6. **`mvfg_resolve.spv`**: occlusion-aware bidirectional warp, forward-flow
//!    disocclusion hole refinement, border fade, static-shading / subtitle
//!    protection, and temporal confidence blend (`mvfg.hlsl` pass 6).
//!
//! ### HUD-less Re-Compositing
//! Operates strictly on `base_tex` (the 3D scene plane captured BEFORE
//! `PlaneCompositor` overlays `over_tex`), then passes each generated
//! interpolated 3D frame through `PlaneCompositor::compose` with the crisp
//! live `over_tex` HUD/UI on top — zero UI warping or ghosting!
//!
//! ### Environment Toggles
//! - `VICTORY_VK_FRAMEGEN` (aliases `VICTORY_FRAMEGEN`, `LARP_MVFG`):
//!   `0` (default safe OFF), `2` (2× FG: `alpha = 0.5`), `3` (3× FG: `alpha = 1/3, 2/3`).
//! - `VICTORY_VK_MVFG_CUT_THRESH`: scene-cut reset threshold (default `0.18`).
//! - `VICTORY_VK_MVFG_PACE`: `1` (default paced presentation) or `0` (uncapped).
//! - `LARP_MVFG_OFF`: optional comma-separated debug flags (`nogap,noedge,noshade,nocore,noboth`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Number of pyramid levels in the MVFG luma / flow / scatter-fill hierarchy.
/// Level 0 is quarter-res (`ceil(w/4) × ceil(h/4)`), matching NVIDIA OFA 4×4 grid.
pub const MVFG_PYR_LEVELS: usize = 5;

/// Compute workgroup dimension (`8×8`) for spatial MVFG shaders.
pub const MVFG_GROUP_SIZE: u32 = 8;

/// Default scene-cut detection threshold (`VICTORY_VK_MVFG_CUT_THRESH`).
pub const DEFAULT_CUT_THRESH: f32 = 0.18;

/// Default blend weight for photometrically-verified external `VK_NV_optical_flow` vectors.
pub const DEFAULT_OFA_BLEND: f32 = 0.85;

// Shader flag bits matching `mvfg_resolve.comp` / `mvfg_scatter.comp` / `mvfg.hlsl`.
pub const MVFG_FLAG_HDR: u32 = 2;
pub const MVFG_FLAG_SHOW_B: u32 = 4;
pub const MVFG_FLAG_NOGAP: u32 = 8;
pub const MVFG_FLAG_NOEDGE: u32 = 16;
pub const MVFG_FLAG_NOSHADE: u32 = 32;
pub const MVFG_FLAG_NOCORE: u32 = 64;
pub const MVFG_FLAG_NOBOTH: u32 = 128;

// Flow-estimator flag bits matching `mvfg_flow_est.comp`.
pub const FLOW_FLAG_HAS_COARSE: u32 = 1;
pub const FLOW_FLAG_HAS_OFA: u32 = 2;
pub const FLOW_FLAG_IS_FORWARD: u32 = 4;
pub const FLOW_FLAG_OFA_INVERT: u32 = 8;

/// Precompiled, `spirv-val --target-env vulkan1.3` verified SPIR-V compute shaders.
pub const MVFG_LUMA_DOWN_SPV: &[u8] = include_bytes!("mvfg/mvfg_luma_down.spv");
pub const MVFG_SCENE_CUT_SPV: &[u8] = include_bytes!("mvfg/mvfg_scene_cut.spv");
pub const MVFG_FLOW_EST_SPV: &[u8] = include_bytes!("mvfg/mvfg_flow_est.spv");
pub const MVFG_SCATTER_SPV: &[u8] = include_bytes!("mvfg/mvfg_scatter.spv");
pub const MVFG_PYRAMID_FILL_SPV: &[u8] = include_bytes!("mvfg/mvfg_pyramid_fill.spv");
pub const MVFG_RESOLVE_SPV: &[u8] = include_bytes!("mvfg/mvfg_resolve.spv");

/// Selected native Vulkan MVFG multiplier mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MvfgMode {
    /// Disabled (default safe mode: 0 allocations, 0 overhead).
    Off,
    /// 2× frame generation: 1 interpolated frame (`alpha = 0.5`) per real frame.
    X2,
    /// 3× frame generation: 2 interpolated frames (`alpha = 1/3, 2/3`) per real frame.
    X3,
}

impl MvfgMode {
    /// Number of generated interpolated frames emitted per real title frame.
    #[inline]
    pub const fn generated_per_frame(self) -> usize {
        match self {
            Self::Off => 0,
            Self::X2 => 1,
            Self::X3 => 2,
        }
    }

    /// Total output multiplier (`1`, `2`, or `3`).
    #[inline]
    pub const fn multiplier(self) -> u32 {
        match self {
            Self::Off => 1,
            Self::X2 => 2,
            Self::X3 => 3,
        }
    }

    /// Canonical telemetry tag (`"off"`, `"2x"`, `"3x"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::X2 => "2x",
            Self::X3 => "3x",
        }
    }

    /// Ordered interpolation timestamps `alpha` in `(0, 1)` for each generated frame.
    pub const fn alpha_schedule(self) -> &'static [f32] {
        match self {
            Self::Off => &[],
            Self::X2 => &[0.5],
            Self::X3 => &[1.0 / 3.0, 2.0 / 3.0],
        }
    }
}

/// Parses `VICTORY_VK_FRAMEGEN` (with fallback aliases `VICTORY_FRAMEGEN`, `LARP_MVFG`).
pub fn parse_mvfg_mode(
    vk_fg: Option<&str>,
    fg_alias: Option<&str>,
    larp_alias: Option<&str>,
) -> MvfgMode {
    fn non_empty(v: Option<&str>) -> Option<&str> {
        v.map(str::trim).filter(|s| !s.is_empty())
    }
    let Some(val) = non_empty(vk_fg)
        .or_else(|| non_empty(fg_alias))
        .or_else(|| non_empty(larp_alias))
    else {
        return MvfgMode::Off;
    };
    match val.to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" | "disabled" => MvfgMode::Off,
        "2" | "2x" | "on" | "true" | "yes" | "1" => MvfgMode::X2,
        "3" | "3x" => MvfgMode::X3,
        _ => {
            if let Ok(n) = val.parse::<u32>() {
                match n {
                    0 | 1 => MvfgMode::Off,
                    2 => MvfgMode::X2,
                    _ => MvfgMode::X3,
                }
            } else {
                MvfgMode::Off
            }
        }
    }
}

/// Active MVFG mode cached from process environment (`VICTORY_VK_FRAMEGEN` /
/// `VICTORY_FRAMEGEN` / `LARP_MVFG`). Defaults to `MvfgMode::Off`.
#[inline]
pub fn active_mode() -> MvfgMode {
    static MODE: OnceLock<MvfgMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let vk = std::env::var("VICTORY_VK_FRAMEGEN").ok();
        let fg = std::env::var("VICTORY_FRAMEGEN").ok();
        let larp = std::env::var("LARP_MVFG").ok();
        let m = parse_mvfg_mode(vk.as_deref(), fg.as_deref(), larp.as_deref());
        if m != MvfgMode::Off {
            tracing::info!(
                mode = m.as_str(),
                cut_thresh = cut_threshold(),
                pace = pacing_enabled(),
                "[victory-vulkan] native MVFG frame generation enabled"
            );
        }
        m
    })
}

/// Parses `VICTORY_VK_MVFG_CUT_THRESH` (clamped to `[0.01, 1.0]`, default `0.18`).
pub fn parse_cut_threshold(raw: Option<&str>) -> f32 {
    raw.map(str::trim)
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map_or(DEFAULT_CUT_THRESH, |v| v.clamp(0.01, 1.0))
}

/// Active scene-cut threshold cached from `VICTORY_VK_MVFG_CUT_THRESH`.
#[inline]
pub fn cut_threshold() -> f32 {
    static THRESH: OnceLock<f32> = OnceLock::new();
    *THRESH.get_or_init(|| {
        let raw = std::env::var("VICTORY_VK_MVFG_CUT_THRESH").ok();
        parse_cut_threshold(raw.as_deref())
    })
}

/// Whether paced sub-frame presentation timing is enabled (`VICTORY_VK_MVFG_PACE`, default true).
#[inline]
pub fn pacing_enabled() -> bool {
    static PACE: OnceLock<bool> = OnceLock::new();
    *PACE.get_or_init(|| {
        !std::env::var("VICTORY_VK_MVFG_PACE")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// Optional debug rule switches from `LARP_MVFG_OFF` (`nogap,noedge,noshade,nocore,noboth`).
pub fn parse_debug_flags(raw: Option<&str>) -> u32 {
    let Some(list) = raw else {
        return 0;
    };
    let mut flags = 0u32;
    for name in list.split(',').map(str::trim) {
        flags |= match name {
            "nogap" => MVFG_FLAG_NOGAP,
            "noedge" => MVFG_FLAG_NOEDGE,
            "noshade" => MVFG_FLAG_NOSHADE,
            "nocore" => MVFG_FLAG_NOCORE,
            "noboth" => MVFG_FLAG_NOBOTH,
            _ => 0,
        };
    }
    flags
}

fn debug_flags() -> u32 {
    static FLAGS: OnceLock<u32> = OnceLock::new();
    *FLAGS.get_or_init(|| parse_debug_flags(std::env::var("LARP_MVFG_OFF").ok().as_deref()))
}

/// Computes the 5-level quarter-res pyramid dimensions for a `width × height` scene.
/// Level 0 is `ceil(w/4) × ceil(h/4)` (aligned with NVIDIA `VK_NV_optical_flow` 4×4 grid),
/// and each subsequent level halves via `div_ceil(2).max(1)`.
pub fn compute_pyramid_sizes(width: u32, height: u32) -> [[u32; 2]; MVFG_PYR_LEVELS] {
    let mut sizes = [[1u32; 2]; MVFG_PYR_LEVELS];
    let mut w = width.max(1).div_ceil(4).max(1);
    let mut h = height.max(1).div_ceil(4).max(1);
    for slot in &mut sizes {
        *slot = [w, h];
        w = w.div_ceil(2).max(1);
        h = h.div_ceil(2).max(1);
    }
    sizes
}

/// Pure-CPU reference scene-cut metric matching `mvfg_scene_cut.comp`:
/// `metric = mean(|lumaA - lumaB|) + 0.35 * mean(|gradA - gradB|)`.
/// Returns `(is_cut, metric)`.
pub fn evaluate_scene_cut(
    prev_coarse: &[[f32; 2]],
    curr_coarse: &[[f32; 2]],
    cut_thresh: f32,
    force_cut: bool,
) -> (bool, f32) {
    let n = prev_coarse.len().min(curr_coarse.len());
    if force_cut {
        return (true, 1.0);
    }
    if n == 0 {
        return (false, 0.0);
    }
    let mut luma_diff = 0.0f32;
    let mut grad_diff = 0.0f32;
    for i in 0..n {
        luma_diff += (prev_coarse[i][0] - curr_coarse[i][0]).abs();
        grad_diff += (prev_coarse[i][1] - curr_coarse[i][1]).abs();
    }
    let denom = n as f32;
    let metric = (luma_diff / denom) + 0.35 * (grad_diff / denom);
    (metric > cut_thresh, metric)
}

/// Exact VRAM resource budget breakdown for `MvfgEngine` at a given scene resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MvfgVramBudget {
    pub prev_scene_bytes: u64,
    pub out_scene_bytes: u64,
    pub luma_pyramids_bytes: u64,
    pub flow_textures_bytes: u64,
    pub scatter_keys_bytes: u64,
    pub warp_pyramid_bytes: u64,
    pub misc_bytes: u64,
}

impl MvfgVramBudget {
    /// Computes the exact VRAM footprint in bytes for `width × height` in SDR (`4 B/px`)
    /// or linear HDR (`8 B/px`).
    pub fn for_resolution(width: u32, height: u32, hdr: bool) -> Self {
        let w = u64::from(width.max(1));
        let h = u64::from(height.max(1));
        let scene_bpp: u64 = if hdr { 8 } else { 4 };
        let scene_bytes = w * h * scene_bpp;

        let pyr = compute_pyramid_sizes(width, height);
        let pyr_texels: u64 = pyr.iter().map(|&[pw, ph]| u64::from(pw) * u64::from(ph)).sum();
        let l0_texels = u64::from(pyr[0][0]) * u64::from(pyr[0][1]);

        // prev_luma + curr_luma: 2 pyramids × RG8 (2 B/px)
        let luma_pyramids_bytes = pyr_texels * 2 * 2;
        // flow_bwd + flow_fwd: 2 L0 textures × RGBA16F (8 B/px)
        let flow_textures_bytes = l0_texels * 8 * 2;
        // scatter_keys: L0 R32_UINT (4 B/px)
        let scatter_keys_bytes = l0_texels * 4;
        // warp_pyr: 5 levels × RGBA16F (8 B/px)
        let warp_pyramid_bytes = pyr_texels * 8;
        // cut_tex (4×1 R32U = 16 B) + dummy_ofa (1×1 RGBA16F = 8 B) + 32 B readback
        let misc_bytes = 64;

        Self {
            prev_scene_bytes: scene_bytes,
            out_scene_bytes: scene_bytes,
            luma_pyramids_bytes,
            flow_textures_bytes,
            scatter_keys_bytes,
            warp_pyramid_bytes,
            misc_bytes,
        }
    }

    /// Bytes used strictly by the intermediate pyramid/flow/scatter textures.
    #[inline]
    pub const fn intermediate_bytes(&self) -> u64 {
        self.luma_pyramids_bytes
            + self.flow_textures_bytes
            + self.scatter_keys_bytes
            + self.warp_pyramid_bytes
            + self.misc_bytes
    }

    /// Total bytes including `prev_scene`, `out_scene`, and all intermediates.
    #[inline]
    pub const fn total_bytes(&self) -> u64 {
        self.prev_scene_bytes + self.out_scene_bytes + self.intermediate_bytes()
    }

    /// Total VRAM footprint in MiB.
    #[inline]
    pub fn total_mib(&self) -> f64 {
        self.total_bytes() as f64 / (1024.0 * 1024.0)
    }

    /// Intermediate pyramid/flow VRAM footprint in MiB.
    #[inline]
    pub fn intermediate_mib(&self) -> f64 {
        self.intermediate_bytes() as f64 / (1024.0 * 1024.0)
    }
}

/// Optional configuration for external hardware optical flow (`VK_NV_optical_flow`).
#[derive(Clone, Copy, Debug)]
pub struct OfaFlowConfig {
    /// Multiplier converting raw OFA texels into MVFG flow-level (`w/4 × h/4`) pixels.
    /// For RTX 3070 Ti `VK_NV_optical_flow` 4×4 grid converted to full-res pixels,
    /// `[0.25, 0.25]` converts full-res pixel deltas to 4×4 flow-grid units; for S10.5
    /// normalized values, scale accordingly.
    pub scale: [f32; 2],
    /// Blend weight in `0.0..=1.0` when OFA vector passes photometric verification.
    pub blend: f32,
    /// Set true if the external OFA field points `A -> B` instead of `B -> A`.
    pub invert_sign: bool,
}

impl Default for OfaFlowConfig {
    fn default() -> Self {
        Self {
            scale: [0.25, 0.25],
            blend: DEFAULT_OFA_BLEND,
            invert_sign: false,
        }
    }
}

/// Sub-frame presentation pacer using an EMA of the real title frame interval.
#[derive(Clone, Debug)]
pub struct MvfgPacer {
    last_real_present: Option<Instant>,
    ema_interval_us: f64,
}

impl Default for MvfgPacer {
    fn default() -> Self {
        Self::new()
    }
}

impl MvfgPacer {
    pub fn new() -> Self {
        Self {
            last_real_present: None,
            ema_interval_us: 16_667.0,
        }
    }

    /// Records the arrival of a new real title frame and updates the smoothed
    /// frame interval EMA (clamped to `[2 ms .. 100 ms]`).
    pub fn on_real_frame(&mut self, now: Instant) {
        if let Some(prev) = self.last_real_present {
            let dt_us = now.saturating_duration_since(prev).as_micros() as f64;
            let clamped = dt_us.clamp(2_000.0, 100_000.0);
            self.ema_interval_us = self.ema_interval_us * 0.8 + clamped * 0.2;
        }
        self.last_real_present = Some(now);
    }

    /// Target delay between sub-frame presentations for `mode`, leaving 15%
    /// headroom for swapchain acquire/compose so we never miss the real frame's
    /// deadline. Capped at 16.67 ms per sub-frame.
    pub fn sub_frame_delay(&self, mode: MvfgMode) -> Duration {
        let mult = mode.multiplier();
        if mult <= 1 {
            return Duration::ZERO;
        }
        let target_us = ((self.ema_interval_us / f64::from(mult)) * 0.85).clamp(0.0, 16_667.0);
        Duration::from_micros(target_us as u64)
    }

    #[inline]
    pub fn ema_interval_us(&self) -> f64 {
        self.ema_interval_us
    }
}

// ===========================================================================
// Push Constant Structs (exact byte-for-byte match with GLSL shaders)
// ===========================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LumaDownParams {
    pub src_size: [u32; 2],
    pub dst_size: [u32; 2],
    pub mode: u32,
    pub flags: u32,
    pub _pad: [u32; 2],
}
const _: () = assert!(std::mem::size_of::<LumaDownParams>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SceneCutParams {
    pub coarse_size: [u32; 2],
    pub cut_thresh: f32,
    pub flags: u32,
    pub _pad: [u32; 4],
}
const _: () = assert!(std::mem::size_of::<SceneCutParams>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FlowEstParams {
    pub level_size: [u32; 2],
    pub coarse_size: [u32; 2],
    pub ofa_scale: [f32; 2],
    pub ofa_blend: f32,
    pub flags: u32,
    pub max_flow: f32,
    pub _pad: [u32; 3],
}
const _: () = assert!(std::mem::size_of::<FlowEstParams>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ScatterParams {
    pub flow_size: [u32; 2],
    pub alpha: f32,
    pub pass_mode: u32,
    pub flags: u32,
    pub _pad: [u32; 3],
}
const _: () = assert!(std::mem::size_of::<ScatterParams>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PyrFillParams {
    pub fine_size: [u32; 2],
    pub coarse_size: [u32; 2],
    pub pass_mode: u32,
    pub _pad: [u32; 3],
}
const _: () = assert!(std::mem::size_of::<PyrFillParams>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ResolveParams {
    pub osz: [u32; 2],
    pub fsz: [u32; 2],
    pub alpha: f32,
    pub flags: u32,
    pub _pad: [u32; 6],
}
const _: () = assert!(std::mem::size_of::<ResolveParams>() == 48);

#[cfg(feature = "vulkan")]
#[inline]
fn pod_bytes<T: Copy>(val: &T) -> &[u8] {
    // SAFETY: All push-constant structs are `#[repr(C)]` plain-old-data with explicit padding.
    unsafe {
        std::slice::from_raw_parts((val as *const T).cast::<u8>(), std::mem::size_of::<T>())
    }
}

// ===========================================================================
// Telemetry Counters (`mvfg=off|2x|3x,gen=N,cuts=M`)
// ===========================================================================

static MVFG_GEN_FRAMES: AtomicU64 = AtomicU64::new(0);
static MVFG_SCENE_CUTS: AtomicU64 = AtomicU64::new(0);
static MVFG_OFA_FRAMES: AtomicU64 = AtomicU64::new(0);

/// Snapshot of live MVFG counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MvfgTelemetry {
    pub mode: MvfgMode,
    pub generated_frames: u64,
    pub scene_cuts: u64,
    pub ofa_frames: u64,
}

/// Reads the live MVFG telemetry snapshot.
pub fn telemetry_snapshot() -> MvfgTelemetry {
    MvfgTelemetry {
        mode: active_mode(),
        generated_frames: MVFG_GEN_FRAMES.load(Relaxed),
        scene_cuts: MVFG_SCENE_CUTS.load(Relaxed),
        ofa_frames: MVFG_OFA_FRAMES.load(Relaxed),
    }
}

/// Formats the compact telemetry field: `off|2x|3x,gen=N,cuts=M`.
pub fn format_telemetry(t: MvfgTelemetry) -> String {
    format!("{},gen={},cuts={}", t.mode.as_str(), t.generated_frames, t.scene_cuts)
}

/// Returns the formatted live telemetry string for `vulkan_bridge` logs.
pub fn telemetry_summary() -> String {
    format_telemetry(telemetry_snapshot())
}

// ===========================================================================
// Native Vulkan 1.3 MVFG Compute Engine
// ===========================================================================

#[cfg(feature = "vulkan")]
mod vk_impl {
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    use anyhow::{Context, Result, bail};
    use victory_vulkan::{
        AcquiredImage, CommandRecorder, CommandRing, PlaneCompositor, TextureDesc, TextureKind,
        VulkanDevice, VulkanSwapchain, VulkanTexture, vk,
    };

    use super::*;

    /// Ring of pre-allocated descriptor sets per layout (supports multi-pass 3× FG
    /// across multiple in-flight frames with zero runtime pool contention).
    const RING_SETS_LUMA: usize = 64;
    const RING_SETS_CUT: usize = 16;
    const RING_SETS_FLOW: usize = 128;
    const RING_SETS_SCATTER: usize = 64;
    const RING_SETS_PYR: usize = 128;
    const RING_SETS_RESOLVE: usize = 32;
    const RETIRE_RING_LEN: usize = 4;

    static MVFG_GIVEN_UP: AtomicBool = AtomicBool::new(false);

    fn spv_bytes_to_words(bytes: &[u8]) -> Vec<u32> {
        debug_assert!(bytes.len().is_multiple_of(4));
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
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
        let res =
            unsafe { raw.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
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
        )
    }

    fn color_subresource() -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1)
    }

    fn cmd_image_barrier(
        dev: &VulkanDevice,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) {
        let bar = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .old_layout(old_layout)
            .new_layout(new_layout)
            .image(image)
            .subresource_range(color_subresource())];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&bar);
        unsafe { dev.device.cmd_pipeline_barrier2(cmd, &dep) };
    }

    struct DescriptorRing {
        sets: Vec<vk::DescriptorSet>,
        cursor: usize,
    }

    impl DescriptorRing {
        fn next(&mut self) -> vk::DescriptorSet {
            let s = self.sets[self.cursor];
            self.cursor = (self.cursor + 1) % self.sets.len();
            s
        }
    }

    /// Tiny 2-slot host-visible buffer for non-blocking GPU->CPU scene-cut telemetry readback.
    struct CutReadbackRing {
        dev: Arc<VulkanDevice>,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        mapped: *mut u32,
        slot_seq: [u64; 2],
        slot_pending: [bool; 2],
        next_slot: usize,
    }

    // SAFETY: `mapped` points to coherent device memory owned exclusively by `CutReadbackRing`.
    unsafe impl Send for CutReadbackRing {}

    impl CutReadbackRing {
        fn new(dev: Arc<VulkanDevice>) -> Option<Self> {
            let raw = &dev.device;
            let buf_info = vk::BufferCreateInfo::default()
                .size(64)
                .usage(vk::BufferUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = unsafe { raw.create_buffer(&buf_info, None) }.ok()?;
            let req = unsafe { raw.get_buffer_memory_requirements(buffer) };
            let mem_props = unsafe {
                dev.instance
                    .get_physical_device_memory_properties(dev.physical_device)
            };
            let wanted =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let mem_type = (0..mem_props.memory_type_count).find(|&i| {
                (req.memory_type_bits & (1 << i)) != 0
                    && mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(wanted)
            })?;
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size.max(64))
                .memory_type_index(mem_type);
            let memory = match unsafe { raw.allocate_memory(&alloc_info, None) } {
                Ok(m) => m,
                Err(_) => {
                    unsafe { raw.destroy_buffer(buffer, None) };
                    return None;
                }
            };
            if unsafe { raw.bind_buffer_memory(buffer, memory, 0) }.is_err() {
                unsafe {
                    raw.free_memory(memory, None);
                    raw.destroy_buffer(buffer, None);
                }
                return None;
            }
            let mapped = match unsafe {
                raw.map_memory(memory, 0, 64, vk::MemoryMapFlags::empty())
            } {
                Ok(p) => p.cast::<u32>(),
                Err(_) => {
                    unsafe {
                        raw.free_memory(memory, None);
                        raw.destroy_buffer(buffer, None);
                    }
                    return None;
                }
            };
            unsafe {
                std::ptr::write_bytes(mapped, 0, 16);
            }
            Some(Self {
                dev,
                buffer,
                memory,
                mapped,
                slot_seq: [0; 2],
                slot_pending: [false; 2],
                next_slot: 0,
            })
        }

        /// Harvests any completed async scene-cut flags without blocking.
        fn harvest(&mut self, completed_seq: u64) {
            for slot in 0..2 {
                if self.slot_pending[slot] && completed_seq >= self.slot_seq[slot] {
                    self.slot_pending[slot] = false;
                    // SAFETY: `slot` completed on GPU (`completed_seq >= slot_seq[slot]`).
                    let cut_flag = unsafe { *self.mapped.add(slot * 4) };
                    if cut_flag != 0 {
                        MVFG_SCENE_CUTS.fetch_add(1, Relaxed);
                    }
                }
            }
        }

        /// Records a 16-byte async copy from `cut_tex` (`TRANSFER_SRC_OPTIMAL`) into the next slot.
        fn record_copy(&mut self, cmd: vk::CommandBuffer, cut_image: vk::Image) -> usize {
            let slot = self.next_slot;
            self.next_slot ^= 1;
            let region = [vk::BufferImageCopy::default()
                .buffer_offset((slot * 16) as u64)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(0)
                        .base_array_layer(0)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: 4,
                    height: 1,
                    depth: 1,
                })];
            unsafe {
                self.dev.device.cmd_copy_image_to_buffer(
                    cmd,
                    cut_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.buffer,
                    &region,
                );
            }
            slot
        }

        fn mark_submitted(&mut self, slot: usize, seq: u64) {
            self.slot_seq[slot] = seq;
            self.slot_pending[slot] = true;
        }
    }

    impl Drop for CutReadbackRing {
        fn drop(&mut self) {
            let raw = &self.dev.device;
            unsafe {
                raw.unmap_memory(self.memory);
                raw.destroy_buffer(self.buffer, None);
                raw.free_memory(self.memory, None);
            }
        }
    }

    /// Resolution-dependent VRAM images owned by [`MvfgEngine`].
    struct MvfgResources {
        width: u32,
        height: u32,
        scene_format: vk::Format,
        hdr: bool,
        pyr_sizes: [[u32; 2]; MVFG_PYR_LEVELS],
        budget: MvfgVramBudget,

        prev_scene: VulkanTexture,
        prev_scene_layout: vk::ImageLayout,
        out_scene: VulkanTexture,
        out_scene_layout: vk::ImageLayout,

        prev_luma: [VulkanTexture; MVFG_PYR_LEVELS],
        prev_luma_layouts: [vk::ImageLayout; MVFG_PYR_LEVELS],
        curr_luma: [VulkanTexture; MVFG_PYR_LEVELS],
        curr_luma_layouts: [vk::ImageLayout; MVFG_PYR_LEVELS],

        flow_bwd: VulkanTexture,
        flow_bwd_layout: vk::ImageLayout,
        flow_fwd: VulkanTexture,
        flow_fwd_layout: vk::ImageLayout,

        scatter_keys: VulkanTexture,
        scatter_keys_layout: vk::ImageLayout,
        warp_pyr: [VulkanTexture; MVFG_PYR_LEVELS],
        warp_pyr_layouts: [vk::ImageLayout; MVFG_PYR_LEVELS],

        cut_tex: VulkanTexture,
        cut_tex_layout: vk::ImageLayout,
        dummy_ofa: VulkanTexture,
        dummy_ofa_initialized: bool,

        history_valid: bool,
        pair_prepared: bool,
    }

    impl MvfgResources {
        fn new(dev: Arc<VulkanDevice>, width: u32, height: u32, hdr: bool) -> Result<Self> {
            let w = width.max(16);
            let h = height.max(16);
            let scene_format = if hdr {
                vk::Format::R16G16B16A16_SFLOAT
            } else {
                vk::Format::R8G8B8A8_UNORM
            };
            let pyr_sizes = compute_pyramid_sizes(w, h);
            let budget = MvfgVramBudget::for_resolution(w, h, hdr);

            let make_tex = |tw: u32, th: u32, fmt: vk::Format, usage: vk::ImageUsageFlags, name: &str| -> Result<VulkanTexture> {
                let desc = TextureDesc::tex_2d(tw, th, fmt, usage);
                VulkanTexture::new(dev.clone(), &desc)
                    .with_context(|| format!("allocate MVFG {name} ({tw}x{th} {fmt:?})"))
            };

            let prev_scene = make_tex(
                w,
                h,
                scene_format,
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
                "prev_scene",
            )?;
            let out_scene = make_tex(
                w,
                h,
                scene_format,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
                "out_scene",
            )?;

            let mut prev_luma_v = Vec::with_capacity(MVFG_PYR_LEVELS);
            let mut curr_luma_v = Vec::with_capacity(MVFG_PYR_LEVELS);
            let mut warp_pyr_v = Vec::with_capacity(MVFG_PYR_LEVELS);
            for (l, &[pw, ph]) in pyr_sizes.iter().enumerate() {
                prev_luma_v.push(make_tex(
                    pw,
                    ph,
                    vk::Format::R8G8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
                    &format!("prev_luma[{l}]"),
                )?);
                curr_luma_v.push(make_tex(
                    pw,
                    ph,
                    vk::Format::R8G8_UNORM,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
                    &format!("curr_luma[{l}]"),
                )?);
                warp_pyr_v.push(make_tex(
                    pw,
                    ph,
                    vk::Format::R16G16B16A16_SFLOAT,
                    vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
                    &format!("warp_pyr[{l}]"),
                )?);
            }
            let prev_luma: [VulkanTexture; MVFG_PYR_LEVELS] = prev_luma_v
                .try_into()
                .map_err(|_| anyhow::anyhow!("prev_luma len mismatch"))?;
            let curr_luma: [VulkanTexture; MVFG_PYR_LEVELS] = curr_luma_v
                .try_into()
                .map_err(|_| anyhow::anyhow!("curr_luma len mismatch"))?;
            let warp_pyr: [VulkanTexture; MVFG_PYR_LEVELS] = warp_pyr_v
                .try_into()
                .map_err(|_| anyhow::anyhow!("warp_pyr len mismatch"))?;

            let [fw, fh] = pyr_sizes[0];
            let flow_bwd = make_tex(
                fw,
                fh,
                vk::Format::R16G16B16A16_SFLOAT,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
                "flow_bwd",
            )?;
            let flow_fwd = make_tex(
                fw,
                fh,
                vk::Format::R16G16B16A16_SFLOAT,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE,
                "flow_fwd",
            )?;
            let scatter_keys = make_tex(
                fw,
                fh,
                vk::Format::R32_UINT,
                vk::ImageUsageFlags::STORAGE,
                "scatter_keys",
            )?;
            let cut_tex = make_tex(
                4,
                1,
                vk::Format::R32_UINT,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
                "cut_tex",
            )?;
            let dummy_ofa = make_tex(
                1,
                1,
                vk::Format::R16G16B16A16_SFLOAT,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                "dummy_ofa",
            )?;

            tracing::info!(
                width = w,
                height = h,
                hdr,
                flow_grid = ?pyr_sizes[0],
                intermediate_mib = format_args!("{:.2}", budget.intermediate_mib()),
                total_mib = format_args!("{:.2}", budget.total_mib()),
                "[victory-vulkan] MVFG resources allocated"
            );

            Ok(Self {
                width: w,
                height: h,
                scene_format,
                hdr,
                pyr_sizes,
                budget,
                prev_scene,
                prev_scene_layout: vk::ImageLayout::UNDEFINED,
                out_scene,
                out_scene_layout: vk::ImageLayout::UNDEFINED,
                prev_luma,
                prev_luma_layouts: [vk::ImageLayout::UNDEFINED; MVFG_PYR_LEVELS],
                curr_luma,
                curr_luma_layouts: [vk::ImageLayout::UNDEFINED; MVFG_PYR_LEVELS],
                flow_bwd,
                flow_bwd_layout: vk::ImageLayout::UNDEFINED,
                flow_fwd,
                flow_fwd_layout: vk::ImageLayout::UNDEFINED,
                scatter_keys,
                scatter_keys_layout: vk::ImageLayout::UNDEFINED,
                warp_pyr,
                warp_pyr_layouts: [vk::ImageLayout::UNDEFINED; MVFG_PYR_LEVELS],
                cut_tex,
                cut_tex_layout: vk::ImageLayout::UNDEFINED,
                dummy_ofa,
                dummy_ofa_initialized: false,
                history_valid: false,
                pair_prepared: false,
            })
        }
    }

    /// Native Vulkan 1.3 MVFG Compute Engine.
    ///
    /// Manages all 6 compute pipelines, descriptor rings, resolution-dependent
    /// pyramid/flow/history textures, optional `VK_NV_optical_flow` input config,
    /// sub-frame pacer, and async scene-cut telemetry readback.
    pub struct MvfgEngine {
        device: Arc<VulkanDevice>,
        sampler: vk::Sampler,
        desc_pool: vk::DescriptorPool,

        dsl_luma: vk::DescriptorSetLayout,
        dsl_cut: vk::DescriptorSetLayout,
        dsl_flow: vk::DescriptorSetLayout,
        dsl_scatter: vk::DescriptorSetLayout,
        dsl_pyr: vk::DescriptorSetLayout,
        dsl_resolve: vk::DescriptorSetLayout,

        ring_luma: DescriptorRing,
        ring_cut: DescriptorRing,
        ring_flow: DescriptorRing,
        ring_scatter: DescriptorRing,
        ring_pyr: DescriptorRing,
        ring_resolve: DescriptorRing,

        pl_luma: vk::PipelineLayout,
        pl_cut: vk::PipelineLayout,
        pl_flow: vk::PipelineLayout,
        pl_scatter: vk::PipelineLayout,
        pl_pyr: vk::PipelineLayout,
        pl_resolve: vk::PipelineLayout,

        pipe_luma: vk::Pipeline,
        pipe_cut: vk::Pipeline,
        pipe_flow: vk::Pipeline,
        pipe_scatter: vk::Pipeline,
        pipe_pyr: vk::Pipeline,
        pipe_resolve: vk::Pipeline,

        res: Option<MvfgResources>,
        retired: VecDeque<MvfgResources>,
        cut_readback: Option<CutReadbackRing>,
        pending_cut_slot: Option<usize>,
        last_pace_delay: Duration,
        ofa_config: OfaFlowConfig,
        pacer: MvfgPacer,
    }

    // SAFETY: All Vulkan handles are synchronized behind `BridgeState::mvfg` Mutex.
    unsafe impl Send for MvfgEngine {}

    impl MvfgEngine {
        /// Creates all 6 MVFG Vulkan 1.3 compute pipelines and descriptor rings.
        pub fn new(device: Arc<VulkanDevice>) -> Result<Self> {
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
                .context("vkCreateSampler for MvfgEngine")?;

            let make_dsl = |bindings: &[vk::DescriptorSetLayoutBinding], label: &str| -> Result<vk::DescriptorSetLayout> {
                let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
                unsafe { raw.create_descriptor_set_layout(&info, None) }
                    .with_context(|| format!("vkCreateDescriptorSetLayout({label})"))
            };
            let b = |binding: u32, ty: vk::DescriptorType| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(ty)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            };

            let dsl_luma = make_dsl(
                &[
                    b(0, vk::DescriptorType::SAMPLER),
                    b(1, vk::DescriptorType::SAMPLED_IMAGE),
                    b(2, vk::DescriptorType::STORAGE_IMAGE),
                ],
                "mvfg_luma_down",
            )?;
            let dsl_cut = make_dsl(
                &[
                    b(0, vk::DescriptorType::SAMPLED_IMAGE),
                    b(1, vk::DescriptorType::SAMPLED_IMAGE),
                    b(2, vk::DescriptorType::STORAGE_IMAGE),
                ],
                "mvfg_scene_cut",
            )?;
            let dsl_flow = make_dsl(
                &[
                    b(0, vk::DescriptorType::SAMPLER),
                    b(1, vk::DescriptorType::SAMPLED_IMAGE),
                    b(2, vk::DescriptorType::SAMPLED_IMAGE),
                    b(3, vk::DescriptorType::SAMPLED_IMAGE),
                    b(4, vk::DescriptorType::SAMPLED_IMAGE),
                    b(5, vk::DescriptorType::STORAGE_IMAGE),
                ],
                "mvfg_flow_est",
            )?;
            let dsl_scatter = make_dsl(
                &[
                    b(0, vk::DescriptorType::SAMPLED_IMAGE),
                    b(1, vk::DescriptorType::SAMPLED_IMAGE),
                    b(2, vk::DescriptorType::STORAGE_IMAGE),
                    b(3, vk::DescriptorType::STORAGE_IMAGE),
                ],
                "mvfg_scatter",
            )?;
            let dsl_pyr = make_dsl(
                &[
                    b(0, vk::DescriptorType::STORAGE_IMAGE),
                    b(1, vk::DescriptorType::STORAGE_IMAGE),
                ],
                "mvfg_pyramid_fill",
            )?;
            let dsl_resolve = make_dsl(
                &[
                    b(0, vk::DescriptorType::SAMPLER),
                    b(1, vk::DescriptorType::SAMPLED_IMAGE),
                    b(2, vk::DescriptorType::SAMPLED_IMAGE),
                    b(3, vk::DescriptorType::SAMPLED_IMAGE),
                    b(4, vk::DescriptorType::SAMPLED_IMAGE),
                    b(5, vk::DescriptorType::SAMPLED_IMAGE),
                    b(6, vk::DescriptorType::STORAGE_IMAGE),
                    b(7, vk::DescriptorType::STORAGE_IMAGE),
                    b(8, vk::DescriptorType::STORAGE_IMAGE),
                ],
                "mvfg_resolve",
            )?;

            let total_sets = (RING_SETS_LUMA
                + RING_SETS_CUT
                + RING_SETS_FLOW
                + RING_SETS_SCATTER
                + RING_SETS_PYR
                + RING_SETS_RESOLVE) as u32;
            let pool_sizes = [
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLER,
                    descriptor_count: (RING_SETS_LUMA + RING_SETS_FLOW + RING_SETS_RESOLVE) as u32,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::SAMPLED_IMAGE,
                    descriptor_count: (RING_SETS_LUMA
                        + RING_SETS_CUT * 2
                        + RING_SETS_FLOW * 4
                        + RING_SETS_SCATTER * 2
                        + RING_SETS_RESOLVE * 5) as u32,
                },
                vk::DescriptorPoolSize {
                    ty: vk::DescriptorType::STORAGE_IMAGE,
                    descriptor_count: (RING_SETS_LUMA
                        + RING_SETS_CUT
                        + RING_SETS_FLOW
                        + RING_SETS_SCATTER * 2
                        + RING_SETS_PYR * 2
                        + RING_SETS_RESOLVE * 3) as u32,
                },
            ];
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(total_sets)
                .pool_sizes(&pool_sizes);
            let desc_pool = unsafe { raw.create_descriptor_pool(&pool_info, None) }
                .context("vkCreateDescriptorPool for MvfgEngine")?;

            let alloc_ring = |dsl: vk::DescriptorSetLayout, count: usize, label: &str| -> Result<DescriptorRing> {
                let layouts = vec![dsl; count];
                let info = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(desc_pool)
                    .set_layouts(&layouts);
                let sets = unsafe { raw.allocate_descriptor_sets(&info) }
                    .with_context(|| format!("vkAllocateDescriptorSets({label})"))?;
                Ok(DescriptorRing { sets, cursor: 0 })
            };

            let ring_luma = alloc_ring(dsl_luma, RING_SETS_LUMA, "luma")?;
            let ring_cut = alloc_ring(dsl_cut, RING_SETS_CUT, "cut")?;
            let ring_flow = alloc_ring(dsl_flow, RING_SETS_FLOW, "flow")?;
            let ring_scatter = alloc_ring(dsl_scatter, RING_SETS_SCATTER, "scatter")?;
            let ring_pyr = alloc_ring(dsl_pyr, RING_SETS_PYR, "pyr")?;
            let ring_resolve = alloc_ring(dsl_resolve, RING_SETS_RESOLVE, "resolve")?;

            let make_pl = |dsl: vk::DescriptorSetLayout, pc_size: usize, label: &str| -> Result<vk::PipelineLayout> {
                let pc = [vk::PushConstantRange {
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                    offset: 0,
                    size: pc_size as u32,
                }];
                let set_layouts = [dsl];
                unsafe {
                    raw.create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default()
                            .set_layouts(&set_layouts)
                            .push_constant_ranges(&pc),
                        None,
                    )
                }
                .with_context(|| format!("vkCreatePipelineLayout({label})"))
            };

            let pl_luma = make_pl(dsl_luma, std::mem::size_of::<LumaDownParams>(), "mvfg_luma_down")?;
            let pl_cut = make_pl(dsl_cut, std::mem::size_of::<SceneCutParams>(), "mvfg_scene_cut")?;
            let pl_flow = make_pl(dsl_flow, std::mem::size_of::<FlowEstParams>(), "mvfg_flow_est")?;
            let pl_scatter = make_pl(dsl_scatter, std::mem::size_of::<ScatterParams>(), "mvfg_scatter")?;
            let pl_pyr = make_pl(dsl_pyr, std::mem::size_of::<PyrFillParams>(), "mvfg_pyramid_fill")?;
            let pl_resolve = make_pl(dsl_resolve, std::mem::size_of::<ResolveParams>(), "mvfg_resolve")?;

            let pipe_luma = create_compute_pipeline(&device, pl_luma, MVFG_LUMA_DOWN_SPV, "mvfg_luma_down")?;
            let pipe_cut = create_compute_pipeline(&device, pl_cut, MVFG_SCENE_CUT_SPV, "mvfg_scene_cut")?;
            let pipe_flow = create_compute_pipeline(&device, pl_flow, MVFG_FLOW_EST_SPV, "mvfg_flow_est")?;
            let pipe_scatter = create_compute_pipeline(&device, pl_scatter, MVFG_SCATTER_SPV, "mvfg_scatter")?;
            let pipe_pyr = create_compute_pipeline(&device, pl_pyr, MVFG_PYRAMID_FILL_SPV, "mvfg_pyramid_fill")?;
            let pipe_resolve = create_compute_pipeline(&device, pl_resolve, MVFG_RESOLVE_SPV, "mvfg_resolve")?;

            let cut_readback = CutReadbackRing::new(device.clone());

            tracing::info!("[victory-vulkan] MvfgEngine initialized (6 native Vulkan 1.3 compute pipelines)");

            Ok(Self {
                device,
                sampler,
                desc_pool,
                dsl_luma,
                dsl_cut,
                dsl_flow,
                dsl_scatter,
                dsl_pyr,
                dsl_resolve,
                ring_luma,
                ring_cut,
                ring_flow,
                ring_scatter,
                ring_pyr,
                ring_resolve,
                pl_luma,
                pl_cut,
                pl_flow,
                pl_scatter,
                pl_pyr,
                pl_resolve,
                pipe_luma,
                pipe_cut,
                pipe_flow,
                pipe_scatter,
                pipe_pyr,
                pipe_resolve,
                res: None,
                retired: VecDeque::new(),
                cut_readback,
                pending_cut_slot: None,
                last_pace_delay: Duration::ZERO,
                ofa_config: OfaFlowConfig::default(),
                pacer: MvfgPacer::new(),
            })
        }

        /// Configures scale/blend parameters for optional external `VK_NV_optical_flow` inputs.
        pub fn set_ofa_config(&mut self, cfg: OfaFlowConfig) {
            self.ofa_config = cfg;
        }

        /// Current VRAM budget of live resolution-dependent resources (if allocated).
        pub fn vram_budget(&self) -> Option<MvfgVramBudget> {
            self.res.as_ref().map(|r| r.budget)
        }

        fn ensure_resources(&mut self, width: u32, height: u32, hdr: bool) -> Result<&mut MvfgResources> {
            let need_new = self.res.as_ref().is_none_or(|r| {
                r.width != width || r.height != height || r.hdr != hdr
            });
            if need_new {
                if let Some(old) = self.res.take() {
                    self.retired.push_back(old);
                    while self.retired.len() > RETIRE_RING_LEN {
                        let _ = self.retired.pop_front();
                    }
                }
                self.res = Some(MvfgResources::new(self.device.clone(), width, height, hdr)?);
            }
            Ok(self.res.as_mut().expect("just allocated"))
        }

        fn build_luma_pyramid(
            &mut self,
            cmd: vk::CommandBuffer,
            scene_view: vk::ImageView,
            scene_size: [u32; 2],
            hdr: bool,
            use_prev: bool,
        ) {
            let raw = &self.device.device;
            let res = self.res.as_mut().expect("resources initialized");
            let pyr_sizes = res.pyr_sizes;
            let flags = u32::from(hdr);

            for l in 0..MVFG_PYR_LEVELS {
                let (dst_img, dst_view, dst_old_layout) = if use_prev {
                    (res.prev_luma[l].image, res.prev_luma[l].view, res.prev_luma_layouts[l])
                } else {
                    (res.curr_luma[l].image, res.curr_luma[l].view, res.curr_luma_layouts[l])
                };

                cmd_image_barrier(
                    &self.device,
                    cmd,
                    dst_img,
                    dst_old_layout,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                );

                let (src_view, src_sz) = if l == 0 {
                    (scene_view, scene_size)
                } else if use_prev {
                    (res.prev_luma[l - 1].view, pyr_sizes[l - 1])
                } else {
                    (res.curr_luma[l - 1].view, pyr_sizes[l - 1])
                };

                let set = self.ring_luma.next();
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
                let pc = LumaDownParams {
                    src_size: src_sz,
                    dst_size: pyr_sizes[l],
                    mode: u32::from(l > 0),
                    flags,
                    _pad: [0; 2],
                };
                unsafe {
                    raw.update_descriptor_sets(&writes, &[]);
                    raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_luma);
                    raw.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pl_luma, 0, &[set], &[]);
                    raw.cmd_push_constants(cmd, self.pl_luma, vk::ShaderStageFlags::COMPUTE, 0, pod_bytes(&pc));
                    raw.cmd_dispatch(
                        cmd,
                        pyr_sizes[l][0].div_ceil(MVFG_GROUP_SIZE),
                        pyr_sizes[l][1].div_ceil(MVFG_GROUP_SIZE),
                        1,
                    );
                }

                cmd_image_barrier(
                    &self.device,
                    cmd,
                    dst_img,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                );
                if use_prev {
                    res.prev_luma_layouts[l] = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                } else {
                    res.curr_luma_layouts[l] = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                }
            }
        }

        /// Runs coarse-to-fine optical flow estimation (`B -> A` or `A -> B`),
        /// optionally blending external `ofa_flow_image` (`VK_NV_optical_flow`) at Level 0.
        fn estimate_flow_direction(
            &mut self,
            cmd: vk::CommandBuffer,
            ofa_flow_image: Option<vk::ImageView>,
            is_forward: bool,
        ) {
            let raw = &self.device.device;
            let res = self.res.as_mut().expect("resources initialized");
            let pyr_sizes = res.pyr_sizes;

            if !res.dummy_ofa_initialized {
                cmd_image_barrier(
                    &self.device,
                    cmd,
                    res.dummy_ofa.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
                let clear_val = vk::ClearColorValue { float32: [0.0; 4] };
                unsafe {
                    raw.cmd_clear_color_image(
                        cmd,
                        res.dummy_ofa.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &clear_val,
                        &[color_subresource()],
                    );
                }
                cmd_image_barrier(
                    &self.device,
                    cmd,
                    res.dummy_ofa.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                );
                res.dummy_ofa_initialized = true;
            }

            let dummy_view = res.dummy_ofa.view;

            // Coarse-to-fine: levels 4..=1 write into `warp_pyr[l]` scratch; level 0 writes
            // directly into `flow_bwd` (or `flow_fwd`).
            for l in (0..MVFG_PYR_LEVELS).rev() {
                let (dst_img, dst_view, dst_old_layout) = if l == 0 {
                    if is_forward {
                        (res.flow_fwd.image, res.flow_fwd.view, res.flow_fwd_layout)
                    } else {
                        (res.flow_bwd.image, res.flow_bwd.view, res.flow_bwd_layout)
                    }
                } else {
                    (res.warp_pyr[l].image, res.warp_pyr[l].view, res.warp_pyr_layouts[l])
                };

                cmd_image_barrier(
                    &self.device,
                    cmd,
                    dst_img,
                    dst_old_layout,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                );

                let (ref_view, tgt_view) = if is_forward {
                    (res.prev_luma[l].view, res.curr_luma[l].view)
                } else {
                    (res.curr_luma[l].view, res.prev_luma[l].view)
                };
                let has_coarse = l + 1 < MVFG_PYR_LEVELS;
                let (coarse_view, coarse_sz) = if has_coarse {
                    (res.warp_pyr[l + 1].view, pyr_sizes[l + 1])
                } else {
                    (dummy_view, [1, 1])
                };

                let use_ofa = l == 0 && ofa_flow_image.is_some();
                let ofa_view = if use_ofa {
                    ofa_flow_image.unwrap_or(dummy_view)
                } else {
                    dummy_view
                };

                let mut flags = 0u32;
                if has_coarse {
                    flags |= FLOW_FLAG_HAS_COARSE;
                }
                if use_ofa {
                    flags |= FLOW_FLAG_HAS_OFA;
                }
                if is_forward {
                    flags |= FLOW_FLAG_IS_FORWARD;
                }
                if self.ofa_config.invert_sign {
                    flags |= FLOW_FLAG_OFA_INVERT;
                }

                let set = self.ring_flow.next();
                let samp_info = [vk::DescriptorImageInfo {
                    sampler: self.sampler,
                    image_view: vk::ImageView::null(),
                    image_layout: vk::ImageLayout::UNDEFINED,
                }];
                let img_ro = |view: vk::ImageView| {
                    [vk::DescriptorImageInfo {
                        sampler: vk::Sampler::null(),
                        image_view: view,
                        image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    }]
                };
                let ref_info = img_ro(ref_view);
                let tgt_info = img_ro(tgt_view);
                let coarse_info = img_ro(coarse_view);
                let ofa_info = img_ro(ofa_view);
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
                        .image_info(&ref_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&tgt_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&coarse_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(4)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&ofa_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(5)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&dst_info),
                ];

                // Clamp max motion to half the level's width (min 16 px at coarse levels).
                let max_flow = ((pyr_sizes[l][0] as f32) * 0.5).max(16.0);
                let pc = FlowEstParams {
                    level_size: pyr_sizes[l],
                    coarse_size: coarse_sz,
                    ofa_scale: self.ofa_config.scale,
                    ofa_blend: if use_ofa { self.ofa_config.blend } else { 0.0 },
                    flags,
                    max_flow,
                    _pad: [0; 3],
                };
                unsafe {
                    raw.update_descriptor_sets(&writes, &[]);
                    raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_flow);
                    raw.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pl_flow, 0, &[set], &[]);
                    raw.cmd_push_constants(cmd, self.pl_flow, vk::ShaderStageFlags::COMPUTE, 0, pod_bytes(&pc));
                    raw.cmd_dispatch(
                        cmd,
                        pyr_sizes[l][0].div_ceil(MVFG_GROUP_SIZE),
                        pyr_sizes[l][1].div_ceil(MVFG_GROUP_SIZE),
                        1,
                    );
                }

                cmd_image_barrier(
                    &self.device,
                    cmd,
                    dst_img,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                );
                if l == 0 {
                    if is_forward {
                        res.flow_fwd_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                    } else {
                        res.flow_bwd_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                    }
                } else {
                    res.warp_pyr_layouts[l] = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                }
            }
        }

        /// Runs the GPU scene-cut detector on the coarsest luma pyramid level.
        /// Optionally copies the 16-byte result to the async readback ring and returns its slot.
        fn record_scene_cut(
            &mut self,
            cmd: vk::CommandBuffer,
            force_cut: bool,
            record_telemetry_copy: bool,
        ) -> Option<usize> {
            let raw = &self.device.device;
            let res = self.res.as_mut().expect("resources initialized");
            let last = MVFG_PYR_LEVELS - 1;
            let coarse_size = res.pyr_sizes[last];

            cmd_image_barrier(
                &self.device,
                cmd,
                res.cut_tex.image,
                res.cut_tex_layout,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::TRANSFER_READ,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
            );

            let set = self.ring_cut.next();
            let prev_info = [vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: res.prev_luma[last].view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            let curr_info = [vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: res.curr_luma[last].view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }];
            let dst_info = [vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: res.cut_tex.view,
                image_layout: vk::ImageLayout::GENERAL,
            }];
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&prev_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&curr_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&dst_info),
            ];
            let pc = SceneCutParams {
                coarse_size,
                cut_thresh: cut_threshold(),
                flags: u32::from(force_cut),
                _pad: [0; 4],
            };
            unsafe {
                raw.update_descriptor_sets(&writes, &[]);
                raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_cut);
                raw.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pl_cut, 0, &[set], &[]);
                raw.cmd_push_constants(cmd, self.pl_cut, vk::ShaderStageFlags::COMPUTE, 0, pod_bytes(&pc));
                raw.cmd_dispatch(cmd, 1, 1, 1);
            }

            if record_telemetry_copy && let Some(rb) = self.cut_readback.as_mut() {
                cmd_image_barrier(
                    &self.device,
                    cmd,
                    res.cut_tex.image,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                );
                let slot = rb.record_copy(cmd, res.cut_tex.image);
                cmd_image_barrier(
                    &self.device,
                    cmd,
                    res.cut_tex.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                );
                res.cut_tex_layout = vk::ImageLayout::GENERAL;
                return Some(slot);
            }

            cmd_image_barrier(
                &self.device,
                cmd,
                res.cut_tex.image,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
            res.cut_tex_layout = vk::ImageLayout::GENERAL;
            None
        }

        /// Records scatter + pyramid hole-fill + resolve for one timestamp `alpha` in `(0, 1)`.
        /// Assumes `prev_luma`, `curr_luma`, `cut_tex`, `flow_bwd`, and `flow_fwd` are ready.
        fn record_warp_and_resolve(
            &mut self,
            cmd: vk::CommandBuffer,
            prev_scene_view: vk::ImageView,
            curr_scene_view: vk::ImageView,
            out_scene_image: vk::Image,
            out_scene_view: vk::ImageView,
            out_old_layout: vk::ImageLayout,
            alpha: f32,
            force_show_b: bool,
        ) {
            let raw = &self.device.device;
            let res = self.res.as_mut().expect("resources initialized");
            let pyr_sizes = res.pyr_sizes;
            let fsz = pyr_sizes[0];
            let osz = [res.width, res.height];
            let mut flags = debug_flags();
            if res.hdr {
                flags |= MVFG_FLAG_HDR;
            }
            if force_show_b {
                flags |= MVFG_FLAG_SHOW_B;
            }

            if !force_show_b {
                // Transition `scatter_keys` and all `warp_pyr[0..5]` to GENERAL.
                cmd_image_barrier(
                    &self.device,
                    cmd,
                    res.scatter_keys.image,
                    res.scatter_keys_layout,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                );
                res.scatter_keys_layout = vk::ImageLayout::GENERAL;

                for l in 0..MVFG_PYR_LEVELS {
                    cmd_image_barrier(
                        &self.device,
                        cmd,
                        res.warp_pyr[l].image,
                        res.warp_pyr_layouts[l],
                        vk::ImageLayout::GENERAL,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                    );
                    res.warp_pyr_layouts[l] = vk::ImageLayout::GENERAL;
                }

                // Scatter passes: 0 = CLEAR, 1 = KEYS (atomicMax), 2 = SCATTER (write winners).
                let set_scatter = self.ring_scatter.next();
                let fb_info = [vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: res.flow_bwd.view,
                    image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                }];
                let lc_info = [vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: res.curr_luma[0].view,
                    image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                }];
                let keys_info = [vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: res.scatter_keys.view,
                    image_layout: vk::ImageLayout::GENERAL,
                }];
                let w0_info = [vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: res.warp_pyr[0].view,
                    image_layout: vk::ImageLayout::GENERAL,
                }];
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(set_scatter)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&fb_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set_scatter)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&lc_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set_scatter)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&keys_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set_scatter)
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&w0_info),
                ];
                unsafe {
                    raw.update_descriptor_sets(&writes, &[]);
                    raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_scatter);
                    raw.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pl_scatter,
                        0,
                        &[set_scatter],
                        &[],
                    );
                }

                let gx = fsz[0].div_ceil(MVFG_GROUP_SIZE);
                let gy = fsz[1].div_ceil(MVFG_GROUP_SIZE);
                for pass_mode in 0..3u32 {
                    let pc = ScatterParams {
                        flow_size: fsz,
                        alpha,
                        pass_mode,
                        flags,
                        _pad: [0; 3],
                    };
                    unsafe {
                        raw.cmd_push_constants(
                            cmd,
                            self.pl_scatter,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            pod_bytes(&pc),
                        );
                        raw.cmd_dispatch(cmd, gx, gy, 1);
                    }
                    let mem_bar = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
                    let dep = vk::DependencyInfo::default().memory_barriers(&mem_bar);
                    unsafe { raw.cmd_pipeline_barrier2(cmd, &dep) };
                }

                // Pyramid fill DOWN (0 -> 4) then UP (4 -> 0).
                unsafe {
                    raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_pyr);
                }
                for l in 0..(MVFG_PYR_LEVELS - 1) {
                    let set = self.ring_pyr.next();
                    let fine_info = [vk::DescriptorImageInfo {
                        sampler: vk::Sampler::null(),
                        image_view: res.warp_pyr[l].view,
                        image_layout: vk::ImageLayout::GENERAL,
                    }];
                    let coarse_info = [vk::DescriptorImageInfo {
                        sampler: vk::Sampler::null(),
                        image_view: res.warp_pyr[l + 1].view,
                        image_layout: vk::ImageLayout::GENERAL,
                    }];
                    let w = [
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(&fine_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(&coarse_info),
                    ];
                    let pc = PyrFillParams {
                        fine_size: pyr_sizes[l],
                        coarse_size: pyr_sizes[l + 1],
                        pass_mode: 0,
                        _pad: [0; 3],
                    };
                    unsafe {
                        raw.update_descriptor_sets(&w, &[]);
                        raw.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pl_pyr, 0, &[set], &[]);
                        raw.cmd_push_constants(cmd, self.pl_pyr, vk::ShaderStageFlags::COMPUTE, 0, pod_bytes(&pc));
                        raw.cmd_dispatch(
                            cmd,
                            pyr_sizes[l + 1][0].div_ceil(MVFG_GROUP_SIZE),
                            pyr_sizes[l + 1][1].div_ceil(MVFG_GROUP_SIZE),
                            1,
                        );
                    }
                    let mem_bar = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
                    let dep = vk::DependencyInfo::default().memory_barriers(&mem_bar);
                    unsafe { raw.cmd_pipeline_barrier2(cmd, &dep) };
                }

                for l in (0..(MVFG_PYR_LEVELS - 1)).rev() {
                    let set = self.ring_pyr.next();
                    let fine_info = [vk::DescriptorImageInfo {
                        sampler: vk::Sampler::null(),
                        image_view: res.warp_pyr[l].view,
                        image_layout: vk::ImageLayout::GENERAL,
                    }];
                    let coarse_info = [vk::DescriptorImageInfo {
                        sampler: vk::Sampler::null(),
                        image_view: res.warp_pyr[l + 1].view,
                        image_layout: vk::ImageLayout::GENERAL,
                    }];
                    let w = [
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(0)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(&fine_info),
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(1)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(&coarse_info),
                    ];
                    let pc = PyrFillParams {
                        fine_size: pyr_sizes[l],
                        coarse_size: pyr_sizes[l + 1],
                        pass_mode: 1,
                        _pad: [0; 3],
                    };
                    unsafe {
                        raw.update_descriptor_sets(&w, &[]);
                        raw.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pl_pyr, 0, &[set], &[]);
                        raw.cmd_push_constants(cmd, self.pl_pyr, vk::ShaderStageFlags::COMPUTE, 0, pod_bytes(&pc));
                        raw.cmd_dispatch(
                            cmd,
                            pyr_sizes[l][0].div_ceil(MVFG_GROUP_SIZE),
                            pyr_sizes[l][1].div_ceil(MVFG_GROUP_SIZE),
                            1,
                        );
                    }
                    let mem_bar = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
                    let dep = vk::DependencyInfo::default().memory_barriers(&mem_bar);
                    unsafe { raw.cmd_pipeline_barrier2(cmd, &dep) };
                }

                // Transition `warp_pyr[0]` to SHADER_READ_ONLY_OPTIMAL for resolve.
                cmd_image_barrier(
                    &self.device,
                    cmd,
                    res.warp_pyr[0].image,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                );
                res.warp_pyr_layouts[0] = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            }

            // Transition `out_scene` to GENERAL for resolve write.
            cmd_image_barrier(
                &self.device,
                cmd,
                out_scene_image,
                out_old_layout,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
            );

            // Resolve pass at full output resolution.
            let set_res = self.ring_resolve.next();
            let samp_info = [vk::DescriptorImageInfo {
                sampler: self.sampler,
                image_view: vk::ImageView::null(),
                image_layout: vk::ImageLayout::UNDEFINED,
            }];
            let ro = |view: vk::ImageView| {
                [vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: view,
                    image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                }]
            };
            let img_gen = |view: vk::ImageView| {
                [vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: view,
                    image_layout: vk::ImageLayout::GENERAL,
                }]
            };
            let fa_info = ro(prev_scene_view);
            let fb_info = ro(curr_scene_view);
            let w0_info = ro(if res.warp_pyr_layouts[0] == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                res.warp_pyr[0].view
            } else {
                res.dummy_ofa.view
            });
            let flow_b_info = ro(if res.flow_bwd_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                res.flow_bwd.view
            } else {
                res.dummy_ofa.view
            });
            let flow_f_info = ro(if res.flow_fwd_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                res.flow_fwd.view
            } else {
                res.dummy_ofa.view
            });
            let keys_info = img_gen(res.scatter_keys.view);
            let cut_info = img_gen(res.cut_tex.view);
            let out_info = img_gen(out_scene_view);
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set_res)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&samp_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set_res)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&fa_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set_res)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&fb_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set_res)
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&w0_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set_res)
                    .dst_binding(4)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&flow_b_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set_res)
                    .dst_binding(5)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&flow_f_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set_res)
                    .dst_binding(6)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&keys_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set_res)
                    .dst_binding(7)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&cut_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(set_res)
                    .dst_binding(8)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&out_info),
            ];
            let pc = ResolveParams {
                osz,
                fsz,
                alpha: alpha.clamp(0.0, 1.0),
                flags,
                _pad: [0; 6],
            };
            unsafe {
                raw.update_descriptor_sets(&writes, &[]);
                raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_resolve);
                raw.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pl_resolve,
                    0,
                    &[set_res],
                    &[],
                );
                raw.cmd_push_constants(
                    cmd,
                    self.pl_resolve,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    pod_bytes(&pc),
                );
                raw.cmd_dispatch(
                    cmd,
                    osz[0].div_ceil(MVFG_GROUP_SIZE),
                    osz[1].div_ceil(MVFG_GROUP_SIZE),
                    1,
                );
            }

            // Transition `out_scene` to SHADER_READ_ONLY_OPTIMAL ready for `PlaneCompositor`.
            cmd_image_barrier(
                &self.device,
                cmd,
                out_scene_image,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
        }

        /// Records a complete MVFG interpolation pass onto `cmd` between `prev_scene`
        /// (`t = 0.0`) and `curr_scene` (`t = 1.0`) at timestamp `alpha` (`0.5` for 2×,
        /// `0.333` / `0.667` for 3×), writing the generated HUD-less 3D frame into
        /// `out_scene` (left in `SHADER_READ_ONLY_OPTIMAL`).
        ///
        /// Both `prev_scene` and `curr_scene` must be in `SHADER_READ_ONLY_OPTIMAL`.
        /// If `ofa_flow_image` is `Some(view)` (in `SHADER_READ_ONLY_OPTIMAL`), external
        /// `VK_NV_optical_flow` hardware flow vectors are photometrically verified and
        /// blended at Level 0.
        pub fn record_interpolate(
            &mut self,
            cmd: vk::CommandBuffer,
            prev_scene: &VulkanTexture,
            curr_scene: &VulkanTexture,
            ofa_flow_image: Option<vk::ImageView>,
            alpha: f32,
            out_scene: &VulkanTexture,
        ) -> Result<()> {
            if prev_scene.kind != TextureKind::Tex2D
                || curr_scene.kind != TextureKind::Tex2D
                || out_scene.kind != TextureKind::Tex2D
            {
                bail!("MVFG requires 2D textures");
            }
            let w = curr_scene.width.max(16);
            let h = curr_scene.height.max(16);
            let hdr = is_linear_hdr_format(curr_scene.format) || is_linear_hdr_format(out_scene.format);
            let _ = self.ensure_resources(w, h, hdr)?;

            self.build_luma_pyramid(cmd, prev_scene.view, [prev_scene.width, prev_scene.height], hdr, true);
            self.build_luma_pyramid(cmd, curr_scene.view, [curr_scene.width, curr_scene.height], hdr, false);
            let _ = self.record_scene_cut(cmd, false, false);
            self.estimate_flow_direction(cmd, ofa_flow_image, false);
            self.estimate_flow_direction(cmd, ofa_flow_image, true);

            if ofa_flow_image.is_some() {
                MVFG_OFA_FRAMES.fetch_add(1, Relaxed);
            }

            self.record_warp_and_resolve(
                cmd,
                prev_scene.view,
                curr_scene.view,
                out_scene.image,
                out_scene.view,
                vk::ImageLayout::UNDEFINED,
                alpha,
                false,
            );
            MVFG_GEN_FRAMES.fetch_add(1, Relaxed);
            Ok(())
        }

        /// Copies `curr_scene` (`SHADER_READ_ONLY_OPTIMAL`) into internal `prev_scene`
        /// history (returning `curr_scene` to `SHADER_READ_ONLY_OPTIMAL`) and swaps
        /// `curr_luma` -> `prev_luma` (or builds `prev_luma` on the first frame).
        fn record_update_history(
            &mut self,
            cmd: vk::CommandBuffer,
            curr_scene: &VulkanTexture,
            curr_luma_already_built: bool,
        ) {
            let raw = &self.device.device;
            let res = self.res.as_mut().expect("resources initialized");
            let w = res.width;
            let h = res.height;
            let hdr = res.hdr;
            let same_format = curr_scene.format == res.scene_format
                && curr_scene.width == w
                && curr_scene.height == h;

            cmd_image_barrier(
                &self.device,
                cmd,
                curr_scene.image,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_READ,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            );
            cmd_image_barrier(
                &self.device,
                cmd,
                res.prev_scene.image,
                res.prev_scene_layout,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );

            if same_format {
                let copy = [vk::ImageCopy::default()
                    .src_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .layer_count(1),
                    )
                    .dst_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .layer_count(1),
                    )
                    .extent(vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    })];
                unsafe {
                    raw.cmd_copy_image(
                        cmd,
                        curr_scene.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        res.prev_scene.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &copy,
                    );
                }
            } else {
                let blit = [vk::ImageBlit::default()
                    .src_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .layer_count(1),
                    )
                    .src_offsets([
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D {
                            x: curr_scene.width as i32,
                            y: curr_scene.height as i32,
                            z: 1,
                        },
                    ])
                    .dst_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .layer_count(1),
                    )
                    .dst_offsets([
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D {
                            x: w as i32,
                            y: h as i32,
                            z: 1,
                        },
                    ])];
                unsafe {
                    raw.cmd_blit_image(
                        cmd,
                        curr_scene.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        res.prev_scene.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &blit,
                        vk::Filter::LINEAR,
                    );
                }
            }

            cmd_image_barrier(
                &self.device,
                cmd,
                curr_scene.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
                vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
            cmd_image_barrier(
                &self.device,
                cmd,
                res.prev_scene.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
            res.prev_scene_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;

            if curr_luma_already_built {
                std::mem::swap(&mut res.prev_luma, &mut res.curr_luma);
                std::mem::swap(&mut res.prev_luma_layouts, &mut res.curr_luma_layouts);
            } else {
                let prev_view = res.prev_scene.view;
                self.build_luma_pyramid(cmd, prev_view, [w, h], hdr, true);
            }

            let res = self.res.as_mut().expect("resources initialized");
            res.history_valid = true;
            res.pair_prepared = false;
        }
    }

    impl Drop for MvfgEngine {
        fn drop(&mut self) {
            self.res = None;
            self.retired.clear();
            self.cut_readback = None;
            let raw = &self.device.device;
            unsafe {
                raw.destroy_pipeline(self.pipe_resolve, None);
                raw.destroy_pipeline(self.pipe_pyr, None);
                raw.destroy_pipeline(self.pipe_scatter, None);
                raw.destroy_pipeline(self.pipe_flow, None);
                raw.destroy_pipeline(self.pipe_cut, None);
                raw.destroy_pipeline(self.pipe_luma, None);

                raw.destroy_pipeline_layout(self.pl_resolve, None);
                raw.destroy_pipeline_layout(self.pl_pyr, None);
                raw.destroy_pipeline_layout(self.pl_scatter, None);
                raw.destroy_pipeline_layout(self.pl_flow, None);
                raw.destroy_pipeline_layout(self.pl_cut, None);
                raw.destroy_pipeline_layout(self.pl_luma, None);

                raw.destroy_descriptor_pool(self.desc_pool, None);

                raw.destroy_descriptor_set_layout(self.dsl_resolve, None);
                raw.destroy_descriptor_set_layout(self.dsl_pyr, None);
                raw.destroy_descriptor_set_layout(self.dsl_scatter, None);
                raw.destroy_descriptor_set_layout(self.dsl_flow, None);
                raw.destroy_descriptor_set_layout(self.dsl_cut, None);
                raw.destroy_descriptor_set_layout(self.dsl_luma, None);

                raw.destroy_sampler(self.sampler, None);
            }
        }
    }

    fn ensure_engine<'a>(
        dev: &Arc<VulkanDevice>,
        guard: &'a mut Option<MvfgEngine>,
    ) -> Option<&'a mut MvfgEngine> {
        if MVFG_GIVEN_UP.load(Relaxed) {
            return None;
        }
        if guard.is_none() {
            match MvfgEngine::new(dev.clone()) {
                Ok(eng) => *guard = Some(eng),
                Err(e) => {
                    MVFG_GIVEN_UP.store(true, Relaxed);
                    tracing::warn!(
                        error = %format!("{e:#}"),
                        "[victory-vulkan] MvfgEngine init failed; native MVFG disabled for this run"
                    );
                    return None;
                }
            }
        }
        guard.as_mut()
    }

    /// Step 1 of the HUD-less present hook:
    /// - When `VICTORY_VK_FRAMEGEN=0`: returns `0` immediately.
    /// - On first frame (or resolution change): seeds `prev_scene` history on `rec`
    ///   and returns `0` so the real frame presents normally.
    /// - On subsequent frames: builds `curr_luma`, runs GPU scene-cut detection +
    ///   bidirectional optical flow (with optional `ofa_flow_image`), generates
    ///   interpolated frame 0 (`alpha = 0.5` for 2×, `1/3` for 3×), and composites
    ///   the crisp live `over_tex` HUD on top into `acq`. Returns the total number
    ///   of generated frames (`1` for 2×, `2` for 3×).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_frame_gen(
        dev: &Arc<VulkanDevice>,
        mvfg_mu: &Mutex<Option<MvfgEngine>>,
        rec: &mut CommandRecorder<'_>,
        comp: &mut PlaneCompositor,
        acq: &AcquiredImage,
        curr_scene: &VulkanTexture,
        base_rect: [f32; 4],
        over_tex: Option<&VulkanTexture>,
        over_rect: [f32; 4],
        sc_sub: vk::ImageSubresourceRange,
        completed_seq: u64,
        ofa_flow_image: Option<vk::ImageView>,
    ) -> usize {
        let mode = active_mode();
        if mode == MvfgMode::Off || MVFG_GIVEN_UP.load(Relaxed) {
            return 0;
        }
        if curr_scene.kind != TextureKind::Tex2D || curr_scene.width < 32 || curr_scene.height < 32 {
            return 0;
        }

        let mut guard = mvfg_mu.lock().unwrap_or_else(|e| e.into_inner());
        let Some(eng) = ensure_engine(dev, &mut guard) else {
            return 0;
        };

        // Harvest any completed async scene-cut telemetry without stalling.
        if let Some(rb) = eng.cut_readback.as_mut() {
            rb.harvest(completed_seq);
        }

        let w = curr_scene.width;
        let h = curr_scene.height;
        let hdr = is_linear_hdr_format(curr_scene.format);
        if let Err(e) = eng.ensure_resources(w, h, hdr) {
            tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan] MVFG resource allocation failed");
            return 0;
        }

        eng.pacer.on_real_frame(Instant::now());
        eng.last_pace_delay = if pacing_enabled() {
            eng.pacer.sub_frame_delay(mode)
        } else {
            Duration::ZERO
        };

        // First frame (or resolution change): seed history from curr_scene and present real frame.
        let has_history = eng.res.as_ref().is_some_and(|r| r.history_valid);
        if !has_history {
            let cmd = rec.raw();
            eng.record_update_history(cmd, curr_scene, false);
            rec.invalidate_external_bindings();
            return 0;
        }

        let alphas = mode.alpha_schedule();
        let alpha0 = alphas[0];

        // Prepare luma pyramid, GPU scene-cut detector, and bidirectional flow ONCE per pair.
        let cut_slot = {
            let cmd = rec.raw();
            eng.build_luma_pyramid(cmd, curr_scene.view, [w, h], hdr, false);
            let slot = eng.record_scene_cut(cmd, false, true);
            eng.estimate_flow_direction(cmd, ofa_flow_image, false);
            eng.estimate_flow_direction(cmd, ofa_flow_image, true);
            slot
        };
        if ofa_flow_image.is_some() {
            MVFG_OFA_FRAMES.fetch_add(1, Relaxed);
        }
        eng.pending_cut_slot = cut_slot;

        let (prev_view, out_img, out_view, out_old_layout) = {
            let r = eng.res.as_mut().expect("resources live");
            r.pair_prepared = true;
            (r.prev_scene.view, r.out_scene.image, r.out_scene.view, r.out_scene_layout)
        };
        {
            let cmd = rec.raw();
            eng.record_warp_and_resolve(
                cmd,
                prev_view,
                curr_scene.view,
                out_img,
                out_view,
                out_old_layout,
                alpha0,
                false,
            );
        }
        if let Some(r) = eng.res.as_mut() {
            r.out_scene_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        }
        rec.invalidate_external_bindings();

        // HUD-less re-composite: crisp live `over_tex` overlaid on interpolated 3D `out_view`.
        comp.compose(
            rec,
            acq.view,
            acq.extent,
            Some(out_view),
            base_rect,
            over_tex.map(|t| t.view),
            over_rect,
        );
        rec.image_barrier(
            acq.image,
            sc_sub,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::PRESENT_SRC_KHR,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
            vk::AccessFlags2::NONE,
        );
        alphas.len()
    }

    /// Step 2 of the HUD-less present hook: presents generated frame 0, records its
    /// timeline sequence for async scene-cut readback, and paces before the next frame.
    pub(crate) fn finish_gen_present(
        mvfg_mu: &Mutex<Option<MvfgEngine>>,
        sc: &mut VulkanSwapchain,
        acq: &AcquiredImage,
        gen_seq: u64,
    ) {
        let pace_delay = {
            let mut guard = mvfg_mu.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(eng) = guard.as_mut() {
                if let Some(slot) = eng.pending_cut_slot.take()
                    && let Some(rb) = eng.cut_readback.as_mut()
                {
                    rb.mark_submitted(slot, gen_seq);
                }
                eng.last_pace_delay
            } else {
                Duration::ZERO
            }
        };
        let _ = sc.present(acq.image_index, acq.render_finished);
        MVFG_GEN_FRAMES.fetch_add(1, Relaxed);
        if pace_delay >= Duration::from_micros(500) {
            std::thread::sleep(pace_delay);
        }
    }

    /// Step 3 of the HUD-less present hook (3× mode only): generates, HUD-less composites,
    /// presents, and paces remaining interpolated frames (`k = 1..gen_count`, e.g. `alpha = 2/3`)
    /// reusing the already-computed bidirectional optical flow.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn present_extra_gen_frames(
        mvfg_mu: &Mutex<Option<MvfgEngine>>,
        sc: &mut VulkanSwapchain,
        comp: &mut PlaneCompositor,
        ring: &mut CommandRing,
        curr_scene: &VulkanTexture,
        base_rect: [f32; 4],
        over_tex: Option<&VulkanTexture>,
        over_rect: [f32; 4],
        sc_sub: vk::ImageSubresourceRange,
        gen_count: usize,
    ) -> bool {
        if gen_count <= 1 {
            return true;
        }
        let alphas = active_mode().alpha_schedule();
        let over_view = over_tex.map(|t| t.view);
        for &alpha in alphas.iter().skip(1) {
            let Ok(acq_k) = sc.acquire_next() else {
                return false;
            };
            let Ok(mut rec_k) = ring.begin() else {
                return false;
            };
            rec_k.image_barrier(
                acq_k.image,
                sc_sub,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
            let (out_view, pace_delay) = {
                let mut guard = mvfg_mu.lock().unwrap_or_else(|e| e.into_inner());
                let Some(eng) = guard.as_mut() else {
                    return false;
                };
                let Some(r) = eng.res.as_ref() else {
                    return false;
                };
                let (prev_view, out_img, out_view, out_old_layout) = (
                    r.prev_scene.view,
                    r.out_scene.image,
                    r.out_scene.view,
                    r.out_scene_layout,
                );
                {
                    let cmd = rec_k.raw();
                    eng.record_warp_and_resolve(
                        cmd,
                        prev_view,
                        curr_scene.view,
                        out_img,
                        out_view,
                        out_old_layout,
                        alpha,
                        false,
                    );
                }
                if let Some(r) = eng.res.as_mut() {
                    r.out_scene_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                }
                (out_view, eng.last_pace_delay)
            };
            rec_k.invalidate_external_bindings();
            comp.compose(
                &mut rec_k,
                acq_k.view,
                acq_k.extent,
                Some(out_view),
                base_rect,
                over_view,
                over_rect,
            );
            rec_k.image_barrier(
                acq_k.image,
                sc_sub,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                vk::AccessFlags2::NONE,
            );
            if rec_k
                .submit_with_semaphores(
                    Some((
                        acq_k.image_available,
                        vk::PipelineStageFlags2::TRANSFER
                            | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    )),
                    Some((acq_k.render_finished, vk::PipelineStageFlags2::ALL_COMMANDS)),
                )
                .is_err()
            {
                return false;
            }
            let _ = sc.present(acq_k.image_index, acq_k.render_finished);
            MVFG_GEN_FRAMES.fetch_add(1, Relaxed);
            if pace_delay >= Duration::from_micros(500) {
                std::thread::sleep(pace_delay);
            }
        }
        true
    }

    /// Step 4 of the HUD-less present hook: transitions the freshly acquired real-frame
    /// swapchain image to `COLOR_ATTACHMENT_OPTIMAL` and updates `prev_scene` / `prev_luma`
    /// history from `curr_scene` before the real frame is composed and presented.
    pub(crate) fn prepare_real_frame(
        mvfg_mu: &Mutex<Option<MvfgEngine>>,
        rec: &mut CommandRecorder<'_>,
        acq: &AcquiredImage,
        curr_scene: &VulkanTexture,
        sc_sub: vk::ImageSubresourceRange,
    ) {
        rec.image_barrier(
            acq.image,
            sc_sub,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );
        let mut guard = mvfg_mu.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(eng) = guard.as_mut()
            && eng.res.is_some()
        {
            let cmd = rec.raw();
            eng.record_update_history(cmd, curr_scene, true);
        }
        rec.invalidate_external_bindings();
    }
}

#[cfg(feature = "vulkan")]
pub use vk_impl::MvfgEngine;
#[cfg(feature = "vulkan")]
pub(crate) use vk_impl::{
    begin_frame_gen, finish_gen_present, prepare_real_frame, present_extra_gen_frames,
};

// ===========================================================================
// Comprehensive Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alpha_schedule_2x_and_3x() {
        assert_eq!(MvfgMode::Off.generated_per_frame(), 0);
        assert_eq!(MvfgMode::Off.multiplier(), 1);
        assert!(MvfgMode::Off.alpha_schedule().is_empty());

        let a2 = MvfgMode::X2.alpha_schedule();
        assert_eq!(MvfgMode::X2.generated_per_frame(), 1);
        assert_eq!(MvfgMode::X2.multiplier(), 2);
        assert_eq!(a2.len(), 1);
        assert!((a2[0] - 0.5).abs() < 1e-6);

        let a3 = MvfgMode::X3.alpha_schedule();
        assert_eq!(MvfgMode::X3.generated_per_frame(), 2);
        assert_eq!(MvfgMode::X3.multiplier(), 3);
        assert_eq!(a3.len(), 2);
        assert!((a3[0] - (1.0 / 3.0)).abs() < 1e-6);
        assert!((a3[1] - (2.0 / 3.0)).abs() < 1e-6);
        assert!(a3[0] > 0.0 && a3[0] < a3[1] && a3[1] < 1.0);
    }

    #[test]
    fn env_parsing_modes_and_aliases() {
        assert_eq!(parse_mvfg_mode(None, None, None), MvfgMode::Off);
        assert_eq!(parse_mvfg_mode(Some("0"), None, None), MvfgMode::Off);
        assert_eq!(parse_mvfg_mode(Some("off"), Some("3"), None), MvfgMode::Off);
        assert_eq!(parse_mvfg_mode(Some("2"), None, None), MvfgMode::X2);
        assert_eq!(parse_mvfg_mode(Some("2x"), None, None), MvfgMode::X2);
        assert_eq!(parse_mvfg_mode(Some("3"), None, None), MvfgMode::X3);
        assert_eq!(parse_mvfg_mode(Some("3x"), None, None), MvfgMode::X3);
        // Alias precedence: VICTORY_VK_FRAMEGEN > VICTORY_FRAMEGEN > LARP_MVFG
        assert_eq!(parse_mvfg_mode(None, Some("2"), Some("3")), MvfgMode::X2);
        assert_eq!(parse_mvfg_mode(None, None, Some("3")), MvfgMode::X3);
        assert_eq!(parse_mvfg_mode(Some("   "), Some("2x"), None), MvfgMode::X2);
    }

    #[test]
    fn cut_threshold_parsing_and_clamping() {
        assert!((parse_cut_threshold(None) - DEFAULT_CUT_THRESH).abs() < 1e-6);
        assert!((parse_cut_threshold(Some("0.25")) - 0.25).abs() < 1e-6);
        assert!((parse_cut_threshold(Some("0.001")) - 0.01).abs() < 1e-6);
        assert!((parse_cut_threshold(Some("5.0")) - 1.0).abs() < 1e-6);
        assert!((parse_cut_threshold(Some("nan")) - DEFAULT_CUT_THRESH).abs() < 1e-6);
        assert!((parse_cut_threshold(Some("invalid")) - DEFAULT_CUT_THRESH).abs() < 1e-6);
    }

    #[test]
    fn pyramid_sizing_1080p_1440p_4k_and_tiny() {
        let p1080 = compute_pyramid_sizes(1920, 1080);
        assert_eq!(
            p1080,
            [[480, 270], [240, 135], [120, 68], [60, 34], [30, 17]]
        );

        let p1440 = compute_pyramid_sizes(2560, 1440);
        assert_eq!(
            p1440,
            [[640, 360], [320, 180], [160, 90], [80, 45], [40, 23]]
        );

        let p4k = compute_pyramid_sizes(3840, 2160);
        assert_eq!(
            p4k,
            [[960, 540], [480, 270], [240, 135], [120, 68], [60, 34]]
        );

        // Edge case: tiny / odd dimensions never collapse to 0.
        let tiny = compute_pyramid_sizes(3, 5);
        for &[w, h] in &tiny {
            assert!(w >= 1 && h >= 1);
        }
    }

    #[test]
    fn scene_cut_detection_smooth_vs_abrupt() {
        // Smooth camera pan: small luma/grad delta -> NOT a cut.
        let prev = vec![[0.40f32, 0.15]; 510];
        let curr_smooth = vec![[0.44f32, 0.17]; 510];
        let (is_cut, metric) = evaluate_scene_cut(&prev, &curr_smooth, DEFAULT_CUT_THRESH, false);
        assert!(!is_cut, "smooth motion should not trigger cut (metric={metric})");
        assert!(metric < DEFAULT_CUT_THRESH);

        // Sudden camera cut (dark indoor -> bright outdoor): triggers cut!
        let curr_cut = vec![[0.85f32, 0.50]; 510];
        let (is_cut, metric) = evaluate_scene_cut(&prev, &curr_cut, DEFAULT_CUT_THRESH, false);
        assert!(is_cut, "abrupt scene change must trigger cut (metric={metric})");
        assert!(metric > DEFAULT_CUT_THRESH);

        // Explicit force_cut always returns true even for identical frames.
        let (forced, _) = evaluate_scene_cut(&prev, &prev, DEFAULT_CUT_THRESH, true);
        assert!(forced);
    }

    #[test]
    fn vram_resource_budget_1080p_compact() {
        let sdr = MvfgVramBudget::for_resolution(1920, 1080, false);
        assert_eq!(sdr.prev_scene_bytes, 1920 * 1080 * 4);
        assert_eq!(sdr.out_scene_bytes, 1920 * 1080 * 4);
        // Intermediate pyramids + flow + scatter keys stay under 5 MiB at 1080p!
        assert!(
            sdr.intermediate_mib() < 5.0,
            "1080p intermediate VRAM {:.2} MiB exceeded 5 MiB",
            sdr.intermediate_mib()
        );
        // Total including prev_scene + out_scene stays compact (~20.27 MiB at 1080p SDR).
        assert!(
            sdr.total_mib() < 22.0,
            "1080p total VRAM {:.2} MiB unexpectedly large",
            sdr.total_mib()
        );

        let hdr = MvfgVramBudget::for_resolution(1920, 1080, true);
        assert_eq!(hdr.prev_scene_bytes, 1920 * 1080 * 8);
        assert_eq!(hdr.intermediate_bytes(), sdr.intermediate_bytes());
    }

    #[test]
    fn pacer_smooths_interval_and_respects_multiplier() {
        let mut pacer = MvfgPacer::new();
        let t0 = Instant::now();
        pacer.on_real_frame(t0);
        // Feed several 33.3 ms (~30 FPS) intervals.
        for i in 1..=20 {
            pacer.on_real_frame(t0 + Duration::from_micros(i * 33_333));
        }
        assert!(pacer.ema_interval_us() > 30_000.0 && pacer.ema_interval_us() < 35_000.0);
        assert_eq!(pacer.sub_frame_delay(MvfgMode::Off), Duration::ZERO);
        let d2 = pacer.sub_frame_delay(MvfgMode::X2);
        let d3 = pacer.sub_frame_delay(MvfgMode::X3);
        assert!(d2 > d3 && d3 > Duration::from_millis(5));
        assert!(d2 <= Duration::from_micros(16_667));
    }

    #[test]
    fn embedded_spirv_headers_valid() {
        let shaders = [
            ("mvfg_luma_down.spv", MVFG_LUMA_DOWN_SPV),
            ("mvfg_scene_cut.spv", MVFG_SCENE_CUT_SPV),
            ("mvfg_flow_est.spv", MVFG_FLOW_EST_SPV),
            ("mvfg_scatter.spv", MVFG_SCATTER_SPV),
            ("mvfg_pyramid_fill.spv", MVFG_PYRAMID_FILL_SPV),
            ("mvfg_resolve.spv", MVFG_RESOLVE_SPV),
        ];
        for (name, bytes) in shaders {
            assert!(bytes.len() >= 20, "{name} too short");
            assert!(bytes.len().is_multiple_of(4), "{name} not 4-byte aligned");
            let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            assert_eq!(magic, 0x0723_0203, "{name} invalid SPIR-V magic");
        }
    }

    #[test]
    fn telemetry_format_matches_spec() {
        let s = format_telemetry(MvfgTelemetry {
            mode: MvfgMode::X2,
            generated_frames: 42,
            scene_cuts: 3,
            ofa_frames: 0,
        });
        assert_eq!(s, "2x,gen=42,cuts=3");

        let off = format_telemetry(MvfgTelemetry {
            mode: MvfgMode::Off,
            generated_frames: 0,
            scene_cuts: 0,
            ofa_frames: 0,
        });
        assert_eq!(off, "off,gen=0,cuts=0");
    }

    #[test]
    fn debug_flags_parser() {
        assert_eq!(parse_debug_flags(None), 0);
        assert_eq!(
            parse_debug_flags(Some("nogap, noedge, noshade")),
            MVFG_FLAG_NOGAP | MVFG_FLAG_NOEDGE | MVFG_FLAG_NOSHADE
        );
    }
}
