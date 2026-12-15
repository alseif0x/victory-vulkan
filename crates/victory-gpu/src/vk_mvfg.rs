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
//! - `VICTORY_VK_MVFG_CUT_THRESH`: scene-cut reset threshold (default `0.14`).
//! - `VICTORY_VK_MVFG_PACE`: `1` (default paced presentation) or `0` (uncapped).
//! - `VICTORY_VK_MVFG_ASYNC_PACER`: `1` (default non-blocking `vk-present-pacer` thread) or `0`/`false`/`off`.
//! - `VICTORY_VK_MVFG_MIN_FPS`: hybrid adaptive gate threshold (default `16.0`, `0.0` disables).
//! - `LARP_MVFG_OFF`: optional comma-separated debug flags (`nogap,noedge,noshade,nocore,noboth`).

use std::collections::VecDeque;
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU32, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
#[cfg(feature = "vulkan")]
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Number of pyramid levels in the MVFG luma / flow / scatter-fill hierarchy.
/// Level 0 is quarter-res (`ceil(w/4) × ceil(h/4)`), matching NVIDIA OFA 4×4 grid.
pub const MVFG_PYR_LEVELS: usize = 5;

/// Compute workgroup dimension (`8×8`) for spatial MVFG shaders.
pub const MVFG_GROUP_SIZE: u32 = 8;

/// Default scene-cut detection threshold (`VICTORY_VK_MVFG_CUT_THRESH`).
/// Lowered from `0.18` -> `0.14` to cleanly catch same-room shot/reverse-shot cuts.
pub const DEFAULT_CUT_THRESH: f32 = 0.14;

/// Default native FPS threshold for the hybrid adaptive MVFG gate (`VICTORY_VK_MVFG_MIN_FPS`).
/// `0.0` disables the adaptive gate completely.
pub const DEFAULT_MIN_FPS: f32 = 16.0;

/// Consecutive boot/warmup frames before the adaptive gate may enter hard bypass.
pub const ADAPTIVE_GATE_WARMUP_FRAMES: u32 = 8;

/// Consecutive frames below `min_fps - 2.0` required to enter hard bypass.
pub const ADAPTIVE_GATE_ENTER_CONSEC: u32 = 3;

/// Consecutive frames above `min_fps + 2.5` required to exit hard bypass.
pub const ADAPTIVE_GATE_EXIT_CONSEC: u32 = 4;

/// Maximum transient hardware OFA retry attempts per `(width, height)` before backing off
/// until the scene resolution changes.
pub const OFA_MAX_TRANSIENT_RETRIES: u32 = 5;

/// Base cooldown in frames for transient OFA error backoff (`60 * 2^attempt`).
pub const OFA_RETRY_BASE_FRAMES: u64 = 60;

/// Bounded exponential-backoff controller for transient hardware OFA creation/runtime
/// errors (e.g. VRAM pressure during `vkCreateOpticalFlowSessionNV`).
///
/// Permanent hardware incompatibility is latched separately (`ofa_disabled`); transient
/// errors retry up to [`OFA_MAX_TRANSIENT_RETRIES`] times at `now + 60 * 2^attempt` frames
/// per `(width, height)`, resetting automatically on any resolution change or successful
/// OFA execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OfaRetryState {
    pub last_dims: (u32, u32),
    pub attempts: u32,
    pub retry_after_frame: u64,
}

impl OfaRetryState {
    pub const fn new() -> Self {
        Self {
            last_dims: (0, 0),
            attempts: 0,
            retry_after_frame: 0,
        }
    }

    /// Computes the backoff delay in frames (`60 * 2^attempt`, saturating) for failure index `attempt`.
    #[inline]
    pub const fn backoff_frames(attempt: u32) -> u64 {
        let shift = if attempt > 20 { 20 } else { attempt };
        OFA_RETRY_BASE_FRAMES.saturating_mul(1u64 << shift)
    }

    /// Resets attempt counter and cooldown whenever `(width, height)` changes.
    pub fn on_resolution(&mut self, width: u32, height: u32) {
        if self.last_dims != (width, height) {
            self.last_dims = (width, height);
            self.attempts = 0;
            self.retry_after_frame = 0;
        }
    }

    /// Returns true if an OFA creation attempt is currently permitted at `now_frame`.
    #[inline]
    pub const fn can_attempt(&self, now_frame: u64) -> bool {
        self.attempts <= OFA_MAX_TRANSIENT_RETRIES && now_frame >= self.retry_after_frame
    }

    /// Records a transient creation/runtime failure at `now_frame` and schedules the next
    /// retry at `now_frame + 60 * 2^attempt`. Returns `(new_attempts, retry_after_frame)`.
    pub fn record_failure(&mut self, now_frame: u64) -> (u32, u64) {
        let delay = Self::backoff_frames(self.attempts);
        self.retry_after_frame = now_frame.saturating_add(delay);
        self.attempts = self.attempts.saturating_add(1);
        (self.attempts, self.retry_after_frame)
    }

    /// Clears transient failure backoff after a healthy hardware OFA execution.
    pub fn record_success(&mut self) {
        self.attempts = 0;
        self.retry_after_frame = 0;
    }
}

/// Default blend weight for photometrically-verified external `VK_NV_optical_flow` vectors.
pub const DEFAULT_OFA_BLEND: f32 = 0.85;

/// Exact S10.5 (`VK_FORMAT_R16G16_S10_5_NV`) scale converting raw signed 16-bit fixed-point
/// texels (`int16 / 32.0` full-res pixels) to quarter-res 4×4 L0 flow grid cells (`1 / 128`).
pub const OFA_S10_5_L0_SCALE: f32 = 1.0 / 128.0;

/// Number of asynchronous scene-cut telemetry readback ring slots (4 × 16 B = 64 B).
pub const CUT_READBACK_SLOTS: usize = 4;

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
pub const FLOW_FLAG_OFA_DIRECT: u32 = 16;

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

const MODE_CODE_OFF: u8 = 0;
const MODE_CODE_X2: u8 = 2;
const MODE_CODE_X3: u8 = 3;

static ACTIVE_MODE_INIT: OnceLock<()> = OnceLock::new();
static ACTIVE_MODE_VAL: AtomicU8 = AtomicU8::new(MODE_CODE_OFF);
static ACTIVE_MODE_GEN: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "vulkan")]
static MVFG_ENGINE_LIVE_COUNT: AtomicUsize = AtomicUsize::new(0);

#[inline]
const fn mode_to_u8(mode: MvfgMode) -> u8 {
    match mode {
        MvfgMode::Off => MODE_CODE_OFF,
        MvfgMode::X2 => MODE_CODE_X2,
        MvfgMode::X3 => MODE_CODE_X3,
    }
}

#[inline]
const fn mode_from_u8(code: u8) -> MvfgMode {
    match code {
        MODE_CODE_X2 => MvfgMode::X2,
        MODE_CODE_X3 => MvfgMode::X3,
        _ => MvfgMode::Off,
    }
}

/// Active MVFG mode initialized from process environment (`VICTORY_VK_FRAMEGEN` /
/// `VICTORY_FRAMEGEN` / `LARP_MVFG`, default `MvfgMode::Off`) and live-updatable via
/// [`set_active_mode`].
#[inline]
pub fn active_mode() -> MvfgMode {
    ACTIVE_MODE_INIT.get_or_init(|| {
        let vk = std::env::var("VICTORY_VK_FRAMEGEN").ok();
        let fg = std::env::var("VICTORY_FRAMEGEN").ok();
        let larp = std::env::var("LARP_MVFG").ok();
        let m = parse_mvfg_mode(vk.as_deref(), fg.as_deref(), larp.as_deref());
        ACTIVE_MODE_VAL.store(mode_to_u8(m), Release);
        if m != MvfgMode::Off {
            tracing::info!(
                mode = m.as_str(),
                cut_thresh = cut_threshold(),
                pace = pacing_enabled(),
                async_pacer = async_pacer_enabled(),
                min_fps = min_fps_threshold(),
                "[victory-vulkan] native MVFG frame generation enabled"
            );
        }
    });
    mode_from_u8(ACTIVE_MODE_VAL.load(Acquire))
}

/// Monotonic generation counter bumped whenever [`set_active_mode`] changes the live mode.
#[inline]
#[allow(dead_code)] // Read under `vulkan` and unit tests
pub(crate) fn active_mode_gen() -> u64 {
    ACTIVE_MODE_GEN.load(Acquire)
}

/// Live-updates the active MVFG mode (e.g. from the Wave 7B in-game `F1` menu).
/// Bumps [`active_mode_gen`] on any real mode change so temporal history & OFA inputs
/// reset cleanly on re-entry while keeping the live OFA session intact (Fix B1).
#[allow(dead_code)] // Consumed by Wave 7B live F1 menu
pub(crate) fn set_active_mode(mode: MvfgMode) {
    // Ensure initial env parse runs once first so a later `active_mode()` never overwrites this.
    let _ = active_mode();
    let code = mode_to_u8(mode);
    if ACTIVE_MODE_VAL.swap(code, AcqRel) != code {
        ACTIVE_MODE_GEN.fetch_add(1, Release);
    }
}

/// Parses `VICTORY_VK_MVFG_CUT_THRESH` (clamped to `[0.01, 1.0]`, default `0.14`).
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

/// Parses `VICTORY_VK_MVFG_MIN_FPS` (default `16.0`; `0.0` / `"off"` / `"false"` disables gate).
pub fn parse_min_fps(raw: Option<&str>) -> f32 {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_MIN_FPS;
    };
    if matches!(s.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no" | "disabled") {
        return 0.0;
    }
    match s.parse::<f32>() {
        Ok(v) if v.is_finite() => {
            if v <= 0.0 {
                0.0
            } else {
                v.clamp(6.5, 240.0)
            }
        }
        _ => DEFAULT_MIN_FPS,
    }
}

static MIN_FPS_INIT: OnceLock<()> = OnceLock::new();
static MIN_FPS_BITS: AtomicU32 = AtomicU32::new(0);

#[inline]
fn sanitize_min_fps(v: f32) -> f32 {
    if !v.is_finite() || v <= 0.0 {
        0.0
    } else {
        v.clamp(6.5, 240.0)
    }
}

/// Active adaptive gate minimum native FPS threshold initialized from `VICTORY_VK_MVFG_MIN_FPS`
/// and live-updatable via [`set_min_fps_threshold`].
#[inline]
pub fn min_fps_threshold() -> f32 {
    MIN_FPS_INIT.get_or_init(|| {
        let raw = std::env::var("VICTORY_VK_MVFG_MIN_FPS").ok();
        let v = parse_min_fps(raw.as_deref());
        MIN_FPS_BITS.store(v.to_bits(), Release);
    });
    f32::from_bits(MIN_FPS_BITS.load(Acquire))
}

/// Live-updates the adaptive gate minimum native FPS threshold (e.g. from the Wave 7B `F1` menu).
/// Values `<= 0.0` or non-finite disable the gate; positive values clamp to `6.5..=240.0`.
#[allow(dead_code)] // Consumed by Wave 7B live F1 menu
pub(crate) fn set_min_fps_threshold(min_fps: f32) {
    let _ = min_fps_threshold();
    MIN_FPS_BITS.store(sanitize_min_fps(min_fps).to_bits(), Release);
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

/// Parses `VICTORY_VK_MVFG_ASYNC_PACER` (default `true` unless set to `0`/`false`/`off`/`no`).
pub fn parse_async_pacer_enabled(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no" | "disabled"
        )
    })
}

/// Whether the non-blocking `vk-present-pacer` thread is enabled
/// (`VICTORY_VK_MVFG_ASYNC_PACER`, default `true`).
#[inline]
pub fn async_pacer_enabled() -> bool {
    static ASYNC_PACER: OnceLock<bool> = OnceLock::new();
    *ASYNC_PACER.get_or_init(|| {
        let raw = std::env::var("VICTORY_VK_MVFG_ASYNC_PACER").ok();
        parse_async_pacer_enabled(raw.as_deref())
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

#[cfg(feature = "vulkan")]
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

/// Computes exact `VK_FORMAT_R16G16_S10_5_NV` -> Level 0 flow-grid scale factors for
/// a `scene_w × scene_h` frame and `l0_size` flow grid.
///
/// S10.5 stores `int16 / 32.0` full-res pixels; dividing by the L0 cell stride
/// `scene / l0_size` (`4.0` for 1920×1080 -> 480×270) yields `[1/128, 1/128]`.
#[inline]
pub fn ofa_s10_5_scale(scene_w: u32, scene_h: u32, l0_size: [u32; 2]) -> [f32; 2] {
    let sx = (scene_w.max(1) as f32) / (l0_size[0].max(1) as f32);
    let sy = (scene_h.max(1) as f32) / (l0_size[1].max(1) as f32);
    [1.0 / (32.0 * sx), 1.0 / (32.0 * sy)]
}

/// Decodes a raw `VK_FORMAT_R16G16_S10_5_NV` integer texel `(raw_x, raw_y)` into
/// Level 0 flow-grid cells, matching `mvfg_flow_est.comp::fetch_ofa_mv`.
///
/// Silicon-verified `VK_NV_optical_flow` convention with `execute(prev=REFERENCE, curr=INPUT)`:
/// - `flow_vector_image()` (`FLOW_VECTOR`) points `curr (B) -> prev (A)` = `flow_bwd` (`-dx`).
/// - `backward_flow_vector_image()` (`BACKWARD_FLOW_VECTOR`) points `prev (A) -> curr (B)` = `flow_fwd` (`+dx`).
#[inline]
pub fn decode_ofa_s10_5_to_l0(raw_x: i16, raw_y: i16, scale: [f32; 2], invert_sign: bool) -> [f32; 2] {
    let sign = if invert_sign { -1.0 } else { 1.0 };
    [
        f32::from(raw_x) * scale[0] * sign,
        f32::from(raw_y) * scale[1] * sign,
    ]
}

/// Pure-CPU reference scene-cut metric matching `mvfg_scene_cut.comp`:
/// triggers on `mad + 0.35 * gmad > cut_thresh`, changed-cell ratio (`|da| > 0.08`)
/// exceeding `0.50 * (cut_thresh / 0.14)`, or global mean luma shift exceeding
/// `0.10 * (cut_thresh / 0.14)`. Returns `(is_cut, metric)`.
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
    let mut luma_a = 0.0f32;
    let mut luma_b = 0.0f32;
    let mut changed = 0u32;
    for i in 0..n {
        let da = (prev_coarse[i][0] - curr_coarse[i][0]).abs();
        luma_diff += da;
        grad_diff += (prev_coarse[i][1] - curr_coarse[i][1]).abs();
        luma_a += prev_coarse[i][0];
        luma_b += curr_coarse[i][0];
        if da > 0.08 {
            changed += 1;
        }
    }
    let denom = n as f32;
    let mad = luma_diff / denom;
    let gmad = grad_diff / denom;
    let mean_shift = (luma_b - luma_a).abs() / denom;
    let changed_ratio = (changed as f32) / denom;
    let metric = mad + 0.35 * gmad;

    let scale = cut_thresh / DEFAULT_CUT_THRESH;
    let ratio_thresh = (0.50 * scale).clamp(0.20, 0.95);
    let shift_thresh = (0.10 * scale).clamp(0.03, 0.60);
    let is_cut = metric > cut_thresh || changed_ratio > ratio_thresh || mean_shift > shift_thresh;
    (is_cut, metric)
}

/// Pure-Rust 4-slot ring state machine backing `CutReadbackRing`.
/// Guards against overwriting a slot whose GPU copy has not yet completed.
#[derive(Clone, Debug, Default)]
pub struct CutReadbackSlots {
    pub slot_seq: [u64; CUT_READBACK_SLOTS],
    pub slot_pending: [bool; CUT_READBACK_SLOTS],
    pub next_slot: usize,
}

impl CutReadbackSlots {
    /// Claims the next free (non-pending) slot, or returns `None` if all 4 slots are
    /// still in flight on the GPU so the caller safely skips recording the telemetry copy.
    pub fn acquire_slot(&mut self) -> Option<usize> {
        for offset in 0..CUT_READBACK_SLOTS {
            let slot = (self.next_slot + offset) % CUT_READBACK_SLOTS;
            if !self.slot_pending[slot] {
                self.next_slot = (slot + 1) % CUT_READBACK_SLOTS;
                return Some(slot);
            }
        }
        None
    }

    /// Marks `slot` as in flight until `seq` completes on the GPU timeline.
    pub fn mark_submitted(&mut self, slot: usize, seq: u64) {
        debug_assert!(slot < CUT_READBACK_SLOTS);
        self.slot_seq[slot] = seq;
        self.slot_pending[slot] = true;
    }

    /// Invokes `on_done(slot)` for every pending slot with `completed_seq >= slot_seq[slot]`.
    pub fn harvest(&mut self, completed_seq: u64, mut on_done: impl FnMut(usize)) {
        for slot in 0..CUT_READBACK_SLOTS {
            if self.slot_pending[slot] && completed_seq >= self.slot_seq[slot] {
                self.slot_pending[slot] = false;
                on_done(slot);
            }
        }
    }

    /// Returns the number of slots currently pending GPU completion.
    pub fn pending_count(&self) -> usize {
        self.slot_pending.iter().filter(|&&p| p).count()
    }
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
    /// Multiplier converting raw S10.5 (`VK_FORMAT_R16G16_S10_5_NV`) int16 OFA texels
    /// (`int16 / 32.0` full-res px) into MVFG Level 0 (`w/4 × h/4`) flow-grid cells.
    /// Exact default is `[1.0 / 128.0, 1.0 / 128.0]`.
    pub scale: [f32; 2],
    /// Blend weight in `0.0..=1.0` when OFA vector passes photometric verification.
    pub blend: f32,
    /// Set true only if an external OFA field has inverted sign relative to MVFG's convention.
    pub invert_sign: bool,
}

impl Default for OfaFlowConfig {
    fn default() -> Self {
        Self {
            scale: [OFA_S10_5_L0_SCALE, OFA_S10_5_L0_SCALE],
            blend: DEFAULT_OFA_BLEND,
            invert_sign: false,
        }
    }
}

const PACE_RING_LEN: usize = 64;

/// Non-blocking frame cadence tracker measuring inter-real-frame EMA and rolling
/// output present interval percentiles (`pace_ms = p50/p95`) with ZERO thread sleep.
#[derive(Clone, Debug)]
pub struct MvfgPacer {
    last_real_present: Option<Instant>,
    ema_interval_us: f64,
    last_any_present: Option<Instant>,
    present_intervals_us: [u64; PACE_RING_LEN],
    present_cursor: usize,
    present_samples: usize,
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
            last_any_present: None,
            present_intervals_us: [0; PACE_RING_LEN],
            present_cursor: 0,
            present_samples: 0,
        }
    }

    /// Records the arrival of a new real title frame and updates the smoothed
    /// frame interval EMA (clamped to `[2 ms .. 250 ms]`, 4 FPS floor).
    pub fn on_real_frame(&mut self, now: Instant) {
        if let Some(prev) = self.last_real_present {
            let dt_us = now.saturating_duration_since(prev).as_micros() as f64;
            let clamped = dt_us.clamp(2_000.0, 250_000.0);
            self.ema_interval_us = self.ema_interval_us * 0.8 + clamped * 0.2;
        }
        self.last_real_present = Some(now);
    }

    /// Records any swapchain present (generated or real) to measure true output
    /// display cadence (`p50` / `p95` ms) without sleeping.
    pub fn on_any_present(&mut self, now: Instant) {
        if let Some(prev) = self.last_any_present {
            let dt_us = now.saturating_duration_since(prev).as_micros() as u64;
            let clamped = dt_us.clamp(100, 250_000);
            self.present_intervals_us[self.present_cursor] = clamped;
            self.present_cursor = (self.present_cursor + 1) % PACE_RING_LEN;
            if self.present_samples < PACE_RING_LEN {
                self.present_samples += 1;
            }
        }
        self.last_any_present = Some(now);
    }

    /// Returns `(p50_ms, p95_ms)` over the recent output present intervals,
    /// or `(0.0, 0.0)` before at least two presents have occurred.
    pub fn pace_p50_p95_ms(&self) -> (f64, f64) {
        let n = self.present_samples;
        if n == 0 {
            return (0.0, 0.0);
        }
        let mut sorted = [0u64; PACE_RING_LEN];
        sorted[..n].copy_from_slice(&self.present_intervals_us[..n]);
        sorted[..n].sort_unstable();
        let p50 = sorted[(n - 1) / 2] as f64 / 1000.0;
        let p95_idx = (n * 95).div_ceil(100).saturating_sub(1).min(n - 1);
        let p95 = sorted[p95_idx] as f64 / 1000.0;
        (p50, p95)
    }

    /// Ideal target sub-frame interval for `mode` (diagnostic / non-blocking reference;
    /// `vk_mvfg` NEVER calls `thread::sleep` on `victory-submit` / `victory-vk-rec`).
    pub fn sub_frame_delay(&self, mode: MvfgMode) -> Duration {
        let mult = mode.multiplier();
        if mult <= 1 {
            return Duration::ZERO;
        }
        let target_us = ((self.ema_interval_us / f64::from(mult)) * 0.85).clamp(0.0, 16_667.0);
        Duration::from_micros(target_us as u64)
    }

    /// Target async pacing delay (in µs) anchored after `t_gen_gpu_done` for the
    /// non-blocking `vk-present-pacer` thread:
    /// - 2×: `clamp(0.5 * ema_interval_us, 4_000, 33_333)` (even 1:1 split across VBlanks)
    /// - 3×: `clamp(ema_interval_us / 3.0, 4_000, 22_222)` (even 1/3, 2/3, 3/3 split)
    #[inline]
    pub fn async_target_delay_us(&self, mode: MvfgMode) -> u64 {
        match mode {
            MvfgMode::Off => 0,
            MvfgMode::X2 => (0.5 * self.ema_interval_us).clamp(4_000.0, 33_333.0) as u64,
            MvfgMode::X3 => (self.ema_interval_us / 3.0).clamp(4_000.0, 22_222.0) as u64,
        }
    }

    /// Current smoothed native frame rate derived from `ema_interval_us`.
    #[inline]
    pub fn native_fps(&self) -> f32 {
        (1_000_000.0 / self.ema_interval_us.max(1.0)) as f32
    }

    #[inline]
    pub fn ema_interval_us(&self) -> f64 {
        self.ema_interval_us
    }
}

/// Computes effective interpolation timestamp `eff_alpha = mix(1.0, alpha, clamp(fps_quality, 0, 1))`,
/// matching `mvfg_resolve.comp` so `mvfg_scatter.comp` and `mvfg_resolve.comp` align pixel-for-pixel
/// across the `[min_fps - 2 .. min_fps + 2]` soft ramp zone.
#[inline]
pub fn effective_alpha(alpha: f32, fps_quality: f32) -> f32 {
    let a = alpha.clamp(0.0, 1.0);
    let q = fps_quality.clamp(0.0, 1.0);
    1.0 + (a - 1.0) * q
}

/// Output of [`MvfgAdaptiveGate::update`] for the current real title frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveGateDecision {
    /// True when OFA + MVFG + extra present should be skipped (crisp 1× native delivery).
    pub bypassed: bool,
    /// True on the exact frame the gate entered or exited bypass (caller MUST reset
    /// `history_valid`, set `ofa.disable_hints_next = true`, and retire live OFA cleanly).
    pub transitioned: bool,
    /// Soft-ramp interpolation quality in `0.0..=1.0` passed to `ResolveParams.fps_quality`.
    pub fps_quality: f32,
}

/// Hybrid adaptive MVFG gate (`VICTORY_VK_MVFG_MIN_FPS`, default `16.0`):
/// - Soft ramp `[min_fps - 2.0 .. min_fps + 2.0]` (`14.0 .. 18.0 FPS`): smoothly scales
///   `fps_quality` `1.0 -> 0.0` so `eff_alpha` pulls toward Frame B with zero visual pop.
/// - Hard bypass with hysteresis: enters below `min_fps - 2.0` (`< 14.0 FPS`) after 3
///   consecutive frames (post-warmup), exits above `min_fps + 2.5` (`> 18.5 FPS`) after 4
///   consecutive frames.
#[derive(Clone, Debug)]
pub struct MvfgAdaptiveGate {
    min_fps: f32,
    warmup_seen: u32,
    bypassed: bool,
    low_streak: u32,
    high_streak: u32,
    bypass_frames: u64,
}

impl MvfgAdaptiveGate {
    pub fn new(min_fps: f32) -> Self {
        Self {
            min_fps: if min_fps.is_finite() && min_fps > 0.0 {
                min_fps
            } else {
                0.0
            },
            warmup_seen: 0,
            bypassed: false,
            low_streak: 0,
            high_streak: 0,
            bypass_frames: 0,
        }
    }

    #[inline]
    pub fn min_fps(&self) -> f32 {
        self.min_fps
    }

    /// Live-updates the adaptive gate threshold (`<= 0.0` or non-finite disables the gate).
    pub fn set_min_fps(&mut self, min_fps: f32) {
        let next = sanitize_min_fps(min_fps);
        if (self.min_fps - next).abs() > f32::EPSILON {
            self.min_fps = next;
            self.low_streak = 0;
            self.high_streak = 0;
        }
    }

    #[inline]
    pub fn is_bypassed(&self) -> bool {
        self.bypassed
    }

    #[inline]
    pub fn bypass_frames(&self) -> u64 {
        self.bypass_frames
    }

    /// Evaluates the hybrid gate for the latest smoothed `native_fps`.
    /// Must be called unconditionally on every real frame (including while bypassed).
    pub fn update(&mut self, native_fps: f32) -> AdaptiveGateDecision {
        if self.min_fps <= 0.0 || !native_fps.is_finite() {
            let transitioned = if self.min_fps <= 0.0 && self.bypassed {
                self.bypassed = false;
                self.low_streak = 0;
                self.high_streak = 0;
                true
            } else {
                false
            };
            return AdaptiveGateDecision {
                bypassed: false,
                transitioned,
                fps_quality: 1.0,
            };
        }

        let enter_thresh = self.min_fps - 2.0;
        let exit_thresh = self.min_fps + 2.5;
        let fps_quality = ((native_fps - enter_thresh) / 4.0).clamp(0.0, 1.0);

        if self.warmup_seen < ADAPTIVE_GATE_WARMUP_FRAMES {
            self.warmup_seen += 1;
            return AdaptiveGateDecision {
                bypassed: false,
                transitioned: false,
                fps_quality: 1.0,
            };
        }

        if !self.bypassed {
            if native_fps < enter_thresh {
                self.low_streak += 1;
                self.high_streak = 0;
                if self.low_streak >= ADAPTIVE_GATE_ENTER_CONSEC {
                    self.bypassed = true;
                    self.low_streak = 0;
                    self.bypass_frames += 1;
                    return AdaptiveGateDecision {
                        bypassed: true,
                        transitioned: true,
                        fps_quality: 0.0,
                    };
                }
            } else {
                self.low_streak = 0;
            }
            AdaptiveGateDecision {
                bypassed: false,
                transitioned: false,
                fps_quality,
            }
        } else {
            if native_fps > exit_thresh {
                self.high_streak += 1;
                self.low_streak = 0;
                if self.high_streak >= ADAPTIVE_GATE_EXIT_CONSEC {
                    self.bypassed = false;
                    self.high_streak = 0;
                    return AdaptiveGateDecision {
                        bypassed: false,
                        transitioned: true,
                        fps_quality,
                    };
                }
            } else {
                self.high_streak = 0;
            }
            self.bypass_frames += 1;
            AdaptiveGateDecision {
                bypassed: true,
                transitioned: false,
                fps_quality: 0.0,
            }
        }
    }
}

// ===========================================================================
// Non-Blocking Async Present Pacer (`vk-present-pacer` thread)
// ===========================================================================

/// Deferred swapchain present job executed by [`AsyncPresentPacer`].
#[derive(Clone, Copy, Debug)]
pub struct AsyncPresentJob {
    pub image_index: u32,
    /// Raw `VkSemaphore` handle (`render_finished`), 0 in unit tests.
    pub render_finished_raw: u64,
    /// Raw `VkSemaphore` handle for the Graphics timeline semaphore (`gen_seq` anchor).
    pub gfx_timeline_sem_raw: u64,
    /// Graphics timeline sequence of the preceding generated frame (`gen_seq`).
    pub gen_seq: u64,
    /// Monotonic `Swapchain::generation()` captured when `image_index` was acquired.
    pub swapchain_gen: u64,
    /// Target pacing delay after `t_gen_gpu_done` (in microseconds).
    pub target_delay_us: u64,
    pub enqueued_at: Instant,
    /// True for deferred generated frames (e.g. 3× middle `gen1` -> `present_out_of_band`),
    /// false for the real frame (`present`).
    pub is_gen: bool,
}

/// Result of executing one [`AsyncPresentJob`] on the `vk-present-pacer` thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsyncPresentOutcome {
    /// Presented cleanly (`suboptimal == false`).
    Ok,
    /// Presented, swapchain reported suboptimal -> caller recreates on next frame.
    Suboptimal,
    /// Swapchain generation changed or swapchain absent -> safely dropped without presenting!
    StaleDropped,
    /// `vkQueuePresentKHR` failed -> caller recreates on next frame.
    Error,
}

/// Platform/mock hooks driving [`AsyncPresentPacer`] without locking the swapchain during waits.
pub trait PresentPacerHooks: Send + 'static {
    /// Non-blocking check whether `timeline_sem_raw` has already reached `seq`.
    fn is_timeline_reached(&self, timeline_sem_raw: u64, seq: u64) -> bool;
    /// Waits up to `timeout_ns` for `timeline_sem_raw` to reach `seq`. Returns true if reached.
    fn wait_timeline_chunk(&self, timeline_sem_raw: u64, seq: u64, timeout_ns: u64) -> bool;
    /// Acquires swapchain lock, checks `sc.generation() == job.swapchain_gen`, presents, and
    /// releases swapchain lock.
    fn execute_present(&self, job: &AsyncPresentJob) -> AsyncPresentOutcome;
    /// Records output cadence telemetry (`on_any_present`) after a successful present with NO
    /// swapchain lock held.
    fn on_presented(&self, now: Instant);
}

struct AsyncPacerQueueState {
    queue: VecDeque<AsyncPresentJob>,
    in_flight: bool,
    flush_now: bool,
    cancel_now: bool,
    shutdown: bool,
}

struct AsyncPacerInner {
    state: Mutex<AsyncPacerQueueState>,
    wake_cv: Condvar,
    drained_cv: Condvar,
    fast_interrupt: AtomicBool,
    needs_recreate: AtomicBool,
}

/// Dedicated non-blocking `"vk-present-pacer"` worker thread that spaces `gen[N]` and `real[N]`
/// `vkQueuePresentKHR` calls evenly across 240 Hz / 60 Hz VBlanks with ZERO `st.swapchain`
/// lock held during waits and ZERO native FPS cost (instantly flushed if Frame `N+1` arrives early).
pub struct AsyncPresentPacer {
    inner: Arc<AsyncPacerInner>,
    worker: Option<JoinHandle<()>>,
}

impl AsyncPresentPacer {
    /// Spawns a dedicated `"vk-present-pacer"` worker thread using `hooks`.
    pub fn spawn_with_hooks<H: PresentPacerHooks>(hooks: H) -> std::io::Result<Self> {
        let inner = Arc::new(AsyncPacerInner {
            state: Mutex::new(AsyncPacerQueueState {
                queue: VecDeque::with_capacity(4),
                in_flight: false,
                flush_now: false,
                cancel_now: false,
                shutdown: false,
            }),
            wake_cv: Condvar::new(),
            drained_cv: Condvar::new(),
            fast_interrupt: AtomicBool::new(false),
            needs_recreate: AtomicBool::new(false),
        });
        let worker_inner = Arc::clone(&inner);
        let worker = std::thread::Builder::new()
            .name("vk-present-pacer".into())
            .spawn(move || Self::worker_loop(worker_inner, hooks))?;
        Ok(Self {
            inner,
            worker: Some(worker),
        })
    }

    fn worker_loop<H: PresentPacerHooks>(inner: Arc<AsyncPacerInner>, hooks: H) {
        const GEN_WAIT_CAP: Duration = Duration::from_millis(50);
        const GEN_WAIT_CHUNK_NS: u64 = 1_000_000; // 1 ms interruptible chunk

        loop {
            let (job, immediate_flush, immediate_cancel) = {
                let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if st.shutdown {
                        st.queue.clear();
                        st.in_flight = false;
                        st.flush_now = false;
                        st.cancel_now = false;
                        inner.drained_cv.notify_all();
                        return;
                    }
                    if let Some(j) = st.queue.pop_front() {
                        st.in_flight = true;
                        break (j, st.flush_now, st.cancel_now);
                    }
                    st.flush_now = false;
                    st.cancel_now = false;
                    inner.fast_interrupt.store(false, Release);
                    inner.drained_cv.notify_all();
                    st = inner.wake_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            };

            let mut cancelled = immediate_cancel;

            if !cancelled && !immediate_flush && !inner.fast_interrupt.load(Acquire) {
                // Step 1: Anchor pacing timer to `t_gen_gpu_done` (NO `st.swapchain` lock held!).
                // If Frame N+1 triggers `flush_now` during this wait, break immediately —
                // `vkQueuePresentKHR` already waits on `render_finished` in GPU hardware!
                if job.gen_seq > 0 && job.gfx_timeline_sem_raw != 0 {
                    let wait_t0 = Instant::now();
                    while !inner.fast_interrupt.load(Acquire)
                        && !hooks.is_timeline_reached(job.gfx_timeline_sem_raw, job.gen_seq)
                        && wait_t0.elapsed() < GEN_WAIT_CAP
                    {
                        if hooks.wait_timeline_chunk(
                            job.gfx_timeline_sem_raw,
                            job.gen_seq,
                            GEN_WAIT_CHUNK_NS,
                        ) {
                            break;
                        }
                    }
                }

                // Step 2: Interruptible pacing sleep until `t_gen_done + target_delay_us`.
                if !inner.fast_interrupt.load(Acquire) && job.target_delay_us > 0 {
                    let deadline = Instant::now() + Duration::from_micros(job.target_delay_us);
                    let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
                    while !st.flush_now && !st.cancel_now && !st.shutdown {
                        let now = Instant::now();
                        if now >= deadline {
                            break;
                        }
                        let rem = deadline - now;
                        let (next_st, _) = inner
                            .wake_cv
                            .wait_timeout(st, rem)
                            .unwrap_or_else(|e| e.into_inner());
                        st = next_st;
                    }
                    cancelled = st.cancel_now || st.shutdown;
                }
            }
            if !cancelled && inner.fast_interrupt.load(Acquire) {
                let st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
                cancelled = st.cancel_now || st.shutdown;
            }

            // Step 3: Present (locks swapchain briefly, verifies `sc.generation() == swapchain_gen`,
            // unlocks swapchain, then records cadence telemetry).
            if !cancelled {
                match hooks.execute_present(&job) {
                    AsyncPresentOutcome::Ok => {
                        hooks.on_presented(Instant::now());
                    }
                    AsyncPresentOutcome::Suboptimal => {
                        inner.needs_recreate.store(true, Release);
                        hooks.on_presented(Instant::now());
                    }
                    AsyncPresentOutcome::Error => {
                        inner.needs_recreate.store(true, Release);
                    }
                    AsyncPresentOutcome::StaleDropped => {}
                }
            }

            // Step 4: Complete in-flight slot and wake any `flush_all` / `cancel_all` waiter.
            {
                let mut st = inner.state.lock().unwrap_or_else(|e| e.into_inner());
                st.in_flight = false;
                if st.queue.is_empty() {
                    st.flush_now = false;
                    st.cancel_now = false;
                    inner.fast_interrupt.store(st.shutdown, Release);
                    inner.drained_cv.notify_all();
                }
            }
        }
    }

    /// Enqueues a deferred present job (strict FIFO order, non-blocking).
    /// Returns `false` if the pacer has already been shut down.
    pub fn enqueue(&self, job: AsyncPresentJob) -> bool {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.shutdown {
            return false;
        }
        st.queue.push_back(job);
        self.inner.wake_cv.notify_one();
        true
    }

    /// Immediately wakes the worker, skips any remaining wait/sleep, and blocks until all
    /// pending presents have completed in strict FIFO order.
    ///
    /// **MUST be called with NO `st.swapchain` or `st.mvfg` lock held!**
    pub fn flush_all(&self) {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.queue.is_empty() && !st.in_flight {
            return;
        }
        st.flush_now = true;
        self.inner.fast_interrupt.store(true, Release);
        self.inner.wake_cv.notify_all();
        while !st.queue.is_empty() || st.in_flight {
            st = self
                .inner
                .drained_cv
                .wait(st)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Drops all un-presented queued jobs and cancels any sleeping in-flight job without
    /// presenting it, blocking until the worker is idle.
    ///
    /// **MUST be called with NO `st.swapchain` or `st.mvfg` lock held!**
    pub fn cancel_all(&self) {
        let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.queue.clear();
        if !st.in_flight {
            st.cancel_now = false;
            st.flush_now = false;
            self.inner.fast_interrupt.store(st.shutdown, Release);
            return;
        }
        st.cancel_now = true;
        self.inner.fast_interrupt.store(true, Release);
        self.inner.wake_cv.notify_all();
        while !st.queue.is_empty() || st.in_flight {
            st = self
                .inner
                .drained_cv
                .wait(st)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Returns and clears the atomic recreate flag set when an async present returned
    /// `Suboptimal` or `Err`.
    #[inline]
    pub fn take_needs_recreate(&self) -> bool {
        self.inner.needs_recreate.swap(false, AcqRel)
    }

    /// Cancels all pending jobs, signals shutdown, and joins the `"vk-present-pacer"` thread.
    pub fn shutdown_and_join(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        {
            let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            st.cancel_now = true;
            st.queue.clear();
            self.inner.fast_interrupt.store(true, Release);
            self.inner.wake_cv.notify_all();
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl Drop for AsyncPresentPacer {
    fn drop(&mut self) {
        self.shutdown_inner();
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
#[derive(Clone, Copy, Debug)]
pub struct ResolveParams {
    pub osz: [u32; 2],
    pub fsz: [u32; 2],
    pub alpha: f32,
    pub flags: u32,
    /// Adaptive FPS soft-ramp quality in `0.0..=1.0` (`1.0` = full `alpha`, `0.0` = Frame B).
    pub fps_quality: f32,
    pub _pad: [u32; 5],
}
impl Default for ResolveParams {
    fn default() -> Self {
        Self {
            osz: [0; 2],
            fsz: [0; 2],
            alpha: 0.5,
            flags: 0,
            fps_quality: 1.0,
            _pad: [0; 5],
        }
    }
}
const _: () = assert!(std::mem::size_of::<ResolveParams>() == 48);
const _: () = assert!(std::mem::offset_of!(ResolveParams, fps_quality) == 24);

#[cfg(feature = "vulkan")]
#[inline]
fn pod_bytes<T: Copy>(val: &T) -> &[u8] {
    // SAFETY: All push-constant structs are `#[repr(C)]` plain-old-data with explicit padding.
    unsafe {
        std::slice::from_raw_parts((val as *const T).cast::<u8>(), std::mem::size_of::<T>())
    }
}

// ===========================================================================
// Telemetry Counters (`mvfg=off,gen=0,cuts=0` or `2x,gen=N,ofa=K,cuts=M,pm=<mode>`)
// ===========================================================================

const PM_UNKNOWN: u32 = 0;
const PM_IMMEDIATE: u32 = 1;
const PM_MAILBOX: u32 = 2;
const PM_FIFO: u32 = 3;
const PM_FIFO_RELAXED: u32 = 4;
const PM_OTHER: u32 = 5;

static MVFG_GEN_FRAMES: AtomicU64 = AtomicU64::new(0);
static MVFG_SCENE_CUTS: AtomicU64 = AtomicU64::new(0);
static MVFG_OFA_FRAMES: AtomicU64 = AtomicU64::new(0);
static MVFG_BYPASS_FRAMES: AtomicU64 = AtomicU64::new(0);
static MVFG_GATE_ACTIVE: AtomicBool = AtomicBool::new(false);
static MVFG_PRESENT_MODE_CODE: AtomicU32 = AtomicU32::new(PM_UNKNOWN);
static MVFG_PACE_P50_US: AtomicU64 = AtomicU64::new(0);
static MVFG_PACE_P95_US: AtomicU64 = AtomicU64::new(0);

fn present_mode_code_str(code: u32) -> &'static str {
    match code {
        PM_IMMEDIATE => "immediate",
        PM_MAILBOX => "mailbox",
        PM_FIFO => "fifo",
        PM_FIFO_RELAXED => "fifo_relaxed",
        PM_OTHER => "other",
        PM_UNKNOWN | _ => "unknown",
    }
}

/// Returns the canonical short name of the active swapchain present mode.
#[inline]
pub fn present_mode_name() -> &'static str {
    present_mode_code_str(MVFG_PRESENT_MODE_CODE.load(Relaxed))
}

#[cfg(feature = "vulkan")]
pub(crate) fn record_present_mode(mode: victory_vulkan::vk::PresentModeKHR) {
    use victory_vulkan::vk::PresentModeKHR;
    let code = match mode {
        PresentModeKHR::IMMEDIATE => PM_IMMEDIATE,
        PresentModeKHR::MAILBOX => PM_MAILBOX,
        PresentModeKHR::FIFO => PM_FIFO,
        PresentModeKHR::FIFO_RELAXED => PM_FIFO_RELAXED,
        _ => PM_OTHER,
    };
    MVFG_PRESENT_MODE_CODE.store(code, Relaxed);
}

#[cfg(feature = "vulkan")]
fn publish_pace_telemetry(pacer: &MvfgPacer) {
    let (p50_ms, p95_ms) = pacer.pace_p50_p95_ms();
    MVFG_PACE_P50_US.store((p50_ms * 1000.0) as u64, Relaxed);
    MVFG_PACE_P95_US.store((p95_ms * 1000.0) as u64, Relaxed);
}

/// Snapshot of live MVFG counters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MvfgTelemetry {
    pub mode: MvfgMode,
    pub generated_frames: u64,
    pub scene_cuts: u64,
    pub ofa_frames: u64,
    pub bypass_frames: u64,
    pub gate_active: bool,
    pub present_mode: &'static str,
    pub pace_p50_ms: f64,
    pub pace_p95_ms: f64,
}

/// Reads the live MVFG telemetry snapshot.
pub fn telemetry_snapshot() -> MvfgTelemetry {
    MvfgTelemetry {
        mode: active_mode(),
        generated_frames: MVFG_GEN_FRAMES.load(Relaxed),
        scene_cuts: MVFG_SCENE_CUTS.load(Relaxed),
        ofa_frames: MVFG_OFA_FRAMES.load(Relaxed),
        bypass_frames: MVFG_BYPASS_FRAMES.load(Relaxed),
        gate_active: MVFG_GATE_ACTIVE.load(Relaxed),
        present_mode: present_mode_name(),
        pace_p50_ms: MVFG_PACE_P50_US.load(Relaxed) as f64 / 1000.0,
        pace_p95_ms: MVFG_PACE_P95_US.load(Relaxed) as f64 / 1000.0,
    }
}

/// Formats the compact telemetry field:
/// - When disabled: `off,gen=0,cuts=0`
/// - When active: `2x,gen=N,ofa=K,cuts=M,bypass=B[(active)],pm=<present_mode>`
///   (with `,pace_ms=p50/p95` when live).
pub fn format_telemetry(t: MvfgTelemetry) -> String {
    if t.mode == MvfgMode::Off {
        return format!("off,gen={},cuts={}", t.generated_frames, t.scene_cuts);
    }
    let gate_suffix = if t.gate_active { "(active)" } else { "" };
    if t.pace_p50_ms > 0.0 {
        format!(
            "{},gen={},ofa={},cuts={},bypass={}{},pm={},pace_ms={:.1}/{:.1}",
            t.mode.as_str(),
            t.generated_frames,
            t.ofa_frames,
            t.scene_cuts,
            t.bypass_frames,
            gate_suffix,
            t.present_mode,
            t.pace_p50_ms,
            t.pace_p95_ms,
        )
    } else {
        format!(
            "{},gen={},ofa={},cuts={},bypass={}{},pm={}",
            t.mode.as_str(),
            t.generated_frames,
            t.ofa_frames,
            t.scene_cuts,
            t.bypass_frames,
            gate_suffix,
            t.present_mode,
        )
    }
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
    use victory_vulkan::vk::Handle as _;
    use victory_vulkan::{
        AcquiredImage, CommandRecorder, CommandRing, OpticalFlowConfig, OpticalFlowEngine,
        OpticalFlowImage, PlaneCompositor, TextureDesc, TextureKind, TimelineWait, VulkanDevice,
        VulkanSwapchain, VulkanTexture, vk,
    };

    use super::*;

    /// Vulkan backend driving [`AsyncPresentPacer`] on the dedicated `"vk-present-pacer"`
    /// thread with ZERO `swapchain` lock held during `vkWaitSemaphores` / `Condvar` sleeps.
    struct VkPresentPacerHooks {
        dev: Arc<VulkanDevice>,
        swapchain: Arc<Mutex<Option<VulkanSwapchain>>>,
        mvfg: Arc<Mutex<Option<MvfgEngine>>>,
    }

    impl PresentPacerHooks for VkPresentPacerHooks {
        fn is_timeline_reached(&self, timeline_sem_raw: u64, seq: u64) -> bool {
            if timeline_sem_raw == 0 || seq == 0 {
                return true;
            }
            let sem = vk::Semaphore::from_raw(timeline_sem_raw);
            // SAFETY: caller guarantees `timeline_sem_raw` outlives queued jobs (`cancel_all`
            // runs before `CommandRing` drop).
            unsafe {
                self.dev
                    .device
                    .get_semaphore_counter_value(sem)
                    .unwrap_or(seq)
                    >= seq
            }
        }

        fn wait_timeline_chunk(&self, timeline_sem_raw: u64, seq: u64, timeout_ns: u64) -> bool {
            if timeline_sem_raw == 0 || seq == 0 {
                return true;
            }
            let sems = [vk::Semaphore::from_raw(timeline_sem_raw)];
            let vals = [seq];
            let wait_info = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&vals);
            // SAFETY: valid device & live timeline semaphore (`cancel_all` precedes drop).
            match unsafe { self.dev.device.wait_semaphores(&wait_info, timeout_ns) } {
                Ok(()) => true,
                Err(vk::Result::TIMEOUT) => false,
                Err(_) => true,
            }
        }

        fn execute_present(&self, job: &AsyncPresentJob) -> AsyncPresentOutcome {
            let mut sc_guard = self.swapchain.lock().unwrap_or_else(|e| e.into_inner());
            let Some(sc) = sc_guard.as_mut() else {
                return AsyncPresentOutcome::StaleDropped;
            };
            if sc.generation() != job.swapchain_gen {
                return AsyncPresentOutcome::StaleDropped;
            }
            let render_finished = vk::Semaphore::from_raw(job.render_finished_raw);
            let res = if job.is_gen {
                sc.present_out_of_band(job.image_index, render_finished)
            } else {
                sc.present(job.image_index, render_finished)
            };
            drop(sc_guard);
            match res {
                Ok(false) => AsyncPresentOutcome::Ok,
                Ok(true) => AsyncPresentOutcome::Suboptimal,
                Err(_) => AsyncPresentOutcome::Error,
            }
        }

        fn on_presented(&self, now: Instant) {
            let mut guard = self.mvfg.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(eng) = guard.as_mut() {
                eng.pacer.on_any_present(now);
                publish_pace_telemetry(&eng.pacer);
            }
        }
    }

    /// Spawns the dedicated `"vk-present-pacer"` worker thread when async pacing is
    /// enabled (idles on `Condvar` at 0% CPU when MVFG is `Off`, ready for live `F1`
    /// toggles); returns `None` when pacing is disabled or if thread creation fails.
    pub(crate) fn spawn_async_present_pacer(
        dev: Arc<VulkanDevice>,
        swapchain: Arc<Mutex<Option<VulkanSwapchain>>>,
        mvfg: Arc<Mutex<Option<MvfgEngine>>>,
    ) -> Option<AsyncPresentPacer> {
        if !pacing_enabled() || !async_pacer_enabled() {
            return None;
        }
        match AsyncPresentPacer::spawn_with_hooks(VkPresentPacerHooks {
            dev,
            swapchain,
            mvfg,
        }) {
            Ok(pacer) => {
                tracing::info!("[victory-vulkan] vk-present-pacer async pacing thread live");
                Some(pacer)
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "[victory-vulkan] failed to spawn vk-present-pacer thread; using sync present"
                );
                None
            }
        }
    }

    /// Ring of pre-allocated descriptor sets per layout (supports multi-pass 3× FG
    /// across multiple in-flight frames with zero runtime pool contention).
    const RING_SETS_LUMA: usize = 64;
    const RING_SETS_CUT: usize = 16;
    const RING_SETS_FLOW: usize = 128;
    const RING_SETS_SCATTER: usize = 64;
    const RING_SETS_PYR: usize = 128;
    const RING_SETS_RESOLVE: usize = 32;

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
                | vk::Format::R8G8B8A8_SRGB
                | vk::Format::B8G8R8A8_SRGB
        )
    }

    fn color_subresource() -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1)
    }

    #[allow(clippy::too_many_arguments)]
    fn make_image_barrier(
        image: vk::Image,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) -> vk::ImageMemoryBarrier2<'static> {
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(src_stage)
            .src_access_mask(src_access)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .old_layout(old_layout)
            .new_layout(new_layout)
            .image(image)
            .subresource_range(color_subresource())
    }

    fn cmd_image_barriers(
        dev: &VulkanDevice,
        cmd: vk::CommandBuffer,
        bars: &[vk::ImageMemoryBarrier2<'_>],
    ) {
        if bars.is_empty() {
            return;
        }
        let dep = vk::DependencyInfo::default().image_memory_barriers(bars);
        unsafe { dev.device.cmd_pipeline_barrier2(cmd, &dep) };
    }

    #[allow(clippy::too_many_arguments)]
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
        let bar = [make_image_barrier(
            image,
            old_layout,
            new_layout,
            src_stage,
            src_access,
            dst_stage,
            dst_access,
        )];
        cmd_image_barriers(dev, cmd, &bar);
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

    /// 4-slot host-visible buffer for non-blocking GPU->CPU scene-cut telemetry readback
    /// (`4 × 16 B = 64 B`). Skips recording a copy whenever all 4 slots are still in flight.
    struct CutReadbackRing {
        dev: Arc<VulkanDevice>,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        mapped: *mut u32,
        slots: CutReadbackSlots,
    }

    // SAFETY: `mapped` points to coherent device memory owned exclusively by `CutReadbackRing`.
    unsafe impl Send for CutReadbackRing {}

    impl CutReadbackRing {
        fn new(dev: Arc<VulkanDevice>) -> Option<Self> {
            let raw = &dev.device;
            let buf_bytes = (CUT_READBACK_SLOTS * 16) as u64;
            let buf_info = vk::BufferCreateInfo::default()
                .size(buf_bytes)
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
                .allocation_size(req.size.max(buf_bytes))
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
                raw.map_memory(memory, 0, buf_bytes, vk::MemoryMapFlags::empty())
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
                std::ptr::write_bytes(mapped, 0, CUT_READBACK_SLOTS * 4);
            }
            Some(Self {
                dev,
                buffer,
                memory,
                mapped,
                slots: CutReadbackSlots::default(),
            })
        }

        /// Harvests any completed async scene-cut flags without blocking.
        /// Returns `true` if any harvested frame reported a scene cut (used to disable
        /// hardware OFA temporal hints cleanly on the subsequent frame).
        fn harvest(&mut self, completed_seq: u64) -> bool {
            let mut saw_cut = false;
            let mapped = self.mapped;
            self.slots.harvest(completed_seq, |slot| {
                // SAFETY: `slot` completed on GPU (`completed_seq >= slot_seq[slot]`).
                let cut_flag = unsafe { *mapped.add(slot * 4) };
                if cut_flag != 0 {
                    MVFG_SCENE_CUTS.fetch_add(1, Relaxed);
                    saw_cut = true;
                }
            });
            saw_cut
        }

        /// Records a 16-byte async copy from `cut_tex` (`TRANSFER_SRC_OPTIMAL`) into a
        /// free non-pending slot, or returns `None` if all 4 slots are still pending.
        fn record_copy(&mut self, cmd: vk::CommandBuffer, cut_image: vk::Image) -> Option<usize> {
            let slot = self.slots.acquire_slot()?;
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
            Some(slot)
        }

        fn mark_submitted(&mut self, slot: usize, seq: u64) {
            self.slots.mark_submitted(slot, seq);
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
        /// 1×1 `R16G16B16A16_SFLOAT` (`SHADER_READ_ONLY_OPTIMAL`) fallback for float `texture2D` slots.
        dummy_float: VulkanTexture,
        dummy_float_initialized: bool,
        /// 1×1 `R16G16_SINT` (`GENERAL`) fallback for integer `itexture2D` OFA flow slots.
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
            let dummy_float = make_tex(
                1,
                1,
                vk::Format::R16G16B16A16_SFLOAT,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                "dummy_float",
            )?;
            let dummy_ofa = make_tex(
                1,
                1,
                vk::Format::R16G16_SINT,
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
                dummy_float,
                dummy_float_initialized: false,
                dummy_ofa,
                dummy_ofa_initialized: false,
                history_valid: false,
                pair_prepared: false,
            })
        }
    }

    /// Dedicated hardware NVIDIA `VK_NV_optical_flow` (`Fam 5`) state owned by [`MvfgEngine`].
    struct OfaState {
        width: u32,
        height: u32,
        engine: OpticalFlowEngine,
        inputs: [OpticalFlowImage; 2],
        input_initialized: [bool; 2],
        curr_idx: usize,
        last_gen_seq: u64,
        last_ofa_seq: u64,
        disable_hints_next: bool,
        /// True when the current frame seeded `inputs[curr_idx]` inline on the real-frame CB
        /// so `on_real_present` updates `last_gen_seq` accurately.
        inline_seeded_this_frame: bool,
    }

    /// Native Vulkan 1.3 MVFG Compute Engine.
    ///
    /// Manages all 6 compute pipelines, descriptor rings, resolution-dependent
    /// pyramid/flow/history textures, optional hardware bidirectional `VK_NV_optical_flow`
    /// (`Fam 5`) session, non-blocking cadence tracker, and 4-slot async scene-cut readback.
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
        /// Retired resolution-dependent resource sets paired with their last-used graphics
        /// timeline sequence so they are reclaimed deterministically once `done_seq >= seq`.
        retired: VecDeque<(u64, MvfgResources)>,
        /// Optional live hardware bidirectional `VK_NV_optical_flow` (`Fam 5`) engine.
        ofa: Option<OfaState>,
        /// Retired OFA sessions kept alive until both graphics `seq` and OFA `last_ofa_seq` finish.
        retired_ofa: VecDeque<(u64, OfaState)>,
        /// Latched true ONLY for permanent HW incompatibility (`!is_supported`, `Ok(None)`,
        /// or unsupported flow format / missing bidirectional support).
        ofa_disabled: bool,
        /// Bounded exponential-backoff state for transient OFA creation/runtime failures.
        ofa_retry: OfaRetryState,
        /// Monotonic real-frame counter incremented on every `apply_adaptive_gate_tick`.
        frame_counter: u64,
        /// Last observed `ACTIVE_MODE_GEN` so live `set_active_mode` transitions cleanly reset
        /// temporal history & OFA input flags without destroying the live OFA session.
        last_mode_gen: u64,
        /// True when `dispatch_ofa` succeeded for the current frame pair (`Fam 5 -> Fam 0`).
        ofa_frame_ready: bool,
        /// True when the active frame pair's flow was backed by hardware OFA (for `ofa_frames` telemetry).
        last_pair_used_ofa: bool,
        /// Latest graphics timeline sequence that referenced `self.res`.
        last_used_seq: u64,
        cut_readback: Option<CutReadbackRing>,
        pending_cut_slot: Option<usize>,
        ofa_config: OfaFlowConfig,
        pacer: MvfgPacer,
        gate: MvfgAdaptiveGate,
        /// Latched per real frame by `prepare_ofa_copy` / `on_real_frame_no_mvfg`.
        frame_bypassed: bool,
        /// Latched soft-ramp `fps_quality` in `0.0..=1.0` for the current frame pair.
        frame_fps_quality: f32,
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
                    b(5, vk::DescriptorType::SAMPLED_IMAGE),
                    b(6, vk::DescriptorType::STORAGE_IMAGE),
                ],
                "mvfg_flow_est",
            )?;
            let dsl_scatter = make_dsl(
                &[
                    b(0, vk::DescriptorType::SAMPLED_IMAGE),
                    b(1, vk::DescriptorType::SAMPLED_IMAGE),
                    b(2, vk::DescriptorType::SAMPLED_IMAGE),
                    b(3, vk::DescriptorType::STORAGE_IMAGE),
                    b(4, vk::DescriptorType::STORAGE_IMAGE),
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
                        + RING_SETS_FLOW * 5
                        + RING_SETS_SCATTER * 3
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
            let ofa_disabled = !OpticalFlowEngine::is_supported(&device);

            tracing::info!("[victory-vulkan] MvfgEngine initialized (6 native Vulkan 1.3 compute pipelines)");
            MVFG_ENGINE_LIVE_COUNT.fetch_add(1, Release);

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
                ofa: None,
                retired_ofa: VecDeque::new(),
                ofa_disabled,
                ofa_retry: OfaRetryState::new(),
                frame_counter: 0,
                last_mode_gen: ACTIVE_MODE_GEN.load(Acquire),
                ofa_frame_ready: false,
                last_pair_used_ofa: false,
                last_used_seq: 0,
                cut_readback,
                pending_cut_slot: None,
                ofa_config: OfaFlowConfig::default(),
                pacer: MvfgPacer::new(),
                gate: MvfgAdaptiveGate::new(min_fps_threshold()),
                frame_bypassed: false,
                frame_fps_quality: 1.0,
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

        /// Resets temporal history and OFA input flags whenever `set_active_mode` has
        /// changed the live MVFG mode (`ACTIVE_MODE_GEN` advanced), keeping the live
        /// `VkOpticalFlowSessionNV` intact (Fix B1).
        fn sync_mode_gen(&mut self) {
            let cur_gen = ACTIVE_MODE_GEN.load(Acquire);
            if self.last_mode_gen != cur_gen {
                self.last_mode_gen = cur_gen;
                self.ofa_frame_ready = false;
                self.last_pair_used_ofa = false;
                self.pending_cut_slot = None;
                if let Some(r) = self.res.as_mut() {
                    r.history_valid = false;
                    r.pair_prepared = false;
                }
                if let Some(ofa) = self.ofa.as_mut() {
                    ofa.input_initialized = [false, false];
                    ofa.disable_hints_next = true;
                    ofa.inline_seeded_this_frame = false;
                }
            }
        }

        /// Drops retired resource sets and OFA sessions whose GPU work has completed
        /// (`completed_seq >= retire_seq`), preventing indefinite VRAM retention across resizes.
        fn reclaim_retired(&mut self, completed_seq: u64) {
            self.retired.retain(|(seq, _)| *seq > completed_seq);
            self.retired_ofa.retain(|(seq, ofa)| {
                let gfx_done = completed_seq >= *seq;
                let ofa_done = ofa.last_ofa_seq == 0
                    || ofa.engine.completed_value().unwrap_or(0) >= ofa.last_ofa_seq;
                !(gfx_done && ofa_done)
            });
        }

        fn ensure_resources(&mut self, width: u32, height: u32, hdr: bool) -> Result<&mut MvfgResources> {
            let need_new = self.res.as_ref().is_none_or(|r| {
                r.width != width || r.height != height || r.hdr != hdr
            });
            if need_new {
                if let Some(old) = self.res.take() {
                    if self.last_used_seq > 0 {
                        self.retired.push_back((self.last_used_seq, old));
                    }
                }
                self.res = Some(MvfgResources::new(self.device.clone(), width, height, hdr)?);
            }
            Ok(self.res.as_mut().expect("just allocated"))
        }

        fn retire_ofa(&mut self) {
            if let Some(old) = self.ofa.take() {
                let retire_seq = self.last_used_seq.max(old.last_gen_seq);
                if retire_seq > 0 || old.last_ofa_seq > 0 {
                    self.retired_ofa.push_back((retire_seq, old));
                }
            }
        }

        /// Synchronously drains all in-flight Fam 0 (`gfx_timeline_sem`) and Fam 5 (`wait_idle`)
        /// references to `self.ofa` and `self.retired_ofa`, then drops them so
        /// `vkDestroyOpticalFlowSessionNV` + `vkFreeMemory` complete BEFORE allocating a new
        /// OFA session (Fix B2: eliminates NVIDIA concurrent-session VRAM/limit failures).
        fn destroy_all_ofa_sync(&mut self, gfx_timeline_sem: vk::Semaphore) {
            if self.ofa.is_none() && self.retired_ofa.is_empty() {
                return;
            }
            let mut max_gfx_seq = 0u64;
            if let Some(o) = self.ofa.as_ref() {
                max_gfx_seq = max_gfx_seq.max(self.last_used_seq).max(o.last_gen_seq);
            }
            for (seq, o) in &self.retired_ofa {
                max_gfx_seq = max_gfx_seq.max(*seq).max(o.last_gen_seq);
            }
            if max_gfx_seq > 0 {
                if gfx_timeline_sem != vk::Semaphore::null() {
                    let cur = unsafe {
                        self.device
                            .device
                            .get_semaphore_counter_value(gfx_timeline_sem)
                            .unwrap_or(0)
                    };
                    if cur < max_gfx_seq {
                        let sems = [gfx_timeline_sem];
                        let vals = [max_gfx_seq];
                        let wait_info = vk::SemaphoreWaitInfo::default()
                            .semaphores(&sems)
                            .values(&vals);
                        let _ = unsafe {
                            self.device
                                .device
                                .wait_semaphores(&wait_info, 5_000_000_000)
                        };
                    }
                } else {
                    let _ = unsafe { self.device.device.device_wait_idle() };
                }
            }
            if let Some(o) = self.ofa.as_ref() {
                let _ = o.engine.wait_idle();
            }
            for (_, o) in &self.retired_ofa {
                let _ = o.engine.wait_idle();
            }
            self.ofa = None;
            self.retired_ofa.clear();
        }

        /// Lazy-initializes (or recreates on genuine resize) the dedicated hardware bidirectional
        /// `VK_NV_optical_flow` (`Fam 5`) engine + 2 ping-pong `OpticalFlowImage` inputs.
        /// Latches `self.ofa_disabled = true` ONLY on permanent hardware incompatibility;
        /// transient creation/allocation errors use bounded exponential backoff (`ofa_retry`).
        fn ensure_ofa(
            &mut self,
            width: u32,
            height: u32,
            gfx_timeline_sem: vk::Semaphore,
        ) -> Option<&mut OfaState> {
            if self.ofa_disabled || !OpticalFlowEngine::is_supported(&self.device) {
                self.ofa_disabled = true;
                return None;
            }
            let need_new = self
                .ofa
                .as_ref()
                .is_none_or(|o| o.width != width || o.height != height);
            if need_new {
                self.ofa_retry.on_resolution(width, height);
                if !self.ofa_retry.can_attempt(self.frame_counter) {
                    if self.ofa.is_some() {
                        self.destroy_all_ofa_sync(gfx_timeline_sem);
                    }
                    return None;
                }
                // Fix B2: synchronously wait + destroy any live or retired OFA session BEFORE
                // calling `OpticalFlowEngine::try_new` so zero concurrent sessions overlap.
                self.destroy_all_ofa_sync(gfx_timeline_sem);
                let mut cfg = OpticalFlowConfig::frame_gen(width, height);
                cfg.bidirectional = true;
                cfg.preferred_flow_format = Some(vk::Format::R16G16_S10_5_NV);
                match OpticalFlowEngine::try_new(self.device.clone(), cfg) {
                    Ok(Some(engine)) => {
                        let flow_fmt = engine.flow_vector_format();
                        let is_int_flow = matches!(
                            flow_fmt,
                            vk::Format::R16G16_S10_5_NV | vk::Format::R16G16_SINT
                        );
                        if !is_int_flow || engine.backward_flow_vector_image().is_none() {
                            tracing::warn!(
                                ?flow_fmt,
                                has_bwd = engine.backward_flow_vector_image().is_some(),
                                "[victory-vulkan] hardware OFA lacks bidirectional S10.5/SINT flow; using compute MVFG fallback"
                            );
                            self.ofa_disabled = true;
                            return None;
                        }
                        match (engine.create_input_image(), engine.create_input_image()) {
                            (Ok(in0), Ok(in1)) => {
                                tracing::info!(
                                    width,
                                    height,
                                    flow_extent = ?engine.flow_vector_extent(),
                                    input_fmt = ?engine.input_format(),
                                    flow_fmt = ?flow_fmt,
                                    queue_family = engine.queue_family(),
                                    "[victory-vulkan] MVFG wired to hardware bidirectional VK_NV_optical_flow (Fam 5)"
                                );
                                self.ofa = Some(OfaState {
                                    width,
                                    height,
                                    engine,
                                    inputs: [in0, in1],
                                    input_initialized: [false, false],
                                    curr_idx: 0,
                                    last_gen_seq: 0,
                                    last_ofa_seq: 0,
                                    disable_hints_next: true,
                                    inline_seeded_this_frame: false,
                                });
                            }
                            (Err(e), _) | (_, Err(e)) => {
                                let (attempt, retry_after_frame) =
                                    self.ofa_retry.record_failure(self.frame_counter);
                                tracing::warn!(
                                    error = %format!("{e:#}"),
                                    width,
                                    height,
                                    attempt,
                                    max_retries = OFA_MAX_TRANSIENT_RETRIES,
                                    retry_after_frame,
                                    "[victory-vulkan] OFA input image allocation failed; compute fallback until retry cooldown"
                                );
                                return None;
                            }
                        }
                    }
                    Ok(None) => {
                        self.ofa_disabled = true;
                        return None;
                    }
                    Err(e) => {
                        let (attempt, retry_after_frame) =
                            self.ofa_retry.record_failure(self.frame_counter);
                        tracing::warn!(
                            error = %format!("{e:#}"),
                            width,
                            height,
                            attempt,
                            max_retries = OFA_MAX_TRANSIENT_RETRIES,
                            retry_after_frame,
                            "[victory-vulkan] hardware OFA init failed; compute fallback until retry cooldown"
                        );
                        return None;
                    }
                }
            }
            self.ofa.as_mut()
        }

        /// Copies or format-blits `curr_scene` (`SHADER_READ_ONLY_OPTIMAL`) into an OFA
        /// `INPUT` image (`CONCURRENT`, transitioning `UNDEFINED|GENERAL -> TRANSFER_DST -> GENERAL`),
        /// leaving `curr_scene` back in `SHADER_READ_ONLY_OPTIMAL`.
        fn record_copy_to_ofa_input(
            dev: &VulkanDevice,
            cmd: vk::CommandBuffer,
            curr_scene: &VulkanTexture,
            dst: &OpticalFlowImage,
            dst_was_initialized: bool,
            had_prior_work: bool,
        ) {
            let raw = &dev.device;
            let same_fmt_dims = curr_scene.format == dst.format
                && curr_scene.width == dst.width
                && curr_scene.height == dst.height;

            // Under Vulkan Sync2, chain with `prev_ofa_wait` (`stage_mask = TRANSFER`) and any
            // preceding `COMPUTE_SHADER | TRANSFER -> TRANSFER` memory barrier by using
            // `src_stage = TRANSFER` when transitioning an already-initialized or previously-used
            // OFA input image (a `TOP_OF_PIPE` barrier does not order against a `TRANSFER` scope).
            let dst_src_stage = if dst_was_initialized || had_prior_work {
                vk::PipelineStageFlags2::TRANSFER
            } else {
                vk::PipelineStageFlags2::TOP_OF_PIPE
            };
            let pre_bars = [
                make_image_barrier(
                    curr_scene.image,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                ),
                make_image_barrier(
                    dst.image,
                    if dst_was_initialized {
                        vk::ImageLayout::GENERAL
                    } else {
                        vk::ImageLayout::UNDEFINED
                    },
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    dst_src_stage,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                ),
            ];
            cmd_image_barriers(dev, cmd, &pre_bars);

            if same_fmt_dims {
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
                        width: dst.width,
                        height: dst.height,
                        depth: 1,
                    })];
                unsafe {
                    raw.cmd_copy_image(
                        cmd,
                        curr_scene.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dst.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &copy,
                    );
                }
            } else {
                // Hardware format conversion (e.g. RGBA8 -> BGRA8 or HDR RGBA16F -> BGRA8 on RTX 3070 Ti).
                let filter = if curr_scene.width == dst.width && curr_scene.height == dst.height {
                    vk::Filter::NEAREST
                } else {
                    vk::Filter::LINEAR
                };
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
                            x: dst.width as i32,
                            y: dst.height as i32,
                            z: 1,
                        },
                    ])];
                unsafe {
                    raw.cmd_blit_image(
                        cmd,
                        curr_scene.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dst.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &blit,
                        filter,
                    );
                }
            }

            // Cross-queue handoff to Fam 5 via timeline semaphore: flush TRANSFER_WRITE in GENERAL
            // with dst_stage = NONE (OPTICAL_FLOW_NV stage is invalid on Graphics Fam 0).
            let post_bars = [
                make_image_barrier(
                    curr_scene.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                    vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                ),
                make_image_barrier(
                    dst.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::NONE,
                    vk::AccessFlags2::NONE,
                ),
            ];
            cmd_image_barriers(dev, cmd, &post_bars);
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

        /// Initializes the 1×1 `dummy_float` (`SHADER_READ_ONLY_OPTIMAL`) and 1×1 `dummy_ofa`
        /// (`R16G16_SINT`, `GENERAL`) fallback images once per resource allocation.
        fn ensure_dummy_textures(&mut self, cmd: vk::CommandBuffer) {
            let raw = &self.device.device;
            let res = self.res.as_mut().expect("resources initialized");
            if !res.dummy_float_initialized {
                cmd_image_barrier(
                    &self.device,
                    cmd,
                    res.dummy_float.image,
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
                        res.dummy_float.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &clear_val,
                        &[color_subresource()],
                    );
                }
                cmd_image_barrier(
                    &self.device,
                    cmd,
                    res.dummy_float.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                );
                res.dummy_float_initialized = true;
            }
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
                let clear_val = vk::ClearColorValue { int32: [0; 4] };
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
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                );
                res.dummy_ofa_initialized = true;
            }
        }

        /// Runs optical flow estimation (`B -> A` or `A -> B`):
        /// - When `ofa_direct == true` and `ofa_views == Some((ofa_bwd, ofa_fwd))` (in `GENERAL`
        ///   layout): skips software coarse levels `l=4..1` and runs ONLY L0 refinement (`l=0`)
        ///   initialized directly from hardware `VK_FORMAT_R16G16_S10_5_NV` vectors (~70% less
        ///   `Fam 0` compute work).
        /// - Otherwise runs the full `l=4..0` coarse-to-fine software compute pyramid fallback.
        fn estimate_flow_direction(
            &mut self,
            cmd: vk::CommandBuffer,
            ofa_views: Option<(vk::ImageView, vk::ImageView)>,
            ofa_scale: [f32; 2],
            ofa_direct: bool,
            is_forward: bool,
        ) {
            self.ensure_dummy_textures(cmd);

            let raw = &self.device.device;
            let res = self.res.as_mut().expect("resources initialized");
            let pyr_sizes = res.pyr_sizes;
            let dummy_float_view = res.dummy_float.view;
            let dummy_ofa_view = res.dummy_ofa.view;

            let direct_l0 = ofa_direct && ofa_views.is_some();
            let start_level = if direct_l0 { 0 } else { MVFG_PYR_LEVELS - 1 };

            // Coarse-to-fine: levels 4..=1 write into `warp_pyr[l]` scratch; level 0 writes
            // directly into `flow_bwd` (or `flow_fwd`).
            for l in (0..=start_level).rev() {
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
                let has_coarse = !direct_l0 && (l + 1 < MVFG_PYR_LEVELS);
                let (coarse_view, coarse_sz) = if has_coarse {
                    (res.warp_pyr[l + 1].view, pyr_sizes[l + 1])
                } else {
                    (dummy_float_view, [1, 1])
                };

                let use_ofa = l == 0 && ofa_views.is_some();
                let (ofa_bwd_view, ofa_fwd_view) = if use_ofa {
                    ofa_views.unwrap_or((dummy_ofa_view, dummy_ofa_view))
                } else {
                    (dummy_ofa_view, dummy_ofa_view)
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
                if direct_l0 && use_ofa {
                    flags |= FLOW_FLAG_OFA_DIRECT;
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
                let img_gen = |view: vk::ImageView| {
                    [vk::DescriptorImageInfo {
                        sampler: vk::Sampler::null(),
                        image_view: view,
                        image_layout: vk::ImageLayout::GENERAL,
                    }]
                };
                let ref_info = img_ro(ref_view);
                let tgt_info = img_ro(tgt_view);
                let coarse_info = img_ro(coarse_view);
                let ofa_bwd_info = img_gen(ofa_bwd_view);
                let ofa_fwd_info = img_gen(ofa_fwd_view);
                let dst_info = img_gen(dst_view);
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
                        .image_info(&ofa_bwd_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(5)
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&ofa_fwd_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(6)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&dst_info),
                ];

                // Clamp max motion to half the level's width (min 16 px at coarse levels).
                let max_flow = ((pyr_sizes[l][0] as f32) * 0.5).max(16.0);
                let pc = FlowEstParams {
                    level_size: pyr_sizes[l],
                    coarse_size: coarse_sz,
                    ofa_scale,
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
                // Only transition & copy if at least one of the 4 ring slots is free (non-pending).
                if rb.slots.pending_count() < CUT_READBACK_SLOTS {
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
                    return slot;
                }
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

        /// Records scatter + pyramid hole-fill + resolve for one timestamp `alpha` in `(0, 1)`
        /// modulated by `fps_quality` in `0.0..=1.0`.
        /// Assumes `prev_luma`, `curr_luma`, `cut_tex`, `flow_bwd`, and `flow_fwd` are ready.
        #[allow(clippy::too_many_arguments)]
        fn record_warp_and_resolve(
            &mut self,
            cmd: vk::CommandBuffer,
            prev_scene_view: vk::ImageView,
            curr_scene_view: vk::ImageView,
            out_scene_image: vk::Image,
            out_scene_view: vk::ImageView,
            out_old_layout: vk::ImageLayout,
            alpha: f32,
            fps_quality: f32,
            force_show_b: bool,
        ) {
            self.ensure_dummy_textures(cmd);
            let raw = &self.device.device;
            let res = self.res.as_mut().expect("resources initialized");
            let pyr_sizes = res.pyr_sizes;
            let fsz = pyr_sizes[0];
            let osz = [res.width, res.height];
            let alpha_clamped = alpha.clamp(0.0, 1.0);
            let quality_clamped = fps_quality.clamp(0.0, 1.0);
            let eff_alpha = effective_alpha(alpha_clamped, quality_clamped);
            let mut flags = debug_flags();
            if res.hdr {
                flags |= MVFG_FLAG_HDR;
            }
            if force_show_b {
                flags |= MVFG_FLAG_SHOW_B;
            }

            if !force_show_b {
                // Batch all 6 image transitions (`scatter_keys` + `warp_pyr[0..5]` -> GENERAL)
                // into a single `vkCmdPipelineBarrier2` call.
                let mut gen_bars = [vk::ImageMemoryBarrier2::default(); 1 + MVFG_PYR_LEVELS];
                gen_bars[0] = make_image_barrier(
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
                    gen_bars[1 + l] = make_image_barrier(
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
                cmd_image_barriers(&self.device, cmd, &gen_bars);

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
                let lp_info = [vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: res.prev_luma[0].view,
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
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&lp_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set_scatter)
                        .dst_binding(3)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&keys_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(set_scatter)
                        .dst_binding(4)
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
                        alpha: eff_alpha,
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

                // Batch `warp_pyr[0]` -> SHADER_READ_ONLY_OPTIMAL + `out_scene` -> GENERAL.
                let pre_resolve_bars = [
                    make_image_barrier(
                        res.warp_pyr[0].image,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_WRITE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_READ,
                    ),
                    make_image_barrier(
                        out_scene_image,
                        out_old_layout,
                        vk::ImageLayout::GENERAL,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_WRITE,
                    ),
                ];
                cmd_image_barriers(&self.device, cmd, &pre_resolve_bars);
                res.warp_pyr_layouts[0] = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            } else {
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
            }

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
                res.dummy_float.view
            });
            let flow_b_info = ro(if res.flow_bwd_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                res.flow_bwd.view
            } else {
                res.dummy_float.view
            });
            let flow_f_info = ro(if res.flow_fwd_layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL {
                res.flow_fwd.view
            } else {
                res.dummy_float.view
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
                alpha: alpha_clamped,
                flags,
                fps_quality: quality_clamped,
                _pad: [0; 5],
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
        /// If `ofa_views` is `Some((ofa_bwd_view, ofa_fwd_view))` (both `R16G16_S10_5_NV` /
        /// `R16G16_SINT` in `VK_IMAGE_LAYOUT_GENERAL`), runs hardware OFA-direct L0 refinement
        /// skipping coarse software levels `l=4..1`.
        pub fn record_interpolate(
            &mut self,
            cmd: vk::CommandBuffer,
            prev_scene: &VulkanTexture,
            curr_scene: &VulkanTexture,
            ofa_views: Option<(vk::ImageView, vk::ImageView)>,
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
            let l0_size = self.ensure_resources(w, h, hdr)?.pyr_sizes[0];
            let ofa_scale = ofa_s10_5_scale(w, h, l0_size);
            let ofa_direct = ofa_views.is_some();

            self.build_luma_pyramid(cmd, prev_scene.view, [prev_scene.width, prev_scene.height], hdr, true);
            self.build_luma_pyramid(cmd, curr_scene.view, [curr_scene.width, curr_scene.height], hdr, false);
            let _ = self.record_scene_cut(cmd, false, false);
            self.estimate_flow_direction(cmd, ofa_views, ofa_scale, ofa_direct, false);
            self.estimate_flow_direction(cmd, ofa_views, ofa_scale, ofa_direct, true);

            if ofa_views.is_some() {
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
                1.0,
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

            let pre_bars = [
                make_image_barrier(
                    curr_scene.image,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                ),
                make_image_barrier(
                    res.prev_scene.image,
                    res.prev_scene_layout,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                ),
            ];
            cmd_image_barriers(&self.device, cmd, &pre_bars);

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

            let post_bars = [
                make_image_barrier(
                    curr_scene.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                ),
                make_image_barrier(
                    res.prev_scene.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                ),
            ];
            cmd_image_barriers(&self.device, cmd, &post_bars);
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
            MVFG_ENGINE_LIVE_COUNT.fetch_sub(1, Release);
            self.ofa = None;
            self.retired_ofa.clear();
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

    /// Result of `prepare_ofa_copy`: indicates whether the caller must submit the
    /// current Graphics CB (`copy_seq`) and dispatch hardware OFA on `Fam 5` before
    /// recording `begin_frame_gen` onto a fresh Graphics CB.
    pub(crate) enum OfaCopyPlan {
        /// OFA split submission is not needed this frame (MVFG off, first history-seeding
        /// frame, or hardware OFA disabled/unavailable -> compute fallback on same CB).
        NotNeeded,
        /// `curr_scene -> ofa.inputs[curr_idx]` was recorded onto `rec`. Caller must submit
        /// `rec` waiting on `prev_ofa_wait` (if `Some`), track staging/uploads against the
        /// returned `copy_seq`, then invoke `dispatch_ofa(..., copy_seq)`.
        SubmitCopy {
            prev_ofa_wait: Option<TimelineWait>,
        },
    }

    fn apply_adaptive_gate_tick(eng: &mut MvfgEngine) -> AdaptiveGateDecision {
        eng.frame_counter = eng.frame_counter.saturating_add(1);
        // Sync live threshold updates (e.g. from Wave 7B in-game F1 menu).
        eng.gate.set_min_fps(min_fps_threshold());
        // CRITICAL: always update real-frame cadence EMA even while bypassed or on scene cut,
        // else `ema_interval_us` freezes below `min_fps` and the adaptive gate never re-opens.
        eng.pacer.on_real_frame(Instant::now());
        let dec = eng.gate.update(eng.pacer.native_fps());
        eng.frame_bypassed = dec.bypassed;
        eng.frame_fps_quality = dec.fps_quality;
        MVFG_GATE_ACTIVE.store(dec.bypassed, Relaxed);
        if dec.transitioned {
            eng.ofa_frame_ready = false;
            eng.last_pair_used_ofa = false;
            eng.pending_cut_slot = None;
            if let Some(r) = eng.res.as_mut() {
                r.history_valid = false;
                r.pair_prepared = false;
            }
            // Fix B1: keep the live `VkOpticalFlowSessionNV` alive across bypass transitions
            // instead of destroying & recreating it under tight VRAM.
            if let Some(ofa) = eng.ofa.as_mut() {
                ofa.input_initialized = [false, false];
                ofa.disable_hints_next = true;
            }
            tracing::info!(
                bypassed = dec.bypassed,
                native_fps = format_args!("{:.1}", eng.pacer.native_fps()),
                min_fps = eng.gate.min_fps(),
                "[victory-vulkan] MVFG adaptive gate transition"
            );
        }
        if dec.bypassed {
            MVFG_BYPASS_FRAMES.fetch_add(1, Relaxed);
        }
        dec
    }

    /// Updates real-frame EMA cadence & adaptive gate on real presents that have no 3D
    /// `base_tex` (e.g. pure overlay / clear frames) so `ema_interval_us` never stalls.
    pub(crate) fn on_real_frame_no_mvfg(mvfg_mu: &Mutex<Option<MvfgEngine>>) {
        if active_mode() == MvfgMode::Off || MVFG_GIVEN_UP.load(Relaxed) {
            return;
        }
        let mut guard = mvfg_mu.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(eng) = guard.as_mut() {
            let _ = apply_adaptive_gate_tick(eng);
        }
    }

    /// Step 0 of the HUD-less present hook (Hardware Bidirectional OFA `Fam 5` chaining):
    /// - Reclaims completed retired resources & OFA sessions (`done_seq >= retire_seq`).
    /// - Harvests completed 4-slot async scene-cut telemetry (arming OFA hint reset on cuts).
    /// - Unconditionally updates `MvfgPacer::on_real_frame` and evaluates the hybrid adaptive
    ///   low-FPS gate (`VICTORY_VK_MVFG_MIN_FPS`).
    /// - Lazy-initializes `MvfgResources` and `OfaState`.
    /// - On Frame 1 (`!history_valid`), populates `ofa.inputs[0]` inline on `rec` and returns
    ///   `OfaCopyPlan::NotNeeded` (zero extra submission!).
    /// - On Frame 2+ when hardware OFA is live and `prev_idx` is initialized, copies
    ///   `curr_scene -> ofa.inputs[curr_idx]` onto `rec` and returns `OfaCopyPlan::SubmitCopy`
    ///   so `Fam 0 copy -> Fam 5 OFA -> Fam 0 MVFG` chains via timeline semaphores with ZERO CPU wait!
    pub(crate) fn prepare_ofa_copy(
        dev: &Arc<VulkanDevice>,
        mvfg_mu: &Mutex<Option<MvfgEngine>>,
        rec: &mut CommandRecorder<'_>,
        curr_scene: &VulkanTexture,
        completed_seq: u64,
        gfx_timeline_sem: vk::Semaphore,
        mode: MvfgMode,
    ) -> OfaCopyPlan {
        if mode == MvfgMode::Off || MVFG_GIVEN_UP.load(Relaxed) {
            return OfaCopyPlan::NotNeeded;
        }

        let mut guard = mvfg_mu.lock().unwrap_or_else(|e| e.into_inner());
        let Some(eng) = ensure_engine(dev, &mut guard) else {
            return OfaCopyPlan::NotNeeded;
        };

        eng.sync_mode_gen();
        eng.reclaim_retired(completed_seq);
        eng.ofa_frame_ready = false;

        let saw_cut = eng
            .cut_readback
            .as_mut()
            .is_some_and(|rb| rb.harvest(completed_seq));

        let dec = apply_adaptive_gate_tick(eng);
        if dec.bypassed {
            return OfaCopyPlan::NotNeeded;
        }

        if curr_scene.kind != TextureKind::Tex2D
            || curr_scene.width < 32
            || curr_scene.height < 32
            || !curr_scene.usage.contains(vk::ImageUsageFlags::TRANSFER_SRC)
        {
            return OfaCopyPlan::NotNeeded;
        }

        let w = curr_scene.width;
        let h = curr_scene.height;
        let hdr = is_linear_hdr_format(curr_scene.format);
        if let Err(e) = eng.ensure_resources(w, h, hdr) {
            tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan] MVFG resource allocation failed");
            return OfaCopyPlan::NotNeeded;
        }

        let has_history = eng.res.as_ref().is_some_and(|r| r.history_valid);
        let Some(ofa) = eng.ensure_ofa(w, h, gfx_timeline_sem) else {
            return OfaCopyPlan::NotNeeded;
        };
        if saw_cut {
            ofa.disable_hints_next = true;
        }

        let curr_idx = ofa.curr_idx;
        let prev_idx = curr_idx ^ 1;
        let cmd = rec.raw();
        let had_prior_work = ofa.last_gen_seq > 0 || ofa.last_ofa_seq > 0;

        if !has_history || !ofa.input_initialized[prev_idx] {
            // Reset input validity BEFORE `wait_host` so a rare timeout after an HDR toggle
            // or history reset can never leave stale pre-reset `input_initialized` flags set.
            if !has_history {
                ofa.input_initialized = [false, false];
                ofa.disable_hints_next = true;
            }
            // Fix B1: keep `OfaState` alive across bypass transitions, HDR/history resets, and
            // frame aborts. Synchronize against any still-in-flight `Fam 5` OFA execution
            // (0 µs when already completed after >= 3 bypass frames; < 0.5 ms worst case)
            // before overwriting `ofa.inputs[curr_idx]`.
            if ofa.last_ofa_seq > 0
                && ofa.engine.completed_value().unwrap_or(0) < ofa.last_ofa_seq
                && let Err(e) = ofa.engine.wait_host(ofa.last_ofa_seq, 50_000_000)
            {
                tracing::warn!(
                    error = %format!("{e:#}"),
                    last_ofa_seq = ofa.last_ofa_seq,
                    "[victory-vulkan] OFA inline re-seed wait timed out; deferring to next frame"
                );
                return OfaCopyPlan::NotNeeded;
            }
            if had_prior_work {
                // Ensure prior Fam 0 compute/transfer work touching OFA resources finishes
                // before the inline re-seed copy (zero Fam 0 / Fam 5 WAR race).
                let mem_bar = [vk::MemoryBarrier2::default()
                    .src_stage_mask(
                        vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
                    )
                    .src_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
                let dep = vk::DependencyInfo::default().memory_barriers(&mem_bar);
                unsafe { dev.device.cmd_pipeline_barrier2(cmd, &dep) };
            }
            // Frame 1 (or right after resize/bypass/abort): seed `ofa.inputs[curr_idx]` inline in
            // the real frame's CB alongside `prev_scene` / `prev_luma` (zero extra submit).
            MvfgEngine::record_copy_to_ofa_input(
                dev,
                cmd,
                curr_scene,
                &ofa.inputs[curr_idx],
                ofa.input_initialized[curr_idx],
                had_prior_work,
            );
            ofa.input_initialized[curr_idx] = true;
            ofa.curr_idx ^= 1;
            ofa.disable_hints_next = true;
            ofa.inline_seeded_this_frame = true;
            rec.invalidate_external_bindings();
            return OfaCopyPlan::NotNeeded;
        }

        // Execution barrier ensuring prior `gen_seq` compute reads of OFA flow outputs and
        // any prior OFA input writes on Fam 0 complete before `copy_seq` signals Fam 5.
        let mem_bar = [vk::MemoryBarrier2::default()
            .src_stage_mask(
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
            )
            .src_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
        let dep = vk::DependencyInfo::default().memory_barriers(&mem_bar);
        unsafe { dev.device.cmd_pipeline_barrier2(cmd, &dep) };

        MvfgEngine::record_copy_to_ofa_input(
            dev,
            cmd,
            curr_scene,
            &ofa.inputs[curr_idx],
            ofa.input_initialized[curr_idx],
            had_prior_work,
        );
        ofa.input_initialized[curr_idx] = true;
        rec.invalidate_external_bindings();

        let prev_ofa_wait = (ofa.last_ofa_seq > 0)
            .then(|| ofa.engine.timeline_wait(ofa.last_ofa_seq, vk::PipelineStageFlags2::TRANSFER));
        OfaCopyPlan::SubmitCopy { prev_ofa_wait }
    }

    /// Dispatches hardware bidirectional `VK_NV_optical_flow` on dedicated `Fam 5` waiting
    /// in hardware on `copy_seq` (and prior `last_gen_seq`) with ZERO CPU stall.
    /// Returns `(Option<TimelineWait>, ofa_host_wait_us)` where `ofa_host_wait_us` is the
    /// elapsed host wait inside `ofa.execute` (split out of `vk_present_us` into `vk_wait_present_us`).
    /// On error, retires OFA cleanly and returns `None` so `begin_frame_gen` falls back
    /// transparently to the software compute pyramid on the very same frame.
    pub(crate) fn dispatch_ofa(
        mvfg_mu: &Mutex<Option<MvfgEngine>>,
        gfx_timeline_sem: vk::Semaphore,
        copy_seq: u64,
    ) -> (Option<TimelineWait>, u64) {
        let mut guard = mvfg_mu.lock().unwrap_or_else(|e| e.into_inner());
        let Some(eng) = guard.as_mut() else {
            return (None, 0);
        };
        eng.last_used_seq = eng.last_used_seq.max(copy_seq);
        let Some(ofa) = eng.ofa.as_mut() else {
            return (None, 0);
        };

        let curr_idx = ofa.curr_idx;
        let prev_idx = curr_idx ^ 1;
        let prev_view = ofa.inputs[prev_idx].view;
        let curr_view = ofa.inputs[curr_idx].view;
        let disable_hints = ofa.disable_hints_next;

        // `copy_seq` is strictly monotonic after `last_gen_seq` on `gfx_timeline_sem` and
        // carries a COMPUTE_SHADER->TRANSFER barrier, so waiting on `copy_seq.max(last_gen_seq)`
        // guarantees both copy completion (RAW) and prior flow-read completion (WAR).
        let wait_seq = copy_seq.max(ofa.last_gen_seq);
        let waits = [TimelineWait::new(
            gfx_timeline_sem,
            wait_seq,
            vk::PipelineStageFlags2::OPTICAL_FLOW_NV,
        )];

        let exec_res = ofa.engine.execute(prev_view, curr_view, &waits, disable_hints);
        let host_wait_us = ofa.engine.take_last_host_wait_us();
        match exec_res {
            Ok(ofa_seq) => {
                ofa.last_ofa_seq = ofa_seq;
                ofa.disable_hints_next = false;
                ofa.curr_idx ^= 1;
                let wait = ofa
                    .engine
                    .timeline_wait(ofa_seq, vk::PipelineStageFlags2::COMPUTE_SHADER);
                eng.ofa_frame_ready = true;
                eng.ofa_retry.record_success();
                (Some(wait), host_wait_us)
            }
            Err(e) => {
                let (attempt, retry_after_frame) =
                    eng.ofa_retry.record_failure(eng.frame_counter);
                tracing::warn!(
                    error = %format!("{e:#}"),
                    attempt,
                    max_retries = OFA_MAX_TRANSIENT_RETRIES,
                    retry_after_frame,
                    "[victory-vulkan] hardware OFA execute failed; compute fallback until retry cooldown"
                );
                eng.ofa_frame_ready = false;
                eng.retire_ofa();
                (None, host_wait_us)
            }
        }
    }

    /// Step 1 of the HUD-less present hook:
    /// - When `VICTORY_VK_FRAMEGEN=0`: returns `0` immediately.
    /// - On first frame (or resolution change): seeds `prev_scene` / `prev_luma` history on
    ///   `rec` and returns `0` so the real frame presents normally.
    /// - On subsequent frames: builds `curr_luma`, runs GPU scene-cut detection + bidirectional
    ///   optical flow (hardware OFA-direct L0 refine when `Fam 5` OFA ran, else full compute
    ///   pyramid fallback), resolves interpolated frame 0 (`alpha = 0.5` for 2×, `1/3` for 3×),
    ///   applies matching NIS post-sharpening (`sharpen`) to eliminate 30 Hz flicker, and
    ///   composites the crisp live `over_tex` HUD on top into `acq` (left in
    ///   `COLOR_ATTACHMENT_OPTIMAL` so caller can record optional dual-frame snapshot +
    ///   `PRESENT_SRC_KHR` transition). Returns total generated frames (`1` for 2×, `2` for 3×).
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
        completed_seq: u64,
        mode: MvfgMode,
        mut sharpen: impl FnMut(&mut CommandRecorder<'_>, vk::ImageView, u32, u32, vk::Format) -> Option<vk::ImageView>,
    ) -> usize {
        if mode == MvfgMode::Off || MVFG_GIVEN_UP.load(Relaxed) {
            return 0;
        }
        if curr_scene.kind != TextureKind::Tex2D || curr_scene.width < 32 || curr_scene.height < 32 {
            return 0;
        }

        let (out_view, out_w, out_h, out_fmt, gen_count) = {
            let mut guard = mvfg_mu.lock().unwrap_or_else(|e| e.into_inner());
            let Some(eng) = ensure_engine(dev, &mut guard) else {
                return 0;
            };

            eng.sync_mode_gen();
            if eng.frame_bypassed {
                return 0;
            }

            eng.reclaim_retired(completed_seq);

            // Harvest any completed async scene-cut telemetry without stalling.
            if let Some(rb) = eng.cut_readback.as_mut()
                && rb.harvest(completed_seq)
                && let Some(ofa) = eng.ofa.as_mut()
            {
                ofa.disable_hints_next = true;
            }

            let w = curr_scene.width;
            let h = curr_scene.height;
            let hdr = is_linear_hdr_format(curr_scene.format);
            if let Err(e) = eng.ensure_resources(w, h, hdr) {
                tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan] MVFG resource allocation failed");
                return 0;
            }

            // First frame (or resolution change / post-bypass re-entry): seed history from
            // curr_scene and present real frame. (`on_real_frame` already ran in `prepare_ofa_copy`.)
            let has_history = eng.res.as_ref().is_some_and(|r| r.history_valid);
            if !has_history {
                let cmd = rec.raw();
                eng.record_update_history(cmd, curr_scene, false);
                rec.invalidate_external_bindings();
                return 0;
            }

            let alphas = mode.alpha_schedule();
            let alpha0 = alphas[0];
            let l0_size = eng.res.as_ref().expect("resources live").pyr_sizes[0];

            // Silicon-verified VK_NV_optical_flow direction mapping with execute(prev=REF, curr=IN):
            // - flow_vector_image()          = curr(B) -> prev(A) = ofa_bwd (binding 4)
            // - backward_flow_vector_image() = prev(A) -> curr(B) = ofa_fwd (binding 5)
            let use_ofa = std::mem::take(&mut eng.ofa_frame_ready);
            let ofa_views = if use_ofa {
                eng.ofa.as_ref().and_then(|ofa| {
                    let bwd = ofa.engine.flow_vector_image().view;
                    let fwd = ofa.engine.backward_flow_vector_image()?.view;
                    Some((bwd, fwd))
                })
            } else {
                None
            };
            let ofa_direct = ofa_views.is_some();
            let ofa_scale = ofa_s10_5_scale(w, h, l0_size);
            eng.last_pair_used_ofa = ofa_direct;

            // Prepare luma pyramid, GPU scene-cut detector, and bidirectional flow ONCE per pair.
            let cut_slot = {
                let cmd = rec.raw();
                eng.build_luma_pyramid(cmd, curr_scene.view, [w, h], hdr, false);
                let slot = eng.record_scene_cut(cmd, false, true);
                eng.estimate_flow_direction(cmd, ofa_views, ofa_scale, ofa_direct, false);
                eng.estimate_flow_direction(cmd, ofa_views, ofa_scale, ofa_direct, true);
                slot
            };
            eng.pending_cut_slot = cut_slot;

            let (prev_view, out_img, out_view, out_old_layout, out_w, out_h, out_fmt) = {
                let r = eng.res.as_mut().expect("resources live");
                r.pair_prepared = true;
                (
                    r.prev_scene.view,
                    r.out_scene.image,
                    r.out_scene.view,
                    r.out_scene_layout,
                    r.out_scene.width,
                    r.out_scene.height,
                    r.out_scene.format,
                )
            };
            let fps_quality = eng.frame_fps_quality;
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
                    fps_quality,
                    false,
                );
            }
            if let Some(r) = eng.res.as_mut() {
                r.out_scene_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            }
            (out_view, out_w, out_h, out_fmt, alphas.len())
        };
        rec.invalidate_external_bindings();

        // Run matching NIS sharpening on `out_scene` (without bumping PRESENT_FRAME_COUNTER)
        // so generated and real frames have identical sharpness (zero 30 Hz flicker).
        let sharp_out_view = sharpen(rec, out_view, out_w, out_h, out_fmt);

        // HUD-less re-composite: crisp live `over_tex` overlaid on sharpened interpolated 3D scene.
        // Leaves `acq.image` in `COLOR_ATTACHMENT_OPTIMAL` for caller snapshot / PRESENT_SRC_KHR.
        comp.compose(
            rec,
            acq.view,
            acq.extent,
            sharp_out_view.or(Some(out_view)),
            base_rect,
            over_tex.map(|t| t.view),
            over_rect,
        );
        gen_count
    }

    /// Step 2 of the HUD-less present hook: presents generated frame 0 out-of-band (accurate
    /// `VK_NV_low_latency2` markers, ZERO `thread::sleep`!), records `gen_seq` for OFA WAR
    /// protection and 4-slot scene-cut readback, and updates telemetry counters.
    pub(crate) fn finish_gen_present(
        mvfg_mu: &Mutex<Option<MvfgEngine>>,
        sc: &mut VulkanSwapchain,
        acq: &AcquiredImage,
        gen_seq: u64,
    ) {
        let used_ofa = {
            let mut guard = mvfg_mu.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(eng) = guard.as_mut() {
                eng.last_used_seq = eng.last_used_seq.max(gen_seq);
                if let Some(ofa) = eng.ofa.as_mut() {
                    ofa.last_gen_seq = ofa.last_gen_seq.max(gen_seq);
                }
                if let Some(slot) = eng.pending_cut_slot.take()
                    && let Some(rb) = eng.cut_readback.as_mut()
                {
                    rb.mark_submitted(slot, gen_seq);
                }
                eng.last_pair_used_ofa
            } else {
                false
            }
        };
        record_present_mode(sc.present_mode());
        let _ = sc.present_out_of_band(acq.image_index, acq.render_finished);
        MVFG_GEN_FRAMES.fetch_add(1, Relaxed);
        if used_ofa {
            MVFG_OFA_FRAMES.fetch_add(1, Relaxed);
        }
        let mut guard = mvfg_mu.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(eng) = guard.as_mut() {
            eng.pacer.on_any_present(Instant::now());
            publish_pace_telemetry(&eng.pacer);
        }
    }

    /// Step 3 of the HUD-less present hook (3× mode only): generates, NIS-sharpens, HUD-less
    /// composites, and presents out-of-band remaining interpolated frames (`k = 1..gen_count`,
    /// e.g. `alpha = 2/3`) reusing the already-computed bidirectional optical flow with ZERO sleep.
    /// When `async_pacer` is `Some` and the swapchain has `>= 5` images, defers `gen1`'s
    /// `present_out_of_band` to `vk-present-pacer` at `+1/3` of the real-frame EMA interval.
    /// Returns `(ok, last_extra_seq, any_deferred)`.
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
        prev_gen_seq: u64,
        mode: MvfgMode,
        async_pacer: Option<&AsyncPresentPacer>,
        mut sharpen: impl FnMut(&mut CommandRecorder<'_>, vk::ImageView, u32, u32, vk::Format) -> Option<vk::ImageView>,
        mut finish_hud: impl FnMut(&mut CommandRecorder<'_>, vk::Image, vk::Extent2D),
    ) -> (bool, u64, bool) {
        if gen_count <= 1 {
            return (true, 0, false);
        }
        let alphas = mode.alpha_schedule();
        let over_view = over_tex.map(|t| t.view);
        let timeline_raw = ring.timeline_semaphore().as_raw();
        let mut last_extra_seq = 0u64;
        let mut anchor_seq = prev_gen_seq;
        let mut any_deferred = false;
        for &alpha in alphas.iter().skip(1) {
            let Ok(acq_k) = sc.acquire_next() else {
                return (false, last_extra_seq, any_deferred);
            };
            let Ok(mut rec_k) = ring.begin() else {
                return (false, last_extra_seq, any_deferred);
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
            let (out_view, out_w, out_h, out_fmt, used_ofa, target_delay_us) = {
                let mut guard = mvfg_mu.lock().unwrap_or_else(|e| e.into_inner());
                let Some(eng) = guard.as_mut() else {
                    return (false, last_extra_seq, any_deferred);
                };
                let Some(r) = eng.res.as_ref() else {
                    return (false, last_extra_seq, any_deferred);
                };
                let fps_quality = eng.frame_fps_quality;
                let delay_us = eng.pacer.async_target_delay_us(mode);
                let (prev_view, out_img, out_view, out_old_layout, out_w, out_h, out_fmt) = (
                    r.prev_scene.view,
                    r.out_scene.image,
                    r.out_scene.view,
                    r.out_scene_layout,
                    r.out_scene.width,
                    r.out_scene.height,
                    r.out_scene.format,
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
                        fps_quality,
                        false,
                    );
                }
                if let Some(r) = eng.res.as_mut() {
                    r.out_scene_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                }
                (out_view, out_w, out_h, out_fmt, eng.last_pair_used_ofa, delay_us)
            };
            rec_k.invalidate_external_bindings();
            let sharp_out_view = sharpen(&mut rec_k, out_view, out_w, out_h, out_fmt);
            comp.compose(
                &mut rec_k,
                acq_k.view,
                acq_k.extent,
                sharp_out_view.or(Some(out_view)),
                base_rect,
                over_view,
                over_rect,
            );
            finish_hud(&mut rec_k, acq_k.image, acq_k.extent);
            let Ok(extra_seq) = rec_k.submit_with_semaphores(
                Some((
                    acq_k.image_available,
                    vk::PipelineStageFlags2::TRANSFER
                        | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                )),
                Some((acq_k.render_finished, vk::PipelineStageFlags2::ALL_COMMANDS)),
            ) else {
                return (false, last_extra_seq, any_deferred);
            };
            last_extra_seq = last_extra_seq.max(extra_seq);
            let deferred_ok = if let Some(pacer) = async_pacer
                && sc.images.len() >= 5
            {
                pacer.enqueue(AsyncPresentJob {
                    image_index: acq_k.image_index,
                    render_finished_raw: acq_k.render_finished.as_raw(),
                    gfx_timeline_sem_raw: timeline_raw,
                    gen_seq: anchor_seq,
                    swapchain_gen: sc.generation(),
                    target_delay_us,
                    enqueued_at: Instant::now(),
                    is_gen: true,
                })
            } else {
                false
            };
            if deferred_ok {
                any_deferred = true;
            } else {
                let _ = sc.present_out_of_band(acq_k.image_index, acq_k.render_finished);
            }
            anchor_seq = extra_seq;
            MVFG_GEN_FRAMES.fetch_add(1, Relaxed);
            if used_ofa {
                MVFG_OFA_FRAMES.fetch_add(1, Relaxed);
            }
            let mut guard = mvfg_mu.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(eng) = guard.as_mut() {
                eng.last_used_seq = eng.last_used_seq.max(extra_seq);
                if let Some(ofa) = eng.ofa.as_mut() {
                    ofa.last_gen_seq = ofa.last_gen_seq.max(extra_seq);
                }
                if !deferred_ok {
                    eng.pacer.on_any_present(Instant::now());
                    publish_pace_telemetry(&eng.pacer);
                }
            }
        }
        (true, last_extra_seq, any_deferred)
    }

    /// Returns the target async pacing delay (in µs) for the active MVFG mode based on the
    /// smoothed real-frame interval EMA.
    pub(crate) fn async_target_delay_us(
        mvfg_mu: &Mutex<Option<MvfgEngine>>,
        mode: MvfgMode,
    ) -> u64 {
        if mode == MvfgMode::Off {
            return 0;
        }
        let guard = mvfg_mu.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .map_or(8_333, |eng| eng.pacer.async_target_delay_us(mode))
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

    /// Records completion metadata for the real-frame present: updates `last_used_seq` (and
    /// initial OFA `last_gen_seq` on Frame 1), active swapchain present mode, and — when
    /// `record_pace_now == true` (synchronous present) — cadence telemetry (`pace_ms`).
    /// When deferred to `AsyncPresentPacer`, pass `record_pace_now = false` so `on_any_present`
    /// is recorded at the exact moment `vk-present-pacer` invokes `vkQueuePresentKHR`.
    pub(crate) fn on_real_present(
        mvfg_mu: &Mutex<Option<MvfgEngine>>,
        present_seq: u64,
        present_mode: vk::PresentModeKHR,
        record_pace_now: bool,
    ) {
        record_present_mode(present_mode);
        // Fast-path skip ONLY when no `MvfgEngine` exists (0 lock overhead when MVFG has never
        // been initialized). Whenever an engine is live, ALWAYS record `last_used_seq` and
        // `ofa.last_gen_seq` even if `set_active_mode(Off)` raced mid-frame!
        if MVFG_ENGINE_LIVE_COUNT.load(Acquire) == 0 {
            return;
        }
        let mut guard = mvfg_mu.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(eng) = guard.as_mut() {
            eng.last_used_seq = eng.last_used_seq.max(present_seq);
            if let Some(ofa) = eng.ofa.as_mut()
                && (ofa.last_gen_seq == 0 || std::mem::take(&mut ofa.inline_seeded_this_frame))
            {
                // Frame 1 or inline re-seed populated `ofa.inputs[...]` inline in `present_seq`.
                ofa.last_gen_seq = ofa.last_gen_seq.max(present_seq);
            }
            if record_pace_now {
                eng.pacer.on_any_present(Instant::now());
                publish_pace_telemetry(&eng.pacer);
            }
        }
    }

    /// Resets MVFG temporal history and marks live `OfaState` inputs uninitialized after an
    /// aborted mid-frame present (e.g. swapchain resize / Alt-Tab / submit error) while keeping
    /// the live `VkOpticalFlowSessionNV` intact (Fix B1).
    pub(crate) fn on_frame_aborted(mvfg_mu: &Mutex<Option<MvfgEngine>>) {
        if MVFG_ENGINE_LIVE_COUNT.load(Acquire) == 0 {
            return;
        }
        let mut guard = mvfg_mu.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(eng) = guard.as_mut() {
            eng.ofa_frame_ready = false;
            eng.last_pair_used_ofa = false;
            eng.pending_cut_slot = None;
            if let Some(r) = eng.res.as_mut() {
                r.history_valid = false;
                r.pair_prepared = false;
            }
            if let Some(ofa) = eng.ofa.as_mut() {
                ofa.input_initialized = [false, false];
                ofa.disable_hints_next = true;
                ofa.inline_seeded_this_frame = false;
            }
        }
    }
}

#[cfg(feature = "vulkan")]
pub use vk_impl::MvfgEngine;
#[cfg(feature = "vulkan")]
pub(crate) use vk_impl::{
    OfaCopyPlan, async_target_delay_us, begin_frame_gen, dispatch_ofa, finish_gen_present,
    on_frame_aborted, on_real_frame_no_mvfg, on_real_present, prepare_ofa_copy, prepare_real_frame,
    present_extra_gen_frames, spawn_async_present_pacer,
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

        // Same-room shot/reverse-shot cut (Counselor <-> Lucia): identical average room
        // brightness (mean_shift == 0) and metric (~0.10 < 0.14), but >50% of coarse cells
        // change by |da| > 0.08 -> triggers cut cleanly via changed-cell ratio!
        let mut curr_reverse_shot = prev.clone();
        for i in 0..300 {
            let delta = if i % 2 == 0 { 0.10 } else { -0.10 };
            curr_reverse_shot[i][0] += delta;
        }
        let (rev_cut, rev_metric) =
            evaluate_scene_cut(&prev, &curr_reverse_shot, DEFAULT_CUT_THRESH, false);
        assert!(
            rev_cut,
            "same-room shot/reverse-shot (>50% changed cells) must trigger cut (metric={rev_metric})"
        );
        assert!(rev_metric < DEFAULT_CUT_THRESH);

        // Global brightness / flash shift (mean_shift > 0.10) triggers cut even with low grad delta.
        let curr_flash = vec![[0.52f32, 0.15]; 510];
        let (flash_cut, _) = evaluate_scene_cut(&prev, &curr_flash, DEFAULT_CUT_THRESH, false);
        assert!(flash_cut, "global mean_shift > 0.10 must trigger cut");

        // Explicit force_cut always returns true even for identical frames.
        let (forced, _) = evaluate_scene_cut(&prev, &prev, DEFAULT_CUT_THRESH, true);
        assert!(forced);
    }

    #[test]
    fn ofa_s10_5_scale_and_direction_convention() {
        // 1920x1080 -> 480x270 L0 grid: S10.5 (1/32 px) / 4 px/cell = 1/128 exactly.
        let l0 = compute_pyramid_sizes(1920, 1080)[0];
        let scale = ofa_s10_5_scale(1920, 1080, l0);
        assert!((scale[0] - OFA_S10_5_L0_SCALE).abs() < 1e-7);
        assert!((scale[1] - OFA_S10_5_L0_SCALE).abs() < 1e-7);
        assert!((OfaFlowConfig::default().scale[0] - (1.0 / 128.0)).abs() < 1e-7);

        // Silicon-verified RTX 3070 Ti convention (object shifts +16 full-res px right, A -> B):
        // - FLOW_VECTOR (curr B -> prev A, ofa_bwd): -16 px = -512 in S10.5 -> -4.0 L0 cells.
        // - BACKWARD_FLOW_VECTOR (prev A -> curr B, ofa_fwd): +16 px = +512 in S10.5 -> +4.0 L0 cells.
        let bwd_l0 = decode_ofa_s10_5_to_l0(-512, 0, scale, false);
        let fwd_l0 = decode_ofa_s10_5_to_l0(512, 0, scale, false);
        assert!((bwd_l0[0] - (-4.0)).abs() < 1e-5);
        assert!((fwd_l0[0] - 4.0).abs() < 1e-5);
        // Verify resolve midpoint consistency at alpha = 0.5:
        // pixel at x_mid = 108 (27 cells), m = bwd_l0 * 4 = -16 px -> qA = 100, qB = 116;
        // mA = -fwd_l0 = -4.0 -> fb_err = |mA - bwd_l0| = 0.0!
        let fb_err = ((-fwd_l0[0]) - bwd_l0[0]).abs();
        assert!(fb_err < 1e-6);

        // Optional sign inversion flips cleanly.
        let inv = decode_ofa_s10_5_to_l0(256, -128, scale, true);
        assert!((inv[0] - (-2.0)).abs() < 1e-5);
        assert!((inv[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn cut_readback_ring_four_slots_and_pending_guard() {
        let mut ring = CutReadbackSlots::default();
        assert_eq!(CUT_READBACK_SLOTS, 4);
        assert_eq!(ring.pending_count(), 0);

        // Acquire and submit all 4 slots in flight.
        for i in 0..4usize {
            let slot = ring.acquire_slot().expect("free slot available");
            assert_eq!(slot, i);
            ring.mark_submitted(slot, (i as u64 + 1) * 10);
        }
        assert_eq!(ring.pending_count(), 4);

        // 5th acquire while all 4 are pending MUST return None (no overwrite hazard!).
        assert_eq!(ring.acquire_slot(), None);

        // Harvesting up to seq=25 frees slots 0 (seq=10) and 1 (seq=20), keeps 2 & 3 pending.
        let mut done = Vec::new();
        ring.harvest(25, |s| done.push(s));
        assert_eq!(done, vec![0, 1]);
        assert_eq!(ring.pending_count(), 2);

        // Acquiring now reuses freed slots 0 and 1, skipping still-pending slots 2 and 3.
        let s0 = ring.acquire_slot().expect("slot 0 freed");
        assert_eq!(s0, 0);
        ring.mark_submitted(s0, 50);
        let s1 = ring.acquire_slot().expect("slot 1 freed");
        assert_eq!(s1, 1);
        ring.mark_submitted(s1, 60);
        assert_eq!(ring.acquire_slot(), None);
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

        // Output cadence percentile measurement (60 Hz = 16.67 ms per presented frame).
        assert_eq!(pacer.pace_p50_p95_ms(), (0.0, 0.0));
        let mut t = t0;
        pacer.on_any_present(t);
        for i in 1..=40u64 {
            let step_us = if i % 13 == 0 { 22_000 } else { 16_667 };
            t += Duration::from_micros(step_us);
            pacer.on_any_present(t);
        }
        let (p50, p95) = pacer.pace_p50_p95_ms();
        assert!((p50 - 16.667).abs() < 0.2, "p50={p50}");
        assert!(p95 >= 21.5 && p95 <= 22.5, "p95={p95}");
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
            ofa_frames: 42,
            bypass_frames: 0,
            gate_active: false,
            present_mode: "fifo_relaxed",
            pace_p50_ms: 0.0,
            pace_p95_ms: 0.0,
        });
        assert_eq!(s, "2x,gen=42,ofa=42,cuts=3,bypass=0,pm=fifo_relaxed");

        let s_paced = format_telemetry(MvfgTelemetry {
            mode: MvfgMode::X2,
            generated_frames: 42,
            scene_cuts: 3,
            ofa_frames: 42,
            bypass_frames: 5,
            gate_active: false,
            present_mode: "fifo_relaxed",
            pace_p50_ms: 16.7,
            pace_p95_ms: 17.4,
        });
        assert_eq!(
            s_paced,
            "2x,gen=42,ofa=42,cuts=3,bypass=5,pm=fifo_relaxed,pace_ms=16.7/17.4"
        );

        let s_bypass = format_telemetry(MvfgTelemetry {
            mode: MvfgMode::X2,
            generated_frames: 42,
            scene_cuts: 3,
            ofa_frames: 42,
            bypass_frames: 12,
            gate_active: true,
            present_mode: "fifo",
            pace_p50_ms: 75.0,
            pace_p95_ms: 82.0,
        });
        assert_eq!(
            s_bypass,
            "2x,gen=42,ofa=42,cuts=3,bypass=12(active),pm=fifo,pace_ms=75.0/82.0"
        );

        let off = format_telemetry(MvfgTelemetry {
            mode: MvfgMode::Off,
            generated_frames: 0,
            scene_cuts: 0,
            ofa_frames: 0,
            bypass_frames: 0,
            gate_active: false,
            present_mode: "immediate",
            pace_p50_ms: 0.0,
            pace_p95_ms: 0.0,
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

    #[test]
    fn adaptive_gate_soft_ramp_hysteresis_and_pacer_recovery() {
        assert!((parse_min_fps(None) - DEFAULT_MIN_FPS).abs() < 1e-6);
        assert_eq!(parse_min_fps(Some("0")), 0.0);
        assert_eq!(parse_min_fps(Some("off")), 0.0);
        assert_eq!(parse_min_fps(Some("false")), 0.0);
        assert!((parse_min_fps(Some("18.5")) - 18.5).abs() < 1e-6);
        assert!((parse_min_fps(Some("3.0")) - 6.5).abs() < 1e-6);
        assert!((parse_min_fps(Some("bogus")) - DEFAULT_MIN_FPS).abs() < 1e-6);

        assert!(parse_async_pacer_enabled(None));
        assert!(parse_async_pacer_enabled(Some("1")));
        assert!(parse_async_pacer_enabled(Some("true")));
        assert!(!parse_async_pacer_enabled(Some("0")));
        assert!(!parse_async_pacer_enabled(Some("false")));
        assert!(!parse_async_pacer_enabled(Some("off")));

        // `min_fps = 0.0` completely disables gate even at extreme low FPS.
        let mut disabled = MvfgAdaptiveGate::new(0.0);
        for _ in 0..32 {
            let d = disabled.update(5.0);
            assert!(!d.bypassed);
            assert!(!d.transitioned);
            assert!((d.fps_quality - 1.0).abs() < 1e-6);
        }

        // Default gate (`min_fps = 16.0`): warmup frames never prematurely lock out.
        let mut gate = MvfgAdaptiveGate::new(DEFAULT_MIN_FPS);
        for _ in 0..ADAPTIVE_GATE_WARMUP_FRAMES {
            let d = gate.update(10.0);
            assert!(!d.bypassed);
            assert!(!d.transitioned);
            assert!((d.fps_quality - 1.0).abs() < 1e-6);
        }

        // Soft ramp across `[14.0 .. 18.0]` FPS (`effective_alpha` pulls smoothly to 1.0).
        let d18 = gate.update(18.0);
        assert!(!d18.bypassed && (d18.fps_quality - 1.0).abs() < 1e-6);
        assert!((effective_alpha(0.5, d18.fps_quality) - 0.5).abs() < 1e-6);

        let d16 = gate.update(16.0);
        assert!(!d16.bypassed && (d16.fps_quality - 0.5).abs() < 1e-6);
        assert!((effective_alpha(0.5, d16.fps_quality) - 0.75).abs() < 1e-6);

        let d15 = gate.update(15.0);
        assert!(!d15.bypassed && (d15.fps_quality - 0.25).abs() < 1e-6);
        assert!((effective_alpha(0.5, d15.fps_quality) - 0.875).abs() < 1e-6);

        let d14 = gate.update(14.0);
        assert!(!d14.bypassed && d14.fps_quality.abs() < 1e-6);
        assert!((effective_alpha(0.5, d14.fps_quality) - 1.0).abs() < 1e-6);

        // Hysteresis enter: 2 frames < 14.0 do NOT bypass, and a >= 14.0 frame resets streak.
        assert!(!gate.update(13.0).bypassed);
        assert!(!gate.update(13.0).bypassed);
        assert!(!gate.update(14.5).bypassed);
        assert!(!gate.update(13.2).bypassed);
        assert!(!gate.update(13.2).bypassed);
        // 3rd consecutive frame < 14.0 enters bypass!
        let enter = gate.update(13.2);
        assert!(enter.bypassed);
        assert!(enter.transitioned);
        assert_eq!(enter.fps_quality, 0.0);
        assert!(gate.is_bypassed());
        assert_eq!(gate.bypass_frames(), 1);

        // Stay bypassed below exit threshold (`18.5`) and for first 3 frames above `18.5`.
        let still = gate.update(18.2);
        assert!(still.bypassed && !still.transitioned);
        for _ in 0..3 {
            let d = gate.update(19.0);
            assert!(d.bypassed && !d.transitioned);
        }
        // Dip below 18.5 resets high_streak.
        assert!(gate.update(18.0).bypassed);
        for _ in 0..3 {
            assert!(gate.update(20.0).bypassed);
        }
        // 4th consecutive frame > 18.5 exits bypass!
        let exit = gate.update(20.0);
        assert!(!exit.bypassed);
        assert!(exit.transitioned);
        assert!((exit.fps_quality - 1.0).abs() < 1e-6);
        assert!(!gate.is_bypassed());

        // Coupled with `MvfgPacer::on_real_frame`: verify continuing to tick `on_real_frame`
        // while bypassed lets EMA climb back above 18.5 FPS and re-open the gate!
        let mut pacer = MvfgPacer::new();
        let mut gate2 = MvfgAdaptiveGate::new(16.0);
        let mut t = Instant::now();
        pacer.on_real_frame(t);
        for _ in 0..25 {
            t += Duration::from_micros(83_333); // 12 FPS
            pacer.on_real_frame(t);
            let _ = gate2.update(pacer.native_fps());
        }
        assert!(gate2.is_bypassed(), "12 FPS sustained dip must engage bypass");
        assert!(gate2.bypass_frames() > 0);
        // Recover to 25 FPS while bypassed (pacer MUST keep updating!).
        let mut reopened = false;
        for _ in 0..25 {
            t += Duration::from_micros(40_000); // 25 FPS
            pacer.on_real_frame(t);
            let d = gate2.update(pacer.native_fps());
            if d.transitioned && !d.bypassed {
                reopened = true;
                break;
            }
        }
        assert!(reopened, "gate must reopen once native FPS recovers to 25 FPS");
        assert!(!gate2.is_bypassed());
    }

    #[test]
    fn resolve_params_layout_and_fps_quality_encoding() {
        assert_eq!(std::mem::size_of::<ResolveParams>(), 48);
        assert_eq!(std::mem::offset_of!(ResolveParams, osz), 0);
        assert_eq!(std::mem::offset_of!(ResolveParams, fsz), 8);
        assert_eq!(std::mem::offset_of!(ResolveParams, alpha), 16);
        assert_eq!(std::mem::offset_of!(ResolveParams, flags), 20);
        assert_eq!(std::mem::offset_of!(ResolveParams, fps_quality), 24);
        assert_eq!(std::mem::offset_of!(ResolveParams, _pad), 28);

        let def = ResolveParams::default();
        assert!((def.fps_quality - 1.0).abs() < 1e-6);

        let pc = ResolveParams {
            osz: [1920, 1080],
            fsz: [480, 270],
            alpha: 0.5,
            flags: MVFG_FLAG_HDR,
            fps_quality: 0.625,
            _pad: [0; 5],
        };
        let bytes: [u8; 48] = unsafe { std::mem::transmute(pc) };
        assert_eq!(&bytes[24..28], &0.625f32.to_le_bytes());
        assert_eq!(&bytes[16..20], &0.5f32.to_le_bytes());
        assert_eq!(&bytes[20..24], &MVFG_FLAG_HDR.to_le_bytes());
    }

    #[test]
    fn async_present_pacer_flush_ordering_and_generation_guard() {
        struct MockState {
            live_gen: AtomicU64,
            timeline_val: AtomicU64,
            next_outcome: Mutex<AsyncPresentOutcome>,
            presented: Mutex<Vec<(u32, u64, bool)>>,
            pace_callbacks: AtomicU64,
        }
        struct MockHooks(Arc<MockState>);
        impl PresentPacerHooks for MockHooks {
            fn is_timeline_reached(&self, _sem: u64, seq: u64) -> bool {
                self.0.timeline_val.load(Acquire) >= seq
            }
            fn wait_timeline_chunk(&self, _sem: u64, seq: u64, timeout_ns: u64) -> bool {
                let cap = Duration::from_nanos(timeout_ns).min(Duration::from_millis(2));
                std::thread::sleep(cap);
                self.0.timeline_val.load(Acquire) >= seq
            }
            fn execute_present(&self, job: &AsyncPresentJob) -> AsyncPresentOutcome {
                if self.0.live_gen.load(Acquire) != job.swapchain_gen {
                    return AsyncPresentOutcome::StaleDropped;
                }
                let out = *self.0.next_outcome.lock().unwrap();
                if matches!(out, AsyncPresentOutcome::Ok | AsyncPresentOutcome::Suboptimal) {
                    self.0
                        .presented
                        .lock()
                        .unwrap()
                        .push((job.image_index, job.swapchain_gen, job.is_gen));
                }
                out
            }
            fn on_presented(&self, _now: Instant) {
                self.0.pace_callbacks.fetch_add(1, Relaxed);
            }
        }

        let state = Arc::new(MockState {
            live_gen: AtomicU64::new(1),
            timeline_val: AtomicU64::new(100),
            next_outcome: Mutex::new(AsyncPresentOutcome::Ok),
            presented: Mutex::new(Vec::new()),
            pace_callbacks: AtomicU64::new(0),
        });
        let pacer = AsyncPresentPacer::spawn_with_hooks(MockHooks(Arc::clone(&state)))
            .expect("spawn mock vk-present-pacer");

        // 1. Strict FIFO ordering (`gen1` -> `real`) + instant `flush_all()` interruption!
        let t0 = Instant::now();
        assert!(pacer.enqueue(AsyncPresentJob {
            image_index: 1,
            render_finished_raw: 11,
            gfx_timeline_sem_raw: 1,
            gen_seq: 10,
            swapchain_gen: 1,
            target_delay_us: 250_000,
            enqueued_at: t0,
            is_gen: true,
        }));
        assert!(pacer.enqueue(AsyncPresentJob {
            image_index: 2,
            render_finished_raw: 22,
            gfx_timeline_sem_raw: 1,
            gen_seq: 11,
            swapchain_gen: 1,
            target_delay_us: 250_000,
            enqueued_at: t0,
            is_gen: false,
        }));
        pacer.flush_all();
        assert!(
            t0.elapsed() < Duration::from_millis(120),
            "flush_all must interrupt pacing sleep immediately"
        );
        assert_eq!(
            *state.presented.lock().unwrap(),
            vec![(1, 1, true), (2, 1, false)]
        );
        assert_eq!(state.pace_callbacks.load(Relaxed), 2);
        assert!(!pacer.take_needs_recreate());

        // 2. Stale `swapchain_gen` mismatch safely drops job without presenting!
        state.live_gen.store(2, Release);
        assert!(pacer.enqueue(AsyncPresentJob {
            image_index: 3,
            render_finished_raw: 33,
            gfx_timeline_sem_raw: 1,
            gen_seq: 12,
            swapchain_gen: 1, // stale!
            target_delay_us: 0,
            enqueued_at: Instant::now(),
            is_gen: false,
        }));
        pacer.flush_all();
        assert_eq!(
            *state.presented.lock().unwrap(),
            vec![(1, 1, true), (2, 1, false)],
            "stale swapchain_gen job must NEVER be presented"
        );
        assert_eq!(state.pace_callbacks.load(Relaxed), 2);
        assert!(!pacer.take_needs_recreate());

        // 3. `Suboptimal` sets `needs_recreate` and clears on read.
        *state.next_outcome.lock().unwrap() = AsyncPresentOutcome::Suboptimal;
        assert!(pacer.enqueue(AsyncPresentJob {
            image_index: 4,
            render_finished_raw: 44,
            gfx_timeline_sem_raw: 1,
            gen_seq: 13,
            swapchain_gen: 2,
            target_delay_us: 0,
            enqueued_at: Instant::now(),
            is_gen: false,
        }));
        pacer.flush_all();
        assert!(pacer.take_needs_recreate());
        assert!(!pacer.take_needs_recreate());
        assert_eq!(state.presented.lock().unwrap().last(), Some(&(4, 2, false)));

        // 4. `flush_all()` interrupts a slow `gen_seq` wait without stalling Frame N+1!
        *state.next_outcome.lock().unwrap() = AsyncPresentOutcome::Ok;
        let t_slow = Instant::now();
        assert!(pacer.enqueue(AsyncPresentJob {
            image_index: 5,
            render_finished_raw: 55,
            gfx_timeline_sem_raw: 1,
            gen_seq: 999_999, // never reached on mock timeline
            swapchain_gen: 2,
            target_delay_us: 250_000,
            enqueued_at: t_slow,
            is_gen: false,
        }));
        pacer.flush_all();
        assert!(
            t_slow.elapsed() < Duration::from_millis(120),
            "flush_all must interrupt gen_seq wait + sleep"
        );
        assert_eq!(state.presented.lock().unwrap().last(), Some(&(5, 2, false)));

        // 5. `cancel_all()` drops pending/sleeping job without presenting!
        let prev_len = state.presented.lock().unwrap().len();
        assert!(pacer.enqueue(AsyncPresentJob {
            image_index: 6,
            render_finished_raw: 66,
            gfx_timeline_sem_raw: 1,
            gen_seq: 999_999,
            swapchain_gen: 2,
            target_delay_us: 250_000,
            enqueued_at: Instant::now(),
            is_gen: false,
        }));
        pacer.cancel_all();
        assert_eq!(state.presented.lock().unwrap().len(), prev_len);

        pacer.shutdown_and_join();
    }

    #[test]
    fn ofa_retry_backoff_cap_and_resolution_reset() {
        assert_eq!(OfaRetryState::backoff_frames(0), 60);
        assert_eq!(OfaRetryState::backoff_frames(1), 120);
        assert_eq!(OfaRetryState::backoff_frames(2), 240);
        assert_eq!(OfaRetryState::backoff_frames(3), 480);
        assert_eq!(OfaRetryState::backoff_frames(4), 960);

        let mut retry = OfaRetryState::new();
        retry.on_resolution(1920, 1080);
        let mut frame = 100u64;
        assert!(retry.can_attempt(frame));

        // Initial attempt + 5 retries = 6 transient failures before exhaustion at (1920, 1080).
        let expected_delays = [60u64, 120, 240, 480, 960];
        for (i, &delay) in expected_delays.iter().enumerate() {
            let (attempts, retry_at) = retry.record_failure(frame);
            assert_eq!(attempts, (i as u32) + 1);
            assert_eq!(retry_at, frame + delay);
            assert!(!retry.can_attempt(retry_at - 1), "cooldown must block before retry_at");
            assert!(retry.can_attempt(retry_at), "retry #{} must unlock at exact retry_at", i + 1);
            frame = retry_at;
        }
        // 5th retry also fails -> attempts == 6 (> OFA_MAX_TRANSIENT_RETRIES) -> exhausted.
        let (attempts, _) = retry.record_failure(frame);
        assert_eq!(attempts, OFA_MAX_TRANSIENT_RETRIES + 1);
        assert!(!retry.can_attempt(u64::MAX / 2), "must stop retrying after max 5 retries");

        // Same resolution does NOT reset backoff.
        retry.on_resolution(1920, 1080);
        assert!(!retry.can_attempt(u64::MAX / 2));

        // Resolution change immediately resets attempt count & cooldown!
        retry.on_resolution(1280, 720);
        assert_eq!(retry.attempts, 0);
        assert_eq!(retry.retry_after_frame, 0);
        assert!(retry.can_attempt(frame));

        // Returning to 1920x1080 also resets cleanly, and `record_success` clears partial backoff.
        let _ = retry.record_failure(frame);
        assert!(!retry.can_attempt(frame + 1));
        retry.record_success();
        assert_eq!(retry.attempts, 0);
        assert_eq!(retry.retry_after_frame, 0);
        assert!(retry.can_attempt(frame + 1));
    }

    #[test]
    fn live_set_active_mode_and_min_fps_threshold_sync() {
        struct RestoreGuard {
            mode: MvfgMode,
            min_fps: f32,
        }
        impl Drop for RestoreGuard {
            fn drop(&mut self) {
                set_active_mode(self.mode);
                set_min_fps_threshold(self.min_fps);
            }
        }
        let _restore = RestoreGuard {
            mode: active_mode(),
            min_fps: min_fps_threshold(),
        };

        set_active_mode(MvfgMode::Off);
        let gen0 = active_mode_gen();
        // Redundant set to same mode must NOT bump generation.
        set_active_mode(MvfgMode::Off);
        assert_eq!(active_mode_gen(), gen0);

        set_active_mode(MvfgMode::X2);
        assert_eq!(active_mode(), MvfgMode::X2);
        assert_eq!(active_mode_gen(), gen0 + 1);

        set_active_mode(MvfgMode::X3);
        assert_eq!(active_mode(), MvfgMode::X3);
        assert_eq!(active_mode_gen(), gen0 + 2);

        set_active_mode(MvfgMode::Off);
        assert_eq!(active_mode(), MvfgMode::Off);
        assert_eq!(active_mode_gen(), gen0 + 3);

        // Live min-FPS updates clamp & sanitize identically to env parsing.
        set_min_fps_threshold(24.0);
        assert!((min_fps_threshold() - 24.0).abs() < 1e-6);
        set_min_fps_threshold(0.0);
        assert_eq!(min_fps_threshold(), 0.0);
        set_min_fps_threshold(-5.0);
        assert_eq!(min_fps_threshold(), 0.0);
        set_min_fps_threshold(f32::NAN);
        assert_eq!(min_fps_threshold(), 0.0);
        set_min_fps_threshold(3.0);
        assert!((min_fps_threshold() - 6.5).abs() < 1e-6);
        set_min_fps_threshold(500.0);
        assert!((min_fps_threshold() - 240.0).abs() < 1e-6);

        // `MvfgAdaptiveGate::set_min_fps` live-updates thresholds and exits bypass cleanly when set to 0.
        let mut gate = MvfgAdaptiveGate::new(16.0);
        for _ in 0..ADAPTIVE_GATE_WARMUP_FRAMES {
            let _ = gate.update(30.0);
        }
        for _ in 0..ADAPTIVE_GATE_ENTER_CONSEC {
            let _ = gate.update(10.0);
        }
        assert!(gate.is_bypassed());
        gate.set_min_fps(0.0);
        assert_eq!(gate.min_fps(), 0.0);
        let d = gate.update(10.0);
        assert!(!d.bypassed);
        assert!(d.transitioned, "disabling gate live while bypassed must signal transition");
        assert!(!gate.is_bypassed());

        // Raising threshold live takes effect on subsequent ticks.
        gate.set_min_fps(24.0);
        assert!((gate.min_fps() - 24.0).abs() < 1e-6);
        assert!(!gate.update(20.0).bypassed);
        assert!(!gate.update(20.0).bypassed);
        let enter2 = gate.update(20.0);
        assert!(enter2.bypassed && enter2.transitioned);
    }
}
