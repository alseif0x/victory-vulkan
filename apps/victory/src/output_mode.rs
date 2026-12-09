//! Custom output resolution (`VICTORY_RESOLUTION`), UI memory pool patching
//! (`+0x247AD45` Series S / `+0x247AD4A` Series X), internal render scaling
//! (`VICTORY_RENDER_SCALE` via `TEMPORAL_SCALE` `+0x28F_1E7E` and Series S
//! upscaler `SCALED_LOAD`), output plane sizing, and Bink movie skip env alias
//! (`VICTORY_SKIP_BINK` / `LARP_SKIP_BINK`).
//!
//! Ported from `larp-upstream` (`apps/larp/src/hooks.rs` +
//! `crates/larp-gpu/src/output_mode.rs`) for `RETAIL_BUILD`. When
//! `VICTORY_RESOLUTION` and `VICTORY_RENDER_SCALE` are unset, every function is
//! a strict no-op and default console behavior (`1920x1080` Series S,
//! `3840x2160` Series X, stock render scale) is preserved unchanged.

use std::sync::OnceLock;

use anyhow::{Context, Result, ensure};
use victory_loader::PreparedImage;

use super::native_1440p::{RETAIL_BUILD, same};

type Size = (u32, u32);
static SELECTED: OnceLock<Size> = OnceLock::new();
static MAX_IMPLICIT: OnceLock<Size> = OnceLock::new();

/// Sets an explicit present output size at launch.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn set_present_size(width: u32, height: u32) {
    if width != 0 && height != 0 {
        let _ = SELECTED.set((width, height));
    }
}

/// Caps implicit swapchain sizing (used when no explicit resolution was requested)
/// so a high-res UI overlay plane does not inflate a default Series S swapchain to 4K.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn set_default_present_cap(width: u32, height: u32) {
    if width != 0 && height != 0 {
        let _ = MAX_IMPLICIT.set((width, height));
    }
}

/// Resolves the output size for `scene` and `overlays` using the selected mode or implicit cap.
#[allow(dead_code)]
pub(super) fn for_planes(scene: Size, overlays: impl Iterator<Item = Size>) -> Size {
    resolve(SELECTED.get().copied(), MAX_IMPLICIT.get().copied(), scene, overlays)
}

fn resolve(
    selected: Option<Size>,
    cap: Option<Size>,
    scene: Size,
    overlays: impl Iterator<Item = Size>,
) -> Size {
    selected.unwrap_or_else(|| {
        let (w, h) = overlays.fold(scene, |(w, h), (x, y)| (w.max(x), h.max(y)));
        match cap {
            Some((cw, ch)) => (w.min(cw), h.min(ch)),
            None => (w, h),
        }
    })
}

/// Retail build 1.0.2.1 RVAs and stock fingerprints.
const UI_POOL_S: u32 = 0x0247_AD45; // mov eax, 0x05200000 (82 MiB)
const STOCK_UI_POOL_S: [u8; 5] = [0xB8, 0x00, 0x00, 0x20, 0x05];
const UI_POOL_X: u32 = 0x0247_AD4A; // mov ecx, 0x04000000 (64 MiB)
const STOCK_UI_POOL_X: [u8; 5] = [0xB9, 0x00, 0x00, 0x00, 0x04];

/// Video settings copy (`0x1D70750`): writes legacy UI flag (`+0x638`), legacy
/// UI size (`+0x63C/+0x640`), and output size (`+0x654/+0x658`).
const SETTINGS_COPY: u32 = 0x01d7_0b98;
const STOCK_SETTINGS_COPY: &str =
    "9d8829e6720f7624fd7004b8905ccfd6e1d9c6610ec186100f8350e091344038";
const SETTINGS_COPY_LEN: usize = 11;

/// `int3` padding cave (59 usable bytes from `0x55FF285`) inside mapped code.
const SETTINGS_CAVE: u32 = 0x055f_f285;
const SETTINGS_CAVE_LEN: usize = 59;

/// Temporal pass scene scale (`f32`, stock `2.0 / 3.0`).
const TEMPORAL_SCALE: u32 = 0x028f_1e7e;

/// Series S FidelityFX upscaler sizing sites (same stock sites checked in `native_1440p.rs`).
const UPSCALER_SIZING: u32 = 0x028e_f69a;
const STOCK_UPSCALER_SIZING: &str =
    "2ae2ac102d12ca003cb218413ef018e4dba68fc2003654a30c1743e13a820ffd";
const NATIVE_LOAD: u32 = 0x028e_f6a8;
const STOCK_NATIVE_LOAD: &str =
    "2579c24601d173b086a8136edf54ffd82720e6bf186f9139274bb09a45ddadf5";
const SCALED_LOAD: u32 = 0x028e_f6b2;
const STOCK_SCALED_LOAD: &str =
    "e218882c95d2e16163a409d55b3451519414eb87c4d6220785dc09852d4e14f4";
const UPSCALER_SCALE: u32 = 0x0615_d95c;

const ALLOW_MODDED_ENV: &str = "VICTORY_ALLOW_MODDED";

fn allow_modded() -> bool {
    std::env::var(ALLOW_MODDED_ENV).as_deref() == Ok("1")
}

/// Computes the 2 MiB-aligned UI memory pool size for two 3840x2160 legacy UI
/// surfaces plus two `w x h` RGBA8 64 KiB-tiled (`SW_64KB_D_X`, 128x128 px/tile)
/// UI targets. The title asserts at `+0x247AF2D` that at most `0x1FFFFF` bytes
/// remain unused in this pool.
pub(super) fn ui_pool_bytes_for(w: u32, h: u32) -> u32 {
    ui_pool_bytes_for_layout((3840, 2160), (w, h))
}

pub(super) fn ui_pool_bytes_for_layout(legacy: (u32, u32), output: (u32, u32)) -> u32 {
    let surface_64k = |(width, height): (u32, u32)| -> u64 {
        u64::from(width.div_ceil(128)) * u64::from(height.div_ceil(128)) * 65_536
    };
    let total = surface_64k(legacy) * 2 + surface_64k(output) * 2;
    total.next_multiple_of(2 << 20) as u32
}

/// Parses `VICTORY_RESOLUTION` (or fallback `LARP_RESOLUTION`):
/// supports `WxH`, `720p`, `936p`, `1080p`, `1440p`, `2160p`/`4k`.
/// Returns `Ok(None)` when unset or empty.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn requested_resolution() -> Result<Option<(u32, u32)>> {
    let raw = std::env::var("VICTORY_RESOLUTION")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| {
            std::env::var("LARP_RESOLUTION")
                .ok()
                .filter(|v| !v.trim().is_empty())
        });
    match raw {
        Some(v) => parse_resolution(&v).map(Some),
        None => Ok(None),
    }
}

pub(super) fn parse_resolution(asked: &str) -> Result<(u32, u32)> {
    let s = asked.trim();
    if s.eq_ignore_ascii_case("720p") {
        return Ok((1280, 720));
    }
    if s.eq_ignore_ascii_case("936p") {
        return Ok((1664, 936));
    }
    if s.eq_ignore_ascii_case("1080p") {
        return Ok((1920, 1080));
    }
    if s.eq_ignore_ascii_case("1440p") {
        return Ok((2560, 1440));
    }
    if s.eq_ignore_ascii_case("4k") || s.eq_ignore_ascii_case("2160p") {
        return Ok((3840, 2160));
    }
    let parsed = s.split_once(['x', 'X']).and_then(|(w, h)| {
        Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?))
    });
    match parsed {
        Some((w, h))
            if (640..=7680).contains(&w)
                && (360..=4320).contains(&h)
                && w % 8 == 0
                && h % 2 == 0 =>
        {
            Ok((w, h))
        }
        _ => anyhow::bail!(
            "VICTORY_RESOLUTION={asked}: expected WxH (640..=7680 mult of 8 x 360..=4320 even) or preset (720p, 936p, 1080p, 1440p, 4k)"
        ),
    }
}

/// Parses `VICTORY_RENDER_SCALE` (or fallback `LARP_RENDER_SCALE`):
/// finite `f32` in `0.25..=1.0` (e.g. `0.58`, `0.50`, `0.75`, `1.0`).
/// Returns `Ok(None)` when unset or empty.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn requested_render_scale() -> Result<Option<f32>> {
    let raw = std::env::var("VICTORY_RENDER_SCALE")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| {
            std::env::var("LARP_RENDER_SCALE")
                .ok()
                .filter(|v| !v.trim().is_empty())
        });
    match raw {
        Some(v) => parse_render_scale(&v).map(Some),
        None => Ok(None),
    }
}

pub(super) fn parse_render_scale(asked: &str) -> Result<f32> {
    let s = asked.trim();
    match s.parse::<f32>() {
        Ok(v) if v.is_finite() && (0.25..=1.0).contains(&v) => Ok(v),
        _ => anyhow::bail!(
            "VICTORY_RENDER_SCALE={asked}: expected a finite float in 0.25..=1.0 (e.g. 0.58 or 0.50)"
        ),
    }
}

/// Propagates `LARP_SKIP_BINK` / `VICTORY_SKIP_INTRO` / `LARP_SKIP_INTRO` into
/// `VICTORY_SKIP_BINK` when `VICTORY_SKIP_BINK` is unset, before `victory-hle`
/// binds Bink imports. Returns the active skip mode (`"1"` or `"all"`) if enabled.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn normalize_skip_bink_env() -> Option<String> {
    let current = std::env::var("VICTORY_SKIP_BINK")
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty());
    let effective = if let Some(val) = current {
        val
    } else if let Some(val) = std::env::var("LARP_SKIP_BINK")
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
    {
        // SAFETY: called at startup on the main thread before title threads start.
        unsafe { std::env::set_var("VICTORY_SKIP_BINK", &val) };
        val
    } else if std::env::var("VICTORY_SKIP_INTRO")
        .ok()
        .is_some_and(|v| v.trim() == "1")
        || std::env::var("LARP_SKIP_INTRO")
            .ok()
            .is_some_and(|v| v.trim() == "1")
    {
        // SAFETY: called at startup on the main thread before title threads start.
        unsafe { std::env::set_var("VICTORY_SKIP_BINK", "1") };
        "1".to_owned()
    } else {
        return None;
    };
    if effective == "0" {
        None
    } else {
        Some(effective)
    }
}

/// Position-independent cave bytes for `SETTINGS_CAVE`: performs the original
/// `vmovdqu [rsi+0x638], ymm0`, forces legacy 4K UI layout (`+0x638 = 1`,
/// `+0x63c = (3840, 2160)`), writes `output` to `+0x654`, runs `vzeroupper`,
/// and jumps back after `SETTINGS_COPY`.
fn settings_cave_bytes(output: (u32, u32), legacy: (u32, u32)) -> Result<Vec<u8>> {
    let pair = |w: u32, h: u32| (u64::from(h) << 32 | u64::from(w)).to_le_bytes();
    let mut cave = Vec::with_capacity(SETTINGS_CAVE_LEN);
    cave.extend_from_slice(&[0xc5, 0xfe, 0x7f, 0x86, 0x38, 0x06, 0, 0]); // vmovdqu [rsi+0x638], ymm0
    cave.extend_from_slice(&[0xc6, 0x86, 0x38, 0x06, 0, 0, 0x01]); // mov byte [rsi+0x638], 1
    cave.extend_from_slice(&[0x48, 0xb8]); // mov rax, legacy size
    cave.extend_from_slice(&pair(legacy.0, legacy.1));
    cave.extend_from_slice(&[0x48, 0x89, 0x86, 0x3c, 0x06, 0, 0]); // mov [rsi+0x63c], rax
    cave.extend_from_slice(&[0x48, 0xb8]); // mov rax, output size
    cave.extend_from_slice(&pair(output.0, output.1));
    cave.extend_from_slice(&[0x48, 0x89, 0x86, 0x54, 0x06, 0, 0]); // mov [rsi+0x654], rax
    cave.extend_from_slice(&[0xc5, 0xf8, 0x77]); // vzeroupper
    let back = i64::from(SETTINGS_COPY) + SETTINGS_COPY_LEN as i64
        - (i64::from(SETTINGS_CAVE) + cave.len() as i64 + 5);
    cave.push(0xe9); // jmp back
    cave.extend_from_slice(&i32::try_from(back)?.to_le_bytes());
    ensure!(cave.len() <= SETTINGS_CAVE_LEN, "settings cave code too long");
    Ok(cave)
}

/// `jmp SETTINGS_CAVE` + trailing NOPs over the 11-byte `SETTINGS_COPY` site.
fn settings_copy_bytes() -> Result<[u8; SETTINGS_COPY_LEN]> {
    let mut site = [0x90; SETTINGS_COPY_LEN];
    site[0] = 0xe9;
    let to = i64::from(SETTINGS_CAVE) - (i64::from(SETTINGS_COPY) + 5);
    site[1..5].copy_from_slice(&i32::try_from(to)?.to_le_bytes());
    Ok(site)
}

/// Patches a `PreparedImage` for custom output resolution `(w, h)` on Series S
/// or Series X: installs the `SETTINGS_COPY`/`SETTINGS_CAVE` output-size override
/// and adjusts the UI memory pool (`+0x247AD45` Series S / `+0x247AD4A` Series X)
/// to `ui_pool_bytes_for(w, h)` so the `+0x247AF2D` assert never fires.
///
/// Returns `Ok(false)` when `(w, h)` is already the stock native resolution for
/// the selected console (`1920x1080` on Series S, `3840x2160` on Series X).
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn prepare_resolution(
    image: &mut PreparedImage,
    series_s: bool,
    output: (u32, u32),
) -> Result<bool> {
    if (series_s && output == (1920, 1080)) || (!series_s && output == (3840, 2160)) {
        return Ok(false);
    }
    ensure!(
        allow_modded() || image.original_hash.to_hex().as_str() == RETAIL_BUILD,
        "custom output resolution is only known for the retail build {RETAIL_BUILD} (set {ALLOW_MODDED_ENV}=1 to allow a modded copy)"
    );
    let (w, h) = output;
    let pool = ui_pool_bytes_for(w, h);
    let pool_bytes = pool.to_le_bytes();
    let (pool_rva, expected_pool, new_pool) = if series_s {
        (
            UI_POOL_S,
            STOCK_UI_POOL_S,
            [0xB8, pool_bytes[0], pool_bytes[1], pool_bytes[2], pool_bytes[3]],
        )
    } else {
        (
            UI_POOL_X,
            STOCK_UI_POOL_X,
            [0xB9, pool_bytes[0], pool_bytes[1], pool_bytes[2], pool_bytes[3]],
        )
    };

    // Verify all sites against stock bytes before mutating the image.
    ensure!(
        same(&field::<SETTINGS_COPY_LEN>(image, SETTINGS_COPY)?[..], STOCK_SETTINGS_COPY),
        "unexpected video settings copy site at +{SETTINGS_COPY:#x}"
    );
    ensure!(
        *field::<SETTINGS_CAVE_LEN>(image, SETTINGS_CAVE)? == [0xcc; SETTINGS_CAVE_LEN],
        "unexpected settings cave padding at +{SETTINGS_CAVE:#x}"
    );
    ensure!(
        *field::<5>(image, pool_rva)? == expected_pool,
        "unexpected UI memory pool immediate at +{pool_rva:#x}"
    );

    let cave = settings_cave_bytes(output, (3840, 2160))?;
    let jump = settings_copy_bytes()?;

    field::<SETTINGS_CAVE_LEN>(image, SETTINGS_CAVE)?[..cave.len()].copy_from_slice(&cave);
    *field::<SETTINGS_COPY_LEN>(image, SETTINGS_COPY)? = jump;
    *field::<5>(image, pool_rva)? = new_pool;
    Ok(true)
}

/// Patches the Series X (`+0x247AD4A`) or Series S (`+0x247AD45`) UI memory
/// pool size directly in the mapped retail image when a custom output resolution
/// is requested, preventing the `+0x247AF2D` (`exit -2147483645`) assert at
/// `System Init`.
///
/// # Safety
/// `base` must be the mapped title image with no title threads running yet.
#[cfg(windows)]
#[allow(dead_code)]
pub(super) unsafe fn ui_pool_for_resolution(
    blake3_hex: &str,
    base: usize,
    series_s: bool,
    (w, h): (u32, u32),
) {
    if !allow_modded() && !blake3_hex.eq_ignore_ascii_case(RETAIL_BUILD) {
        return;
    }
    if (!series_s && (w, h) == (3840, 2160)) || (series_s && (w, h) == (1920, 1080)) {
        return;
    }
    let pool = ui_pool_bytes_for(w, h);
    let bytes = pool.to_le_bytes();
    let (rva, expected, replacement) = if series_s {
        (
            UI_POOL_S as usize,
            STOCK_UI_POOL_S,
            [0xB8, bytes[0], bytes[1], bytes[2], bytes[3]],
        )
    } else {
        (
            UI_POOL_X as usize,
            STOCK_UI_POOL_X,
            [0xB9, bytes[0], bytes[1], bytes[2], bytes[3]],
        )
    };
    // SAFETY: verified retail build hash and exact stock opcode bytes before patching.
    match unsafe { victory_loader::callhook::patch_bytes(base + rva, &expected, &replacement) } {
        Ok(()) => {
            println!(
                "resolution     UI memory pool adjusted to {} MiB for {w}x{h}",
                pool >> 20
            );
        }
        Err(e) => {
            eprintln!("resolution: UI pool at title+{rva:#x} not patched: {e}");
        }
    }
}

/// Which internal render-scale sites were patched by [`prepare_render_scale`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) struct RenderScaleApplied {
    pub temporal: bool,
    pub series_s_upscaler: bool,
}

/// Patches internal render scale (`VICTORY_RENDER_SCALE`) on `PreparedImage`:
/// - Always patches `TEMPORAL_SCALE` (`+0x28F_1E7E`) for the title's temporal pass
///   (Series X default and Series S with `VICTORY_RENDERER_TEMPORAL=1`).
/// - On Series S when the upscaler path has not already been patched by DLSS/FSR
///   (`!upscaler_patched`), also redirects `SCALED_LOAD` (`+0x28E_F6B2`) to load
///   `scale` from the unreached `NATIVE_LOAD + 4` slot so the default Series S
///   FidelityFX path (renderer 7) honors `VICTORY_RENDER_SCALE` too without touching
///   the shared `UPSCALER_SCALE` constant at `+0x615_D95C`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(super) fn prepare_render_scale(
    image: &mut PreparedImage,
    series_s: bool,
    scale: f32,
    upscaler_patched: bool,
) -> Result<RenderScaleApplied> {
    ensure!(
        scale.is_finite() && (0.25..=1.0).contains(&scale),
        "render scale {scale} outside 0.25..=1.0"
    );
    ensure!(
        allow_modded() || image.original_hash.to_hex().as_str() == RETAIL_BUILD,
        "internal render scale is only known for the retail build {RETAIL_BUILD} (set {ALLOW_MODDED_ENV}=1 to allow a modded copy)"
    );

    let current_temporal = f32::from_le_bytes(*field::<4>(image, TEMPORAL_SCALE)?);
    ensure!(
        (current_temporal - (2.0 / 3.0)).abs() < 1e-5
            || (current_temporal - 1.0).abs() < 1e-5
            || (current_temporal - 0.75).abs() < 1e-5,
        "unexpected TEMPORAL_SCALE value {current_temporal} at +{TEMPORAL_SCALE:#x}"
    );

    // Check Series S upscaler sites before mutating anything if we intend to patch them.
    let patch_s_upscaler = series_s && !upscaler_patched;
    if patch_s_upscaler {
        ensure!(
            same(&field::<14>(image, UPSCALER_SIZING)?[..], STOCK_UPSCALER_SIZING),
            "unexpected upscaler render size selection at +{UPSCALER_SIZING:#x}"
        );
        ensure!(
            same(&field::<10>(image, NATIVE_LOAD)?[..], STOCK_NATIVE_LOAD),
            "unexpected upscaler native scale load at +{NATIVE_LOAD:#x}"
        );
        ensure!(
            same(&field::<8>(image, SCALED_LOAD)?[..], STOCK_SCALED_LOAD),
            "unexpected upscaler scaled load at +{SCALED_LOAD:#x}"
        );
        ensure!(
            *field::<4>(image, UPSCALER_SCALE)? == (2.0f32 / 3.0).to_le_bytes(),
            "unexpected upscaler scale constant at +{UPSCALER_SCALE:#x}"
        );
    }

    *field::<4>(image, TEMPORAL_SCALE)? = scale.to_le_bytes();
    if patch_s_upscaler {
        // On Series S `UPSCALER_SIZING` always branches past `NATIVE_LOAD` to
        // `SCALED_LOAD`; reuse `NATIVE_LOAD + 4` as our f32 literal (same layout
        // as `native_1440p::prepare_upscaler`).
        let literal = NATIVE_LOAD + 4;
        *field::<4>(image, literal)? = scale.to_le_bytes();
        let displacement = literal as i32 - (SCALED_LOAD as i32 + 8);
        *field::<4>(image, SCALED_LOAD + 4)? = displacement.to_le_bytes();
    }

    Ok(RenderScaleApplied {
        temporal: true,
        series_s_upscaler: patch_s_upscaler,
    })
}

fn field<const N: usize>(image: &mut PreparedImage, rva: u32) -> Result<&mut [u8; N]> {
    let offset = image
        .info
        .rva_to_file_offset(rva)
        .context("output mode field missing")? as usize;
    image
        .bytes
        .get_mut(offset..offset + N)
        .context("incomplete output mode field")?
        .try_into()
        .context("invalid output mode field length")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn menus_gameplay_and_hud_toggles_do_not_resize_an_explicit_output() {
        let hd = (1920, 1080);
        let uhd = (3840, 2160);
        for output in [hd, (2560, 1440), (1664, 936), (1280, 720), uhd] {
            for (scene, planes) in [(uhd, &[][..]), (hd, &[uhd][..]), (hd, &[][..])] {
                assert_eq!(
                    resolve(Some(output), None, scene, planes.iter().copied()),
                    output
                );
            }
        }
    }

    #[test]
    fn without_a_mode_the_title_still_sizes_the_display_with_all_its_planes() {
        assert_eq!(resolve(None, None, (1280, 720), [].into_iter()), (1280, 720));
        assert_eq!(
            resolve(None, None, (1920, 1080), [(3840, 2160)].into_iter()),
            (3840, 2160)
        );
        assert_eq!(
            resolve(None, None, (1920, 1200), [(2560, 1080)].into_iter()),
            (2560, 1200)
        );
    }

    #[test]
    fn series_s_default_cap_prevents_4k_ui_overlay_from_inflating_swapchain_but_preserves_explicit_mode() {
        let cap = Some((1920, 1080));
        assert_eq!(
            resolve(None, cap, (1920, 1080), [(3840, 2160)].into_iter()),
            (1920, 1080)
        );
        assert_eq!(resolve(None, cap, (1280, 720), [].into_iter()), (1280, 720));
        assert_eq!(
            resolve(Some((2560, 1440)), cap, (2560, 1440), [(3840, 2160)].into_iter()),
            (2560, 1440)
        );
    }

    #[test]
    fn ui_pool_matches_known_console_and_custom_sizes() {
        assert_eq!(ui_pool_bytes_for(1920, 1080), 0x0520_0000); // 82 MiB (exact Series S stock)
        assert_eq!(ui_pool_bytes_for(2560, 1440), 0x05E0_0000); // 94 MiB
        assert_eq!(ui_pool_bytes_for(3840, 2160), 0x0800_0000); // 128 MiB
        assert_eq!(ui_pool_bytes_for(1664, 936), 0x04E0_0000); // 78 MiB
        assert_eq!(ui_pool_bytes_for(1280, 720), 0x0480_0000); // 72 MiB
        assert_eq!(ui_pool_bytes_for_layout((5160, 2160), (3440, 1440)), 128 << 20);
        assert_eq!(ui_pool_bytes_for_layout((3840, 2160), (3440, 1440)), 106 << 20);
        assert_eq!(ui_pool_bytes_for_layout((7680, 2160), (5120, 1440)), 188 << 20);
        assert_eq!(ui_pool_bytes_for_layout((3840, 2160), (5120, 1440)), 124 << 20);
    }

    #[test]
    fn resolution_and_scale_parsers_validate_inputs() {
        assert_eq!(parse_resolution("1664x936").unwrap(), (1664, 936));
        assert_eq!(parse_resolution("936p").unwrap(), (1664, 936));
        assert_eq!(parse_resolution("1280X720").unwrap(), (1280, 720));
        assert_eq!(parse_resolution("720p").unwrap(), (1280, 720));
        assert_eq!(parse_resolution("1080p").unwrap(), (1920, 1080));
        assert_eq!(parse_resolution("1440p").unwrap(), (2560, 1440));
        assert_eq!(parse_resolution("4K").unwrap(), (3840, 2160));
        for bad in ["", "1080", "320x240", "1665x936", "1664x937", "8000x1080", "abc"] {
            assert!(parse_resolution(bad).is_err(), "{bad}");
        }

        assert_eq!(parse_render_scale("0.58").unwrap(), 0.58);
        assert_eq!(parse_render_scale("0.50").unwrap(), 0.50);
        assert_eq!(parse_render_scale("1.0").unwrap(), 1.0);
        assert_eq!(parse_render_scale("0.25").unwrap(), 0.25);
        for bad in ["", "0", "0.24", "1.01", "-0.5", "NaN", "inf", "abc"] {
            assert!(parse_render_scale(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn settings_cave_and_copy_patch_layout_is_valid() {
        let cave = settings_cave_bytes((1664, 936), (3840, 2160)).unwrap();
        assert!(cave.len() <= SETTINGS_CAVE_LEN);
        assert_eq!(&cave[..8], &[0xc5, 0xfe, 0x7f, 0x86, 0x38, 0x06, 0, 0]);
        assert_eq!(*cave.get(cave.len() - 5).unwrap(), 0xe9);
        let back_disp = i32::from_le_bytes(cave[cave.len() - 4..].try_into().unwrap());
        assert_eq!(
            (SETTINGS_CAVE as i64 + cave.len() as i64 + i64::from(back_disp)) as u32,
            SETTINGS_COPY + SETTINGS_COPY_LEN as u32
        );

        let jump = settings_copy_bytes().unwrap();
        assert_eq!(jump[0], 0xe9);
        let to_disp = i32::from_le_bytes(jump[1..5].try_into().unwrap());
        assert_eq!(
            (SETTINGS_COPY as i64 + 5 + i64::from(to_disp)) as u32,
            SETTINGS_CAVE
        );
        assert!(jump[5..].iter().all(|&b| b == 0x90));
    }

    #[test]
    fn patches_retail_image_for_series_s_resolution_and_render_scale() {
        let Some(path) = std::env::var_os("VICTORY_DISPLAY_PROFILE_TEST_IMAGE")
            .filter(|p| !p.is_empty())
        else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        for (res, expected_pool) in [((1664, 936), 0x04E0_0000u32), ((1280, 720), 0x0480_0000u32)] {
            let mut image = victory_loader::prepare(&bytes).unwrap();
            assert!(prepare_resolution(&mut image, true, res).unwrap());
            let pool = *field::<5>(&mut image, UI_POOL_S).unwrap();
            assert_eq!(pool[0], 0xB8);
            assert_eq!(u32::from_le_bytes(pool[1..].try_into().unwrap()), expected_pool);
            // Apply render scale 0.58 on top of custom Series S resolution.
            let applied = prepare_render_scale(&mut image, true, 0.58, false).unwrap();
            assert!(applied.temporal && applied.series_s_upscaler);
            assert_eq!(f32::from_le_bytes(*field::<4>(&mut image, TEMPORAL_SCALE).unwrap()), 0.58);
            assert_eq!(f32::from_le_bytes(*field::<4>(&mut image, NATIVE_LOAD + 4).unwrap()), 0.58);
        }
    }
}
