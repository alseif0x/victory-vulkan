//! Persistent world LOD scale override (`VICTORY_LOD_SCALE`), ported from
//! upstream `#1937` (`58a733cb`) for `RETAIL_BUILD`.
//!
//! The title's LOD start-up stores `1.0` into its world LOD scale global
//! (`+0x0A15_E200`, ~40 s into a session) and a subsystem init stores `0.0`
//! (`+0x5C7_C855`), and its per-frame consumer divides by it. When
//! `VICTORY_LOD_SCALE` is set to a positive finite `f32`, a lightweight 500 ms
//! watcher thread holds `+0x0A15_E200` at the requested scale with a single
//! volatile load and a store only when the title overwrote it (logging at most
//! 16 corrections). Completely opt-in: a strict no-op when `VICTORY_LOD_SCALE`
//! is unset.

#[cfg(any(windows, test))]
use std::sync::atomic::{AtomicU8, Ordering};
#[cfg(windows)]
use std::sync::atomic::{AtomicU32, AtomicUsize};

#[cfg(windows)]
use super::native_1440p;

/// Offset in `RETAIL_BUILD` of the world LOD scale global (`f32`).
#[cfg(any(windows, test))]
const RVA_WORLD_LOD_SCALE: usize = 0x0A15_E200;

/// Maximum number of correction log lines emitted per run.
#[cfg(any(windows, test))]
const MAX_LOG_LINES: u8 = 16;

#[cfg(windows)]
static LOD_WANT: AtomicU32 = AtomicU32::new(0);
#[cfg(windows)]
static LOD_SCALE_AT: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static LOD_SAID: AtomicU8 = AtomicU8::new(0);

/// Parses `VICTORY_LOD_SCALE`: returns `Ok(None)` when unset/empty,
/// `Ok(Some(v))` for a finite positive `f32`, or `Err(raw)` when malformed or
/// non-positive (since the title divides by the scale).
#[cfg(any(windows, test))]
fn parse_lod_scale(raw: Option<&str>) -> Result<Option<f32>, String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    match s.parse::<f32>() {
        Ok(v) if v.is_finite() && v > 0.0 => Ok(Some(v)),
        _ => Err(s.to_owned()),
    }
}

/// One look at the title's world LOD scale and its correction: returns the
/// previous bits when it wrote `want` back. Nothing is touched when `want == 0`
/// or `at == 0`, and an equal value is not written again.
#[cfg(any(windows, test))]
fn lod_hold(want: u32, at: usize) -> Option<u32> {
    if want == 0 || at == 0 {
        return None;
    }
    // SAFETY: `at` is `image_base + RVA_WORLD_LOD_SCALE` in `RETAIL_BUILD`
    // (or a stack cell in unit tests), 4-byte aligned `f32` global.
    let was = unsafe { (at as *const u32).read_volatile() };
    if was == want {
        return None;
    }
    // SAFETY: same width and alignment as the title's own `f32` stores.
    unsafe { (at as *mut u32).write_volatile(want) };
    Some(was)
}

/// Whether a correction may be logged: up to [`MAX_LOG_LINES`] per run.
#[cfg(any(windows, test))]
fn lod_say(said: &AtomicU8) -> bool {
    let n = said.load(Ordering::Relaxed);
    if n >= MAX_LOG_LINES {
        return false;
    }
    said.store(n + 1, Ordering::Relaxed);
    true
}

#[cfg(windows)]
fn lod_scale_once() {
    let want = LOD_WANT.load(Ordering::Relaxed);
    let Some(was) = lod_hold(want, LOD_SCALE_AT.load(Ordering::Relaxed)) else {
        return;
    };
    if lod_say(&LOD_SAID) {
        eprintln!(
            "lod_scale: world LOD scale put back to {} (title stored {})",
            f32::from_bits(want),
            f32::from_bits(was),
        );
    }
}

/// Starts the persistent `VICTORY_LOD_SCALE` hold when `VICTORY_LOD_SCALE` is
/// set and the loaded image matches `RETAIL_BUILD`. Strict no-op when unset.
///
/// # Safety
/// `image_base` must be the mapped title image with no title threads running yet.
#[cfg(windows)]
pub(super) unsafe fn install(original_hash_hex: &str, image_base: usize) {
    let raw = std::env::var("VICTORY_LOD_SCALE").ok();
    let want = match parse_lod_scale(raw.as_deref()) {
        Ok(Some(v)) => v,
        Ok(None) => return,
        Err(bad) => {
            eprintln!("lod_scale: ignoring invalid VICTORY_LOD_SCALE={bad:?} (expected finite float > 0)");
            return;
        }
    };
    if !original_hash_hex.eq_ignore_ascii_case(native_1440p::RETAIL_BUILD) {
        eprintln!(
            "lod_scale: VICTORY_LOD_SCALE={want} skipped (build {original_hash_hex} != retail)"
        );
        return;
    }
    let at = image_base + RVA_WORLD_LOD_SCALE;
    LOD_WANT.store(want.to_bits(), Ordering::Relaxed);
    LOD_SCALE_AT.store(at, Ordering::Release);
    match std::thread::Builder::new().name("victory-lod".to_owned()).spawn(|| loop {
        lod_scale_once();
        std::thread::sleep(std::time::Duration::from_millis(500));
    }) {
        Ok(_) => {
            println!(
                "lod scale      holding world LOD scale at {want} (+{RVA_WORLD_LOD_SCALE:#x})"
            );
        }
        Err(e) => {
            eprintln!("lod_scale: watcher thread did not start: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_lod_scale_accepts_only_positive_finite_floats() {
        assert_eq!(parse_lod_scale(None), Ok(None));
        assert_eq!(parse_lod_scale(Some("")), Ok(None));
        assert_eq!(parse_lod_scale(Some("   ")), Ok(None));
        assert_eq!(parse_lod_scale(Some("0.5")), Ok(Some(0.5)));
        assert_eq!(parse_lod_scale(Some("2.0")), Ok(Some(2.0)));
        assert!(parse_lod_scale(Some("0")).is_err());
        assert!(parse_lod_scale(Some("-1.0")).is_err());
        assert!(parse_lod_scale(Some("NaN")).is_err());
        assert!(parse_lod_scale(Some("inf")).is_err());
        assert!(parse_lod_scale(Some("abc")).is_err());
    }

    #[test]
    fn lod_hold_corrects_only_differing_values_and_caps_logs_at_sixteen() {
        assert_eq!(RVA_WORLD_LOD_SCALE, 0x0A15_E200);
        let mut cell = 1.0f32.to_bits();
        let at = std::ptr::addr_of_mut!(cell) as usize;
        let read = || unsafe { (at as *const u32).read_volatile() };

        // Title LOD start-up stored 1.0 -> restores 2.0 once.
        assert_eq!(lod_hold(2.0f32.to_bits(), at), Some(1.0f32.to_bits()));
        assert_eq!(f32::from_bits(read()), 2.0);
        // Already equal -> no write.
        assert_eq!(lod_hold(2.0f32.to_bits(), at), None);
        // Nothing asked -> leaves cell untouched.
        assert_eq!(lod_hold(0, at), None);
        assert_eq!(f32::from_bits(read()), 2.0);
        // No global address -> no-op.
        assert_eq!(lod_hold(2.0f32.to_bits(), 0), None);

        let said = AtomicU8::new(0);
        for i in 0..16 {
            assert!(lod_say(&said), "line {i}");
        }
        assert_eq!(said.load(Ordering::Relaxed), 16);
        assert!(!lod_say(&said));
    }
}
