//! Game-native texture/geometry streaming pool budget hook (`VICTORY_STREAM_BUDGET_MB`),
//! ported surgically from `gamingwithhomie/larp` (`crates/larp-game/src/hooks.rs` +
//! `crates/larp-gpu/src/pager.rs`) for the supported retail build (`RETAIL_BUILD`).
//!
//! Instead of letting the title assume a 16 GiB console UMA pool (3,977 MiB on Series S,
//! 6,236 MiB on Series X) and forcing our Vulkan backend to drop or evict live bindless
//! textures on an 8 GiB GPU, we hook the entry of `xmem_pager_init_from_budget(pool_budget)`
//! right after `xmem_set_stream_budgets()` runs, proportionally scale all ten
//! `g_mem_stream_category_budgets`, update `g_mem_stream_pool_budget`, and pass the
//! 64 KiB-aligned budget in `rcx` so the title's own mip streaming fit stays cleanly
//! inside the card's VRAM.

#[cfg(windows)]
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

#[cfg(windows)]
use super::native_1440p;

/// `xmem_pager_init_from_budget(u64 pool_budget)` RVA in `RETAIL_BUILD`.
#[cfg(windows)]
const RVA_PAGER_INIT_FROM_BUDGET: usize = 0x5C4_CEB0;
/// Exact 5-byte RIP-independent prologue (`push rsi; sub rsp, 0x20`).
#[cfg(windows)]
const PROLOGUE_PAGER_INIT_FROM_BUDGET: &[u8] = &[0x56, 0x48, 0x83, 0xEC, 0x20];
/// `g_mem_stream_pool_budget` (`u64` bytes) RVA in `RETAIL_BUILD`.
#[cfg(windows)]
const RVA_STREAM_POOL_BUDGET: usize = 0x9C3_E060;
/// `g_mem_stream_category_budgets` (`[u64; 10]` bytes) RVA in `RETAIL_BUILD`.
#[cfg(windows)]
const RVA_STREAM_CATEGORY_BUDGETS: usize = 0x98D_26E0;
#[cfg(windows)]
const STREAM_CATEGORY_COUNT: usize = 10;

/// Minimum allowed budget (MiB) so the title's core streaming categories never starve.
#[cfg(any(windows, test))]
const MIN_BUDGET_MB: u64 = 512;

/// Dedicated VRAM threshold below which an unset `VICTORY_STREAM_BUDGET_MB`
/// automatically lowers the streaming pool budget to one third of physical VRAM
/// (ported from upstream #1122 `a086408`).
#[cfg(any(windows, test))]
const AUTO_VRAM_THRESHOLD: u64 = 10 << 30;

#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BudgetRequest {
    /// Explicit non-zero `VICTORY_STREAM_BUDGET_MB` value (64 KiB-aligned bytes).
    Explicit(u64),
    /// Explicit `VICTORY_STREAM_BUDGET_MB=0` (or malformed) disables capping.
    Disabled,
    /// Unset or empty: eligible for `<10 GiB` GPU auto-capping.
    Auto,
}

#[cfg(any(windows, test))]
fn parse_budget_request(raw: Option<&str>) -> BudgetRequest {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return BudgetRequest::Auto;
    };
    match s.parse::<u64>() {
        Ok(0) => BudgetRequest::Disabled,
        Ok(mb) => BudgetRequest::Explicit((mb.max(MIN_BUDGET_MB) << 20) & !0xFFFF),
        Err(_) => BudgetRequest::Disabled,
    }
}

/// Computes the auto-lowered streaming budget on cards whose physical dedicated
/// video memory is below [`AUTO_VRAM_THRESHOLD`] (`10 GiB`): one third of
/// physical VRAM (~2,730 MiB on 8 GiB cards), clamped to `>= MIN_BUDGET_MB`
/// and 64 KiB-aligned. Cards at/above 10 GiB (or unknown `0`) stay uncapped.
#[cfg(any(windows, test))]
fn auto_budget_bytes(physical_vram: u64) -> Option<u64> {
    if physical_vram == 0 || physical_vram >= AUTO_VRAM_THRESHOLD {
        return None;
    }
    Some(((physical_vram / 3).max(MIN_BUDGET_MB << 20)) & !0xFFFF)
}

/// Resolves the effective streaming pool budget and its source label.
/// Explicit `VICTORY_STREAM_BUDGET_MB` (including `0` to disable) always takes
/// full precedence over `<10 GiB` auto-lowering.
#[cfg(any(windows, test))]
fn resolve_budget_bytes(raw: Option<&str>, physical_vram: u64) -> Option<(u64, &'static str)> {
    match parse_budget_request(raw) {
        BudgetRequest::Explicit(bytes) => Some((bytes, "VICTORY_STREAM_BUDGET_MB")),
        BudgetRequest::Disabled => None,
        BudgetRequest::Auto => auto_budget_bytes(physical_vram).map(|b| (b, "auto for <10 GiB GPU")),
    }
}

/// Scales one category budget proportionally to `asked / own`, keeping 64 KiB page
/// alignment (`0x145238518` tests `used == budget` in 64 KiB steps) and keeping any
/// non-zero stock category at least one 64 KiB page.
#[cfg(any(windows, test))]
fn scale_category(orig: u64, asked: u64, own: u64) -> u64 {
    if orig == 0 || own == 0 {
        return 0;
    }
    let scaled = ((u128::from(orig) * u128::from(asked) / u128::from(own)) as u64) & !0xFFFF;
    scaled.max(0x10000)
}

#[cfg(windows)]
static HOOK_BASE: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static ASKED_BYTES: AtomicU64 = AtomicU64::new(0);

#[cfg(windows)]
unsafe extern "C" fn on_pager_init(regs: *mut victory_loader::callhook::Regs) {
    let base = HOOK_BASE.load(Ordering::Acquire);
    let asked = ASKED_BYTES.load(Ordering::Acquire);
    if base == 0 || asked == 0 || regs.is_null() {
        return;
    }
    // SAFETY: `regs` is the live saved register frame from `victory_loader::callhook`.
    let own = unsafe { (*regs).rcx };
    if own == 0 || asked >= own {
        eprintln!(
            "stream_budget: keeping title stock budget {} MiB (asked {} MiB)",
            own >> 20,
            asked >> 20,
        );
        return;
    }
    let cats_ptr = (base + RVA_STREAM_CATEGORY_BUDGETS) as *mut u64;
    let pool_ptr = (base + RVA_STREAM_POOL_BUDGET) as *mut u64;
    let mut old_cats = [0u64; STREAM_CATEGORY_COUNT];
    let mut new_cats = [0u64; STREAM_CATEGORY_COUNT];
    // SAFETY: `base` is the mapped `RETAIL_BUILD` image; `xmem_pager_init_from_budget`
    // runs single-threaded during early boot immediately after `xmem_set_stream_budgets`.
    unsafe {
        for i in 0..STREAM_CATEGORY_COUNT {
            let orig = cats_ptr.add(i).read();
            old_cats[i] = orig >> 20;
            let scaled = scale_category(orig, asked, own);
            cats_ptr.add(i).write(scaled);
            new_cats[i] = scaled >> 20;
        }
        pool_ptr.write(asked);
        (*regs).rcx = asked;
    }
    eprintln!(
        "stream_budget: capped title streaming pool {} MiB -> {} MiB; categories MiB {old_cats:?} -> {new_cats:?}",
        own >> 20,
        asked >> 20,
    );
}

/// Installs the `xmem_pager_init_from_budget` hook when `VICTORY_STREAM_BUDGET_MB` is set
/// (non-zero) OR when unset on a GPU with `<10 GiB` dedicated VRAM (#1122), and the loaded
/// executable matches `RETAIL_BUILD`. Explicit `VICTORY_STREAM_BUDGET_MB=0` disables capping;
/// explicit non-zero values always take full precedence. Fails soft with a warning otherwise.
///
/// # Safety
/// `image_base` must be the mapped title image with no title threads running yet.
#[cfg(windows)]
pub(super) unsafe fn install(original_hash_hex: &str, image_base: usize) {
    let raw = std::env::var("VICTORY_STREAM_BUDGET_MB").ok();
    let physical_vram = if matches!(parse_budget_request(raw.as_deref()), BudgetRequest::Auto) {
        victory_shader::emit::host::hardware_adapter().map_or(0, |(_, _, vram)| vram)
    } else {
        0
    };
    let Some((asked, source)) = resolve_budget_bytes(raw.as_deref(), physical_vram) else {
        return;
    };
    if !original_hash_hex.eq_ignore_ascii_case(native_1440p::RETAIL_BUILD) {
        eprintln!(
            "stream_budget: {} MiB ({source}) skipped (build {original_hash_hex} != retail)",
            asked >> 20,
        );
        return;
    }
    HOOK_BASE.store(image_base, Ordering::Release);
    ASKED_BYTES.store(asked, Ordering::Release);
    let entry = image_base + RVA_PAGER_INIT_FROM_BUDGET;
    // SAFETY: caller guarantees mapped title code with no threads running yet;
    // `hook_entry` verifies exact prologue bytes before writing the jump.
    match unsafe {
        victory_loader::callhook::hook_entry(
            entry,
            PROLOGUE_PAGER_INIT_FROM_BUDGET,
            on_pager_init,
        )
    } {
        Ok(()) => {
            if physical_vram != 0 {
                println!(
                    "stream budget  {} MiB cap armed on xmem_pager_init_from_budget (+{RVA_PAGER_INIT_FROM_BUDGET:#x}) ({source}, {} MiB VRAM)",
                    asked >> 20,
                    physical_vram >> 20,
                );
            } else {
                println!(
                    "stream budget  {} MiB cap armed on xmem_pager_init_from_budget (+{RVA_PAGER_INIT_FROM_BUDGET:#x}) ({source})",
                    asked >> 20,
                );
            }
        }
        Err(e) => {
            eprintln!("stream_budget: hook skipped: {e:#}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_align_64k() {
        assert_eq!(parse_budget_request(None), BudgetRequest::Auto);
        assert_eq!(parse_budget_request(Some("")), BudgetRequest::Auto);
        assert_eq!(parse_budget_request(Some("0")), BudgetRequest::Disabled);
        assert_eq!(parse_budget_request(Some("abc")), BudgetRequest::Disabled);
        assert_eq!(parse_budget_request(Some("128")), BudgetRequest::Explicit(512 << 20));
        let BudgetRequest::Explicit(b) = parse_budget_request(Some("1800")) else {
            panic!("expected explicit budget");
        };
        assert_eq!(b, 1800 << 20);
        assert_eq!(b & 0xFFFF, 0);
    }

    #[test]
    fn auto_lowers_only_under_10gib_when_unset_and_respects_overrides() {
        // Explicit env var takes full precedence on any card size.
        assert_eq!(
            resolve_budget_bytes(Some("2000"), 8 << 30),
            Some((2000 << 20, "VICTORY_STREAM_BUDGET_MB")),
        );
        assert_eq!(
            resolve_budget_bytes(Some("2000"), 16 << 30),
            Some((2000 << 20, "VICTORY_STREAM_BUDGET_MB")),
        );
        // Explicit 0 disables auto-capping even on an 8 GiB card.
        assert_eq!(resolve_budget_bytes(Some("0"), 8 << 30), None);
        // Unset on <10 GiB auto-caps to one third of physical VRAM, 64 KiB aligned.
        assert_eq!(
            resolve_budget_bytes(None, 8 << 30),
            Some((((8 << 30) / 3) & !0xFFFF, "auto for <10 GiB GPU")),
        );
        assert_eq!(
            resolve_budget_bytes(None, 6 << 30),
            Some((2 << 30, "auto for <10 GiB GPU")),
        );
        // Very small VRAM respects MIN_BUDGET_MB floor.
        assert_eq!(
            resolve_budget_bytes(None, 1 << 30),
            Some((MIN_BUDGET_MB << 20, "auto for <10 GiB GPU")),
        );
        // >= 10 GiB or unknown VRAM stays uncapped.
        assert_eq!(resolve_budget_bytes(None, 10 << 30), None);
        assert_eq!(resolve_budget_bytes(None, 16 << 30), None);
        assert_eq!(resolve_budget_bytes(None, 0), None);
    }

    #[test]
    fn scale_categories_series_s() {
        let own = 3977u64 << 20;
        let asked = 1800u64 << 20;
        let stock_mb = [1029u64, 96, 100, 80, 100, 16, 8, 16, 1, 0];
        let scaled: Vec<u64> = stock_mb
            .iter()
            .map(|&m| scale_category(m << 20, asked, own))
            .collect();
        for &v in &scaled {
            assert_eq!(v & 0xFFFF, 0, "every category must be 64 KiB aligned");
        }
        assert!(scaled[0] > 450 << 20 && scaled[0] < 480 << 20);
        assert!(scaled[8] >= 0x10000, "non-zero 1 MiB category keeps >= 64 KiB");
        assert_eq!(scaled[9], 0, "zero category stays zero");
    }
}
