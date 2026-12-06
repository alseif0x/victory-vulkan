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
const STREAM_CATEGORY_COUNT: usize = 10;

/// Minimum allowed budget (MiB) so the title's core streaming categories never starve.
const MIN_BUDGET_MB: u64 = 512;

/// Reads `VICTORY_STREAM_BUDGET_MB`, returning the 64 KiB-aligned byte budget when set.
pub(super) fn asked_bytes() -> Option<u64> {
    parse_budget_mb(std::env::var("VICTORY_STREAM_BUDGET_MB").ok().as_deref())
}

fn parse_budget_mb(raw: Option<&str>) -> Option<u64> {
    let mb = raw?.trim().parse::<u64>().ok()?;
    if mb == 0 {
        return None;
    }
    Some((mb.max(MIN_BUDGET_MB) << 20) & !0xFFFF)
}

/// Scales one category budget proportionally to `asked / own`, keeping 64 KiB page
/// alignment (`0x145238518` tests `used == budget` in 64 KiB steps) and keeping any
/// non-zero stock category at least one 64 KiB page.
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
/// and the loaded executable matches `RETAIL_BUILD`. Fails soft with a warning otherwise.
///
/// # Safety
/// `image_base` must be the mapped title image with no title threads running yet.
#[cfg(windows)]
pub(super) unsafe fn install(original_hash_hex: &str, image_base: usize) {
    let Some(asked) = asked_bytes() else {
        return;
    };
    if !original_hash_hex.eq_ignore_ascii_case(native_1440p::RETAIL_BUILD) {
        eprintln!(
            "stream_budget: VICTORY_STREAM_BUDGET_MB={} MiB skipped (build {original_hash_hex} != retail)",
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
            println!(
                "stream budget  {} MiB cap armed on xmem_pager_init_from_budget (+{RVA_PAGER_INIT_FROM_BUDGET:#x})",
                asked >> 20,
            );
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
        assert_eq!(parse_budget_mb(None), None);
        assert_eq!(parse_budget_mb(Some("0")), None);
        assert_eq!(parse_budget_mb(Some("abc")), None);
        assert_eq!(parse_budget_mb(Some("128")), Some(512 << 20));
        let b = parse_budget_mb(Some("1800")).unwrap();
        assert_eq!(b, 1800 << 20);
        assert_eq!(b & 0xFFFF, 0);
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
