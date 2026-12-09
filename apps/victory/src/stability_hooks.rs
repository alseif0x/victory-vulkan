//! Runtime stability hooks ported surgically from `gamingwithhomie/larp`
//! (`1822959` + `cf2ef8f` + `#3179`) for the supported retail build (`RETAIL_BUILD`):
//!
//! 1. **Audio mix lock leak (`1822959`)**: When no usable playback device is
//!    present (e.g. Wine/PipeWire or spatial audio setup failure), the title's
//!    `aud_mix_output_streams_q` (`+0x5267720`) takes the stream manager's lock
//!    and takes an early-return `je` (`+0x5267747`) that skips the unlock,
//!    wedging the audio thread until effect command buffers overflow and crash
//!    at `+0x4dcbc9d` (~15 s in). We verify the exact bytes and retarget that
//!    `je` to the function's own unlocking exit (`+0x5267C7F`), and log entry
//!    into / exit from no-output mode (`aud_engine_set_no_output_q`,
//!    `+0x5A65430`).
//! 2. **View-finish job infinite spin (`cf2ef8f`)**: Right after the Chapter 1
//!    binoculars scene (Donny, the boat mission), a handful of listed objects
//!    reach `frameheap_view_finish_fill_items` (`+0x31890`) without being in
//!    the frame's instance map, whose probe never terminates on an empty slot —
//!    spinning forever until the watchdog kills the process. On entry we probe
//!    the map with empty-slot termination; if any listed object is absent, we
//!    temporarily swap in a filtered list (restoring the title's original list
//!    via `victory_loader::callhook::after_stub` on return) and log the case.
//! 3. **Spatial audio fallback & COM diagnostics (`#3179`)**: Detours
//!    `aud_spatial_init_q` (`+0x1E7_F580`) via `victory_hle::spatial_fallback`
//!    so failed spatial endpoint initialization logs the exact COM step and
//!    `HRESULT`, retries with `*force_stereo = 1` (`+0x9AE_A534`), and falls
//!    back to ranked physical active render endpoints (toggled by
//!    `VICTORY_AUDIO_SPATIAL_FALLBACK`, default `1`).

#[cfg(windows)]
use std::cell::RefCell;
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

#[cfg(windows)]
use super::native_1440p;

// ---------------------------------------------------------------------------
// 1. Audio mix unlock (`1822959`)
// ---------------------------------------------------------------------------

/// `aud_mix_output_streams_q` early-return `je rel32` (`je title+0x5267CFB`,
/// which skips releasing the stream manager's lock).
#[cfg(any(windows, test))]
const RVA_AUDIO_MIX_JE: usize = 0x526_7747;
#[cfg(any(windows, test))]
const OLD_AUDIO_MIX_JE: [u8; 6] = [0x0F, 0x84, 0xAE, 0x05, 0x00, 0x00];

/// `aud_mix_output_streams_q` unlocking exit (`mov rcx, rdi; add rsp, 468h;
/// pop rbx..r15; vzeroupper; jmp title+0x4D9_DAB0`).
#[cfg(any(windows, test))]
const RVA_AUDIO_MIX_TAIL: usize = 0x526_7C7F;
#[cfg(windows)]
const EXPECTED_AUDIO_MIX_TAIL: [u8; 30] = [
    0x48, 0x89, 0xF9, 0x48, 0x81, 0xC4, 0x68, 0x04, 0x00, 0x00, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C,
    0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F, 0xC5, 0xF8, 0x77, 0xE9, 0x13, 0x5E, 0xB3, 0xFF,
];

/// `aud_engine_set_no_output_q(engine, on)` (`push rsi; push rdi; push rbx; sub rsp, 20h`).
#[cfg(windows)]
const RVA_AUDIO_NO_OUTPUT: usize = 0x5A6_5430;
#[cfg(windows)]
const PROLOGUE_AUDIO_NO_OUTPUT: &[u8] = &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20];

/// Builds the replacement `je rel32` pointing `rva` at `tail`.
#[cfg(any(windows, test))]
fn audio_mix_je_patched(rva: usize, tail: usize) -> Option<[u8; 6]> {
    let rel = i32::try_from(tail as i64 - (rva as i64 + 6)).ok()?;
    let mut code = [0x0F, 0x84, 0, 0, 0, 0];
    code[2..].copy_from_slice(&rel.to_le_bytes());
    Some(code)
}

#[cfg(windows)]
static AUDIO_NO_OUTPUT: AtomicBool = AtomicBool::new(false);

#[cfg(windows)]
unsafe extern "C" fn on_audio_output_mode(regs: *mut victory_loader::callhook::Regs) {
    if regs.is_null() {
        return;
    }
    // SAFETY: `regs` is the live saved register frame from `victory_loader::callhook`.
    let on = unsafe { (*regs).rdx } & 0xFF != 0;
    let was = AUDIO_NO_OUTPUT.swap(on, Ordering::Relaxed);
    if on && !was {
        eprintln!(
            "stability_hooks: audio: the title found no usable playback device and is running without sound \
             (stream lock leak patched so the game keeps running)"
        );
    } else if !on && was {
        println!("stability_hooks: audio: the title has a playback device again");
    }
}

#[cfg(windows)]
unsafe fn install_audio_mix_unlock(base: usize) {
    // SAFETY: caller guarantees mapped `RETAIL_BUILD` code with no title threads running yet;
    // `hook_entry` verifies exact prologue bytes before patching.
    if let Err(e) = unsafe {
        victory_loader::callhook::hook_entry(
            base + RVA_AUDIO_NO_OUTPUT,
            PROLOGUE_AUDIO_NO_OUTPUT,
            on_audio_output_mode,
        )
    } {
        eprintln!("stability_hooks: audio output mode hook skipped: {e:#}");
    }

    // SAFETY: reading mapped code bytes of `RETAIL_BUILD` at `base + RVA_AUDIO_MIX_TAIL`.
    let tail = unsafe {
        std::slice::from_raw_parts(
            (base + RVA_AUDIO_MIX_TAIL) as *const u8,
            EXPECTED_AUDIO_MIX_TAIL.len(),
        )
    };
    if tail != EXPECTED_AUDIO_MIX_TAIL {
        eprintln!(
            "stability_hooks: audio mix lock patch skipped: unlocking exit at +{RVA_AUDIO_MIX_TAIL:#x} \
             is {tail:02x?}, expected {EXPECTED_AUDIO_MIX_TAIL:02x?}"
        );
        return;
    }
    let Some(new_je) = audio_mix_je_patched(RVA_AUDIO_MIX_JE, RVA_AUDIO_MIX_TAIL) else {
        eprintln!("stability_hooks: audio mix lock patch skipped: unlocking exit out of rel32 reach");
        return;
    };
    // SAFETY: `patch_bytes` verifies `OLD_AUDIO_MIX_JE` before writing `new_je`, and no
    // title threads are running yet.
    match unsafe {
        victory_loader::callhook::patch_bytes(base + RVA_AUDIO_MIX_JE, &OLD_AUDIO_MIX_JE, &new_je)
    } {
        Ok(()) => {
            println!(
                "stability hook audio mix lock leak patched (+{RVA_AUDIO_MIX_JE:#x} -> +{RVA_AUDIO_MIX_TAIL:#x})"
            );
        }
        Err(e) => {
            eprintln!("stability_hooks: audio mix lock patch at +{RVA_AUDIO_MIX_JE:#x} skipped: {e:#}");
        }
    }
}

// ---------------------------------------------------------------------------
// 2. View-finish job unheld-object spin guard (`cf2ef8f`)
// ---------------------------------------------------------------------------

/// `frameheap_view_finish_fill_items(vis)` (`push r15; push r14; push r13`).
#[cfg(windows)]
const RVA_VIEW_FINISH: usize = 0x3_1890;
#[cfg(windows)]
const PROLOGUE_VIEW_FINISH: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55];

#[cfg(windows)]
const VIEW_AT: usize = 0x184;
#[cfg(windows)]
const VIEW_LISTS: usize = 0x856_3F08;
#[cfg(windows)]
const VIEW_LIST_STRIDE: usize = 16;
#[cfg(windows)]
const VIEW_COUNT_AT: usize = 4;
#[cfg(windows)]
const VIEW_ENTRIES_AT: usize = 8;
#[cfg(windows)]
const VIEW_ENTRY_BYTES: usize = 24;
#[cfg(windows)]
const VIEW_ENTRY_OBJECT_AT: usize = 0;
#[cfg(windows)]
const VIEW_ENTRY_ENTITY_AT: usize = 8;
#[cfg(windows)]
const VIEW_SKIP_AT: usize = 0x33C;
#[cfg(windows)]
const VIEW_SKIP_BIT: u8 = 4;
#[cfg(windows)]
const VIEW_ITEM_COUNT_AT: usize = 0x2B0;
#[cfg(windows)]
const VIEW_ITEMS_AT: usize = 0x160;
#[cfg(windows)]
const VIEW_ITEMS_MOST: usize = 23;
#[cfg(windows)]
const VIEW_ITEM_KEY_AT: usize = 0xA0;
#[cfg(windows)]
const VIEW_SHIFT: u32 = 25;
#[cfg(windows)]
const VIEW_SUB_SHIFT: u32 = 23;
#[cfg(windows)]
const VIEW_SUB_MASK: u32 = 3;
#[cfg(windows)]
const VIEW_MAP: usize = 0x876_FC48;
#[cfg(windows)]
const VIEW_MAP_GROUP: usize = 0x90;
#[cfg(windows)]
const VIEW_POOL_AT: usize = 0x30;
#[cfg(windows)]
const VIEW_POOLS: usize = 0xABB_E7C0;
#[cfg(windows)]
const VIEW_POOL_STRIDE_AT: usize = 8;
#[cfg(windows)]
const VIEW_POOL_GENERATIONS_AT: usize = 0x28;
#[cfg(windows)]
const WALK_GUARD: usize = 1 << 16;

/// Murmur3 finalizer used by the title's frame instance map: returns the
/// 7-bit control tag and the unmasked group index (`h >> 7`).
#[cfg(any(windows, test))]
fn instance_map_hash(key: u32) -> (u8, u32) {
    let mut h = key ^ (key >> 16);
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    ((h & 0x7F) as u8, h >> 7)
}

#[cfg(windows)]
static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static VIEW_FINISH_AFTER: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static UNHELD_COUNT: AtomicU64 = AtomicU64::new(0);

#[cfg(windows)]
struct ViewFinishSwapped {
    entries_at: *mut usize,
    count_at: *mut u32,
    orig_entries: usize,
    orig_count: u32,
    /// Filtered list kept alive on the heap until `on_view_finish_leave` restores
    /// the title's original list globals.
    _kept: Vec<u64>,
}

#[cfg(windows)]
struct ViewFinishRestore {
    ret: u64,
    vis: usize,
    swapped: Option<ViewFinishSwapped>,
}

#[cfg(windows)]
thread_local! {
    static VIEW_FINISH_RESTORE: RefCell<Vec<ViewFinishRestore>> = const { RefCell::new(Vec::new()) };
}

#[cfg(windows)]
unsafe fn load<T: Copy>(address: usize) -> T {
    // SAFETY: caller guarantees `address` is readable title memory.
    unsafe { (address as *const T).read_unaligned() }
}

#[cfg(windows)]
unsafe fn global<T: Copy>(address: usize) -> T {
    // SAFETY: caller guarantees `address` is an aligned global in the title image.
    unsafe { (address as *const T).read_volatile() }
}

#[cfg(windows)]
unsafe fn view_item(entity: usize, view: u32) -> usize {
    if entity == 0 {
        return 0;
    }
    // SAFETY: `entity` is alive while the view's finish job runs.
    unsafe {
        let count = (load::<u32>(entity + VIEW_ITEM_COUNT_AT) as usize).min(VIEW_ITEMS_MOST);
        for i in 0..count {
            let item: usize = load(entity + VIEW_ITEMS_AT + size_of::<u64>() * i);
            if item == 0 {
                continue;
            }
            let key: u32 = load(item + VIEW_ITEM_KEY_AT);
            if key >> VIEW_SHIFT == view && (key >> VIEW_SUB_SHIFT) & VIEW_SUB_MASK == 0 {
                return item;
            }
        }
    }
    0
}

#[cfg(windows)]
unsafe fn instance_key(image: usize, object: usize, pool: usize) -> Option<u32> {
    if object == 0 {
        return Some(0x1FFFF);
    }
    // SAFETY: `image` is the mapped `RETAIL_BUILD`; each pointer is null-checked before load.
    unsafe {
        let descriptor: usize = global(image + VIEW_POOLS + size_of::<u64>() * (pool & 0x1F));
        if descriptor == 0 {
            return None;
        }
        let base: usize = load(descriptor);
        let stride = load::<u32>(descriptor + VIEW_POOL_STRIDE_AT) as usize;
        let generations: usize = load(descriptor + VIEW_POOL_GENERATIONS_AT);
        if stride == 0 || generations == 0 || object < base {
            return None;
        }
        let index = ((object - base) / stride) as u32 & 0x1FFFF;
        let generation: u32 = load(generations + size_of::<u32>() * index as usize);
        Some(index | ((pool as u32 & 0x1F) << 17) | ((generation << 5) & 0xFFC0_0000))
    }
}

#[cfg(windows)]
unsafe fn map_holds(image: usize, key: u32) -> bool {
    // SAFETY: `image` is the mapped `RETAIL_BUILD`; groups are read only inside `groups_n`.
    unsafe {
        let groups_n = global::<u32>(image + VIEW_MAP);
        let groups: usize = global(image + VIEW_MAP + size_of::<u64>());
        if groups_n == 0 || groups == 0 || !groups_n.is_power_of_two() {
            return false;
        }
        let (tag, group_hash) = instance_map_hash(key);
        let mut group = group_hash & (groups_n - 1);
        for _ in 0..groups_n {
            let at = groups + VIEW_MAP_GROUP * group as usize;
            let mut empty = false;
            for i in 0..16 {
                let control: u8 = load(at + i);
                if control == tag && load::<u32>(at + 16 + 8 * i) == key {
                    return true;
                }
                empty |= control == 0x80;
            }
            if empty {
                return false;
            }
            group = (group + 1) & (groups_n - 1);
        }
        false
    }
}

#[cfg(windows)]
unsafe extern "C" fn on_view_finish_enter(regs: *mut victory_loader::callhook::Regs) {
    if regs.is_null() {
        return;
    }
    let image = IMAGE_BASE.load(Ordering::Acquire);
    let after = VIEW_FINISH_AFTER.load(Ordering::Acquire);
    if image == 0 || after == 0 {
        return;
    }
    // SAFETY: `regs` is the live saved register frame at entry of `frameheap_view_finish_fill_items(vis)`.
    let vis = unsafe { (*regs).rcx as usize };
    if vis == 0 {
        return;
    }
    // SAFETY: `vis` and its view list belong exclusively to this view's finish job while it runs.
    unsafe {
        let view = load::<i32>(vis + VIEW_AT);
        if view < 0 {
            return;
        }
        let list = image + VIEW_LISTS + VIEW_LIST_STRIDE * view as usize;
        let count = global::<u32>(list + VIEW_COUNT_AT) as usize;
        let entries: usize = global(list + VIEW_ENTRIES_AT);
        if entries == 0 || count == 0 || count > WALK_GUARD {
            return;
        }
        let unheld = |i: usize| -> Option<(usize, u32, usize)> {
            let entry = entries + VIEW_ENTRY_BYTES * i;
            let entity: usize = load(entry + VIEW_ENTRY_ENTITY_AT);
            if entity != 0 && load::<u8>(entity + VIEW_SKIP_AT) & VIEW_SKIP_BIT != 0 {
                return None;
            }
            let object: usize = load(entry + VIEW_ENTRY_OBJECT_AT);
            let pool = if object == 0 {
                0
            } else {
                load::<u8>(object + VIEW_POOL_AT) as usize
            };
            let key = instance_key(image, object, pool)?;
            (!map_holds(image, key)).then_some((object, key, pool))
        };
        let Some(first) = (0..count).find(|&i| unheld(i).is_some()) else {
            if victory_hle::vk_vram_residency::heapfeed_is_hooked() {
                let orig_ret = (*regs).ret;
                VIEW_FINISH_RESTORE.with(|stack| {
                    stack.borrow_mut().push(ViewFinishRestore {
                        ret: orig_ret,
                        vis,
                        swapped: None,
                    });
                });
                (*regs).ret = after as u64;
            }
            return;
        };
        let words = VIEW_ENTRY_BYTES / size_of::<u64>();
        let mut kept: Vec<u64> = Vec::with_capacity(count * words);
        let mut left = 0usize;
        for i in 0..count {
            let entry = entries + VIEW_ENTRY_BYTES * i;
            if i >= first
                && let Some((object, key, pool)) = unheld(i)
            {
                left += 1;
                let n = UNHELD_COUNT.fetch_add(1, Ordering::Relaxed);
                if n < 32 || n.is_power_of_two() {
                    let entity: usize = load(entry + VIEW_ENTRY_ENTITY_AT);
                    let low = instance_key(image, object, pool & 0xF)
                        .is_some_and(|k| map_holds(image, k));
                    eprintln!(
                        "stability_hooks: view finish: instance map lacks entry {i} of view {view}'s {count} \
                         (object {object:#x}, pool {pool}, key {key:#010x}, entity {entity:#x}, has item: {}); \
                         held under pool {}: {low}; map {} groups, {} entries; omitted to avoid infinite spin (case {})",
                        view_item(entity, view as u32) != 0,
                        pool & 0xF,
                        global::<u32>(image + VIEW_MAP),
                        global::<u32>(image + VIEW_MAP + 4),
                        n + 1,
                    );
                }
                continue;
            }
            kept.extend_from_slice(std::slice::from_raw_parts(entry as *const u64, words));
        }
        let entries_at = (list + VIEW_ENTRIES_AT) as *mut usize;
        let count_at = (list + VIEW_COUNT_AT) as *mut u32;
        let kept_ptr = kept.as_ptr() as usize;
        let orig_ret = (*regs).ret;
        VIEW_FINISH_RESTORE.with(|stack| {
            stack.borrow_mut().push(ViewFinishRestore {
                ret: orig_ret,
                vis,
                swapped: Some(ViewFinishSwapped {
                    entries_at,
                    count_at,
                    orig_entries: entries,
                    orig_count: count as u32,
                    _kept: kept,
                }),
            });
        });
        entries_at.write_volatile(kept_ptr);
        count_at.write_volatile((count - left) as u32);
        (*regs).ret = after as u64;
    }
}

#[cfg(windows)]
unsafe extern "C" fn on_view_finish_leave(_rax: u64, ret_slot: *mut u64) {
    let restore = VIEW_FINISH_RESTORE.with(|stack| stack.borrow_mut().pop());
    let Some(restore) = restore else {
        return;
    };
    let image = IMAGE_BASE.load(Ordering::Acquire);
    // SAFETY: restoring the title's own view-list globals before announcing
    // per-LOD `InstanceLists` to `heapfeed` and dropping `_kept`.
    unsafe {
        if let Some(ref sw) = restore.swapped {
            sw.entries_at.write_volatile(sw.orig_entries);
            sw.count_at.write_volatile(sw.orig_count);
        }
        super::vram_hooks::on_view_finish_returned(image, restore.vis);
        if !ret_slot.is_null() {
            *ret_slot = restore.ret;
        }
    }
    drop(restore);
}

#[cfg(windows)]
unsafe fn install_view_finish_guard(base: usize) -> bool {
    let stub = match victory_loader::callhook::after_stub(on_view_finish_leave) {
        Ok(stub) => stub,
        Err(e) => {
            eprintln!("stability_hooks: view-finish after_stub failed: {e:#}");
            return false;
        }
    };
    IMAGE_BASE.store(base, Ordering::Release);
    VIEW_FINISH_AFTER.store(stub, Ordering::Release);
    // SAFETY: caller guarantees mapped `RETAIL_BUILD` code with no title threads running yet;
    // `hook_entry` verifies exact prologue bytes before patching.
    match unsafe {
        victory_loader::callhook::hook_entry(
            base + RVA_VIEW_FINISH,
            PROLOGUE_VIEW_FINISH,
            on_view_finish_enter,
        )
    } {
        Ok(()) => {
            println!(
                "stability hook view-finish spin guard armed (+{RVA_VIEW_FINISH:#x})"
            );
            true
        }
        Err(e) => {
            eprintln!("stability_hooks: view-finish guard at +{RVA_VIEW_FINISH:#x} skipped: {e:#}");
            false
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Spatial audio fallback & COM diagnostics (`#3179`)
// ---------------------------------------------------------------------------

/// `aud_spatial_init_q` (`title+0x1E7_F580`) and its `force_stereo` flag
/// (`title+0x9AE_A534`) on `RETAIL_BUILD`.
#[cfg(any(windows, test))]
const SPATIAL_AUDIO_INIT_SPEC: victory_hle::spatial_fallback::SpatialAudioInitSpec =
    victory_hle::spatial_fallback::SpatialAudioInitSpec {
        // push rbp; push r15; push r14; push r13; push r12; push rsi; push rdi; push rbx.
        init_rva: 0x1E7_F580,
        init_entry: &[
            0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53,
        ],
        init_rip_relative: &[],
        force_stereo_rva: 0x9AE_A534,
    };

#[cfg(windows)]
unsafe fn install_spatial_audio_fallback(base: usize) {
    if !victory_hle::spatial_fallback::enabled() {
        println!(
            "stability_hooks: spatial audio fallback disabled ({}=0)",
            victory_hle::spatial_fallback::ENV_SPATIAL_FALLBACK
        );
        return;
    }
    // SAFETY: caller guarantees mapped `RETAIL_BUILD` code with no title threads running yet;
    // `victory_loader::detour` verifies exact prologue bytes before patching.
    match unsafe { victory_hle::spatial_fallback::install(base, &SPATIAL_AUDIO_INIT_SPEC) } {
        Ok(()) => {
            println!(
                "stability hook spatial audio fallback armed (+{:#x}, force_stereo +{:#x})",
                SPATIAL_AUDIO_INIT_SPEC.init_rva, SPATIAL_AUDIO_INIT_SPEC.force_stereo_rva
            );
        }
        Err(e) => {
            eprintln!(
                "stability_hooks: spatial audio fallback at +{:#x} skipped: {e}",
                SPATIAL_AUDIO_INIT_SPEC.init_rva
            );
        }
    }
}

/// Installs stability hooks for `RETAIL_BUILD` (audio mix unlock patch,
/// spatial audio fallback detour, and view-finish unheld-object spin guard).
/// Fails soft with a warning on any build or byte mismatch.
///
/// # Safety
/// `image_base` must be the mapped title image with no title threads running yet.
#[cfg(windows)]
pub(super) unsafe fn install(original_hash_hex: &str, image_base: usize) {
    if !original_hash_hex.eq_ignore_ascii_case(native_1440p::RETAIL_BUILD) {
        eprintln!(
            "stability_hooks: skipped (build {original_hash_hex} != retail)"
        );
        return;
    }
    // SAFETY: verified `RETAIL_BUILD` mapped at `image_base`, no title threads running yet.
    unsafe {
        install_audio_mix_unlock(image_base);
        install_spatial_audio_fallback(image_base);
        let view_finish_ok = install_view_finish_guard(image_base);
        super::vram_hooks::install(image_base, view_finish_ok);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_audio_init_spec_validates_for_detour() {
        assert_eq!(SPATIAL_AUDIO_INIT_SPEC.init_rva, 0x1E7_F580);
        assert_eq!(SPATIAL_AUDIO_INIT_SPEC.force_stereo_rva, 0x9AE_A534);
        assert_eq!(SPATIAL_AUDIO_INIT_SPEC.init_entry.len(), 12);
        victory_loader::detour::validate_displaced(
            SPATIAL_AUDIO_INIT_SPEC.init_entry,
            SPATIAL_AUDIO_INIT_SPEC.init_rip_relative,
        )
        .expect("retail aud_spatial_init_q prologue must be valid for detour");
    }

    #[test]
    fn audio_mix_early_return_retargets_to_unlocking_exit() {
        let next = RVA_AUDIO_MIX_JE as i64 + 6;
        let old = i32::from_le_bytes(OLD_AUDIO_MIX_JE[2..].try_into().unwrap()) as i64;
        assert_eq!(OLD_AUDIO_MIX_JE[..2], [0x0F, 0x84], "expected je rel32");
        assert!(
            next + old > RVA_AUDIO_MIX_TAIL as i64,
            "plain epilogue must follow the unlocking exit"
        );
        let new = audio_mix_je_patched(RVA_AUDIO_MIX_JE, RVA_AUDIO_MIX_TAIL).expect("in reach");
        assert_eq!(new, [0x0F, 0x84, 0x32, 0x05, 0x00, 0x00]);
        let rel = i32::from_le_bytes(new[2..].try_into().unwrap()) as i64;
        assert_eq!(next + rel, RVA_AUDIO_MIX_TAIL as i64);
    }

    #[test]
    fn instance_map_hash_splits_tag_and_group() {
        let (tag, group) = instance_map_hash(0x1FFFF);
        assert!(tag < 0x80, "control tag must use only the low 7 bits");
        assert_eq!(instance_map_hash(0x1FFFF), (tag, group));
        assert_ne!(instance_map_hash(0x1FFFF), instance_map_hash(0x20000));
    }
}
