//! Detours: our code in place of a title function, which stays callable.
//!
//! ```text
//! function:  jmp relay              ; E9 rel32, over its first instructions
//! relay:     jmp [rip+0]; <hook>    ; FF 25 00000000, imm64
//! original:  <the instructions the jump displaced>
//!            jmp [rip+0]; <function + their length>
//! ```
//!
//! The relay and the copy lie in a page of ours within reach of a 32-bit
//! jump of the function (as the TLS thunks do, `crate::tls`); the hook may
//! lie anywhere. Calling `original` runs the function as it was: no
//! register is touched on either way, and from the end of the displaced
//! instructions on the function's frame and unwind data are its own (a
//! stack walk from inside it passes through the hook's frame to the
//! title's caller). The copy itself has no unwind data: a walk of a thread
//! caught in those few instructions reads it as a leaf.
//!
//! There is no instruction decoder here. The caller names the displaced bytes
//! (whole instructions, five bytes or more, from the disassembly of the one
//! build the hook is for), and they are compared with the image before
//! anything is written, so another build is refused and not broken. A moved
//! instruction needs one thing changed, a RIP-relative displacement, and the
//! caller says where those lie. Relative branches and calls cannot be
//! displaced, nor can instructions another branch of the function jumps to.

#[cfg(windows)]
use std::sync::Mutex;
#[cfg(windows)]
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(windows)]
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{
    PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect,
};
#[cfg(windows)]
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// `jmp [rip+0]`, followed by an 8-byte absolute target address.
const JUMP: [u8; 6] = [0xFF, 0x25, 0, 0, 0, 0];
const JUMP_LEN: usize = JUMP.len() + 8;
/// The most bytes a detour displaces: a five-byte jump can end inside an
/// instruction of up to fifteen.
pub const MAX_DISPLACED: usize = 19;
/// One detour's room in a page: the relay, the copy and the jump back.
const SLOT: usize = (JUMP_LEN + MAX_DISPLACED + JUMP_LEN).next_multiple_of(16);
#[cfg(windows)]
const PAGE: usize = 0x1000;
/// How far from a function a page of an earlier detour may lie to serve it
/// too. A new page lies within 1 GiB (`crate::tls::near`), and a 32-bit
/// displacement reaches 2 GiB: the rest is for what the displaced
/// instructions address, elsewhere in the function's image.
#[cfg(windows)]
const REACH: usize = 0x6000_0000;

/// Our pages and how much of each is used.
#[cfg(windows)]
static PAGES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum DetourError {
    #[error(
        "a detour displaces 5 to {MAX_DISPLACED} bytes and a patch as many as it replaces, not {0}"
    )]
    Length(usize),
    #[error("a displacement at {0} is not inside the displaced bytes")]
    Displacement(usize),
    #[error("the code at {0:#x} is not the code the hook was written for")]
    OtherCode(usize),
    #[error("no free page near {0:#x}")]
    NoRoom(usize),
    #[error("{0:#x} is out of reach of a 32-bit displacement")]
    Reach(usize),
    #[error("the code at {0:#x} cannot be made writable")]
    Protect(usize),
}

/// Generated trampoline and entry-patch bytes for one detour.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrampolineLayout {
    /// Relay (`jmp [rip+0]; <hook>`), relocated displaced instructions, and
    /// jump back (`jmp [rip+0]; <target + displaced.len()>`).
    pub code: Vec<u8>,
    /// Offset within `code` where the original-function trampoline begins.
    pub copy_offset: usize,
    /// Bytes written over `target..target + displaced.len()`: `E9 rel32` plus
    /// `0xCC` traps over any remaining displaced bytes.
    pub entry_patch: Vec<u8>,
}

/// Validates displaced instruction bounds and RIP-relative offsets.
pub fn validate_displaced(displaced: &[u8], rip_relative: &[usize]) -> Result<(), DetourError> {
    let len = displaced.len();
    if !(5..=MAX_DISPLACED).contains(&len) {
        return Err(DetourError::Length(len));
    }
    if let Some(&at) = rip_relative
        .iter()
        .find(|&&at| at.checked_add(4).is_none_or(|end| end > len))
    {
        return Err(DetourError::Displacement(at));
    }
    Ok(())
}

/// Builds the relay, relocated displaced instructions, jump back, and entry
/// patch for a detour at `target` whose trampoline will live at `relay`.
pub fn build_trampoline(
    target: usize,
    relay: usize,
    displaced: &[u8],
    rip_relative: &[usize],
    hook: usize,
) -> Result<TrampolineLayout, DetourError> {
    validate_displaced(displaced, rip_relative)?;
    let len = displaced.len();
    let copy = relay.wrapping_add(JUMP_LEN);

    let mut code = Vec::with_capacity(SLOT);
    code.extend_from_slice(&JUMP);
    code.extend_from_slice(&(hook as u64).to_le_bytes());
    code.extend_from_slice(displaced);
    for &at in rip_relative {
        // The operand is where it was; the instruction is not.
        let field = JUMP_LEN + at;
        let old = i32::from_le_bytes(code[field..field + 4].try_into().expect("four bytes"));
        let aimed = target
            .wrapping_add(at)
            .wrapping_add(4)
            .wrapping_add_signed(old as isize);
        let from = copy.wrapping_add(at).wrapping_add(4);
        let new = i32::try_from((aimed as i128) - (from as i128))
            .map_err(|_| DetourError::Reach(aimed))?;
        code[field..field + 4].copy_from_slice(&new.to_le_bytes());
    }
    code.extend_from_slice(&JUMP);
    code.extend_from_slice(&(target.wrapping_add(len) as u64).to_le_bytes());

    let jump = i32::try_from((relay as i128) - (target.wrapping_add(5) as i128))
        .map_err(|_| DetourError::Reach(relay))?;

    let mut entry_patch = vec![0xCCu8; len];
    entry_patch[0] = 0xE9;
    entry_patch[1..5].copy_from_slice(&jump.to_le_bytes());

    Ok(TrampolineLayout {
        code,
        copy_offset: JUMP_LEN,
        entry_patch,
    })
}

/// Puts `hook` in place of the function at `target`, whose first bytes are
/// `displaced`, and stores in `original` what to call for the function as
/// it was (same signature), before the first call can reach the hook.
/// `rip_relative` holds the offsets in `displaced` of the 32-bit
/// displacements of RIP-relative operands. On an error the function is as
/// it was.
///
/// # Safety
/// `target` is the start of a function in mapped code whose first
/// `displaced.len()` bytes are whole instructions that no branch targets and
/// that hold no relative branch; `hook` has the function's signature and
/// lives as long as the process; no thread is executing those bytes (the
/// write over them is not atomic: detours go in before the title runs).
#[cfg(windows)]
pub unsafe fn detour(
    target: usize,
    displaced: &[u8],
    rip_relative: &[usize],
    hook: usize,
    original: &AtomicUsize,
) -> Result<(), DetourError> {
    // SAFETY: forwarded from `detour`'s safety contract.
    unsafe { detour_in(&PAGES, target, displaced, rip_relative, hook, original) }
}

#[cfg(windows)]
unsafe fn detour_in(
    pages_pool: &Mutex<Vec<(usize, usize)>>,
    target: usize,
    displaced: &[u8],
    rip_relative: &[usize],
    hook: usize,
    original: &AtomicUsize,
) -> Result<(), DetourError> {
    validate_displaced(displaced, rip_relative)?;
    let len = displaced.len();
    // SAFETY: mapped code, by contract.
    if unsafe { std::slice::from_raw_parts(target as *const u8, len) } != displaced {
        return Err(DetourError::OtherCode(target));
    }

    let mut pages = pages_pool.lock().unwrap_or_else(|e| e.into_inner());
    let serves =
        |&(page, used): &(usize, usize)| page.abs_diff(target) <= REACH && used + SLOT <= PAGE;
    let index = match pages.iter().position(serves) {
        Some(index) => index,
        None => {
            let page = crate::tls::near(target, 0).map_err(|_| DetourError::NoRoom(target))?;
            pages.push((page as usize, 0));
            pages.len() - 1
        }
    };
    let (page, used) = pages[index];
    let relay = page + used;
    let layout = build_trampoline(target, relay, displaced, rip_relative, hook)?;
    let copy = relay + layout.copy_offset;

    // SAFETY: our page, executable whenever a detour in it can run (other
    // slots of it may be running now); then the function's first bytes, by
    // contract, made writable for the jump and given their protection back.
    unsafe {
        let mut target_old = 0u32;
        if VirtualProtect(target as *const _, len, PAGE_EXECUTE_READWRITE, &mut target_old) == 0 {
            return Err(DetourError::Protect(target));
        }
        let mut page_old = 0u32;
        if VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READWRITE, &mut page_old) == 0 {
            VirtualProtect(target as *const _, len, target_old, &mut target_old);
            return Err(DetourError::Protect(page));
        }
        std::ptr::copy_nonoverlapping(layout.code.as_ptr(), relay as *mut u8, layout.code.len());
        VirtualProtect(page as *const _, PAGE, PAGE_EXECUTE_READ, &mut page_old);
        FlushInstructionCache(GetCurrentProcess(), relay as *const _, layout.code.len());

        // Commit the relay slot and publish `original` only after both
        // `VirtualProtect` calls succeed, and before patching `target`.
        pages[index].1 = used + SLOT;
        original.store(copy, Ordering::Release);

        let entry = std::slice::from_raw_parts_mut(target as *mut u8, len);
        entry.copy_from_slice(&layout.entry_patch);
        VirtualProtect(target as *const _, len, target_old, &mut target_old);
        FlushInstructionCache(GetCurrentProcess(), target as *const _, len);
    }
    tracing::trace!(
        target = format_args!("{target:#x}"),
        relay = format_args!("{relay:#x}"),
        hook = format_args!("{hook:#x}"),
        "detour: placed"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_displaced_lengths() {
        let target = 0x0000_7FF6_01E7_F580usize;
        let relay = 0x0000_7FF6_0000_0000usize;
        let hook = 0x0000_7FF7_1234_5678usize;

        assert_eq!(
            build_trampoline(target, relay, &[], &[], hook),
            Err(DetourError::Length(0))
        );
        assert_eq!(
            build_trampoline(target, relay, &[0x90; 4], &[], hook),
            Err(DetourError::Length(4))
        );
        assert_eq!(
            build_trampoline(target, relay, &[0x90; MAX_DISPLACED + 1], &[], hook),
            Err(DetourError::Length(MAX_DISPLACED + 1))
        );
        assert!(build_trampoline(target, relay, &[0x90; 5], &[], hook).is_ok());
        assert!(build_trampoline(target, relay, &[0x90; MAX_DISPLACED], &[], hook).is_ok());
    }

    #[test]
    fn rejects_out_of_bounds_rip_relative_displacement() {
        let displaced = [0x8B, 0x05, 0x10, 0x00, 0x00, 0x00]; // len = 6
        assert_eq!(validate_displaced(&displaced, &[2]), Ok(()));
        assert_eq!(
            validate_displaced(&displaced, &[3]),
            Err(DetourError::Displacement(3))
        );
        assert_eq!(
            validate_displaced(&displaced, &[usize::MAX]),
            Err(DetourError::Displacement(usize::MAX))
        );
    }

    #[test]
    fn builds_spatial_audio_init_trampoline_layout() {
        // Exact prologue of `aud_spatial_init_q` (`title+0x1E7_F580`):
        // push rbp; push r15; push r14; push r13; push r12; push rsi; push rdi; push rbx.
        let displaced: [u8; 12] = [
            0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53,
        ];
        let target = 0x0000_6FFF_F2BF_F580usize;
        let relay = 0x0000_6FFF_F0D7_0000usize;
        let hook = 0x0000_0001_4012_3456usize;

        let layout =
            build_trampoline(target, relay, &displaced, &[], hook).expect("trampoline builds");
        assert_eq!(layout.copy_offset, JUMP_LEN);
        assert_eq!(layout.code.len(), JUMP_LEN + displaced.len() + JUMP_LEN);
        assert!(layout.code.len() <= SLOT);

        // Relay: jmp [rip+0]; <hook>
        assert_eq!(&layout.code[0..6], &JUMP);
        assert_eq!(&layout.code[6..14], &(hook as u64).to_le_bytes());
        // Original trampoline: displaced prologue + jmp [rip+0]; <target + 12>
        assert_eq!(&layout.code[14..26], &displaced);
        assert_eq!(&layout.code[26..32], &JUMP);
        assert_eq!(&layout.code[32..40], &((target + 12) as u64).to_le_bytes());

        // Entry patch: E9 <rel32 to relay> followed by 7 int3 traps.
        assert_eq!(layout.entry_patch.len(), displaced.len());
        assert_eq!(layout.entry_patch[0], 0xE9);
        let rel = i32::from_le_bytes(layout.entry_patch[1..5].try_into().unwrap());
        assert_eq!((target + 5).wrapping_add_signed(rel as isize), relay);
        assert!(layout.entry_patch[5..].iter().all(|&b| b == 0xCC));
    }

    #[test]
    fn relocates_rip_relative_displacement_above_and_below() {
        // mov eax, dword ptr [rip + 0x10] (6 bytes, disp32 at offset 2)
        let displaced = [0x8B, 0x05, 0x10, 0x00, 0x00, 0x00];
        let target = 0x0000_7FF6_1000_0000usize;
        let expected_aimed = target + 6 + 0x10;
        let hook = 0x0000_7FF8_0000_1234usize;

        for relay in [target - 0x0020_0000, target + 0x0035_0000] {
            let layout = build_trampoline(target, relay, &displaced, &[2], hook)
                .expect("relocation in reach");
            let copy = relay + layout.copy_offset;
            let relocated = i32::from_le_bytes(
                layout.code[layout.copy_offset + 2..layout.copy_offset + 6]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(
                (copy + 6).wrapping_add_signed(relocated as isize),
                expected_aimed,
                "relocated RIP operand must still resolve to original target"
            );
        }
    }

    #[test]
    fn rejects_out_of_reach_relay_and_rip_target() {
        let displaced = [0x8B, 0x05, 0x10, 0x00, 0x00, 0x00];
        let target = 0x0000_7FF6_1000_0000usize;
        let hook = 0x0000_7FF8_0000_1234usize;

        // Relay > 2 GiB away from target.
        let far_relay = target + 0x9000_0000;
        assert_eq!(
            build_trampoline(target, far_relay, &displaced, &[], hook),
            Err(DetourError::Reach(far_relay))
        );

        // Relay within 2 GiB of target, but RIP-relative target is > 2 GiB away from copy.
        let disp = 0x7000_0000i32;
        let mut far_rip = [0x8B, 0x05, 0, 0, 0, 0];
        far_rip[2..6].copy_from_slice(&disp.to_le_bytes());
        let below_relay = target - 0x2000_0000;
        let aimed = (target + 6).wrapping_add_signed(disp as isize);
        assert_eq!(
            build_trampoline(target, below_relay, &far_rip, &[2], hook),
            Err(DetourError::Reach(aimed))
        );
    }
}

#[cfg(all(test, windows))]
mod win_tests {
    use super::*;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
        MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile, VirtualAlloc, VirtualFree,
    };

    #[test]
    fn detour_failed_target_protect_leaves_original_and_pages_unchanged() {
        extern "system" fn dummy_hook() {}

        let stub = [0x90u8; 5];
        // SAFETY: Win32 section creation, view mapping, and cleanup.
        unsafe {
            let mapping = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                PAGE as u32,
                std::ptr::null(),
            );
            assert!(!mapping.is_null());

            let rw = MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, PAGE);
            assert!(!rw.Value.is_null());
            std::ptr::copy_nonoverlapping(stub.as_ptr(), rw.Value.cast::<u8>(), stub.len());
            assert_ne!(UnmapViewOfFile(rw), 0);

            let ro = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, PAGE);
            assert!(!ro.Value.is_null());

            let target = ro.Value as usize;
            let original = AtomicUsize::new(0);
            let local_pages: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

            let err = detour_in(
                &local_pages,
                target,
                &stub,
                &[],
                dummy_hook as *const () as usize,
                &original,
            )
            .expect_err("VirtualProtect(PAGE_EXECUTE_READWRITE) must fail on FILE_MAP_READ view");
            assert!(
                matches!(err, DetourError::Protect(addr) if addr == target),
                "unexpected error: {err:?}"
            );
            assert_eq!(original.load(Ordering::Acquire), 0);
            let used_after: usize = local_pages
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .map(|&(_, used)| used)
                .sum();
            assert_eq!(used_after, 0);

            for (page, _) in local_pages.into_inner().unwrap_or_else(|e| e.into_inner()) {
                assert_ne!(VirtualFree(page as *mut _, 0, MEM_RELEASE), 0);
            }
            assert_ne!(UnmapViewOfFile(ro), 0);
            assert_ne!(CloseHandle(mapping), 0);
        }
    }

    #[test]
    fn detour_relocates_rip_relative_instruction_and_runs_original_trampoline() {
        static ORIG: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn hook(x: u32) -> u32 {
            // SAFETY: `ORIG` holds the trampoline matching `extern "system" fn(u32) -> u32`.
            let orig: extern "system" fn(u32) -> u32 =
                unsafe { std::mem::transmute(ORIG.load(Ordering::Acquire)) };
            orig(x) + 100
        }

        let displaced = [0x8B, 0x05, 0x0A, 0x00, 0x00, 0x00];
        let mut page_bytes = [0u8; 20];
        page_bytes[0..6].copy_from_slice(&displaced);
        page_bytes[6..9].copy_from_slice(&[0x01, 0xC8, 0xC3]);
        page_bytes[16..20].copy_from_slice(&42u32.to_le_bytes());

        // SAFETY: allocate private executable page, verify baseline call, detour, and free.
        unsafe {
            let mem = VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            assert!(!mem.is_null());
            std::ptr::copy_nonoverlapping(page_bytes.as_ptr(), mem.cast::<u8>(), page_bytes.len());
            let mut old = 0u32;
            assert_ne!(VirtualProtect(mem, PAGE, PAGE_EXECUTE_READ, &mut old), 0);
            FlushInstructionCache(GetCurrentProcess(), mem, page_bytes.len());

            let func: extern "system" fn(u32) -> u32 = std::mem::transmute(mem);
            assert_eq!(func(5), 47);

            ORIG.store(0, Ordering::Release);
            detour(
                mem as usize,
                &displaced,
                &[2],
                hook as *const () as usize,
                &ORIG,
            )
            .expect("detour must succeed on executable page");
            assert_ne!(ORIG.load(Ordering::Acquire), 0);
            assert_eq!(func(5), 147);

            assert_ne!(VirtualFree(mem, 0, MEM_RELEASE), 0);
        }
    }
}
