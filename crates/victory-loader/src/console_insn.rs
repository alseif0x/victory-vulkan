//! Instructions the console's CPU (Zen 2) has and an Intel PC's lacks, emulated: the title's
//! code raises STATUS_ILLEGAL_INSTRUCTION on them (the title zeroes memory with a `clzero` loop at
//! its first frames), and the vectored handler steps over them here.
//!
//! On hosts without native `CLZERO`, [`patch_clzero_loops`] also scans freshly mapped executable
//! sections at load time and rewrites `clzero` zeroing loops into calls to native register-preserving
//! zeroing thunks (`#4648`), eliminating `#UD` VEH traps for patched sites while keeping the VEH
//! handler intact as a fallback for any unpatched or unaligned site.
//!
//! Ported from XCL (github.com/ivall/xcl, GPL-2.0-only): `insn.rs` (decoder, as
//! `console_insn_decode.rs`, unchanged) and `eh.rs` `emulate_console_only`, plus VODKA's `#4648`
//! load-time `clzero` loop patcher.

#[cfg(any(windows, test))]
#[path = "console_insn_decode.rs"]
mod decode;

#[cfg(windows)]
mod veh {
use super::decode::{self, ConsoleOnly};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;

const CONTINUE_EXECUTION: i32 = -1;

/// Whether what Windows said about memory is remembered per thread (the regions it found
/// writable, the code bytes it found readable) and not asked again at every emulated
/// instruction. A query walks the pages of the region it answers for: asked from outside, it
/// took 2-9 ms in the title's heaps of 0.6-2.2 GB and 89 ms in its 6.2 GB page pool (run 30),
/// and the title zeroes blocks of them with `clzero` loops all through a frame: six of its
/// threads spent 25-78 % of their time inside that query (runs 29 and 30), about 27 s of
/// processor time in Windows per 9 s frame. On by default; `VICTORY_CLZERO_ASK=1` asks every
/// time, as before.
fn remembers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLZERO_ASK").is_none_or(|v| v != "1"))
}

/// Answers a remembered region gives before Windows is asked about it again: one freed or
/// protected meanwhile is forgotten then.
const ANSWERS: u32 = 4096;

thread_local! {
    /// The regions Windows last said are committed and writable (start, end), newest first,
    /// and the answers they gave since they were emptied.
    static WRITABLE: Cell<([(usize, usize); 4], u32)> = const { Cell::new(([(0, 0); 4], 0)) };
    /// Faulting addresses and the code bytes found readable there, newest first.
    static CODE: Cell<[(usize, usize); 8]> = const { Cell::new([(0, 0); 8]) };
}

/// Instructions emulated, the times Windows was asked about memory for them, and the bytes
/// `clzero` loops zeroed, since the start.
pub(super) static EMULATED: AtomicU64 = AtomicU64::new(0);
pub(super) static ASKED: AtomicU64 = AtomicU64::new(0);
static ZEROED: AtomicU64 = AtomicU64::new(0);

/// Whether `monitorx` and `mwaitx` are replaced in the title's code the first time they fault
/// (`monitorx` by a 3-byte no-op, `mwaitx` by `pause` and a no-op), so that they never fault
/// again. Emulated, each pass of such a wait loop is two trips into Windows and back, through
/// every vectored handler, and no lighter a wait for it: the emulation does no more than
/// `pause` either, and the loop looks at its value again after it. On by default;
/// `VICTORY_PATCH_WAITS=0` emulates each time, as before.
fn patches_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PATCH_WAITS").is_none_or(|v| v != "0"))
}

/// What replaces the 3 bytes of a wait instruction.
fn wait_patch(what: ConsoleOnly) -> Option<[u8; 3]> {
    match what {
        ConsoleOnly::Monitorx => Some([0x0f, 0x1f, 0x00]),
        ConsoleOnly::Mwaitx => Some([0xf3, 0x90, 0x90]),
        _ => None,
    }
}

/// Whether a `clzero` loop ([`ConsoleOnly::ClzeroLoop`]) is replaced the first time it faults
/// by a jump to the same loop with plain stores ([`clzero_stub`]). Run cpu-5 (the dorm): 25,000
/// exceptions a second, 2,100 a frame, at five such loops of one function of the title, for
/// some kilobytes each; ten times what the wait instructions raised. On by default;
/// `VICTORY_PATCH_CLZERO=0` emulates each time, as before.
fn patches_clzero() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PATCH_CLZERO").is_none_or(|v| v != "0"))
}

/// `jmp rel32` at `at` to `to`, if it reaches.
pub(crate) fn jump(at: usize, to: usize) -> Option<[u8; 5]> {
    let rel = i32::try_from(to as i64 - (at as i64 + 5)).ok()?;
    let [a, b, c, d] = rel.to_le_bytes();
    Some([0xe9, a, b, c, d])
}

/// The `clzero` loop of 12 bytes at `at` with plain stores, as code at `stub`: every register
/// and the flags come out as the loop leaves them. `cmp` is its `cmp rax, reg` (3 bytes, the
/// register not `rax`), `None` for another form. (The scratch register is saved on the stack
/// and back before the compare, whose register it may be.)
fn clzero_stub(at: usize, stub: usize, cmp: [u8; 3]) -> Option<Vec<u8>> {
    if !matches!(cmp[0], 0x48 | 0x4c) || cmp[1] != 0x39 || cmp[2] & 0xc7 != 0xc0 || (cmp[0] == 0x48 && cmp[2] == 0xc0) {
        return None;
    }
    let mut code = vec![
        0x51, // push rcx
        0x48, 0x89, 0xc1, // mov rcx, rax
        0x48, 0x83, 0xe1, 0xc0, // and rcx, -64
    ];
    for k in 0..8 {
        code.extend([0x48, 0xc7, 0x41, k * 8, 0, 0, 0, 0]); // mov qword [rcx + 8k], 0
    }
    code.push(0x59); // pop rcx
    code.extend([0x48, 0x83, 0xc0, 0x40]); // add rax, 0x40
    code.extend(cmp);
    let back = -(code.len() as i64 + 2);
    code.extend([0x72, i8::try_from(back).ok()? as u8]); // jb the start
    let end = stub + code.len();
    code.extend(jump(end, at + 12)?);
    Some(code)
}

/// Whether SSE4a `extrq` / `insertq` with immediate length and index are replaced the first
/// time they fault by a jump to the same operation in SSE2 ([`sse4a_stub`]). Run 19:19 of
/// 2026-11-28: one `insertq xmm0, xmm1, 16, 16` faulted about 3,700 times a second. On by
/// default; `VICTORY_PATCH_SSE4A=0` emulates each time, as before.
fn patches_sse4a() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PATCH_SSE4A").is_none_or(|v| v != "0"))
}

/// `op xmm(reg), xmm(rm)` with `prefix`.
fn xmm_rr(prefix: u8, op: &[u8], reg: u8, rm: u8) -> Vec<u8> {
    let rex = 0x40 | (reg >> 3 & 1) << 2 | (rm >> 3 & 1);
    let mut code = vec![prefix];
    if rex != 0x40 {
        code.push(rex);
    }
    code.push(0x0f);
    code.extend(op);
    code.push(0xc0 | (reg & 7) << 3 | (rm & 7));
    code
}

/// `op xmm(reg), [rsp]` with `prefix`.
fn xmm_rsp(prefix: u8, op: u8, reg: u8) -> Vec<u8> {
    let mut code = vec![prefix];
    if reg >= 8 {
        code.push(0x44);
    }
    code.extend([0x0f, op, 0x04 | (reg & 7) << 3, 0x24]);
    code
}

/// SSE4a `extrq` / `insertq` with immediate length and index as SSE2 code at `stub`, then a
/// jump back past the `len` bytes of the instruction at `at`: the low quadword as
/// [`decode::extrq`] / [`decode::insertq`] give it, the high one zeroed, as the emulation does.
/// Registers other than the destination and the flags come out unchanged (`insertq` borrows a
/// third XMM register, kept on the stack meanwhile).
fn sse4a_stub(at: usize, len: usize, what: ConsoleOnly, stub: usize) -> Option<Vec<u8>> {
    let ones = |l: u8| match l & 63 {
        0 => u64::MAX,
        l => (1u64 << l) - 1,
    };
    // (instruction end, constant index) of each `pand xmm, [rip + constant]`.
    let mut fix = Vec::new();
    let mut code = Vec::new();
    let pand_const = |code: &mut Vec<u8>, fix: &mut Vec<(usize, usize)>, reg: u8, k: usize| {
        code.push(0x66);
        if reg >= 8 {
            code.push(0x44);
        }
        code.extend([0x0f, 0xdb, 0x05 | (reg & 7) << 3, 0, 0, 0, 0]);
        fix.push((code.len(), k));
    };
    let consts: Vec<u64> = match what {
        ConsoleOnly::Extrq { dst, src: None, len: l, idx } => {
            let mut shift = xmm_rr(0x66, &[0x73], 2, dst); // psrlq dst, idx
            shift.push(idx & 63);
            code.extend(shift);
            pand_const(&mut code, &mut fix, dst, 0);
            vec![ones(l)]
        }
        ConsoleOnly::Insertq { dst, src, reg: false, len: l, idx } => {
            let idx = idx & 63;
            let field = ones(l) << idx;
            let t = (0..16).find(|&r| r != dst && r != src)?;
            code.extend([0x48, 0x8d, 0x64, 0x24, 0xf0]); // lea rsp, [rsp - 16]
            code.extend(xmm_rsp(0xf3, 0x7f, t)); // movdqu [rsp], t
            code.extend(xmm_rr(0x66, &[0x6f], t, src)); // movdqa t, src
            pand_const(&mut code, &mut fix, t, 0);
            let mut shift = xmm_rr(0x66, &[0x73], 6, t); // psllq t, idx
            shift.push(idx);
            code.extend(shift);
            pand_const(&mut code, &mut fix, dst, 1);
            code.extend(xmm_rr(0x66, &[0xeb], dst, t)); // por dst, t
            code.extend(xmm_rsp(0xf3, 0x6f, t)); // movdqu t, [rsp]
            code.extend([0x48, 0x8d, 0x64, 0x24, 0x10]); // lea rsp, [rsp + 16]
            vec![ones(l), !field]
        }
        _ => return None,
    };
    code.extend(jump(stub + code.len(), at + len)?);
    // The constants 16-aligned (`pand` from memory wants it; the stub starts 16-aligned).
    code.resize(code.len().next_multiple_of(16), 0xcc);
    let base = code.len();
    for c in &consts {
        code.extend(c.to_le_bytes());
        code.extend(0u64.to_le_bytes());
    }
    for (end, k) in fix {
        let rel = i32::try_from(base + 16 * k - end).ok()?;
        code[end - 4..end].copy_from_slice(&rel.to_le_bytes());
    }
    Some(code)
}

/// Replaces the SSE4a instruction at `at`, whose `len` bytes are `code`, by a jump to its
/// [`sse4a_stub`]: whether it did.
///
/// # Safety
/// `at` is in the title's code, which stays mapped.
unsafe fn patch_sse4a(at: usize, code: &[u8], what: ConsoleOnly) -> bool {
    let len = code.len();
    if !(5..=16).contains(&len) || (at & 15) + len > 16 {
        return false;
    }
    let Some(stub) = put_stub(at, |stub| sse4a_stub(at, len, what, stub)) else {
        return false;
    };
    let Some(jump) = jump(at, stub) else { return false };
    let mut new = [0x90u8; 16];
    new[..5].copy_from_slice(&jump);
    let mut was = [0u8; 16];
    was[..len].copy_from_slice(code);
    // SAFETY: the title's code, where the instruction just faulted; the stub does what it does.
    unsafe {
        match len {
            5 => patch::<5>(at, was[..5].try_into().unwrap(), new[..5].try_into().unwrap()),
            6 => patch::<6>(at, was[..6].try_into().unwrap(), new[..6].try_into().unwrap()),
            7 => patch::<7>(at, was[..7].try_into().unwrap(), new[..7].try_into().unwrap()),
            8 => patch::<8>(at, was[..8].try_into().unwrap(), new[..8].try_into().unwrap()),
            _ => false,
        }
    }
}

/// Room for [`clzero_stub`]s near the title's code: where each area is and the bytes used.
/// A `jmp rel32` reaches 2 GB, and the title's DLLs can lie further than that from its exe
/// (and from each other), so a loop the areas so far cannot reach gets one of its own near it.
/// With a single area made near the first loop, a loop out of its reach was quietly left to
/// the emulation (the clzero test failed about one run in four for it: its pages land anywhere).
static STUBS: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
/// Areas made at most: 16 of 64 KiB, never freed.
const STUB_AREAS: usize = 16;
pub(crate) const STUBS_LEN: usize = 64 << 10;

/// Writes the stub `body` builds for its address into a [`STUBS`] region within reach of a
/// `jmp rel32` at `at` (a new region when none is): where it is. (Used for [`sse4a_stub`]s;
/// [`patch_clzero`] does the same with its own loop.)
fn put_stub(at: usize, body: impl FnOnce(usize) -> Option<Vec<u8>>) -> Option<usize> {
    let reach = |place: usize| jump(at, place).is_some() && jump(at, place + STUBS_LEN).is_some();
    let mut stubs = STUBS.lock().unwrap_or_else(|e| e.into_inner());
    let room = match stubs.iter().position(|&(place, used)| reach(place) && used + 256 <= STUBS_LEN) {
        Some(i) => i,
        // (as many areas at most as the clzero stubs may make)
        None if stubs.len() < STUB_AREAS => {
            stubs.push((near(at)?, 0));
            stubs.len() - 1
        }
        None => return None,
    };
    let (place, used) = &mut stubs[room];
    let stub = *place + *used;
    let body = body(stub)?;
    if *used + body.len() > STUBS_LEN {
        return None;
    }
    // SAFETY: inside the memory made for it, which nothing runs yet.
    unsafe { std::ptr::copy_nonoverlapping(body.as_ptr(), stub as *mut u8, body.len()) };
    *used += body.len().next_multiple_of(16);
    Some(stub)
}

/// Memory for code within reach of a `jmp rel32` at `at`.
pub(crate) fn near(at: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
    let at = at & !0xffff;
    (0x10_0000..0x7000_0000).step_by(0x10_0000).flat_map(|d| [at.checked_sub(d), at.checked_add(d)]).flatten().find_map(|place| {
        // SAFETY: reserves free memory at that address or fails.
        let got = unsafe { VirtualAlloc(place as *const _, STUBS_LEN, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as usize;
        (got != 0).then_some(got)
    })
}

/// Zeroes the 64-byte line at `line` with ordinary stores, for a line [`writable`] refused that
/// is committed or reserved all the same: write-protected on purpose, as the write-watch guards
/// over title memory make it (`victory-gpu`'s `watch`), whose vectored handler opens a guarded
/// block for the title's own stores. The console's `clzero` faults into such a handler as any
/// store does; here it is an illegal instruction that handler never sees, so refusing the line
/// left that exception unhandled and ended the run (`0xc000001d` 22 minutes into the opening on
/// an Intel CPU, the 12-byte loop). These stores fault inside this handler instead, the guard
/// opens the block and they complete, as [`writable_to`]'s remembered regions already rely on;
/// a fault nothing resolves ends the run, as the title's own store would. False, with nothing
/// written, for free memory: the exception stays the title's.
///
/// # Safety
/// The title owns the line, as it owns the line of the instruction being emulated.
unsafe fn zero_through_fault(line: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let found = unsafe { VirtualQuery(line as *const _, &mut m, size_of_val(&m)) } != 0;
    ASKED.fetch_add(1, Relaxed);
    if !found || (m.State != MEM_COMMIT && m.State != MEM_RESERVE) {
        return false;
    }
    let words = line as *mut u64;
    for i in 0..8 {
        // SAFETY: see the function's contract; a fault here is resolved by the runtime's
        // handlers or ends the run, as the title's own store would.
        unsafe { words.add(i).write_volatile(0) };
    }
    true
}

/// Replaces the `clzero` loop at `at`, whose 12 bytes are `code`: whether it did.
///
/// No thread is ever inside the loop's other instructions (the emulation does the whole loop
/// in one), so the five bytes of the jump may take the place of two of them.
///
/// # Safety
/// `at` is in the title's code, which stays mapped.
unsafe fn patch_clzero(at: usize, code: &[u8]) -> bool {
    let &[a, b, c, d, e, _, _, x, y, z, 0x72, 0xf4] = code else {
        return false;
    };
    // (a form the stub has, before any room is taken: a loop of another form would reserve a
    // region at every pass, as it faults again each time; upstream 73889593)
    if (at & 15) + 5 > 16 || clzero_stub(at, at, [x, y, z]).is_none() {
        return false;
    }
    let mut stubs = STUBS.lock().unwrap_or_else(|e| e.into_inner());
    // the stub as it would be at the end of an area: its code and the jump to it, if the area
    // is in reach and has the room
    let fits = |&(place, used): &(usize, usize)| {
        let stub = place + used;
        let body = clzero_stub(at, stub, [x, y, z])?;
        let jump = jump(at, stub)?;
        (used + body.len() <= STUBS_LEN).then_some((body, jump))
    };
    let found = match stubs.iter().position(|area| fits(area).is_some()) {
        Some(i) => Some(i),
        // none in reach: a new one near this loop
        None if stubs.len() < STUB_AREAS => near(at).map(|place| {
            stubs.push((place, 0));
            stubs.len() - 1
        }),
        None => None,
    };
    let Some(i) = found else {
        return false;
    };
    let Some((body, jump)) = fits(&stubs[i]) else {
        return false;
    };
    let (place, used) = &mut stubs[i];
    let stub = *place + *used;
    // SAFETY: inside the memory made for it, which nothing runs yet; then the title's code.
    unsafe {
        std::ptr::copy_nonoverlapping(body.as_ptr(), stub as *mut u8, body.len());
        *used += body.len().next_multiple_of(16);
        patch(at, [a, b, c, d, e], jump)
    }
}

/// The aligned 16 bytes `word` around address `at` with the bytes at `at` replaced; `None`
/// where they do not all lie in those 16. (16 and not 8: the title's busiest one lies over the
/// end of its 8 and took 28,000 exceptions a second, run cpu-6.)
fn with_patch(word: u128, at: usize, patch: &[u8]) -> Option<u128> {
    let offset = at & 15;
    if offset + patch.len() > 16 {
        return None;
    }
    let mut bytes = word.to_le_bytes();
    bytes[offset..offset + patch.len()].copy_from_slice(patch);
    Some(u128::from_le_bytes(bytes))
}

/// One thread at a time changes code: a second one would take the first one's loosened
/// protection for the page's own.
static PATCHING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Replaces the bytes at `at`, which are `was`, by `patch`, in one store that other threads
/// see whole: whether they are replaced now (not where they cross 16 aligned bytes, or the page
/// cannot be written).
///
/// # Safety
/// `at` is in code that stays mapped, and `patch` does for it what `was` does.
unsafe fn patch<const N: usize>(at: usize, was: [u8; N], patch: [u8; N]) -> bool {
    use std::sync::atomic::Ordering::SeqCst;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if (at & 15) + N > 16 || !std::is_x86_feature_detected!("cmpxchg16b") {
        return false;
    }
    let _one = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
    let word = (at & !15) as *mut u128;
    let here = (at & 15)..(at & 15) + N;
    let mut old = 0u32;
    // SAFETY: the aligned 16 bytes around the instruction lie in one page of mapped code, made
    // writable for the store and put back; the processor has the instruction (asked above).
    unsafe {
        if VirtualProtect(word.cast(), 16, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        // What is there (zeros are replaced by zeros).
        let mut now = std::arch::x86_64::cmpxchg16b(word, 0, 0, SeqCst, SeqCst);
        let done = loop {
            let bytes = &now.to_le_bytes()[here.clone()];
            if bytes == patch {
                // (Another thread's fault at the same place: done already.)
                break true;
            }
            let Some(new) = (bytes == was).then(|| with_patch(now, at, &patch)).flatten() else {
                break false;
            };
            let there = std::arch::x86_64::cmpxchg16b(word, now, new, SeqCst, SeqCst);
            if there == now {
                break true;
            }
            now = there;
        };
        VirtualProtect(word.cast(), 16, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), word.cast(), 16);
        done
    }
}

/// Diagnostics: how often each place in the title's code raises one of these exceptions, the
/// busiest logged every five seconds.
#[cfg(feature = "diagnostics")]
mod sites {
    use super::{AtomicU64, Relaxed};
    use std::sync::atomic::AtomicUsize;

    /// Address, what is there (an index into [`NAMES`]), exceptions since the last line.
    static SITES: [(AtomicUsize, AtomicUsize, AtomicU64); 512] =
        [const { (AtomicUsize::new(0), AtomicUsize::new(0), AtomicU64::new(0)) }; 512];
    const NAMES: [&str; 8] = ["other", "clwb", "monitorx", "mwaitx", "clzero", "clzero loop", "rdpru", "extrq/insertq"];
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    static PATCHED: AtomicU64 = AtomicU64::new(0);

    pub(super) fn patched() {
        PATCHED.fetch_add(1, Relaxed);
    }

    pub(super) fn count(at: usize, what: super::ConsoleOnly) {
        use super::ConsoleOnly as C;
        let kind = match what {
            C::Clwb => 1,
            C::Monitorx => 2,
            C::Mwaitx => 3,
            C::Clzero => 4,
            C::ClzeroLoop { .. } => 5,
            C::Rdpru => 6,
            C::Extrq { .. } | C::Insertq { .. } => 7,
            _ => 0,
        };
        let mut i = (at ^ at >> 9) % SITES.len();
        for _ in 0..8 {
            let s = &SITES[i];
            let there = s.0.compare_exchange(0, at, Relaxed, Relaxed).unwrap_or_else(|there| there);
            if there == 0 || there == at {
                s.1.store(kind, Relaxed);
                s.2.fetch_add(1, Relaxed);
                break;
            }
            i = (i + 1) % SITES.len();
        }
        // Now and then: is a line due? Never waited for.
        if let Ok(mut last) = LAST.try_lock() {
            let since = *last.get_or_insert_with(std::time::Instant::now);
            if since.elapsed().as_secs() >= 5 {
                let s = since.elapsed().as_secs_f64();
                *last = Some(std::time::Instant::now());
                drop(last);
                line(s);
            }
        }
    }

    fn line(seconds: f64) {
        let mut all: Vec<(u64, usize, usize)> =
            SITES.iter().map(|s| (s.2.swap(0, Relaxed), s.0.load(Relaxed), s.1.load(Relaxed))).filter(|s| s.0 > 0).collect();
        all.sort_unstable_by_key(|s| std::cmp::Reverse(s.0));
        let mut kinds = [0u64; NAMES.len()];
        for s in &all {
            kinds[s.2] += s.0;
        }
        let kinds: Vec<String> = NAMES
            .iter()
            .zip(kinds)
            .filter(|(_, n)| *n > 0)
            .map(|(name, n)| format!("{name} {:.0}", n as f64 / seconds))
            .collect();
        let top: Vec<String> =
            all.iter().take(8).map(|s| format!("{:#x} {} {:.0}", s.1, NAMES[s.2], s.0 as f64 / seconds)).collect();
        tracing::info!(
            "console CPU instructions that fault, a second: {}; places replaced so far: {}; the busiest places: {}",
            kinds.join(", "),
            PATCHED.load(Relaxed),
            top.join(", ")
        );
    }
}

fn readable(va: usize, bytes: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let found = unsafe { VirtualQuery(va as *const _, &mut m, size_of_val(&m)) } != 0;
    ASKED.fetch_add(1, Relaxed);
    found && m.State == MEM_COMMIT && m.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0 && m.BaseAddress as usize + m.RegionSize >= va + bytes
}

fn writable(va: usize, bytes: usize) -> bool {
    writable_to(va, va + bytes) == Some(va + bytes)
}

/// Where the committed, writable memory that `va` lies in ends, at most `end`; None if `va`
/// is not in such memory. A region found is remembered ([`remembers`]).
/// shortcut: a remembered region that was freed or protected since is written all the same
/// for up to [`ANSWERS`] answers: the write then faults inside the handler, which the guard
/// on view memory opens as it does any write, and which is a crash otherwise (as the
/// unchecked single-line emulation behind this one already is).
fn writable_to(va: usize, end: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualQuery};
    let remember = remembers();
    if remember {
        let (regions, answers) = WRITABLE.with(Cell::get);
        if let Some(&(_, to)) = regions.iter().find(|&&(from, to)| from <= va && va < to) {
            let next = if answers >= ANSWERS { ([(0, 0); 4], 0) } else { (regions, answers + 1) };
            WRITABLE.with(|w| w.set(next));
            return Some(to.min(end));
        }
    }
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let found = unsafe { VirtualQuery(va as *const _, &mut m, size_of_val(&m)) } != 0;
    ASKED.fetch_add(1, Relaxed);
    if !found || m.State != MEM_COMMIT || m.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) == 0 {
        return None;
    }
    let (from, to) = (m.BaseAddress as usize, m.BaseAddress as usize + m.RegionSize);
    if remember {
        WRITABLE.with(|w| {
            let (mut regions, answers) = w.get();
            regions.rotate_right(1);
            regions[0] = (from, to);
            w.set((regions, answers));
        });
    }
    Some(to.min(end))
}

/// Whether the bytes `code` at `at` are a patch this module writes over a console instruction:
/// a jump into one of the stub areas ([`put_stub`], [`patch_clzero`]), the replacement of a
/// wait ([`wait_patch`]) or the no-ops of `clwb`. The processor raises no illegal-instruction
/// exception on any of them, so one raised at such a place was raised on what stood there
/// before.
fn patched_meanwhile(at: usize, code: &[u8]) -> bool {
    match *code {
        [0xe9, a, b, c, d, ..] => {
            let to = (at as i64 + 5 + i64::from(i32::from_le_bytes([a, b, c, d]))) as usize;
            let stubs = STUBS.lock().unwrap_or_else(|e| e.into_inner());
            stubs.iter().any(|&(place, _)| (place..place + STUBS_LEN).contains(&to))
        }
        [0x0f, 0x1f, 0x00, ..] | [0xf3, 0x90, 0x90, ..] | [0x90, ..] => true,
        _ => false,
    }
}

/// An illegal instruction at `ctx.Rip`: a console-only one is emulated and stepped over
/// (`CONTINUE_EXECUTION`); anything else returns 0 (the crash report and the title's handlers
/// see it).
///
/// # Safety
/// `ctx` is the faulting thread's context, from the exception being dispatched.
pub(crate) unsafe fn emulate(ctx: &mut CONTEXT) -> i32 {
    let rip = ctx.Rip as usize;
    // The same few instructions fault again and again: their bytes are asked about once.
    let known = if remembers() { CODE.with(Cell::get) } else { [(0, 0); 8] };
    let n = match known.iter().find(|&&(at, n)| at == rip && n > 0) {
        Some(&(_, n)) => n,
        None => {
            if !readable(rip, 1) {
                return 0;
            }
            let n = (1..=16).rev().find(|&n| readable(rip, n)).unwrap_or(0);
            if remembers() {
                let mut known = known;
                known.rotate_right(1);
                known[0] = (rip, n);
                CODE.with(|c| c.set(known));
            }
            n
        }
    };
    // SAFETY: `n` bytes at `rip` are readable.
    let code = unsafe { std::slice::from_raw_parts(rip as *const u8, n) };
    let Some((what, len)) = decode::decode(code) else {
        // No console instruction is there now. If what is there is a patch of ours, another
        // thread faulted at this place first and replaced the instruction between this
        // thread's fault and this look: the thread goes on at the same place, where the
        // patch runs. (It was taken for an exception that is not ours and left unhandled,
        // which ended the run: `0xc000001d` at a place whose bytes were our own jump,
        // 2026-12-10, as the title entered play with several threads at one `extrq`.)
        return if patched_meanwhile(rip, code) { CONTINUE_EXECUTION } else { 0 };
    };
    let code_len = len;
    static SEEN: std::sync::Mutex<Vec<std::mem::Discriminant<ConsoleOnly>>> = std::sync::Mutex::new(Vec::new());
    if let Ok(mut seen) = SEEN.lock()
        && !seen.contains(&std::mem::discriminant(&what))
    {
        seen.push(std::mem::discriminant(&what));
        if what != ConsoleOnly::Ud2 {
            tracing::warn!(instruction = ?what, at = format_args!("{rip:#x}"), "a console CPU instruction this CPU lacks: emulated (logged once)");
        }
    }
    #[cfg(feature = "diagnostics")]
    if what != ConsoleOnly::Ud2 {
        sites::count(rip, what);
    }
    match what {
        ConsoleOnly::Ud2 => return 0,
        ConsoleOnly::Clwb => {
            // nothing to write back on the PC: patched to NOPs, no exception next time
            use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
            let mut old = 0u32;
            let _one = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: the instruction's own bytes, made writable for the patch and restored.
            unsafe {
                if VirtualProtect(rip as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) != 0 {
                    std::slice::from_raw_parts_mut(rip as *mut u8, len).fill(0x90);
                    VirtualProtect(rip as *const _, len, old, &mut old);
                }
            }
        }
        ConsoleOnly::Monitorx | ConsoleOnly::Mwaitx => {
            // Without a prefix, so 3 bytes: replaced, the next pass does not fault.
            if len == 3
                && patches_waits()
                && let Some(new) = wait_patch(what)
                // SAFETY: the title's code, where the instruction just faulted; both
                // replacements are waits that wait for nothing, as the emulation is.
                && unsafe { patch(rip, [code[0], code[1], code[2]], new) }
            {
                #[cfg(feature = "diagnostics")]
                sites::patched();
            }
            std::hint::spin_loop();
        }
        ConsoleOnly::Clzero => {
            // with an address-size prefix (0x67) the line is at EAX, zero-extended
            let a32 = code[..len - 3].contains(&0x67);
            let line = (if a32 { ctx.Rax & 0xFFFF_FFFF } else { ctx.Rax } as usize) & !63;
            if writable(line, 64) {
                // SAFETY: the 64-byte line is committed and writable.
                unsafe { std::ptr::write_bytes(line as *mut u8, 0, 64) };
            } else if !unsafe { zero_through_fault(line) } {
                return 0; // free memory: the real instruction faults there too
            }
        }
        ConsoleOnly::ClzeroLoop { end_reg } => {
            // the whole `clzero; add rax,40h; cmp rax,end; jb` loop at once
            // (and not again: the next time it is plain stores, unless this is the cold
            // unaligned fallback inside one of our load-time thunks)
            if len == 12
                && patches_clzero()
                && !super::in_zero_thunk(rip)
                // SAFETY: the title's code, where the loop's first instruction just faulted.
                && unsafe { patch_clzero(rip, &code[..12]) }
            {
                #[cfg(feature = "diagnostics")]
                sites::patched();
            }
            let regs: [u64; 16] = [
                ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx, ctx.Rsp, ctx.Rbp, ctx.Rsi, ctx.Rdi, ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15,
            ];
            let end = regs[end_reg as usize & 15] as usize;
            let start = ctx.Rax as usize;
            // A pass zeroes the whole line `rax` is in, wherever in it, and the test comes
            // after it: lines are zeroed past an `end` inside one, and one is for an `end`
            // not above the start. (The bytes from `start` to `end` were, `rax` came out as
            // `end`, and the flags stayed what they were.)
            const MOST: usize = (2 << 30) / 64;
            let wanted = if end > start { (end - start).div_ceil(64) } else { 1 };
            let passes = wanted.min(MOST);
            let first = start & !63;
            let Some(stop) = first.checked_add(passes * 64) else { return 0 };
            // Region by region: a block may lie across several (the title's pages are
            // mapped one view each), and one answer for all of it was a refusal, after
            // which every 64-byte line took an exception of its own.
            let mut at = first;
            while at < stop {
                let Some(to) = writable_to(at, stop) else { break };
                // SAFETY: committed and writable from `at` to `to`.
                unsafe { std::ptr::write_bytes(at as *mut u8, 0, to - at) };
                at = to;
            }
            let mut done = (at - first) / 64;
            if done == 0 {
                // Its first line is not writable: that line through a fault
                // ([`zero_through_fault`]), and the loop goes on after it.
                // SAFETY: the line the loop's instruction zeroes.
                if !unsafe { zero_through_fault(first) } {
                    return 0;
                }
                done = 1;
            }
            ZEROED.fetch_add((done * 64) as u64, Relaxed);
            ctx.Rax = ctx.Rax.wrapping_add((done * 64) as u64);
            if done < wanted {
                // What follows is not writable (or the block is huge): the loop goes on
                // there (the same instruction again), where the real one faults too.
                return CONTINUE_EXECUTION;
            }
            ctx.EFlags = ctx.EFlags & !crate::crash::CMP_FLAGS | crate::crash::cmp_flags(ctx.Rax, end as u64);
        }
        ConsoleOnly::Rdpru => {
            let mut v = 0i64;
            // SAFETY: a valid out pointer.
            unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut v) };
            let v = if ctx.Rcx as u32 <= 1 { v as u64 } else { 0 };
            ctx.Rax = v & 0xFFFF_FFFF;
            ctx.Rdx = v >> 32;
        }
        ConsoleOnly::Rdpid(r) => {
            // SAFETY: no preconditions.
            let cpu = unsafe { windows_sys::Win32::System::Threading::GetCurrentProcessorNumber() } as u64;
            let regs: [&mut u64; 16] = [
                &mut ctx.Rax, &mut ctx.Rcx, &mut ctx.Rdx, &mut ctx.Rbx, &mut ctx.Rsp, &mut ctx.Rbp, &mut ctx.Rsi, &mut ctx.Rdi, &mut ctx.R8, &mut ctx.R9, &mut ctx.R10, &mut ctx.R11, &mut ctx.R12, &mut ctx.R13,
                &mut ctx.R14, &mut ctx.R15,
            ];
            *regs[r as usize & 15] = cpu;
        }
        // the low quadword changes; the high one is zeroed, as a Zen 5 does
        ConsoleOnly::Extrq { dst, src, len, idx } => {
            if src.is_none() && patches_sse4a()
                // SAFETY: the title's code, where the instruction just faulted.
                && unsafe { patch_sse4a(rip, &code[..code_len], what) }
            {
                #[cfg(feature = "diagnostics")]
                sites::patched();
            }
            // SAFETY: the context's XMM registers (CONTEXT_FLOATING_POINT is captured for exceptions).
            let x = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let (len, idx) = match src {
                Some(s) => {
                    let c = x[s as usize & 15].Low;
                    (c as u8, (c >> 8) as u8)
                }
                None => (len, idx),
            };
            let d = &mut x[dst as usize & 15];
            d.Low = decode::extrq(d.Low, len, idx);
            d.High = 0;
        }
        ConsoleOnly::Insertq { dst, src, reg, len, idx } => {
            if !reg && patches_sse4a()
                // SAFETY: the title's code, where the instruction just faulted.
                && unsafe { patch_sse4a(rip, &code[..code_len], what) }
            {
                #[cfg(feature = "diagnostics")]
                sites::patched();
            }
            // SAFETY: as above.
            let x = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            let s = x[src as usize & 15];
            let (len, idx) = if reg { (s.High as u8, (s.High >> 8) as u8) } else { (len, idx) };
            let d = &mut x[dst as usize & 15];
            d.Low = decode::insertq(d.Low, s.Low, len, idx);
            d.High = 0;
        }
    }
    ctx.Rip += len as u64;
    // How often this runs at all (each one is an exception: a trip into Windows and back).
    let emulated = EMULATED.fetch_add(1, Relaxed) + 1;
    if emulated >= 1 << 16 && emulated.is_power_of_two() {
        let (thunk_aligned, thunk_unaligned) = super::clzero_thunk_stats();
        tracing::info!(
            emulated,
            asked = ASKED.load(Relaxed),
            zeroed_mb = ZEROED.load(Relaxed) >> 20,
            thunk_aligned,
            thunk_unaligned,
            "console CPU instructions emulated so far, the times Windows was asked about memory for them, and what clzero loops zeroed"
        );
    }
    CONTINUE_EXECUTION
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What stands at a place another thread patched between this thread's fault and its
    /// handler's look is known as a patch; the title's own code is not, nor a jump that does
    /// not lead into a stub area.
    #[test]
    fn a_place_patched_meanwhile_is_known_by_its_bytes() {
        assert!(patched_meanwhile(0x1000, &[0x0f, 0x1f, 0x00, 0xcc]), "monitorx's replacement");
        assert!(patched_meanwhile(0x1000, &[0xf3, 0x90, 0x90]), "mwaitx's replacement");
        assert!(patched_meanwhile(0x1000, &[0x90, 0x90, 0x90]), "clwb's no-ops");
        // (No stub area is ever made at the null page.)
        let nowhere = jump(0x1000, 0x40).unwrap();
        assert!(!patched_meanwhile(0x1000, &nowhere), "a jump that is not into a stub area");
        assert!(!patched_meanwhile(0x1000, &[0x0f, 0x0b]), "ud2");
        assert!(!patched_meanwhile(0x1000, &[0x66, 0x0f, 0x78, 0xc0, 0x08, 0x10]), "extrq, not patched");
        assert!(!patched_meanwhile(0x1000, &[0xe9, 0x00]), "too short for a jump");
        assert!(!patched_meanwhile(0x1000, &[]));
    }

    #[test]
    fn wait_instructions_are_replaced_inside_sixteen_aligned_bytes() {
        let word = u128::from_le_bytes([1, 2, 3, 4, 5, 6, 7, 0x0f, 0x01, 0xfb, 11, 12, 13, 14, 15, 16]);
        let new = with_patch(word, 0x1007, &[0xf3, 0x90, 0x90]).unwrap();
        assert_eq!(new.to_le_bytes(), [1, 2, 3, 4, 5, 6, 7, 0xf3, 0x90, 0x90, 11, 12, 13, 14, 15, 16]);
        assert!(with_patch(word, 0x100d, &[0; 3]).is_some());
        assert!(with_patch(word, 0x100e, &[0; 3]).is_none(), "crosses into the next sixteen");
    }

    /// `monitorx; mwaitx; ret` in a page of its own: each is replaced at its first fault,
    /// and the page is protected as before.
    #[test]
    fn a_wait_faults_once_and_the_page_keeps_its_protection() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualFree,
            VirtualProtect, VirtualQuery,
        };
        // SAFETY: memory of our own, read, written and run within its page.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE).cast::<u8>();
            assert!(!page.is_null());
            let code = [0x0f, 0x01, 0xfa, 0x0f, 0x01, 0xfb, 0xc3];
            // The first over the end of its aligned eight bytes, as the title's is; and one
            // over the end of its sixteen (at 46), which is left alone.
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.add(6), code.len());
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.add(46), code.len());
            let mut old = 0;
            assert_ne!(VirtualProtect(page.cast(), 4096, PAGE_EXECUTE_READ, &mut old), 0);
            let at = page as usize;
            let mut context: CONTEXT = std::mem::zeroed();
            for rip in [at + 6, at + 9, at + 46] {
                context.Rip = rip as u64;
                assert_eq!(emulate(&mut context), CONTINUE_EXECUTION);
                assert_eq!(context.Rip, rip as u64 + 3);
            }
            if patches_waits() {
                let now = std::slice::from_raw_parts(page.add(6), 7);
                assert_eq!(now, [0x0f, 0x1f, 0x00, 0xf3, 0x90, 0x90, 0xc3]);
                // They run now.
                let run: extern "system" fn() = std::mem::transmute(page.add(6));
                run();
                // A second thread that faulted at the same place meanwhile.
                assert!(patch(at + 6, [0x0f, 0x01, 0xfa], [0x0f, 0x1f, 0x00]));
                assert!(!patch(at + 46, [0x0f, 0x01, 0xfa], [0x0f, 0x1f, 0x00]), "crosses its sixteen bytes");
            }
            assert_eq!(std::slice::from_raw_parts(page.add(46), 3), [0x0f, 0x01, 0xfa]);
            let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(page.cast(), &mut m, size_of_val(&m));
            assert_eq!(m.Protect, PAGE_EXECUTE_READ);
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    /// A `clzero` on a line that is committed but write-protected, as the write watch guards
    /// title memory, zeroes it through a fault the guard resolves ([`zero_through_fault`]),
    /// alone and as the first line of the 12-byte loop; before, the emulation refused the line
    /// and the illegal instruction ended the run. On free memory it is still the title's.
    #[test]
    fn clzero_on_a_guarded_line_goes_through_the_guard() {
        use std::sync::atomic::AtomicUsize;
        use windows_sys::Win32::Foundation::STATUS_ACCESS_VIOLATION;
        use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS, RemoveVectoredExceptionHandler};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
        };
        /// The page the stand-in guard opens, and how often it did.
        static GUARDED: AtomicUsize = AtomicUsize::new(0);
        static OPENED: AtomicUsize = AtomicUsize::new(0);
        /// As the write watch's handler: a write to the guarded page opens it.
        unsafe extern "system" fn guard(info: *mut EXCEPTION_POINTERS) -> i32 {
            // SAFETY: Windows hands the handler a valid record.
            let record = unsafe { &*(*info).ExceptionRecord };
            let page = GUARDED.load(Relaxed);
            let at = record.ExceptionInformation[1];
            if record.ExceptionCode == STATUS_ACCESS_VIOLATION && page != 0 && (page..page + 4096).contains(&at) {
                let mut old = 0;
                // SAFETY: the test's own page.
                unsafe { VirtualProtect(page as *const _, 4096, PAGE_READWRITE, &mut old) };
                OPENED.fetch_add(1, Relaxed);
                return CONTINUE_EXECUTION;
            }
            0
        }
        // SAFETY: memory and code of our own; the handler only acts on the guarded page.
        unsafe {
            let code = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as usize;
            assert!(code != 0 && page != 0);
            let guard_on = |page: usize| {
                std::ptr::write_bytes(page as *mut u8, 0xaa, 4096);
                let mut old = 0;
                assert_ne!(VirtualProtect(page as *const _, 4096, PAGE_READONLY, &mut old), 0);
                GUARDED.store(page, Relaxed);
            };
            let handler = AddVectoredExceptionHandler(1, Some(guard));
            assert!(!handler.is_null());
            let bytes = |at: usize, n: usize| std::slice::from_raw_parts(at as *const u8, n).to_vec();

            // Alone: the line `rax` is in.
            std::ptr::copy_nonoverlapping([0x0f, 0x01, 0xfc, 0xc3].as_ptr(), (code + 16) as *mut u8, 4);
            guard_on(page);
            let mut context: CONTEXT = std::mem::zeroed();
            context.Rip = code as u64 + 16;
            context.Rax = page as u64 + 64 + 8;
            let opened = OPENED.load(Relaxed);
            assert_eq!(emulate(&mut context), CONTINUE_EXECUTION, "a clzero on a guarded line");
            assert_eq!(context.Rip, code as u64 + 19);
            assert!(OPENED.load(Relaxed) > opened, "through the guard");
            assert!(bytes(page + 64, 64).iter().all(|&b| b == 0));
            assert!(bytes(page, 64).iter().chain(&bytes(page + 128, 4096 - 128)).all(|&b| b == 0xaa));

            // The 12-byte loop against rdx, its first line guarded: that line, then the loop
            // goes on at the next one (the same instruction again).
            std::ptr::copy_nonoverlapping(
                [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xd0, 0x72, 0xf4, 0xc3].as_ptr(),
                (code + 32) as *mut u8,
                13,
            );
            guard_on(page);
            let mut context: CONTEXT = std::mem::zeroed();
            context.Rip = code as u64 + 32;
            context.Rax = page as u64;
            context.Rdx = page as u64 + 192;
            assert_eq!(emulate(&mut context), CONTINUE_EXECUTION, "a clzero loop whose first line is guarded");
            assert_eq!(context.Rax, page as u64 + 64, "the first line, then the loop goes on");
            assert!(bytes(page, 64).iter().all(|&b| b == 0));

            RemoveVectoredExceptionHandler(handler);
            GUARDED.store(0, Relaxed);
            // Free memory: the exception stays the title's.
            VirtualFree(page as *mut _, 0, MEM_RELEASE);
            let mut context: CONTEXT = std::mem::zeroed();
            context.Rip = code as u64 + 16;
            context.Rax = page as u64;
            assert_eq!(emulate(&mut context), 0, "a clzero on free memory");
            VirtualFree(code as *mut _, 0, MEM_RELEASE);
        }
    }

    /// `clzero` loops run as plain stores: the lines they name are zero and no other byte,
    /// and the pointer, the scratch register and the flags come out as from the loop.
    #[test]
    fn a_clzero_loop_becomes_plain_stores() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        // Against rdx (rm rax, reg rdx) and against rcx, the scratch register.
        for (cmp, by) in [([0x48, 0x39, 0xd0], 2), ([0x48, 0x39, 0xc8], 1), ([0x4c, 0x39, 0xc0], 8)] {
            // SAFETY: memory of our own, written and run inside it.
            unsafe {
                let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
                assert_ne!(page, 0);
                // A function of (start, end): the start in rax, the end in its register, the
                // loop at 16, and what rax became.
                let mut head = vec![0x48, 0x89, 0xc8]; // mov rax, rcx
                match by {
                    1 => head.extend([0x48, 0x89, 0xd1]),  // mov rcx, rdx
                    8 => head.extend([0x49, 0x89, 0xd0]),  // mov r8, rdx
                    _ => {}
                }
                head.resize(16, 0x90);
                let mut code = head;
                code.extend([0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40]);
                code.extend(cmp);
                code.extend([0x72, 0xf4]);
                code.push(0xc3);
                std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
                let mut context: CONTEXT = std::mem::zeroed();
                let mut block = vec![0xaau8; 64 * 8 + 64];
                let base = block.as_mut_ptr() as usize;
                let first = base.next_multiple_of(64);
                // The fault itself: emulated whole, and replaced.
                context.Rip = page as u64 + 16;
                context.Rax = first as u64;
                context.Rdx = first as u64 + 128;
                context.Rcx = context.Rdx;
                context.R8 = context.Rdx;
                assert_eq!(emulate(&mut context), CONTINUE_EXECUTION);
                assert_eq!((context.Rip, context.Rax), (page as u64 + 28, first as u64 + 128));
                if patches_clzero() {
                    assert_eq!(*((page + 16) as *const u8), 0xe9, "a jump");
                    block.fill(0xaa);
                    let run: extern "system" fn(usize, usize) -> usize = std::mem::transmute(page);
                    // From inside a line to inside the third: whole lines, one past the end.
                    assert_eq!(run(first + 8, first + 130), first + 8 + 128);
                    let at = first - base;
                    assert!(block[at..at + 128].iter().all(|&b| b == 0));
                    assert!(block[..at].iter().chain(&block[at + 128..]).all(|&b| b == 0xaa));
                    // An end at the start: one line.
                    block.fill(0xaa);
                    assert_eq!(run(first, first), first + 64);
                    assert!(block[at..at + 64].iter().all(|&b| b == 0) && block[at + 64] == 0xaa);
                }
                VirtualFree(page as *mut _, 0, MEM_RELEASE);
            }
        }
        assert!(clzero_stub(0x1000, 0x2000, [0x48, 0x39, 0xc0]).is_none(), "against rax itself");
    }

    /// `extrq` / `insertq` with immediates run as SSE2 after their first fault: the result is
    /// the emulation's, and the borrowed register and the others come out as they went in.
    #[test]
    fn an_sse4a_instruction_becomes_sse2() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        let (a, b, c) = ([0x0123_4567_89ab_cdefu64, 0x1111_2222_3333_4444], [0xfedc_ba98_7654_3210u64, 0x5555_6666_7777_8888], [7u64, 9]);
        // (instruction, xmm0 then xmm1 then xmm2 expected after it)
        let cases: [([u8; 6], [[u64; 2]; 3]); 6] = [
            ([0xf2, 0x0f, 0x78, 0xc1, 16, 16], [[decode::insertq(a[0], b[0], 16, 16), 0], b, c]),
            ([0xf2, 0x0f, 0x78, 0xc8, 8, 4], [a, [decode::insertq(b[0], a[0], 8, 4), 0], c]),
            ([0xf2, 0x0f, 0x78, 0xc0, 4, 60], [[decode::insertq(a[0], a[0], 4, 60), 0], b, c]),
            ([0xf2, 0x0f, 0x78, 0xc1, 0, 0], [[b[0], 0], b, c]),
            ([0x66, 0x0f, 0x78, 0xc0, 12, 8], [[decode::extrq(a[0], 12, 8), 0], b, c]),
            ([0x66, 0x0f, 0x78, 0xc1, 0, 3], [a, [decode::extrq(b[0], 0, 3), 0], c]),
        ];
        for (insn, want) in cases {
            // SAFETY: memory of our own, written and run inside it.
            unsafe {
                let page = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
                assert_ne!(page, 0);
                // fn(xmm0 at rcx, xmm1 at rdx, xmm2 at r8): loads them, the instruction at 16,
                // stores them back.
                let mut code = vec![0xf3, 0x0f, 0x6f, 0x01, 0xf3, 0x0f, 0x6f, 0x0a, 0xf3, 0x41, 0x0f, 0x6f, 0x10];
                code.resize(16, 0x90);
                code.extend(insn);
                code.extend([0xf3, 0x0f, 0x7f, 0x01, 0xf3, 0x0f, 0x7f, 0x0a, 0xf3, 0x41, 0x0f, 0x7f, 0x10, 0xc3]);
                std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
                let mut context: CONTEXT = std::mem::zeroed();
                context.Rip = page as u64 + 16;
                assert_eq!(emulate(&mut context), CONTINUE_EXECUTION);
                assert_eq!(context.Rip, page as u64 + 22);
                if patches_sse4a() {
                    assert_eq!(*((page + 16) as *const u8), 0xe9, "a jump");
                    let (mut x0, mut x1, mut x2) = (a, b, c);
                    let run: extern "system" fn(*mut [u64; 2], *mut [u64; 2], *mut [u64; 2]) = std::mem::transmute(page);
                    run(&mut x0, &mut x1, &mut x2);
                    assert_eq!([x0, x1, x2], want, "{insn:02x?}");
                }
                VirtualFree(page as *mut _, 0, MEM_RELEASE);
            }
        }
        let insertq = ConsoleOnly::Insertq { dst: 0, src: 1, reg: true, len: 0, idx: 0 };
        assert!(sse4a_stub(0x1000, 4, insertq, 0x2000).is_none(), "the register form is not replaced");
        assert!(jump(0x1000, 0x9000_0000_0000).is_none(), "out of reach");
    }

    /// `clzero` loops more than 2 GiB apart (in two images, say) are each replaced. The room
    /// for the stubs was one region, put near the first loop replaced, and a loop out of a
    /// `jmp rel32`'s reach of it was emulated at every pass. (On an Intel CPU,
    /// `crash::tests::clzero_loops_end_like_their_last_pass` runs such a loop in the test
    /// program's image: when it was replaced first, `a_clzero_loop_becomes_plain_stores`,
    /// whose loop is in memory of its own, failed, about one run of this crate's tests in
    /// seven.)
    #[test]
    fn clzero_loops_far_apart_are_each_replaced() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        /// Memory at the highest free address (winnt.h; `windows-sys` has it in a module this
        /// crate does not ask for).
        const MEM_TOP_DOWN: u32 = 0x0010_0000;
        if !std::is_x86_feature_detected!("cmpxchg16b") {
            return; // nothing is replaced without it
        }
        // A function of (start, end): mov rax, rcx; the loop against rdx at 16; what rax became.
        let mut code = vec![0x48, 0x89, 0xc8];
        code.resize(16, 0x90);
        code.extend([0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xd0, 0x72, 0xf4, 0xc3]);
        // SAFETY: memory of our own, written and run inside it.
        unsafe {
            let low = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            let high = VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE | MEM_TOP_DOWN, PAGE_EXECUTE_READWRITE) as usize;
            assert!(low != 0 && high != 0);
            assert!(high.abs_diff(low) > 1 << 32, "{low:#x} and {high:#x} are within reach of each other");
            for page in [high, low] {
                std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
                assert!(patch_clzero(page + 16, &code[16..28]), "the loop at {:#x}", page + 16);
                assert_eq!(*((page + 16) as *const u8), 0xe9, "a jump at {:#x}", page + 16);
                let mut block = vec![0xaau8; 64 * 4];
                let base = block.as_mut_ptr() as usize;
                let first = base.next_multiple_of(64);
                let run: extern "system" fn(usize, usize) -> usize = std::mem::transmute(page);
                assert_eq!(run(first, first + 128), first + 128);
                let at = first - base;
                assert!(block[at..at + 128].iter().all(|&b| b == 0));
                assert!(block[..at].iter().chain(&block[at + 128..]).all(|&b| b == 0xaa));
            }
            VirtualFree(low as *mut _, 0, MEM_RELEASE);
            VirtualFree(high as *mut _, 0, MEM_RELEASE);
        }
    }

    /// A loop of a form the stub lacks takes no room. It faults again at every pass, and
    /// each try reserved a region of its own: here `cmp rax, rax`, which the decoder takes as
    /// a loop against rax but the stub refuses.
    #[test]
    fn a_loop_the_stub_cannot_take_reserves_no_room() {
        let code = [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x48, 0x39, 0xc0, 0x72, 0xf4];
        assert_eq!(decode::decode(&code), Some((ConsoleOnly::ClzeroLoop { end_reg: 0 }, 12)));
        let page = [0u8; 64];
        let at = (page.as_ptr() as usize).next_multiple_of(16);
        let regions = || STUBS.lock().unwrap_or_else(|e| e.into_inner()).len();
        let before = regions();
        for _ in 0..50 {
            // SAFETY: nothing is written at `at` for a loop that is not replaced.
            assert!(!unsafe { patch_clzero(at, &code) });
        }
        // (other tests may reserve a region or two meanwhile)
        let more = regions() - before;
        assert!(more < 10, "{more} regions reserved for a loop that was not replaced");
    }
}
} // mod veh

#[cfg(windows)]
pub(crate) use veh::{STUBS_LEN, emulate, jump, near};

// Load-time Intel CLZERO zeroing-loop binary patching (VODKA #4648).

#[cfg_attr(not(windows), allow(dead_code))]
const ZERO_THUNK_SIZE: usize = 128;
#[cfg_attr(not(windows), allow(dead_code))]
const THUNK_STATS_PAGE_OFFSET: usize = 4096;
#[cfg_attr(not(windows), allow(dead_code))]
const THUNK_ALIGNED_HITS_OFFSET: usize = 0;
#[cfg_attr(not(windows), allow(dead_code))]
const THUNK_UNALIGNED_FALLBACKS_OFFSET: usize = 64;

/// Matches a 64-bit `clzero` zeroing loop at the start of `code`:
/// `clzero; add rax, 0x40; cmp rax, <limit>; jb <back to clzero>`
/// where `<limit>` is a 64-bit GPR other than `rax` (0) and `rsp` (4).
///
/// Accepts `add rax, imm8` (`48 83 C0 40`), `add rax, imm32` (`48 05 40 00 00 00`
/// and `48 81 C0 40 00 00 00`), both `cmp rm64, r64` (`[48|4C] 39`) and
/// `cmp r64, rm64` (`[48|49] 3B`), and both `jb rel8` (`72`) and `jb rel32` (`0F 82`).
/// Returns `(total_len, limit_reg)` when matched.
#[cfg_attr(not(windows), allow(dead_code))]
fn match_zero_loop(code: &[u8]) -> Option<(usize, u8)> {
    // 1. `clzero` (64-bit, `0F 01 FC`).
    if code.len() < 12 || code[0] != 0x0F || code[1] != 0x01 || code[2] != 0xFC {
        return None;
    }
    // 2. `add rax, 0x40`.
    let mut pos = 3usize;
    if code.get(pos..pos + 4) == Some(&[0x48, 0x83, 0xC0, 0x40]) {
        pos += 4;
    } else if code.get(pos..pos + 6) == Some(&[0x48, 0x05, 0x40, 0x00, 0x00, 0x00]) {
        pos += 6;
    } else if code.get(pos..pos + 7) == Some(&[0x48, 0x81, 0xC0, 0x40, 0x00, 0x00, 0x00]) {
        pos += 7;
    } else {
        return None;
    }
    // 3. `cmp rax, <limit>` (3 bytes).
    let cmp = code.get(pos..pos + 3)?;
    let limit = match (cmp[0], cmp[1], cmp[2]) {
        // `cmp rm64(rax), r64(limit)` (`[48|4C] 39 C0..FF` with rm == 0).
        (rex @ (0x48 | 0x4C), 0x39, modrm) if modrm & 0xC7 == 0xC0 => {
            ((modrm >> 3) & 7) | if rex == 0x4C { 8 } else { 0 }
        }
        // `cmp r64(rax), rm64(limit)` (`[48|49] 3B C0..C7` with reg == 0).
        (rex @ (0x48 | 0x49), 0x3B, modrm) if modrm & 0xF8 == 0xC0 => {
            (modrm & 7) | if rex == 0x49 { 8 } else { 0 }
        }
        _ => return None,
    };
    if limit == 0 || limit == 4 {
        return None;
    }
    pos += 3;
    // 4. `jb` back to offset 0 (start of `clzero`).
    let total = match code.get(pos).copied()? {
        0x72 => {
            let disp = *code.get(pos + 1)? as i8 as isize;
            let total = pos + 2;
            if disp != -(total as isize) {
                return None;
            }
            total
        }
        0x0F if code.get(pos + 1) == Some(&0x82) => {
            let raw: [u8; 4] = code.get(pos + 2..pos + 6)?.try_into().ok()?;
            let disp = i32::from_le_bytes(raw) as isize;
            let total = pos + 6;
            if disp != -(total as isize) {
                return None;
            }
            total
        }
        _ => return None,
    };
    Some((total, limit))
}

#[cfg_attr(not(windows), allow(dead_code))]
fn fill_nops(mut buf: &mut [u8]) {
    const NOPS: [&[u8]; 9] = [
        &[0x90],
        &[0x66, 0x90],
        &[0x0F, 0x1F, 0x00],
        &[0x0F, 0x1F, 0x40, 0x00],
        &[0x0F, 0x1F, 0x44, 0x00, 0x00],
        &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
        &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
        &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    ];
    while !buf.is_empty() {
        let n = buf.len().min(NOPS.len());
        buf[..n].copy_from_slice(NOPS[n - 1]);
        buf = &mut buf[n..];
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
fn emit_lock_inc_rip(code: &mut Vec<u8>, thunk_offset: usize, counter_off: usize) {
    let next_rip = thunk_offset + code.len() + 8;
    let disp = i32::try_from(counter_off as i64 - next_rip as i64)
        .expect("clzero thunk counter within rip-rel32 reach");
    code.extend_from_slice(&[0xF0, 0x48, 0xFF, 0x05]);
    code.extend_from_slice(&disp.to_le_bytes());
}

/// Builds a leaf native x86-64 zeroing thunk for a `clzero` zeroing loop
/// comparing `rax` against `limit` (`#4648`).
///
/// Fast path (`rax & 0x3f == 0`): 8x `mov qword ptr [rax + 8*k], 0`,
/// `add rax, 0x40`, `cmp rax, limit`, `jb`, `ret` — preserves every register
/// other than `rax` and returns with the exact flags of the final `cmp`.
/// Cold path (`rax & 0x3f != 0`): executes the original `clzero` loop so the
/// VEH handler emulates the unaligned cache-line alignment cleanly.
#[cfg_attr(not(windows), allow(dead_code))]
fn build_zero_loop_thunk(
    limit: u8,
    thunk_offset: usize,
    stats_page_offset: Option<usize>,
) -> Vec<u8> {
    debug_assert!(limit != 0 && limit != 4 && limit < 16);
    let cmp_rex = 0x48u8 | ((limit >> 3) << 2);
    let cmp_modrm = 0xC0u8 | ((limit & 7) << 3);

    let mut code = Vec::with_capacity(112);
    // test al, 0x3f; jnz .unaligned
    code.extend_from_slice(&[0xA8, 0x3F, 0x75, 0x00]);
    let jnz_disp_at = code.len() - 1;

    if let Some(stats_off) = stats_page_offset {
        emit_lock_inc_rip(&mut code, thunk_offset, stats_off + THUNK_ALIGNED_HITS_OFFSET);
    }

    let aligned_start = code.len();
    // mov qword ptr [rax], 0
    code.extend_from_slice(&[0x48, 0xC7, 0x00, 0, 0, 0, 0]);
    // mov qword ptr [rax + off], 0
    for off in [8u8, 16, 24, 32, 40, 48, 56] {
        code.extend_from_slice(&[0x48, 0xC7, 0x40, off, 0, 0, 0, 0]);
    }
    // add rax, 0x40; cmp rax, limit; jb .aligned; ret
    code.extend_from_slice(&[0x48, 0x83, 0xC0, 0x40]);
    code.extend_from_slice(&[cmp_rex, 0x39, cmp_modrm]);
    let aligned_rel = (aligned_start as isize) - ((code.len() as isize) + 2);
    code.extend_from_slice(&[0x72, aligned_rel as i8 as u8]);
    code.push(0xC3);

    let unaligned_entry = code.len();
    let jnz_rel = (unaligned_entry as isize) - ((jnz_disp_at as isize) + 1);
    code[jnz_disp_at] = jnz_rel as i8 as u8;
    if let Some(stats_off) = stats_page_offset {
        emit_lock_inc_rip(
            &mut code,
            thunk_offset,
            stats_off + THUNK_UNALIGNED_FALLBACKS_OFFSET,
        );
    }
    let unaligned_loop_start = code.len();
    // clzero; add rax, 0x40; cmp rax, limit; jb .unaligned_loop; ret
    code.extend_from_slice(&[0x0F, 0x01, 0xFC]);
    code.extend_from_slice(&[0x48, 0x83, 0xC0, 0x40]);
    code.extend_from_slice(&[cmp_rex, 0x39, cmp_modrm]);
    let unaligned_rel = (unaligned_loop_start as isize) - ((code.len() as isize) + 2);
    code.extend_from_slice(&[0x72, unaligned_rel as i8 as u8]);
    code.push(0xC3);

    debug_assert!(code.len() <= ZERO_THUNK_SIZE);
    code
}

/// Scans `code` for patchable 64-bit `clzero` zeroing loops, skipping 32-bit
/// `67 0F 01 FC` (`clzerod`) sites. Returns `(offset, len, limit_reg)` triples.
#[cfg_attr(not(windows), allow(dead_code))]
fn find_zero_loops(code: &[u8]) -> Vec<(usize, usize, u8)> {
    let mut sites = Vec::new();
    let mut i = 0;
    while i + 12 <= code.len() {
        if code[i] == 0x0F && code[i + 1] == 0x01 && code[i + 2] == 0xFC {
            if i > 0 && code[i - 1] == 0x67 {
                i += 3;
                continue;
            }
            if let Some((len, limit)) = match_zero_loop(&code[i..])
                && len >= 5
                && i + len <= code.len()
            {
                sites.push((i, len, limit));
                i += len;
                continue;
            }
        }
        i += 1;
    }
    sites
}

#[cfg_attr(not(windows), allow(dead_code))]
fn patch_zero_loop_sites(
    code: &mut [u8],
    at: usize,
    thunks: usize,
    sites: &[(usize, usize, u8)],
) -> anyhow::Result<usize> {
    for &(off, len, limit) in sites {
        let target = thunks + usize::from(limit) * ZERO_THUNK_SIZE;
        let rel = target as i64 - (at + off + 5) as i64;
        let Ok(rel) = i32::try_from(rel) else {
            anyhow::bail!("clzero thunk out of rel32 reach");
        };
        code[off] = 0xE8;
        code[off + 1..off + 5].copy_from_slice(&rel.to_le_bytes());
        fill_nops(&mut code[off + 5..off + len]);
    }
    Ok(sites.len())
}

#[cfg(windows)]
static THUNK_PAGES: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
#[cfg(windows)]
static THUNK_STATS_PAGES: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Whether `rip` lies inside a load-time `clzero` thunk page (so the VEH
/// handler emulates its cold unaligned `clzero` without mutating the thunk).
#[cfg(windows)]
fn in_zero_thunk(rip: usize) -> bool {
    let pages = THUNK_PAGES.lock().unwrap_or_else(|e| e.into_inner());
    pages.iter().any(|&base| (base..base + 4096).contains(&rip))
}

/// Returns `(aligned_hits, unaligned_fallbacks)` recorded across all patched
/// `clzero` zeroing thunks when diagnostic counters are enabled, or `(0, 0)`.
#[cfg(windows)]
pub fn clzero_thunk_stats() -> (u64, u64) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    let pages = THUNK_STATS_PAGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut aligned = 0u64;
    let mut unaligned = 0u64;
    for &page in pages.iter() {
        // SAFETY: each entry is a leaked 4 KiB stats page zero-initialized in `emit_zero_thunks`.
        unsafe {
            aligned = aligned.saturating_add(
                AtomicU64::from_ptr((page + THUNK_ALIGNED_HITS_OFFSET) as *mut u64).load(Relaxed),
            );
            unaligned = unaligned.saturating_add(
                AtomicU64::from_ptr((page + THUNK_UNALIGNED_FALLBACKS_OFFSET) as *mut u64)
                    .load(Relaxed),
            );
        }
    }
    (aligned, unaligned)
}

/// Whether the host processor natively implements AMD's `CLZERO` instruction
/// (CPUID leaf `0x8000_0008`, EBX bit 0).
#[cfg(windows)]
fn host_has_clzero() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let max_ext = std::arch::x86_64::__cpuid(0x8000_0000).eax;
        if max_ext < 0x8000_0008 {
            return false;
        }
        let ext = std::arch::x86_64::__cpuid(0x8000_0008);
        ext.ebx & 1 != 0
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether load-time `clzero` loop patching is enabled (`VICTORY_PATCH_CLZERO`,
/// on by default when the host CPU lacks `CLZERO`).
#[cfg(windows)]
fn clzero_patch_enabled() -> bool {
    std::env::var_os("VICTORY_PATCH_CLZERO")
        .and_then(|v| v.into_string().ok())
        .is_none_or(|v| {
            let v = v.trim();
            v != "0" && !v.eq_ignore_ascii_case("off")
        })
}

#[cfg(windows)]
fn clzero_stats_env_enabled() -> bool {
    std::env::var_os("VICTORY_CLZERO_STATS")
        .and_then(|v| v.into_string().ok())
        .is_some_and(|v| {
            let v = v.trim();
            v == "1"
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("yes")
        })
}

#[cfg(windows)]
fn clzero_stats_enabled() -> bool {
    cfg!(feature = "diagnostics") || clzero_stats_env_enabled()
}

#[cfg(windows)]
fn maybe_start_clzero_stats_reporter() {
    use std::sync::atomic::Ordering::Relaxed;
    if !clzero_stats_env_enabled() {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("clzero-stats".into())
            .spawn(|| {
                let mut last = (0u64, 0u64, 0u64);
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(10));
                    let (aligned, unaligned) = clzero_thunk_stats();
                    let emulated = veh::EMULATED.load(Relaxed);
                    if (aligned, unaligned, emulated) == last {
                        continue;
                    }
                    last = (aligned, unaligned, emulated);
                    let total = aligned.saturating_add(unaligned);
                    let aligned_pct = if total > 0 {
                        (aligned as f64) * 100.0 / (total as f64)
                    } else {
                        0.0
                    };
                    tracing::info!(
                        aligned_hits = aligned,
                        unaligned_fallbacks = unaligned,
                        aligned_pct = format_args!("{aligned_pct:.4}%"),
                        veh_emulated = emulated,
                        veh_queries = veh::ASKED.load(Relaxed),
                        "clzero thunk stats"
                    );
                }
            });
    });
}

#[cfg(windows)]
fn emit_zero_thunks(block: *mut u8, with_stats: bool) -> anyhow::Result<usize> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let stats_off = with_stats.then_some(THUNK_STATS_PAGE_OFFSET);
    // SAFETY: `block` is a fresh writable allocation of 4096 (or 8192 if `with_stats`) bytes.
    unsafe {
        std::ptr::write_bytes(block, 0xCC, 4096);
        if with_stats {
            std::ptr::write_bytes(block.add(THUNK_STATS_PAGE_OFFSET), 0, 4096);
        }
    }
    for reg in 1..16u8 {
        if reg == 4 {
            continue;
        }
        let thunk_offset = usize::from(reg) * ZERO_THUNK_SIZE;
        let code = build_zero_loop_thunk(reg, thunk_offset, stats_off);
        // SAFETY: `thunk_offset + code.len() <= 2048 < 4096` inside writable `block`.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), block.add(thunk_offset), code.len());
        }
    }
    let mut old = 0;
    // SAFETY: seals the thunk code page as execute-read.
    if unsafe { VirtualProtect(block as _, 4096, PAGE_EXECUTE_READ, &mut old) } == 0 {
        anyhow::bail!(
            "VirtualProtect(clzero thunks) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    // SAFETY: flushes instruction cache for the newly written thunk page.
    unsafe { FlushInstructionCache(GetCurrentProcess(), block as _, 4096) };
    Ok(block as usize)
}

/// On hosts without native `CLZERO`, rewrites every `clzero` zeroing loop in
/// executable sections of the freshly mapped image into a `call` to a native
/// register-preserving zeroing thunk, eliminating `#UD` VEH traps.
///
/// # Safety
/// `base` is the mapped image described by `info`, and no title code is
/// running in it yet.
#[cfg(windows)]
pub(crate) unsafe fn patch_clzero_loops(
    base: usize,
    info: &victory_pe::ImageInfo,
) -> anyhow::Result<usize> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    if host_has_clzero() {
        return Ok(0);
    }
    maybe_start_clzero_stats_reporter();
    if !clzero_patch_enabled() {
        return Ok(0);
    }
    let mut section_sites: Vec<(usize, usize, Vec<(usize, usize, u8)>)> = Vec::new();
    for section in info
        .sections
        .iter()
        .filter(|s| s.characteristics & crate::tls::SCN_MEM_EXECUTE != 0)
    {
        let start = base + section.rva as usize;
        let len = section.virtual_size as usize;
        if len < 12 {
            continue;
        }
        // SAFETY: the section lies inside the mapped image and no title code runs yet.
        let code = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
        let sites = find_zero_loops(code);
        if !sites.is_empty() {
            section_sites.push((start, len, sites));
        }
    }
    if section_sites.is_empty() {
        return Ok(0);
    }
    let with_stats = clzero_stats_enabled();
    let block_len = if with_stats { 8192 } else { 4096 };
    let block = crate::tls::near_block(base, info.size_of_image as usize, block_len)?;
    let thunks = emit_zero_thunks(block, with_stats)?;
    THUNK_PAGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(thunks);
    if with_stats {
        THUNK_STATS_PAGES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(thunks + THUNK_STATS_PAGE_OFFSET);
    }
    let mut patched = 0;
    for (start, len, sites) in section_sites {
        let mut old = 0;
        // SAFETY: executable section of the mapped image, temporarily made writable before code runs.
        if unsafe { VirtualProtect(start as _, len, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
            anyhow::bail!(
                "VirtualProtect(clzero code) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        // SAFETY: writable now, and no title code runs yet.
        let code = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, len) };
        let res = patch_zero_loop_sites(code, start, thunks, &sites);
        // SAFETY: restoring original page protection and flushing instruction cache.
        unsafe {
            VirtualProtect(start as _, len, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), start as _, len);
        }
        patched += res?;
    }
    tracing::info!(
        patched,
        stats = with_stats,
        "clzero: patched zeroing loops into native thunks"
    );
    Ok(patched)
}

#[cfg(test)]
mod clzero_patch_tests {
    use super::*;

    fn encode_loop(add: &[u8], cmp: &[u8], rel32_jb: bool) -> Vec<u8> {
        let mut v = vec![0x0F, 0x01, 0xFC];
        v.extend_from_slice(add);
        v.extend_from_slice(cmp);
        if rel32_jb {
            let disp = -((v.len() + 6) as i32);
            v.extend_from_slice(&[0x0F, 0x82]);
            v.extend_from_slice(&disp.to_le_bytes());
        } else {
            let disp = -((v.len() + 2) as i8);
            v.extend_from_slice(&[0x72, disp as u8]);
        }
        v
    }

    #[test]
    fn match_zero_loop_covers_all_add_cmp_and_jb_encodings() {
        let adds: [&[u8]; 3] = [
            &[0x48, 0x83, 0xC0, 0x40],
            &[0x48, 0x05, 0x40, 0x00, 0x00, 0x00],
            &[0x48, 0x81, 0xC0, 0x40, 0x00, 0x00, 0x00],
        ];
        for add in adds {
            for rel32 in [false, true] {
                for reg in 1..16u8 {
                    if reg == 4 {
                        continue;
                    }
                    // `cmp rm64(rax), r64(reg)` (opcode 0x39).
                    let cmp39 = [0x48 | ((reg >> 3) << 2), 0x39, 0xC0 | ((reg & 7) << 3)];
                    let bytes = encode_loop(add, &cmp39, rel32);
                    assert_eq!(
                        match_zero_loop(&bytes),
                        Some((bytes.len(), reg)),
                        "39 reg={reg} add={add:02x?} rel32={rel32}"
                    );
                    // `cmp r64(rax), rm64(reg)` (opcode 0x3B).
                    let cmp3b = [0x48 | (reg >> 3), 0x3B, 0xC0 | (reg & 7)];
                    let bytes = encode_loop(add, &cmp3b, rel32);
                    assert_eq!(
                        match_zero_loop(&bytes),
                        Some((bytes.len(), reg)),
                        "3B reg={reg} add={add:02x?} rel32={rel32}"
                    );
                }
            }
        }
    }

    #[test]
    fn match_zero_loop_rejects_invalid_limit_regs_and_non_loops() {
        // `cmp rax, rax` (reg 0) and `cmp rax, rsp` (reg 4) must be rejected.
        for cmp in [
            [0x48, 0x39, 0xC0], // cmp rax, rax (39)
            [0x48, 0x3B, 0xC0], // cmp rax, rax (3B)
            [0x48, 0x39, 0xE0], // cmp rax, rsp (39)
            [0x48, 0x3B, 0xC4], // cmp rax, rsp (3B)
        ] {
            let bytes = encode_loop(&[0x48, 0x83, 0xC0, 0x40], &cmp, false);
            assert_eq!(match_zero_loop(&bytes), None, "{cmp:02x?}");
        }
        // Wrong add immediate (0x20 instead of 0x40).
        assert_eq!(
            match_zero_loop(&encode_loop(&[0x48, 0x83, 0xC0, 0x20], &[0x48, 0x39, 0xD0], false)),
            None
        );
        // Wrong jb target (doesn't branch back to clzero).
        assert_eq!(
            match_zero_loop(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72, 0xF6]),
            None
        );
        // Bare clzero or truncated sequence.
        assert_eq!(match_zero_loop(&[0x0F, 0x01, 0xFC]), None);
        assert_eq!(
            match_zero_loop(&[0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72]),
            None
        );
    }

    #[test]
    fn zero_loop_thunks_encode_cleanly_for_all_limit_regs() {
        for with_stats in [false, true] {
            let stats_off = with_stats.then_some(THUNK_STATS_PAGE_OFFSET);
            for reg in 1..16u8 {
                if reg == 4 {
                    continue;
                }
                let thunk_offset = usize::from(reg) * ZERO_THUNK_SIZE;
                let bytes = build_zero_loop_thunk(reg, thunk_offset, stats_off);
                assert!(bytes.len() <= ZERO_THUNK_SIZE, "reg={reg} len={}", bytes.len());
                // Entry: `test al, 0x3f; jnz .unaligned`.
                assert_eq!(&bytes[..3], &[0xA8, 0x3F, 0x75]);
                let unaligned_entry = 4 + usize::from(bytes[3]);
                // Aligned path ends with `ret` immediately before `.unaligned`.
                assert_eq!(bytes[unaligned_entry - 1], 0xC3);
                // Cold path ends with `ret`.
                assert_eq!(*bytes.last().unwrap(), 0xC3);

                if with_stats {
                    // Verify aligned counter `lock inc [rip + disp32]` right after `jnz`.
                    assert_eq!(&bytes[4..8], &[0xF0, 0x48, 0xFF, 0x05]);
                    let disp_a = i32::from_le_bytes(bytes[8..12].try_into().unwrap());
                    assert_eq!(
                        (thunk_offset + 12) as i64 + i64::from(disp_a),
                        (THUNK_STATS_PAGE_OFFSET + THUNK_ALIGNED_HITS_OFFSET) as i64
                    );
                    // Verify unaligned counter right at `unaligned_entry`.
                    assert_eq!(
                        &bytes[unaligned_entry..unaligned_entry + 4],
                        &[0xF0, 0x48, 0xFF, 0x05]
                    );
                    let disp_u = i32::from_le_bytes(
                        bytes[unaligned_entry + 4..unaligned_entry + 8]
                            .try_into()
                            .unwrap(),
                    );
                    assert_eq!(
                        (thunk_offset + unaligned_entry + 8) as i64 + i64::from(disp_u),
                        (THUNK_STATS_PAGE_OFFSET + THUNK_UNALIGNED_FALLBACKS_OFFSET) as i64
                    );
                }

                let clzero_pos = bytes
                    .windows(3)
                    .position(|w| w == [0x0F, 0x01, 0xFC])
                    .expect("cold unaligned clzero loop present");
                assert_eq!(match_zero_loop(&bytes[clzero_pos..]), Some((12, reg)));
                assert_eq!(
                    decode::decode(&bytes[clzero_pos..]),
                    Some((decode::ConsoleOnly::ClzeroLoop { end_reg: reg }, 12))
                );
                assert_eq!(bytes[clzero_pos + 12], 0xC3);
            }
        }
    }

    #[test]
    fn find_and_patch_zero_loops_rewrites_matching_sites_and_skips_clzerod() {
        let loop12: [u8; 12] = [
            0x0F, 0x01, 0xFC,
            0x48, 0x83, 0xC0, 0x40,
            0x48, 0x39, 0xD0,
            0x72, 0xF4,
        ];
        // A 19-byte loop (`add rax, imm32` + `cmp r64, rm64(r11)` + `jb rel32`) placed at an
        // unaligned offset crossing a 16-byte boundary (13..32), which runtime cmpxchg16b skips.
        let loop19 = encode_loop(
            &[0x48, 0x81, 0xC0, 0x40, 0x00, 0x00, 0x00],
            &[0x49, 0x3B, 0xC3],
            true,
        );
        assert_eq!(loop19.len(), 19);

        let mut buf = vec![0x90u8; 96];
        buf[4] = 0x67;
        buf[5..17].copy_from_slice(&loop12);
        buf[24..36].copy_from_slice(&loop12);
        buf[45..64].copy_from_slice(&loop19);

        let at = 0x0000_7FF6_8000_0000usize;
        let thunks = 0x0000_7FF6_8010_0000usize;
        let sites = find_zero_loops(&buf);
        assert_eq!(sites, vec![(24, 12, 2), (45, 19, 11)]);

        let count = patch_zero_loop_sites(&mut buf, at, thunks, &sites).unwrap();
        assert_eq!(count, 2);
        assert_eq!(buf[24], 0xE8);
        let expected_rel = (thunks + 2 * ZERO_THUNK_SIZE) as i64 - (at + 24 + 5) as i64;
        assert_eq!(&buf[25..29], &i32::try_from(expected_rel).unwrap().to_le_bytes());
        assert_eq!(&buf[29..36], &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00]);
        // Second site (`45..64`, 14 bytes of NOP padding = 9-byte + 5-byte NOP).
        assert_eq!(buf[45], 0xE8);
        let expected_rel19 = (thunks + 11 * ZERO_THUNK_SIZE) as i64 - (at + 45 + 5) as i64;
        assert_eq!(&buf[46..50], &i32::try_from(expected_rel19).unwrap().to_le_bytes());
        assert_eq!(
            &buf[50..64],
            &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x44, 0x00, 0x00]
        );
        // `67 0F 01 FC` (`clzerod`) site untouched.
        assert_eq!(&buf[5..17], &loop12);

        // Out-of-range rel32 fails without mutating the site.
        let mut far_buf = vec![0x90u8; 40];
        far_buf[8..20].copy_from_slice(&loop12);
        let before = far_buf.clone();
        assert!(patch_zero_loop_sites(&mut far_buf, at, 0x0000_0100_0000_0000, &[(8, 12, 2)]).is_err());
        assert_eq!(far_buf, before);
    }
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod clzero_patch_win_tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    #[test]
    fn native_zero_thunk_executes_and_zeroes_aligned_range_preserving_regs() {
        // SAFETY: fresh executable page owned by this test.
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        } as *mut u8;
        assert!(!page.is_null());
        let base = emit_zero_thunks(page, false).unwrap();
        #[repr(C, align(64))]
        struct AlignedBuf([u8; 64 * 7]);
        let mut buf = AlignedBuf([0xA5; 64 * 7]);
        let start = buf.0.as_mut_ptr().wrapping_add(64) as u64;
        let limit = buf.0.as_mut_ptr().wrapping_add(64 * 6) as u64;
        let thunk_addr = base + 2 * ZERO_THUNK_SIZE;
        let end_rax: u64;
        let out_rdx: u64;
        let out_r8: u64;
        let zf_set: u8;
        // SAFETY: calls our freshly emitted leaf zeroing thunk over aligned `buf` lines.
        unsafe {
            std::arch::asm!(
                "call {thunk}",
                "sete cl",
                thunk = in(reg) thunk_addr,
                inout("rax") start => end_rax,
                inout("rdx") limit => out_rdx,
                inout("r8") 0x1234_5678_9ABC_DEF0u64 => out_r8,
                out("cl") zf_set,
            );
        }
        assert_eq!(end_rax, limit);
        assert_eq!(out_rdx, limit);
        assert_eq!(out_r8, 0x1234_5678_9ABC_DEF0);
        assert_eq!(zf_set, 1, "final cmp rax, rdx should set ZF when equal");
        assert!(buf.0[..64].iter().all(|&b| b == 0xA5));
        assert!(buf.0[64..64 * 6].iter().all(|&b| b == 0));
        assert!(buf.0[64 * 6..].iter().all(|&b| b == 0xA5));
        // SAFETY: frees our test allocation.
        unsafe { VirtualFree(page as _, 0, MEM_RELEASE) };
    }

    #[test]
    fn forced_unaligned_thunk_clzero_emulates_through_emulate_on_any_cpu() {
        // SAFETY: fresh executable page owned by this test.
        let page = unsafe {
            VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
        } as *mut u8;
        assert!(!page.is_null());
        let base = emit_zero_thunks(page, false).unwrap();
        THUNK_PAGES.lock().unwrap_or_else(|e| e.into_inner()).push(base);

        #[repr(C, align(64))]
        struct AlignedBuf([u8; 64 * 6]);
        let mut buf = AlignedBuf([0x5A; 64 * 6]);

        for &reg in &[2u8, 9, 12, 15] {
            let thunk_start = base + usize::from(reg) * ZERO_THUNK_SIZE;
            // SAFETY: inside our emitted thunk page.
            let thunk_bytes = unsafe {
                std::slice::from_raw_parts(thunk_start as *const u8, ZERO_THUNK_SIZE)
            };
            let clzero_off = thunk_bytes
                .windows(3)
                .position(|w| w == [0x0F, 0x01, 0xFC])
                .expect("cold clzero present in thunk");
            let clzero_rip = (thunk_start + clzero_off) as u64;

            for &(off, align_limit) in &[(1usize, false), (7, true), (63, false)] {
                buf.0.fill(0x5A);
                let start_u = buf.0.as_mut_ptr().wrapping_add(64 + off) as u64;
                let limit_u = if align_limit {
                    buf.0.as_mut_ptr().wrapping_add(64 * 3) as u64
                } else {
                    buf.0.as_mut_ptr().wrapping_add(64 * 3 + off) as u64
                };
                // SAFETY: plain context struct zero-initialized for emulation test.
                let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
                ctx.Rip = clzero_rip;
                ctx.Rax = start_u;
                match reg {
                    2 => ctx.Rdx = limit_u,
                    9 => ctx.R9 = limit_u,
                    12 => ctx.R12 = limit_u,
                    15 => ctx.R15 = limit_u,
                    _ => unreachable!(),
                }

                let emulated_before = veh::EMULATED.load(Relaxed);
                // SAFETY: `ctx` points to our thunk's cold clzero loop and writable `buf`.
                let status = unsafe { emulate(&mut ctx) };
                assert_eq!(status, -1);
                assert!(veh::EMULATED.load(Relaxed) > emulated_before);
                // SAFETY: `ctx.Rip` points to the `ret` immediately after the 12-byte loop.
                assert_eq!(unsafe { *(ctx.Rip as *const u8) }, 0xC3);
                let expected_rax = buf.0.as_mut_ptr().wrapping_add(64 * 3 + off) as u64;
                assert_eq!(ctx.Rax, expected_rax);
                assert_eq!(ctx.EFlags & 1, 0, "CF must be clear");
                assert_eq!(ctx.EFlags & (1 << 6) != 0, !align_limit, "ZF");
                assert!(buf.0[..64].iter().all(|&b| b == 0x5A));
                assert!(buf.0[64..64 * 3].iter().all(|&b| b == 0));
                assert!(buf.0[64 * 3..].iter().all(|&b| b == 0x5A));
            }
        }

        THUNK_PAGES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&p| p != base);
        // SAFETY: frees our test allocation.
        unsafe { VirtualFree(page as _, 0, MEM_RELEASE) };
    }
}
