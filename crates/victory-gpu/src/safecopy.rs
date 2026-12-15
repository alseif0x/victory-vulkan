//! Copies between our memory and the title's that fail instead of faulting.
//!
//! Title memory may be unmapped, remapped or made read-only by the title's
//! other threads while we copy it, so copies went through the kernel
//! (`ReadProcessMemory`, `NtWriteVirtualMemory`), which reports a missing
//! page instead of faulting: some 35,000 calls a frame, each of which locks
//! the pages it copies, 39 ms of kernel time on the submitting thread alone.
//!
//! [`copy`] uses a 128-byte unrolled AVX2 loop (with 32-byte and scalar tails,
//! no upper length ceiling so 4 KiB–64 KiB `wsync` reads stay on AVX2) for
//! lengths >= 32 when AVX2 is available, and `rep movsq`/`rep movsb` otherwise.
//! A fault in it is taken by the handler of [`crate::watch`]
//! (`on_write`, the first in the process), which opens a block we guard
//! ourselves and lets the copy go on, and otherwise sends it to its failing
//! exit. `VICTORY_SAFE_COPY=0`: through the kernel, as before.

use std::sync::OnceLock;

std::arch::global_asm!(
    ".globl victory_safe_copy",
    ".globl victory_safe_copy_at",
    ".globl victory_safe_copy_after",
    ".globl victory_safe_copy_failed",
    ".globl victory_safe_copy_avx2",
    ".globl victory_safe_copy_avx2_at",
    ".globl victory_safe_copy_avx2_after",
    ".globl victory_safe_copy_avx2_failed",
    // rcx destination, rdx source, r8 bytes; eax: whether all were copied.
    // Scalar leaf routine (`rep movsq` + `rep movsb`) that leaves the stack
    // alone (saving rsi/rdi in volatile r10/r11) so stack walks work cleanly.
    // Used for lengths < 32 bytes or on hosts without AVX2.
    "victory_safe_copy:",
    "mov r10, rsi",
    "mov r11, rdi",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    "shr rcx, 3",
    "victory_safe_copy_at:",
    "rep movsq",
    "mov rcx, r8",
    "and rcx, 7",
    "rep movsb",
    "victory_safe_copy_after:",
    "mov eax, 1",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    "victory_safe_copy_failed:",
    "xor eax, eax",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    // 128-byte unrolled AVX2 leaf routine (4x ymm0..ymm3) with 32-byte loop
    // and scalar `rep movsq`/`rep movsb` tail; no upper length ceiling so
    // 4 KiB-64 KiB `wsync` reads use AVX2 end-to-end. Preserves rsi/rdi in
    // volatile r10/r11 without touching rsp.
    ".p2align 4",
    "victory_safe_copy_avx2:",
    "mov r10, rsi",
    "mov r11, rdi",
    "mov r9, r8",
    "shr r9, 7",
    "jz 3f",
    "victory_safe_copy_avx2_at:",
    "4:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "vmovdqu ymmword ptr [rcx + 32], ymm1",
    "vmovdqu ymmword ptr [rcx + 64], ymm2",
    "vmovdqu ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "dec r9",
    "jnz 4b",
    "3:",
    "mov r9, r8",
    "and r9, 127",
    "shr r9, 5",
    "jz 5f",
    "1:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "dec r9",
    "jnz 1b",
    "5:",
    "vzeroupper",
    "and r8, 31",
    "jz 2f",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    "shr rcx, 3",
    "rep movsq",
    "mov rcx, r8",
    "and rcx, 7",
    "rep movsb",
    "victory_safe_copy_avx2_after:",
    "2:",
    "mov eax, 1",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    "victory_safe_copy_avx2_failed:",
    "vzeroupper",
    "xor eax, eax",
    "mov rsi, r10",
    "mov rdi, r11",
    "ret",
    ".globl victory_safe_put",
    ".globl victory_safe_put_at",
    ".globl victory_safe_put_after",
    ".globl victory_safe_put_failed",
    // rcx destination, rdx what was there, r8 what is to be there, r9 blocks
    // of eight dwords: stores the dwords in which the two differ, and no
    // other byte. eax: whether all could be stored.
    "victory_safe_put:",
    "test r9, r9",
    "jz 4f",
    "vpcmpeqd ymm3, ymm3, ymm3",
    "2:",
    "vmovdqu ymm1, ymmword ptr [r8]",
    "vpcmpeqd ymm2, ymm1, ymmword ptr [rdx]",
    "vmovmskps eax, ymm2",
    "cmp eax, 255",
    "je 3f",
    "vpxor ymm2, ymm2, ymm3",
    "victory_safe_put_at:",
    "vpmaskmovd ymmword ptr [rcx], ymm2, ymm1",
    "victory_safe_put_after:",
    "nop",
    "3:",
    "add rcx, 32",
    "add rdx, 32",
    "add r8, 32",
    "dec r9",
    "jnz 2b",
    "vzeroupper",
    "4:",
    "mov eax, 1",
    "ret",
    "victory_safe_put_failed:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl victory_safe_merge",
    ".globl victory_safe_merge_at",
    ".globl victory_safe_merge_after",
    ".globl victory_safe_merge_failed",
    // rcx title memory, rdx what the card holds, r8 what it held when last
    // looked at, r9 blocks of 32 bytes, fifth where the two counts go. Where
    // a byte of the second differs from the third, it goes into title memory
    // (as whole dwords, and only dwords that then differ from what is there)
    // and into the third; each block of title memory is read just before it
    // is written. rax: the blocks left when a page of title memory could not
    // be read or written (0: all done). The counts: blocks in which the
    // second and third differed, dwords stored in title memory.
    "victory_safe_merge:",
    "xor r10d, r10d",
    "xor r11d, r11d",
    "test r9, r9",
    "jz 6f",
    "vpcmpeqd ymm5, ymm5, ymm5",
    "2:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vpcmpeqb ymm1, ymm0, ymmword ptr [r8]",
    "vpmovmskb eax, ymm1",
    "cmp eax, -1",
    "je 5f",
    "victory_safe_merge_at:",
    "vmovdqu ymm2, ymmword ptr [rcx]",
    "vpblendvb ymm3, ymm0, ymm2, ymm1",
    "vpcmpeqd ymm4, ymm3, ymm2",
    "vmovmskps eax, ymm4",
    "xor eax, 255",
    "jz 4f",
    "cmp eax, 255",
    "je 3f",
    "vpxor ymm4, ymm4, ymm5",
    "vpmaskmovd ymmword ptr [rcx], ymm4, ymm3",
    "jmp 7f",
    "3:",
    "vmovdqu ymmword ptr [rcx], ymm3",
    "victory_safe_merge_after:",
    "7:",
    "popcnt eax, eax",
    "add r11, rax",
    "4:",
    "inc r10",
    "vmovdqu ymmword ptr [r8], ymm0",
    "5:",
    "add rcx, 32",
    "add rdx, 32",
    "add r8, 32",
    "dec r9",
    "jnz 2b",
    "6:",
    "victory_safe_merge_failed:",
    "vzeroupper",
    "mov rax, qword ptr [rsp + 40]",
    "mov qword ptr [rax], r10",
    "mov qword ptr [rax + 8], r11",
    "mov rax, r9",
    "ret",
    ".globl victory_safe_changed",
    ".globl victory_safe_changed_at",
    ".globl victory_safe_changed_after",
    ".globl victory_safe_changed_failed",
    // rcx title memory, rdx what was last seen there, r8 records of 32
    // bytes, r9 a bit per record (zeroed by the caller): each record of
    // title memory is read once; where it differs from the one last seen it
    // goes over that one, and then its bit is set. eax: whether all could
    // be read (where one could not, those before it are done).
    "victory_safe_changed:",
    "xor r10d, r10d",
    "test r8, r8",
    "jz 3f",
    "2:",
    "victory_safe_changed_at:",
    "vmovdqu ymm0, ymmword ptr [rcx]",
    "victory_safe_changed_after:",
    "vpcmpeqb ymm1, ymm0, ymmword ptr [rdx]",
    "vpmovmskb eax, ymm1",
    "cmp eax, -1",
    "je 4f",
    "vmovdqu ymmword ptr [rdx], ymm0",
    "bts qword ptr [r9], r10",
    "4:",
    "add rcx, 32",
    "add rdx, 32",
    "inc r10",
    "cmp r10, r8",
    "jb 2b",
    "3:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    "victory_safe_changed_failed:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl victory_safe_diff",
    ".globl victory_safe_diff_at",
    ".globl victory_safe_diff_after",
    ".globl victory_safe_diff_failed",
    // rcx guest src, rdx immutable was, r8 writable now_out, r9 len.
    // Fused 64B/iter AVX2 diff: reads guest `src` and compares against `was`
    // without touching `now_out` while equal. On first differing 64B block
    // (or tail byte), writes the already-loaded guest bytes to `now_out` and
    // copies the rest of `[first_diff_off..len)` into `now_out`.
    // Returns:
    //   -1 (usize::MAX) => faulted reading `src`
    //   len             => 100% identical (0 bytes written to `now_out`)
    //   0 <= off < len  => first diff at `off`; `now_out[off..len]` holds guest bytes.
    // Leaf function touching ONLY volatile registers (rax, r10, r11, ymm0..ymm3).
    "victory_safe_diff:",
    "xor r10d, r10d",
    "cmp r9, 64",
    "jb 5f",
    "lea r11, [r9 - 64]",
    "victory_safe_diff_at:",
    "1:",
    "vmovdqu ymm0, ymmword ptr [rcx + r10]",
    "vmovdqu ymm1, ymmword ptr [rcx + r10 + 32]",
    "vpcmpeqb ymm2, ymm0, ymmword ptr [rdx + r10]",
    "vpcmpeqb ymm3, ymm1, ymmword ptr [rdx + r10 + 32]",
    "vpand ymm2, ymm2, ymm3",
    "vpmovmskb eax, ymm2",
    "cmp eax, -1",
    "jne 2f",
    "add r10, 64",
    "cmp r10, r11",
    "jbe 1b",
    "5:",
    "cmp r10, r9",
    "jae 7f",
    "movzx eax, byte ptr [rcx + r10]",
    "cmp al, byte ptr [rdx + r10]",
    "jne 6f",
    "inc r10",
    "jmp 5b",
    "6:",
    "mov byte ptr [r8 + r10], al",
    "mov rax, r10",
    "inc r10",
    "jmp 4f",
    "2:",
    "mov rax, r10",
    "vmovdqu ymmword ptr [r8 + r10], ymm0",
    "vmovdqu ymmword ptr [r8 + r10 + 32], ymm1",
    "add r10, 64",
    "cmp r10, r11",
    "ja 4f",
    "3:",
    "vmovdqu ymm0, ymmword ptr [rcx + r10]",
    "vmovdqu ymm1, ymmword ptr [rcx + r10 + 32]",
    "vmovdqu ymmword ptr [r8 + r10], ymm0",
    "vmovdqu ymmword ptr [r8 + r10 + 32], ymm1",
    "add r10, 64",
    "cmp r10, r11",
    "jbe 3b",
    "4:",
    "cmp r10, r9",
    "jae 8f",
    "movzx r11d, byte ptr [rcx + r10]",
    "mov byte ptr [r8 + r10], r11b",
    "inc r10",
    "jmp 4b",
    "victory_safe_diff_after:",
    "7:",
    "mov rax, r9",
    "8:",
    "vzeroupper",
    "ret",
    "victory_safe_diff_failed:",
    "vzeroupper",
    "mov rax, -1",
    "ret",
    ".globl victory_safe_diff_mask",
    ".globl victory_safe_diff_mask_at",
    ".globl victory_safe_diff_mask_after",
    ".globl victory_safe_diff_mask_failed",
    // rcx guest src, rdx immutable was, r8 *const DiffMaskOut { now_out, mask }, r9 len.
    // Caller guarantees `len <= 65536`, `(len & 63) == 0`, and `mask` (16 x u64 = 128 B)
    // is zeroed. Single-pass 64B/iter AVX2 diff: reads guest `src` and compares against
    // `was`. When equal: does NOT write `now_out`. When differing: writes ONLY that 64B
    // block to `now_out` and sets bit `block_idx = off >> 6` in `mask[block_idx >> 6]`.
    // Returns in eax:
    //   -1 => faulted reading `src`
    //    0 => 100% identical (0 bytes written to `now_out`)
    //    1 => >= 1 differing 64B block written to `now_out` with bits set in `mask`.
    // Pure Windows x64 leaf function touching ONLY volatile regs (rax, r8..r11, ymm0..ymm3)
    // and never modifying rsp or any non-volatile register.
    ".p2align 4",
    "victory_safe_diff_mask:",
    "mov r10, qword ptr [r8]",
    "mov r11, qword ptr [r8 + 8]",
    "xor r8d, r8d",
    "cmp r9, 64",
    "jb 4f",
    "victory_safe_diff_mask_at:",
    "1:",
    "vmovdqu ymm0, ymmword ptr [rcx + r8]",
    "vmovdqu ymm1, ymmword ptr [rcx + r8 + 32]",
    "vpcmpeqb ymm2, ymm0, ymmword ptr [rdx + r8]",
    "vpcmpeqb ymm3, ymm1, ymmword ptr [rdx + r8 + 32]",
    "vpand ymm2, ymm2, ymm3",
    "vpmovmskb eax, ymm2",
    "cmp eax, -1",
    "je 2f",
    "vmovdqu ymmword ptr [r10 + r8], ymm0",
    "vmovdqu ymmword ptr [r10 + r8 + 32], ymm1",
    "mov rax, r8",
    "shr rax, 6",
    "bts qword ptr [r11], rax",
    "2:",
    "add r8, 64",
    "cmp r8, r9",
    "jb 1b",
    "victory_safe_diff_mask_after:",
    "4:",
    "vmovdqu ymm0, ymmword ptr [r11]",
    "vpor ymm0, ymm0, ymmword ptr [r11 + 32]",
    "vpor ymm0, ymm0, ymmword ptr [r11 + 64]",
    "vpor ymm0, ymm0, ymmword ptr [r11 + 96]",
    "vptest ymm0, ymm0",
    "setnz al",
    "movzx eax, al",
    "vzeroupper",
    "ret",
    "victory_safe_diff_mask_failed:",
    "vzeroupper",
    "mov eax, -1",
    "ret",
);

/// Packed output pointers passed in `r8` to [`victory_safe_diff_mask`] so all 4 Windows x64
/// ABI arguments remain in registers (`rcx, rdx, r8, r9`) with zero stack frame.
#[repr(C)]
struct DiffMaskOut {
    now_out: *mut u8,
    mask: *mut u64,
}

unsafe extern "system" {
    fn victory_safe_copy(dst: *mut u8, src: *const u8, len: usize) -> u32;
    fn victory_safe_copy_at();
    fn victory_safe_copy_after();
    fn victory_safe_copy_failed();
    fn victory_safe_copy_avx2(dst: *mut u8, src: *const u8, len: usize) -> u32;
    fn victory_safe_copy_avx2_at();
    fn victory_safe_copy_avx2_after();
    fn victory_safe_copy_avx2_failed();
    fn victory_safe_put(dst: *mut u8, was: *const u8, now: *const u8, blocks: usize) -> u32;
    fn victory_safe_put_at();
    fn victory_safe_put_after();
    fn victory_safe_put_failed();
    fn victory_safe_merge(title: *mut u8, now: *const u8, held: *mut u8, blocks: usize, counts: *mut [u64; 2]) -> usize;
    fn victory_safe_merge_at();
    fn victory_safe_merge_after();
    fn victory_safe_merge_failed();
    fn victory_safe_changed(title: *const u8, seen: *mut u8, records: usize, bits: *mut u64) -> u32;
    fn victory_safe_changed_at();
    fn victory_safe_changed_after();
    fn victory_safe_changed_failed();
    fn victory_safe_diff(src: *const u8, was: *const u8, now_out: *mut u8, len: usize) -> usize;
    fn victory_safe_diff_at();
    fn victory_safe_diff_after();
    fn victory_safe_diff_failed();
    fn victory_safe_diff_mask(src: *const u8, was: *const u8, out: *const DiffMaskOut, len: usize) -> i32;
    fn victory_safe_diff_mask_at();
    fn victory_safe_diff_mask_after();
    fn victory_safe_diff_mask_failed();
}

/// The records of 32 bytes at `title` (`records` of them) that differ from
/// those in `seen`: each is read once, goes over the one in `seen`, and gets
/// its bit in `bits` (record n: bit n % 64 of word n / 64). False if a page
/// of title memory could not be read: then the records before it are done,
/// and the others are as they were.
///
/// # Safety
/// `seen` holds `records * 32` bytes of ours that nothing else reads or
/// writes meanwhile, and `bits` at least `records.div_ceil(64)` words, all
/// 0; `title` is as [`copy`]'s source. [`on`] must have been asked.
pub(crate) unsafe fn changed(title: *const u8, seen: *mut u8, records: usize, bits: &mut [u64]) -> bool {
    assert!(bits.len() >= records.div_ceil(64));
    // SAFETY: a fault reading title memory leaves through the failing exit
    // ([`failing_exit`]); the rest is the caller's.
    unsafe { victory_safe_changed(title, seen, records, bits.as_mut_ptr()) != 0 }
}

/// What [`merge`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Merged {
    /// Blocks of 32 bytes in which the card's bytes were new.
    pub(crate) new: u64,
    /// Dwords stored in title memory.
    pub(crate) dwords: u64,
    /// Whether title memory could be read and written wherever it had to be.
    pub(crate) there: bool,
}

/// What shaders wrote goes into title memory: every byte of `now` that
/// differs from the one in `held` goes to `title` and into `held`, every
/// other byte of both stays as it is. Title memory is read 32 bytes at a
/// time, each just before what changes of them is stored, and only the
/// dwords that change are stored (at ends that are no dword's, bytes): the
/// title's own threads may be writing those beside them.
///
/// Where title memory cannot be read or written, the rest of `held` takes
/// `now` if `take` says so (the caller has the card's bytes nowhere else),
/// else it stays.
///
/// # Safety
/// `now` and `held` are `len` bytes of ours, not overlapping, that nothing
/// else writes (but for `now` the card: it is read once); `title` is as
/// [`copy`]'s. The stretch lies in one page of 4 KiB of title memory. [`on`]
/// must have been asked.
pub(crate) unsafe fn merge(title: *mut u8, now: *const u8, held: *mut u8, len: usize, take: bool) -> Merged {
    let mut out = Merged { there: true, ..Merged::default() };
    let mut at = 0;
    while at < len {
        let address = title.addr() + at;
        let left = len - at;
        if !address.is_multiple_of(4) || left < 4 {
            // A dword only partly in the stretch: its bytes one by one.
            // SAFETY: inside the stretch.
            unsafe {
                let byte = now.add(at).read_volatile();
                let mut there = 0u8;
                if byte != held.add(at).read() {
                    out.new += 1;
                    let mut ok = copy(&mut there, title.add(at), 1);
                    if ok && there != byte {
                        ok = copy(title.add(at), &byte, 1);
                        out.dwords += u64::from(ok);
                    }
                    out.there &= ok;
                    if ok || take {
                        held.add(at).write(byte);
                    }
                }
            }
            at += 1;
            continue;
        }
        let into = address % 32;
        let mut counts = [0u64; 2];
        if into != 0 || left < 32 {
            // Part of a block: in a block of its own, equal beside the part.
            let n = (32 - into).min(left) & !3;
            let (mut new, mut old) = ([0u8; 32], [0u8; 32]);
            // SAFETY: inside the stretch; the block of title memory around
            // it lies in the same page, and nothing of it outside the part
            // is stored (the two arrays are equal there).
            unsafe {
                std::ptr::copy_nonoverlapping(now.add(at), new.as_mut_ptr().add(into), n);
                std::ptr::copy_nonoverlapping(held.add(at), old.as_mut_ptr().add(into), n);
                let stuck = victory_safe_merge(title.wrapping_add(at).wrapping_sub(into), new.as_ptr(), old.as_mut_ptr(), 1, &mut counts);
                out.there &= stuck == 0;
                let from = if stuck != 0 && take { new.as_ptr() } else { old.as_ptr() };
                std::ptr::copy_nonoverlapping(from.add(into), held.add(at), n);
            }
            at += n;
        } else {
            let blocks = left / 32;
            // SAFETY: whole blocks of the stretch.
            let stuck = unsafe { victory_safe_merge(title.add(at), now.add(at), held.add(at), blocks, &mut counts) };
            if stuck != 0 {
                out.there = false;
                if take {
                    let from = at + (blocks - stuck) * 32;
                    // SAFETY: the blocks that were not done.
                    unsafe { std::ptr::copy_nonoverlapping(now.add(from), held.add(from), stuck * 32) };
                }
            }
            at += blocks * 32;
        }
        out.new += counts[0];
        out.dwords += counts[1];
    }
    out
}

/// Whether the `len` bytes at `a` and `b` differ.
///
/// # Safety
/// Both are `len` bytes that can be read; the card may be writing them.
pub(crate) unsafe fn differ(a: *const u8, b: *const u8, len: usize) -> bool {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_setzero_si256, _mm256_testz_si256, _mm256_xor_si256};
    /// # Safety
    /// [`differ`]'s; the processor has AVX2 (as the code above assumes).
    #[target_feature(enable = "avx2")]
    unsafe fn blocks(a: *const u8, b: *const u8, n: usize) -> bool {
        let mut at = 0;
        while at < n {
            let mut any = _mm256_setzero_si256();
            for k in at..n.min(at + 4) {
                // SAFETY: block `k`, inside both.
                let (x, y) = unsafe {
                    (_mm256_loadu_si256(a.add(k * 32).cast::<__m256i>()), _mm256_loadu_si256(b.add(k * 32).cast::<__m256i>()))
                };
                any = _mm256_or_si256(any, _mm256_xor_si256(x, y));
            }
            if _mm256_testz_si256(any, any) == 0 {
                return true;
            }
            at += 4;
        }
        false
    }
    // SAFETY: the caller's.
    if unsafe { blocks(a, b, len / 32) } {
        return true;
    }
    // SAFETY: the bytes behind the blocks.
    (len / 32 * 32..len).any(|i| unsafe { a.add(i).read_volatile() != b.add(i).read_volatile() })
}

/// Puts `now` at `dst` where it differs from `was`, whole dwords (as `dst`
/// is aligned) and not a byte beside them: other threads may be writing
/// those. At the ends, single bytes of a dword only partly in the stretch.
/// False if a page could not be written; then some may have been.
///
/// # Safety
/// As [`copy`]'s.
pub(crate) unsafe fn put_changed(dst: *mut u8, was: &[u8], now: &[u8]) -> bool {
    assert_eq!(was.len(), now.len());
    let n = now.len();
    let head = dst.addr().wrapping_neg() & 3;
    let head = head.min(n);
    let blocks = (n - head) / 32;
    let tail = head + blocks * 32;
    let mut all = true;
    if blocks > 0 {
        // SAFETY: the two slices hold the blocks; the destination's faults
        // leave through the failing exit.
        all &= unsafe { victory_safe_put(dst.add(head), was[head..].as_ptr(), now[head..].as_ptr(), blocks) != 0 };
    }
    let single = |from: usize, to: usize| {
        let mut all = true;
        let mut i = from;
        while i < to {
            // A whole aligned dword, or the bytes there are of one.
            let len = (4 - (dst.addr() + i) % 4).min(to - i);
            if was[i..i + len] != now[i..i + len] {
                // SAFETY: inside the stretch.
                all &= unsafe { copy(dst.add(i), now[i..].as_ptr(), len) };
            }
            i += len;
        }
        all
    };
    all &= single(0, head);
    all &= single(tail, n);
    all
}

/// Whether copies are made here and not by the kernel.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_SAFE_COPY").is_none_or(|v| v != "0");
        if on {
            crate::watch::install();
        }
        on
    })
}

/// Copies `len` bytes. False if a page of the source cannot be read or one
/// of the destination cannot be written; then some of the bytes may have
/// been copied.
///
/// # Safety
/// Of the two ranges, what is not title memory must be valid, and no Rust
/// reference may cover the destination. [`on`] must have been asked.
pub(crate) unsafe fn copy(dst: *mut u8, src: *const u8, len: usize) -> bool {
    static HAS_AVX2: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let avx2 = match HAS_AVX2.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let has = std::arch::is_x86_feature_detected!("avx2");
            HAS_AVX2.store(if has { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
            has
        }
    };
    // SAFETY: a fault on either side leaves through the failing exit
    // ([`failing_exit`]); the rest is the caller's.
    if avx2 && len >= 32 {
        unsafe { victory_safe_copy_avx2(dst, src, len) != 0 }
    } else {
        unsafe { victory_safe_copy(dst, src, len) != 0 }
    }
}

/// `VICTORY_VK_SOFT_READS` (on unless `0`): [`copy_title`] reads views the runtime keeps in
/// its books alone from their pages.
pub(crate) fn soft_reads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VK_SOFT_READS").is_none_or(|v| v != "0"))
}

/// [`copy`] where the source is title memory: what views the runtime keeps in its books
/// alone (`VICTORY_SOFT_VIEWS`) show of it is read from their pages, and the views stay as
/// they are; the rest as [`copy`]. A plain [`copy`] of such a view faults, and the fault
/// handler makes it a view of the host's: a map under the runtime's lock (which the title's
/// mapping calls hold for tens of milliseconds) and an unmap later, for bytes that are the
/// same either way. Measured in the interview (run le1): 2,500 to 6,300 such faults every
/// 10 s, 2 to 6 s of our threads' time.
///
/// # Safety
/// As [`copy`].
pub(crate) unsafe fn copy_title(dst: *mut u8, src: *const u8, len: usize) -> bool {
    let soft = match crate::watch::soft() {
        Some(soft) if soft_reads() => soft,
        // SAFETY: the caller's.
        _ => return unsafe { copy(dst, src, len) },
    };
    let mut done = 0;
    while done < len {
        let (at, to) = (src.wrapping_add(done), dst.wrapping_add(done));
        let (mut from_pages, mut n) = (soft.read)(at as usize, to, len - done);
        // SAFETY: the caller's, for a part of its ranges.
        if !from_pages && n != 0 && !unsafe { copy(to, at, n) } {
            // (Noted in the books between the question and the copy: once more.)
            (from_pages, n) = (soft.read)(at as usize, to, len - done);
            if !from_pages {
                return false;
            }
        }
        if n == 0 {
            return false;
        }
        done += n;
    }
    true
}

/// Variant of [`copy_title`] for callers that have ALREADY verified `[src..src + len)`
/// contains no soft views (`!page_has_soft`), skipping the per-call `crate::watch::soft()` /
/// `(soft.read)` `LAZY.read()` lookup and delegating directly to the AVX2/scalar VEH-safe
/// [`copy`] path.
///
/// # Safety
/// As [`copy`], and caller must ensure `[src..src + len)` does not require `soft_reads()`
/// emulation (any unexpected unmapped/soft access faults cleanly to `false` if unhandled).
#[inline]
pub(crate) unsafe fn copy_title_no_soft(dst: *mut u8, src: *const u8, len: usize) -> bool {
    // SAFETY: caller verified `!page_has_soft` and upheld [`copy`]'s preconditions.
    unsafe { copy(dst, src, len) }
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[inline]
fn has_avx2() -> bool {
    static HAS_AVX2: OnceLock<bool> = OnceLock::new();
    *HAS_AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// Fault-safe AVX2 64B/iter fused diff between guest pointer `src` and immutable
/// `was` (`was.len() == now_out.len()`, typically 64 KiB) when the caller has ALREADY
/// verified that `[src..src + was.len())` contains no soft views (avoiding per-page
/// `LAZY.read()` locks):
/// - `None` => faulted, `VICTORY_SAFE_COPY=0`, length mismatch, or unsupported.
/// - `Some(None)` => 100% unchanged; zero bytes written to `now_out`.
/// - `Some(Some(first_diff_off))` => first difference found at `first_diff_off` (64B-aligned on
///   the AVX2 path); `[0..first_diff_off]` matches `was`, and `now_out[first_diff_off..was.len()]`
///   holds the exact fault-safely copied guest bytes from `src + first_diff_off`.
///
/// # Safety
/// Same as [`diff_against`], and caller must ensure `[src..src + was.len())` does not
/// require `soft_reads()` emulation (any unexpected unmapped/soft access faults cleanly to
/// `None` if unhandled).
pub(crate) unsafe fn diff_against_no_soft(
    src: *const u8,
    was: &[u8],
    now_out: &mut [u8],
) -> Option<Option<usize>> {
    if was.len() != now_out.len() || !on() {
        return None;
    }
    if was.is_empty() {
        return Some(None);
    }
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        if !has_avx2() {
            return None;
        }
        // SAFETY: `was` and `now_out` have identical length; any fault reading `src`
        // exits cleanly through `victory_safe_diff_failed` via `failing_exit`.
        let res = unsafe { victory_safe_diff(src, was.as_ptr(), now_out.as_mut_ptr(), was.len()) };
        if res == usize::MAX {
            None
        } else if res == was.len() {
            Some(None)
        } else {
            Some(Some(res))
        }
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        let _ = (src, was, now_out);
        None
    }
}

/// Fault-safe AVX2 64B/iter fused diff between guest pointer `src` and immutable
/// `was` (`was.len() == now_out.len()`, typically 64 KiB):
/// - `None` => faulted, soft view present, `VICTORY_SAFE_COPY=0`, length mismatch, or unsupported
///   (caller falls back to `read_guest_page_bytes`).
/// - `Some(None)` => 100% unchanged; zero bytes written to `now_out`.
/// - `Some(Some(first_diff_off))` => first difference found at `first_diff_off` (64B-aligned on
///   the AVX2 path); `[0..first_diff_off]` matches `was`, and `now_out[first_diff_off..was.len()]`
///   holds the exact fault-safely copied guest bytes from `src + first_diff_off`.
///
/// # Safety
/// `was` and `now_out` must be valid host slices of equal length; `src` is guest memory
/// (faults reading `src` exit cleanly via `watch::on_write`). Caller must hold no locks that
/// would deadlock with the VEH handler.
pub(crate) unsafe fn diff_against(
    src: *const u8,
    was: &[u8],
    now_out: &mut [u8],
) -> Option<Option<usize>> {
    if was.len() != now_out.len() || !on() {
        return None;
    }
    if was.is_empty() {
        return Some(None);
    }
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        if !has_avx2() {
            return None;
        }
        if let Some(soft) = crate::watch::soft()
            && soft_reads()
            && !(soft.runs)(src as usize, was.len()).is_empty()
        {
            return None;
        }
        // SAFETY: `soft` check passed above; remaining safety invariants are the caller's.
        unsafe { diff_against_no_soft(src, was, now_out) }
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        let _ = (src, was, now_out);
        None
    }
}

/// Single-pass fault-safe AVX2 64B/iter mask diff between guest pointer `src` and immutable
/// `was` when the caller has ALREADY verified `!page_has_soft`:
/// - Requires `was.len() == now_out.len() && was.len() <= 65_536 && (was.len() & 63) == 0 && on()`.
/// - Zeroes `*dirty_blocks = [0u64; 16]`.
/// - Equal 64B blocks are **NOT** written to `now_out`.
/// - Differing 64B blocks are written ONLY at their exact 64B offsets in `now_out`, with bit
///   `block_idx = off >> 6` set in `dirty_blocks[block_idx >> 6]`.
/// - Returns `None` on VEH fault / no-AVX2 / `!on()` / invalid length;
///   `Some(false)` if 100% identical (0 bytes written to `now_out`);
///   `Some(true)` if any 64B block differed.
///
/// **Important**: unchanged 64B blocks in `now_out` are NOT populated; callers staging
/// directly from `now_out` should pass `gap_bytes = 0` to [`runs_from_64b_mask`] (or
/// backfill unchanged gap blocks from `was` before staging).
///
/// # Safety
/// Same as [`diff_against_no_soft`].
pub(crate) unsafe fn diff_against_mask_no_soft(
    src: *const u8,
    was: &[u8],
    now_out: &mut [u8],
    dirty_blocks: &mut [u64; 16],
) -> Option<bool> {
    if was.len() != now_out.len() || was.len() > 65_536 || (was.len() & 63) != 0 || !on() {
        return None;
    }
    *dirty_blocks = [0u64; 16];
    if was.is_empty() {
        return Some(false);
    }
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        if !has_avx2() {
            return None;
        }
        let out = DiffMaskOut {
            now_out: now_out.as_mut_ptr(),
            mask: dirty_blocks.as_mut_ptr(),
        };
        // SAFETY: `was` and `now_out` have identical valid length `<= 65536` and multiple of 64;
        // `dirty_blocks` holds 16 zeroed `u64` words (1024 bits = 65536 B); any fault reading
        // `src` exits cleanly through `victory_safe_diff_mask_failed` via `failing_exit`.
        let res = unsafe { victory_safe_diff_mask(src, was.as_ptr(), &out, was.len()) };
        if res < 0 {
            None
        } else {
            Some(res != 0)
        }
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        let _ = (src, was, now_out);
        None
    }
}

/// Converts set 64B-block bits in `dirty_blocks` into coalesced **`(offset, len)`** byte runs
/// clamped to `len`, merging consecutive runs separated by `<= gap_bytes`.
///
/// Uses `trailing_zeros()` + `trailing_ones()` run-scanning so full-page diffs scan in 16
/// word iterations instead of 1,024 bit iterations.
pub(crate) fn runs_from_64b_mask(
    dirty_blocks: &[u64; 16],
    len: usize,
    gap_bytes: usize,
    out_runs: &mut Vec<(usize, usize)>,
) {
    out_runs.clear();
    let max_bytes = len.min(65_536);
    if max_bytes == 0 {
        return;
    }
    let total_blocks = max_bytes.div_ceil(64);
    let word_count = total_blocks.div_ceil(64);
    for (word_idx, &raw) in dirty_blocks.iter().enumerate().take(word_count) {
        let mut w = raw;
        if word_idx + 1 == word_count {
            let rem = total_blocks - word_idx * 64;
            if rem < 64 {
                w &= (1u64 << rem) - 1;
            }
        }
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            let ones = (w >> tz).trailing_ones() as usize;
            let run_start = (word_idx * 64 + tz) << 6;
            let run_end = ((word_idx * 64 + tz + ones) << 6).min(max_bytes);
            match out_runs.last_mut() {
                Some(last) if run_start <= last.0.saturating_add(last.1).saturating_add(gap_bytes) => {
                    last.1 = run_end - last.0;
                }
                _ => {
                    out_runs.push((run_start, run_end - run_start));
                }
            }
            let next_bit = tz + ones;
            if next_bit >= 64 {
                break;
            }
            w &= !((1u64 << next_bit) - 1);
        }
    }
}

/// For the fault handler: where a fault at instruction `at` is to go on, if
/// it is [`copy`]'s.
pub(crate) fn failing_exit(at: usize) -> Option<usize> {
    let (from, to) = (victory_safe_copy_at as *const () as usize, victory_safe_copy_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(victory_safe_copy_failed as *const () as usize);
    }
    let (from, to) = (victory_safe_copy_avx2_at as *const () as usize, victory_safe_copy_avx2_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(victory_safe_copy_avx2_failed as *const () as usize);
    }
    let (from, to) = (victory_safe_put_at as *const () as usize, victory_safe_put_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(victory_safe_put_failed as *const () as usize);
    }
    let (from, to) = (victory_safe_changed_at as *const () as usize, victory_safe_changed_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(victory_safe_changed_failed as *const () as usize);
    }
    let (from, to) = (victory_safe_diff_at as *const () as usize, victory_safe_diff_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(victory_safe_diff_failed as *const () as usize);
    }
    let (from, to) = (victory_safe_diff_mask_at as *const () as usize, victory_safe_diff_mask_after as *const () as usize);
    if (from..to).contains(&at) {
        return Some(victory_safe_diff_mask_failed as *const () as usize);
    }
    let (from, to) = (victory_safe_merge_at as *const () as usize, victory_safe_merge_after as *const () as usize);
    (from..to).contains(&at).then_some(victory_safe_merge_failed as *const () as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };

    struct Pages(*mut u8, usize);

    impl Pages {
        fn new(len: usize) -> Pages {
            // SAFETY: plain allocation.
            let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            assert!(!at.is_null());
            Pages(at.cast(), len)
        }
        fn fill(&self) {
            for i in 0..self.1 {
                // SAFETY: inside the allocation.
                unsafe { self.0.add(i).write((i * 31 + 7) as u8) };
            }
        }
    }

    impl Drop for Pages {
        fn drop(&mut self) {
            // SAFETY: our allocation.
            unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn copies_every_length_and_alignment() {
        assert!(on());
        let (a, b) = (Pages::new(1 << 17), Pages::new(1 << 17));
        a.fill();
        let lens = [
            0usize, 1, 3, 4, 8, 31, 32, 33, 63, 64, 127, 128, 129, 159, 160, 161, 255, 1023, 1024, 1025, 4095, 4096, 4097, 60_000, 65_536,
        ];
        for len in lens {
            for (da, sa) in [(0usize, 0usize), (1, 0), (0, 3), (5, 2)] {
                // SAFETY: inside the two allocations.
                unsafe {
                    std::ptr::write_bytes(b.0, 0xEE, b.1);
                    assert!(copy(b.0.add(da), a.0.add(sa), len));
                    let (to, from) = (std::slice::from_raw_parts(b.0, b.1), std::slice::from_raw_parts(a.0, a.1));
                    assert_eq!(to[da..da + len], from[sa..sa + len]);
                    assert!(to[..da].iter().chain(&to[da + len..]).all(|&x| x == 0xEE));
                }
            }
        }
    }

    /// The records that differ get their bits and go over those last seen;
    /// a page that is not there fails, with the records before it done.
    #[test]
    fn changed_records_are_found_and_taken() {
        assert!(on());
        let pages = Pages::new(3 << 12);
        pages.fill();
        let records: usize = (3 << 12) / 32;
        // SAFETY: inside the allocation.
        let title = unsafe { std::slice::from_raw_parts(pages.0, pages.1) }.to_vec();
        let mut seen = title.clone();
        let mut differ = Vec::new();
        for n in [0usize, 1, 63, 64, 65, 200, 383] {
            seen[n * 32 + n % 32] ^= 0x11;
            differ.push(n);
        }
        let mut bits = vec![0u64; records.div_ceil(64)];
        // SAFETY: inside the allocation; `seen` and `bits` are ours.
        assert!(unsafe { changed(pages.0, seen.as_mut_ptr(), records, &mut bits) });
        let found: Vec<usize> = (0..records).filter(|n| bits[n / 64] >> (n % 64) & 1 != 0).collect();
        assert_eq!(found, differ);
        assert_eq!(seen, title);
        bits.fill(0);
        // SAFETY: as above.
        assert!(unsafe { changed(pages.0, seen.as_mut_ptr(), records, &mut bits) });
        assert!(bits.iter().all(|&b| b == 0));
        // The second page is not there: records 0 and 200 (on the third) differ.
        for n in [0usize, 200] {
            seen[n * 32] ^= 0x22;
        }
        // SAFETY: a page of our allocation.
        unsafe { VirtualFree(pages.0.add(4096).cast(), 4096, MEM_DECOMMIT) };
        let mut bits = vec![0u64; records.div_ceil(64)];
        // SAFETY: as above; the page that is not there fails the call.
        assert!(!unsafe { changed(pages.0, seen.as_mut_ptr(), records, &mut bits) });
        let found: Vec<usize> = (0..records).filter(|n| bits[n / 64] >> (n % 64) & 1 != 0).collect();
        assert_eq!(found, [0]);
        assert_eq!(seen[..32], title[..32]);
        assert_ne!(seen[200 * 32..201 * 32], title[200 * 32..201 * 32]);
    }

    /// The dwords that changed are stored, and no byte of any other, at
    /// every alignment and length; a page that is not there fails.
    #[test]
    fn only_changed_dwords_are_put() {
        assert!(on());
        let pages = Pages::new(3 << 12);
        for at in [0usize, 1, 2, 3, 4, 13, 4090] {
            for len in [0usize, 1, 3, 4, 5, 31, 32, 33, 64, 100, 1000, 4096] {
                let was: Vec<u8> = (0..len).map(|i| (i * 13 + 1) as u8).collect();
                for step in [1usize, 5, 17, 64, 10_000] {
                    let mut now = was.clone();
                    for i in (0..len).step_by(step) {
                        now[i] ^= 0x5A;
                    }
                    // Other threads changed everything meanwhile.
                    // SAFETY: inside the allocation.
                    unsafe {
                        std::ptr::write_bytes(pages.0, 0xC3, pages.1);
                        assert!(put_changed(pages.0.add(at), &was, &now));
                        let there = std::slice::from_raw_parts(pages.0, pages.1);
                        let base = pages.0.addr();
                        for (k, &byte) in there.iter().enumerate() {
                            let expect = if (at..at + len).contains(&k) {
                                let dword = (base + k) / 4;
                                let changed = (0..len).any(|i| now[i] != was[i] && (base + at + i) / 4 == dword);
                                if changed { now[k - at] } else { 0xC3 }
                            } else {
                                0xC3
                            };
                            if byte != expect {
                                panic!("at {at} len {len} step {step} byte {k}: {byte:#x}, not {expect:#x}");
                            }
                            if k > at + len + 64 {
                                break;
                            }
                        }
                    }
                }
            }
        }
        // SAFETY: pages of our allocation.
        unsafe {
            VirtualFree(pages.0.add(4096).cast(), 4096, MEM_DECOMMIT);
            let (was, now) = (vec![0u8; 8192], vec![1u8; 8192]);
            assert!(!put_changed(pages.0, &was, &now));
            // Nothing differs on the page that is not there: nothing fails.
            let mut now = was.clone();
            now[0] = 1;
            assert!(put_changed(pages.0, &was, &now));
        }
    }

    /// [`merge`] against what it is to do, byte by byte, for every kind of
    /// start, end and change: the bytes the card changed arrive in title
    /// memory and in what it held, no dword without one is stored.
    #[test]
    fn a_merge_puts_what_the_card_changed_and_nothing_else() {
        assert!(on());
        let pages = Pages::new(1 << 12);
        let mut seed = 1u32;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for round in 0..4000u32 {
            let at = random() as usize % 100;
            let len = random() as usize % 300;
            let (from, to) = (at, (at + len).min(400));
            let n = to - from;
            let base: Vec<u8> = (0..512).map(|_| random() as u8).collect();
            let was: Vec<u8> = base[from..to].to_vec();
            let mut held = was.clone();
            let mut now = was.clone();
            let mut title = base.clone();
            // The card's writes: dwords and single bytes; the title's: some
            // in the same dwords, some the same values.
            for _ in 0..random() % 12 {
                if n > 0 {
                    let i = random() as usize % n;
                    now[i] = random() as u8;
                }
                let i = random() as usize % 512;
                title[i] = if (from..to).contains(&i) && round % 3 == 0 { now[i - from] } else { random() as u8 };
            }
            if round % 7 == 0 {
                now.iter_mut().for_each(|b| *b = b.wrapping_add(1));
            }
            // SAFETY: inside the allocation and the vectors.
            let done = unsafe {
                std::ptr::copy_nonoverlapping(title.as_ptr(), pages.0, 512);
                merge(pages.0.add(from), now.as_ptr(), held.as_mut_ptr(), n, round % 2 == 0)
            };
            assert!(done.there);
            // SAFETY: inside the allocation.
            let there = unsafe { std::slice::from_raw_parts(pages.0, 512) };
            for i in 0..512 {
                let wrote = (from..to).contains(&i) && now[i - from] != was[i - from];
                let expect = if wrote { now[i - from] } else { title[i] };
                assert_eq!(there[i], expect, "round {round} byte {i} of {from}..{to}");
            }
            assert_eq!(held, now, "round {round}");
            assert_eq!(done.new == 0, was == now);
            // Found merged already.
            // SAFETY: as above.
            let again = unsafe { merge(pages.0.add(from), now.as_ptr(), held.as_mut_ptr(), n, false) };
            assert_eq!(again, Merged { new: 0, dwords: 0, there: true });
        }
    }

    /// Title memory that is not there: what the card wrote stays to be
    /// looked at again, or is taken, as asked; a page that only cannot be
    /// written counts the same.
    #[test]
    fn a_merge_into_missing_memory_fails() {
        assert!(on());
        let pages = Pages::new(1 << 13);
        let mut old = 0;
        for (missing, take) in [(true, false), (true, true), (false, false), (false, true)] {
            for (at, len) in [(0usize, 4096usize), (4, 64), (7, 1), (40, 100)] {
                let was = vec![1u8; len];
                let mut now = was.clone();
                now[len - 1] = 9;
                let mut held = was.clone();
                // SAFETY: our allocation.
                let done = unsafe {
                    if missing {
                        VirtualFree(pages.0.cast(), 4096, MEM_DECOMMIT);
                    } else {
                        VirtualProtect(pages.0.cast(), 4096, PAGE_READONLY, &mut old);
                    }
                    let done = merge(pages.0.add(at), now.as_ptr(), held.as_mut_ptr(), len, take);
                    VirtualAlloc(pages.0.cast(), 4096, MEM_COMMIT, PAGE_READWRITE);
                    VirtualProtect(pages.0.cast(), 4096, PAGE_READWRITE, &mut old);
                    done
                };
                assert!(!done.there);
                assert_eq!(held, if take { now.clone() } else { was.clone() }, "{missing} {take} {at} {len}");
                // Nothing to put: nothing fails.
                let mut held = now.clone();
                // SAFETY: as above; the addresses are no one's.
                let done = unsafe { merge(std::ptr::without_provenance_mut(0x1000 + at), now.as_ptr(), held.as_mut_ptr(), len, take) };
                assert!(done.there && done.new == 0);
            }
        }
    }

    /// [`merge`] beside threads that write other dwords of the same memory:
    /// none of their writes is lost or undone.
    #[test]
    fn merges_undo_no_write_of_other_threads() {
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
        assert!(on());
        let pages = Pages::new(1 << 12);
        let base = pages.0 as usize;
        // SAFETY: committed, aligned memory, only touched as atomics or by
        // the merge's stores of whole dwords.
        let dword = |i: usize| unsafe { &*((base + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writers: Vec<_> = (0..2usize)
                .map(|w| {
                    let stop = &stop;
                    s.spawn(move || {
                        let mut value = 1u32;
                        while !stop.load(Ordering::Relaxed) {
                            for i in (w..1024).step_by(4) {
                                // This thread's own dword: nobody else's value.
                                assert_eq!(dword(i).load(Ordering::Relaxed), value - 1, "dword {i}");
                                dword(i).store(value, Ordering::Relaxed);
                            }
                            value += 1;
                        }
                    })
                })
                .collect();
            // The card's dwords: every fourth, from the third on.
            let mut held = vec![0u8; 4096];
            for round in 1..3000u32 {
                let mut now = held.clone();
                for i in (2..1024).step_by(4) {
                    if i * 7 % 5 != round as usize % 5 {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round + i as u32).to_le_bytes());
                    }
                }
                // SAFETY: the allocation, whole.
                let done = unsafe { merge(base as *mut u8, now.as_ptr(), held.as_mut_ptr(), 4096, false) };
                assert!(done.there);
                for i in (2..1024).step_by(4) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().unwrap());
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect);
                }
                for i in (3..1024).step_by(4) {
                    assert_eq!(dword(i).load(Ordering::Relaxed), 0);
                }
            }
            stop.store(true, Ordering::Relaxed);
            for w in writers {
                w.join().expect("no write was undone");
            }
        });
    }

    #[test]
    fn differences_are_seen_wherever_they_are() {
        for len in [0usize, 1, 31, 32, 33, 127, 128, 129, 200] {
            let a = vec![7u8; len];
            // SAFETY: the vectors' bytes.
            assert!(!unsafe { differ(a.as_ptr(), a.clone().as_ptr(), len) });
            for at in 0..len {
                let mut b = a.clone();
                b[at] = 8;
                // SAFETY: as above.
                assert!(unsafe { differ(a.as_ptr(), b.as_ptr(), len) }, "{len} {at}");
            }
        }
    }

    /// What the copies cost (ignored: a measurement): 64 KiB pieces of
    /// scattered memory into a buffer the card reads, by the kernel and here.
    #[test]
    #[ignore]
    fn copy_costs() {
        use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        assert!(on());
        let Some(host) = crate::host::host() else { return };
        const N: usize = 128 << 20;
        let from = Pages::new(N);
        from.fill();
        let (_buffer, shared) = host.shared_buffer(N as u64).expect("a shared buffer");
        let plain = Pages::new(N);
        plain.fill();
        for (what, to) in [("a buffer the card reads", shared), ("plain memory", plain.0)] {
            for piece in [256usize, 4 << 10, 64 << 10] {
                let count = (N / piece).min(4096);
                // A different, scattered piece each time.
                let at = |i: usize| (i * 7919 % (N / piece)) * piece;
                let time = |f: &dyn Fn(usize) -> bool| {
                    let mut best = f64::MAX;
                    for _ in 0..5 {
                        let t = std::time::Instant::now();
                        for i in 0..count {
                            assert!(f(at(i)));
                        }
                        best = best.min(t.elapsed().as_secs_f64());
                    }
                    (best * 1e6 / count as f64, count as f64 * piece as f64 / best / 1e9)
                };
                // SAFETY: inside the buffers.
                let kernel = time(&|o| unsafe {
                    let mut done = 0;
                    ReadProcessMemory(GetCurrentProcess(), from.0.add(o).cast(), to.add(o).cast(), piece, &mut done) != 0
                });
                // SAFETY: as above.
                let here = time(&|o| unsafe { copy(to.add(o), from.0.add(o), piece) });
                // SAFETY: as above.
                let std_copy = time(&|o| unsafe {
                    std::ptr::copy_nonoverlapping(from.0.add(o), to.add(o), piece);
                    true
                });
                println!(
                    "{piece:>6} bytes into {what}: kernel {:.2} us ({:.1} GB/s), rep movsb {:.2} us ({:.1} GB/s), memcpy {:.2} us ({:.1} GB/s)",
                    kernel.0, kernel.1, here.0, here.1, std_copy.0, std_copy.1
                );
            }
        }
    }

    /// Missing, forbidden and read-only pages: the copy fails, at any byte,
    /// and the process goes on.
    #[test]
    fn faults_are_failures() {
        assert!(on());
        let (a, b) = (Pages::new(3 << 12), Pages::new(3 << 12));
        a.fill();
        let mut old = 0;
        // SAFETY: pages of our allocations.
        unsafe {
            assert!(copy(b.0, a.0, b.1));
            VirtualProtect(a.0.add(4096).cast(), 4096, PAGE_NOACCESS, &mut old);
            assert!(!copy(b.0, a.0, b.1));
            assert!(copy(b.0, a.0, 4096));
            assert!(!copy(b.0, a.0.add(8191), 1));
            assert!(copy(b.0, a.0.add(8192), 4096));
            VirtualProtect(a.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);
            VirtualFree(a.0.add(8192).cast(), 4096, MEM_DECOMMIT);
            assert!(!copy(b.0, a.0, b.1));
            VirtualProtect(b.0.add(4096).cast(), 4096, PAGE_READONLY, &mut old);
            assert!(!copy(b.0, a.0, 8192));
            assert!(!copy(std::ptr::without_provenance_mut(0x10), a.0, 4));
            assert!(!copy(b.0, std::ptr::without_provenance(usize::MAX - 7), 4));
            VirtualProtect(b.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);
            // The same on the AVX2 path (32B and 128B unrolled loops, no upper ceiling):
            // a source that ends inside its block, crosses into a missing page mid-128B
            // loop or tail, and a destination read-only likewise.
            VirtualProtect(a.0.add(4096).cast(), 4096, PAGE_NOACCESS, &mut old);
            assert!(copy(b.0, a.0.add(4096 - 64), 64));
            assert!(!copy(b.0, a.0.add(4096 - 16), 64));
            assert!(!copy(b.0, a.0.add(4096 - 32), 33));
            assert!(!copy(b.0, a.0.add(4096 - 1000), 1025 - 1));
            assert!(copy(b.0, a.0.add(4096 - 1024), 1024));
            assert!(!copy(b.0, a.0, 4097));
            VirtualProtect(a.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);
            VirtualProtect(b.0.add(4096).cast(), 4096, PAGE_READONLY, &mut old);
            assert!(copy(b.0.add(4096 - 64), a.0, 64));
            assert!(!copy(b.0.add(4096 - 16), a.0, 64));
            assert!(!copy(b.0.add(4096 - 32), a.0, 33));
            assert!(!copy(b.0.add(4096 - 500), a.0, 1000));
            assert!(!copy(b.0, a.0, 4097));
            VirtualProtect(b.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);
            assert!(copy(b.0, a.0, 100));
        }
        // Many faults, on several threads at once.
        let at = a.0 as usize;
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(move || {
                    let mut to = [0u8; 64];
                    for _ in 0..500 {
                        // SAFETY: a decommitted page and our own buffer.
                        assert!(!unsafe { copy(to.as_mut_ptr(), (at + 8192) as *const u8, 64) });
                    }
                });
            }
        });
    }

    #[test]
    fn diff_against_finds_exact_diff_and_handles_faults() {
        assert!(on());
        let guest = Pages::new(1 << 16);
        guest.fill();
        // SAFETY: inside `guest`.
        let src_bytes = unsafe { std::slice::from_raw_parts(guest.0, guest.1) }.to_vec();
        let mut now_out = vec![0xEEu8; guest.1];

        // 1. Unchanged 64 KiB page -> Some(None) with 0 writes to `now_out`.
        assert_eq!(unsafe { diff_against(guest.0, &src_bytes, &mut now_out) }, Some(None));
        assert!(now_out.iter().all(|&b| b == 0xEE));

        // 2. Changed at offset 0, mid-page, and end-of-page.
        for &diff_pos in &[0usize, 1, 31, 32, 63, 64, 4095, 4096, 32_777, 65_471, 65_472, 65_535] {
            let mut was = src_bytes.clone();
            was[diff_pos] ^= 0x5A;
            now_out.fill(0xEE);
            let res = unsafe { diff_against(guest.0, &was, &mut now_out) };
            let Some(Some(first_off)) = res else {
                panic!("expected Some(Some(_)) at diff_pos={diff_pos}, got {res:?}");
            };
            assert!(first_off <= diff_pos, "first_off={first_off} > diff_pos={diff_pos}");
            assert_eq!(first_off, (diff_pos / 64) * 64);
            assert_eq!(was[..first_off], src_bytes[..first_off]);
            assert_eq!(now_out[first_off..], src_bytes[first_off..]);
            assert!(now_out[..first_off].iter().all(|&b| b == 0xEE));
        }

        // 3. Non-multiple-of-64 lengths including tail diffs.
        for &len in &[0usize, 1, 7, 31, 32, 63, 64, 65, 100, 4097] {
            let was = src_bytes[..len].to_vec();
            let mut out = vec![0xCCu8; len];
            assert_eq!(unsafe { diff_against(guest.0, &was, &mut out) }, Some(None));
            assert!(out.iter().all(|&b| b == 0xCC));
            if len > 0 {
                let mut was2 = was.clone();
                let pos = len - 1;
                was2[pos] ^= 0x33;
                out.fill(0xCC);
                let res = unsafe { diff_against(guest.0, &was2, &mut out) };
                let Some(Some(first_off)) = res else {
                    panic!("expected diff for len={len} pos={pos}, got {res:?}");
                };
                assert!(first_off <= pos);
                assert_eq!(was2[..first_off], src_bytes[..first_off]);
                assert_eq!(out[first_off..], src_bytes[first_off..len]);
                assert!(out[..first_off].iter().all(|&b| b == 0xCC));
            }
        }

        // 4. Length mismatch -> None.
        let mut short_out = vec![0u8; 64];
        assert_eq!(unsafe { diff_against(guest.0, &src_bytes, &mut short_out) }, None);

        // 5. Faults on PAGE_NOACCESS / decommitted page (both compare loop and copy loop) -> None.
        let mut old = 0u32;
        unsafe { VirtualProtect(guest.0.add(8192).cast(), 4096, PAGE_NOACCESS, &mut old) };
        assert_eq!(unsafe { diff_against(guest.0, &src_bytes, &mut now_out) }, None);
        let mut was_early_diff = src_bytes.clone();
        was_early_diff[0] ^= 0xFF;
        assert_eq!(unsafe { diff_against(guest.0, &was_early_diff, &mut now_out) }, None);
        unsafe { VirtualProtect(guest.0.add(8192).cast(), 4096, PAGE_READWRITE, &mut old) };
    }

    #[test]
    fn diff_against_no_soft_matches_diff_against_and_handles_faults() {
        assert!(on());
        let guest = Pages::new(1 << 16);
        guest.fill();
        // SAFETY: inside `guest`.
        let src_bytes = unsafe { std::slice::from_raw_parts(guest.0, guest.1) }.to_vec();
        let mut now_out = vec![0xEEu8; guest.1];

        assert_eq!(unsafe { diff_against_no_soft(guest.0, &src_bytes, &mut now_out) }, Some(None));
        assert!(now_out.iter().all(|&b| b == 0xEE));

        let mut was = src_bytes.clone();
        was[4097] ^= 0x77;
        let res = unsafe { diff_against_no_soft(guest.0, &was, &mut now_out) };
        assert_eq!(res, Some(Some(4096)));
        assert!(now_out[..4096].iter().all(|&b| b == 0xEE));
        assert_eq!(now_out[4096..], src_bytes[4096..]);

        let mut old = 0u32;
        unsafe { VirtualProtect(guest.0.add(16_384).cast(), 4096, PAGE_NOACCESS, &mut old) };
        assert_eq!(unsafe { diff_against_no_soft(guest.0, &src_bytes, &mut now_out) }, None);
        unsafe { VirtualProtect(guest.0.add(16_384).cast(), 4096, PAGE_READWRITE, &mut old) };
    }

    #[test]
    fn diff_against_mask_no_soft_single_pass_exact_blocks_and_faults() {
        assert!(on());
        let guest = Pages::new(1 << 16);
        guest.fill();
        // SAFETY: inside `guest`.
        let src_bytes = unsafe { std::slice::from_raw_parts(guest.0, guest.1) }.to_vec();
        let mut now_out = vec![0xEEu8; guest.1];
        let mut mask = [u64::MAX; 16];

        // 1. Identical 64 KiB page -> Some(false), zeroes dirty_blocks, 0 writes to `now_out`.
        assert_eq!(
            unsafe { diff_against_mask_no_soft(guest.0, &src_bytes, &mut now_out, &mut mask) },
            Some(false)
        );
        assert_eq!(mask, [0u64; 16]);
        assert!(now_out.iter().all(|&b| b == 0xEE));

        // 2. Single-byte diffs at start, mid-block, word boundaries, middle, and end of 64 KiB.
        for &pos in &[0usize, 1, 31, 32, 63, 64, 4031, 4032, 4095, 4096, 32_777, 65_471, 65_472, 65_535] {
            let mut was = src_bytes.clone();
            was[pos] ^= 0x5A;
            now_out.fill(0xEE);
            mask = [0xDEAD_BEEF; 16];
            assert_eq!(
                unsafe { diff_against_mask_no_soft(guest.0, &was, &mut now_out, &mut mask) },
                Some(true),
                "pos={pos}"
            );
            let blk = pos >> 6;
            let mut expected_mask = [0u64; 16];
            expected_mask[blk >> 6] = 1u64 << (blk & 63);
            assert_eq!(mask, expected_mask, "pos={pos}");
            let blk_off = blk << 6;
            assert!(now_out[..blk_off].iter().all(|&b| b == 0xEE), "pre-block touched at pos={pos}");
            assert_eq!(&now_out[blk_off..blk_off + 64], &src_bytes[blk_off..blk_off + 64], "block mismatch at pos={pos}");
            assert!(now_out[blk_off + 64..].iter().all(|&b| b == 0xEE), "post-block touched at pos={pos}");
        }

        // 3. Scattered diffs across multiple u64 mask words.
        let scattered_blocks = [0usize, 1, 3, 63, 64, 65, 255, 511, 512, 1022, 1023];
        let mut was = src_bytes.clone();
        let mut expected_mask = [0u64; 16];
        for &blk in &scattered_blocks {
            was[(blk << 6) + (blk % 64)] ^= 0xA5;
            expected_mask[blk >> 6] |= 1u64 << (blk & 63);
        }
        now_out.fill(0xEE);
        assert_eq!(
            unsafe { diff_against_mask_no_soft(guest.0, &was, &mut now_out, &mut mask) },
            Some(true)
        );
        assert_eq!(mask, expected_mask);
        for blk in 0..1024usize {
            let lo = blk << 6;
            let hi = lo + 64;
            if scattered_blocks.contains(&blk) {
                assert_eq!(&now_out[lo..hi], &src_bytes[lo..hi], "dirty block {blk}");
            } else {
                assert!(now_out[lo..hi].iter().all(|&b| b == 0xEE), "clean block {blk} was written");
            }
        }
        let mut runs = Vec::new();
        runs_from_64b_mask(&mask, src_bytes.len(), 0, &mut runs);
        assert_eq!(
            runs,
            vec![
                (0, 128),          // blocks 0..2
                (192, 64),         // block 3
                (63 * 64, 192),    // blocks 63..66 across word 0->1 boundary
                (255 * 64, 64),    // block 255
                (511 * 64, 128),   // blocks 511..513 across word 7->8 boundary
                (1022 * 64, 128),  // blocks 1022..1024
            ]
        );
        for &(off, len) in &runs {
            assert_eq!(&now_out[off..off + len], &src_bytes[off..off + len]);
        }

        // 4. Full 64 KiB diff (all 1024 blocks).
        let was_inv: Vec<u8> = src_bytes.iter().map(|&b| !b).collect();
        now_out.fill(0xEE);
        assert_eq!(
            unsafe { diff_against_mask_no_soft(guest.0, &was_inv, &mut now_out, &mut mask) },
            Some(true)
        );
        assert_eq!(mask, [u64::MAX; 16]);
        assert_eq!(now_out, src_bytes);
        runs_from_64b_mask(&mask, src_bytes.len(), 0, &mut runs);
        assert_eq!(runs, vec![(0, 65_536)]);

        // 5. Smaller valid 64B-multiple lengths (including 0).
        for &len in &[0usize, 64, 128, 4096, 8192] {
            let mut small_was = src_bytes[..len].to_vec();
            let mut small_out = vec![0xCCu8; len];
            mask = [u64::MAX; 16];
            assert_eq!(
                unsafe { diff_against_mask_no_soft(guest.0, &small_was, &mut small_out, &mut mask) },
                Some(false),
                "len={len}"
            );
            assert_eq!(mask, [0u64; 16]);
            assert!(small_out.iter().all(|&b| b == 0xCC));
            if len >= 64 {
                small_was[len - 1] ^= 0x11;
                assert_eq!(
                    unsafe { diff_against_mask_no_soft(guest.0, &small_was, &mut small_out, &mut mask) },
                    Some(true),
                    "len={len}"
                );
                let blk = (len - 1) >> 6;
                let mut exp = [0u64; 16];
                exp[blk >> 6] = 1u64 << (blk & 63);
                assert_eq!(mask, exp);
                assert_eq!(&small_out[len - 64..len], &src_bytes[len - 64..len]);
            }
        }

        // 6. Reject non-64B-multiple, > 65536, and mismatched lengths cleanly with None.
        for &bad_len in &[1usize, 31, 32, 63, 65, 100, 4097] {
            let w = vec![0u8; bad_len];
            let mut o = vec![0u8; bad_len];
            assert_eq!(
                unsafe { diff_against_mask_no_soft(guest.0, &w, &mut o, &mut mask) },
                None,
                "non-64B len={bad_len} must return None"
            );
        }
        let too_big_w = vec![0u8; 65_536 + 64];
        let mut too_big_o = vec![0u8; 65_536 + 64];
        assert_eq!(
            unsafe { diff_against_mask_no_soft(guest.0, &too_big_w, &mut too_big_o, &mut mask) },
            None
        );
        let mut mismatch_o = vec![0u8; 64];
        assert_eq!(
            unsafe { diff_against_mask_no_soft(guest.0, &src_bytes, &mut mismatch_o, &mut mask) },
            None
        );

        // 7. VEH fault handling on PAGE_NOACCESS (both clean prefix and dirty prefix).
        let mut old = 0u32;
        unsafe { VirtualProtect(guest.0.add(8192).cast(), 4096, PAGE_NOACCESS, &mut old) };
        assert_eq!(
            unsafe { diff_against_mask_no_soft(guest.0, &src_bytes, &mut now_out, &mut mask) },
            None
        );
        let mut was_early = src_bytes.clone();
        was_early[0] ^= 0xFF;
        assert_eq!(
            unsafe { diff_against_mask_no_soft(guest.0, &was_early, &mut now_out, &mut mask) },
            None
        );
        unsafe { VirtualProtect(guest.0.add(8192).cast(), 4096, PAGE_READWRITE, &mut old) };
    }

    #[test]
    fn runs_from_64b_mask_coalescing_and_clamping() {
        let mut runs = vec![(999, 123)];

        // Empty mask clears stale output.
        runs_from_64b_mask(&[0u64; 16], 65_536, 0, &mut runs);
        assert!(runs.is_empty());

        // Zero length returns empty even if mask has bits set.
        runs_from_64b_mask(&[u64::MAX; 16], 0, 64, &mut runs);
        assert!(runs.is_empty());

        // Blocks 0, 2 (64B gap), 5 (128B gap): test gap_bytes = 0, 64, 128, usize::MAX.
        let mut mask = [0u64; 16];
        mask[0] = (1u64 << 0) | (1u64 << 2) | (1u64 << 5);
        runs_from_64b_mask(&mask, 65_536, 0, &mut runs);
        assert_eq!(runs, vec![(0, 64), (128, 64), (320, 64)]);

        runs_from_64b_mask(&mask, 65_536, 64, &mut runs);
        assert_eq!(runs, vec![(0, 192), (320, 64)]);

        runs_from_64b_mask(&mask, 65_536, 128, &mut runs);
        assert_eq!(runs, vec![(0, 384)]);

        runs_from_64b_mask(&mask, 65_536, usize::MAX, &mut runs);
        assert_eq!(runs, vec![(0, 384)]);

        // Word-boundary adjacency (bit 63 of word 0 + bit 0 of word 1) merges at gap=0.
        let mut boundary = [0u64; 16];
        boundary[0] = 1u64 << 63;
        boundary[1] = 1u64 << 0;
        runs_from_64b_mask(&boundary, 65_536, 0, &mut runs);
        assert_eq!(runs, vec![(63 * 64, 128)]);

        // Non-64B-multiple len clamps end and ignores higher bits.
        let mut clamp = [0u64; 16];
        clamp[0] = 0b1111; // blocks 0, 1, 2, 3
        runs_from_64b_mask(&clamp, 100, 0, &mut runs);
        assert_eq!(runs, vec![(0, 100)]);

        clamp[0] = 0b1110; // blocks 1, 2, 3 (only block 1 overlaps len=100 -> 64..100)
        runs_from_64b_mask(&clamp, 100, 0, &mut runs);
        assert_eq!(runs, vec![(64, 36)]);

        // Full 64 KiB mask coalesces to 1 run.
        runs_from_64b_mask(&[u64::MAX; 16], 65_536, 0, &mut runs);
        assert_eq!(runs, vec![(0, 65_536)]);
    }

    #[test]
    fn copy_title_no_soft_copies_exact_bytes_and_handles_faults() {
        assert!(on());
        let (src, dst) = (Pages::new(1 << 17), Pages::new(1 << 17));
        src.fill();
        let lens = [
            0usize, 1, 3, 7, 31, 32, 33, 63, 64, 127, 128, 129, 255, 4095, 4096, 4097, 65_536,
        ];
        for len in lens {
            for (da, sa) in [(0usize, 0usize), (1, 0), (0, 3), (5, 2)] {
                // SAFETY: inside `src` and `dst`.
                unsafe {
                    std::ptr::write_bytes(dst.0, 0xEE, dst.1);
                    assert!(
                        copy_title_no_soft(dst.0.add(da), src.0.add(sa), len),
                        "len={len} da={da} sa={sa}"
                    );
                    let to = std::slice::from_raw_parts(dst.0, dst.1);
                    let from = std::slice::from_raw_parts(src.0, src.1);
                    assert_eq!(to[da..da + len], from[sa..sa + len], "len={len} da={da} sa={sa}");
                    assert!(
                        to[..da].iter().chain(&to[da + len..]).all(|&x| x == 0xEE),
                        "sentinel clobbered for len={len} da={da} sa={sa}"
                    );
                }
            }
        }

        // VEH fault handling: PAGE_NOACCESS source, MEM_DECOMMIT source, PAGE_READONLY dst,
        // and unmapped address all fail cleanly with `false` on both scalar and AVX2 paths.
        let mut old = 0u32;
        // SAFETY: pages of our allocations.
        unsafe {
            VirtualProtect(src.0.add(4096).cast(), 4096, PAGE_NOACCESS, &mut old);
            assert!(copy_title_no_soft(dst.0, src.0.add(4096 - 128), 128));
            assert!(!copy_title_no_soft(dst.0, src.0.add(4096 - 16), 64));
            assert!(!copy_title_no_soft(dst.0, src.0, 4097));
            assert!(!copy_title_no_soft(dst.0, src.0.add(4096), 16));
            VirtualProtect(src.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);

            VirtualFree(src.0.add(8192).cast(), 4096, MEM_DECOMMIT);
            assert!(!copy_title_no_soft(dst.0, src.0.add(8192), 64));
            assert!(!copy_title_no_soft(dst.0, src.0, 12_288));

            VirtualProtect(dst.0.add(4096).cast(), 4096, PAGE_READONLY, &mut old);
            assert!(!copy_title_no_soft(dst.0.add(4096 - 16), src.0, 64));
            assert!(!copy_title_no_soft(dst.0, src.0, 8192));
            VirtualProtect(dst.0.add(4096).cast(), 4096, PAGE_READWRITE, &mut old);

            assert!(!copy_title_no_soft(dst.0, std::ptr::without_provenance(0x10), 64));
            assert!(copy_title_no_soft(dst.0, src.0, 4096));
        }
    }
}
