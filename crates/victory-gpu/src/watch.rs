//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! The title shows one physical page at several addresses, and writes it
//! through one while the card reads it at another. So a block is clean, and
//! known by its bit, only while every view of its page is read-only
//! ([`cover`]): a write through any of them faults, opens them all and takes
//! clean and bit from all of them ([`open`]). A view mapped anew of a page
//! that is guarded elsewhere has the others looked at again
//! ([`views_mapped`]). What we write ourselves is told at one address and
//! counts at all ([`writing`], [`landed_beside`], [`wrote`]). Not so for a
//! page shown in more than [`MANY_VIEWS`] places (what the title shows where
//! it has nothing). `VICTORY_VIEW_GUARD=0`: each address for itself, as
//! before.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Bound, RangeBounds};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, RwLock};

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// The parts of a page.
const PARTS: usize = PAGE / KERNEL_PAGE;
/// All of them.
const WHOLE: u16 = u16::MAX;

/// Whether the parts of a page that the kernel names are kept, and a refresh
/// copies those (`VICTORY_PAGE_PARTS=0`: the 64 KiB page, as before).
///
/// The kernel says which 4 KiB pages were written, and a copy took the 64 KiB
/// around each: 29 MB a frame written so were most of 114 MB copied, and as
/// much sent up and hashed again on the card (session play-1125-0203, run
/// cpu-2). What is checked is as before, a page.
fn parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_PARTS").is_none_or(|v| v != "0"))
}

impl Journal {
    /// Page `page` was found written by asking `now`: the parts in `parts`
    /// (a bit each). The asking that found it written before (0: none).
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        let before = self.written.note(page, now);
        if self.sync_epochs {
            WRITTEN_EPOCHS.set(page, now);
        }
        if parts == WHOLE || !parts_on() {
            self.parts.remove(&page);
            return before;
        }
        let all = self.parts.entry(page).or_insert([before; PARTS]);
        for (k, at) in all.iter_mut().enumerate() {
            if parts >> k & 1 != 0 {
                *at = now;
            }
        }
        before
    }

    /// The parts of `page` written by an asking after `taken`.
    fn parts_since(&self, page: usize, taken: u64) -> u16 {
        match self.parts.get(&page) {
            Some(all) => all.iter().enumerate().filter(|(_, at)| **at > taken).fold(0, |m, (k, _)| m | 1 << k),
            None => WHOLE,
        }
    }
}

/// Of the pages of a copy that were written after it took them (page number,
/// the asking it took the page at): the parts to take again, a bit for each
/// 4 KiB, in the same order.
pub(crate) fn parts_written(pages: &[(usize, u64)]) -> Vec<u16> {
    // (Most refreshes take pages they never took before: none to look at, and
    // no lock for the look.)
    if pages.is_empty() {
        return Vec::new();
    }
    let j = journal();
    pages.iter().map(|&(page, taken)| j.parts_since(page, taken)).collect()
}

/// Numbers the askings; 0 is "never". Counted up with the journal held
/// (shared will do: what notes an answer holds it alone).
static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn next_asking() -> u64 {
    ASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// Page ranges `(first, last)` of memory of ours that only its owner writes,
/// and whose owner tells every write ([`owner_wrote`]): the kernel is not
/// asked about them, the journal alone answers.
///
/// The arenas of title memory by address (`crate::memory`) are such memory:
/// 64 MiB each, 18-21 of them with the title's ray tracing on, and every
/// list that reaches them refreshes all of them whole. Asked of the kernel
/// that was 5-9 GB of page tables walked a frame, 6.5-11 ms of the
/// submitting thread (i7-13700K, the office and the boat of the opening;
/// the time follows the megabytes, not the number of askings), to find the
/// few pages `crate::memory` itself had just written.
static OWNED: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());

/// Whether memory of ours is taken out of the kernel's askings when its
/// owner tells its writes (`VICTORY_MEMORY_OWNED=0`: asked of the kernel, as
/// before).
///
/// Not called outside the tests yet: our `crate::memory` writes its arenas
/// on paths (arenas made ahead, landings, sizes) that do not all tell
/// [`owner_wrote`], and an owned range written untold would never refresh.
#[cfg(test)]
fn owned_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MEMORY_OWNED").is_none_or(|v| v != "0"))
}

/// `[start, start + len)` (whole pages) is written by its owner alone from
/// here on, and every write of it is told with [`owner_wrote`], after the
/// bytes are in. Whether it was taken: if not, the kernel goes on answering.
#[cfg(test)]
pub(crate) fn own(start: usize, len: usize) -> bool {
    if !owned_on() || len == 0 || !start.is_multiple_of(PAGE) || !len.is_multiple_of(PAGE) {
        return false;
    }
    let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
    owned.push((start / PAGE, (start + len) / PAGE));
    true
}

/// [`own`] undone: the memory is given back.
#[cfg(test)]
pub(crate) fn disown(start: usize) {
    let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
    owned.retain(|r| r.0 != start / PAGE);
}

/// Whether the pages `[first, last)` lie in one range that is [`own`]ed.
fn owned(first: usize, last: usize) -> bool {
    let owned = OWNED.read().unwrap_or_else(|e| e.into_inner());
    owned.iter().any(|&(a, b)| a <= first && last <= b)
}

/// The owner of memory wrote `[at, at + len)` of it: noted as a write found
/// by an asking of its own, so the refreshes that follow copy it. For memory
/// that is not [`own`]ed this is [`wrote`].
///
/// Called after the bytes are in. A copy that began before them took its
/// asking's number before this one was counted, so it finds the pages
/// written since and takes them again; one that began after has the bytes.
pub(crate) fn owner_wrote(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let (first, last) = (at / PAGE, (at + len).div_ceil(PAGE));
    if !owned(first, last) {
        return wrote(at, len);
    }
    let mut j = journal_mut();
    let now = next_asking();
    // As in `wrote`: what is copied from now on is copied after this write.
    if j.kept {
        j.ahead_asked = now;
    }
    for page in first..last {
        let (from, to) = (at.max(page * PAGE) - page * PAGE, (at + len).min((page + 1) * PAGE) - page * PAGE);
        let (a, b) = (from / KERNEL_PAGE, to.div_ceil(KERNEL_PAGE));
        let parts = if b - a >= PARTS { WHOLE } else { (((1u32 << (b - a)) - 1) << a) as u16 };
        j.note(page, parts, now);
    }
}

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
    /// Highest journal write timestamp already observed across `[start, end)`
    /// by a full `take(start, end)` (`u64::MAX` until the first full take).
    last_full_w: std::sync::atomic::AtomicU64,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
        last_full_w: std::sync::atomic::AtomicU64::new(u64::MAX),
    })
}

/// The askings that last found each page written: page number → the asking
/// (0: never, as far as we know), in fixed pieces of [`Written::PAGES`] pages
/// made when first needed.
///
/// This was a `BTreeMap` of every page ever written, which nothing prunes: it
/// holds some 100,000 of them by the end of an hour, so every question about
/// a range walked four to six nodes, a cache miss each. A piece is one array
/// read, and the pages of a copy are in one piece.
struct Written {
    max_w: u64,
    pieces: std::collections::HashMap<usize, (u64, Box<[u64]>), std::hash::BuildHasherDefault<PageHash>>,
}

static WRITTEN_MAX_W: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Shift in 64 KiB pages per lock-free written-generation bucket (`1 << 4 = 16` pages = 1 MiB).
const WRITTEN_BUCKET_SHIFT: usize = 4;
/// Number of hashed 1 MiB buckets (`4096 × 8 B = 32 KiB`, fits in L1 cache).
const WRITTEN_BUCKETS: usize = 1 << 12;
/// Monotonic maximum asking recorded in [`Written`] per hashed 1 MiB address bucket.
/// Written only under `JOURNAL` mutex (no atomic RMW needed); read lock-free with `Acquire`.
static WRITTEN_BUCKET_MAX: [AtomicU64; WRITTEN_BUCKETS] =
    [const { AtomicU64::new(0) }; WRITTEN_BUCKETS];

#[inline]
fn written_buckets_clean_since(first_page: usize, last_page: usize, since: u64) -> bool {
    if since == 0 || first_page >= last_page {
        return false;
    }
    let first_b = first_page >> WRITTEN_BUCKET_SHIFT;
    let last_b = (last_page - 1) >> WRITTEN_BUCKET_SHIFT;
    if last_b - first_b >= 64 {
        return since >= WRITTEN_MAX_W.load(Ordering::Acquire);
    }
    for b in first_b..=last_b {
        if WRITTEN_BUCKET_MAX[b & (WRITTEN_BUCKETS - 1)].load(Ordering::Acquire) > since {
            return false;
        }
    }
    true
}

impl Written {
    /// The pages of a piece: 32 MiB of title memory, a 4 KiB array.
    const PAGES: usize = 512;

    const fn new() -> Written {
        Written {
            max_w: 0,
            pieces: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
        }
    }

    /// The asking that last found `page` written (0: none known).
    #[cfg(test)]
    fn get(&self, page: usize) -> u64 {
        self.pieces.get(&(page / Self::PAGES)).map_or(0, |piece| piece.1[page % Self::PAGES])
    }

    /// `page` was found written by asking `now`: the asking that found it
    /// written before (0: none).
    fn note(&mut self, page: usize, now: u64) -> u64 {
        let (piece, at) = (page / Self::PAGES, page % Self::PAGES);
        let entry = self
            .pieces
            .entry(piece)
            .or_insert_with(|| (0, vec![0u64; Self::PAGES].into_boxed_slice()));
        self.max_w = self.max_w.max(now);
        let b = (page >> WRITTEN_BUCKET_SHIFT) & (WRITTEN_BUCKETS - 1);
        if now > WRITTEN_BUCKET_MAX[b].load(Ordering::Relaxed) {
            WRITTEN_BUCKET_MAX[b].store(now, Ordering::Release);
        }
        WRITTEN_MAX_W.fetch_max(now, std::sync::atomic::Ordering::Release);
        entry.0 = entry.0.max(now);
        std::mem::replace(&mut entry.1[at], now)
    }

    /// The pages of `[first, last)` written at some time, in page order, into
    /// `out` (cleared first): as `range(first..last)` of the map this was. A
    /// piece is looked up once, whatever the range's length.
    fn range_into(&self, first: usize, last: usize, out: &mut Vec<(usize, u64)>) {
        out.clear();
        if first >= last {
            return;
        }
        for piece in first / Self::PAGES..=(last - 1) / Self::PAGES {
            let Some((_, words)) = self.pieces.get(&piece) else {
                continue;
            };
            let base = piece * Self::PAGES;
            let lo = first.max(base) - base;
            let hi = last.min(base + Self::PAGES) - base;
            for (at, &write) in words[lo..hi].iter().enumerate() {
                if write != 0 {
                    out.push((base + lo + at, write));
                }
            }
        }
    }

    /// The page numbers of `[first, last)` written after `since`, in page order,
    /// skipping entire 32 MiB pieces whose maximum write asking is `<= since`.
    fn range_since_into(&self, first: usize, last: usize, since: u64, out: &mut Vec<usize>) {
        out.clear();
        if first >= last || since == u64::MAX {
            return;
        }
        if since > 0 && self.max_w <= since {
            return;
        }
        for piece in first / Self::PAGES..=(last - 1) / Self::PAGES {
            let Some((max_w, words)) = self.pieces.get(&piece) else {
                continue;
            };
            if since > 0 && *max_w <= since {
                continue;
            }
            let base = piece * Self::PAGES;
            let lo = first.max(base) - base;
            let hi = last.min(base + Self::PAGES) - base;
            for (at, &write) in words[lo..hi].iter().enumerate() {
                if write > since {
                    out.push(base + lo + at);
                }
            }
        }
    }

    /// Whether any page in `[first, last)` has a journal write timestamp `> since`.
    fn any_since(&self, first: usize, last: usize, since: u64) -> bool {
        if first >= last || since == u64::MAX {
            return false;
        }
        if self.max_w <= since {
            return false;
        }
        for piece in first / Self::PAGES..=(last - 1) / Self::PAGES {
            let Some((max_w, words)) = self.pieces.get(&piece) else {
                continue;
            };
            if *max_w <= since {
                continue;
            }
            let base = piece * Self::PAGES;
            let lo = first.max(base) - base;
            let hi = last.min(base + Self::PAGES) - base;
            if words[lo..hi].iter().any(|&w| w > since) {
                return true;
            }
        }
        false
    }
}

struct Journal {
    /// Page number → the asking that last found it written.
    written: Written,
    /// The same for each of a page's sixteen parts ([`KERNEL_PAGE`]), where
    /// the parts are known ([`parts_on`]); a page that is not here was
    /// written whole, as far as anyone knows.
    parts: std::collections::HashMap<usize, [u64; PARTS], std::hash::BuildHasherDefault<PageHash>>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ///
    /// Always in order of start, with ranges that touch or overlap made
    /// one ([`ahead_normalize`], [`ahead_add`]): no two of them share a
    /// page or lie end to start, so the one range that can hold a query is
    /// found by halving ([`ahead_holds`]) and nothing walks the list.
    /// Whoever writes this field keeps it so; an empty list is in order.
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
    /// Mirror writes into lock-free [`WRITTEN_EPOCHS`] (true for global `JOURNAL`, false for isolated unit tests).
    sync_epochs: bool,
}

/// Lock-free mirror of [`Journal::kept`] so callers can skip redundant `ask_ahead`/`ask_ahead_done` locks.
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// 3-level lock-free page-write epoch table mirroring [`Journal::written`] for 128 TiB of 64 KiB pages.
/// Level 0: 32,768 × 4 GiB; Level 1: 64 × 64 MiB; Level 2: 1,024 × 64 KiB.
struct PageEpochs([std::sync::atomic::AtomicPtr<EpochMid>; PageEpochs::L0_LEN]);

type EpochLeaf = [std::sync::atomic::AtomicU64; PageEpochs::L2_LEN];
type EpochMid = [std::sync::atomic::AtomicPtr<EpochLeaf>; PageEpochs::L1_LEN];

impl PageEpochs {
    const L0_LEN: usize = 1 << 15;
    const L1_LEN: usize = 1 << 6;
    const L2_LEN: usize = 1 << 10;
    const L1_SHIFT: usize = 10;
    const L0_SHIFT: usize = 16;
    const MAX_PAGES: usize = Self::L0_LEN * Self::L1_LEN * Self::L2_LEN;

    const fn new() -> Self {
        Self([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Self::L0_LEN])
    }

    fn set(&self, page: usize, now: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
        let l0 = page >> Self::L0_SHIFT;
        let Some(slot0) = self.0.get(l0) else {
            return;
        };
        let mut mid_ptr = slot0.load(Acquire);
        if mid_ptr.is_null() {
            let fresh = Box::into_raw(Box::new([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Self::L1_LEN]));
            match slot0.compare_exchange(std::ptr::null_mut(), fresh, AcqRel, Acquire) {
                Ok(_) => mid_ptr = fresh,
                Err(existing) => {
                    // SAFETY: allocated just above, lost race and not shared.
                    drop(unsafe { Box::from_raw(fresh) });
                    mid_ptr = existing;
                }
            }
        }
        // SAFETY: `mid_ptr` is non-null and permanently allocated.
        let mid = unsafe { &*mid_ptr };
        let l1 = (page >> Self::L1_SHIFT) & (Self::L1_LEN - 1);
        let slot1 = &mid[l1];
        let mut leaf_ptr = slot1.load(Acquire);
        if leaf_ptr.is_null() {
            let fresh = Box::into_raw(Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Self::L2_LEN]));
            match slot1.compare_exchange(std::ptr::null_mut(), fresh, AcqRel, Acquire) {
                Ok(_) => leaf_ptr = fresh,
                Err(existing) => {
                    // SAFETY: allocated just above, lost race and not shared.
                    drop(unsafe { Box::from_raw(fresh) });
                    leaf_ptr = existing;
                }
            }
        }
        // SAFETY: `leaf_ptr` is non-null and permanently allocated.
        // Exclusive `JOURNAL` write lock serializes writers; plain Release store avoids x86 CAS loop.
        let leaf = unsafe { &*leaf_ptr };
        leaf[page & (Self::L2_LEN - 1)].store(now, Release);
    }

    fn all_within(&self, first: usize, last: usize, taken: &[std::sync::atomic::AtomicU64], ranged: u64) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        if last > Self::MAX_PAGES {
            return false;
        }
        // Ultra-common fast path (~95% of buffers): single 64 KiB page.
        if last == first + 1 {
            let t = taken[0].load(Acquire).max(ranged);
            if t == 0 {
                return false;
            }
            let l0 = first >> Self::L0_SHIFT;
            let mid_ptr = self.0[l0].load(Acquire);
            if mid_ptr.is_null() {
                return true;
            }
            // SAFETY: non-null and permanently allocated.
            let mid = unsafe { &*mid_ptr };
            let leaf_ptr = mid[(first >> Self::L1_SHIFT) & (Self::L1_LEN - 1)].load(Acquire);
            if leaf_ptr.is_null() {
                return true;
            }
            // SAFETY: non-null and permanently allocated.
            let leaf = unsafe { &*leaf_ptr };
            let w = leaf[first & (Self::L2_LEN - 1)].load(Acquire);
            return w <= t;
        }
        if ranged == 0 && taken.iter().any(|at| at.load(Acquire) == 0) {
            return false;
        }
        let mut page = first;
        while page < last {
            let l0 = page >> Self::L0_SHIFT;
            let mid_ptr = self.0[l0].load(Acquire);
            if mid_ptr.is_null() {
                page = ((l0 + 1) << Self::L0_SHIFT).min(last);
                continue;
            }
            // SAFETY: non-null and permanently allocated.
            let mid = unsafe { &*mid_ptr };
            let l0_end = ((l0 + 1) << Self::L0_SHIFT).min(last);
            while page < l0_end {
                let l1 = (page >> Self::L1_SHIFT) & (Self::L1_LEN - 1);
                let l1_end = (((page >> Self::L1_SHIFT) + 1) << Self::L1_SHIFT).min(l0_end);
                let leaf_ptr = mid[l1].load(Acquire);
                if leaf_ptr.is_null() {
                    page = l1_end;
                    continue;
                }
                // SAFETY: non-null and permanently allocated.
                let leaf = unsafe { &*leaf_ptr };
                while page < l1_end {
                    let w = leaf[page & (Self::L2_LEN - 1)].load(Acquire);
                    if w != 0 {
                        let t = taken[page - first].load(Acquire).max(ranged);
                        if w > t {
                            return false;
                        }
                    }
                    page += 1;
                }
            }
        }
        true
    }
}

static WRITTEN_EPOCHS: PageEpochs = PageEpochs::new();

/// Read by many threads at once (a submission's refreshes run on several),
/// written only to note an answer: the kernel is asked, and view memory
/// guarded, with the range held in [`ASKING`] and not under this lock. Under
/// one lock for all of it those threads ran one at a time: 22 of 96 looks at
/// the submitting thread, and one in six of those at the six threads beside
/// it, found it waiting for that lock (run pooloff1).
static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    written: Written::new(),
    parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
    sync_epochs: true,
});

fn journal() -> std::sync::RwLockReadGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_read() {
        return j;
    }
    waited(1, || JOURNAL.read().unwrap_or_else(|e| e.into_inner()))
}

fn journal_mut() -> std::sync::RwLockWriteGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_write() {
        return j;
    }
    waited(2, || JOURNAL.write().unwrap_or_else(|e| e.into_inner()))
}

/// Since the last line: waits and nanoseconds of waiting, of all threads, for
/// the ranges held ([`ASKING`]), the journal to read it, the journal to note
/// in it, and the guards (faults of the title's among them).
#[cfg(feature = "diagnostics")]
static WAITS: [[std::sync::atomic::AtomicU64; 2]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 4];

#[cfg(feature = "diagnostics")]
fn waited<T>(what: usize, f: impl FnOnce() -> T) -> T {
    use std::sync::atomic::Ordering::Relaxed;
    let began = std::time::Instant::now();
    let got = f();
    WAITS[what][0].fetch_add(1, Relaxed);
    WAITS[what][1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    got
}

#[cfg(not(feature = "diagnostics"))]
fn waited<T>(_: usize, f: impl FnOnce() -> T) -> T {
    f()
}

/// [`WAITS`], taken, for the log: per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn lock_waits(frames: f64) -> String {
    let of = |what: usize| {
        let [n, ns] = [0, 1].map(|i| WAITS[what][i].swap(0, std::sync::atomic::Ordering::Relaxed));
        format!("{:.0} {:.2} ms", n as f64 / frames, ns as f64 / 1e6 / frames)
    };
    let [locked, waiting, holding, unlocked, opening, fell] =
        std::array::from_fn(|i| FAULTS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    format!(
        "ranges held {}, journal read {}, journal noted in {}, guards {}; write faults opened under the guards' lock {locked:.0} \
         ({:.2} ms waiting for it, {:.2} ms holding it), without it {unlocked:.0} ({:.2} ms), going the locked way after all \
         {fell:.0} (VICTORY_FAULT_UNLOCKED)",
        of(0),
        of(1),
        of(2),
        of(3),
        waiting / 1e6,
        holding / 1e6,
        opening / 1e6
    )
}

/// The page ranges some thread is asking about: asking forgets what it
/// answers, so until the answer is in the journal no other thread may ask
/// about any of the same pages (it would be told they were not written).
/// Taken before the journal's lock, never under it.
static ASKING: (Mutex<Vec<(usize, usize)>>, Condvar) = (Mutex::new(Vec::new()), Condvar::new());

/// Pages `[first, last)` held in [`ASKING`] until dropped.
struct Asking(usize, usize);

impl Asking {
    fn hold(first: usize, last: usize) -> Asking {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if held.iter().any(|&(a, b)| a < last && first < b) {
            held = waited(0, || {
                let mut held = held;
                while held.iter().any(|&(a, b)| a < last && first < b) {
                    held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held
            });
        }
        held.push((first, last));
        Asking(first, last)
    }

    /// Everything: an asking for a whole submission.
    fn hold_all() -> Asking {
        Asking::hold(0, usize::MAX)
    }
}

impl Drop for Asking {
    fn drop(&mut self) {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = held.iter().position(|&r| r == (self.0, self.1)) {
            held.swap_remove(i);
        }
        drop(held);
        ASKING.1.notify_all();
    }
}

/// Whether a submission's askings ([`ask_ahead`], [`ask_rest`]) hold only
/// the pages they ask about ([`Askings`]). Upstream's default; on this fork
/// off unless `VICTORY_ASK_HOLD_ALL=0`: they hold all memory, as this fork's
/// refresh sets were measured with (one asking that stands for the whole
/// submission), until per-page holding is measured against them.
///
/// Holding all memory, each waited for every other asking to end and made
/// every other wait for it: the descriptor heaps' thread, which holds a
/// heap's pages through its asking and through guarding them again, began
/// its round just before the submission's asking (the log of 2026-11-28:
/// 5.1-6.4 ms of its asking a frame, in some 16 rounds), and texture
/// refreshes on the helpers ask too. Neither asks about the submission's
/// pages more often than before: only about others, at the same time.
fn hold_pages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_HOLD_ALL").is_some_and(|v| v == "0"))
}

/// Page ranges held in [`ASKING`] together until dropped: all of them or
/// none, so that two threads that each hold several never wait for each
/// other in a circle.
struct Askings(Vec<(usize, usize)>);

impl Askings {
    /// `ranges`: page ranges in order, none touching another ([`merged`]).
    fn hold(ranges: Vec<(usize, usize)>) -> Askings {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if held.iter().any(|&(a, b)| overlaps(&ranges, a, b)) {
            held = waited(0, || {
                let mut held = held;
                while held.iter().any(|&(a, b)| overlaps(&ranges, a, b)) {
                    held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held
            });
        }
        held.extend_from_slice(&ranges);
        Askings(ranges)
    }

    /// Those of `ranges` (in order, none touching another) if
    /// [`hold_pages`], else all memory.
    fn hold_or_all(ranges: Vec<(usize, usize)>) -> Result<Askings, Asking> {
        if hold_pages() { Ok(Askings::hold(ranges)) } else { Err(Asking::hold_all()) }
    }
}

impl Drop for Askings {
    fn drop(&mut self) {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        for range in &self.0 {
            if let Some(i) = held.iter().position(|r| r == range) {
                held.swap_remove(i);
            }
        }
        drop(held);
        ASKING.1.notify_all();
    }
}

/// Whether `[a, b)` overlaps one of `ranges` (in order, none touching
/// another).
fn overlaps(ranges: &[(usize, usize)], a: usize, b: usize) -> bool {
    // The first that ends after `a`: it overlaps if it begins before `b`.
    let i = ranges.partition_point(|&(_, end)| end <= a);
    ranges.get(i).is_some_and(|&(start, _)| start < b)
}

/// `ranges` in order, those that overlap or touch made one, empty ones
/// left out.
fn merged(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.retain(|r| r.0 < r.1);
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

thread_local! {
    /// Room for the kernel's answer.
    static FOUND: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The pages of `[first, last)` the kernel says were written since it was
/// last asked, in order, each once, with their written parts; `None` if the range is not write-watched
/// memory of one reservation. The caller holds the range ([`Asking`]).
fn kernel_written(first: usize, last: usize) -> Option<Vec<(usize, u16)>> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    FOUND.with(|found| {
        let mut found = found.borrow_mut();
        let mut count = (last - first) * PAGE / KERNEL_PAGE;
        if found.len() < count {
            found.resize(count, 0);
        }
        let mut granularity = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // a clock is read only inside `ask_once`, to split its time.
        let in_ask = IN_ASK_ONCE.with(|f| f.get()).then(std::time::Instant::now);
        // SAFETY: the answer buffer holds `count` entries.
        let failed = unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } != 0;
        if let Some(at) = in_ask {
            ASK_ONCE[2].fetch_add(1, Ordering::Relaxed);
            ASK_ONCE[3].fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
            // The kernel's answer is `count` pages of 4 KiB; a call that
            // failed named none.
            if !failed {
                ASK_ONCE[4].fetch_add(count as u64, Ordering::Relaxed);
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(10, u64::from(failed));
            tally(11, started.elapsed().as_nanos() as u64);
        }
        if failed {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(12, count as u64);
            use crate::copystat::{C, add};
            add(C::Watches, 1);
            add(C::WatchUs, started.elapsed().as_micros() as u64);
            slow(started.elapsed().as_micros() as u64);
            tally(0, 1);
            tally(1, ((last - first) * (PAGE >> 10)) as u64);
        }
        let mut pages: Vec<(usize, u16)> = Vec::new();
        for &at in &found[..count] {
            let (page, part) = (at / PAGE, 1u16 << (at % PAGE / KERNEL_PAGE));
            match pages.last_mut() {
                Some((last, parts)) if *last == page => *parts |= part,
                _ => pages.push((page, part)),
            }
        }
        Some(pages)
    })
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        // Not view memory known by its bits: the kernel would refuse the
        // asking (and, asked together with others, theirs).
        .filter(|r| r.0 < r.1 && !published(r.0, r.1))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        // Nor memory whose owner tells its writes.
        .filter(|&(first, last)| !owned(first, last))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if journal().kept {
        return;
    }
    // The runs asked about: pieces close together, with the pages between
    // them, which the kernel's asking walks and resets too.
    let mut runs = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        runs.push((i, k, first, last));
        i = k;
    }
    // Those pages held ([`hold_pages`]) until the answers are in the journal.
    let _held = Askings::hold_or_all(merged(runs.iter().map(|&(.., first, last)| (first, last)).collect()));
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    for &(i, k, ..) in &runs {
        ask_run(&pieces[i..k], &mut asked, &mut written);
    }
    note_hot(&written);
    // The journal keeps its list in order, runs that touch or overlap as
    // one (`ask_run` gives a run for each half of a refused asking, and a
    // run cut at `AHEAD_MAX` is followed by one that may reach back into
    // it). Put so here, before the journal is held.
    ahead_normalize(&mut asked);
    let mut j = journal_mut();
    j.ahead_asked = next_asking();
    j.ahead = asked;
    let now = j.ahead_asked;
    for (page, parts) in written {
        j.note(page, parts, now);
    }
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Whether a thread asks, between a submission's askings, about the memory
/// they found written (`VICTORY_ASK_EARLY=<ms>` between its rounds; off
/// unless given: in run cpu-2 the submissions' own askings were none the
/// cheaper for its 650 a frame, 12 to 18 ms where 9 were).
///
/// An asking's cost is the pages it finds written and resets, some 1.4
/// microseconds each, and the title writes 7,000 a frame: the first
/// submission that refreshes its 174 MB heap stood 8 to 10 ms in one call
/// (session play-1125-0203). Asked a little at a time while the title
/// records, the same pages are in the journal when the submission comes, and
/// its own asking finds those written since.
///
/// Nothing is seen later than before: a page goes into the journal as found
/// written by an asking of its own number, as from any thread that asks, and
/// the submission still asks for itself. A page the title writes again after
/// such a round faults once more.
fn early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = match std::env::var("VICTORY_ASK_EARLY") {
            Ok(v) => v.trim().parse::<f64>().unwrap_or(2.0),
            Err(_) => 0.0,
        };
        std::time::Duration::try_from_secs_f64(ms / 1000.0).ok().filter(|d| !d.is_zero())
    })
}

/// The pieces of memory (by [`EARLY_PIECE`] pages) that submissions' askings
/// found written lately: how many pages each, halved every round of 64.
static HOT: Mutex<BTreeMap<usize, u32>> = Mutex::new(BTreeMap::new());
/// The pieces asked in a round, at most.
const EARLY_MOST: usize = 24;
/// The pages of a piece: 2 MiB.
const EARLY_PIECE: usize = (2 << 20) / PAGE;
/// Told when a submission asked.
static HOT_MOVED: Condvar = Condvar::new();

/// Since the last frame line: pieces asked early, the microseconds of it.
static EARLY: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`EARLY`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn early_asks() -> [u64; 2] {
    [0, 1].map(|i| EARLY[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// A submission's asking found `written` (pages).
fn note_hot(written: &[(usize, u16)]) {
    let Some(every) = early() else {
        return;
    };
    let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
    for (page, _) in written {
        let n = hot.entry(page / EARLY_PIECE).or_default();
        *n = (*n + 1).min(1 << 10);
    }
    HOT_MOVED.notify_one();
    drop(hot);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-ask-early".into()).spawn(move || ask_early(every));
    });
}

fn ask_early(every: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    // So many rounds without a submission's asking: wait for one.
    const IDLE: u32 = 100;
    let mut round = 0u32;
    let mut idle = 0;
    let mut last = 0u64;
    loop {
        std::thread::sleep(every);
        let pieces: Vec<usize> = {
            let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let now = ASKED.load(Relaxed);
            idle = if now == last { idle + 1 } else { 0 };
            while idle > IDLE {
                hot = HOT_MOVED.wait(hot).unwrap_or_else(|e| e.into_inner());
                idle = 0;
            }
            round += 1;
            if round.is_multiple_of(64) {
                hot.retain(|_, n| {
                    *n /= 2;
                    *n > 0
                });
            }
            // The most written: a piece with a few pages is as dear to ask as
            // one with many.
            let mut most: Vec<(u32, usize)> = hot.iter().filter(|h| *h.1 >= 16).map(|(&p, &n)| (n, p)).collect();
            most.sort_unstable_by(|a, b| b.cmp(a));
            most.into_iter().take(EARLY_MOST).map(|(_, p)| p).collect()
        };
        let began = std::time::Instant::now();
        let mut asked = 0;
        for piece in pieces {
            // (A submission's asking stands: what it holds is answered from
            // the journal, and costs nothing here.)
            if published(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE) {
                continue;
            }
            asked += 1;
            let _ = writes(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE, false);
        }
        EARLY[0].fetch_add(asked, Relaxed);
        EARLY[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        last = ASKED.load(Relaxed);
    }
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    let mut j = journal_mut();
    if !j.kept {
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE`; on by
/// default, `0` turns it off).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    // the flag lets `kernel_written` tell its own time from the rest of the
    // asking (ranges held, the journal's locks, noting the answer).
    IN_ASK_ONCE.with(|f| f.set(true));
    let began = std::time::Instant::now();
    ask_once_end();
    ask_ahead(ranges);
    ask_rest(ranges);
    IN_ASK_ONCE.with(|f| f.set(false));
    ASK_ONCE[0].fetch_add(1, Ordering::Relaxed);
    ASK_ONCE[1].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

thread_local! {
    /// Set while this thread is inside [`ask_once`].
    static IN_ASK_ONCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Per [`ask_line`]: askings made, their nanoseconds, kernel calls inside
/// them, the nanoseconds those took, and the 4 KiB pages those calls found
/// written (kernel-watched memory only: `Shadow::asked_ahead` keeps view
/// memory and unwatched memory out of the asking).
static ASK_ONCE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Logs what [`ask_once`] took over `frames` frames and starts counting
/// again; says nothing if it was not called.
pub(crate) fn ask_line(frames: f64) {
    let calls = ASK_ONCE[0].swap(0, Ordering::Relaxed);
    let total = ASK_ONCE[1].swap(0, Ordering::Relaxed);
    let kernel_calls = ASK_ONCE[2].swap(0, Ordering::Relaxed);
    let kernel = ASK_ONCE[3].swap(0, Ordering::Relaxed);
    let pages = ASK_ONCE[4].swap(0, Ordering::Relaxed);
    if calls == 0 {
        return;
    }
    let frames = frames.max(1.0);
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    tracing::info!(
        "asking once per submission, per frame: {:.0} askings in {:.2} ms, of which {:.2} ms in {:.0} kernel calls ({:.0} pages of 4 KiB found written) and {:.2} ms elsewhere (the ranges held, the journal's locks, noting the answer)",
        calls as f64 / frames,
        ms(total),
        ms(kernel),
        kernel_calls as f64 / frames,
        pages as f64 / frames,
        ms(total.saturating_sub(kernel)),
    );
}

/// Per [`guard_line`], what [`guard`] found in view memory: [0] askings that
/// got past "nothing written, mapped or new", [1] the blocks of 64 KiB they
/// told written, [2] of those the ones left open because they rest
/// (`Guards::rests`, `VICTORY_GUARD_REST`), told written at every asking
/// with no write known, and [3] the runs made read-only again
/// ([`protect`]). Counted in locals and added once per asking: no clock.
static GUARD_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Logs what [`guard`] found over `frames` frames and starts counting
/// again; says nothing if no asking got past its first look.
pub(crate) fn guard_line(frames: f64) {
    let [askings, blocks, resting, runs] = [0, 1, 2, 3].map(|i| GUARD_STATS[i].swap(0, Ordering::Relaxed));
    if askings == 0 {
        return;
    }
    let frames = frames.max(1.0);
    let per = |n: u64| n as f64 / frames;
    tracing::info!(
        "view memory asked of the guards, per frame: {:.0} askings, {:.0} blocks told written ({:.1} MB), {:.0} of them resting open and told written with no write known (VICTORY_GUARD_REST), {:.0} runs made read-only again",
        per(askings),
        per(blocks),
        per(blocks) * BLOCK as f64 / 1e6,
        per(resting),
        per(runs),
    );
    let [named, done] = [0, 1].map(|i| LATER_DONE[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if named > 0.0 {
        tracing::info!(
            "written blocks guarded beside the askings (VICTORY_GUARD_LATER=1) per frame: {named:.1} runs named, {done:.1} blocks made read-only by the thread beside"
        );
    }
}

/// `VICTORY_ASK_FIRST=1` (off by default; with [`once`]): a submission's one
/// asking is begun as soon as the submission has the lock, on a thread kept
/// for it ([`ask_first`]), beside the planning of the steps done on the card
/// and the look at the flights in the air; the submission waits for it where
/// it asked before, and asks for more there if it has to ([`ask_more`]).
///
/// Why: the asking is the kernel resetting the pages found written, 4 to 5
/// ms a frame on the thread a frame waits for, and it reads nothing the
/// steps before it make (session 2026-11-28 00:45: 4.3 to 5.4 ms of asking,
/// 5.8 to 18.5 ms of planning ahead of it, a frame).
///
/// What changes: the asking is made a few hundred microseconds earlier in
/// the submission. Memory the title's other threads write in that time is
/// seen by the next submission's asking, as what they write while the
/// refreshes run is today ([`once`]); what this submission's lists read was
/// written before they were submitted. What does not change: after a wait
/// for flights (what they landed is title memory written) the asking is made
/// again, whole, where it was made before; and the ranges of the list of
/// steps done on the card, which is made after the asking was begun, are
/// asked there.
pub(crate) fn first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| once() && std::env::var_os("VICTORY_ASK_FIRST").is_some_and(|v| v == "1"))
}

/// A submission's one asking, begun by [`ask_first`]: whether it is made.
pub(crate) struct AskedFirst(std::sync::Arc<(Mutex<bool>, Condvar)>);

impl AskedFirst {
    /// Until that asking is made (or has given up: [`ask_more`] finds out).
    pub(crate) fn wait(self) {
        let done = &*self.0;
        let mut made = done.0.lock().unwrap_or_else(|e| e.into_inner());
        while !*made {
            made = done.1.wait(made).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// [`ask_once`] of `ranges`, begun on the thread kept for it ([`first`]);
/// here and now if there is no such thread.
pub(crate) fn ask_first(ranges: Vec<(usize, usize)>) -> AskedFirst {
    type Job = Box<dyn FnOnce() + Send>;
    static THREAD: std::sync::OnceLock<Option<Mutex<std::sync::mpsc::Sender<Job>>>> = std::sync::OnceLock::new();
    let done = std::sync::Arc::new((Mutex::new(false), Condvar::new()));
    let told = done.clone();
    let job: Job = Box::new(move || {
        // (However it ends, the submission that waits goes on: where no
        // asking stands it makes its own.)
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ask_once(&ranges)));
        *told.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        told.1.notify_all();
    });
    let thread = THREAD.get_or_init(|| {
        let (send, jobs) = std::sync::mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("victory-ask".into())
            .spawn(move || {
                crate::cores::keep_on_fast_cores("victory-ask");
                // (The submitting thread waits for it.)
                let mut priority = crate::cores::Priority::new();
                jobs.into_iter().for_each(|job| {
                    priority.keep();
                    job()
                })
            })
            .ok()
            .map(|_| Mutex::new(send))
    });
    match thread {
        Some(send) => {
            if let Err(job) = send.lock().unwrap_or_else(|e| e.into_inner()).send(job) {
                (job.0)();
            }
        }
        None => job(),
    }
    AskedFirst(done)
}

/// After [`ask_first`] was waited for: asks about what of `ranges` the
/// asking that stands does not hold, and it stands on; all of them, as
/// [`ask_once`] does, if none stands (the first found nothing to hold, or
/// gave up). Whether anything was asked.
pub(crate) fn ask_more(ranges: &[(usize, usize)]) -> bool {
    if !once() {
        return false;
    }
    let held = {
        let j = journal();
        j.kept.then(|| j.ahead.clone())
    };
    let Some(held) = held else {
        ask_once(ranges);
        return true;
    };
    // (Outside the journal's lock: `published` has locks of its own.)
    let all_held = ranges.iter().all(|&(start, end)| {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        start >= end || published(start, end) || ahead_holds(&held, first, last)
    });
    if all_held {
        return false;
    }
    ask_rest(ranges);
    true
}

/// [`ask_once`] after its [`ask_ahead`]: what that left to `writes`, and the
/// asking stands.
fn ask_rest(ranges: &[(usize, usize)]) {
    // (Read, not taken: holding only its own pages ([`hold_pages`]), this
    // asking lets other threads ask meanwhile, and the journal goes on
    // answering them for what `ask_ahead` asked.)
    let mut ahead = journal().ahead.clone();
    // The ranges it asks about: those `ask_ahead` left, held until the
    // answers are in the journal.
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|&&(start, end)| start < end && !published(start, end))
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .filter(|&(first, last)| !ahead_holds(&ahead, first, last) && !owned(first, last))
        .collect();
    pieces.sort_unstable();
    pieces.dedup();
    let alone = merged(pieces.clone());
    let _held = Askings::hold_or_all(alone.clone());
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (run 76: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    // (Those held, and no others: a range's bits found since are no reason
    // to ask about a range not held.)
    let mut written = Vec::new();
    let mut added = Vec::new();
    for (first, last) in alone {
        if let Some(pages) = kernel_written(first, last) {
            written.extend(pages);
            added.push((first, last));
            continue;
        }
        // Not one write-watched reservation: ask each piece on its own.
        for &(a, b) in pieces.iter().filter(|&&(a, b)| first <= a && b <= last) {
            if !added.iter().any(|&(x, y)| x <= a && b <= y)
                && let Some(pages) = kernel_written(a, b)
            {
                written.extend(pages);
                added.push((a, b));
            }
        }
    }
    // Each put at its place in the list, as one with what it touches.
    for (first, last) in added {
        ahead_add(&mut ahead, first, last);
    }
    note_hot(&written);
    let mut j = journal_mut();
    // A number of its own, and the one this asking stands under: between
    // the two parts another thread may have asked about a range of the
    // second, copied it, and the title written it since. Under the first
    // part's number that write was older than the copy, and never copied.
    let now = next_asking();
    j.ahead_asked = now;
    for (page, parts) in written {
        j.note(page, parts, now);
    }
    j.kept = !ahead.is_empty();
    KEPT.store(j.kept, std::sync::atomic::Ordering::Release);
    j.ahead = ahead;
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    let mut j = journal_mut();
    if j.kept {
        j.kept = false;
        KEPT.store(false, std::sync::atomic::Ordering::Release);
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    let mut j = journal_mut();
    if !j.kept || len == 0 {
        return;
    }
    let now = next_asking();
    // What is copied from now on counts as copied after these writes (fork
    // PR 410): answers older than the writes in them made every refresh
    // until the next asking copy the pages again.
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.note(page, WHOLE, now);
    }
    for (_, others) in elsewhere(at, len) {
        for other in others {
            j.note(other / PAGE, WHOLE, now);
        }
    }
}

/// The pages a write of ours at `[at, at + len)` leaves other than any host
/// copy took them, as (from, to) title addresses on page lines, unjoined: the
/// range widened to whole pages, then one page for each address
/// [`elsewhere`] gives. These are the pages [`wrote`] notes in the journal and
/// the two must name the same ones. It is not `wrote`'s return value because
/// `wrote` returns at once when no asking stands, while the caller must take
/// these pages off its own list either way, and needs them before the copy is
/// done. Empty for `len == 0`.
pub(crate) fn written_ranges(at: usize, len: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let end = at.saturating_add(len);
    let mut ranges = vec![(at / PAGE * PAGE, end.div_ceil(PAGE) * PAGE)];
    for (_, others) in elsewhere(at, len) {
        for other in others {
            let from = other / PAGE * PAGE;
            ranges.push((from, from + PAGE));
        }
    }
    ranges
}

/// The blocks of `[at, at + len)` whose pages the title shows at other
/// addresses too, and there.
fn elsewhere(at: usize, len: usize) -> Vec<(usize, Vec<usize>)> {
    elsewhere_in([(at, len)])
}

fn elsewhere_in(spans: impl IntoIterator<Item = (usize, usize)>) -> Vec<(usize, Vec<usize>)> {
    if !view_guard() {
        return Vec::new();
    }
    let mut spans = spans.into_iter()
        .filter(|&(_, len)| len != 0)
        .map(|(at, len)| (at / BLOCK * BLOCK, at.saturating_add(len)))
        .peekable();
    if spans.peek().is_none() {
        return Vec::new();
    }
    crate::inplace::shown_elsewhere_in(spans)
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`]. Adds what was
/// asked to `asked` and the pages found written to `written`.
fn ask_run(pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if let Some(pages) = kernel_written(first, last) {
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(a, asked, written);
    ask_run(b, asked, written);
}

/// Puts page ranges `(first, last)`, `last` not among them, the way
/// [`Journal::ahead`] is kept: in order of start, ranges that touch or
/// overlap made one, empty ones dropped. Done where the list lies, without
/// a second one.
fn ahead_normalize(ahead: &mut Vec<(usize, usize)>) {
    ahead.retain(|&(first, last)| first < last);
    ahead.sort_unstable();
    // A range that begins at or before the end of the one kept before it
    // goes, and leaves that one its end if it reaches further.
    ahead.dedup_by(|next, kept| {
        let joined = next.0 <= kept.1;
        if joined {
            kept.1 = kept.1.max(next.1);
        }
        joined
    });
}

/// Whether one range of `ahead` (kept as [`ahead_normalize`] leaves it)
/// holds the pages `[first, last)`.
///
/// The ranges neither overlap nor touch, so only one can hold a query: the
/// last that starts at or before `first`. It is found by halving. The list
/// was walked for this before, under the journal's read lock, by every
/// refresh of a submission and for every range of its one asking. 6,000
/// lookups in a list of 1,887 ranges, the size of a submission's in the
/// world, each for a range the list holds: 1.63 ms walked and 0.06 ms
/// halved, the two loops built alone with optimization; the bench under
/// the tests here (`asked_ahead_walked_and_halved`) has the same loops and
/// gives 12.8 ms and 0.60 ms in a test build. Not measured in a run of the
/// game: no switch chooses between the two.
///
/// One answer differs from the walk's: a query that lies across two asked
/// ranges that touch or overlap was inside neither and went to the kernel
/// again; it is inside the one they are now and is answered from the
/// journal. That is right: every page of the list was asked under the one
/// asking that stands (`ahead_asked` is one number for the whole list),
/// and a run's range holds the gaps between its pieces because the kernel
/// was asked about the whole run. (Two that touch may be of two
/// reservations, which the kernel refuses when asked as one: such a query
/// was "not watched" to `writes` and its copy taken whole each time. The
/// journal knows each of its pages, so it gets an answer while the asking
/// stands and is refused as before when none does.)
fn ahead_holds(ahead: &[(usize, usize)], first: usize, last: usize) -> bool {
    let after = ahead.partition_point(|&(a, _)| a <= first);
    after > 0 && ahead[after - 1].1 >= last
}

/// Adds the pages `[first, last)` to `ahead` and leaves it as
/// [`ahead_normalize`] would: put at its place, and made one with the
/// ranges on either side that it touches or overlaps. An empty range adds
/// nothing.
fn ahead_add(ahead: &mut Vec<(usize, usize)>, first: usize, last: usize) {
    if first >= last {
        return;
    }
    // The ranges it touches or overlaps lie together: from the first that
    // ends at or after its start to the last that starts at or before its
    // end. (Ends are in order as starts are: no two ranges share a page.)
    let from = ahead.partition_point(|&(_, b)| b < first);
    let to = ahead.partition_point(|&(a, _)| a <= last);
    if from >= to {
        // None: it lies alone, between the two.
        ahead.insert(from, (first, last));
        return;
    }
    ahead[from] = (first.min(ahead[from].0), last.max(ahead[to - 1].1));
    ahead.drain(from + 1..to);
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal();
    let of = |j: &Journal| {
        let mut pages = Vec::new();
        j.written.range_into(first, last, &mut pages);
        pages
    };
    if ahead_holds(&j.ahead, first, last) {
        return Some((j.ahead_asked, of(&j)));
    }
    // Its owner tells its writes: an asking of its own, with nothing asked.
    owned(first, last).then(|| (next_asking(), of(&j)))
}

/// Whether [`writes`] of `[start, end)` would wait for another thread's
/// asking of some of it (a submission's holds everything).
pub(crate) fn would_wait(start: usize, end: usize, guarded: bool) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let ahead = journal().ahead.iter().any(|&(a, b)| a <= first && last <= b);
    if ahead || guarded && published(start, end) {
        return false;
    }
    ASKING.0.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, b)| a < last && first < b)
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    // Guarding asks Windows about the pages and protects them: a lazy view
    // is none to it yet. (Not so a view in the books alone, which is
    // guarded there: [`use_soft_views`].)
    if guarded && soft().is_none() {
        materialize(start, end.saturating_sub(start));
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let of = |j: &Journal| -> Vec<(usize, u64)> {
        let mut pages = Vec::new();
        j.written.range_into(first, last, &mut pages);
        pages
    };
    // Asked ahead with the submission's other ranges: the journal has it.
    let ahead = |j: &Journal| ahead_holds(&j.ahead, first, last).then(|| (j.ahead_asked, of(j)));
    if let Some(known) = ahead(&journal()) {
        return Some(known);
    }
    // Memory of ours whose owner tells its writes: the journal has them.
    if owned(first, last) {
        let j = journal();
        return Some((next_asking(), of(&j)));
    }
    // Read-only since an asking noted it: the bits first, then the journal.
    if guarded && published(start, end) {
        #[cfg(feature = "diagnostics")]
        {
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        let j = journal();
        return Some((next_asking(), of(&j)));
    }
    // Asked, and the answer noted, with the range held: nothing else asks
    // about any of it in between.
    let _range = Asking::hold(first, last);
    if let Some(known) = ahead(&journal()) {
        return Some(known);
    }
    let mut guards_asked = false;
    // (View memory read-only by our hand: the kernel would refuse regardless of `guarded`.)
    let refused = light() && PROTECTED.any(first, last);
    let pages = match if refused { None } else { kernel_written(first, last) } {
        Some(pages) => pages,
        None => {
            guards_asked = true;
            if !guarded {
                return None;
            }
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let written = guard(first * PAGE, last * PAGE).map(|pages| pages.into_iter().map(|p| (p, WHOLE)).collect::<Vec<_>>());
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                let us = guarding.elapsed().as_micros() as u64;
                add(C::GuardUs, us);
                if written.is_some() {
                    add(C::Watches, 1);
                    add(C::WatchUs, us);
                    slow(us);
                }
            }
            written?
        }
    };
    if pages.is_empty() {
        // Nothing to note: the others may go on reading.
        let j = journal();
        return Some((next_asking(), of(&j)));
    }
    let answer = {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in &pages {
            j.note(page, parts, now);
        }
        (now, of(&j))
    };
    // Noted: what the guards made clean of it is known by its bits from
    // now on. (The range is still held: no other asking of any of it came
    // between.)
    if guards_asked && light() {
        publish(&pages.iter().map(|p| p.0).collect::<Vec<_>>());
    }
    Some(answer)
}

/// Zero-allocation variant of [`writes`] that answers only whether any page of
/// `[start, end)` has a journal write strictly newer than `since` (`(now, any_written)`).
/// Avoids allocating `Vec<(usize, u64)>` and short-circuits lock-free when `guarded` and
/// `published(start, end)` with `since >= WRITTEN_MAX_W`.
pub(crate) fn any_write_after(
    start: usize,
    end: usize,
    since: u64,
    guarded: bool,
) -> Option<(u64, bool)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if guarded && published(start, end) {
        #[cfg(feature = "diagnostics")]
        {
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        if since > 0
            && (since >= WRITTEN_MAX_W.load(std::sync::atomic::Ordering::Acquire)
                || written_buckets_clean_since(first, last, since))
        {
            return Some((since, false));
        }
        let j = journal();
        let dirty = j.written.any_since(first, last, since);
        let now = if since > 0 && !dirty {
            let max_w = WRITTEN_MAX_W.load(std::sync::atomic::Ordering::Acquire);
            max_w.max(since)
        } else {
            next_asking()
        };
        return Some((now, dirty));
    }
    if guarded && soft().is_none() {
        materialize(start, end.saturating_sub(start));
    }
    let ahead = |j: &Journal| {
        ahead_holds(&j.ahead, first, last)
            .then(|| (j.ahead_asked, j.written.any_since(first, last, since)))
    };
    if let Some(known) = ahead(&journal()) {
        return Some(known);
    }
    if owned(first, last) {
        let j = journal();
        let dirty = j.written.any_since(first, last, since);
        let now = if since > 0 && !dirty {
            let max_w = WRITTEN_MAX_W.load(std::sync::atomic::Ordering::Acquire);
            max_w.max(since)
        } else {
            next_asking()
        };
        return Some((now, dirty));
    }
    let _range = Asking::hold(first, last);
    if let Some(known) = ahead(&journal()) {
        return Some(known);
    }
    let mut guards_asked = false;
    let refused = light() && PROTECTED.any(first, last);
    let pages = match if refused { None } else { kernel_written(first, last) } {
        Some(pages) => pages,
        None => {
            guards_asked = true;
            if !guarded {
                return None;
            }
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let written = guard(first * PAGE, last * PAGE)
                .map(|pages| pages.into_iter().map(|p| (p, WHOLE)).collect::<Vec<_>>());
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                let us = guarding.elapsed().as_micros() as u64;
                add(C::GuardUs, us);
                if written.is_some() {
                    add(C::Watches, 1);
                    add(C::WatchUs, us);
                    slow(us);
                }
            }
            written?
        }
    };
    if pages.is_empty() {
        let j = journal();
        let dirty = j.written.any_since(first, last, since);
        let now = if since > 0 && !dirty {
            let max_w = WRITTEN_MAX_W.load(std::sync::atomic::Ordering::Acquire);
            max_w.max(since)
        } else {
            next_asking()
        };
        return Some((now, dirty));
    }
    let answer = {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in &pages {
            j.note(page, parts, now);
        }
        (now, j.written.any_since(first, last, since))
    };
    if guards_asked && light() {
        publish(&pages.iter().map(|p| p.0).collect::<Vec<_>>());
    }
    Some(answer)
}

/// View-memory-first incremental query returning only pages written strictly after `since`:
/// tries `guard` before `kernel_written` so `MEM_MAPPED` view regions avoid wasted
/// `GetWriteWatch` IPCs, falling back to `kernel_written` if `guard` returns `None`.
#[allow(dead_code)]
pub(crate) fn writes_since_view(start: usize, end: usize, since: u64) -> Option<(u64, Vec<usize>)> {
    if since > 0 && published(start, end) {
        #[cfg(feature = "diagnostics")]
        {
            let (first, last) = (start / PAGE, end.div_ceil(PAGE));
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        let mut pages = Vec::new();
        journal().written.range_since_into(first, last, since, &mut pages);
        return if pages.is_empty() {
            Some((since, pages))
        } else {
            Some((next_asking(), pages))
        };
    }
    if soft().is_none() {
        materialize(start, end.saturating_sub(start));
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let of = |j: &Journal| -> Vec<usize> {
        let mut pages = Vec::new();
        j.written.range_since_into(first, last, since, &mut pages);
        pages
    };
    let ahead = |j: &Journal| ahead_holds(&j.ahead, first, last).then(|| (j.ahead_asked, of(j)));
    if let Some(known) = ahead(&journal()) {
        return Some(known);
    }
    if owned(first, last) {
        let j = journal();
        return Some((next_asking(), of(&j)));
    }
    if published(start, end) {
        #[cfg(feature = "diagnostics")]
        {
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        let j = journal();
        return Some((next_asking(), of(&j)));
    }
    let _range = Asking::hold(first, last);
    if let Some(known) = ahead(&journal()) {
        return Some(known);
    }
    let mut guards_asked = false;
    #[cfg(feature = "diagnostics")]
    let guarding = std::time::Instant::now();
    let guard_res = guard(first * PAGE, last * PAGE);
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        let us = guarding.elapsed().as_micros() as u64;
        add(C::GuardUs, us);
        if guard_res.is_some() {
            add(C::Watches, 1);
            add(C::WatchUs, us);
            slow(us);
        }
    }
    let pages = match guard_res {
        Some(written) => {
            guards_asked = true;
            written.into_iter().map(|p| (p, WHOLE)).collect::<Vec<_>>()
        }
        None => kernel_written(first, last)?,
    };
    if pages.is_empty() {
        let j = journal();
        return Some((next_asking(), of(&j)));
    }
    let answer = {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in &pages {
            j.note(page, parts, now);
        }
        (now, of(&j))
    };
    if guards_asked && light() {
        publish(&pages.iter().map(|p| p.0).collect::<Vec<_>>());
    }
    Some(answer)
}

/// Per-window breakdown for `writes_since_views_batch` / `guard_batch`:
/// `[0]` guard_batch µs, `[1]` kernel_written µs, `[2]` publish_ranges µs,
/// `[3]` guarded regions still unpublished, `[4]` kernel_written regions,
/// `[5]` guard_batch resting blocks, `[6]` guard_batch protect runs,
/// `[7]` guard_batch unsure_blocks queried.
static VK_BATCH_STATS: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];

pub(crate) fn take_vk_batch_stats() -> [u64; 8] {
    std::array::from_fn(|i| VK_BATCH_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Batched version of [`writes_since_view`]: processes many `(start, end, since)`
/// regions in one `tell_watch()`, one `Askings` lock, one `guard_batch`, one
/// `Journal` update, and one `publish()` call. Returns `(new_asking, pages,
/// still_unpublished)` per input region (`None` if non-view and `kernel_written`
/// failed).
pub(crate) fn writes_since_views_batch(
    regions: &[(usize, usize, u64)],
) -> Vec<Option<(u64, Vec<usize>, bool)>> {
    let mut results: Vec<Option<(u64, Vec<usize>, bool)>> = vec![None; regions.len()];
    if regions.is_empty() {
        return results;
    }
    crate::heap_hooks::tell_watch();
    let is_light = light();
    let mut need_hold: Vec<usize> = Vec::new();
    {
        let j = journal();
        for (idx, &(start, end, since)) in regions.iter().enumerate() {
            let (first, last) = (start / PAGE, end.div_ceil(PAGE));
            if since > 0 && published(start, end) {
                let mut pages = Vec::new();
                if since < u64::MAX - 1 {
                    j.written.range_since_into(first, last, since, &mut pages);
                }
                let asking = if pages.is_empty() { since } else { next_asking() };
                results[idx] = Some((asking, pages, false));
                continue;
            }
            if ahead_holds(&j.ahead, first, last) {
                let mut pages = Vec::new();
                if since < u64::MAX - 1 {
                    j.written.range_since_into(first, last, since, &mut pages);
                }
                results[idx] = Some((j.ahead_asked, pages, !published(start, end)));
                continue;
            }
            if owned(first, last) || published(start, end) {
                let mut pages = Vec::new();
                if since < u64::MAX - 1 {
                    j.written.range_since_into(first, last, since, &mut pages);
                }
                results[idx] = Some((next_asking(), pages, !published(start, end)));
                continue;
            }
            need_hold.push(idx);
        }
    }
    if need_hold.is_empty() {
        return results;
    }
    if soft().is_none() {
        for &idx in &need_hold {
            let (start, end, _) = regions[idx];
            materialize(start, end.saturating_sub(start));
        }
    }
    let page_ranges: Vec<(usize, usize)> = need_hold
        .iter()
        .map(|&idx| {
            let (start, end, _) = regions[idx];
            (start / PAGE, end.div_ceil(PAGE))
        })
        .collect();
    let _ranges = Askings::hold_or_all(merged(page_ranges));
    let mut to_guard: Vec<usize> = Vec::new();
    {
        let j = journal();
        for &idx in &need_hold {
            let (start, end, since) = regions[idx];
            let (first, last) = (start / PAGE, end.div_ceil(PAGE));
            if ahead_holds(&j.ahead, first, last) {
                let mut pages = Vec::new();
                if since < u64::MAX - 1 {
                    j.written.range_since_into(first, last, since, &mut pages);
                }
                results[idx] = Some((j.ahead_asked, pages, !published(start, end)));
            } else {
                to_guard.push(idx);
            }
        }
    }
    if to_guard.is_empty() {
        return results;
    }
    let guard_bounds: Vec<(usize, usize)> = to_guard
        .iter()
        .map(|&idx| (regions[idx].0, regions[idx].1))
        .collect();
    let gb_t0 = std::time::Instant::now();
    let guarded = guard_batch(&guard_bounds);
    VK_BATCH_STATS[0].fetch_add(
        gb_t0.elapsed().as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    let mut ok_mask: Vec<bool> = Vec::with_capacity(to_guard.len());
    let mut was_guarded: Vec<bool> = Vec::with_capacity(to_guard.len());
    let mut flat_written: Vec<(usize, u16)> = Vec::new();
    let mut guarded_ranges: Vec<(usize, usize)> = Vec::with_capacity(to_guard.len());
    let mut need_range_read = false;
    let mut kw_us = 0u64;
    let mut kw_regs = 0u64;
    for (&idx, g_res) in to_guard.iter().zip(guarded) {
        let (start, end, since) = regions[idx];
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        match g_res {
            Some(written) => {
                guarded_ranges.push((first, last));
                flat_written.extend(written.into_iter().map(|p| (p, WHOLE)));
                ok_mask.push(true);
                was_guarded.push(true);
                need_range_read |= since < u64::MAX - 1;
            }
            None => {
                let kw_t0 = std::time::Instant::now();
                let kw = kernel_written(first, last);
                kw_us += kw_t0.elapsed().as_micros() as u64;
                match kw {
                    Some(pairs) => {
                        kw_regs += 1;
                        flat_written.extend(pairs);
                        ok_mask.push(true);
                        was_guarded.push(false);
                        need_range_read |= since < u64::MAX - 1;
                    }
                    None => {
                        ok_mask.push(false);
                        was_guarded.push(false);
                    }
                }
            }
        }
    }
    if kw_us > 0 {
        VK_BATCH_STATS[1].fetch_add(kw_us, std::sync::atomic::Ordering::Relaxed);
    }
    if kw_regs > 0 {
        VK_BATCH_STATS[4].fetch_add(kw_regs, std::sync::atomic::Ordering::Relaxed);
    }
    if !flat_written.is_empty() {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in &flat_written {
            j.note(page, parts, now);
        }
        if need_range_read {
            for (pos, &idx) in to_guard.iter().enumerate() {
                if ok_mask[pos] {
                    let (start, end, since) = regions[idx];
                    let mut pages = Vec::new();
                    if since < now {
                        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
                        j.written.range_since_into(first, last, since, &mut pages);
                    }
                    results[idx] = Some((now, pages, true));
                }
            }
        } else {
            for (pos, &idx) in to_guard.iter().enumerate() {
                if ok_mask[pos] {
                    results[idx] = Some((now, Vec::new(), true));
                }
            }
        }
    } else {
        let now = next_asking();
        if need_range_read {
            let j = journal();
            for (pos, &idx) in to_guard.iter().enumerate() {
                if ok_mask[pos] {
                    let (start, end, since) = regions[idx];
                    let mut pages = Vec::new();
                    if since < now {
                        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
                        j.written.range_since_into(first, last, since, &mut pages);
                    }
                    results[idx] = Some((now, pages, true));
                }
            }
        } else {
            for (pos, &idx) in to_guard.iter().enumerate() {
                if ok_mask[pos] {
                    results[idx] = Some((now, Vec::new(), true));
                }
            }
        }
    }
    if is_light && !guarded_ranges.is_empty() {
        let pub_t0 = std::time::Instant::now();
        publish_ranges(&guarded_ranges);
        VK_BATCH_STATS[2].fetch_add(
            pub_t0.elapsed().as_micros() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    crate::heap_hooks::tell_watch();
    let mut nwg = 0u64;
    for (pos, &idx) in to_guard.iter().enumerate() {
        if ok_mask[pos]
            && let Some(entry) = results[idx].as_mut()
        {
            let (start, end, _) = regions[idx];
            let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
            entry.2 = !(is_light && PUBLISHED.all(first, last) && !BESIDE.any(first, last));
            if was_guarded[pos] && entry.2 {
                nwg += 1;
            }
        }
    }
    if nwg > 0 {
        VK_BATCH_STATS[3].fetch_add(nwg, std::sync::atomic::Ordering::Relaxed);
    }
    results
}

/// Batched direct `GetWriteWatch` query for write-watched `MEM_PRIVATE` regions,
/// preserving 4 KiB sub-page dirty bitmasks (`parts: u16`) and never calling `guard_batch`
/// or `is_view`. Input tuples are `(alloc_base, start, end, since)`.
pub(crate) fn kernel_writes_batch_4k(
    regions: &[(usize, usize, usize, u64)],
) -> Vec<Option<(u64, Vec<(usize, u16)>)>> {
    let mut results: Vec<Option<(u64, Vec<(usize, u16)>)>> = vec![None; regions.len()];
    if regions.is_empty() {
        return results;
    }
    crate::heap_hooks::tell_watch();
    let mut tmp_pages: Vec<usize> = Vec::new();
    let mut need_hold: Vec<usize> = Vec::new();
    {
        let j = journal();
        for (idx, &(_ab, start, end, since)) in regions.iter().enumerate() {
            if start >= end {
                results[idx] = Some((since, Vec::new()));
                continue;
            }
            let (first, last) = (start / PAGE, end.div_ceil(PAGE));
            if ahead_holds(&j.ahead, first, last) {
                tmp_pages.clear();
                j.written.range_since_into(first, last, since, &mut tmp_pages);
                let out = tmp_pages
                    .iter()
                    .filter_map(|&pg| {
                        let parts = j.parts_since(pg, since);
                        (parts != 0).then_some((pg, parts))
                    })
                    .collect();
                results[idx] = Some((j.ahead_asked, out));
                continue;
            }
            if owned(first, last) {
                tmp_pages.clear();
                j.written.range_since_into(first, last, since, &mut tmp_pages);
                let out = tmp_pages
                    .iter()
                    .filter_map(|&pg| {
                        let parts = j.parts_since(pg, since);
                        (parts != 0).then_some((pg, parts))
                    })
                    .collect();
                results[idx] = Some((next_asking(), out));
                continue;
            }
            need_hold.push(idx);
        }
    }
    if need_hold.is_empty() {
        return results;
    }
    let page_ranges: Vec<(usize, usize)> = need_hold
        .iter()
        .map(|&idx| {
            let (_, start, end, _) = regions[idx];
            (start / PAGE, end.div_ceil(PAGE))
        })
        .collect();
    let _ranges = Askings::hold_or_all(merged(page_ranges));
    let mut to_ask: Vec<usize> = Vec::new();
    {
        let j = journal();
        for &idx in &need_hold {
            let (_, start, end, since) = regions[idx];
            let (first, last) = (start / PAGE, end.div_ceil(PAGE));
            if ahead_holds(&j.ahead, first, last) {
                tmp_pages.clear();
                j.written.range_since_into(first, last, since, &mut tmp_pages);
                let out = tmp_pages
                    .iter()
                    .filter_map(|&pg| {
                        let parts = j.parts_since(pg, since);
                        (parts != 0).then_some((pg, parts))
                    })
                    .collect();
                results[idx] = Some((j.ahead_asked, out));
            } else {
                to_ask.push(idx);
            }
        }
    }
    if to_ask.is_empty() {
        return results;
    }
    let mut items: Vec<(usize, usize, usize, usize)> = to_ask
        .iter()
        .map(|&idx| {
            let (ab, start, end, _) = regions[idx];
            (ab, start / PAGE, end.div_ceil(PAGE), idx)
        })
        .collect();
    items.sort_unstable();
    let mut runs: Vec<(usize, usize, Vec<usize>)> = Vec::with_capacity(items.len());
    let mut i = 0usize;
    while i < items.len() {
        let (ab, run_first, mut run_last, idx) = items[i];
        let mut members = vec![idx];
        let mut k = i + 1;
        if ab != 0 {
            while k < items.len()
                && items[k].0 == ab
                && items[k].1 <= run_last + AHEAD_GAP
                && run_last.max(items[k].2) - run_first <= AHEAD_MAX
            {
                run_last = run_last.max(items[k].2);
                members.push(items[k].3);
                k += 1;
            }
        }
        runs.push((run_first, run_last, members));
        i = k;
    }
    let mut ok_mask = vec![false; regions.len()];
    let mut all_written: Vec<(usize, u16)> = Vec::new();
    let mut kw_us = 0u64;
    let mut kw_calls = 0u64;
    for (run_first, run_last, members) in runs {
        let kw_t0 = std::time::Instant::now();
        let kw = kernel_written(run_first, run_last);
        kw_us += kw_t0.elapsed().as_micros() as u64;
        kw_calls += 1;
        match kw {
            Some(pairs) => {
                for &idx in &members {
                    ok_mask[idx] = true;
                }
                all_written.extend(pairs);
            }
            None if members.len() > 1 => {
                for &idx in &members {
                    let (_, start, end, _) = regions[idx];
                    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
                    let t0 = std::time::Instant::now();
                    let sub = kernel_written(first, last);
                    kw_us += t0.elapsed().as_micros() as u64;
                    kw_calls += 1;
                    if let Some(pairs) = sub {
                        ok_mask[idx] = true;
                        all_written.extend(pairs);
                    }
                }
            }
            None => {}
        }
    }
    if kw_us > 0 {
        VK_BATCH_STATS[1].fetch_add(kw_us, std::sync::atomic::Ordering::Relaxed);
    }
    if kw_calls > 0 {
        VK_BATCH_STATS[4].fetch_add(kw_calls, std::sync::atomic::Ordering::Relaxed);
    }
    if !all_written.is_empty() {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in &all_written {
            j.note(page, parts, now);
        }
        for &idx in &to_ask {
            if ok_mask[idx] {
                let (_, start, end, since) = regions[idx];
                let (first, last) = (start / PAGE, end.div_ceil(PAGE));
                tmp_pages.clear();
                j.written.range_since_into(first, last, since, &mut tmp_pages);
                let out = tmp_pages
                    .iter()
                    .filter_map(|&pg| {
                        let parts = j.parts_since(pg, since);
                        (parts != 0).then_some((pg, parts))
                    })
                    .collect();
                results[idx] = Some((now, out));
            }
        }
    } else {
        let j = journal();
        let now = next_asking();
        for &idx in &to_ask {
            if ok_mask[idx] {
                let (_, start, end, since) = regions[idx];
                let (first, last) = (start / PAGE, end.div_ceil(PAGE));
                tmp_pages.clear();
                j.written.range_since_into(first, last, since, &mut tmp_pages);
                let out = tmp_pages
                    .iter()
                    .filter_map(|&pg| {
                        let parts = j.parts_since(pg, since);
                        (parts != 0).then_some((pg, parts))
                    })
                    .collect();
                results[idx] = Some((now, out));
            }
        }
    }
    results
}

const UNPUB_RING_LEN: usize = 8192;
static UNPUB_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static UNPUB_RING: [std::sync::atomic::AtomicU64; UNPUB_RING_LEN] =
    [const { std::sync::atomic::AtomicU64::new(0) }; UNPUB_RING_LEN];

/// Wait-free, VEH-signal-safe ring record of blocks leaving `PUBLISHED` (or entering `BESIDE`).
/// `usize::MAX` (or `block >= 0x8000_0000`) encodes the bit-31 overflow sentinel.
#[inline]
fn record_unpub_block(block: usize) {
    let seq = UNPUB_SEQ.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    let low = if block < 0x8000_0000 {
        block as u64
    } else {
        0x8000_0000u64
    };
    let tag = ((seq.wrapping_add(1) as u32) as u64) << 32;
    UNPUB_RING[(seq as usize) & (UNPUB_RING_LEN - 1)]
        .store(tag | low, std::sync::atomic::Ordering::Release);
}

/// Returns monotonic maximum asking recorded in `Written`.
#[inline]
pub(crate) fn written_max_w() -> u64 {
    WRITTEN_MAX_W.load(std::sync::atomic::Ordering::Acquire)
}

/// Drains blocks that became unpublished (`PUBLISHED` cleared or `BESIDE` set) since `since`.
/// Returns `(new_seq, true)` if exact, or `(new_seq, false)` on wrap / overflow sentinel.
pub(crate) fn drain_unpub_blocks_since(since: u64, out: &mut Vec<usize>) -> (u64, bool) {
    use std::sync::atomic::Ordering::Acquire;
    crate::heap_hooks::tell_watch();
    out.clear();
    let head = UNPUB_SEQ.load(Acquire);
    if head == since {
        return (head, true);
    }
    if head.saturating_sub(since) >= (UNPUB_RING_LEN as u64 - 64) {
        return (head, false);
    }
    for s in since..head {
        let slot = &UNPUB_RING[(s as usize) & (UNPUB_RING_LEN - 1)];
        let want_tag = s.wrapping_add(1) as u32;
        let mut val = slot.load(Acquire);
        if (val >> 32) as u32 != want_tag {
            for _ in 0..32 {
                std::hint::spin_loop();
                val = slot.load(Acquire);
                if (val >> 32) as u32 == want_tag {
                    break;
                }
            }
            if (val >> 32) as u32 != want_tag {
                return (UNPUB_SEQ.load(Acquire), false);
            }
        }
        if (val & 0x8000_0000) != 0 {
            return (UNPUB_SEQ.load(Acquire), false);
        }
        out.push((val & 0x7FFF_FFFF) as usize);
    }
    if UNPUB_SEQ.load(Acquire).saturating_sub(since) >= UNPUB_RING_LEN as u64 {
        return (UNPUB_SEQ.load(Acquire), false);
    }
    (head, true)
}

/// Collects all written page indices across the entire `Written` journal with `write > since`,
/// sorted ascending, and returns `(new_max_w, new_max_w)`. Skips 32 MiB pieces whose `max_w <= since`.
pub(crate) fn dirty_pages_since(since: u64, out: &mut Vec<usize>) -> u64 {
    crate::heap_hooks::tell_watch();
    out.clear();
    let j = journal();
    if since > 0 && j.written.max_w <= since {
        return j.written.max_w;
    }
    for (&piece, (p_max, words)) in &j.written.pieces {
        if since > 0 && *p_max <= since {
            continue;
        }
        let base = piece * Written::PAGES;
        for (at, &write) in words.iter().enumerate() {
            if write > since {
                out.push(base + at);
            }
        }
    }
    out.sort_unstable();
    j.written.max_w
}

/// Appends all written 64 KiB page indices in each `(start, end, since)` range with
/// `write > since` under a single `JOURNAL` read lock.
#[cfg(feature = "vulkan")]
pub(crate) fn range_dirty_pages_since(ranges: &[(usize, usize, u64)], out: &mut Vec<usize>) {
    if ranges.is_empty() {
        return;
    }
    crate::heap_hooks::tell_watch();
    let j = journal();
    for &(start, end, since) in ranges {
        if start >= end {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        j.written.range_since_into(first, last, since, out);
    }
}

/// Race-free batch fast-path for checking many `[base, end)` regions at once:
/// calls `heap_hooks::tell_watch()` ONCE, classifies regions lock-free into published vs
/// `need_watch`, takes ONE `JOURNAL` read lock for all published regions using strictly each
/// region's own `last_asking`, and returns `(updated, need_watch_indices)` where `updated`
/// contains ONLY regions with newly written pages (`(idx, new_asking, pages)`).
#[allow(dead_code)]
pub(crate) fn scan_published_batch(
    regions: &[(usize, usize, u64)],
) -> (Vec<(usize, u64, Vec<usize>)>, Vec<usize>) {
    crate::heap_hooks::tell_watch();
    let is_light = light();
    let mut updated: Vec<(usize, u64, Vec<usize>)> = Vec::new();
    let mut need_watch: Vec<usize> = Vec::new();
    let mut pub_indices: Vec<usize> = Vec::new();
    for (idx, &(base, end, last_asking)) in regions.iter().enumerate() {
        let (first, last) = (base / BLOCK, end.div_ceil(BLOCK));
        if is_light && last_asking > 0 && PUBLISHED.all(first, last) && !BESIDE.any(first, last) {
            pub_indices.push(idx);
        } else {
            need_watch.push(idx);
        }
    }
    if !pub_indices.is_empty() {
        let j = journal();
        let mut pages = Vec::new();
        for &idx in &pub_indices {
            let (base, end, last_asking) = regions[idx];
            let (first, last) = (base / PAGE, end.div_ceil(PAGE));
            j.written.range_since_into(first, last, last_asking, &mut pages);
            if !pages.is_empty() {
                updated.push((idx, next_asking(), std::mem::take(&mut pages)));
            }
        }
    }
    (updated, need_watch)
}

/// Whether nothing in `[start, end)` was written since its pages were copied
/// (`copied_at`, from page `base` on), lock-free and without allocating: skips
/// [`JOURNAL`] entirely when `published(start, end)` is true, otherwise borrows `j.ahead`
/// without cloning.
pub(crate) fn nothing_new_single(
    start: usize,
    end: usize,
    base: usize,
    copied_at: &[std::sync::atomic::AtomicU64],
    ranged: u64,
) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let known = published(start, end);
    #[cfg(feature = "diagnostics")]
    if known {
        crate::faultbook::note(crate::faultbook::What::Known, first, last, 1);
    }
    let known = known || owned(first, last);
    if !known && !ahead_holds(&journal().ahead, first, last) {
        return false;
    }
    let Some(taken) = first.checked_sub(base).and_then(|from| copied_at.get(from..last - base)) else {
        return false;
    };
    WRITTEN_EPOCHS.all_within(first, last, taken, ranged)
}

impl Tracked {
    /// Fast check for whether the entire tracked range is published and has no
    /// journal writes newer than the last full `take(start, end)`.
    pub(crate) fn is_clean(&self) -> bool {
        let since = self.last_full_w.load(std::sync::atomic::Ordering::Acquire);
        if since == u64::MAX {
            return false;
        }
        if !published(self.start, self.end) {
            return false;
        }
        if since >= WRITTEN_MAX_W.load(std::sync::atomic::Ordering::Acquire) {
            return true;
        }
        let (first, last) = (self.start / PAGE, self.end.div_ceil(PAGE));
        !journal().written.any_since(first, last, since)
    }

    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, true) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut new: Vec<(usize, u64)> = Vec::new();
        let mut max_w = 0u64;
        for (page, write) in pages {
            max_w = max_w.max(write);
            let last = seen.get(&page).copied();
            if last.is_some_and(|last| last >= write) || (page * PAGE).max(from) >= ((page + 1) * PAGE).min(to) {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from
                && ((page + 1) * PAGE).min(self.end) <= to
            {
                seen.insert(page, write);
            }
            new.push((page, last.unwrap_or(0)));
        }
        if from == self.start && to == self.end {
            self.last_full_w.store(max_w, std::sync::atomic::Ordering::Release);
        }
        // Of a page taken before, the parts written since, where they are
        // known (`VICTORY_TAKE_PARTS=0`: the page).
        let parts = if crate::toggled!("VICTORY_TAKE_PARTS") { parts_written(&new) } else { vec![WHOLE; new.len()] };
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (&(page, last), &parts) in new.iter().zip(&parts) {
            let mut parts = if last == 0 { WHOLE } else { parts };
            while parts != 0 {
                let first = parts.trailing_zeros() as usize;
                let past = first + (!(parts >> first)).trailing_zeros() as usize;
                parts &= if past >= PARTS { 0 } else { u16::MAX << past };
                let (start, end) = ((page * PAGE + first * KERNEL_PAGE).max(from), (page * PAGE + past.min(PARTS) * KERNEL_PAGE).min(to));
                if start >= end {
                    continue;
                }
                match ranges.last_mut() {
                    Some((_, last)) if *last == start => *last = end,
                    _ => ranges.push((start, end)),
                }
            }
        }
        ranges
    }
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// Whether the refreshes of host copies go the light way
/// (`VICTORY_LIGHT_REFRESH=0`: as before): view memory nothing wrote since
/// it was last asked about is known by its bits ([`PUBLISHED`]), a copy
/// nothing of whose range changed is told so before any thread is woken
/// for it (`crate::host`, `Shadow::nothing_new`), and the ends of a range,
/// pages the range holds in part, are not copied again at every refresh
/// (`Shadow::copy_stale`).
///
/// A frame asked about view memory some 1,500 times, for nearly all of it
/// to hear that nothing was written, on up to seven threads at once, each
/// asking under the guards' one lock and behind [`ASKING`]'s: 94 ms a frame
/// of all threads' time (run record-1), most of it waiting.
pub(crate) fn light() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIGHT_REFRESH").is_none_or(|v| v != "0"))
}

/// A bit per block of the address space, in pieces made when first needed
/// and never let go. `track_mode`: 0 = untracked, 1 = track clears (`PUBLISHED`), 2 = track sets (`BESIDE`).
struct Bits(
    [std::sync::atomic::AtomicPtr<BitsPiece>; Bits::PIECES],
    u8,
);

/// The bits of 4 GiB.
type BitsPiece = [std::sync::atomic::AtomicU64; Bits::WORDS];

impl Bits {
    const WORDS: usize = 1 << 10;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 15;

    const fn new() -> Bits {
        Self::new_tracked(0)
    }

    const fn new_tracked(track_mode: u8) -> Bits {
        Bits(
            [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Bits::PIECES],
            track_mode,
        )
    }

    fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let piece = self.0.get(word / Bits::WORDS)?.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null, or a piece made by `set`, which is never freed.
        unsafe { piece.as_ref() }
    }

    fn set(&self, block: usize) {
        self.swap_on(block);
    }

    /// Sets it; whether it was set already (so too of a block outside the
    /// address space, which has no bit).
    fn swap_on(&self, block: usize) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let Some(place) = self.0.get(word / Bits::WORDS) else {
            return true;
        };
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        let bit = 1 << (block % 64);
        let had = self
            .piece(word)
            .is_none_or(|piece| piece[word % Bits::WORDS].fetch_or(bit, SeqCst) & bit != 0);
        if !had && self.1 == 2 {
            record_unpub_block(block);
        }
        had
    }

    /// Sixty-four of them.
    fn word(&self, word: usize) -> u64 {
        self.piece(word).map_or(0, |piece| piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst))
    }

    /// Whether it was set, and is no more.
    fn take(&self, block: usize) -> bool {
        self.any(block, block + 1) && {
            let (word, bit) = (block / 64, 1 << (block % 64));
            let took = self
                .piece(word)
                .is_some_and(|piece| piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0);
            if took && self.1 == 1 {
                record_unpub_block(block);
            }
            took
        }
    }

    fn clear(&self, block: usize) {
        let word = block / 64;
        if let Some(piece) = self.piece(word) {
            let bit = 1 << (block % 64);
            // Ahead of the protection's change, and seen by whoever the
            // writer tells of its write.
            if piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0
                && self.1 == 1
            {
                record_unpub_block(block);
            }
        }
    }

    /// Clears those of `[first, last)`.
    fn clear_all(&self, first: usize, last: usize) {
        // (No bit past the address space's end.)
        let last = last.min(Bits::PIECES * Bits::WORDS * 64);
        let mut block = first;
        let mut recorded_overflow = false;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    let prev = piece[word % Bits::WORDS].fetch_and(!mask, std::sync::atomic::Ordering::SeqCst);
                    let cleared = prev & mask;
                    if self.1 == 1 && cleared != 0 {
                        if last - first <= 64 {
                            let mut bits = cleared;
                            while bits != 0 {
                                let bit_idx = bits.trailing_zeros() as usize;
                                record_unpub_block(word * 64 + bit_idx);
                                bits &= bits - 1;
                            }
                        } else if !recorded_overflow {
                            record_unpub_block(usize::MAX);
                            recorded_overflow = true;
                        }
                    }
                    block = until;
                }
                // None of the piece's.
                None => block = (word / Bits::WORDS + 1) * Bits::WORDS * 64,
            }
        }
    }

    /// Whether a bit of `[first, last)` is set.
    fn any(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst) & mask != 0 {
                        return true;
                    }
                    block = until;
                }
                // None of the piece's.
                None => block = (word / Bits::WORDS + 1) * Bits::WORDS * 64,
            }
        }
        false
    }

    /// Whether the bits of all of `[first, last)` are set (not so of none).
    fn all(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let Some(piece) = self.piece(word) else {
                return false;
            };
            if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::Acquire) & mask != mask {
                return false;
            }
            block = until;
        }
        first < last
    }
}

/// The blocks that are read-only by our hand, not written since, and of
/// which the journal holds every write from before that: for those, what
/// [`writes`] answers is in the journal, and neither the kernel, nor the
/// guards' lock, nor [`ASKING`] need be asked.
///
/// Why that is so: a block's bit is set under the guards' lock while the
/// block is clean, by the asking that made it clean, after that asking noted
/// in the journal what it found ([`publish`]). It is cleared under the same
/// lock, before the block becomes writable again ([`open`]) or is forgotten
/// ([`title_memory_remapped`]). So while the bit is set nothing can have
/// written the block through this address, and who sees the bit and looks
/// at the journal after that finds every earlier write in it. A write that
/// comes while the bit is looked at is no different from one that comes just
/// after an asking: the next asking finds the block open.
///
/// So too for the blocks of placeholders that were copied as zeros
/// (`Guards::held`): nothing can be there before the runtime maps it, and
/// it tells of that ([`title_memory_remapped`]) before the title is.
static PUBLISHED: Bits = Bits::new_tracked(1);

/// The blocks read-only by our hand, or about to be: set under the guards'
/// lock ahead of the protection, cleared under it when the block is open
/// again. Who finds none set has no guard to open and need not wait for the
/// lock ([`writing`]): some 700 pieces a frame are landed in memory that is
/// no view.
static PROTECTED: Bits = Bits::new();

/// The blocks confirmed to be guardable `MEM_MAPPED` (or soft) views, mirrored 1:1 with
/// `Guards::known_view` under the guards' lock. Set when a block is guarded
/// (`protect_here_as` / `protect_alias`), kept across write faults so `guard_batch` skips
/// `guards_timed()` + `is_view()` `VirtualQuery` on every faulted view block, and cleared
/// on every unmap/remap/free/allocation (`title_memory_changed`, `title_memory_freed`,
/// `title_memory_allocated`) so a freed VA reallocated as `MEM_PRIVATE` never carries a
/// stale bit.
static KNOWN_VIEW: Bits = Bits::new();

/// Lock-free mirror of [`Guards::absent`]: set under `&mut Guards` when a block is
/// confirmed to be an uncommitted hole (never set on soft views) and cleared on every
/// map, allocation, remap, free, kernel write, or successful protection. Used by
/// `vulkan_bridge` to fast-zero unmapped holes without triggering a VEH `SIGSEGV`.
static ABSENT: Bits = Bits::new();

/// Lock-free mirror of [`Guards::held`]: placeholder holes confirmed absent under
/// `known_holes()`. Cleared BEFORE `PUBLISHED.clear`/`take` on every removal and
/// set ONLY AFTER `g.held.insert(block)` while holding `&mut Guards`, matching
/// [`CLEAN_BITS`]'s strict conservative Dekker invariant so [`publish`] and
/// [`publish_ranges`] can operate 100% lock-free without stalling on `GUARDS`.
static HELD_BITS: Bits = Bits::new();

/// Blocks currently queued to `"victory-guard"` ([`protect_later_batch`]) for
/// asynchronous re-protection under `VICTORY_GUARD_LATER=1`. Used purely to deduplicate
/// `LATER` queue pushes so consecutive submits never flood `"victory-guard"` with the
/// same blocks; NEVER suppresses reporting a block as `written` while unguarded.
/// Cleared under `GUARDS` lock right before `VirtualProtect` in `"victory-guard"`.
static PENDING_GUARD: Bits = Bits::new();

/// Lock-free check for whether 64 KiB `block` is currently known to be an uncommitted
/// hole (`Guards::absent` mirror). Never returns `true` for committed, allocated,
/// remapped, or soft-view blocks.
#[cfg(feature = "vulkan")]
#[inline]
pub(crate) fn is_absent_block(block: usize) -> bool {
    ABSENT.any(block, block + 1)
}

/// Lock-free check whether every 64 KiB block overlapping `[at, at + len)` is currently
/// marked absent in [`ABSENT`] (`Guards::absent` mirror). Returns `false` for empty or
/// overflowing ranges, or if any overlapping block is not known absent (never returns
/// `true` for committed, allocated, remapped, or soft-view blocks).
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
#[inline]
pub(crate) fn is_range_all_absent(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let Some(end) = at.checked_add(len) else {
        return false;
    };
    let first = at / BLOCK;
    let last = end.div_ceil(BLOCK);
    first < last && ABSENT.all(first, last)
}

/// Lock-free conservative bitset of 64 KiB blocks confirmed to be in `g.clean`
/// AND `g.protected`, covered across all aliases, and NOT in `BESIDE`,
/// `OPENING`, or `TOLD`.
///
/// STRICT CONSERVATIVE INVARIANT:
/// - Cleared BEFORE opening, unguarding, removing from `g.clean`, or marking
///   `BESIDE` / `OPENING` / `TOLD`.
/// - Set ONLY AFTER `VirtualProtect` and alias `cover()` succeed and the block
///   is committed to `g.clean`, followed by a post-set re-check against
///   concurrent lock-free faults/beside writes.
/// - False negatives (`false` when actually clean) are always safe; false
///   positives are forbidden.
static CLEAN_BITS: Bits = Bits::new();

/// Publishes `CLEAN_BITS` for `[from, to)` after both `VirtualProtect` and
/// alias `cover()` have committed `g.clean`. Retracts any bit if a concurrent
/// lock-free fault (`OPENING`/`TOLD`) or `put_beside` (`BESIDE`) raced.
fn publish_clean_bits(g: &Guards, from: usize, to: usize) {
    for block in from..to {
        if g.clean.contains(block)
            && g.protected.contains(block)
            && !BESIDE.any(block, block + 1)
            && !unsettled(block, block + 1)
        {
            CLEAN_BITS.set(block);
            if BESIDE.any(block, block + 1) || unsettled(block, block + 1) {
                CLEAN_BITS.clear(block);
            }
        } else {
            CLEAN_BITS.clear(block);
        }
    }
}

/// Lock-free check whether every 64 KiB block overlapping `[va, va + len)` is
/// definitely guarded and clean (`CLEAN_BITS` set and NOT in `BESIDE`,
/// `OPENING`, or `TOLD`). Returns `false` for empty ranges, overflow, or any
/// address outside the bitset range.
#[inline]
pub fn all_blocks_clean(va: u64, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let Ok(start) = usize::try_from(va) else {
        return false;
    };
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let first = start / BLOCK;
    let last = end.div_ceil(BLOCK);
    let max_blocks = Bits::PIECES * Bits::WORDS * 64;
    if first >= last || last > max_blocks {
        return false;
    }
    crate::heap_hooks::tell_watch();
    CLEAN_BITS.all(first, last)
        && !BESIDE.any(first, last)
        && !OPENING.any(first, last)
        && !TOLD.any(first, last)
}

/// Lock-free check whether `[va, va + len)` is published, completely clean
/// (`all_blocks_clean`), non-aliased, and has had zero journal writes in its
/// 1 MiB buckets since `since`. Safe for texture refresh shortcuts without
/// taking `JOURNAL` or `GUARDS` locks.
#[inline]
pub(crate) fn range_clean_unwritten_since(va: u64, len: usize, since: u64) -> bool {
    if since == 0 || len == 0 || !light() {
        return false;
    }
    let Ok(start) = usize::try_from(va) else {
        return false;
    };
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let first = start / BLOCK;
    let last = end.div_ceil(BLOCK);
    let max_blocks = Bits::PIECES * Bits::WORDS * 64;
    if first >= last || last > max_blocks {
        return false;
    }
    crate::heap_hooks::tell_watch();
    !ALIASED.any(first, last)
        && CLEAN_BITS.all(first, last)
        && PUBLISHED.all(first, last)
        && !BESIDE.any(first, last)
        && !OPENING.any(first, last)
        && !TOLD.any(first, last)
        && written_buckets_clean_since(first, last, since)
}

/// Lock-free check whether any 64 KiB block in `[start, end)` is tracked as aliased.
#[inline]
pub(crate) fn is_aliased(start: usize, end: usize) -> bool {
    if start >= end {
        return false;
    }
    ALIASED.any(start / BLOCK, end.div_ceil(BLOCK))
}

/// The blocks the title's bytes were put in beside their guards
/// ([`put_beside`]) and that no asking has told as written since. Such a
/// block is as it was else: read-only, clean, and an asking that finds its
/// bit here takes the bit and tells it as written.
///
/// The bit is set when the bytes are in, at every view of the page, and
/// [`PUBLISHED`]'s is cleared after that. So an asking either finds the bit
/// or came before the title's thread went on from its write; and who takes
/// the bit reads the bytes after.
///
/// A write fault that opens a block without the guards' lock
/// ([`open_unlocked`]) sets it as well, for the block and for every other
/// view of its page, before the block can be written: those are told as
/// written by the next asking that finds them, as these are, whatever the
/// guards' notes of them still say. A change of what the address shows
/// ([`title_memory_remapped`], [`title_memory_unmapping`]) forgets the bit:
/// the block is told as written then anyway.
static BESIDE: Bits = Bits::new_tracked(2);

/// The blocks a write fault is opening, or has opened, without the guards'
/// lock ([`open_unlocked`]), until the next holder of the lock has brought
/// the guards' notes of them up to date ([`settle`]); the fault that sets a
/// block's bit owns it, and a fault that finds it set goes the locked way.
/// Such a block is told as written at every asking and left as it is: it is
/// not made read-only, nor noted clean or published, nor counted read-only
/// for another view of its page ([`protect_alias`]).
///
/// Why no write is missed: the fault sets this bit and [`BESIDE`]'s, and
/// clears [`PUBLISHED`]'s, all before the block is writable. Until the notes
/// are settled the guards may still have the block read-only and clean: who
/// relies on those notes under the lock (an asking, [`publish`], a guard of
/// another view) looks at this bit first, and who notes the block published
/// looks at it after, and takes the note back if it is set, as for
/// `BESIDE`. Whoever asks by the bits alone finds `PUBLISHED`'s cleared or
/// `BESIDE`'s set, as for bytes put in beside the guard. The fault is
/// settled under the lock by whoever takes it next, before anything else
/// (`guards`): a write the title makes after the fault, and before it asks
/// for anything to be taken, is in the guards' notes when the asking is.
static OPENING: Bits = Bits::new();

/// Of the blocks in [`OPENING`], those whose protection the fault has
/// changed: read-write from here until the fault is settled (nothing makes a
/// block of `OPENING` read-only). Set after the change, cleared by
/// [`settle`] before `OPENING`'s bit is.
///
/// For the other faults on the same block: they waited for it by asking
/// Windows whether the address was writable (`VirtualQuery`), which in a
/// cutscene took 0.3 to 0.4 ms a call on the title's threads, 35 to 46 calls
/// a frame, 11 to 15 ms a frame (`readmet3xt-lab/foxhound` timelines opt8
/// tl.55 and tl.70: the query waits for the address space lock behind the
/// opening fault's change of protection). The bit answers it.
///
/// Ported from `readmet3xt-lab/foxhound` commit `4349ab56` (GPL-3.0-or-later).
static OPEN_DONE: Bits = Bits::new();

/// Whether a write fault that waits for another's opening of its block, or
/// finds the block guarded no more, asks Windows whether the address is
/// writable before the write is made again (`VICTORY_FAULT_ASK=1`: as
/// before; off by default: [`OPEN_DONE`] and [`again`]).
fn fault_asks() -> bool {
    crate::asked_for!("VICTORY_FAULT_ASK")
}

thread_local! {
    /// The address this thread's last write fault was sent back to without
    /// a question to Windows ([`again`]), how often in a row, and when last.
    static AGAIN: std::cell::Cell<(usize, u32, Option<std::time::Instant>)> =
        const { std::cell::Cell::new((0, 0, None)) };
}

/// Whether this thread's write to `at`, which faulted, is made again with no
/// question asked: the block is open by what our bits say, so the write goes
/// through. `most` times in a row for one address (each within a millisecond
/// of the one before); after that `false`, and the caller asks Windows, as
/// before: what is read-only for another reason than ours faults `most`
/// times more and is then looked at as it always was.
fn again(at: usize, most: u32) -> bool {
    again_at(at, most, std::time::Instant::now())
}

fn again_at(at: usize, most: u32, now: std::time::Instant) -> bool {
    const NEAR: std::time::Duration = std::time::Duration::from_millis(1);
    let (last, times, when) = AGAIN.get();
    let recent = last == at && when.is_some_and(|w| now.saturating_duration_since(w) < NEAR);
    let times = if recent { times } else { 0 };
    if times >= most {
        AGAIN.set((at, times, Some(now)));
        return false;
    }
    AGAIN.set((at, times + 1, Some(now)));
    true
}

/// The other views of the pages of the blocks in [`OPENING`]: written by way
/// of a view a fault opened, and read-only still. Told as written at every
/// asking, and not noted clean or published, until the fault is settled,
/// which takes their clean notes.
static TOLD: Bits = Bits::new();

/// The blocks in `Guards::aliased`, for a fault that takes no lock: one that
/// finds its block's bit here tells the other views of its page as written,
/// as [`open`] does; one that does not, opens its block alone. The bit is
/// set before [`protect_alias`] looks at [`OPENING`]'s, and a fault sets that
/// before it looks here: of a fault and a guard that counts the block
/// read-only for another view, one sees the other.
static ALIASED: Bits = Bits::new();

/// A block a write fault opened without the guards' lock, when, the other
/// views of its page it told as written ([`TOLD`]), and [`hot`] as the
/// faulting thread found it.
struct Opened {
    block: usize,
    at: std::time::Instant,
    others: Vec<usize>,
    hot: Option<std::time::Duration>,
    /// The fault made the block writable; false when another fault opened it
    /// and it was settled in between, so a newer guard must be kept.
    took: bool,
}

/// Those whose notes are not settled yet ([`settle`]), and how many.
static OPENED: Mutex<Vec<Opened>> = Mutex::new(Vec::new());
static TO_SETTLE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether a write fault opens a guarded block without the guards' lock
/// (`VICTORY_FAULT_UNLOCKED=1`; off unless asked for, or flipped while the
/// title runs by `VICTORY_AB`). Upstream turned it on by default (f5bde6b5);
/// ours stays off until a run of our refresh and write-watch path wins with
/// it (docs/upstream-pull-requests.md, #516).
///
/// Under the lock the title's threads waited for it more than they did
/// anything else in a fault: of 281 ms in the handler in 14 frames of play
/// (2,729 faults), 252 ms were waits for the guards' lock, up to 5 ms at a
/// time, most of them behind other faults that were waiting too, the rest
/// behind refreshes guarding; the faults themselves took 8 microseconds at
/// the median (timeline tl.190; tl.130 and tl2's tl.185 the same). Here the
/// fault changes the protection and the bits itself, and the guards' notes
/// of the block are brought up to date by the next holder of the lock
/// ([`settle`]); [`OPENING`] says why that misses nothing. A fault on a
/// block another thread is opening waits for that one (100 microseconds at
/// most), and one with every view of its page to open
/// (`VICTORY_OPEN_ONE_VIEW=0`) goes the locked way.
fn unlocked() -> bool {
    #[cfg(test)]
    if UNLOCKED_IN_TEST.get() {
        return true;
    }
    crate::asked_for!("VICTORY_FAULT_UNLOCKED")
}

#[cfg(test)]
thread_local! {
    /// [`unlocked`], for this thread's faults.
    static UNLOCKED_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Held by every test that maps, guards or asks about views of its own: the
/// guards, the views and the askings are global, so tests beside each other
/// see each other's. A view one test maps beside another's guarded block
/// makes that block be told as written again (a range a test expects clean
/// came back with its page), and one test's asking can take a write another
/// waits for. (After TaynanGT/Vice-Tay#246.) A test that runs others as part
/// of it (`faults_that_take_no_lock_tell_the_same`) holds it for them: on the
/// thread that holds it, it is not taken again.
#[cfg(test)]
pub(crate) fn one_view_test() -> ViewTest {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if VIEW_TEST_HELD.get() {
        return ViewTest(None);
    }
    let held = ONE.lock().unwrap_or_else(|e| e.into_inner());
    VIEW_TEST_HELD.set(true);
    ViewTest(Some(held))
}

#[cfg(test)]
thread_local! {
    /// Whether this thread holds [`one_view_test`]'s lock.
    static VIEW_TEST_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`one_view_test`]'s hold: the lock, unless this thread had it already.
#[cfg(test)]
pub(crate) struct ViewTest(Option<std::sync::MutexGuard<'static, ()>>);

#[cfg(test)]
impl Drop for ViewTest {
    fn drop(&mut self) {
        if self.0.take().is_some() {
            VIEW_TEST_HELD.set(false);
        }
    }
}

/// Diagnostics, since the last line: write faults opened under the lock,
/// nanoseconds waiting for it, nanoseconds holding it; opened without it,
/// nanoseconds of that; and those that went the locked way after all.
#[cfg(feature = "diagnostics")]
static FAULTS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Opens guarded block `block` for a write fault without the guards' lock
/// ([`unlocked`]); whether it is writable now. `false`: the caller opens it
/// under the lock, as before, with nothing changed here but what that does
/// again (another thread is opening it, every view is to be opened, or its
/// protection could not be changed).
fn open_unlocked(block: usize) -> bool {
    use std::sync::atomic::Ordering::{Relaxed, SeqCst};
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    if OPENING.swap_on(block) {
        return false;
    }
    CLEAN_BITS.clear(block);
    // (Looked at after the bit above is set: see `ALIASED`.)
    let others: Vec<usize> = if ALIASED.any(block, block + 1) {
        if !open_one_view() {
            // Nothing done yet: as if the bit had never been set.
            OPENING.clear(block);
            return false;
        }
        crate::inplace::pages_of(block * BLOCK).into_iter().map(|page| page / BLOCK).filter(|&other| other != block).collect()
    } else {
        Vec::new()
    };
    // All told as written before the first can be.
    for &other in &others {
        CLEAN_BITS.clear(other);
        TOLD.set(other);
        BESIDE.set(other);
    }
    BESIDE.set(block);
    for &other in &others {
        PUBLISHED.clear(other);
        crate::heap_hooks::note_unguarded_block(other);
    }
    PUBLISHED.clear(block);
    crate::heap_hooks::note_unguarded_block(block);
    put_count(block).store(0, Relaxed);
    let at = std::time::Instant::now();
    let mut old = 0;
    // SAFETY: a block we made read-only.
    let mut done = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) } != 0;
    // `base_prot(old) == PAGE_READWRITE`: another fault had already made it writable,
    // and this one found it so; a guard taken since must be kept.
    let mut took = !(done && base_prot(old) == PAGE_READWRITE);
    if done && !is_guardable_prot(old) {
        // Not what we left there (as in `unguard`): other memory's, which
        // keeps its protection.
        // SAFETY: as above.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
        done = false;
    } else if !done
        && let Some(saw_ro) = protect_partial_block(block, PAGE_READWRITE)
    {
        done = true;
        took = saw_ro;
    }
    if done {
        OPEN_DONE.set(block);
    }
    #[cfg(feature = "diagnostics")]
    let told = others.len();
    // After the protection: who settles it may let the block be guarded again.
    {
        let mut opened = OPENED.lock().unwrap_or_else(|e| e.into_inner());
        opened.push(Opened { block, at, others, hot: hot(), took });
        TO_SETTLE.store(opened.len(), SeqCst);
        if done {
            // Re-mark AFTER `TO_SETTLE` is visible (lock-free atomic!) so a
            // concurrent `heap_hooks::reguard()` that cleared `ANY_UNGUARDED`
            // while `block` was still `OPENING` cannot leave `ANY_UNGUARDED`
            // false for an unsettled shader-heap fault.
            crate::heap_hooks::note_unguarded_block(block);
            if let Some(last) = opened.last() {
                for &other in &last.others {
                    crate::heap_hooks::note_unguarded_block(other);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        tally(8, at.elapsed().as_nanos() as u64);
        if done {
            let ns = began.elapsed().as_nanos() as u64;
            FAULTS[3].fetch_add(1, Relaxed);
            FAULTS[4].fetch_add(ns, Relaxed);
            crate::faultbook::note(crate::faultbook::What::Unlocked, block, told, ns);
        }
    }
    done
}

/// Brings into the guards' notes the blocks faults opened without their lock
/// ([`open_unlocked`]): as [`open`] and [`unguard`] do for a block a write
/// fault opened, but for the protection, which is changed already. Done by
/// whoever takes the lock, before anything else ([`guards`]).
fn settle(g: &mut Guards) {
    use std::sync::atomic::Ordering::SeqCst;
    if TO_SETTLE.load(SeqCst) == 0 {
        return;
    }
    let opened = {
        let mut opened = OPENED.lock().unwrap_or_else(|e| e.into_inner());
        TO_SETTLE.store(0, SeqCst);
        std::mem::take(&mut *opened)
    };
    for Opened { block, at, mut others, hot, took } in opened {
        if !took {
            // Another fault opened this block and was settled in between, so
            // a guard taken since is still the one that owns the memory.
            // Leave it, its notes and PUBLISHED alone: clear only this
            // entry's bits, or `unsettled` would stay true for ever.
            for &other in &others {
                TOLD.clear(other);
            }
            OPEN_DONE.clear(block);
            OPENING.clear(block);
            continue;
        }
        if g.aliased.contains(block) {
            if others.is_empty() {
                // Guarded with its other views after the fault looked: they
                // were not clean then (one is made so only with every other
                // view read-only and none being opened), and are not now.
                others = crate::inplace::pages_of(block * BLOCK)
                    .into_iter()
                    .map(|page| page / BLOCK)
                    .filter(|&other| other != block)
                    .collect();
            }
            g.unalias(block);
        }
        for &other in &others {
            CLEAN_BITS.clear(other);
            g.clean.remove(other);
            PUBLISHED.clear(other);
            crate::heap_hooks::note_unguarded_block(other);
        }
        if g.protected.remove(block) {
            CLEAN_BITS.clear(block);
            g.clean.remove(block);
            PUBLISHED.clear(block);
            PROTECTED.clear(block);
            crate::heap_hooks::note_unguarded_block(block);
        }
        g.opened_at(block, at, hot);
        // (Another fault may have told the same views: they are not clean
        // now, and its own block keeps them so, `protect_alias`.)
        for &other in &others {
            TOLD.clear(other);
        }
        OPEN_DONE.clear(block);
        OPENING.clear(block);
    }
}

/// Whether a block of `[first, last)` is being opened by a fault without the
/// guards' lock, or is another view of such a block's page, and the guards'
/// notes of it are not settled yet.
fn unsettled(first: usize, last: usize) -> bool {
    OPENING.any(first, last) || TOLD.any(first, last)
}

/// How much was put into a block beside its guard since it was last told as
/// written (`crate::titlewrite::MOST`), by a few bits of its number.
static PUT: [std::sync::atomic::AtomicU32; 1 << 13] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 << 13];

fn put_count(block: usize) -> &'static std::sync::atomic::AtomicU32 {
    &PUT[block % PUT.len()]
}

/// Whether [`put_beside`] put it there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Beside {
    Done,
    /// The block has had its share.
    Full,
    /// Not guarded, or there is no other way to its page, or the runtime is
    /// changing a mapping.
    Cannot,
}

/// Whether a block of `[at, at + len)` is (or is about to be) read-only by
/// our hand. `len` is not 0.
#[inline]
pub(crate) fn guards_any(at: usize, len: usize) -> bool {
    PROTECTED.any(at / BLOCK, (at.saturating_add(len) - 1) / BLOCK + 1)
}

/// Whether every block of `[first, last)` is read-only by our hand AND has no
/// unsettled lock-free fault (`OPENING`) or alias write (`TOLD`) pending.
#[inline]
pub(crate) fn settled_guarded_all(first: usize, last: usize) -> bool {
    PROTECTED.all(first, last) && !OPENING.any(first, last) && !TOLD.any(first, last)
}

/// The title's bytes for a guarded block, put in by `put` at our own view of
/// the same page: it is given what to add to an address of the block (as by
/// `wrapping_add`). `weight`: how much of the block's share it is.
pub(crate) fn put_beside(block: usize, weight: u32, put: impl FnOnce(usize)) -> Beside {
    use std::sync::atomic::Ordering::Relaxed;
    // (Being opened by a fault that took no lock: guarded no more.)
    if !light() || !view_guard() || !PROTECTED.any(block, block + 1) || OPENING.any(block, block + 1) {
        return Beside::Cannot;
    }
    let count = put_count(block);
    if count.load(Relaxed) + weight > crate::titlewrite::MOST {
        return Beside::Full;
    }
    // No mapping changes until all is told: a view of the page that came
    // after the look at them would not be.
    let Some(_reading) = title_memory_reading_now() else {
        return Beside::Cannot;
    };
    let Some((page, shown)) = crate::inplace::beside_page(block * BLOCK) else {
        return Beside::Cannot;
    };
    for view in shown.iter().filter(|&&view| view != 0) {
        CLEAN_BITS.clear(view / BLOCK);
    }
    put(page.wrapping_sub(block * BLOCK));
    count.fetch_add(weight, Relaxed);
    for view in shown.iter().filter(|&&view| view != 0) {
        BESIDE.set(view / BLOCK);
    }
    for view in shown.iter().filter(|&&view| view != 0) {
        PUBLISHED.clear(view / BLOCK);
    }
    Beside::Done
}

/// A faulting store of the title's leaves `block` as it is: whether it may be
/// left out (until that has been so often, since the block was taken, that
/// the faults cost more than opening it).
pub(crate) fn nothing_put(block: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let count = put_count(block);
    count.load(Relaxed) < crate::titlewrite::MOST && count.fetch_add(1, Relaxed) < crate::titlewrite::MOST
}

/// Descriptor heap hooks (`crate::heap_hooks`): the 64 KiB block of title
/// memory at `at` was written through our own view of its page, with no
/// fault. It is told as written at every address the title shows the page
/// at, as [`put_beside`] tells it: the guard stays, the block is no longer
/// known by its bit, and the next asking takes it.
pub(crate) fn written_beside(at: usize) {
    let page = at / BLOCK * BLOCK;
    let mut views = crate::inplace::pages_of(page);
    if views.is_empty() {
        views.push(page);
    }
    for &view in &views {
        CLEAN_BITS.clear(view / BLOCK);
        BESIDE.set(view / BLOCK);
    }
    for view in views {
        PUBLISHED.clear(view / BLOCK);
    }
}

/// Descriptor heap hooks: the blocks of `[first, last)` that are neither
/// guarded nor known to be unmapped (memory that is to stay guarded, and was
/// opened by a change of mapping or by a write of ours).
pub(crate) fn unguarded(first: usize, last: usize) -> Vec<usize> {
    if first >= last {
        return Vec::new();
    }
    let g = guards();
    if first + 1 == last {
        return if !g.protected.contains(first) && !g.absent.contains(first) {
            vec![first]
        } else {
            Vec::new()
        };
    }
    (first..last)
        .filter(|&block| !g.protected.contains(block) && !g.absent.contains(block))
        .collect()
}

/// The title is about to write block by block around `at`: as by a fault.
pub(crate) fn opened_for_writing(at: usize) {
    let mut g = guards();
    if open(&mut g, at, at + 1) != 0 {
        g.opened(at / BLOCK);
    }
}

/// An asking made blocks of `pages` clean and noted them in the journal.
/// Lock-free using `CLEAN_BITS | HELD_BITS` + SeqCst Dekker re-check so
/// frame submits never stall waiting on `GUARDS` while `"victory-guard"`
/// runs `VirtualProtect` batches.
fn publish(pages: &[usize]) {
    for &page in pages {
        if (CLEAN_BITS.any(page, page + 1) || HELD_BITS.any(page, page + 1))
            && !BESIDE.any(page, page + 1)
            && !unsettled(page, page + 1)
        {
            PUBLISHED.set(page);
            // Dekker re-check (all `Bits` operations are `SeqCst`): every
            // invalidator clears `CLEAN_BITS`/`HELD_BITS` (or sets `BESIDE`/
            // `OPENING`/`TOLD`) BEFORE clearing `PUBLISHED`.
            if (!CLEAN_BITS.any(page, page + 1) && !HELD_BITS.any(page, page + 1))
                || BESIDE.any(page, page + 1)
                || unsettled(page, page + 1)
            {
                PUBLISHED.clear(page);
            }
        }
    }
}

/// An asking verified or made clean blocks in each `[first, last)` range
/// and noted any written pages in the journal.
/// Lock-free word-granular scan over `!PUBLISHED & (CLEAN_BITS | HELD_BITS)`
/// with SeqCst Dekker re-check (eliminates 4.5–6.0 ms/frame `GUARDS` mutex
/// stalls when `VICTORY_GUARD_LATER=1` has `PENDING_GUARD`/resting ranges).
fn publish_ranges(ranges: &[(usize, usize)]) {
    for &(first, last) in ranges {
        for word in first / 64..last.div_ceil(64) {
            let cand = !PUBLISHED.word(word)
                & (CLEAN_BITS.word(word) | HELD_BITS.word(word))
                & in_word(word * 64, first, last);
            if cand == 0 {
                continue;
            }
            for bit in BitsOf(cand) {
                let page = word * 64 + bit;
                if !BESIDE.any(page, page + 1) && !unsettled(page, page + 1) {
                    PUBLISHED.set(page);
                    if (!CLEAN_BITS.any(page, page + 1) && !HELD_BITS.any(page, page + 1))
                        || BESIDE.any(page, page + 1)
                        || unsettled(page, page + 1)
                    {
                        PUBLISHED.clear(page);
                    }
                }
            }
        }
    }
}

/// Whether placeholders are known for what they are (`VICTORY_KNOWN_HOLES=0`:
/// every hole is looked at at every asking, as before).
///
/// Most ranges asked about have holes, reservations the title maps its pages
/// into as it streams (231,000 regions, 1,125 of a frame's 1,530 asked view
/// ranges, run next1-1). Such a range was never known whole: each asking put
/// a question to Windows for each of its holes, under the guards' lock, and
/// 111 ms a frame of all threads' time went into waiting for that lock.
fn known_holes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KNOWN_HOLES").is_none_or(|v| v != "0") && light())
}

/// Whether `block` lies in a placeholder: a reservation in which pages come
/// to be only by mapping a view (or an allocation) in its place, which an
/// ordinary commit cannot do.
fn placeholder(block: usize) -> bool {
    /// `MEMORY_REGION_INFORMATION` (ntddk).
    #[repr(C)]
    #[derive(Default)]
    struct Region {
        allocation_base: usize,
        allocation_protect: u32,
        region_type: u32,
        region_size: usize,
        commit_size: usize,
        partition_id: usize,
        node_preference: usize,
    }
    #[link(name = "ntdll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn NtQueryVirtualMemory(
            process: *mut std::ffi::c_void,
            at: *const std::ffi::c_void,
            class: u32,
            out: *mut std::ffi::c_void,
            len: usize,
            returned: *mut usize,
        ) -> i32;
    }
    // (Class 3 answers with the kind of memory in that word, not the flags.)
    const MEMORY_REGION_INFORMATION_EX: u32 = 7;
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    // `STATUS_INVALID_INFO_CLASS`: a host that does not know the class
    // (Wine and Proton). There the runtime's own placeholders tell
    // ([`title_placeholder_reserved`]); else no hole was ever known and each
    // asking put a question to the host for each of them (16,000 a frame
    // under the guards' lock on Proton, 50 ms a frame of all threads' time
    // waiting for it).
    const STATUS_INVALID_INFO_CLASS: i32 = 0xC000_0003_u32 as i32;
    static UNKNOWN_CLASS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if UNKNOWN_CLASS.load(std::sync::atomic::Ordering::Relaxed) {
        return reserved_placeholder(block);
    }
    let mut region = Region::default();
    // SAFETY: the answer's room and its size.
    let status = unsafe {
        NtQueryVirtualMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            (block * BLOCK) as *const _,
            MEMORY_REGION_INFORMATION_EX,
            (&raw mut region).cast(),
            size_of::<Region>(),
            std::ptr::null_mut(),
        )
    };
    if status == STATUS_INVALID_INFO_CLASS {
        if !UNKNOWN_CLASS.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::info!(
                "the host does not tell placeholders (MemoryRegionInformationEx): the runtime's own reservations are taken instead"
            );
        }
        return reserved_placeholder(block);
    }
    status >= 0 && region.region_type & PLACEHOLDER_RESERVATION != 0
}

/// The title's placeholder reservations as the runtime made them: start to
/// end, in bytes. Asked only where the host cannot tell placeholders
/// ([`placeholder`]).
static PLACEHOLDERS: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

/// The runtime reserved `[at, at + len)` for the title as a placeholder,
/// into which pages come only by mapping a view (or an allocation) in its
/// place. Splitting it later keeps every part a placeholder.
pub fn title_placeholder_reserved(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    PLACEHOLDERS.lock().unwrap_or_else(|e| e.into_inner()).insert(at, at.saturating_add(len));
}

/// Whether `block` lies in a placeholder the runtime reserved.
fn reserved_placeholder(block: usize) -> bool {
    let at = block * BLOCK;
    let held = PLACEHOLDERS.lock().unwrap_or_else(|e| e.into_inner());
    held.range(..=at).next_back().is_some_and(|(_, &end)| at + BLOCK <= end)
}

/// Returns the `(start, end)` byte bounds of the placeholder reservation containing `at`, if any.
#[cfg(feature = "vulkan")]
pub(crate) fn placeholder_bounds(at: usize) -> Option<(usize, usize)> {
    let held = PLACEHOLDERS.lock().unwrap_or_else(|e| e.into_inner());
    held.range(..=at)
        .next_back()
        .and_then(|(&start, &end)| (at < end).then_some((start, end)))
}

/// Calls `f(from, to)` for every contiguous sub-range of 64 KiB blocks inside
/// `[first, last)` that lies completely within a placeholder reservation recorded
/// in [`PLACEHOLDERS`].
fn for_each_placeholder_subrange(first: usize, last: usize, mut f: impl FnMut(usize, usize)) {
    if first >= last {
        return;
    }
    let held = PLACEHOLDERS.lock().unwrap_or_else(|e| e.into_inner());
    if held.is_empty() {
        return;
    }
    let start_byte = first * BLOCK;
    let end_byte = last * BLOCK;
    let iter_start = held
        .range(..=start_byte)
        .next_back()
        .map_or(start_byte, |(&s, _)| s);
    for (&res_start, &res_end) in held.range(iter_start..end_byte) {
        if res_end <= start_byte {
            continue;
        }
        let lo = start_byte.max(res_start);
        let hi = end_byte.min(res_end);
        let b_lo = lo.div_ceil(BLOCK);
        let b_hi = hi / BLOCK;
        if b_lo < b_hi {
            f(b_lo, b_hi);
        }
    }
}

/// The reservations of [`PLACEHOLDERS`] that `[at, at + len)` frees (with no
/// length: the one beginning at `at`) are none any more.
fn placeholders_freed(at: usize, len: usize) {
    let mut held = PLACEHOLDERS.lock().unwrap_or_else(|e| e.into_inner());
    if held.is_empty() {
        return;
    }
    if len == 0 {
        held.remove(&at);
        return;
    }
    let end = at.saturating_add(len);
    let gone: Vec<usize> = held.range(..end).filter(|&(_, &e)| e > at).map(|(&s, _)| s).collect();
    for start in gone {
        held.remove(&start);
    }
}

/// The runtime gave the title memory at `[at, at + len)`, allocated or
/// committed: what was known of holes there is asked again.
pub fn title_memory_allocated(at: usize, len: usize) {
    // (With the ray tracing trace on: noted.)
    crate::rt::missing_trace::note(crate::rt::missing_trace::Kind::Alloc, 0, at as u64, len as u64, 0, 0);
    if len == 0 {
        return;
    }
    crate::vulkan_bridge::on_host_memory_allocated(at, len);
    let first = at / BLOCK;
    let last = at.saturating_add(len).div_ceil(BLOCK);
    crate::heap_hooks::note_unguarded(at, len);
    let kh = known_holes();
    let mut g = guards();
    if first + 1 == last {
        if g.known_view.remove(first) {
            KNOWN_VIEW.clear(first);
        }
        ABSENT.clear(first);
        g.unmapping_placeholders.remove(first);
        g.just_unmapped.remove(first);
        let mut recorded = false;
        if kh {
            if g.held.remove(first) {
                HELD_BITS.clear(first);
                if PUBLISHED.take(first) {
                    recorded = true;
                }
            }
            if g.protected.contains(first) {
                CLEAN_BITS.clear(first);
                g.clean.remove(first);
                if PUBLISHED.take(first) {
                    recorded = true;
                }
            }
        }
        // Hole-allocation invariant: even when `PUBLISHED` was 0 (non-placeholder `MEM_FREE` /
        // `MEM_RESERVE` hole or `!known_holes()`), notify `UNPUB_RING` so `vulkan_bridge`
        // always discovers newly allocated/committed memory inside any existing slice.
        if !recorded {
            record_unpub_block(first);
        }
        return;
    }
    let known_v: Vec<usize> = g.known_view.range(first..last).collect();
    for block in known_v {
        g.known_view.remove(block);
        KNOWN_VIEW.clear(block);
    }
    ABSENT.clear_all(first, last);
    if !g.unmapping_placeholders.0.is_empty() {
        let up: Vec<usize> = g.unmapping_placeholders.range(first..last).collect();
        for block in up {
            g.unmapping_placeholders.remove(block);
        }
    }
    if !g.just_unmapped.0.is_empty() {
        let ju: Vec<usize> = g.just_unmapped.range(first..last).collect();
        for block in ju {
            g.just_unmapped.remove(block);
        }
    }
    if kh {
        let blocks: Vec<usize> = g.held.range(first..last).collect();
        for block in blocks {
            g.held.remove(block);
            HELD_BITS.clear(block);
            PUBLISHED.clear(block);
        }
        let prot_blocks: Vec<usize> = g.protected.range(first..last).collect();
        for block in prot_blocks {
            CLEAN_BITS.clear(block);
            g.clean.remove(block);
            PUBLISHED.clear(block);
        }
    }
    if last - first <= 64 {
        for block in first..last {
            record_unpub_block(block);
        }
    } else {
        record_unpub_block(usize::MAX);
    }
}

/// Once a frame: a hundredth of the known holes are looked at, in case one
/// was filled with nobody telling ([`title_memory_allocated`],
/// [`title_memory_remapped`]), which no title we know does.
pub(crate) fn look_at_holes() {
    const PARTS: usize = 100;
    if !known_holes() {
        return;
    }
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let blocks: Vec<usize> = {
        let g = guards();
        let from = FROM.load(std::sync::atomic::Ordering::Relaxed);
        let part: Vec<usize> = g.held.range(from..).take(g.held.len() / PARTS + 1).collect();
        FROM.store(part.last().map_or(0, |b| b + 1), std::sync::atomic::Ordering::Relaxed);
        part
    };
    let mut until = 0;
    for block in blocks {
        if block >= until {
            until = uncommitted_end(block);
        }
        if block >= until {
            // (Or unmapped memory was mapped since the part was taken: told
            // already, and forgotten.)
            let mut g = guards();
            if g.held.remove(block) {
                HELD_BITS.clear(block);
                PUBLISHED.clear(block);
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        address = format_args!("{:#x}", block * BLOCK),
                        "a placeholder of the title's was filled with nobody telling (VICTORY_KNOWN_HOLES=0 asks every time)"
                    );
                });
            }
        }
    }
}

/// Whether a block of `[start, end)` is view memory read-only by our hand:
/// the kernel keeps no written pages of it and would refuse an asking.
pub(crate) fn guarded(start: usize, end: usize) -> bool {
    PROTECTED.any(start / BLOCK, end.div_ceil(BLOCK))
}

/// Whether nothing of `[start, end)` can have been written since an asking
/// noted it in the journal ([`PUBLISHED`]).
pub(crate) fn published(start: usize, end: usize) -> bool {
    // (Blocks written through our view by the heap hooks are told first.)
    crate::heap_hooks::tell_watch();
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // (In this order: who puts something in beside a guard sets the one bit,
    // then clears the other, which an asking that is publishing the block may
    // just be setting.)
    light() && PUBLISHED.all(first, last) && !BESIDE.any(first, last)
}

/// Of `blocks`, those that are published now: guarded, with no other view beside them
/// (the ones [`unpublished_blocks_into`] no longer tells of).
pub(crate) fn published_of(blocks: &[usize], out: &mut Vec<usize>) {
    if !light() {
        return;
    }
    for &block in blocks {
        let (word, bit) = (block / 64, 1u64 << (block % 64));
        if PUBLISHED.word(word) & bit != 0 && BESIDE.word(word) & bit == 0 {
            out.push(block);
        }
    }
}

/// The blocks of `[start, end)` that are not published right now, appended to `out`: those
/// whose writes no journal entry is sure to tell of ([`published`], block by block).
pub(crate) fn unpublished_blocks_into(start: usize, end: usize, out: &mut Vec<usize>) {
    crate::heap_hooks::tell_watch();
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if !light() {
        out.extend(first..last);
        return;
    }
    for word in first / 64..last.div_ceil(64) {
        let unpublished = (!PUBLISHED.word(word) | BESIDE.word(word)) & in_word(word * 64, first, last);
        out.extend(BitsOf(unpublished).map(|bit| word * 64 + bit));
    }
}

/// Filters `blocks` (collected via [`unpublished_blocks_into`] from runs returning
/// `still_unpublished == true` right after [`writes_since_views_batch`]) down to ONLY
/// blocks that can transition to `PUBLISHED` on a future pass, dropping already-published
/// blocks, uncommitted holes (`g.absent`), non-view foreign blocks (`g.foreign`), and
/// permanently unguardable / non-writable committed pages so `pending_open_blocks` never
/// spins forever.
#[cfg(feature = "vulkan")]
pub(crate) fn retain_retry_open_blocks(blocks: &mut Vec<usize>) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS,
        PAGE_READWRITE, VirtualQuery,
    };
    if blocks.is_empty() {
        return;
    }
    let is_light = light();
    let rest_dur = rest();
    let grace = std::time::Duration::from_millis(5);
    let later = guard_later();
    let mut keep_blocks: Vec<usize> = Vec::with_capacity(blocks.len());
    let mut need_lock: Vec<usize> = Vec::new();
    let mut probe_blocks: Vec<usize> = Vec::new();
    // Lock-free fast pass: classify already-published, absent, unsettled, beside,
    // pending-guard, and protected-unclean blocks without ever contending on `GUARDS`.
    for &b in blocks.iter() {
        if is_light && PUBLISHED.any(b, b + 1) && !BESIDE.any(b, b + 1) {
            continue;
        }
        if ABSENT.any(b, b + 1) {
            continue;
        }
        if unsettled(b, b + 1)
            || BESIDE.any(b, b + 1)
            || (later && PENDING_GUARD.any(b, b + 1))
            || (PROTECTED.any(b, b + 1) && !CLEAN_BITS.any(b, b + 1))
        {
            keep_blocks.push(b);
        } else {
            need_lock.push(b);
        }
    }
    if !need_lock.is_empty() {
        // Non-blocking `GUARDS.try_lock()`: if `"victory-guard"` currently holds `GUARDS`
        // for `VirtualProtect`, conservatively keep `need_lock` until the next uncontended
        // submit instead of stalling the frame thread for 4–6 ms.
        match GUARDS.try_lock() {
            Ok(mut g) => {
                settle(&mut g);
                for &b in &need_lock {
                    if is_light && PUBLISHED.any(b, b + 1) && !BESIDE.any(b, b + 1) {
                        continue;
                    }
                    if g.absent.contains(b) || g.foreign.contains(&b) {
                        continue;
                    }
                    let recently_opened = g
                        .opened
                        .get(&b)
                        .is_some_and(|&(at, hot)| at.elapsed() < rest_dur.max(hot) + grace);
                    let is_protected = g.protected.contains(b);
                    if unsettled(b, b + 1)
                        || BESIDE.any(b, b + 1)
                        || recently_opened
                        || g.left_alone(b)
                        || (is_protected && !g.clean.contains(b))
                        || (later && PENDING_GUARD.any(b, b + 1))
                    {
                        keep_blocks.push(b);
                    } else {
                        probe_blocks.push(b);
                    }
                }
            }
            Err(std::sync::TryLockError::Poisoned(e)) => {
                let mut g = e.into_inner();
                settle(&mut g);
                keep_blocks.extend_from_slice(&need_lock);
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                keep_blocks.extend_from_slice(&need_lock);
            }
        }
    }
    if !probe_blocks.is_empty() {
        if probe_blocks.len() > 1 {
            probe_blocks.sort_unstable();
            probe_blocks.dedup();
        }
        let mut run_end = 0usize;
        let mut run_ok = false;
        for &b in &probe_blocks {
            let va = b * BLOCK;
            if va >= run_end {
                let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                // SAFETY: valid out-pointer to stack-local `MEMORY_BASIC_INFORMATION`.
                let q = unsafe { VirtualQuery(va as *const _, &mut m, size_of_val(&m)) };
                if q == 0 || m.RegionSize == 0 {
                    run_end = va.saturating_add(BLOCK);
                    run_ok = false;
                } else {
                    run_end = (m.BaseAddress as usize).saturating_add(m.RegionSize);
                    run_ok = m.State == MEM_COMMIT
                        && m.Type == MEM_MAPPED
                        && (m.Protect & (PAGE_GUARD | PAGE_NOACCESS)) == 0
                        && base_prot(m.Protect) == PAGE_READWRITE;
                    if !run_ok && soft().is_some() {
                        let span = run_end.saturating_sub(va).min(8 << 20);
                        match soft_runs(va, span).first() {
                            Some(&(at, n)) if at <= va => {
                                run_end = at.saturating_add(n);
                                run_ok = true;
                            }
                            Some(&(at, _)) => run_end = at,
                            None => {}
                        }
                    }
                }
            }
            if run_ok {
                keep_blocks.push(b);
            }
        }
    }
    keep_blocks.sort_unstable();
    keep_blocks.dedup();
    *blocks = keep_blocks;
}

/// Since the last frame line: what asking about title memory was. Kernel
/// askings and the KiB they walked; view ranges answered by their bits, by
/// the guards whole clean, and block by block; blocks made read-only; blocks
/// opened by ourselves; nanoseconds waiting for the guards' lock and
/// nanoseconds of changing protections (all threads); questions to Windows
/// about holes; kernel askings refused; nanoseconds in kernel askings; the
/// 4 KiB pages they found written.
#[cfg(feature = "diagnostics")]
static ASKS: [std::sync::atomic::AtomicU64; 13] = [const { std::sync::atomic::AtomicU64::new(0) }; 13];

#[cfg(feature = "diagnostics")]
fn tally(what: usize, n: u64) {
    ASKS[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// [`ASKS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn asks() -> [u64; 13] {
    std::array::from_fn(|i| ASKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The guards' lock, the wait for it counted.
fn guards_timed() -> std::sync::MutexGuard<'static, Guards> {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let g = guards();
    #[cfg(feature = "diagnostics")]
    tally(7, started.elapsed().as_nanos() as u64);
    g
}

/// A set of blocks, a bit each: a fault, or a look at a range of thousands of
/// blocks, is a few words of it and no walk through a tree of every guarded
/// block there is.
struct Blocks(BTreeMap<usize, Box<[u64; Blocks::WORDS]>>);

impl Blocks {
    /// The words of 4 GiB.
    const WORDS: usize = 1 << 10;
    const IN_PIECE: usize = Blocks::WORDS * 64;

    const fn new() -> Blocks {
        Blocks(BTreeMap::new())
    }

    fn word(&self, word: usize) -> u64 {
        self.0.get(&(word / Blocks::WORDS)).map_or(0, |piece| piece[word % Blocks::WORDS])
    }

    fn contains(&self, block: usize) -> bool {
        self.word(block / 64) >> (block % 64) & 1 != 0
    }

    /// Whether it was not there.
    fn insert(&mut self, block: usize) -> bool {
        let piece = self.0.entry(block / Blocks::IN_PIECE).or_insert_with(|| Box::new([0; Blocks::WORDS]));
        let word = &mut piece[block % Blocks::IN_PIECE / 64];
        let was = *word;
        *word |= 1 << (block % 64);
        was != *word
    }

    /// Whether it was there.
    fn remove(&mut self, block: usize) -> bool {
        let Some(piece) = self.0.get_mut(&(block / Blocks::IN_PIECE)) else {
            return false;
        };
        let word = &mut piece[block % Blocks::IN_PIECE / 64];
        let was = *word;
        *word &= !(1 << (block % 64));
        was != *word
    }

    fn insert_all(&mut self, blocks: std::ops::Range<usize>) {
        for block in blocks {
            self.insert(block);
        }
    }

    /// Those of `range`, in order.
    fn range(&self, range: impl RangeBounds<usize>) -> impl Iterator<Item = usize> + '_ {
        let first = match range.start_bound() {
            Bound::Included(&first) => first,
            Bound::Excluded(&before) => before.saturating_add(1),
            Bound::Unbounded => 0,
        };
        // (Exclusive. No block's number is near the top.)
        let last = match range.end_bound() {
            Bound::Included(&last) => last.saturating_add(1),
            Bound::Excluded(&last) => last,
            Bound::Unbounded => usize::MAX,
        }
        .max(first);
        self.0.range(first / Blocks::IN_PIECE..=last / Blocks::IN_PIECE).flat_map(move |(&piece, words)| {
            let base = piece * Blocks::IN_PIECE;
            let from = first.max(base) - base;
            let to = last.min(base + Blocks::IN_PIECE).saturating_sub(base);
            let words = if from < to { &words[from / 64..to.div_ceil(64)] } else { &[][..] };
            words.iter().enumerate().flat_map(move |(k, &bits)| {
                let at = (from / 64 + k) * 64;
                BitsOf(bits & in_word(at, from, to)).map(move |bit| base + at + bit)
            })
        })
    }

    fn len(&self) -> usize {
        self.0.values().flat_map(|piece| piece.iter()).map(|word| word.count_ones() as usize).sum()
    }

    /// Whether every block of `[first, last)` is there (`range(first..last).count() == last - first`,
    /// a word at a time instead of a block at a time). [`guard`] asks it of every range it is given,
    /// under the guards' lock, and a frame's ranges are some 150,000 blocks.
    fn all(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let Some(piece) = self.0.get(&(block / Blocks::IN_PIECE)) else {
                return false;
            };
            let base = block / Blocks::IN_PIECE * Blocks::IN_PIECE;
            let piece_end = (base + Blocks::IN_PIECE).min(last);
            while block < piece_end {
                let at = block / 64 * 64;
                let mask = in_word(at, block, piece_end);
                if piece[(at - base) / 64] & mask != mask {
                    return false;
                }
                block = (at + 64).min(piece_end);
            }
        }
        true
    }
}

/// Of the 64 blocks from `at` on, those in `[from, to)`, a bit each.
fn in_word(at: usize, from: usize, to: usize) -> u64 {
    let low = from.saturating_sub(at).min(64);
    let high = to.saturating_sub(at).min(64);
    if low >= high { 0 } else { (u64::MAX >> (64 - (high - low))) << low }
}

/// The bits of a word that are set, by number.
struct BitsOf(u64);

impl Iterator for BitsOf {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        let bit = (self.0 != 0).then(|| self.0.trailing_zeros() as usize)?;
        self.0 &= self.0 - 1;
        Some(bit)
    }
}

/// Whether a write fault opens the view that was written and leaves the
/// page's other views read-only, not clean any more
/// (`VICTORY_OPEN_ONE_VIEW=0`: opens them all, as before).
///
/// The others were opened (a change of protection each, under the guards'
/// lock, with other faults waiting) and made read-only again when the page
/// was next taken, though the title writes through one of them: 586 faults a
/// frame opened 880 blocks (run faults-1). A write through one left as it was
/// faults, and opens it.
fn open_one_view() -> bool {
    crate::toggled!("VICTORY_OPEN_ONE_VIEW")
}

/// How long a block the title has just opened by a write is left open by
/// those that take it (`VICTORY_GUARD_REST=<microseconds>`, 3,000 unless
/// given; `0`: not at all, as before).
///
/// 220 of a frame's 586 faults came within 3 ms after a refresh had taken the
/// block and made it read-only, while the title was still writing it, and
/// what a refresh takes is asked about again by the next within a millisecond
/// (run faults-1): made read-only, written, opened, up to a dozen times a
/// frame. A block that rests counts as written at each asking, so nothing is
/// missed; it is read-only at the first asking after its rest, which the
/// title's later writes are seen by.
fn rest() -> std::time::Duration {
    #[cfg(test)]
    {
        REST_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        if !crate::toggled!("VICTORY_GUARD_REST") {
            return std::time::Duration::ZERO;
        }
        let us = *US.get_or_init(|| {
            std::env::var("VICTORY_GUARD_REST").ok().and_then(|v| v.trim().parse().ok()).filter(|us| *us > 1).unwrap_or(3000)
        });
        std::time::Duration::from_micros(us)
    }
}

#[cfg(test)]
thread_local! {
    /// [`rest`], for what this thread asks.
    static REST_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
    /// [`hot`], for this thread's faults.
    static HOT_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

/// How long a block the title writes again and again is left open
/// (`VICTORY_GUARD_HOT=<milliseconds>`; 12 under Wine + Vulkan bypass, 20 under
/// Wine D3D12 unless set, off elsewhere, `0`: off, 50 when only `VICTORY_AB`
/// names it, which turns it on and off): a block that a write fault opens within
/// that time after its last rest ended rests that long.
///
/// Nearly every block a frame makes read-only is written again and faults:
/// 321 to 1,017 blocks made read-only and 323 to 331 guard faults a frame
/// in play (logs coolfox-20261126-155824 and -172435), each fault a change
/// of protection on a title thread and each guarding one on ours, with the
/// guards' lock held. Under Wine both cost far more than on Windows (a fault
/// is a signal, and each protection change waits for Wine's address-space
/// lock). A block that rests counts as written at every asking, as for
/// [`rest`], so nothing is missed: it is copied at each refresh that takes
/// it while it rests, with no fault and no change of protection.
fn hot() -> Option<std::time::Duration> {
    #[cfg(test)]
    {
        let keep = HOT_IN_TEST.get();
        (!keep.is_zero()).then_some(keep)
    }
    #[cfg(not(test))]
    {
        #[derive(Clone, Copy)]
        enum HotDefault {
            Fixed(std::time::Duration),
            WineAuto,
        }
        static HOT: std::sync::OnceLock<(HotDefault, Option<u32>)> = std::sync::OnceLock::new();
        static LOGGED_VK_HOT: std::sync::Once = std::sync::Once::new();
        let &(cfg, _bit) = HOT.get_or_init(|| {
            let given = std::env::var("VICTORY_GUARD_HOT")
                .ok()
                .and_then(|v| v.trim().parse::<f64>().ok())
                .filter(|ms| ms.is_finite());
            #[cfg(any(feature = "diagnostics", feature = "ab"))]
            let bit = crate::ab::bit("VICTORY_GUARD_HOT");
            #[cfg(not(any(feature = "diagnostics", feature = "ab")))]
            let bit = None;
            let wine = crate::host::on_wine();
            let cfg = match given {
                Some(ms) => {
                    let keep = std::time::Duration::from_secs_f64(ms.clamp(0.0, 1e6) / 1000.0);
                    tracing::info!(
                        ms = keep.as_secs_f64() * 1000.0,
                        wine,
                        "guards: hot blocks rest unguarded"
                    );
                    HotDefault::Fixed(keep)
                }
                None if bit.is_some() => {
                    let keep = std::time::Duration::from_millis(50);
                    tracing::info!(ms = 50.0, wine, "guards: hot blocks rest unguarded");
                    HotDefault::Fixed(keep)
                }
                None if wine => {
                    let vk_bypass = crate::vulkan_bridge::bypass_d3d12();
                    if vk_bypass {
                        LOGGED_VK_HOT.call_once(|| {
                            tracing::info!(
                                ms = 4.0,
                                wine = true,
                                vulkan_bypass = true,
                                "guards: hot blocks rest unguarded"
                            );
                        });
                    } else {
                        tracing::info!(
                            ms = 20.0,
                            wine = true,
                            vulkan_bypass = false,
                            "guards: hot blocks rest unguarded"
                        );
                    }
                    HotDefault::WineAuto
                }
                None => {
                    tracing::info!(ms = 0.0, wine, "guards: hot blocks rest unguarded");
                    HotDefault::Fixed(std::time::Duration::ZERO)
                }
            };
            (cfg, bit)
        });
        #[cfg(any(feature = "diagnostics", feature = "ab"))]
        if _bit.is_some_and(|bit| !crate::ab::on(bit)) {
            return None;
        }
        let keep = match cfg {
            HotDefault::Fixed(keep) => keep,
            HotDefault::WineAuto => {
                if crate::vulkan_bridge::bypass_d3d12() {
                    LOGGED_VK_HOT.call_once(|| {
                        tracing::info!(
                            ms = 12.0,
                            wine = true,
                            vulkan_bypass = true,
                            "guards: hot blocks rest unguarded (Vulkan bypass default)"
                        );
                    });
                    std::time::Duration::from_millis(12)
                } else {
                    std::time::Duration::from_millis(20)
                }
            }
        };
        (!keep.is_zero()).then_some(keep)
    }
}

struct Guards {
    /// Blocks we made read-only.
    protected: Blocks,
    /// Blocks confirmed to be guardable view memory (mirrored 1:1 with [`KNOWN_VIEW`]).
    known_view: Blocks,
    /// Of those, the ones not written since a copy took them.
    clean: Blocks,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: Blocks,
    /// Of those, the ones in placeholders ([`known_holes`]).
    held: Blocks,
    /// Whole placeholder blocks passed to [`title_memory_unmapping`] while a
    /// [`Remapping`] is in progress; promoted into `absent`/`held`/`just_unmapped`
    /// when `Remapping` drops unless remapped/freed/allocated first.
    unmapping_placeholders: Blocks,
    /// Placeholder blocks just unmapped and marked `absent`/`held` directly:
    /// reported once as written by the next [`guard`]/[`guard_batch`] without
    /// issuing redundant `VirtualProtect`/`VirtualQuery` syscalls.
    just_unmapped: Blocks,
    /// Blocks that were absent and turned out to be other memory than views
    /// when something was there again: never guarded, copied every time.
    foreign: BTreeSet<usize>,
    /// Blocks (first, past the last) the kernel writes now
    /// ([`kernel_writing`]), and blocks the runtime has unmapped in a change
    /// not yet done ([`title_memory_unmapping`]). Not in the sets above, and
    /// left as they are by [`guard`], which reports them written.
    kernel: Vec<(usize, usize)>,
    changing: Vec<(usize, usize)>,
    /// Blocks whose page is shown at other addresses too and that were made
    /// read-only together with those (which are in it as well): what opens
    /// one opens them all. (A write's range can be huge, `fread`'s, so only
    /// these are looked up.)
    aliased: Blocks,
    /// Blocks opened by a write fault, when ([`rest`]), and how long they
    /// rest for being written again and again ([`hot`]; zero if not).
    opened: std::collections::HashMap<usize, (std::time::Instant, std::time::Duration), std::hash::BuildHasherDefault<PageHash>>,
}

impl Guards {
    fn left_alone(&self, block: usize) -> bool {
        self.kernel.iter().chain(&self.changing).any(|&(first, last)| (first..last).contains(&block))
    }

    /// Whether `block` is left open for now: the title has just written it.
    fn rests(&self, block: usize, rest: std::time::Duration) -> bool {
        self.opened.get(&block).is_some_and(|&(at, hot)| at.elapsed() < rest.max(hot))
    }

    /// A write fault opened `block`.
    fn opened(&mut self, block: usize) {
        self.opened_at(block, std::time::Instant::now(), hot());
    }

    /// A write fault opened `block` at `at`; `hot`, as the faulting thread
    /// found [`hot`].
    fn opened_at(&mut self, block: usize, at: std::time::Instant, hot: Option<std::time::Duration>) {
        const MANY: usize = 1 << 13;
        if self.opened.len() >= MANY {
            self.opened.retain(|_, (at, hot)| at.elapsed() < (*hot).max(std::time::Duration::from_millis(50)));
            if self.opened.len() >= MANY {
                self.opened.clear();
            }
        }
        put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        // Opened again within that time after its last rest: it rests that
        // long now.
        let hot = hot
            .filter(|&keep| {
                self.opened.get(&block).is_some_and(|&(before, rested)| at.saturating_duration_since(before) < rested.max(rest()) + keep)
            })
            .unwrap_or_default();
        self.opened.insert(block, (at, hot));
    }

    /// `block`'s page is guarded together with its other views ([`ALIASED`]
    /// first).
    fn alias(&mut self, block: usize) {
        ALIASED.set(block);
        self.aliased.insert(block);
    }

    fn unalias(&mut self, block: usize) {
        if self.aliased.remove(block) {
            ALIASED.clear(block);
        }
    }
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: Blocks::new(),
    known_view: Blocks::new(),
    clean: Blocks::new(),
    absent: Blocks::new(),
    held: Blocks::new(),
    unmapping_placeholders: Blocks::new(),
    just_unmapped: Blocks::new(),
    foreign: BTreeSet::new(),
    kernel: Vec::new(),
    changing: Vec::new(),
    aliased: Blocks::new(),
    opened: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
});

/// The guards' lock, with what faults opened without it settled first
/// ([`settle`]).
fn guards() -> std::sync::MutexGuard<'static, Guards> {
    let mut g = match GUARDS.try_lock() {
        Ok(g) => g,
        // (Held by this, whoever panicked with it: not to be asked for again.)
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => waited(3, || GUARDS.lock().unwrap_or_else(|e| e.into_inner())),
    };
    settle(&mut g);
    g
}

/// The 4 KiB pages of title memory that what shaders wrote was put into,
/// and the frame it last was: in pieces made when first needed and never let
/// go. Some 20,000 pages a frame are noted by the relay and the landing
/// threads: in a map behind one lock that was 309 waits for it and 280 looks
/// at its table in the 40 s of a profile, as many as all else of the landings'
/// notes (run faults-5).
struct Landed([std::sync::atomic::AtomicPtr<LandedPiece>; Landed::PIECES]);

/// Of 256 MiB: the frame (its low 31 bits and one), 0 for never.
type LandedPiece = [std::sync::atomic::AtomicU32; Landed::PAGES];

impl Landed {
    const PAGES: usize = 1 << 16;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 19;

    fn stamp(frame: u64) -> u32 {
        (frame as u32 & 0x7fff_ffff) + 1
    }

    fn note(&self, page: usize, frame: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return;
        };
        let mut piece = place.load(Acquire);
        if piece.is_null() {
            let made: Box<LandedPiece> = Box::new([const { std::sync::atomic::AtomicU32::new(0) }; Landed::PAGES]);
            let made = Box::into_raw(made);
            piece = match place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire) {
                Ok(_) => made,
                Err(there) => {
                    // SAFETY: made just now, and another thread's is there.
                    drop(unsafe { Box::from_raw(made) });
                    there
                }
            };
        }
        // SAFETY: a piece, which is never freed.
        let at = unsafe { &(&*piece)[page % Landed::PAGES] };
        let stamp = Landed::stamp(frame);
        // (Most are noted several times a frame: no write then.)
        if at.load(Relaxed) != stamp {
            at.store(stamp, Relaxed);
        }
    }

    /// Whether `page` was noted in a frame from `since` on, up to `now`.
    fn since(&self, page: usize, since: u64, now: u64) -> bool {
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return false;
        };
        // SAFETY: null, or a piece, which is never freed.
        let Some(piece) = (unsafe { place.load(std::sync::atomic::Ordering::Acquire).as_ref() }) else {
            return false;
        };
        let stamp = piece[page % Landed::PAGES].load(std::sync::atomic::Ordering::Relaxed);
        stamp != 0 && u64::from(Landed::stamp(now).wrapping_sub(stamp) & 0x7fff_ffff) <= now.saturating_sub(since)
    }
}

static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);

/// A page's number, spread.
#[derive(Default)]
struct PageHash(u64);

impl std::hash::Hasher for PageHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(26).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

/// What shaders wrote is about to go into title memory at `[at, at + len)`.
pub(crate) fn landing(at: usize, len: usize) {
    {
        let frame = crate::frame::current();
        let (first, last) = (at / KERNEL_PAGE, (at + len.max(1) - 1) / KERNEL_PAGE);
        (first..=last).for_each(|page| LANDED.note(page, frame));
        for (block, others) in elsewhere(at, len) {
            let block = block / KERNEL_PAGE;
            let here = first.max(block)..=last.min(block + BLOCK / KERNEL_PAGE - 1);
            for other in others {
                here.clone().for_each(|page| LANDED.note(page - block + other / KERNEL_PAGE, frame));
            }
        }
    }
    writing(at, len);
}


/// What shaders wrote went into title memory through another view of the
/// same pages (`crate::inplace::beside`): `pages` (of 4 KiB, by number)
/// hold some of it, all of them in `spans` (address, bytes).
///
/// Nothing faulted and no guard was opened. A guarded block stays read-only,
/// clean, and known by its bit ([`PUBLISHED`]), all of which say that the
/// title wrote nothing there: our write is an entry of the journal, which
/// every answer about the block comes from, the quick ones and the guards'
/// alike (a block whose guard is off they report anyway). So neither the
/// guards' lock nor a protection is touched here, or by the next refresh.
/// Noted after the bytes are in, never before: a copy that read the block
/// before they were did so with the number of an asking made before that,
/// which is under the one given here, and takes it again; noted before, a
/// copy could read the older bytes with a number above the note's.
///
/// Returns the note's number, and for each 64 KiB block noted the number of
/// the block's last write before (0: none is known).
pub(crate) fn landed_beside(pages: &[usize], spans: &[(usize, usize)]) -> (u64, Vec<(usize, u64)>) {
    let mut before = Vec::with_capacity(spans.len());
    let noted;
    // The same pages at other addresses: copies of the memory there have not
    // what was put in either.
    let elsewhere = elsewhere_in(spans.iter().copied());
    {
        let frame = crate::frame::current();
        for &page in pages {
            LANDED.note(page, frame);
        }
        for (block, others) in &elsewhere {
            let first = block / KERNEL_PAGE;
            for &page in pages.iter().filter(|&&page| (first..first + BLOCK / KERNEL_PAGE).contains(&page)) {
                others.iter().for_each(|other| LANDED.note(page - first + other / KERNEL_PAGE, frame));
            }
        }
    }
    {
        let mut j = journal_mut();
        let now = next_asking();
        noted = now;
        let mut blocks: Vec<(usize, u16)> = Vec::with_capacity(spans.len());
        for &page in pages {
            let (block, part) = (page / PARTS, 1u16 << (page % PARTS));
            match blocks.last_mut() {
                Some((last, parts)) if *last == block => *parts |= part,
                _ => blocks.push((block, part)),
            }
        }
        for (block, parts) in blocks {
            before.push((block, j.note(block, parts, now)));
        }
        for (_, others) in &elsewhere {
            for other in others {
                j.note(other / PAGE, WHOLE, now);
            }
        }
    }
    // A placed texture there changes with no descriptor written.
    let aliases = elsewhere.into_iter().flat_map(|(_, others)| others).map(|other| (other, BLOCK));
    crate::descriptor::host::remapped_ranges(spans.iter().copied().chain(aliases));
    (noted, before)
}

/// Whether every write of the title's to 64 KiB block `block` so far is in
/// the journal ([`PUBLISHED`]).
pub(crate) fn block_published(block: usize) -> bool {
    published(block * BLOCK, (block + 1) * BLOCK)
}

/// Whether shaders' writes went into a page of `[at, at + len)` in the last
/// `frames` frames.
pub(crate) fn landed_lately(at: usize, len: usize, frames: u64) -> bool {
    let now = crate::frame::current();
    (at / 4096..=(at + len.max(1) - 1) / 4096).any(|page| LANDED.since(page, now.saturating_sub(frames), now))
}

/// Whether every block of `[at, at + len)` is view memory written since a
/// host copy last took it: guarded then, and the guard is off. (Written by
/// the title, or by us putting a flight's shader writes into it, if not
/// beside the guard, [`landed_beside`].) Not for
/// blocks no copy ever took, which were never guarded: the caller's range
/// lies in a copy a flight was given, which took all of it. (Nor for blocks
/// read-only by way of another view of their page: whether they were written
/// since is not known.)
pub(crate) fn written_since_taken(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let g = guards();
    (at / BLOCK..=(at + len - 1) / BLOCK)
        .all(|b| !g.clean.contains(b) && !g.absent.contains(b) && !g.protected.contains(b))
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    // (Blocks written through our view by the heap hooks are told first.)
    crate::heap_hooks::tell_watch();
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let known = !*ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1"))
        && (PROTECTED.any(first, first + 1)
            || KNOWN_VIEW.any(first, first + 1)
            || ABSENT.any(first, first + 1)
            || {
                let g = guards_timed();
                g.protected.contains(first) || g.absent.contains(first)
            });
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    // The holes that an ordinary commit may have filled, with no word of the
    // runtime's. Windows is asked with the lock not held (the range is, no
    // other thread asks about it: `ASKING`); what the runtime tells meanwhile
    // takes the block out of the set, and it is looked at as any other.
    let mut g = guards_timed();
    if g.clean.all(first, last) && !BESIDE.any(first, last) && !unsettled(first, last) {
        // Nothing written, mapped or new since the range was last taken.
        #[cfg(feature = "diagnostics")]
        tally(3, 1);
        return Some(Vec::new());
    }
    let unsure: Vec<_> = g.absent.range(first..last).filter(|block| !g.held.contains(*block)).collect();
    let mut came: Vec<(usize, bool)> = Vec::new();
    if !unsure.is_empty() || !crate::asked_for!("VICTORY_KEEP_GUARD_LOCK") {
        drop(g);
        let mut uncommitted_until = first;
        for block in unsure {
            // One question for the blocks of a region.
            if block >= uncommitted_until {
                uncommitted_until = uncommitted_end(block);
                #[cfg(feature = "diagnostics")]
                tally(9, 1);
            }
            if block >= uncommitted_until {
                // The hole may have been given up, and its address be the
                // title's heap's, or code's, now: not ours to guard.
                came.push((block, is_view(block * BLOCK, (block + 1) * BLOCK)));
            }
        }
        g = guards_timed();
    }
    let rest = rest();
    // Read under the lock: a view made real meanwhile (`title_memory_made_real`, which
    // opens it under this lock) must not be taken as still soft, guarded with no protection.
    let soft = soft_runs(first * BLOCK, (last - first) * BLOCK);
    #[cfg(feature = "diagnostics")]
    tally(4, 1);
    for &(block, view) in &came {
        if g.absent.remove(block) {
            ABSENT.clear(block);
            g.just_unmapped.remove(block);
            if !view {
                g.foreign.insert(block);
                if g.known_view.remove(block) {
                    KNOWN_VIEW.clear(block);
                }
            }
        }
    }
    // The range's blocks that are neither clean nor known to be holes. A
    // frame asks about some 10 GB of view memory, 150,000 blocks, nearly all
    // clean.
    let mut written = Vec::new();
    for word in first / 64..last.div_ceil(64) {
        let known = (g.clean.word(word) & !BESIDE.word(word)
            | (g.absent.word(word) & !g.just_unmapped.word(word)))
            & !OPENING.word(word)
            & !TOLD.word(word);
        written.extend(BitsOf(!known & in_word(word * 64, first, last)).map(|bit| word * 64 + bit));
    }
    // For [`guard_line`]: blocks resting open, and runs made read-only
    // again, summed here and added once below.
    let later = guard_later();
    let mut later_runs: Vec<(usize, usize)> = Vec::new();
    let (mut resting, mut runs) = (0u64, 0u64);
    let mut run: Option<(usize, usize)> = None;
    let mut cover_run: Option<(usize, usize)> = None;
    for &block in &written {
        if let Some((from, to)) = cover_run
            && to != block
        {
            cover_and_mark_clean(&mut g, from, to);
            cover_run = None;
        }
        if let Some((from, to)) = run
            && to != block
        {
            if later {
                later_runs.push((from, to));
            } else {
                protect(&mut g, from, to, &soft);
                drop(g);
                g = guards_timed();
            }
            runs += 1;
            run = None;
        }
        // Opened by a fault that took no lock, or another view of such a
        // block's page, and not settled yet: told as written, and left as it
        // is (`OPENING`).
        if unsettled(block, block + 1) {
            if let Some((from, to)) = cover_run.take() {
                cover_and_mark_clean(&mut g, from, to);
            }
            if let Some((from, to)) = run.take() {
                if later {
                    later_runs.push((from, to));
                } else {
                    protect(&mut g, from, to, &soft);
                }
                runs += 1;
            }
            continue;
        }
        // Told as written by this, and read by the caller after.
        if BESIDE.take(block) {
            put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        }
        // Already known unmapped inside a placeholder: reported once in `written`
        // above without issuing redundant `VirtualProtect`/`VirtualQuery` syscalls.
        if g.just_unmapped.remove(block) && g.absent.contains(block) {
            if let Some((from, to)) = cover_run.take() {
                cover_and_mark_clean(&mut g, from, to);
            }
            if let Some((from, to)) = run.take() {
                if later {
                    later_runs.push((from, to));
                } else {
                    protect(&mut g, from, to, &soft);
                }
                runs += 1;
            }
            continue;
        }
        if g.protected.contains(block) {
            // Read-only by way of another view of its page, or not clean
            // because one could not be made so. (Or clean, and bytes were put
            // in beside the guard: it stays.)
            if let Some((from, to)) = run.take() {
                if later {
                    later_runs.push((from, to));
                } else {
                    protect(&mut g, from, to, &soft);
                }
                runs += 1;
            }
            if g.clean.contains(block) {
                if let Some((from, to)) = cover_run.take() {
                    cover_and_mark_clean(&mut g, from, to);
                }
                publish_clean_bits(&g, block, block + 1);
                continue;
            }
            if later && !covered(&g, block) {
                if let Some((from, to)) = cover_run.take() {
                    cover_and_mark_clean(&mut g, from, to);
                }
                if !PENDING_GUARD.any(block, block + 1) {
                    later_runs.push((block, block + 1));
                }
                continue;
            }
            cover_run = Some((cover_run.map_or(block, |r| r.0), block + 1));
        } else {
            if let Some((from, to)) = cover_run.take() {
                cover_and_mark_clean(&mut g, from, to);
            }
            // Foreign or left alone is asked once: under the guards' lock,
            // which the title's write faults wait for, and the count of the
            // resting blocks below reuses it.
            let kept_out = g.foreign.contains(&block) || g.left_alone(block);
            if !kept_out && !g.rests(block, rest) {
                if !later || !PENDING_GUARD.any(block, block + 1) {
                    run = Some((run.map_or(block, |r| r.0), block + 1));
                } else if let Some((from, to)) = run.take() {
                    later_runs.push((from, to));
                    runs += 1;
                }
            } else {
                // Neither foreign nor left alone, the block is here because
                // it rests: `rests` said so above and is not asked again.
                if !kept_out {
                    resting += 1;
                }
                if let Some((from, to)) = run.take() {
                    if later {
                        later_runs.push((from, to));
                    } else {
                        protect(&mut g, from, to, &soft);
                    }
                    runs += 1;
                }
            }
        }
    }
    if let Some((from, to)) = cover_run {
        cover_and_mark_clean(&mut g, from, to);
    }
    if let Some((from, to)) = run {
        if later {
            later_runs.push((from, to));
        } else {
            protect(&mut g, from, to, &soft);
        }
        runs += 1;
    }
    drop(g);
    if !later_runs.is_empty() {
        protect_later_batch(&later_runs);
    }
    // One add each for the whole asking.
    GUARD_STATS[0].fetch_add(1, Ordering::Relaxed);
    GUARD_STATS[1].fetch_add(written.len() as u64, Ordering::Relaxed);
    GUARD_STATS[2].fetch_add(resting, Ordering::Relaxed);
    GUARD_STATS[3].fetch_add(runs, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Asked, first, last, written.len() as u64);
    Some(written)
}

/// Batched version of [`guard`]: checks `known` / `is_view` for every `(start, end)`
/// and then holds the `GUARDS` lock across the whole batch to collect written blocks
/// and re-protect clean runs. Returns `None` per non-view region.
fn guard_batch(ranges: &[(usize, usize)]) -> Vec<Option<Vec<usize>>> {
    crate::heap_hooks::tell_watch();
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let ask = *ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1"));
    let later = guard_later();
    let mut is_known = vec![false; ranges.len()];
    let mut need_lock_known: Vec<usize> = Vec::new();
    for (i, &(start, _)) in ranges.iter().enumerate() {
        let first = start / BLOCK;
        if !ask
            && (PROTECTED.any(first, first + 1)
                || KNOWN_VIEW.any(first, first + 1)
                || ABSENT.any(first, first + 1)
                || (later && PENDING_GUARD.any(first, first + 1)))
        {
            is_known[i] = true;
        } else if !ask {
            need_lock_known.push(i);
        }
    }
    if !need_lock_known.is_empty() {
        let g = guards_timed();
        for i in need_lock_known {
            let first = ranges[i].0 / BLOCK;
            is_known[i] = g.protected.contains(first) || g.absent.contains(first);
        }
    }
    let mut view_indices: Vec<usize> = Vec::with_capacity(ranges.len());
    for (i, &(start, end)) in ranges.iter().enumerate() {
        if is_known[i] || is_view(start, end) {
            view_indices.push(i);
        }
    }
    let mut out: Vec<Option<Vec<usize>>> = vec![None; ranges.len()];
    if view_indices.is_empty() {
        return out;
    }
    install();
    // Lock-free fast-path when `VICTORY_GUARD_LATER` is active: ranges whose blocks are
    // ALL already queued in `PENDING_GUARD` (and not absent/beside) stay conservatively
    // reported as written (preserving 100% of writes while `"victory-guard"` protects them)
    // without blocking on `GUARDS` or re-queuing them into `LATER`.
    let mut need_guards_lock: Vec<usize> = Vec::with_capacity(view_indices.len());
    let mut fast_written = 0u64;
    if later {
        for &i in &view_indices {
            let (start, end) = ranges[i];
            let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
            if PENDING_GUARD.all(first, last)
                && !ABSENT.any(first, last)
                && !BESIDE.any(first, last)
            {
                let written: Vec<usize> = (first..last).collect();
                fast_written += written.len() as u64;
                out[i] = Some(written);
            } else {
                need_guards_lock.push(i);
            }
        }
    } else {
        need_guards_lock.extend_from_slice(&view_indices);
    }
    if need_guards_lock.is_empty() {
        GUARD_STATS[0].fetch_add(view_indices.len() as u64, Ordering::Relaxed);
        GUARD_STATS[1].fetch_add(fast_written, Ordering::Relaxed);
        return out;
    }
    let mut g = guards_timed();
    let mut pending_indices: Vec<usize> = Vec::new();
    let mut unsure_blocks: Vec<(usize, usize)> = Vec::new();
    for &i in &need_guards_lock {
        let (start, end) = ranges[i];
        let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
        if g.clean.all(first, last) && !BESIDE.any(first, last) && !unsettled(first, last) {
            out[i] = Some(Vec::new());
            continue;
        }
        pending_indices.push(i);
        for block in g.absent.range(first..last) {
            if !g.held.contains(block) {
                unsure_blocks.push((i, block));
            }
        }
    }
    if pending_indices.is_empty() {
        GUARD_STATS[0].fetch_add(view_indices.len() as u64, Ordering::Relaxed);
        GUARD_STATS[1].fetch_add(fast_written, Ordering::Relaxed);
        return out;
    }
    let mut unsure_cnt = 0u64;
    if !unsure_blocks.is_empty() {
        drop(g);
        unsure_blocks.sort_unstable_by_key(|&(_, block)| block);
        unsure_blocks.dedup_by_key(|entry| entry.1);
        unsure_cnt = unsure_blocks.len() as u64;
        let mut came: Vec<(usize, bool)> = Vec::with_capacity(unsure_blocks.len());
        let mut uncommitted_until = 0usize;
        for &(_, block) in &unsure_blocks {
            if block >= uncommitted_until {
                uncommitted_until = uncommitted_end(block);
            }
            if block >= uncommitted_until {
                came.push((block, is_view(block * BLOCK, (block + 1) * BLOCK)));
            }
        }
        g = guards_timed();
        for (block, view) in came {
            if g.absent.remove(block) {
                ABSENT.clear(block);
                g.just_unmapped.remove(block);
                if !view {
                    g.foreign.insert(block);
                    if g.known_view.remove(block) {
                        KNOWN_VIEW.clear(block);
                    }
                }
            }
        }
    }
    let rest = rest();
    let has_soft = soft().is_some();
    let mut all_dirty: Vec<usize> = Vec::new();
    let mut total_written = 0u64;
    for &i in &pending_indices {
        let (start, end) = ranges[i];
        let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
        if g.clean.all(first, last) && !BESIDE.any(first, last) && !unsettled(first, last) {
            out[i] = Some(Vec::new());
            continue;
        }
        let mut written = Vec::new();
        for word in first / 64..last.div_ceil(64) {
            let known = (g.clean.word(word) & !BESIDE.word(word)
                | (g.absent.word(word) & !g.just_unmapped.word(word)))
                & !OPENING.word(word)
                & !TOLD.word(word);
            written.extend(BitsOf(!known & in_word(word * 64, first, last)).map(|bit| word * 64 + bit));
        }
        total_written += written.len() as u64;
        all_dirty.extend_from_slice(&written);
        out[i] = Some(written);
    }

    let (mut total_resting, mut total_runs) = (0u64, 0u64);
    let mut later_runs: Vec<(usize, usize)> = Vec::new();
    if !all_dirty.is_empty() {
        if all_dirty.len() > 1 {
            all_dirty.sort_unstable();
            all_dirty.dedup();
        }
        let mut to_protect: Vec<usize> = Vec::new();
        let mut to_cover: Vec<usize> = Vec::new();
        let mut to_later: Vec<usize> = Vec::new();

        for block in all_dirty {
            if unsettled(block, block + 1) {
                continue;
            }
            if BESIDE.take(block) {
                put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
            }
            // Already known unmapped inside a placeholder: reported once in `written`
            // above without issuing redundant `VirtualProtect`/`VirtualQuery` syscalls.
            if g.just_unmapped.remove(block) && g.absent.contains(block) {
                continue;
            }
            if g.protected.contains(block) {
                if g.clean.contains(block) {
                    publish_clean_bits(&g, block, block + 1);
                    continue;
                }
                if later && !covered(&g, block) {
                    if !PENDING_GUARD.any(block, block + 1) {
                        to_later.push(block);
                    }
                    continue;
                }
                to_cover.push(block);
            } else {
                let kept_out = g.foreign.contains(&block) || g.left_alone(block);
                if !kept_out && !g.rests(block, rest) {
                    if later {
                        if !PENDING_GUARD.any(block, block + 1) {
                            to_later.push(block);
                        }
                    } else {
                        to_protect.push(block);
                    }
                } else if !kept_out {
                    total_resting += 1;
                }
            }
        }

        // Coalesce sorted unique block lists into maximal contiguous runs across ALL slices.
        let coalesce = |blocks: &[usize]| -> Vec<(usize, usize)> {
            let mut runs: Vec<(usize, usize)> = Vec::new();
            for &b in blocks {
                match runs.last_mut() {
                    Some(last) if last.1 == b => last.1 = b + 1,
                    _ => runs.push((b, b + 1)),
                }
            }
            runs
        };
        let cover_runs = coalesce(&to_cover);
        let protect_runs = coalesce(&to_protect);
        later_runs = coalesce(&to_later);
        total_runs += later_runs.len() as u64;

        // Yield `GUARDS` only every `YIELD_BLOCKS` (128 blocks = 8 MiB) instead of after
        // every 1-block run, cutting mutex lock/unlock + `settle()` churn on gameplay submits
        // while still letting VEH faults make progress during large streaming bursts.
        const YIELD_BLOCKS: usize = 128;
        let mut batch_blocks = 0usize;
        let mut yielded = false;

        for (from, to) in cover_runs {
            if batch_blocks >= YIELD_BLOCKS {
                drop(g);
                g = guards_timed();
                batch_blocks = 0;
                yielded = true;
            }
            if !yielded && !BESIDE.any(from, to) && !unsettled(from, to) {
                cover_and_mark_clean(&mut g, from, to);
                batch_blocks += to - from;
                continue;
            }
            // Re-validate after any `GUARDS` yield or concurrent lock-free fault/beside write:
            // never mark a block clean if `BESIDE`, `unsettled`, `title_memory_allocated`
            // (clears `known_view`), opened, or already cleaned concurrently.
            let mut cur = from;
            while cur < to {
                while cur < to
                    && (unsettled(cur, cur + 1)
                        || BESIDE.any(cur, cur + 1)
                        || !g.protected.contains(cur)
                        || !g.known_view.contains(cur)
                        || g.clean.contains(cur))
                {
                    cur += 1;
                }
                let sub_from = cur;
                while cur < to
                    && !unsettled(cur, cur + 1)
                    && !BESIDE.any(cur, cur + 1)
                    && g.protected.contains(cur)
                    && g.known_view.contains(cur)
                    && !g.clean.contains(cur)
                {
                    cur += 1;
                }
                if sub_from < cur {
                    cover_and_mark_clean(&mut g, sub_from, cur);
                    batch_blocks += cur - sub_from;
                }
            }
        }

        // Compute `soft_runs` strictly UNDER `GUARDS` (matching `watch.rs:4411-4413`: a view
        // materialized via `title_memory_made_real` under `GUARDS` must never be treated as
        // still soft and marked guarded without `VirtualProtect`), and recompute after any
        // `YIELD_BLOCKS` yield before calling `protect()`.
        let mut soft: Vec<(usize, usize)> = Vec::new();
        let mut soft_valid = false;
        let refresh_soft_under_lock =
            |soft: &mut Vec<(usize, usize)>, runs: &[(usize, usize)]| {
                soft.clear();
                for &(rf, rt) in runs {
                    soft.extend(soft_runs(rf * BLOCK, (rt - rf) * BLOCK));
                }
            };

        for (run_idx, &(from, to)) in protect_runs.iter().enumerate() {
            if batch_blocks >= YIELD_BLOCKS {
                drop(g);
                g = guards_timed();
                batch_blocks = 0;
                yielded = true;
                soft_valid = false;
            }
            if has_soft && !soft_valid {
                refresh_soft_under_lock(&mut soft, &protect_runs[run_idx..]);
                soft_valid = true;
            }
            if !yielded && !unsettled(from, to) {
                protect(&mut g, from, to, &soft);
                total_runs += 1;
                batch_blocks += to - from;
                continue;
            }
            // Re-validate after any `GUARDS` yield or concurrent lock-free fault:
            // never re-guard an `OPENING`, already-protected, absent, foreign, resting,
            // or `left_alone` block.
            let mut cur = from;
            while cur < to {
                while cur < to
                    && (unsettled(cur, cur + 1)
                        || g.protected.contains(cur)
                        || g.absent.contains(cur)
                        || g.foreign.contains(&cur)
                        || g.left_alone(cur)
                        || g.rests(cur, rest))
                {
                    cur += 1;
                }
                let sub_from = cur;
                while cur < to
                    && !unsettled(cur, cur + 1)
                    && !g.protected.contains(cur)
                    && !g.absent.contains(cur)
                    && !g.foreign.contains(&cur)
                    && !g.left_alone(cur)
                    && !g.rests(cur, rest)
                {
                    cur += 1;
                }
                if sub_from < cur {
                    protect(&mut g, sub_from, cur, &soft);
                    total_runs += 1;
                    batch_blocks += cur - sub_from;
                }
            }
        }
    }
    drop(g);
    if !later_runs.is_empty() {
        protect_later_batch(&later_runs);
    }
    GUARD_STATS[0].fetch_add(view_indices.len() as u64, Ordering::Relaxed);
    GUARD_STATS[1].fetch_add(total_written + fast_written, Ordering::Relaxed);
    GUARD_STATS[2].fetch_add(total_resting, Ordering::Relaxed);
    GUARD_STATS[3].fetch_add(total_runs, Ordering::Relaxed);
    VK_BATCH_STATS[5].fetch_add(total_resting, Ordering::Relaxed);
    VK_BATCH_STATS[6].fetch_add(total_runs, Ordering::Relaxed);
    VK_BATCH_STATS[7].fetch_add(unsure_cnt, Ordering::Relaxed);
    out
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
/// `VICTORY_GUARD_LATER=1`: written blocks an asking finds open are named
/// to a background thread ("victory-guard") that makes them (and their pages'
/// other views) read-only a moment later without noting them `clean`, moving
/// `VirtualProtect` syscalls off the hot `guard()` / `wsync` path while
/// guaranteeing any write between copy and guard is re-detected on the next
/// asking.
fn parse_guard_later_override(raw: &str) -> Option<bool> {
    let v = raw.trim();
    if v.is_empty() {
        None
    } else if v == "0"
        || v.eq_ignore_ascii_case("false")
        || v.eq_ignore_ascii_case("off")
    {
        Some(false)
    } else if v == "1"
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("on")
    {
        Some(true)
    } else {
        None
    }
}

#[cfg(test)]
fn guard_later_for(env: Option<&str>, vk_bypass: bool) -> bool {
    env.and_then(parse_guard_later_override).unwrap_or(vk_bypass)
}

fn guard_later() -> bool {
    #[cfg(test)]
    if LATER_IN_TEST.get() {
        return true;
    }
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    static LOGGED_VK_LATER: std::sync::Once = std::sync::Once::new();
    let explicit = *ENV.get_or_init(|| {
        std::env::var("VICTORY_GUARD_LATER")
            .ok()
            .as_deref()
            .and_then(parse_guard_later_override)
    });
    match explicit {
        Some(on) => on,
        None => {
            let on = crate::vulkan_bridge::bypass_d3d12();
            if on {
                LOGGED_VK_LATER.call_once(|| {
                    tracing::info!(
                        vulkan_bypass = true,
                        "guards: async re-protection enabled (VICTORY_GUARD_LATER Vulkan bypass default)"
                    );
                });
            }
            on
        }
    }
}

#[cfg(test)]
thread_local! {
    /// [`guard_later`], for what this thread asks.
    pub(crate) static LATER_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Maximum contiguous blocks guarded per `VirtualProtect` syscall in `"victory-guard"`.
const LATER_CHUNK_BLOCKS: usize = 64;

/// Runs of blocks `[from, to)` queued to `"victory-guard"` ([`guard_later`]).
static LATER: (Mutex<Vec<(usize, usize)>>, std::sync::Condvar) =
    (Mutex::new(Vec::new()), std::sync::Condvar::new());

/// Whether `"victory-guard"` spawned successfully (prevents leaking `PENDING_GUARD` bits if
/// thread creation ever fails).
static LATER_THREAD_OK: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Telemetry since last `guard_line`: `[0]` runs queued, `[1]` blocks guarded.
static LATER_DONE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Queues a batch of `[from, to)` runs to be guarded asynchronously by `"victory-guard"`
/// under a single mutex lock and single condvar notification, deduplicating blocks already
/// marked in [`PENDING_GUARD`].
fn protect_later_batch(runs: &[(usize, usize)]) {
    if runs.is_empty() {
        return;
    }
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| {
        let made = std::thread::Builder::new().name("victory-guard".into()).spawn(|| {
            loop {
                let mut runs = {
                    let mut named = LATER.0.lock().unwrap_or_else(|e| e.into_inner());
                    while named.is_empty() {
                        named = LATER.1.wait(named).unwrap_or_else(|e| e.into_inner());
                    }
                    std::mem::take(&mut *named)
                };
                runs.sort_unstable();
                let mut joined: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
                for (from, to) in runs {
                    match joined.last_mut() {
                        Some(last) if from <= last.1 => last.1 = last.1.max(to),
                        _ => joined.push((from, to)),
                    }
                }
                for (from, to) in joined {
                    let mut at = from;
                    while at < to {
                        let next = (at + LATER_CHUNK_BLOCKS).min(to);
                        let count = next - at;
                        // Check lock-free `KNOWN_VIEW` first to avoid `VirtualQuery` syscalls
                        // on confirmed view blocks; fall back to `is_view` outside `guards_timed()`.
                        let view_mask = if KNOWN_VIEW.all(at, next) {
                            if count == 64 { u64::MAX } else { (1u64 << count) - 1 }
                        } else {
                            let mut mask = 0u64;
                            for (idx, block) in (at..next).enumerate() {
                                if KNOWN_VIEW.any(block, block + 1)
                                    || is_view(block * BLOCK, (block + 1) * BLOCK)
                                {
                                    mask |= 1u64 << idx;
                                }
                            }
                            mask
                        };
                        let mut g = guards_timed();
                        // Clear `PENDING_GUARD` right before `VirtualProtect` under `GUARDS` lock
                        // so any subsequent asking either sees `g.protected` (closing the guard
                        // window with 1 post-guard diff before marking `g.clean`) or re-queues
                        // cleanly if a write fault opens the block immediately afterwards.
                        PENDING_GUARD.clear_all(at, next);
                        let done = protect_named(&mut g, at, next, view_mask);
                        drop(g);
                        LATER_DONE[1].fetch_add(done as u64, Ordering::Relaxed);
                        at = next;
                    }
                }
            }
        });
        match made {
            Ok(_) => LATER_THREAD_OK.store(true, Ordering::Release),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "failed to spawn victory-guard thread (VICTORY_GUARD_LATER=1)"
                );
            }
        }
    });
    if !LATER_THREAD_OK.load(Ordering::Acquire) {
        return;
    }
    let mut deduped: Vec<(usize, usize)> = Vec::new();
    for &(from, to) in runs {
        for block in from..to {
            if !PENDING_GUARD.swap_on(block) {
                match deduped.last_mut() {
                    Some(last) if last.1 == block => last.1 = block + 1,
                    _ => deduped.push((block, block + 1)),
                }
            }
        }
    }
    if deduped.is_empty() {
        return;
    }
    LATER_DONE[0].fetch_add(deduped.len() as u64, Ordering::Relaxed);
    LATER.0.lock().unwrap_or_else(|e| e.into_inner()).extend(deduped);
    LATER.1.notify_one();
}

/// Guards those blocks of `[from, to)` that remain open view memory (or soft
/// views), without marking them `clean`.
fn protect_named(g: &mut Guards, from: usize, to: usize, view_mask: u64) -> usize {
    let rest = rest();
    let soft = soft_runs(from * BLOCK, (to - from) * BLOCK);
    let in_books = |block: usize| {
        soft.iter()
            .any(|&(at, n)| at <= block * BLOCK && (block + 1) * BLOCK <= at + n)
    };
    let mut start: Option<usize> = None;
    let mut cover_run: Option<(usize, usize)> = None;
    let mut done = 0;
    for (idx, block) in (from..to).enumerate() {
        let is_v = (view_mask >> idx) & 1 != 0 || in_books(block);
        if let Some((cfrom, cto)) = cover_run
            && cto != block
        {
            let _ = cover(g, cfrom, cto);
            cover_run = None;
        }
        if unsettled(block, block + 1) {
            if let Some((cfrom, cto)) = cover_run.take() {
                let _ = cover(g, cfrom, cto);
            }
            if let Some(s) = start.take() {
                protect_as(g, s, block, &soft, false);
            }
            continue;
        }
        if g.protected.contains(block) {
            if let Some(s) = start.take() {
                protect_as(g, s, block, &soft, false);
            }
            if !g.clean.contains(block) && is_v {
                cover_run = Some((cover_run.map_or(block, |r| r.0), block + 1));
                done += 1;
            } else if let Some((cfrom, cto)) = cover_run.take() {
                let _ = cover(g, cfrom, cto);
            }
            continue;
        }
        if let Some((cfrom, cto)) = cover_run.take() {
            let _ = cover(g, cfrom, cto);
        }
        let due = is_v
            && !g.absent.contains(block)
            && !g.foreign.contains(&block)
            && !g.left_alone(block)
            && !g.rests(block, rest);
        if due {
            start.get_or_insert(block);
            done += 1;
        } else if let Some(s) = start.take() {
            protect_as(g, s, block, &soft, false);
        }
    }
    if let Some((cfrom, cto)) = cover_run {
        let _ = cover(g, cfrom, cto);
    }
    if let Some(s) = start {
        protect_as(g, s, to, &soft, false);
    }
    done
}

/// Whether `cover` of `block` would change no alias protection.
fn covered(g: &Guards, block: usize) -> bool {
    elsewhere(block * BLOCK, BLOCK)
        .into_iter()
        .filter(|(page, _)| g.protected.contains(page / BLOCK))
        .all(|(_, others)| others.into_iter().all(|other| g.protected.contains(other / BLOCK)))
}

/// Guards `[from, to)` and every other view of its pages.
/// `VICTORY_VIEW_GUARD=0` leaves the other views as they are, as before.
fn protect(g: &mut Guards, from: usize, to: usize, soft: &[(usize, usize)]) {
    protect_as(g, from, to, soft, true);
}

fn protect_as(g: &mut Guards, from: usize, to: usize, soft: &[(usize, usize)], clean: bool) {
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Taken, from, to, 0);
    protect_here_as(g, from, to, soft, clean);
    cover(g, from, to);
    if clean {
        publish_clean_bits(g, from, to);
    }
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VICTORY_VIEW_GUARD`).
fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Strips Win32 caching modifier flags (`PAGE_NOCACHE` / `PAGE_WRITECOMBINE`)
/// from a page protection mask while keeping access, execute, and `PAGE_GUARD` bits.
#[inline]
const fn base_prot(prot: u32) -> u32 {
    use windows_sys::Win32::System::Memory::{PAGE_NOCACHE, PAGE_WRITECOMBINE};
    prot & !(PAGE_NOCACHE | PAGE_WRITECOMBINE)
}

#[inline]
const fn is_guardable_prot(prot: u32) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
    matches!(base_prot(prot), PAGE_READWRITE | PAGE_READONLY)
}

/// Covers `[from, to)` (blocks expected in `g.protected` and not in `g.clean`),
/// marking each block clean only if it is still `g.protected` and `!unsettled`
/// and every alias of its page is guarded.
fn cover_and_mark_clean(g: &mut Guards, from: usize, to: usize) {
    for block in from..to {
        if g.protected.contains(block) && !unsettled(block, block + 1) {
            g.clean.insert(block);
        }
    }
    let _ = cover(g, from, to);
    publish_clean_bits(g, from, to);
}

/// Of the blocks `[from, to)`, which are read-only by our hand where they
/// can be: every other view of their pages is made read-only too. Where one
/// cannot be (the kernel writes through it now, the runtime is changing it, or
/// its protection cannot be guarded), a write through it would not be seen:
/// that block is not clean, and told as written at every asking, until it can.
/// Whether all are covered.
fn cover(g: &mut Guards, from: usize, to: usize) -> bool {
    let mut entries = elsewhere(from * BLOCK, (to - from) * BLOCK);
    if entries.is_empty() {
        return true;
    }
    let rest_dur = rest();
    let has_soft = soft().is_some();
    let mut all = true;
    let mut pending: Vec<usize> = Vec::new();
    for (page, others) in &mut entries {
        let block = *page / BLOCK;
        if !g.protected.contains(block) {
            *page = usize::MAX;
            continue; // not there, or not ours to guard
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        g.alias(block);
        let mut failed = false;
        for &other in others.iter() {
            let ob = other / BLOCK;
            g.alias(ob);
            // (After its `ALIASED` bit: a fault that did not see that one is seen
            // here.) Being opened: writable, whatever the notes say.
            if OPENING.any(ob, ob + 1) {
                failed = true;
            } else if g.protected.contains(ob) {
                // Already guarded.
            } else if g.left_alone(ob) || (!has_soft && g.rests(ob, rest_dur)) {
                failed = true;
            } else {
                pending.push(ob);
            }
        }
        if failed {
            all = false;
            CLEAN_BITS.clear(block);
            g.clean.remove(block);
            PUBLISHED.clear(block);
            *page = usize::MAX;
        }
    }
    if pending.is_empty() {
        return all;
    }
    if pending.len() > 1 {
        pending.sort_unstable();
        pending.dedup();
    }
    let mut alias_runs: Vec<(usize, usize)> = Vec::new();
    let mut idx = 0;
    while idx < pending.len() {
        let run_start = pending[idx];
        let mut run_end = run_start + 1;
        idx += 1;
        while idx < pending.len() && pending[idx] == run_end {
            run_end += 1;
            idx += 1;
        }
        alias_runs.push((run_start, run_end));
    }
    // Hoist `soft_runs` out of `protect_alias_run` across all coalesced alias runs.
    let soft_all: Vec<(usize, usize)> = if has_soft {
        let mut s = Vec::new();
        for &(rs, re) in &alias_runs {
            s.extend(soft_runs(rs * BLOCK, (re - rs) * BLOCK));
        }
        s
    } else {
        Vec::new()
    };
    let mut any_failed = false;
    for (run_start, run_end) in alias_runs {
        if !protect_alias_run_with_soft(g, run_start, run_end, rest_dur, has_soft, &soft_all) {
            any_failed = true;
        }
    }
    if any_failed {
        for (page, others) in entries {
            if page == usize::MAX {
                continue;
            }
            if others.iter().any(|&other| !g.protected.contains(other / BLOCK)) {
                all = false;
                CLEAN_BITS.clear(page / BLOCK);
                g.clean.remove(page / BLOCK);
                PUBLISHED.clear(page / BLOCK);
            }
        }
    }
    all
}

/// Records `block` as protected and confirmed view memory after an alias
/// `VirtualProtect` or `protect_partial_block` succeeds.
#[inline]
fn note_alias_protected(g: &mut Guards, block: usize) {
    g.protected.insert(block);
    g.known_view.insert(block);
    KNOWN_VIEW.set(block);
    if g.absent.remove(block) {
        ABSENT.clear(block);
        g.just_unmapped.remove(block);
    }
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Alias, block, 0, 0);
}

/// Applies `VirtualProtect(PAGE_READONLY)` to a single alias `block`, falling
/// back to [`protect_partial_block`] if the 64 KiB block spans a partial view
/// or uncommitted hole. Returns `true` iff `block` is now protected.
fn protect_alias_single_vp(g: &mut Guards, block: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    if OPENING.any(block, block + 1) {
        return false;
    }
    // Ahead of the protection.
    PROTECTED.set(block);
    let mut old = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: title view memory; only its protection changes.
    let done = unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0;
    #[cfg(feature = "diagnostics")]
    {
        tally(5, 1);
        tally(8, started.elapsed().as_nanos() as u64);
    }
    if done && is_guardable_prot(old) {
        note_alias_protected(g, block);
        return true;
    }
    if done {
        // Not for us to guard: as it was.
        // SAFETY: as above.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
    } else if protect_partial_block(block, PAGE_READONLY).is_some() {
        note_alias_protected(g, block);
        return true;
    }
    PROTECTED.clear(block);
    false
}

/// Coalesces a contiguous run `[from, to)` of alias blocks (already checked for
/// `g.alias`, `!OPENING`, `!g.protected`, and `!g.left_alone`) into maximal
/// contiguous `VirtualProtect` syscalls using hoisted `soft` runs, falling back
/// per-block on any `VirtualProtect` failure or non-guardable protection.
/// Returns `true` iff every block in `[from, to)` is now protected.
fn protect_alias_run_with_soft(
    g: &mut Guards,
    from: usize,
    to: usize,
    rest_dur: std::time::Duration,
    has_soft: bool,
    soft: &[(usize, usize)],
) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let any_soft = !soft.is_empty()
        && soft
            .iter()
            .any(|&(at, n)| at < to * BLOCK && at + n > from * BLOCK);
    let in_books = |block: usize| {
        soft.iter()
            .any(|&(at, n)| at <= block * BLOCK && (block + 1) * BLOCK <= at + n)
    };
    let mut all_ok = true;
    let mut cur = from;
    while cur < to {
        if any_soft && in_books(cur) {
            PROTECTED.set(cur);
            g.protected.insert(cur);
            g.known_view.insert(cur);
            KNOWN_VIEW.set(cur);
            if g.absent.remove(cur) {
                ABSENT.clear(cur);
                g.just_unmapped.remove(cur);
            }
            SOFT_GUARDS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            cur += 1;
            continue;
        }
        if has_soft && g.rests(cur, rest_dur) {
            all_ok = false;
            cur += 1;
            continue;
        }
        let sub_start = cur;
        cur += 1;
        while cur < to && !(any_soft && in_books(cur)) && !(has_soft && g.rests(cur, rest_dur)) {
            cur += 1;
        }
        let sub_end = cur;
        if sub_start + 1 == sub_end {
            all_ok &= protect_alias_single_vp(g, sub_start);
            continue;
        }
        // Ahead of the protection (`PROTECTED`).
        (sub_start..sub_end).for_each(|b| PROTECTED.set(b));
        let mut old = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // SAFETY: title view memory; only its protection changes.
        let done = unsafe {
            VirtualProtect(
                (sub_start * BLOCK) as *const _,
                (sub_end - sub_start) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        };
        #[cfg(feature = "diagnostics")]
        {
            tally(5, (sub_end - sub_start) as u64);
            tally(8, started.elapsed().as_nanos() as u64);
        }
        if done && is_guardable_prot(old) {
            g.protected.insert_all(sub_start..sub_end);
            g.known_view.insert_all(sub_start..sub_end);
            for b in sub_start..sub_end {
                KNOWN_VIEW.set(b);
                if g.absent.remove(b) {
                    ABSENT.clear(b);
                    g.just_unmapped.remove(b);
                }
                #[cfg(feature = "diagnostics")]
                crate::faultbook::note(crate::faultbook::What::Alias, b, 0, 0);
            }
        } else if done {
            // Not for us to guard (`!is_guardable_prot(old)`): restore and clear
            // `PROTECTED` immediately without re-probing every block with `PAGE_READONLY`.
            // SAFETY: as above.
            unsafe {
                VirtualProtect(
                    (sub_start * BLOCK) as *const _,
                    (sub_end - sub_start) * BLOCK,
                    old,
                    &mut old,
                )
            };
            PROTECTED.clear_all(sub_start, sub_end);
            all_ok = false;
        } else {
            // Coalesced `VirtualProtect` failed (e.g. view boundary or uncommitted hole):
            // clear `PROTECTED` across the run immediately, then fall back per-block
            // while skipping any block concurrently entered by `open_unlocked` (`OPENING`).
            PROTECTED.clear_all(sub_start, sub_end);
            for b in sub_start..sub_end {
                if OPENING.any(b, b + 1) {
                    all_ok = false;
                    continue;
                }
                all_ok &= protect_alias_single_vp(g, b);
            }
        }
    }
    all_ok
}

#[cfg(test)]
fn protect_alias_run(
    g: &mut Guards,
    from: usize,
    to: usize,
    rest_dur: std::time::Duration,
    has_soft: bool,
) -> bool {
    let soft = if has_soft {
        soft_runs(from * BLOCK, (to - from) * BLOCK)
    } else {
        Vec::new()
    };
    protect_alias_run_with_soft(g, from, to, rest_dur, has_soft, &soft)
}

/// Makes `block` read-only: another view of a page a copy is about to take
/// through its own, so that a write through this one faults too. It is not
/// noted clean: the copies of title memory at this view have not taken the
/// page ([`guard`] tells such a block as written, then notes it clean).
/// One that is clean stays so: had the page been written since its copies
/// took it, [`open`] would have opened it. Whether it is read-only now.
#[cfg(test)]
fn protect_alias(g: &mut Guards, block: usize) -> bool {
    g.alias(block);
    // (After its `ALIASED` bit: a fault that did not see that one is seen
    // here.) Being opened: writable, whatever the notes say.
    if OPENING.any(block, block + 1) {
        return false;
    }
    if g.protected.contains(block) {
        return true;
    }
    if g.left_alone(block) {
        return false;
    }
    // A view in the runtime's books alone ([`use_soft_views`]): nothing
    // writes through it before a fault makes it a mapping of the host's,
    // which opens it and every other view of its page
    // ([`title_memory_made_real`]). Guarded in the books, with no call to
    // the host, which has a placeholder there and would refuse: then the
    // view guarded with it was never clean and copied again at every asking
    // (run xw-lazy, `VICTORY_LAZY_VIEWS=1`: 2.4 to 3.4 GB of copies a frame,
    // 2 fps).
    if soft_block(block) {
        PROTECTED.set(block);
        g.protected.insert(block);
        g.known_view.insert(block);
        KNOWN_VIEW.set(block);
        if g.absent.remove(block) {
            ABSENT.clear(block);
            g.just_unmapped.remove(block);
        }
        SOFT_GUARDS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    if g.rests(block, rest()) {
        return false;
    }
    protect_alias_single_vp(g, block)
}

enum PartialProtect {
    Protected(bool),
    /// Entire 64 KiB block lies inside an uncommitted `MEM_RESERVE | MEM_FREE`
    /// region extending to at least `until` (exclusive, in 64 KiB blocks).
    UncommittedUntil(usize),
    Failed,
}

/// Fallback for a 64 KiB `block` spanning a partial sub-64 KiB `MEM_MAPPED` view
/// (e.g. `0x20000..0x26000` committed view followed by an uncommitted hole or a
/// separate view): walks `VirtualQuery` across `[block * BLOCK, (block + 1) * BLOCK)`
/// using stack-only storage (100% VEH-signal-safe) and applies `new_prot`
/// (`PAGE_READONLY` or `PAGE_READWRITE`) to every committed `MEM_MAPPED`
/// `PAGE_READWRITE | PAGE_READONLY` (modulo `PAGE_WRITECOMBINE | PAGE_NOCACHE`)
/// sub-region, skipping uncommitted `MEM_RESERVE | MEM_FREE` holes.
///
/// Returns `Some(saw_readonly)` iff at least one committed `MEM_MAPPED` sub-region
/// was updated and EVERY committed sub-region in the 64 KiB block succeeded
/// (otherwise rolls back all sub-regions updated so far and returns `None`).
fn protect_partial_block(block: usize, new_prot: u32) -> Option<bool> {
    match protect_partial_block_ex(block, new_prot) {
        PartialProtect::Protected(saw_ro) => Some(saw_ro),
        PartialProtect::UncommittedUntil(_) | PartialProtect::Failed => None,
    }
}

fn protect_partial_block_ex(block: usize, new_prot: u32) -> PartialProtect {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_MAPPED, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READONLY,
        VirtualProtect, VirtualQuery,
    };
    let Some(start) = block.checked_mul(BLOCK) else {
        return PartialProtect::Failed;
    };
    let Some(end) = start.checked_add(BLOCK) else {
        return PartialProtect::Failed;
    };
    let mut changed = [(0usize, 0usize, 0u32); 16];
    let mut n_changed = 0usize;
    let mut saw_ro = false;
    let mut cur = start;
    while cur < end {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let q = unsafe { VirtualQuery(cur as *const _, &mut info, size_of_val(&info)) };
        if q == 0 || info.RegionSize == 0 {
            for &(a, n, prev) in &changed[..n_changed] {
                let mut tmp = 0;
                unsafe { VirtualProtect(a as *const _, n, prev, &mut tmp) };
            }
            return PartialProtect::Failed;
        }
        let region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        let seg_end = region_end.min(end);
        if seg_end <= cur {
            for &(a, n, prev) in &changed[..n_changed] {
                let mut tmp = 0;
                unsafe { VirtualProtect(a as *const _, n, prev, &mut tmp) };
            }
            return PartialProtect::Failed;
        }
        if matches!(info.State, MEM_RESERVE | MEM_FREE) {
            if cur == start && region_end >= end {
                // Whole 64 KiB block is uncommitted: return the region's end block
                // directly so `protect_here_as` avoids a redundant second `VirtualQuery`.
                return PartialProtect::UncommittedUntil(region_end / BLOCK);
            }
            cur = seg_end;
            continue;
        }
        if info.State != MEM_COMMIT
            || info.Type != MEM_MAPPED
            || !is_guardable_prot(info.Protect)
            || n_changed >= changed.len()
        {
            for &(a, n, prev) in &changed[..n_changed] {
                let mut tmp = 0;
                unsafe { VirtualProtect(a as *const _, n, prev, &mut tmp) };
            }
            return PartialProtect::Failed;
        }
        let seg_len = seg_end - cur;
        let mut old = 0u32;
        let ok = unsafe { VirtualProtect(cur as *const _, seg_len, new_prot, &mut old) } != 0;
        if !ok || !is_guardable_prot(old) {
            if ok {
                let mut tmp = 0;
                unsafe { VirtualProtect(cur as *const _, seg_len, old, &mut tmp) };
            }
            for &(a, n, prev) in &changed[..n_changed] {
                let mut tmp = 0;
                unsafe { VirtualProtect(a as *const _, n, prev, &mut tmp) };
            }
            return PartialProtect::Failed;
        }
        if base_prot(old) == PAGE_READONLY {
            saw_ro = true;
        }
        changed[n_changed] = (cur, seg_len, old);
        n_changed += 1;
        cur = seg_end;
    }
    if n_changed > 0 {
        PartialProtect::Protected(saw_ro)
    } else {
        PartialProtect::Failed
    }
}

/// [`protect`] for one range, without the other views of its pages,
/// marking `clean` only when requested.
fn protect_here_as(
    g: &mut Guards,
    from: usize,
    to: usize,
    soft: &[(usize, usize)],
    clean: bool,
) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let set = |from: usize, to: usize| {
        let mut old = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // SAFETY: title view memory; only its protection changes.
        let mut done = unsafe {
            VirtualProtect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        };
        if done && !is_guardable_prot(old) {
            // What is there is not for us to guard (code, or memory the
            // title protects itself): as it was.
            // SAFETY: as above.
            unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, old, &mut old) };
            done = false;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(5, (to - from) as u64);
            tally(8, started.elapsed().as_nanos() as u64);
        }
        done
    };
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.insert_all(from..to);
        g.known_view.insert_all(from..to);
        for block in from..to {
            KNOWN_VIEW.set(block);
            if g.absent.remove(block) {
                ABSENT.clear(block);
                g.just_unmapped.remove(block);
            }
        }
        if clean {
            g.clean.insert_all(from..to);
        }
    };
    // Ahead of the protection (`PROTECTED`).
    (from..to).for_each(|block| PROTECTED.set(block));
    // Views in the runtime's books alone ([`use_soft_views`]) are guarded
    // there: the host has a placeholder at their addresses, would refuse,
    // and the block would count as not there. Nothing writes through one
    // before a fault makes it real, which opens it
    // ([`title_memory_made_real`]).
    let any_soft = soft.iter().any(|&(at, n)| at < to * BLOCK && at + n > from * BLOCK);
    let in_books = |block: usize| soft.iter().any(|&(at, n)| at <= block * BLOCK && (block + 1) * BLOCK <= at + n);
    if !any_soft && set(from, to) {
        note(g, from, to);
        return;
    }
    let kh = known_holes();
    let mut uncommitted_until = from;
    let mut sub_start = from;
    while sub_start < to {
        if any_soft && in_books(sub_start) {
            note(g, sub_start, sub_start + 1);
            SOFT_GUARDS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            sub_start += 1;
            continue;
        }
        // Maximal contiguous non-soft sub-range `[sub_start, sub_end)`: try
        // batched `VirtualProtect` first whenever `any_soft` forced splitting
        // (or if `sub_start > from`), so non-soft blocks still batch into one syscall.
        let mut sub_end = sub_start + 1;
        if any_soft {
            while sub_end < to && !in_books(sub_end) {
                sub_end += 1;
            }
            if sub_end > sub_start && sub_start >= uncommitted_until && set(sub_start, sub_end) {
                note(g, sub_start, sub_end);
                sub_start = sub_end;
                continue;
            }
        } else {
            sub_end = to;
        }
        for block in sub_start..sub_end {
            // Skip all syscalls for blocks already known to lie in an uncommitted region.
            if block < uncommitted_until {
                PROTECTED.clear(block);
                if g.known_view.remove(block) {
                    KNOWN_VIEW.clear(block);
                }
                g.absent.insert(block);
                ABSENT.set(block);
                if kh && placeholder(block) {
                    g.held.insert(block);
                    HELD_BITS.set(block);
                }
                continue;
            }
            if set(block, block + 1) {
                note(g, block, block + 1);
                continue;
            }
            match protect_partial_block_ex(block, PAGE_READONLY) {
                PartialProtect::Protected(_) => {
                    note(g, block, block + 1);
                    continue;
                }
                PartialProtect::UncommittedUntil(until) => {
                    uncommitted_until = until;
                    #[cfg(feature = "diagnostics")]
                    tally(9, 1);
                }
                PartialProtect::Failed => {
                    // Only query `uncommitted_end` if `protect_partial_block_ex` did not
                    // already observe an uncommitted region (e.g. non-guardable committed
                    // page or partial mixed region).
                }
            }
            PROTECTED.clear(block);
            if g.known_view.remove(block) {
                KNOWN_VIEW.clear(block);
            }
            if block < uncommitted_until {
                g.absent.insert(block);
                ABSENT.set(block);
                if kh && placeholder(block) {
                    g.held.insert(block);
                    HELD_BITS.set(block);
                }
            }
        }
        sub_start = sub_end;
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; how many there were. The same physical pages at
/// every other view of them are written by that too (the write that faulted,
/// or is ours, `crate::host::copy_mapped`, goes through one view): they are
/// clean no longer, whether they are opened as well ([`open_one_view`]) or
/// not.
fn open(g: &mut Guards, start: usize, end: usize) -> usize {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first >= last {
        return 0;
    }
    // Zero-allocation single-block fast path (VEH write faults in `on_write`,
    // `opened_for_writing`, and single-block `writing`/remaps) when unaliased
    // (#1587). Preserves `unguard`'s Plan G2 `protect_partial_block` fallback.
    if first + 1 == last && !g.aliased.contains(first) {
        if !g.protected.contains(first) {
            return 0;
        }
        unguard(g, &[first]);
        return 1;
    }
    let mut blocks: Vec<usize> = g.protected.range(first..last).collect();
    let here = blocks.len();
    let aliased: Vec<usize> = if g.aliased.0.is_empty() {
        Vec::new()
    } else {
        g.aliased.range(first..last).collect()
    };
    if !aliased.is_empty() {
        let one = open_one_view();
        for block in aliased {
            g.unalias(block);
            for other in crate::inplace::pages_of(block * BLOCK) {
                let other = other / BLOCK;
                if one {
                    // Before the first can be written.
                    CLEAN_BITS.clear(other);
                    g.clean.remove(other);
                    PUBLISHED.clear(other);
                    continue;
                }
                g.unalias(other);
                if !(first..last).contains(&other) && g.protected.contains(other) {
                    blocks.push(other);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[1].fetch_add((blocks.len() - here) as u64, std::sync::atomic::Ordering::Relaxed);
    }
    unguard(g, &blocks);
    here
}

/// Gives write access back to `blocks`, guarded ones.
fn unguard(g: &mut Guards, blocks: &[usize]) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // All of them before the first can be written: a write through one is a
    // write of the others' bytes.
    for &block in blocks {
        CLEAN_BITS.clear(block);
        g.protected.remove(block);
        g.clean.remove(block);
        PUBLISHED.clear(block);
    }
    for &block in blocks {
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe {
            if VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) != 0 {
                if !is_guardable_prot(old) {
                    // Not what we left there: the address is other memory's
                    // (code's, say), which keeps its protection.
                    VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut old);
                }
            } else {
                let _ = protect_partial_block(block, PAGE_READWRITE);
            }
        }
        PROTECTED.clear(block);
        crate::heap_hooks::note_unguarded_block(block);
    }
    #[cfg(feature = "diagnostics")]
    if !blocks.is_empty() {
        tally(8, started.elapsed().as_nanos() as u64);
    }
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    // The length is the title's (`fread`'s size times count, saturated).
    let last = at.saturating_add(len).div_ceil(BLOCK);
    if !light() || PROTECTED.any(at / BLOCK, last) {
        let mut g = guards_timed();
        let opened = open(&mut g, at, at.saturating_add(len));
        #[cfg(feature = "diagnostics")]
        {
            tally(6, opened as u64);
            crate::faultbook::note(crate::faultbook::What::Ours, at / BLOCK, last, opened as u64);
        }
        let _ = opened;
    }
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// The kernel writes title memory `[at, at + len)` until what this returns
/// is dropped ([`kernel_writing`]).
pub struct KernelWrite(usize, usize);

/// The runtime is about to have the kernel write title memory
/// `[at, at + len)` (a file read): its guarded blocks are opened, as by
/// [`writing`], and no refresh guards them again before what this returns is
/// dropped, at the end of that call. One that did would make the kernel's
/// write fail (the kernel does not fault into our handler): a read cut
/// short, which the title takes for what the file holds.
pub fn kernel_writing(at: usize, len: usize) -> KernelWrite {
    // The kernel's write does not fault into the handler.
    materialize(at, len);
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    {
        let mut g = guards_timed();
        open(&mut g, at, at.saturating_add(len));
        if len != 0 {
            // Nothing known of them stands while they are left alone.
            let absent: Vec<usize> = g.absent.range(first..last).collect();
            for block in absent {
                g.absent.remove(block);
                ABSENT.clear(block);
                g.just_unmapped.remove(block);
                if g.held.remove(block) {
                    HELD_BITS.clear(block);
                    PUBLISHED.clear(block);
                }
            }
            g.kernel.push((first, last));
        }
    }
    crate::descriptor::host::remapped(at, len);
    KernelWrite(first, if len == 0 { first } else { last })
}

impl Drop for KernelWrite {
    fn drop(&mut self) {
        if self.0 == self.1 {
            return;
        }
        let mut g = guards();
        if let Some(i) = g.kernel.iter().position(|&r| r == (self.0, self.1)) {
            g.kernel.swap_remove(i);
        }
    }
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("all") => 7,
        _ => 1,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            return;
        }
    }
    {
        let mut g = guards();
        let guarded = g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count() as u64;
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if mode & 1 != 0 && guarded != 0 {
            open(&mut g, at, end);
        }
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again - and are, the pages noted written, which also has the next check
/// guard the new view ([`cover`]).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    // (A block is noted in `PROTECTED` ahead of the look at its page's views
    // that did not find this one yet.)
    if !ranges.iter().any(|&(at, n)| PROTECTED.any(at / BLOCK, (at + n).div_ceil(BLOCK))) {
        return;
    }
    // All of them, once one is guarded: another may have been made clean
    // since that look, relying on those that are opened here. And all
    // together: none may be writable while another is clean (who asks about
    // that one by its bits takes no lock).
    let mut g = guards();
    let blocks: Vec<usize> =
        ranges.iter().flat_map(|&(at, n)| g.protected.range(at / BLOCK..(at + n).div_ceil(BLOCK)).collect::<Vec<_>>()).collect();
    #[cfg(feature = "diagnostics")]
    ALIASES[2].fetch_add(blocks.len() as u64, std::sync::atomic::Ordering::Relaxed);
    unguard(&mut g, &blocks);
}

/// The runtime is about to unmap a view of which it maps a part again at
/// once ([`title_memory_unmapping`] of all of it comes next): the title's
/// threads may write through that part before we are told of it
/// ([`views_mapped`]). What is guarded of its pages at other views is opened,
/// and not guarded again before the change is done ([`Remapping`]).
pub fn title_memory_splitting(at: usize, len: usize) {
    let others: Vec<usize> = elsewhere(at, len).into_iter().flat_map(|(_, others)| others).collect();
    if others.is_empty() {
        return;
    }
    let mut g = guards();
    // (The view itself too: the part that stays is read-only until then. And
    // all of them told as written before the first is writable.)
    for &other in &others {
        CLEAN_BITS.clear(other / BLOCK);
        g.clean.remove(other / BLOCK);
        PUBLISHED.clear(other / BLOCK);
    }
    open(&mut g, at, at.saturating_add(len));
    for other in others {
        open(&mut g, other, other + BLOCK);
        if CHANGING.get().0 {
            CHANGING.set((true, true));
            g.changing.push((other / BLOCK, other / BLOCK + 1));
        }
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

// (A module of this file's: `rangelock.rs` beside it.)
#[path = "rangelock.rs"]
pub(crate) mod rangelock;

/// The same, by range (`VICTORY_RANGE_LOCK=1`): a read waits only for a
/// change of mapping whose pages meet its own, and a change only for reads
/// that meet it. While a place streams in the runtime remaps title memory
/// most of the time, and with [`MAPPING`] every texture refresh waited
/// behind every remap and every remap behind the longest refresh (measured
/// in ScarlettPort, `docs/perf-transitions.md` there: up to 550 ms a frame
/// summed over threads at scene changes). Changes still come one at a time.
///
/// A change takes both [`MAPPING`] and this, so a read of either kind is
/// kept out whatever the switch says; a read takes the one the switch says.
static RANGES: rangelock::RangeLock = rangelock::RangeLock::new();

/// `VICTORY_RANGE_LOCK=1`: reads of title memory in place hold only their
/// range ([`RANGES`]); off by default, every read holds [`MAPPING`].
pub(crate) fn range_lock() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    // 0 not asked yet, 1 off, 2 on.
    match RANGE_LOCK.load(Relaxed) {
        0 => {
            let on = std::env::var_os("VICTORY_RANGE_LOCK").is_some_and(|v| v == "1");
            RANGE_LOCK.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
        v => v == 2,
    }
}

static RANGE_LOCK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// [`range_lock`], for the runtime: whether a change of mapping may name
/// the ranges it changes ([`title_memory_remapping_of`]) to some use.
pub fn title_memory_by_range() -> bool {
    range_lock()
}

/// Turns [`range_lock`] on or off from here on (tests of other crates). Safe
/// at any time: a change keeps reads of both kinds out.
#[doc(hidden)]
pub fn set_range_lock(on: bool) {
    RANGE_LOCK.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]). (Fields drop after `drop`, in order: the
/// count of changes is even again before any read begins.)
pub struct Remapping(
    #[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>,
    #[allow(dead_code)] rangelock::RangeWrite<'static>,
    /// When the change began holding, for [`REMAP`].
    std::time::Instant,
);

/// Since the start, for the long-frame line (`host::long_frame`, which takes differences between
/// presents): changes of what title memory shows, the nanoseconds they waited for the lock
/// (reads in place to leave, and other changes ahead of them), and the nanoseconds they held it.
/// Written on the runtime's threads.
pub(crate) static REMAP: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Since the start, as [`REMAP`]: places 0 and 1 are reads of title memory under the mapping or
/// range lock that met a change in progress and had to wait for it, and the nanoseconds they
/// waited. Places 2 and 3 are reads that copied in place without the lock, faulted, and waited
/// for a change to end before trying again ([`change_done`], [`change_over`]), and the
/// nanoseconds they waited. The clock is read only after the uncontended attempt failed, so a
/// read that waits for nothing pays nothing.
pub(crate) static READ_WAITED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Notes a read that waited `since` until now in [`READ_WAITED`], at `place` (0 or 2).
fn read_waited_at(place: usize, since: std::time::Instant) {
    READ_WAITED[place].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    READ_WAITED[place + 1].fetch_add(since.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Notes a read that waited `since` for the lock until now in [`READ_WAITED`].
fn read_waited(since: std::time::Instant) {
    read_waited_at(0, since);
}

/// A shared hold of [`MAPPING`], counting the wait when a change is in the way.
fn mapping_read() -> std::sync::RwLockReadGuard<'static, ()> {
    match MAPPING.try_read() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let since = std::time::Instant::now();
            let guard = MAPPING.read().unwrap_or_else(|e| e.into_inner());
            read_waited(since);
            guard
        }
    }
}

/// A shared hold of `range` in [`RANGES`], counting the wait when a change is in the way.
fn ranges_read(range: rangelock::Range) -> rangelock::RangeRead<'static> {
    if let Some(held) = RANGES.try_read(range) {
        return held;
    }
    let since = std::time::Instant::now();
    let held = RANGES.read(range);
    read_waited(since);
    held
}

impl Drop for Remapping {
    fn drop(&mut self) {
        REMAP[2].fetch_add(self.2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // The change is done: what is there now may be guarded, and any
        // placeholder blocks that were unmapped and not remapped become
        // known-absent holes directly without extra `VirtualProtect`/`VirtualQuery`
        // syscalls on the next guard pass.
        if CHANGING.replace((false, false)).1 {
            let kh = known_holes();
            let mut g = guards();
            g.changing.clear();
            if !g.unmapping_placeholders.0.is_empty() {
                let blocks: Vec<usize> = g.unmapping_placeholders.range(0..usize::MAX).collect();
                g.unmapping_placeholders.0.clear();
                for block in blocks {
                    if !g.protected.contains(block) && !g.foreign.contains(&block) {
                        g.absent.insert(block);
                        ABSENT.set(block);
                        if kh {
                            g.held.insert(block);
                            HELD_BITS.set(block);
                        }
                        g.just_unmapped.insert(block);
                    }
                }
            }
        }
        CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// How often the runtime began or ended a change of what title memory
/// shows: odd while one is under way.
static CHANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// This thread holds [`Remapping`]; and put blocks in
    /// [`Guards::changing`].
    static CHANGING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

/// For [`again_after_change`]: to be asked before what may fail.
pub(crate) fn changes() -> u64 {
    CHANGES.load(std::sync::atomic::Ordering::SeqCst)
}

/// `f` failed to read or write title memory, at some time since [`changes`]
/// said `since`. If the runtime changed a mapping in that time, the pages
/// may have been away for that moment only ([`MAPPING`]): again, when the
/// change is done. Whether `f` did it.
pub(crate) fn again_after_change(since: u64, mut f: impl FnMut() -> bool) -> bool {
    let mut since = since;
    for _ in 0..4 {
        let now = change_done();
        if now == since {
            return false;
        }
        since = now;
        if f() {
            return true;
        }
    }
    false
}

/// Returns when the change of a mapping that is under way, if one is, is
/// over (or has been going on for 2 ms): pages it took away for its moment
/// are back. Another may have begun.
pub(crate) fn change_over() {
    let now = changes();
    if now.is_multiple_of(2) {
        return;
    }
    let started = std::time::Instant::now();
    while changes() == now && started.elapsed().as_millis() < 2 {
        for _ in 0..50 {
            std::hint::spin_loop();
        }
    }
    read_waited_at(2, started);
}

/// [`changes`], when no change is under way (or one has been for a second). A wait is counted in
/// [`READ_WAITED`]; one that is not needed is not timed.
fn change_done() -> u64 {
    let first = changes();
    if first.is_multiple_of(2) {
        return first;
    }
    let since = std::time::Instant::now();
    let done = change_done_waiting();
    read_waited_at(2, since);
    done
}

/// [`change_done`] when a change is under way: spins, then gives the processor away.
fn change_done_waiting() -> u64 {
    let mut tries = 0;
    let mut started = None;
    loop {
        let now = changes();
        if now.is_multiple_of(2) {
            return now;
        }
        tries += 1;
        if tries < 100 {
            std::hint::spin_loop();
            continue;
        }
        if started.get_or_insert_with(std::time::Instant::now).elapsed().as_secs() >= 1 {
            return now;
        }
        // SAFETY: gives the processor to another thread.
        unsafe { windows_sys::Win32::System::Threading::Sleep(u32::from(tries > 200)) };
    }
}

/// Faults of title threads that met a change of mapping and went on after
/// it ([`came_back`]).
static MET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A title thread's access to `at` (`write`: a write) faulted. Whether it
/// can be made now: if a change of mapping is under way, after it.
///
/// The console changes one page's mapping and no other's. Here the rest of
/// a view is unmapped and mapped again ([`MAPPING`]), and a title thread that
/// uses a page of it just then, which the title never gave up, faulted
/// ("reserved, never committed", or read-only for the moment between our
/// forgetting a guarded block and its unmapping). It waits here instead.
/// Memory that is not there with no change under way is not waited for.
fn came_back(at: usize, write: bool) -> bool {
    let there = || {
        if !write {
            return readable_view(at);
        }
        // (A refresh may have guarded the page that came back.)
        open(&mut guards(), at, at + 1) != 0 || writable(at)
    };
    let before = changes();
    if there() || again_after_change(before, there) {
        MET.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    false
}

/// Whether `at` is in a committed page of a view that can be read.
fn readable_view(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == MEM_COMMIT
        && info.Type == MEM_MAPPED
        && is_guardable_prot(info.Protect)
}

/// Title memory that could not be written with what was to go there (what a
/// shader wrote, a title's copy): counted, and said at the 1st, 2nd, 4th, 8th
/// and so on. A page the title unmapped loses nothing by it; a page that is
/// there does.
pub(crate) fn lost(what: &'static str, at: usize, len: usize) {
    static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let there = writable(at);
        tracing::warn!(n, what, at = format_args!("{at:#x}"), len, there, "title memory not written");
    }
}


/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    title_memory_remapping_of(&[rangelock::ALL])
}

/// [`title_memory_remapping`] of the runtime's change of `ranges` (`(at,
/// len)`) alone: every page the change takes away for its moment, views it
/// unmaps and maps again in part included. With `VICTORY_RANGE_LOCK=1` only
/// reads that meet them wait.
pub fn title_memory_remapping_of(ranges: &[(usize, usize)]) -> Remapping {
    // For the title's own threads ([`came_back`]).
    install();
    let met = MET.load(std::sync::atomic::Ordering::Relaxed);
    if met != 0 {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if met >= 2 * SAID.load(std::sync::atomic::Ordering::Relaxed) {
            SAID.store(met, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(met, "accesses of title threads that waited for a change of mapping");
        }
    }
    let asked = std::time::Instant::now();
    let changing = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    let ranges: Vec<rangelock::Range> = ranges.iter().map(|&(at, len)| rangelock::range(at, len)).collect();
    let alone = RANGES.write(&ranges);
    CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    CHANGING.set((true, false));
    let held = std::time::Instant::now();
    REMAP[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    REMAP[1].fetch_add(held.duration_since(asked).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    Remapping(changing, alone, held)
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] Held);

enum Held {
    All(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>),
    Range(#[allow(dead_code)] rangelock::RangeRead<'static>),
}

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    if range_lock() {
        return Reading(Held::Range(ranges_read(rangelock::ALL)));
    }
    Reading(Held::All(mapping_read()))
}

/// [`title_memory_reading`] for a read of `[at, at + len)` alone: with
/// `VICTORY_RANGE_LOCK=1` the runtime may change mappings elsewhere
/// meanwhile, so nothing outside the range may be read in place under it.
pub fn title_memory_reading_of(at: usize, len: usize) -> Reading {
    if range_lock() {
        return Reading(Held::Range(ranges_read(rangelock::range(at, len))));
    }
    title_memory_reading()
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    if range_lock() {
        return RANGES.try_read(rangelock::ALL).map(|r| Reading(Held::Range(r)));
    }
    match MAPPING.try_read() {
        Ok(guard) => Some(Reading(Held::All(guard))),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(Held::All(e.into_inner()))),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// [`title_memory_reading_now`] of `[at, at + len)` alone, as
/// [`title_memory_reading_of`].
pub fn title_memory_reading_of_now(at: usize, len: usize) -> Option<Reading> {
    if range_lock() {
        return RANGES.try_read(rangelock::range(at, len)).map(|r| Reading(Held::Range(r)));
    }
    title_memory_reading_now()
}

/// The runtime mapped title memory `[at, at + len)`: what it shows is new,
/// so it is no longer guarded (nor known unmapped), and read-write.
///
/// The view is there before we are told of it, and a copy's refresh on
/// another thread may have guarded its blocks in between (it finds blocks
/// it knew absent committed, and holds [`GUARDS`], which we wait for).
/// Forgetting such a block and leaving it read-only would make the title's
/// next write to it an access violation nobody takes (`on_write` finds it
/// neither guarded nor writable) and a kernel read into it fail, so the
/// write access is given back.
pub fn title_memory_remapped(at: usize, len: usize) {
    crate::texback::remapped(at, len);
    crate::heap_hooks::note_unguarded(at, len);
    // Preserve `KNOWN_VIEW` across remaps: `title_memory_remapped` is only
    // called for newly mapped `MEM_MAPPED` views, so previously confirmed view
    // blocks remain views and avoid redundant `VirtualQuery` in `guard_batch`.
    open(&mut title_memory_changed(at, len, false, false), at, at.saturating_add(len));
}

/// The runtime is about to unmap title memory `[at, at + len)`: it is
/// nothing of ours any more. Its protection goes with it. Until the change
/// is done ([`Remapping`]) no refresh guards what is there: one that did
/// before the unmapping would leave the address guarded, clean and known by
/// its bits ([`PUBLISHED`]) with no view behind it.
pub fn title_memory_unmapping(at: usize, len: usize) {
    crate::texback::remapped(at, len);
    crate::heap_hooks::note_unguarded(at, len);
    let mut g = title_memory_changed(at, len, true, true);
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let in_remapping = CHANGING.get().0 && len != 0;
    if in_remapping {
        CHANGING.set((true, true));
        match g.changing.last_mut() {
            Some(before) if before.1 == first => before.1 = last,
            _ => g.changing.push((first, last)),
        }
    }
    if first + 1 == last {
        if g.protected.remove(first) {
            CLEAN_BITS.clear(first);
            g.clean.remove(first);
            PUBLISHED.clear(first);
            PROTECTED.clear(first);
        }
    } else if first < last {
        let blocks: Vec<usize> = g.protected.range(first..last).collect();
        for block in blocks {
            CLEAN_BITS.clear(block);
            g.protected.remove(block);
            g.clean.remove(block);
            PUBLISHED.clear(block);
            PROTECTED.clear(block);
        }
    }
    // Whole 64 KiB blocks unmapped inside a reserved placeholder become known-absent
    // holes directly (deferred until `Remapping::drop` if inside a `Remapping`, so
    // `left_alone` invariants hold while the unmap is still in progress).
    let whole_first = at.div_ceil(BLOCK);
    let whole_last = at.saturating_add(len) / BLOCK;
    if whole_first < whole_last {
        let kh = known_holes();
        for_each_placeholder_subrange(whole_first, whole_last, |b_lo, b_hi| {
            if in_remapping {
                g.unmapping_placeholders.insert_all(b_lo..b_hi);
            } else {
                for block in b_lo..b_hi {
                    g.absent.insert(block);
                    ABSENT.set(block);
                    if kh {
                        g.held.insert(block);
                        HELD_BITS.set(block);
                    }
                    g.just_unmapped.insert(block);
                }
            }
        });
    }
}

/// The title is about to free or decommit memory of its own,
/// `[at, at + len)`, or with no length the whole allocation at `at`: what
/// was noted of its blocks (guarded, clean, absent) would be taken for true
/// of the next memory at the address.
pub fn title_memory_freed(at: usize, len: usize) {
    // (With the ray tracing trace on: noted, a free of the whole allocation
    // by the end Windows gives it.)
    if crate::rt::missing_trace::on() {
        let end = if len != 0 { at.saturating_add(len) } else { allocation_end(at, at) };
        crate::rt::missing_trace::note(crate::rt::missing_trace::Kind::Free, 0, at as u64, end.saturating_sub(at) as u64, 0, 0);
    }
    let ro_len = if len != 0 {
        len
    } else if crate::shadow::has_gpu_readonly_from(at) {
        allocation_end(at, at).saturating_sub(at)
    } else {
        0
    };
    crate::shadow::write_combined_freed(at, len);
    // Pages of it held in arenas for shaders that read by address are given
    // back (`crate::memory::title_memory_freed`). No length is the whole
    // allocation, asked of Windows only while some page is held.
    if crate::memory::pages_held() {
        let end = if len != 0 { at.saturating_add(len) } else { allocation_end(at, at) };
        crate::memory::title_memory_freed(at as u64, end as u64);
    }
    crate::shadow::gpu_readonly_freed(at, ro_len);
    // What is in place there (`crate::inplace`) is let go as well: the
    // tables forgot it only when the runtime mapped other pages, so after a
    // free a heap opened on the old memory still answered for the address.
    // (Its heap goes when the last list and slot that hold it do; until
    // then the title's call fails, as it did.)
    if crate::inplace::holds_any() || crate::vulkan_bridge::is_active() {
        let bytes = if len != 0 { len } else { allocation_end(at, at).saturating_sub(at) };
        if bytes != 0 {
            crate::inplace::title_memory_freeing(at, bytes);
        }
    }
    placeholders_freed(at, len);
    let mut g = guards();
    let first = at / BLOCK;
    let noted = [
        g.protected.range(first..).next(),
        g.absent.range(first..).next(),
        g.foreign.range(first..).next().copied(),
        g.known_view.range(first..).next(),
        g.unmapping_placeholders.range(first..).next(),
    ];
    let Some(noted) = noted.into_iter().flatten().min() else {
        return;
    };
    let end = if len != 0 {
        at.saturating_add(len).div_ceil(BLOCK)
    } else {
        allocation_end(at, noted * BLOCK).div_ceil(BLOCK)
    };
    if noted >= end {
        return;
    }
    crate::heap_hooks::note_unguarded(at, (end * BLOCK).saturating_sub(at));
    let known_v: Vec<usize> = g.known_view.range(first..end).collect();
    for block in known_v {
        g.known_view.remove(block);
        KNOWN_VIEW.clear(block);
    }
    let absent: Vec<usize> = g.absent.range(first..end).collect();
    for block in absent {
        g.absent.remove(block);
        ABSENT.clear(block);
        g.just_unmapped.remove(block);
        if g.held.remove(block) {
            HELD_BITS.clear(block);
            PUBLISHED.clear(block);
        }
    }
    if !g.unmapping_placeholders.0.is_empty() {
        let up: Vec<usize> = g.unmapping_placeholders.range(first..end).collect();
        for block in up {
            g.unmapping_placeholders.remove(block);
        }
    }
    let foreign: Vec<usize> = g.foreign.range(first..end).copied().collect();
    for block in foreign {
        g.foreign.remove(&block);
    }
    // (Memory that is still a view is not freed by that call, which fails:
    // it must not stay read-only.)
    open(&mut g, at, end * BLOCK);
}

/// The end of the allocation at `at`, if `inside` lies in it; else `at`.
fn allocation_end(at: usize, inside: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let ask = |address: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
        (n != 0 && info.AllocationBase as usize == at)
            .then(|| (info.BaseAddress as usize).saturating_add(info.RegionSize))
    };
    let mut end = at;
    let mut next = ask(inside.max(at));
    while let Some(to) = next {
        end = to;
        next = ask(to);
    }
    end
}

/// Tells what keeps track of what title memory shows; the guards, with no
/// block of the range known unmapped.
fn title_memory_changed(
    at: usize,
    len: usize,
    clear_known_view: bool,
    is_unmap: bool,
) -> std::sync::MutexGuard<'static, Guards> {
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    crate::inplace::title_memory_freeing_kind(at, len, is_unmap);
    let mut g = guards();
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    if first >= last {
        return g;
    }
    let range = first..last;
    // Nothing of the range is known any more: told as written at the next
    // asking anyway. (A bit left would keep a hole mapped there from being
    // known by its bits.)
    CLEAN_BITS.clear_all(range.start, range.end);
    HELD_BITS.clear_all(range.start, range.end);
    PUBLISHED.clear_all(range.start, range.end);
    BESIDE.clear_all(range.start, range.end);
    // Single-block fast path (common for single-page scatter remaps): zero
    // `Vec` allocations and O(log N) `opened` cleanup under `GUARDS` (#1587).
    if first + 1 == last {
        if clear_known_view && g.known_view.remove(first) {
            KNOWN_VIEW.clear(first);
        }
        g.unmapping_placeholders.remove(first);
        g.just_unmapped.remove(first);
        if g.absent.remove(first) {
            ABSENT.clear(first);
            if g.held.remove(first) {
                PUBLISHED.clear(first);
            }
        }
        if !g.foreign.is_empty() {
            g.foreign.remove(&first);
        }
        if g.aliased.contains(first) {
            g.unalias(first);
        }
        if (hot().is_some() || cfg!(test))
            && let Some((_, h)) = g.opened.get(&first)
            && !h.is_zero()
        {
            g.opened.remove(&first);
        }
        return g;
    }
    if clear_known_view {
        let known_v: Vec<usize> = g.known_view.range(range.clone()).collect();
        for block in known_v {
            g.known_view.remove(block);
            KNOWN_VIEW.clear(block);
        }
    }
    if !g.unmapping_placeholders.0.is_empty() {
        let up: Vec<usize> = g.unmapping_placeholders.range(range.clone()).collect();
        for block in up {
            g.unmapping_placeholders.remove(block);
        }
    }
    if !g.just_unmapped.0.is_empty() {
        let ju: Vec<usize> = g.just_unmapped.range(range.clone()).collect();
        for block in ju {
            g.just_unmapped.remove(block);
        }
    }
    let absent: Vec<usize> = g.absent.range(range.clone()).collect();
    for block in absent {
        g.absent.remove(block);
        ABSENT.clear(block);
        if g.held.remove(block) {
            PUBLISHED.clear(block);
        }
    }
    if !g.foreign.is_empty() {
        let foreign: Vec<usize> = g.foreign.range(range.clone()).copied().collect();
        for block in foreign {
            g.foreign.remove(&block);
        }
    }
    if !g.aliased.0.is_empty() {
        let aliased: Vec<usize> = g.aliased.range(range.clone()).collect();
        for block in aliased {
            g.unalias(block);
        }
    }
    // What the title wrote again and again there was another page ([`hot`]).
    if hot().is_some() || cfg!(test) {
        g.opened.retain(|block, (_, hot)| hot.is_zero() || !range.contains(block));
    }
    g
}

/// The runtime's way to make title memory it mapped only in its books
/// real (`xmem`, `VICTORY_LAZY_VIEWS=1`): `(address, bytes)` makes every
/// such view that overlaps the range a mapping of the host's, and says
/// whether there was one (and all of them could be made).
static LAZY_VIEWS: std::sync::OnceLock<fn(usize, usize) -> bool> = std::sync::OnceLock::new();

/// The runtime maps title memory lazily: views it tells of (as mapped, by
/// [`title_memory_remapped`] and `title_memory_view`) may be no mapping of
/// the host's until something touches them. `materialize` makes them one.
pub fn use_lazy_views(materialize: fn(usize, usize) -> bool) {
    let _ = LAZY_VIEWS.set(materialize);
}

/// Makes title memory `[at, at + len)` that the runtime mapped lazily a
/// mapping of the host's ([`use_lazy_views`]); whether any of it was lazy.
/// Called before every touch of title memory the fault handler below does
/// not see: reads and writes through the kernel, protection changes, and
/// questions to Windows about the pages. (A fault in title memory, the
/// title's or ours, comes to [`install`]'s handler, which asks first.)
pub(crate) fn materialize(at: usize, len: usize) -> bool {
    match soft() {
        Some(soft) => (soft.materialize)(at, len.max(1)),
        None => LAZY_VIEWS.get().is_some_and(|f| f(at, len.max(1))),
    }
}

/// What the runtime gives for the views it keeps in its books alone
/// (`xmem`, `VICTORY_SOFT_VIEWS`): title memory it tells of as mapped
/// ([`title_memory_remapped`], `title_memory_view`) where the host has a
/// placeholder and no view, until the title's CPU touches it.
///
/// With these the GPU side leaves such a view as it is where it can: it
/// reads its bytes from the pages ([`SoftViews::read`], `crate::host`'s
/// reads; a texture all or partly in such views is read through a copy),
/// takes it for committed (`crate::texture::committed`) and guards it in
/// the books ([`protect_here`], [`protect_alias`]: no protection change, no
/// question to the host). Whatever else touches one makes it a mapping of
/// the host's first: a fault, the title's or ours (the handler below), and
/// what that handler does not see ([`materialize`]: our writes through the
/// kernel, the kernel's writes the runtime announces).
pub struct SoftViews {
    /// `(address, bytes)`: makes every such view that overlaps the range a
    /// mapping of the host's; whether there was one and all could be made.
    pub materialize: fn(usize, usize) -> bool,
    /// The same for an access that faulted: `(address, the code's address)`.
    pub fault: fn(usize, usize) -> bool,
    /// `(address, to, bytes)`: if such a view holds `address`, copies its
    /// bytes from there on to `to`, to the view's end at most, and says
    /// `(true, bytes copied)`; else `(false, n)`: the next `n` bytes (up to
    /// `bytes`) are in no such view, and are read as other memory is.
    pub read: fn(usize, *mut u8, usize) -> (bool, usize),
    /// `(address, bytes)`: the parts of the range such views show, in
    /// order, those that touch as one: `(address, bytes)`.
    pub runs: fn(usize, usize) -> Vec<(usize, usize)>,
}

static SOFT_VIEWS: std::sync::OnceLock<SoftViews> = std::sync::OnceLock::new();

/// The runtime keeps views in its books alone ([`SoftViews`]).
pub fn use_soft_views(hooks: SoftViews) {
    let _ = SOFT_VIEWS.set(hooks);
}

pub(crate) fn soft() -> Option<&'static SoftViews> {
    SOFT_VIEWS.get()
}

/// The parts of `[at, at + len)` that views in the runtime's books alone
/// show ([`SoftViews::runs`]); none without such views.
pub(crate) fn soft_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    match soft() {
        Some(soft) if len != 0 => (soft.runs)(at, len),
        _ => Vec::new(),
    }
}

/// Whether a view in the runtime's books alone shows all of `block`.
#[cfg(test)]
fn soft_block(block: usize) -> bool {
    soft_runs(block * BLOCK, BLOCK) == [(block * BLOCK, BLOCK)]
}

/// Since the start: blocks of views in the runtime's books alone guarded
/// there ([`protect_here`]), and such blocks guarded there as another view
/// of a page that is guarded ([`protect_alias`]).
static SOFT_GUARDS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`SOFT_GUARDS`], for the runtime's line about its views.
pub fn soft_view_guards() -> [u64; 2] {
    [0, 1].map(|i| SOFT_GUARDS[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// The runtime made a view it had in its books alone a mapping of the
/// host's, read-write, at `[at, at + len)` ([`SoftViews`]): from now on the
/// title writes through it without a fault. What was guarded of it in the
/// books is opened, and with it every other view of its pages
/// ([`open`]): all of them count as written at the next asking. Called when
/// the view is there (as [`title_memory_remapped`] is), with the runtime's
/// lock on its views held.
pub fn title_memory_made_real(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let mut g = guards();
    open(&mut g, at, at.saturating_add(len));
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
pub(crate) fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        #[cfg(windows)]
        // Counted as a guard fault only once it is one of ours (below): every exception of every thread comes here.
        let mut _fb = crate::frame_bound::on_title_thread(crate::frame_bound::Call::Fault);
        let _fault = crate::timeline::span("a fault looked at");
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const READ: usize = 0;
        const WRITE: usize = 1;
        // A fault of our own copies (`crate::safecopy`): whatever it is, if
        // it is not a block we guard, the copy fails and goes on from there.
        let ours = crate::safecopy::failing_exit(r.ExceptionAddress as usize);
        // SAFETY: as above.
        let context = unsafe { (*info).ContextRecord };
        let fail = move |exit: usize| {
            // SAFETY: the context the system passes, to go on from.
            unsafe { (*context).Rip = exit as u64 };
            EXCEPTION_CONTINUE_EXECUTION
        };
        // Memory the runtime mapped lazily: mapped now, and the access is
        // made again (any access, the title's or ours).
        if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            && r.NumberParameters >= 2
            && match soft() {
                // (Counted by whose code it was: the title's own touch of a
                // view is what the books cannot spare it.)
                Some(soft) => (soft.fault)(r.ExceptionInformation[1], r.ExceptionAddress as usize),
                None => materialize(r.ExceptionInformation[1], 1),
            }
        {
            #[cfg(windows)]
            _fb.own();
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return match ours {
                Some(exit) => fail(exit),
                None if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
                    && r.NumberParameters >= 2
                    && r.ExceptionInformation[0] == READ
                    && came_back(r.ExceptionInformation[1], false) =>
                {
                    EXCEPTION_CONTINUE_EXECUTION
                }
                None => EXCEPTION_CONTINUE_SEARCH,
            };
        }
        // A write to memory: a fault on a block of ours, or one that goes on to the next handler.
        #[cfg(windows)]
        _fb.own();
        let at = r.ExceptionInformation[1];
        let block = at / BLOCK;
        // Descriptor heap hooks: the hooked view heap is written through its hooks
        // only; a write that faults on its guard is one they miss, and is traced
        // (`crate::heap_hooks`; its STRICT switch stops the process there).
        if PROTECTED.any(block, block + 1) {
            crate::heap_hooks::guard_fault(at, r.ExceptionAddress as usize, context);
        }
        if ours.is_none()
            && PROTECTED.any(block, block + 1)
            // SAFETY: the context the system passes, to go on from.
            && crate::titlewrite::store(unsafe { &mut *context }, at)
        {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if unlocked() && PROTECTED.any(block, block + 1) {
            if open_unlocked(block) {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    crate::faultbook::note(crate::faultbook::What::Site, r.ExceptionAddress as usize, block, 0);
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            // Another thread is opening it so: writable once that one's
            // change of protection is done, which its bit says
            // (`OPEN_DONE`); no lock waited for, and Windows not asked
            // (`VICTORY_FAULT_ASK=1`: asked, for 100 microseconds at most,
            // as before).
            let began = std::time::Instant::now();
            if fault_asks() {
                while OPENING.any(block, block + 1) && began.elapsed().as_micros() < 100 {
                    if writable(at) {
                        #[cfg(feature = "diagnostics")]
                        crate::faultbook::note(
                            crate::faultbook::What::Open,
                            block,
                            began.elapsed().as_nanos() as usize,
                            0,
                        );
                        return EXCEPTION_CONTINUE_EXECUTION;
                    }
                    for _ in 0..64 {
                        std::hint::spin_loop();
                    }
                }
            } else {
                // The change itself took 0.6 to 0.75 ms where the address
                // space was busy (FoxHound timelines opt8): waited for that
                // long and a little more, yielding after the first 100 us.
                const LONGEST: u128 = 2_000;
                const MOST: u32 = 8;
                while OPENING.any(block, block + 1) {
                    if OPEN_DONE.any(block, block + 1) {
                        if ours.is_none() && again(at, MOST) {
                            #[cfg(feature = "diagnostics")]
                            crate::faultbook::note(
                                crate::faultbook::What::Open,
                                block,
                                began.elapsed().as_nanos() as usize,
                                0,
                            );
                            return EXCEPTION_CONTINUE_EXECUTION;
                        }
                        break;
                    }
                    let us = began.elapsed().as_micros();
                    if us >= LONGEST {
                        break;
                    }
                    if us < 100 {
                        for _ in 0..64 {
                            std::hint::spin_loop();
                        }
                    } else {
                        std::thread::yield_now();
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            FAULTS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // Another thread may have opened the block since this one faulted
        // (then nothing waits for the lock), and a copy may have guarded it
        // again since that (then it is ours again, not read-only for some
        // other reason).
        for n in 0..3 {
            // Guarded no more: opened, and settled, since this thread
            // faulted. The write is made again, once, before Windows is
            // asked.
            if !PROTECTED.any(block, block + 1)
                && ((n == 0 && ours.is_none() && !fault_asks() && again(at, 1)) || writable(at))
            {
                #[cfg(feature = "diagnostics")]
                crate::faultbook::note(crate::faultbook::What::Open, block, 0, 0);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            #[cfg(feature = "diagnostics")]
            let began = std::time::Instant::now();
            // (Let go again before the next look: the runtime wants the
            // guards to end a change.)
            let mut g = guards();
            #[cfg(feature = "diagnostics")]
            let waited = began.elapsed();
            let opened = open(&mut g, at, at + 1);
            if opened != 0 {
                g.opened(block);
                drop(g);
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    let ns = waited.as_nanos().min(u128::from(u32::MAX)) as usize;
                    let held = (began.elapsed() - waited).as_nanos() as u64;
                    FAULTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    FAULTS[1].fetch_add(ns as u64, std::sync::atomic::Ordering::Relaxed);
                    FAULTS[2].fetch_add(held, std::sync::atomic::Ordering::Relaxed);
                    crate::faultbook::note(crate::faultbook::What::Fault, block, opened << 32 | ns, held);
                    crate::faultbook::note(crate::faultbook::What::Site, r.ExceptionAddress as usize, block, 0);
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        if writable(at) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        match ours {
            Some(exit) => fail(exit),
            None if came_back(at, true) => EXCEPTION_CONTINUE_EXECUTION,
            None => EXCEPTION_CONTINUE_SEARCH,
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// The protection of the one kernel page at `at`, from a working-set query
/// (`QueryWorkingSetEx`, one entry: no walk of the run of pages that share
/// a protection, which is what `VirtualQuery` does). `None` when the switch
/// `VICTORY_PAGE_ASK=0` is off, the call fails, or the page is not in the
/// working set (the protection is only valid for pages that are): the
/// caller then asks the region as before.
fn page_protection(at: usize) -> Option<u32> {
    use windows_sys::Win32::System::ProcessStatus::{
        K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if !crate::toggled!("VICTORY_PAGE_ASK") {
        return None;
    }
    // SAFETY: plain data.
    let mut info: PSAPI_WORKING_SET_EX_INFORMATION = unsafe { std::mem::zeroed() };
    info.VirtualAddress = (at & !0xfff) as *mut _;
    // SAFETY: one entry of the size given; our own process.
    let asked = unsafe {
        K32QueryWorkingSetEx(
            GetCurrentProcess(),
            (&raw mut info).cast(),
            size_of::<PSAPI_WORKING_SET_EX_INFORMATION>() as u32,
        )
    } != 0;
    // SAFETY: plain data the query filled in.
    let flags = unsafe { info.VirtualAttributes.Flags };
    // Bit 0: in the working set. Bits 4..15: the Win32 protection.
    (asked && flags & 1 != 0).then_some(((flags >> 4) & 0x7ff) as u32)
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // One page asked about, not the whole run like it.
    if let Some(protection) = page_protection(at) {
        return protection == PAGE_READWRITE;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

/// A runtime that keeps views in its books alone, for tests
/// ([`use_soft_views`]; one set of hooks for the whole test process).
#[cfg(test)]
pub(crate) mod test_books {
    /// What that runtime keeps in its books alone: address, bytes, and
    /// where their pages are (0: nowhere, never read); apart from each other.
    pub(crate) static IN_BOOKS: std::sync::Mutex<Vec<(usize, usize, usize)>> = std::sync::Mutex::new(Vec::new());

    /// Its hooks: the views are [`IN_BOOKS`], read from their pages; it
    /// makes none real itself.
    pub(crate) fn books() {
        super::use_soft_views(super::SoftViews {
            materialize: |_, _| false,
            fault: |_, _| false,
            read: |at, to, len| {
                let views = IN_BOOKS.lock().unwrap_or_else(|e| e.into_inner());
                let readable = |view: &&(usize, usize, usize)| view.2 != 0 && (view.0..view.0 + view.1).contains(&at);
                if let Some(&(base, bytes, pages)) = views.iter().find(readable) {
                    let n = (base + bytes - at).min(len);
                    // SAFETY: the test's pages hold the view's bytes, and
                    // its `to` as many as it asked for.
                    unsafe { std::ptr::copy_nonoverlapping((pages + (at - base)) as *const u8, to, n) };
                    return (true, n);
                }
                let next = views.iter().filter(|view| view.2 != 0).map(|view| view.0).filter(|&base| base > at).min();
                (false, next.map_or(len, |next| (next - at).min(len)))
            },
            runs: |at, len| {
                let views = IN_BOOKS.lock().unwrap_or_else(|e| e.into_inner());
                let mut runs: Vec<(usize, usize)> = views
                    .iter()
                    .map(|&(base, bytes, _)| (base.max(at), (base + bytes).min(at + len)))
                    .filter(|&(from, to)| from < to)
                    .map(|(from, to)| (from, to - from))
                    .collect();
                runs.sort_unstable();
                runs
            },
        });
    }
}

#[cfg(test)]
mod parts_tests {
    use super::*;

    #[test]
    fn the_parts_of_a_page_written_since_it_was_taken() {
        let mut j = Journal {
            written: Written::new(),
            parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
            ahead: Vec::new(),
            ahead_asked: 0,
            kept: false,
            sync_epochs: false,
        };
        assert_eq!(j.parts_since(7, 0), WHOLE);
        assert_eq!(j.note(7, WHOLE, 3), 0);
        // Parts 0 and 5 at 4, part 5 again at 6: at 2 the whole page is due.
        assert_eq!(j.note(7, 0b10_0001, 4), 3);
        assert_eq!(j.note(7, 0b10_0000, 6), 4);
        assert_eq!(j.parts_since(7, 2), WHOLE);
        assert_eq!(j.parts_since(7, 3), 0b10_0001);
        assert_eq!(j.parts_since(7, 4), 0b10_0000);
        assert_eq!(j.parts_since(7, 5), 0b10_0000);
        assert_eq!(j.parts_since(7, 6), 0);
        // Written whole: all of it, whoever took it before.
        assert_eq!(j.note(7, WHOLE, 8), 6);
        assert_eq!(j.parts_since(7, 7), WHOLE);
        // A page never written before: what was not named was never written.
        assert_eq!(j.note(9, 0b100, 9), 0);
        assert_eq!(j.parts_since(9, 5), 0b100);
    }

    #[test]
    fn page_epochs_checks_single_and_multi_page_ranges() {
        use std::sync::atomic::AtomicU64;
        let table = PageEpochs::new();
        let taken = [AtomicU64::new(5), AtomicU64::new(5), AtomicU64::new(5), AtomicU64::new(5)];
        // Untouched region: all within when taken != 0.
        assert!(table.all_within(100, 101, &taken[..1], 0));
        assert!(table.all_within(100, 104, &taken, 0));
        // Untaken page (0) with ranged == 0 returns false; with ranged >= write returns true.
        let untaken = [AtomicU64::new(0)];
        assert!(!table.all_within(100, 101, &untaken, 0));
        assert!(table.all_within(100, 101, &untaken, 5));
        // Writing page 102 at epoch 6 invalidates [100, 104) and [102, 103), not [100, 102).
        table.set(102, 6);
        assert!(table.all_within(100, 102, &taken[..2], 0));
        assert!(!table.all_within(102, 103, &taken[2..3], 0));
        assert!(!table.all_within(100, 104, &taken, 0));
        assert!(table.all_within(100, 104, &taken, 6));
        // Cross-L1 / L0 boundary page (beyond 64 MiB and 4 GiB) works cleanly.
        let high = (1usize << 16) + 1025;
        table.set(high, 12);
        let one = [AtomicU64::new(11)];
        assert!(!table.all_within(high, high + 1, &one, 0));
        assert!(table.all_within(high, high + 1, &one, 12));
    }
}

#[cfg(test)]
mod written_tests {
    use std::collections::BTreeMap;

    use super::Written;

    /// A number spread over the pages, deterministic: the same sequence every
    /// run, so a failure says where.
    fn spread(seed: &mut u64, n: usize) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed as usize) % n
    }

    /// The pieces of [`Written`] answer as the tree they replaced did, for
    /// a page's asking and for a range's pages, and a page noted again says
    /// the asking it had.
    #[test]
    fn the_pieces_hold_what_the_tree_held() {
        let mut written = Written::new();
        let mut model: BTreeMap<usize, u64> = BTreeMap::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut got = Vec::new();
        assert_eq!(written.get(5), 0);
        for turn in 1..4_000u64 {
            // (Pages over some 40 pieces, so they are grown and hit out of
            // order; 20,000 pages in all.)
            let page = spread(&mut seed, 20_000);
            assert_eq!(written.note(page, turn), model.insert(page, turn).unwrap_or(0));
            assert_eq!(written.get(page), turn);
            let first = spread(&mut seed, 20_000);
            // Short ranges, as a refresh's, and now and then one across
            // several pieces, as a texture's.
            let long = spread(&mut seed, 8) == 0;
            let last = first + 1 + spread(&mut seed, if long { 1_200 } else { 8 });
            written.range_into(first, last, &mut got);
            let want: Vec<(usize, u64)> =
                model.range(first..last).map(|(&page, &write)| (page, write)).collect();
            assert_eq!(got, want, "{first}..{last}");
        }
        // An empty or backwards range gives nothing, and clears `out`.
        written.range_into(10, 10, &mut got);
        assert!(got.is_empty());
        written.range_into(10, 3, &mut got);
        assert!(got.is_empty());
    }

    /// Not run with the suite: `cargo test --release -p victory-gpu --lib --
    /// --ignored a_look_at_a_page_costs`. What an asking about one page costs,
    /// the tree the journal held against the pieces it holds now, at the size
    /// the journal reaches late in a long run (100,000 pages written).
    #[test]
    #[ignore]
    fn a_look_at_a_page_costs_less_in_pieces_than_in_a_tree() {
        use std::time::Instant;
        const PAGES: usize = 100_000;
        const LOOKS: usize = 100_000;
        let mut written = Written::new();
        let mut tree: BTreeMap<usize, u64> = BTreeMap::new();
        for page in 0..PAGES {
            written.note(page, page as u64 + 1);
            tree.insert(page, page as u64 + 1);
        }
        // Pages spread over the whole map, a page a look.
        let looks: Vec<usize> = (0..LOOKS).map(|i| (i * 7_919) % PAGES).collect();
        let mut sink = 0u64;
        let mut pages = Vec::new();
        let began = Instant::now();
        for &page in &looks {
            sink += tree.range(page..page + 1).map(|(_, &write)| write).sum::<u64>();
        }
        let tree_ns = began.elapsed().as_nanos() as f64 / LOOKS as f64;
        let began = Instant::now();
        for &page in &looks {
            written.range_into(page, page + 1, &mut pages);
            sink += pages.iter().map(|&(_, write)| write).sum::<u64>();
        }
        let pieces_ns = began.elapsed().as_nanos() as f64 / LOOKS as f64;
        println!("a page's asking: {tree_ns:.0} ns in a tree of {PAGES},");
        println!("  {pieces_ns:.0} ns in its piece ({sink})");
        assert!(pieces_ns * 2.0 < tree_ns, "{tree_ns:.0} ns against {pieces_ns:.0} ns");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// The working-set answer for a page is the protection the region query
    /// reports for it, whenever it gives one.
    #[test]
    fn page_protection_agrees_with_the_region_query() {
        // With the switch off the query is disabled on purpose: nothing to check.
        if !crate::toggled!("VICTORY_PAGE_ASK") {
            eprintln!("VICTORY_PAGE_ASK=0: working-set query disabled, test skipped");
            return;
        }
        use windows_sys::Win32::System::Memory::{
            MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualProtect, VirtualQuery,
        };
        // SAFETY: a private allocation of two kernel pages, released below.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        };
        assert!(!base.is_null());
        let at = base as usize;
        // Touched, so that both pages are in the working set.
        // SAFETY: inside the allocation.
        unsafe {
            (base as *mut u8).write_volatile(1);
            (base as *mut u8).add(4096).write_volatile(1);
        }
        let mut old = 0;
        // SAFETY: the second page of the allocation.
        let protected =
            unsafe { VirtualProtect((at + 4096) as *const _, 4096, PAGE_READONLY, &mut old) };
        assert_ne!(protected, 0);
        for (page, wanted) in [(at, PAGE_READWRITE), (at + 4096, PAGE_READONLY)] {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(page as *const _, &mut info, size_of_val(&info)) };
            assert_eq!(info.Protect, wanted);
            // Any byte of the page answers for the page. The read-write page
            // was just written, so the working set must hold it and answer;
            // the read-only page was only protected, so it may give no answer.
            let asked = page_protection(page + 17);
            if page == at {
                assert_eq!(asked, Some(PAGE_READWRITE));
            } else if let Some(asked) = asked {
                assert_eq!(asked, info.Protect);
            }
        }
        assert_eq!(writable(at), true);
        assert_eq!(writable(at + 4096), false);
        // SAFETY: the allocation made above.
        unsafe { VirtualFree(base, 0, MEM_RELEASE) };
    }

    // no views are registered in these tests, so `elsewhere` adds nothing and
    // only the widened range of the write itself is left.
    #[test]
    fn written_ranges_widen_to_whole_pages() {
        assert_eq!(written_ranges(0x1_0010, 0x20), vec![(0x1_0000, 0x2_0000)]);
    }

    #[test]
    fn written_ranges_cross_a_page_line_as_one_range() {
        assert_eq!(written_ranges(0x1_fff0, 0x20), vec![(0x1_0000, 0x3_0000)]);
    }

    #[test]
    fn written_ranges_of_nothing_are_empty() {
        assert!(written_ranges(0x1_0010, 0).is_empty());
    }

    #[test]
    fn written_ranges_ending_on_a_page_line_do_not_widen() {
        assert_eq!(written_ranges(0x1_0000, PAGE), vec![(0x1_0000, 0x2_0000)]);
    }

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        let _one = crate::watch::one_view_test();
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        // The journal may hold pages of another test's memory that was here.
        let (none, before) = writes(start, end, false).expect("watched");
        assert!(before.iter().all(|&(_, w)| w < none), "{before:?}");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        let new = |w: Vec<(usize, u64)>| w.into_iter().filter(|w| w.1 > none).collect::<Vec<_>>();
        assert_eq!(new(after), [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(new(again), [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        let _one = crate::watch::one_view_test();
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // Before the view goes, as the runtime does: the address may be
        // another test's the moment it is free.
        title_memory_unmapping(view, 2 * BLOCK);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
    }

    /// A placeholder of `blocks` blocks, each its own.
    fn placeholder(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder, split.
        unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            for block in 0..blocks - 1 {
                assert_ne!(
                    VirtualFree((p + block * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                    0
                );
            }
            p
        }
    }

    /// Private memory of `protect` in place of the placeholder of one block.
    fn private_at(at: usize, protect: u32) {
        use windows_sys::Win32::System::Memory::{MEM_REPLACE_PLACEHOLDER, VirtualAlloc2};
        // SAFETY: our placeholder.
        let got = unsafe {
            VirtualAlloc2(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                at as *const _,
                BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                protect,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(got as usize, at);
    }

    fn protection(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data the query fills in.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(at as *const _, &mut info, size_of_val(&info));
            info.Protect
        }
    }

    /// A refresh between the opening of a kernel read's destination and the
    /// read itself leaves it open: the read lands, and is seen.
    #[test]
    fn a_refresh_leaves_open_what_the_kernel_is_writing() {
        let _one = crate::watch::one_view_test();
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        let pages = |block: usize| at / PAGE + block..at / PAGE + block + 1;
        assert!(writes(at, at + 2 * BLOCK, true).is_some());
        assert!(published(at, at + 2 * BLOCK) || !light());
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        file.rewind().unwrap();
        let writing = kernel_writing(at + 100, 13);
        // The refresh: the block being written is new to it every time, and
        // stays open; the other is as it was.
        for _ in 0..2 {
            assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
            let (now, found) = writes(at, at + BLOCK, true).expect("a view");
            assert!(found.contains(&(at / PAGE, now)));
            assert!(writable(at) && !writable(at + BLOCK));
            assert!(!published(at, at + BLOCK));
        }
        // SAFETY: 13 bytes of our view, nothing else refers to them.
        let into = unsafe { std::slice::from_raw_parts_mut((at + 100) as *mut u8, 13) };
        assert_eq!(file.read(into).expect("the kernel's write lands"), 13);
        assert_eq!(into, b"from the disk");
        drop(writing);
        // Seen by the next refresh, and guarded again.
        assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
        assert!(!writable(at));
        assert_eq!(guard(at, at + 2 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    /// A hole the kernel is to write is no known hole meanwhile, nor is one
    /// the runtime has begun to change; after that it is again.
    #[test]
    fn what_is_left_alone_is_no_known_hole() {
        let _one = crate::watch::one_view_test();
        let p = placeholder(3);
        let known = |block: usize| published(p + block * BLOCK, p + (block + 1) * BLOCK);
        let ask = || writes(p, p + 3 * BLOCK, true).expect("as a view");
        ask();
        let holes = known_holes();
        assert!((0..3).all(known) == holes);
        let writing = kernel_writing(p + BLOCK + 5, 100);
        for _ in 0..2 {
            assert!(known(0) == holes && !known(1) && known(2) == holes);
            let (now, written) = ask();
            assert!(written.contains(&(p / PAGE + 1, now)));
            assert!(written.iter().all(|w| w.0 == p / PAGE + 1 || w.1 < now));
        }
        assert!(!guards().held.contains(p / BLOCK + 1));
        drop(writing);
        ask();
        assert!((0..3).all(known) == holes);
        {
            let _changing = title_memory_remapping();
            title_memory_unmapping(p, BLOCK);
            ask();
            assert!(!known(0) && !guards().held.contains(p / BLOCK));
        }
        ask();
        assert!((0..3).all(known) == holes);
        title_memory_freed(p, BLOCK);
        assert!(!known(0) && !guards().held.contains(p / BLOCK));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A refresh during a change of mapping guards nothing the runtime has
    /// begun to unmap: no note of it stays behind.
    #[test]
    fn nothing_is_guarded_between_our_forgetting_it_and_its_unmapping() {
        let _one = crate::watch::one_view_test();
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of a block, mapped read-write.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        assert!(writes(at, at + BLOCK, true).is_some());
        let changing = title_memory_remapping();
        title_memory_unmapping(at, BLOCK);
        assert!(writes(at, at + BLOCK, true).is_some());
        {
            let g = guards();
            assert!(!g.protected.contains(at / BLOCK) && !g.clean.contains(at / BLOCK));
        }
        assert!(!published(at, at + BLOCK));
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
        drop(changing);
        assert!(!guards().left_alone(at / BLOCK));
    }

    /// Memory at an address where blocks were guarded or absent is not
    /// taken for them: code stays code, private memory is not guarded.
    #[test]
    fn other_memory_at_a_guarded_address_keeps_its_protection() {
        let _one = crate::watch::one_view_test();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MapViewOfFile3, PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE, UnmapViewOfFile2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let p = placeholder(3);
        // SAFETY: a section's block in place of the first placeholder.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile3(
                section,
                GetCurrentProcess(),
                p as *const _,
                0,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(view.Value as usize, p);
        // One block guarded, two absent.
        assert_eq!(guard(p, p + 3 * BLOCK).map(|w| w.len()), Some(3));
        // Not told of what comes: the view goes, code is there; and private
        // memory in the holes.
        // SAFETY: our view.
        assert_ne!(unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) }, 0);
        private_at(p, PAGE_EXECUTE_READ);
        private_at(p + BLOCK, PAGE_READWRITE);
        private_at(p + 2 * BLOCK, PAGE_EXECUTE_READWRITE);
        // (The runtime's allocations it tells of, or the holes stay known.)
        title_memory_allocated(p + BLOCK, 2 * BLOCK);
        let as_made = || {
            assert_eq!(protection(p), PAGE_EXECUTE_READ);
            assert_eq!(protection(p + BLOCK), PAGE_READWRITE);
            assert_eq!(protection(p + 2 * BLOCK), PAGE_EXECUTE_READWRITE);
        };
        let holes = [p / PAGE + 1, p / PAGE + 2];
        for _ in 0..2 {
            let written = guard(p, p + 3 * BLOCK).expect("as a view");
            assert!(holes.iter().all(|page| written.contains(page)), "copied every time");
            as_made();
            let g = guards();
            assert!(holes.iter().all(|&block| !g.held.contains(block) && !g.absent.contains(block)));
        }
        writing(p, BLOCK);
        as_made();
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our allocations.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// Memory the title frees leaves no note of its blocks, whether it names
    /// its length or the allocation.
    #[test]
    fn freed_memory_leaves_no_notes() {
        let _one = crate::watch::one_view_test();
        let p = placeholder(3);
        let noted = |block: usize| {
            let g = guards();
            let block = p / BLOCK + block;
            g.protected.contains(block) || g.clean.contains(block) || g.absent.contains(block)
        };
        assert!(guard(p, p + 3 * BLOCK).is_some());
        assert!(noted(0) && noted(1) && noted(2));
        // The middle allocation.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(0) && !noted(1) && noted(2));
        title_memory_freed(p, BLOCK);
        assert!(!noted(0) && noted(2));
        // Nothing noted there: nothing to do, and nothing beside it.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(2));
        title_memory_freed(p + 2 * BLOCK, 0);
        assert!(!noted(2));
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A write between another thread's asking about a range and the second
    /// part of a submission's one asking is later than what that thread
    /// copied.
    #[test]
    fn the_rest_of_the_one_asking_has_a_number_of_its_own() {
        let _one = crate::watch::one_view_test();
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        // One range: `ask_ahead` leaves it.
        let ranges = [(p, p + 4 * PAGE)];
        ask_ahead(&ranges);
        let (copied, _) = writes(p, p + 4 * PAGE, false).expect("watched");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        ask_rest(&ranges);
        let last = journal().written.get(p / PAGE + 1);
        ask_once_end();
        assert!(last > copied, "{last:?} is not after {copied}");
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// Page ranges for the tests of the asked-ahead list: `count` of them
    /// from `next`, with starts below `span` and one to `longest` pages
    /// each, so that at a small `span` many overlap, touch or repeat.
    fn some_ranges(next: &mut impl FnMut(usize) -> usize, count: usize, span: usize, longest: usize) -> Vec<(usize, usize)> {
        (0..count)
            .map(|_| {
                let first = next(span);
                (first, first + 1 + next(longest))
            })
            .collect()
    }

    /// The list in order answers as the walk of the list as asked did, and
    /// what it answers besides (a query across asked ranges that touch or
    /// overlap) is pages that were all asked.
    #[test]
    fn the_asked_ahead_list_in_order_answers_as_the_walk_did() {
        let mut seed = 1u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        // The walk this replaces, on the list as it was asked.
        let walked = |raw: &[(usize, usize)], first: usize, last: usize| raw.iter().any(|&(a, b)| a <= first && last <= b);
        // How often the list in order held a query the walk did not: the
        // one answer that differs must come up, or it was not tested.
        let mut across = 0;
        for round in 0..400 {
            // Crowded lists and sparse ones; an empty one now and then.
            let (span, longest) = [(40, 6), (200, 12), (2000, 30)][round % 3];
            let count = if round % 57 == 56 { 0 } else { 1 + next(40) };
            let raw = some_ranges(&mut next, count, span, longest);
            let mut ahead = raw.clone();
            ahead_normalize(&mut ahead);
            // In order, apart: no two share a page or touch, none is empty.
            assert!(ahead.iter().all(|&(a, b)| a < b), "round {round}: {ahead:?}");
            assert!(ahead.windows(2).all(|w| w[0].1 < w[1].0), "round {round}: {ahead:?}");
            // The same pages as were asked, no more and no fewer.
            for page in 0..span + longest + 2 {
                assert_eq!(
                    ahead.iter().any(|&(a, b)| a <= page && page < b),
                    raw.iter().any(|&(a, b)| a <= page && page < b),
                    "round {round}: page {page} of {raw:?} in {ahead:?}"
                );
            }
            let mut queries = Vec::new();
            for _ in 0..300 {
                // Anywhere, empty ones (first == last) among them.
                let first = next(span + longest + 2);
                queries.push((first, first + next(longest + 3)));
            }
            for &(a, b) in &raw {
                // The asked ranges themselves, their ends as empty queries,
                // and across each end by a page, where two that touch meet.
                queries.extend([(a, b), (a, a), (b, b), (a + 1, b), (a, b + 1), (b - 1, b + 1)]);
                queries.extend(a.checked_sub(1).map(|before| (before, a + 1)));
            }
            for (first, last) in queries {
                let held = ahead_holds(&ahead, first, last);
                if walked(&raw, first, last) {
                    assert!(held, "round {round}: [{first}, {last}) was held by one of {raw:?}, not by {ahead:?}");
                }
                if held {
                    // Each page lies in a range that was asked.
                    for page in first..last {
                        assert!(
                            raw.iter().any(|&(a, b)| a <= page && page < b),
                            "round {round}: page {page} of [{first}, {last}) was never asked: {raw:?}"
                        );
                    }
                    across += usize::from(!walked(&raw, first, last));
                }
                if first == last {
                    // An empty query holds no page: the two agree exactly.
                    assert_eq!(held, walked(&raw, first, last), "round {round}: [{first}, {last}) of {raw:?}");
                }
            }
        }
        assert!(across > 0, "no query lay across two asked ranges");
        // By hand: two that touch are one, and a query across them is held;
        // a page between two keeps them apart, and a query across is not.
        let mut ahead = vec![(30, 40), (10, 20), (20, 30), (41, 50)];
        ahead_normalize(&mut ahead);
        assert_eq!(ahead, [(10, 40), (41, 50)]);
        assert!(ahead_holds(&ahead, 15, 35) && ahead_holds(&ahead, 10, 40) && ahead_holds(&ahead, 41, 50));
        assert!(!ahead_holds(&ahead, 39, 42) && !ahead_holds(&ahead, 9, 11) && !ahead_holds(&ahead, 49, 51));
        assert!(!ahead_holds(&[], 0, 0) && !ahead_holds(&[], 3, 4));
    }

    /// Ranges added one at a time leave the list as putting them all in
    /// order at once does, in whatever order they come.
    #[test]
    fn ranges_added_one_at_a_time_are_the_list_in_order() {
        let mut seed = 7u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for round in 0..400 {
            let (span, longest) = [(40, 6), (200, 12), (2000, 30)][round % 3];
            let count = 1 + next(60);
            let mut raw = some_ranges(&mut next, count, span, longest);
            // Empty ranges, which neither way keeps.
            raw.push((next(span), 0));
            let at = next(span);
            let place = next(raw.len());
            raw.insert(place, (at, at));
            let mut added = Vec::new();
            for (i, &(first, last)) in raw.iter().enumerate() {
                ahead_add(&mut added, first, last);
                // In order after every one of them, not only at the end.
                let mut so_far = raw[..=i].to_vec();
                ahead_normalize(&mut so_far);
                assert_eq!(added, so_far, "round {round}: after {i} of {raw:?}");
            }
            // A range the list holds already changes nothing.
            let before = added.clone();
            for &(first, last) in &raw {
                ahead_add(&mut added, first, last);
            }
            assert_eq!(added, before, "round {round}: {raw:?}");
        }
        // The cases by hand: alone, touching before and after, bridging
        // two, inside one, swallowing several, at either end of the list.
        let mut ahead = vec![(10, 20), (30, 40), (50, 60)];
        ahead_add(&mut ahead, 22, 25);
        assert_eq!(ahead, [(10, 20), (22, 25), (30, 40), (50, 60)]);
        ahead_add(&mut ahead, 20, 21);
        assert_eq!(ahead, [(10, 21), (22, 25), (30, 40), (50, 60)]);
        ahead_add(&mut ahead, 28, 30);
        assert_eq!(ahead, [(10, 21), (22, 25), (28, 40), (50, 60)]);
        ahead_add(&mut ahead, 21, 22);
        assert_eq!(ahead, [(10, 25), (28, 40), (50, 60)]);
        ahead_add(&mut ahead, 12, 18);
        assert_eq!(ahead, [(10, 25), (28, 40), (50, 60)]);
        ahead_add(&mut ahead, 26, 70);
        assert_eq!(ahead, [(10, 25), (26, 70)]);
        ahead_add(&mut ahead, 0, 3);
        ahead_add(&mut ahead, 80, 90);
        assert_eq!(ahead, [(0, 3), (10, 25), (26, 70), (80, 90)]);
    }

    /// What looking a range up in the asked-ahead list costs, walked as it
    /// was and halved as it is: a list and a count of lookups the size of
    /// a submission's in the world (`VICTORY_BENCH_RANGES`,
    /// `VICTORY_BENCH_LOOKUPS` for others). The list is made of ranges
    /// that lie apart, so both ways look through as many.
    #[test]
    #[ignore]
    fn asked_ahead_walked_and_halved() {
        let of = |name: &str, or: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
        let (ranges, lookups) = (of("VICTORY_BENCH_RANGES", 1887).max(1), of("VICTORY_BENCH_LOOKUPS", 6000));
        let mut seed = 3u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        // One to sixteen pages each, a gap of one to sixty-four between.
        let mut raw = Vec::with_capacity(ranges);
        let mut at = 0x1_0000usize;
        for _ in 0..ranges {
            at += 1 + next(64);
            let last = at + 1 + next(16);
            raw.push((at, last));
            at = last;
        }
        let mut ahead = raw.clone();
        ahead_normalize(&mut ahead);
        assert_eq!(ahead, raw);
        // The lookups a submission makes: each for a range inside one asked.
        let queries: Vec<(usize, usize)> = (0..lookups)
            .map(|_| {
                let (a, b) = raw[next(raw.len())];
                let first = a + next(b - a);
                (first, first + 1 + next(b - first))
            })
            .collect();
        let rounds = 20u32;
        let (mut walked, mut halved) = (0usize, 0usize);
        let began = std::time::Instant::now();
        for _ in 0..rounds {
            for &(first, last) in &queries {
                walked += usize::from(std::hint::black_box(&raw).iter().any(|&(a, b)| a <= first && last <= b));
            }
        }
        let walking = began.elapsed();
        let began = std::time::Instant::now();
        for _ in 0..rounds {
            for &(first, last) in &queries {
                halved += usize::from(ahead_holds(std::hint::black_box(&ahead), first, last));
            }
        }
        let halving = began.elapsed();
        assert_eq!(walked, halved);
        assert_eq!(walked, lookups * rounds as usize);
        println!(
            "{lookups} lookups in {ranges} ranges: walked {:.3} ms, halved {:.3} ms",
            walking.as_secs_f64() * 1e3 / f64::from(rounds),
            halving.as_secs_f64() * 1e3 / f64::from(rounds),
        );
    }

    /// A touching unwatched or separate reservation next to a write-watched
    /// piece must not prevent `ask_rest` from caching the watched piece.
    #[test]
    fn ask_rest_falls_back_per_piece_when_touching_unwatched_neighbour() {
        // SAFETY: a fresh write-watched allocation and optional touching
        // unwatched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let q = unsafe {
            VirtualAlloc((p + 2 * PAGE) as *mut _, 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        // Clear initial write-watch bits, then write page 1 of `p`.
        let _ = writes(p, p + 2 * PAGE, false).expect("watched");
        // SAFETY: committed page of `p`.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(7) };
        let ranges = [(p, p + 2 * PAGE), (p + 2 * PAGE, p + 4 * PAGE)];
        ask_once_end();
        ask_rest(&ranges);
        let got = asked(p, p + 2 * PAGE);
        let unwatched = asked(p + 2 * PAGE, p + 4 * PAGE);
        ask_once_end();
        assert!(got.is_some(), "watched piece touching unwatched neighbour was not cached");
        assert!(
            got.unwrap().1.iter().any(|&(page, _)| page == p / PAGE + 1),
            "write to watched piece was not recorded"
        );
        assert!(unwatched.is_none());
        // SAFETY: our allocations.
        unsafe {
            if q != 0 {
                VirtualFree(q as *mut _, 0, MEM_RELEASE);
            }
            VirtualFree(p as *mut _, 0, MEM_RELEASE);
        }
    }

    /// An asking begun on the thread kept for it is made when it has been
    /// waited for, and a range it did not hold is asked for afterwards.
    /// (Other tests end the asking that stands at any time: what is looked at
    /// here is what the askings noted, which stays.)
    #[test]
    fn an_asking_begun_first_is_made_and_more_is_asked_for() {
        let fresh = || {
            // SAFETY: a fresh write-watched allocation, freed at the end.
            let p = unsafe {
                VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
            } as usize;
            assert_ne!(p, 0);
            p
        };
        let (p, q) = (fresh(), fresh());
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        ask_first(vec![(p, p + 4 * PAGE)]).wait();
        assert!(
            journal().written.get(p / PAGE + 1) != 0,
            "the first asking did not note the page written"
        );
        // SAFETY: committed pages of ours.
        unsafe { ((q + 2 * PAGE) as *mut u8).write_volatile(1) };
        assert!(ask_more(&[(p, p + 4 * PAGE), (q, q + 4 * PAGE)]), "a range nobody held was not asked about");
        assert!(
            journal().written.get(q / PAGE + 2) != 0,
            "the asking for more did not note the page written"
        );
        ask_once_end();
        // An empty asking is waited for like any other.
        ask_first(Vec::new()).wait();
        ask_once_end();
        // SAFETY: our allocations.
        unsafe {
            VirtualFree(p as *mut _, 0, MEM_RELEASE);
            VirtualFree(q as *mut _, 0, MEM_RELEASE);
        }
    }

    /// The runtime maps a view and then tells us; a copy's refresh on another
    /// thread can guard it in between. Told, it is the title's to write: a
    /// block left read-only and forgotten would be an access violation in
    /// title code.
    #[test]
    fn a_block_guarded_before_we_were_told_of_its_view_can_be_written() {
        let _one = crate::watch::one_view_test();
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write; the
        // view holds it.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK);
            CloseHandle(section);
            view
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        // The refresh, then the runtime's word.
        assert!(guard(at, at + 2 * BLOCK).is_some());
        assert!(!writable(at) && !writable(at + BLOCK));
        title_memory_remapped(at, 2 * BLOCK);
        assert!(writable(at) && writable(at + BLOCK));
        // SAFETY: inside the view; a fault would end the process.
        unsafe { ((at + 8) as *mut u8).write_volatile(1) };
        // Looked at again as new, and guarded again.
        assert_eq!(
            guard(at, at + 2 * BLOCK),
            Some((at / PAGE..at / PAGE + 2).collect())
        );
        assert!(!writable(at));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        let _one = crate::watch::one_view_test();
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_unmapping(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        let _one = crate::watch::one_view_test();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        let _one = crate::watch::one_view_test();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        let _one = crate::watch::one_view_test();
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        let _one = crate::watch::one_view_test();
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A `MEM_MAPPED` view with `PAGE_WRITECOMBINE` or `PAGE_NOCACHE` modifier
    /// bits (`0x400 | 0x200`) must be guarded cleanly instead of restoring `old`
    /// and looping forever; an unprotectable alias must clear `g.clean` on the
    /// primary view so writes through it are never silently missed.
    #[test]
    fn writecombine_view_guards_cleanly_and_unprotectable_alias_stays_dirty() {
        let _one = crate::watch::one_view_test();
        use windows_sys::Win32::System::Memory::{
            PAGE_NOCACHE, PAGE_READWRITE, PAGE_WRITECOMBINE, VirtualProtect,
        };
        let (section, one, two) = two_views(BLOCK);
        let mut old = 0u32;
        unsafe {
            let _ = VirtualProtect(one as *const _, BLOCK, PAGE_READWRITE | PAGE_WRITECOMBINE, &mut old);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert_eq!(
            guard(one, one + BLOCK),
            Some(Vec::new()),
            "clean WC view with guardable alias must not re-copy"
        );
        unsafe {
            let _ = VirtualProtect(one as *const _, BLOCK, PAGE_READWRITE | PAGE_NOCACHE, &mut old);
        }
        title_memory_remapped(one, BLOCK);
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    use super::test_books::{IN_BOOKS, books};

    /// A view the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`): a
    /// placeholder to the host. It is guarded in the books, on its own and
    /// as another view of a guarded page, so that both it and that view come
    /// clean; a write told of at it, or through the other view, is reported
    /// at both; and made a view of the host's, it and the other view count
    /// as written, and it is guarded as any view from then on.
    #[test]
    fn a_view_in_the_books_alone_is_guarded_there() {
        let _one = crate::watch::one_view_test();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
            MapViewOfFile, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const SIZE: usize = 2 * BLOCK;
        books();
        // SAFETY: a fresh placeholder of two blocks, and a pagefile section
        // of two with one view of the host's.
        let (soft, section, real) = unsafe {
            let soft = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                SIZE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(soft, 0);
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, SIZE as u32, std::ptr::null());
            assert!(!section.is_null());
            let real = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE).Value as usize;
            assert_ne!(real, 0);
            (soft, section, real)
        };
        // As the runtime tells of them: the one in the books first known as
        // such, then told of as mapped.
        IN_BOOKS.lock().unwrap().push((soft, SIZE, 0));
        title_memory_remapped(soft, SIZE);
        crate::inplace::title_memory_view(soft, SIZE, section as usize, 0);
        title_memory_remapped(real, SIZE);
        crate::inplace::title_memory_view(real, SIZE, section as usize, 0);
        let blocks = |at: usize| vec![at / BLOCK, at / BLOCK + 1];
        let block = |at: usize, k: usize| vec![at / BLOCK + k];
        let none = Some(Vec::new());
        // Guarded in the books: told once, then clean, with the host never
        // asked to protect the placeholder (which it refuses).
        assert_eq!(guard(soft, soft + SIZE), Some(blocks(soft)));
        assert_eq!(guard(soft, soft + SIZE), none);
        assert!(guards().absent.range(soft / BLOCK..soft / BLOCK + 2).next().is_none(), "there, as far as the title goes");
        // The view of the host's comes clean beside it.
        assert_eq!(guard(real, real + SIZE), Some(blocks(real)));
        assert_eq!(guard(real, real + SIZE), none);
        assert_eq!(guard(soft, soft + SIZE), none);
        assert!(!writable(real));
        // A write through the view of the host's: reported at both.
        // SAFETY: the view, read-write once the handler has opened it.
        unsafe { ((real + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 1)));
        assert_eq!(guard(real, real + SIZE), Some(block(real, 1)));
        assert_eq!(guard(soft, soft + SIZE), none);
        assert_eq!(guard(real, real + SIZE), none);
        // A write the runtime tells of at the view in its books (bytes
        // DirectStorage put into the pages): reported at both.
        writing(soft, BLOCK);
        assert_eq!(guard(real, real + SIZE), Some(block(real, 0)));
        assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 0)));
        assert_eq!(guard(real, real + SIZE), none);
        assert_eq!(guard(soft, soft + SIZE), none);
        // The title's CPU touched it: the runtime maps it, read-write, and
        // tells. Both views count as written, whatever was written.
        // SAFETY: the placeholder takes a view of the section.
        let view = unsafe {
            MapViewOfFile3(section, GetCurrentProcess(), soft as *const _, 0, SIZE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0)
        };
        assert_eq!(view.Value as usize, soft);
        IN_BOOKS.lock().unwrap().retain(|view| view.0 != soft);
        title_memory_made_real(soft, SIZE);
        assert!(writable(soft));
        assert_eq!(guard(real, real + SIZE), Some(blocks(real)));
        assert_eq!(guard(soft, soft + SIZE), Some(blocks(soft)));
        assert_eq!(guard(real, real + SIZE), none);
        // A view as any other now: read-only by our hand, and a write
        // through it faults and is reported at both.
        assert!(!writable(soft));
        // SAFETY: the view, read-write once the handler has opened it.
        unsafe { ((soft + 8) as *mut u8).write_volatile(2) };
        assert_eq!(guard(real, real + SIZE), Some(block(real, 0)));
        assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 0)));
        // SAFETY: the bytes went into the section's page.
        assert_eq!(unsafe { ((real + 8) as *const u8).read_volatile() }, 2);
        for at in [soft, real] {
            title_memory_remapped(at, SIZE);
            // SAFETY: our views.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut _ }) };
        }
        // SAFETY: the section's last reference.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(section) };
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        let _one = crate::watch::one_view_test();
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        let _one = crate::watch::one_view_test();
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// A write opens the view it goes through and no other: the others stay
    /// read-only, are told as written, and take writes of their own.
    #[test]
    fn a_write_opens_the_view_it_goes_through() {
        let _one = crate::watch::one_view_test();
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(writable(two) && !writable(one));
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert!(writable(two) && writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        // Written at the view that was left as it was, after the other.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "not clean, though never opened");
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // Of a page that was told at one view, a kernel write to the other
        // finds it open.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(!writable(one));
        writing(one, 8);
        assert!(writable(one));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block the title has just written is not made read-only, and is told
    /// as written at each asking, at every view of it, until it has rested.
    #[test]
    fn a_block_just_written_rests() {
        let _one = crate::watch::one_view_test();
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        let rests = |rests: bool| REST_IN_TEST.set(std::time::Duration::from_secs(if rests { 3600 } else { 0 }));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        rests(true);
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()), "nothing written: as it was");
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
            assert!(writable(two), "no fault for the next write");
            assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK) && !published(one, one + BLOCK));
            unsafe { ((two + 8) as *mut u8).write(1) };
        }
        rests(false);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block written again soon after it rested ([`hot`]) rests longer: no
    /// fault for its writes meanwhile, told as written at each asking, at
    /// every view, and guarded again when that is over.
    #[test]
    fn a_block_written_again_and_again_rests_longer() {
        let _one = crate::watch::one_view_test();
        const KEEP: std::time::Duration = std::time::Duration::from_millis(300);
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        HOT_IN_TEST.set(KEEP);
        for view in [one, two, one, two] {
            assert!(writes(view, view + BLOCK, true).is_some());
        }
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // (Not opened lately as far as the guards know: another test's
        // memory may have been at the address.)
        guards().opened.remove(&(two / BLOCK));
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        // The first time: guarded again at the next asking (no rest here).
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert!(!writable(two));
        // Written again: it rests.
        unsafe { ((two + 8) as *mut u8).write(2) };
        for _ in 0..3 {
            assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "the other view is not clean while it rests");
            assert!(writable(two) && !writable(one), "no fault for the next write");
            unsafe { ((two + 8) as *mut u8).write(3) };
        }
        std::thread::sleep(KEEP + std::time::Duration::from_millis(50));
        HOT_IN_TEST.set(std::time::Duration::ZERO);
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What is put in beside a guard is told at every view, once, and the
    /// block stays read-only; until it has had its share.
    #[test]
    fn what_the_title_puts_in_beside_a_guard_is_told() {
        let _one = crate::watch::one_view_test();
        let (section, one, two) = two_views(BLOCK);
        crate::title_memory_section(section, BLOCK as u64, true);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        assert!(writes(one, one + BLOCK, true).is_some() && writes(two, two + BLOCK, true).is_some());
        put_count(one / BLOCK).store(0, std::sync::atomic::Ordering::Relaxed);
        let put = |byte: u8| loop {
            // SAFETY: a byte of the section's only page.
            let done = put_beside(one / BLOCK, 1, |delta| unsafe { ((one + 100).wrapping_add(delta) as *mut u8).write(byte) });
            // (Other tests hold changes of mapping.)
            if done != Beside::Cannot {
                return done;
            }
        };
        for round in 1..4 {
            assert_eq!(put(round), Beside::Done);
            // SAFETY: the view the title reads it by.
            assert_eq!(unsafe { ((two + 100) as *const u8).read_volatile() }, round);
            assert!(!writable(one) && !writable(two) && !published(one, one + BLOCK) && !published(two, two + BLOCK));
            for view in [two, one] {
                assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
                assert_eq!(guard(view, view + BLOCK), Some(Vec::new()));
            }
        }
        for _ in 0..crate::titlewrite::MOST {
            assert_eq!(put(9), Beside::Done);
        }
        assert_eq!(put(9), Beside::Full);
        // A refresh between gives it its share again.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(put(9), Beside::Done);
        // Opened by a fault, it is told by that.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        // SAFETY: a view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(put_beside(one / BLOCK, 1, |_| panic!("it is not guarded")), Beside::Cannot);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
        crate::title_memory_section_gone(section);
    }

    /// Stores that fault, and copies, as the title makes them: what is there
    /// after, the block's guard and what the next asking says.
    #[test]
    fn stores_and_copies_of_the_title_leave_the_guard() {
        let _one = crate::watch::one_view_test();
        use std::sync::atomic::{AtomicU32, Ordering};
        unsafe extern "system-unwind" fn real(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
            // SAFETY: by the caller.
            unsafe { std::ptr::copy(from, to, n) };
            to
        }
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        crate::title_memory_section(section, SIZE as u64, true);
        let pages = |view: usize| vec![view / PAGE, view / PAGE + 1];
        assert_eq!(guard(one, one + SIZE), Some(pages(one)));
        assert_eq!(guard(two, two + SIZE), Some(pages(two)));
        let copy = crate::titlewrite::import("memcpy", real as *const () as usize);
        crate::titlewrite::ON_IN_TEST.set(true);
        let copy = if copy == real as *const () as usize {
            crate::titlewrite::copy_for_test(real as *const () as usize)
        } else {
            copy
        };
        // SAFETY: of that signature.
        let copy: unsafe extern "system-unwind" fn(*mut u8, *const u8, usize) -> *mut u8 = unsafe { std::mem::transmute(copy) };
        // No change of mapping meanwhile but the other tests' moments of it:
        // a store that meets one opens the block, as before.
        let mut kept = 0;
        let quiet = || {
            while title_memory_reading_now().is_none() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        for round in 1..200u32 {
            quiet();
            // SAFETY (all): words of the view.
            unsafe { ((one + 64) as *mut u32).write_volatile(round) };
            let was = unsafe { AtomicU32::from_ptr((two + 64) as *mut u32) }.fetch_sub(1, Ordering::SeqCst);
            assert_eq!((was, unsafe { ((one + 64) as *const u32).read_volatile() }), (round, round - 1));
            let bytes = vec![round as u8; 3000 + round as usize];
            // Over the end of the first block.
            assert_eq!(unsafe { copy((one + BLOCK - 1000) as *mut u8, bytes.as_ptr(), bytes.len()) } as usize, one + BLOCK - 1000);
            let there = unsafe { std::slice::from_raw_parts((two + BLOCK - 1000) as *const u8, bytes.len()) };
            assert!(there == bytes && unsafe { ((two + BLOCK + 2000 + round as usize) as *const u8).read_volatile() } != round as u8);
            kept += usize::from(!writable(one) && !writable(two));
            for view in [one, two] {
                assert_eq!(guard(view, view + SIZE), Some(pages(view)), "round {round}");
                assert_eq!(guard(view, view + SIZE), Some(Vec::new()), "round {round}");
            }
        }
        assert!(kept > 10, "the guard stayed {kept} times: {:?}", crate::titlewrite::DONE);
        // What is there already is not written: nothing to tell.
        for k in 0..10 {
            // SAFETY (all): as above.
            unsafe { ((one + 64) as *mut u32).write_volatile(198) };
            let same = unsafe { std::slice::from_raw_parts((one + BLOCK - 900) as *const u8, 1500) }.to_vec();
            unsafe { copy((one + BLOCK - 900) as *mut u8, same.as_ptr(), same.len()) };
            assert!(!writable(one) && !writable(two), "{k}");
        }
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        // Many stores to a block: it is opened.
        quiet();
        for k in 0..20 {
            unsafe { ((one + 128 + k * 4) as *mut u32).write_volatile(7) };
        }
        assert!(writable(one));
        crate::titlewrite::ON_IN_TEST.set(false);
        drop_views(section, &[one, two], SIZE);
        crate::title_memory_section_gone(section);
    }

    /// Of a page taken before, what is taken again is the kernel's pages
    /// written since; where they are not known, all of it.
    #[test]
    fn memory_its_owner_tells_of_is_answered_without_the_kernel() {
        // No memory is there: nothing may ask the kernel or read it.
        let start = 0x7e00_0000_0000usize;
        let len = 4 * PAGE;
        assert!(own(start, len));
        let (first, pages) = writes(start, start + len, false).expect("answered from the journal");
        assert!(pages.is_empty());
        assert!(asked(start + PAGE, start + 2 * PAGE).is_some());
        // A copy that took its pages at `first` holds all of it.
        let at_first = [first; 4].map(std::sync::atomic::AtomicU64::new);
        assert!(nothing_new_single(start, start + len, start / PAGE, &at_first, 0));

        // Bytes 0x1100..0x2100 of the second page: its parts 1 and 2.
        owner_wrote(start + PAGE + 0x1100, 0x1000);
        let (second, pages) = writes(start, start + len, false).expect("answered from the journal");
        assert_eq!(pages.len(), 1);
        let (page, write) = pages[0];
        assert_eq!(page, start / PAGE + 1);
        assert!(first < write && write < second);
        assert_eq!(parts_written(&[(page, first)]), [0b110]);
        assert!(!nothing_new_single(start, start + len, start / PAGE, &at_first, 0));
        let at_second = [second; 4].map(std::sync::atomic::AtomicU64::new);
        assert!(nothing_new_single(start, start + len, start / PAGE, &at_second, 0));

        // A write across two pages is told of both; a range that is only
        // partly owned is not owned.
        owner_wrote(start + 3 * PAGE - 4, 8);
        let (_, pages) = writes(start, start + len, false).expect("answered from the journal");
        assert_eq!(pages.iter().map(|p| p.0 - start / PAGE).collect::<Vec<_>>(), [1, 2, 3]);
        assert!(!owned(start / PAGE + 3, start / PAGE + 5));

        disown(start);
        assert!(!owned(start / PAGE, start / PAGE + 1));
    }

    #[test]
    fn what_is_taken_again_is_what_was_written() {
        let _one = crate::watch::one_view_test();
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let write = |at: usize| {
            // SAFETY: committed pages of ours.
            unsafe { ((p + at) as *mut u8).write_volatile(1) }
        };
        let tracked = track(p, 4 * PAGE, false).expect("watched");
        // (Other tests' memory was here.)
        (0..4).for_each(|page| write(page * PAGE + 5));
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)], "never taken");
        assert!(tracked.take(p, p + 4 * PAGE).is_empty());
        write(PAGE + 5000);
        write(PAGE + 8192);
        write(PAGE + 65535);
        write(2 * PAGE);
        assert_eq!(
            tracked.take(p, p + 4 * PAGE),
            [(p + PAGE + 4096, p + PAGE + 3 * 4096), (p + 2 * PAGE - 4096, p + 2 * PAGE + 4096)]
        );
        write(2 * PAGE + 70);
        // Two askings' writes are in what is taken after both.
        assert!(writes(p, p + 4 * PAGE, false).is_some());
        write(2 * PAGE + 9000);
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p + 2 * PAGE, p + 2 * PAGE + 4096), (p + 2 * PAGE + 8192, p + 2 * PAGE + 12288)]);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The frames pages were last landed in.
    #[test]
    fn landed_pages_are_known_by_their_frame() {
        static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);
        let landed = &LANDED;
        for page in [0, 5, Landed::PAGES - 1, Landed::PAGES, 7 * Landed::PAGES + 3] {
            assert!(!landed.since(page, 0, 100));
            landed.note(page, 100);
            assert!(landed.since(page, 100, 100) && landed.since(page, 0, 100) && landed.since(page, 90, 110));
            assert!(!landed.since(page, 101, 110));
            landed.note(page, 0x1_0000_0005);
            assert!(landed.since(page, 0x1_0000_0000, 0x1_0000_0007) && !landed.since(page, 0x1_0000_0006, 0x1_0000_0007));
            assert!(!landed.since(page + 1, 0, 0x1_0000_0007));
        }
        landed.note(usize::MAX / 4096, 1);
        assert!(!landed.since(usize::MAX / 4096, 0, 1));
    }

    /// The set of blocks against another of the same.
    #[test]
    fn blocks_are_a_set() {
        let (mut set, mut other) = (Blocks::new(), BTreeSet::new());
        let mut seed = 1u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for round in 0..40_000 {
            // About the ends of pieces and words.
            let block = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
            if next(3) == 0 {
                assert_eq!(set.remove(block), other.remove(&block));
            } else {
                assert_eq!(set.insert(block), other.insert(block));
            }
            assert_eq!(set.contains(block), other.contains(&block));
            if round % 64 == 0 {
                let a = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
                let b = a + [next(10), next(300), 2 * Blocks::IN_PIECE + next(100)][next(3)];
                assert!(set.range(a..b).eq(other.range(a..b).copied()), "{a}..{b}");
                assert!(set.range(a..).eq(other.range(a..).copied()) && set.range(..).eq(other.iter().copied()));
                assert!(set.range(a..=b).eq(other.range(a..=b).copied()));
                assert_eq!(set.len(), other.len());
            }
        }
        assert_eq!(set.range(5..usize::MAX).next(), other.range(5..).next().copied());
    }

    /// What is known of a block by its bit is so at every view of its page:
    /// the write through one takes the bits of all.
    #[test]
    fn bits_go_at_every_view() {
        let _one = crate::watch::one_view_test();
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let ask = |at: usize| writes(at, at + SIZE, true).expect("a view");
        for at in [one, two, one, two] {
            ask(at);
        }
        assert!(published(one, one + SIZE) && published(two, two + SIZE));
        let (before, _) = ask(two);
        // SAFETY: the first view, opened by the handler.
        unsafe { ((one + BLOCK + 8) as *mut u8).write(1) };
        assert!(published(one, one + BLOCK) && published(two, two + BLOCK), "the other block is as it was");
        assert!(!published(one + BLOCK, one + SIZE) && !published(two + BLOCK, two + SIZE));
        let told = |at: usize| ask(at).1.iter().find(|w| w.0 == (at + BLOCK) / PAGE).map_or(0, |w| w.1);
        assert!(told(two) > before && told(one) > before);
        drop_views(section, &[one, two], SIZE);
    }

    /// While the kernel writes through one view, the same page at another
    /// is told as written at every asking, and the first is not guarded.
    #[test]
    fn what_the_kernel_writes_through_is_not_guarded_for_another_view() {
        let _one = crate::watch::one_view_test();
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        let writing = kernel_writing(two, 100);
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]), "the kernel may be writing it");
            assert!(writable(two));
        }
        assert!(!written_since_taken(one, 8), "by whom is not known");
        drop(writing);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // SAFETY: opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What shaders wrote, put in past the guards and told at one view, is
    /// told at the others, whose copies have not got it; and so is what we
    /// wrote while a submission's one asking stands.
    #[test]
    fn what_is_put_in_beside_the_guards_is_told_at_every_view() {
        let _one = crate::watch::one_view_test();
        let (section, one, two) = two_views(BLOCK);
        writes(two, two + BLOCK, true).expect("a view");
        let (before, _) = writes(two, two + BLOCK, true).expect("a view");
        assert!(published(two, two + BLOCK));
        landed_beside(&[one / 4096 + 3], &[(one + 3 * 4096, 16)]);
        let (_, told) = writes(two, two + BLOCK, true).expect("a view");
        assert!(told.iter().any(|w| w.0 == two / PAGE && w.1 > before), "{told:?} after {before}");
        assert!(landed_lately(two + 3 * 4096, 16, 1) && !landed_lately(two + 4 * 4096, 16, 1));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A view is cut in two by the runtime: until that is done, its pages
    /// count as written wherever else they are shown.
    #[test]
    fn a_view_being_split_leaves_its_pages_unguarded_elsewhere() {
        let _one = crate::watch::one_view_test();
        const SIZE: usize = 3 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages: Vec<usize> = (0..3).map(|k| one / PAGE + k).collect();
        assert_eq!(guard(one, one + SIZE), Some(pages.clone()));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        let changing = title_memory_remapping();
        title_memory_splitting(two, SIZE);
        title_memory_unmapping(two, SIZE);
        for _ in 0..2 {
            assert_eq!(guard(one, one + SIZE), Some(pages.clone()), "written through the part that stays");
        }
        // The first and last page stay mapped.
        for k in [0, 2] {
            title_memory_remapped(two + k * BLOCK, BLOCK);
            crate::inplace::title_memory_view(two + k * BLOCK, BLOCK, section, (k * BLOCK) as u64);
        }
        drop(changing);
        assert_eq!(guard(one, one + SIZE), Some(pages));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert!(!writable(two) && writable(two + BLOCK) && !writable(two + 2 * BLOCK));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let _one = crate::watch::one_view_test();
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let _one = crate::watch::one_view_test();
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }

    /// The tests above whose writes fault, with faults that take no lock
    /// (`VICTORY_FAULT_UNLOCKED`): every asking says what it said. (Not
    /// `what_the_kernel_writes_through_is_not_guarded_for_another_view` nor
    /// `a_range_that_begins_in_an_unmapped_block_is_guarded`: run this late,
    /// while the tests of many askers change mappings, their first asking
    /// meets another test's change at an address used again now and then:
    /// 4 and 1 of 100 runs failed so, and with every fault under the lock
    /// 2 and 0.)
    #[test]
    fn faults_that_take_no_lock_tell_the_same() {
        let _one = crate::watch::one_view_test();
        UNLOCKED_IN_TEST.set(true);
        a_write_through_another_view_is_reported_at_the_guarded_one();
        a_write_is_reported_at_every_checked_view();
        a_write_opens_the_view_it_goes_through();
        a_block_just_written_rests();
        what_the_title_puts_in_beside_a_guard_is_told();
        stores_and_copies_of_the_title_leave_the_guard();
        bits_go_at_every_view();
        a_page_of_many_views_is_guarded_one_view_at_a_time();
        UNLOCKED_IN_TEST.set(false);
    }

    /// A fault that takes no lock opens the view it came through, and tells
    /// the page's other views as written: by their bits at once, and at
    /// every asking until the next holder of the guards' lock has settled
    /// it, which leaves no bit of it behind. Neither view is guarded again
    /// before that.
    #[test]
    fn a_fault_that_takes_no_lock_is_settled_by_the_next_holder() {
        let _one = crate::watch::one_view_test();
        let (section, one, two) = two_views(BLOCK);
        let block = |view: usize| view / BLOCK;
        for view in [one, two, one, two] {
            assert!(writes(view, view + BLOCK, true).is_some());
        }
        assert!(published(one, one + BLOCK) && published(two, two + BLOCK));
        UNLOCKED_IN_TEST.set(true);
        // SAFETY: a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        UNLOCKED_IN_TEST.set(false);
        assert!(writable(two) && !writable(one));
        assert!(!published(one, one + BLOCK) && !published(two, two + BLOCK));
        {
            // Settled by whoever took the lock first: this, or another
            // test's thread.
            let g = guards();
            assert!(!unsettled(block(one), block(one) + 1) && !unsettled(block(two), block(two) + 1));
            assert!(!g.protected.contains(block(two)) && !g.clean.contains(block(two)) && !g.clean.contains(block(one)));
            assert!(g.protected.contains(block(one)) && !PROTECTED.any(block(two), block(two) + 1));
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A late entry of a fault that found the block already writable must not
    /// undo a guard taken since: the block stays read-only with its PROTECTED
    /// bit and clean notes, and the title's next write still faults into the
    /// handler and is reported at the next asking. The other view the fault
    /// told as written keeps its guard notes too.
    #[test]
    fn a_late_fault_leaves_the_guard_taken_since() {
        let (section, one, two) = two_views(BLOCK);
        let block = |view: usize| view / BLOCK;
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        assert!(!writable(one) && !writable(two));
        {
            let g = guards();
            assert!(g.protected.contains(block(one)) && g.protected.contains(block(two)));
            assert!(g.clean.contains(block(one)) && g.clean.contains(block(two)));
        }
        assert!(PROTECTED.any(block(one), block(one) + 1) && PROTECTED.any(block(two), block(two) + 1));
        assert!(!OPENING.any(block(two), block(two) + 1) && !unsettled(block(two), block(two) + 1));

        // The entry of a fault that found the block already writable, settled
        // after this guard was taken: its own VirtualProtect did not change
        // the protection, so the memory is still read-only. As `open_unlocked`
        // does, tell the other view as written and mark both views beside a
        // guard, clearing PUBLISHED, before queuing the entry.
        assert!(!OPENING.swap_on(block(two)));
        TOLD.set(block(one));
        BESIDE.set(block(one));
        BESIDE.set(block(two));
        PUBLISHED.clear(block(one));
        PUBLISHED.clear(block(two));
        {
            let mut opened = OPENED.lock().unwrap();
            opened.push(Opened { block: block(two), at: std::time::Instant::now(), others: vec![block(one)], hot: None, took: false });
            TO_SETTLE.store(opened.len(), std::sync::atomic::Ordering::SeqCst);
        }
        assert!(unsettled(block(one), block(one) + 1));
        assert!(unsettled(block(two), block(two) + 1));
        assert!(!writable(two));
        {
            // Whoever takes the lock next settles it: only this entry's bits
            // go; the guard taken since keeps its notes at both views.
            let g = guards();
            assert!(g.protected.contains(block(two)) && g.clean.contains(block(two)));
            assert!(g.protected.contains(block(one)) && g.clean.contains(block(one)));
            assert!(PROTECTED.any(block(two), block(two) + 1) && PROTECTED.any(block(one), block(one) + 1));
            assert!(!TOLD.any(block(one), block(one) + 1));
            assert!(!unsettled(block(one), block(one) + 1));
            assert!(!OPENING.any(block(two), block(two) + 1) && !unsettled(block(two), block(two) + 1));
        }
        assert!(!writable(one) && !writable(two), "the guard taken since is still there");

        // The block is still ours: a genuine fault opens it, and the next
        // asking reports it once and then nothing.
        UNLOCKED_IN_TEST.set(true);
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((two + 16) as *mut u8).write(2) };
        UNLOCKED_IN_TEST.set(false);
        assert!(writable(two));
        {
            let g = guards();
            assert!(!g.protected.contains(block(two)) && !PROTECTED.any(block(two), block(two) + 1));
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What the holders of the lock do with a block a fault is opening
    /// without it, before that is settled: it is told as written and left as
    /// it is, and another view of its page is not counted read-only for it,
    /// nor noted clean or published. Settled, all is as after a fault.
    #[test]
    fn an_unsettled_block_is_told_and_left_alone() {
        let _one = crate::watch::one_view_test();
        use std::sync::atomic::Ordering::SeqCst;
        let (section, one, two) = two_views(BLOCK);
        let block = |view: usize| view / BLOCK;
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        // As the fault does it, up to where it changes the protection.
        assert!(!OPENING.swap_on(block(two)));
        for view in [one, two] {
            BESIDE.set(block(view));
            PUBLISHED.clear(block(view));
        }
        TOLD.set(block(one));
        for _ in 0..2 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
            assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
            assert!(writes(one, one + BLOCK, true).is_some() && !published(one, one + BLOCK));
            assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK));
            assert!(!writable(two) && !writable(one), "nothing changed");
        }
        assert!(!protect_alias(&mut guards(), block(two)), "being opened: no guard for another view");
        // The rest of the fault: the view is writable, and the next holder of
        // the lock settles it.
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe { windows_sys::Win32::System::Memory::VirtualProtect(two as *const _, BLOCK, PAGE_READWRITE, &mut old) };
        {
            let mut opened = OPENED.lock().unwrap();
            opened.push(Opened { block: block(two), at: std::time::Instant::now(), others: vec![block(one)], hot: None, took: true });
            TO_SETTLE.store(opened.len(), SeqCst);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert!(!unsettled(block(one), block(one) + 1) && !unsettled(block(two), block(two) + 1));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// Threads write the same guarded blocks at once, through both views of
    /// their pages, most with faults that take no lock: one opens a block, the
    /// others go on behind it, and the asking at each view after the writes
    /// tells them.
    #[test]
    fn faults_at_once_on_one_block_all_go_on() {
        let _one = crate::watch::one_view_test();
        const THREADS: usize = 8;
        const ROUNDS: usize = 100;
        let (section, one, two) = two_views(2 * BLOCK);
        let barrier = std::sync::Barrier::new(THREADS + 1);
        let mut missed = None;
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let barrier = &barrier;
                s.spawn(move || {
                    UNLOCKED_IN_TEST.set(t % 4 != 3);
                    for round in 0..ROUNDS {
                        barrier.wait();
                        let view = if (round + t) % 3 == 0 { two } else { one };
                        // SAFETY: a word of a view, this thread's own.
                        unsafe { ((view + round % 2 * BLOCK + t * 8) as *mut u64).write_volatile(round as u64) };
                        barrier.wait();
                    }
                });
            }
            let mut last = [[0u64; 2]; 2];
            for round in 0..ROUNDS {
                barrier.wait();
                barrier.wait();
                let k = round % 2;
                for (v, view) in [one, two].into_iter().enumerate() {
                    let (now, written) = writes(view, view + 2 * BLOCK, true).expect("a view");
                    let number = written.iter().find(|w| w.0 == view / PAGE + k).map_or(0, |w| w.1);
                    // (Not asserted here: the writers would wait at the
                    // barrier for good.)
                    if number <= last[v][k] && missed.is_none() {
                        missed = Some(format!("round {round}, view {v}: {number} is not after {}", last[v][k]));
                    }
                    last[v] = [now; 2];
                }
            }
        });
        assert_eq!(missed, None);
        drop_views(section, &[one, two], 2 * BLOCK);
    }

    /// Coalesced `protect_alias` (`cover` -> `protect_alias_run`) must match
    /// per-block alias protection, VEH write-fault detection, resting /
    /// `left_alone` handling, and per-block `VirtualProtect` failure fallback.
    #[test]
    fn coalesced_protect_alias_matches_per_block_and_fault_detection() {
        let _one = crate::watch::one_view_test();
        use std::time::{Duration, Instant};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };

        const N: usize = 8;
        const SIZE: usize = N * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let one_b = one / BLOCK;
        let two_b = two / BLOCK;
        let expected_all: Vec<usize> = (one_b..one_b + N).collect();

        // 1. Initial guard coalesces all 8 alias blocks of `two` into one run.
        assert_eq!(guard(one, one + SIZE), Some(expected_all.clone()));
        for k in 0..N {
            assert!(!writable(one + k * BLOCK), "primary block {k} must be read-only");
            assert!(!writable(two + k * BLOCK), "alias block {k} must be read-only");
        }
        {
            let g = guards();
            assert!(g.protected.all(one_b, one_b + N));
            assert!(g.protected.all(two_b, two_b + N));
            assert!(g.known_view.all(two_b, two_b + N));
            assert!(g.clean.all(one_b, one_b + N));
        }
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));

        // 2. Scattered writes through alias `two` fault into VEH and report exact blocks at `one`.
        for &k in &[0usize, 3, 7] {
            // SAFETY: guarded alias view, opened on write fault by VEH handler.
            unsafe { ((two + k * BLOCK + 16) as *mut u8).write(0x5A) };
        }
        for k in 0..N {
            let should_be_writable = matches!(k, 0 | 3 | 7);
            assert_eq!(
                writable(two + k * BLOCK),
                should_be_writable,
                "alias block {k} writability after faults"
            );
        }
        assert_eq!(
            guard(one, one + SIZE),
            Some(vec![one_b, one_b + 3, one_b + 7]),
            "exact faulted alias blocks must be reported at primary view"
        );
        for k in 0..N {
            assert!(!writable(two + k * BLOCK), "re-guarded alias block {k} must be read-only");
        }
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));

        // 3. Resting alias block (2) and `left_alone` alias block (5) split coalesced runs
        //    and leave ONLY primary blocks 2 and 5 unclean (never dropping writes!).
        {
            let mut g = guards();
            open(&mut g, one, one + SIZE);
            open(&mut g, two, two + SIZE);
            g.opened.insert(two_b + 2, (Instant::now(), Duration::from_secs(60)));
            g.kernel.push((two_b + 5, two_b + 6));
        }
        assert_eq!(guard(one, one + SIZE), Some(expected_all.clone()));
        for k in 0..N {
            let skipped = matches!(k, 2 | 5);
            assert_eq!(
                writable(two + k * BLOCK),
                skipped,
                "alias block {k} writability with resting/left_alone"
            );
        }
        assert_eq!(
            guard(one, one + SIZE),
            Some(vec![one_b + 2, one_b + 5]),
            "only primary blocks with unprotected aliases stay unclean"
        );
        {
            let mut g = guards();
            g.opened.remove(&(two_b + 2));
            g.kernel.retain(|&r| r != (two_b + 5, two_b + 6));
        }
        // Coalesced `cover_and_mark_clean` re-protects remaining aliases and stabilizes.
        assert_eq!(guard(one, one + SIZE), Some(vec![one_b + 2, one_b + 5]));
        for k in 0..N {
            assert!(!writable(two + k * BLOCK), "alias block {k} must be protected after rest clears");
        }
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);

        // 4. Coalesced `VirtualProtect` failure across an uncommitted hole falls back
        //    per-block cleanly: blocks 0 and 2 protect, middle hole (1) fails cleanly.
        // SAFETY: isolated 3-block reservation owned exclusively by this test.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), 3 * BLOCK, MEM_RESERVE, PAGE_NOACCESS) as usize
        };
        assert_ne!(base, 0);
        // SAFETY: commit blocks 0 and 2 while leaving block 1 uncommitted (`MEM_RESERVE`).
        unsafe {
            assert!(!VirtualAlloc(base as *const _, BLOCK, MEM_COMMIT, PAGE_READWRITE).is_null());
            assert!(
                !VirtualAlloc(
                    (base + 2 * BLOCK) as *const _,
                    BLOCK,
                    MEM_COMMIT,
                    PAGE_READWRITE,
                )
                .is_null()
            );
        }
        let b0 = base / BLOCK;
        let ok = {
            let mut g = guards();
            protect_alias_run(&mut g, b0, b0 + 3, Duration::ZERO, false)
        };
        assert!(!ok, "run spanning an uncommitted hole must report partial failure");
        assert!(!writable(base), "block 0 must be protected by per-block fallback");
        assert!(!writable(base + 2 * BLOCK), "block 2 must be protected by per-block fallback");
        {
            let mut g = guards();
            assert!(g.protected.contains(b0));
            assert!(!g.protected.contains(b0 + 1));
            assert!(g.protected.contains(b0 + 2));
            assert!(!PROTECTED.any(b0 + 1, b0 + 2));
            open(&mut g, base, base + 3 * BLOCK);
            g.known_view.remove(b0);
            g.known_view.remove(b0 + 2);
            KNOWN_VIEW.clear(b0);
            KNOWN_VIEW.clear(b0 + 2);
        }
        // SAFETY: freeing test's own reservation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn retain_retry_open_blocks_keeps_known_views_and_drops_uncommitted_holes() {
        let _one = crate::watch::one_view_test();
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };

        const SIZE: usize = 3 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let b0 = one / BLOCK;
        let b1 = b0 + 1;
        let b2 = b0 + 2;

        // Establish `g.known_view` and publish all 3 blocks via `writes`.
        assert!(writes(one, one + SIZE, true).is_some());
        assert!(writes(one, one + SIZE, true).is_some());
        // Open `b1` via `title_memory_remapped`, preserving `g.known_view` and clearing `PUBLISHED`.
        title_memory_remapped(one + BLOCK, BLOCK);
        crate::inplace::title_memory_view(one + BLOCK, BLOCK, section, BLOCK as u64);

        // Allocate an uncommitted `MEM_RESERVE` hole that is NOT in `g.known_view`.
        // SAFETY: isolated 1-block reservation owned by this test.
        let hole = unsafe { VirtualAlloc(std::ptr::null(), BLOCK, MEM_RESERVE, PAGE_NOACCESS) as usize };
        assert_ne!(hole, 0);
        let hole_b = hole / BLOCK;

        // Pass unsorted + duplicated blocks; `b0` & `b2` are published (dropped when `light()`),
        // `hole_b` is uncommitted (dropped via `VirtualQuery`), `b1` is a `known_view` (kept!).
        let mut candidates = vec![hole_b, b1, b0, b1, b2];
        retain_retry_open_blocks(&mut candidates);
        assert!(
            candidates.contains(&b1),
            "open known_view block must be retained without dropping dirty blocks"
        );
        assert!(
            !candidates.contains(&hole_b),
            "uncommitted hole must never be retained or masked"
        );
        if light() {
            assert!(!candidates.contains(&b0), "published block must be dropped");
            assert!(!candidates.contains(&b2), "published block must be dropped");
        }

        // SAFETY: freeing test's own reservation.
        unsafe { VirtualFree(hole as *mut _, 0, MEM_RELEASE) };
        drop_views(section, &[one, two], SIZE);
    }

    /// `cover_and_mark_clean` must never mark an unprotected/writable or unsettled
    /// (`OPENING`) block `g.clean` even if passed in a coalesced range.
    #[test]
    fn cover_and_mark_clean_never_marks_unprotected_or_unsettled_blocks_clean() {
        let _one = crate::watch::one_view_test();
        const N: usize = 4;
        const SIZE: usize = N * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let b0 = one / BLOCK;
        let expected: Vec<usize> = (b0..b0 + N).collect();
        assert_eq!(guard(one, one + SIZE), Some(expected));

        {
            let mut g = guards();
            for k in 0..N {
                g.clean.remove(b0 + k);
            }
            // Block 1 becomes unprotected/writable; block 2 stays in `g.protected`
            // but is concurrently unsettled (`OPENING`).
            open(&mut g, one + BLOCK, one + 2 * BLOCK);
            assert!(!OPENING.swap_on(b0 + 2));

            cover_and_mark_clean(&mut g, b0, b0 + N);

            assert!(g.clean.contains(b0), "protected settled block 0 must be marked clean");
            assert!(
                !g.clean.contains(b0 + 1),
                "unprotected writable block 1 must NEVER be marked clean"
            );
            assert!(
                !g.clean.contains(b0 + 2),
                "unsettled block 2 must NEVER be marked clean"
            );
            assert!(g.clean.contains(b0 + 3), "protected settled block 3 must be marked clean");

            OPENING.clear(b0 + 2);
        }

        drop_views(section, &[one, two], SIZE);
    }

    /// `protect_alias_run` fallback after coalesced `VirtualProtect` failure must:
    /// (a) clear `PROTECTED` immediately and skip any block in `OPENING` without
    ///     flipping it back to `PAGE_READONLY`, and
    /// (b) on non-guardable `old` (`done && !is_guardable_prot(old)`), restore `old`,
    ///     clear `PROTECTED`, and return `false` cleanly.
    #[test]
    fn protect_alias_run_fallback_respects_opening_and_non_guardable_clears_protected() {
        let _one = crate::watch::one_view_test();
        use std::time::Duration;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
            PAGE_NOACCESS, VirtualAlloc, VirtualFree, VirtualQuery,
        };

        // (a) `!done` fallback across an uncommitted middle hole with block 0 in `OPENING`.
        // SAFETY: isolated 3-block reservation owned by this test.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), 3 * BLOCK, MEM_RESERVE, PAGE_NOACCESS) as usize
        };
        assert_ne!(base, 0);
        // SAFETY: commit blocks 0 and 2, leave block 1 `MEM_RESERVE`.
        unsafe {
            assert!(!VirtualAlloc(base as *const _, BLOCK, MEM_COMMIT, PAGE_READWRITE).is_null());
            assert!(
                !VirtualAlloc(
                    (base + 2 * BLOCK) as *const _,
                    BLOCK,
                    MEM_COMMIT,
                    PAGE_READWRITE,
                )
                .is_null()
            );
        }
        let b0 = base / BLOCK;
        assert!(!OPENING.swap_on(b0));
        let ok = {
            let mut g = guards();
            protect_alias_run(&mut g, b0, b0 + 3, Duration::ZERO, false)
        };
        assert!(!ok);
        assert!(writable(base), "OPENING block 0 must remain writable and never be re-guarded");
        assert!(!writable(base + 2 * BLOCK), "normal block 2 must still be protected by fallback");
        {
            let mut g = guards();
            assert!(!g.protected.contains(b0));
            assert!(!PROTECTED.any(b0, b0 + 1));
            assert!(!g.protected.contains(b0 + 1));
            assert!(!PROTECTED.any(b0 + 1, b0 + 2));
            assert!(g.protected.contains(b0 + 2));
            assert!(PROTECTED.any(b0 + 2, b0 + 3));
            OPENING.clear(b0);
            open(&mut g, base, base + 3 * BLOCK);
            g.known_view.remove(b0 + 2);
            KNOWN_VIEW.clear(b0 + 2);
        }
        // SAFETY: freeing test's own reservation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };

        // (b) `done && !is_guardable_prot(old)` on a 2-block `PAGE_EXECUTE_READ` region.
        // SAFETY: isolated 2-block allocation owned by this test.
        let exec_base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * BLOCK,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READ,
            ) as usize
        };
        assert_ne!(exec_base, 0);
        let eb0 = exec_base / BLOCK;
        let ok_exec = {
            let mut g = guards();
            protect_alias_run(&mut g, eb0, eb0 + 2, Duration::ZERO, false)
        };
        assert!(!ok_exec, "non-guardable PAGE_EXECUTE_READ run must return false");
        {
            let g = guards();
            assert!(!g.protected.contains(eb0));
            assert!(!g.protected.contains(eb0 + 1));
            assert!(!PROTECTED.any(eb0, eb0 + 2), "PROTECTED must be cleared on rollback");
        }
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: valid out pointer to stack struct.
        let q = unsafe { VirtualQuery(exec_base as *const _, &mut info, size_of_val(&info)) };
        assert_ne!(q, 0);
        assert_eq!(base_prot(info.Protect), PAGE_EXECUTE_READ, "original protection restored");
        // SAFETY: freeing test's own allocation.
        unsafe { VirtualFree(exec_base as *mut _, 0, MEM_RELEASE) };
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        let _one = crate::watch::one_view_test();
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }

    /// A read that meets a change is counted with the time it waited, and a change is counted
    /// with the time it held ([`crate::watch::READ_WAITED`], [`crate::watch::REMAP`]). Other tests
    /// of the crate take the same locks at the same time, so the counters are only required to
    /// have grown by at least this test's share.
    #[test]
    fn a_read_that_waits_for_a_change_is_counted() {
        use crate::watch::{READ_WAITED, REMAP};
        let _one = crate::watch::one_view_test();
        let before = (READ_WAITED[0].load(Ordering::Relaxed), READ_WAITED[1].load(Ordering::Relaxed));
        let changes = REMAP[0].load(Ordering::Relaxed);
        let held_before = REMAP[2].load(Ordering::Relaxed);
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            began.send(()).unwrap();
            let _reading = title_memory_reading();
        });
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(30));
        drop(changing);
        reader.join().unwrap();
        assert!(READ_WAITED[0].load(Ordering::Relaxed) > before.0);
        assert!(READ_WAITED[1].load(Ordering::Relaxed) >= before.1 + 10_000_000);
        assert!(REMAP[0].load(Ordering::Relaxed) > changes);
        assert!(REMAP[2].load(Ordering::Relaxed) >= held_before + 25_000_000);
    }

    /// A read in place that faults and waits for a change to end before trying again is counted
    /// apart from the reads under the lock ([`crate::watch::READ_WAITED`], places 2 and 3), and a
    /// wait that is not needed is not.
    #[test]
    fn a_retry_after_a_change_is_counted() {
        use crate::watch::READ_WAITED;
        let _one = crate::watch::one_view_test();
        // no change under way: nothing is waited for or counted
        let idle = READ_WAITED[2].load(Ordering::Relaxed);
        crate::watch::change_over();
        let _ = crate::watch::again_after_change(crate::watch::changes(), || false);
        assert_eq!(READ_WAITED[2].load(Ordering::Relaxed), idle);
        let before = (READ_WAITED[2].load(Ordering::Relaxed), READ_WAITED[3].load(Ordering::Relaxed));
        let since = crate::watch::changes();
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            began.send(()).unwrap();
            crate::watch::again_after_change(since, || true)
        });
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(30));
        drop(changing);
        assert!(reader.join().unwrap());
        assert!(READ_WAITED[2].load(Ordering::Relaxed) > before.0);
        assert!(READ_WAITED[3].load(Ordering::Relaxed) >= before.1 + 10_000_000);
    }
}

#[cfg(test)]
mod many_askers_tests {
    use super::{PAGE, writes};
    use windows_sys::Win32::System::Memory::*;

    /// Threads that write pages and ask about overlapping ranges at the same
    /// time: whoever wrote a page before asking is told of that write (by
    /// its own asking or by one that took the kernel's answer before it).
    #[test]
    fn no_write_is_lost_between_askers() {
        let _one = crate::watch::one_view_test();
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const THREADS: usize = 8;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..4000 {
                        let page = next(PAGES);
                        let from = page - next(page.min(12) + 1);
                        let to = page + 1 + next((PAGES - page).min(12));
                        // SAFETY: committed memory of ours; what the racing
                        // writers leave in it does not matter.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The same of view memory, which is guarded: what its bits answer
    /// misses no write either, however often blocks are opened and guarded
    /// again between.
    #[test]
    fn no_write_to_views_is_lost_between_askers() {
        let _one = crate::watch::one_view_test();
        writes_to_views_are_not_lost::<1>(0, 0);
    }

    /// The same with blocks that rest after a write ([`super::rest`]).
    #[test]
    fn no_write_to_resting_views_is_lost_between_askers() {
        let _one = crate::watch::one_view_test();
        writes_to_views_are_not_lost::<1>(50, 0);
        writes_to_views_are_not_lost::<3>(50, 0);
    }

    /// The same of pages shown at three addresses, each of which has copies
    /// of its own: a write through any of them, or put past the guards, is
    /// told at all. A fourth view comes and goes meanwhile, and is written
    /// too. (The first assertion fails within a few rounds if a guard holds
    /// for one address only, `VICTORY_VIEW_GUARD=0`.)
    #[test]
    fn no_write_through_another_view_is_lost_between_askers() {
        let _one = crate::watch::one_view_test();
        writes_to_views_are_not_lost::<3>(0, 0);
    }

    /// The same with write faults that take no lock (`VICTORY_FAULT_UNLOCKED`):
    /// on every thread, and on half of them while the others take it, of one
    /// view and of three, resting and not.
    #[test]
    fn no_write_is_lost_when_faults_take_no_lock() {
        let _one = crate::watch::one_view_test();
        const ALL: u32 = u32::MAX;
        const HALF: u32 = 0x5555_5555;
        writes_to_views_are_not_lost::<1>(0, ALL);
        writes_to_views_are_not_lost::<3>(0, ALL);
        writes_to_views_are_not_lost::<3>(0, HALF);
        writes_to_views_are_not_lost::<1>(50, HALF);
        writes_to_views_are_not_lost::<3>(50, ALL);
    }

    /// `unlocked`: a bit for each writing thread whose faults take no lock;
    /// the one that maps a view and writes it has the top bit.
    fn writes_to_views_are_not_lost<const VIEWS: usize>(rest: u64, unlocked: u32) {
        let rest = std::time::Duration::from_micros(rest);
        const PAGES: usize = 12;
        const THREADS: usize = 8;
        // SAFETY: views of a section of our own.
        let (section, all): (usize, [usize; VIEWS]) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (PAGES * PAGE) as u32,
                std::ptr::null(),
            );
            crate::title_memory_section(section as usize, (PAGES * PAGE) as u64, true);
            let all = std::array::from_fn(|_| {
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
                assert!(at != 0 && at.is_multiple_of(PAGE));
                super::title_memory_remapped(at, PAGES * PAGE);
                crate::title_memory_view(at, PAGES * PAGE, section as usize, 0);
                at
            });
            (section as usize, all)
        };
        let by_bits = std::sync::atomic::AtomicUsize::new(0);
        let past = std::sync::atomic::AtomicUsize::new(0);
        let title_beside = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            if VIEWS > 1 {
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::UNLOCKED_IN_TEST.set(unlocked >> 31 != 0);
                    let mut last = [0u64; VIEWS];
                    for round in 0..300usize {
                        let (page, asked) = (round * 5 % PAGES, round % VIEWS);
                        // SAFETY (all): a view of one page of the section,
                        // this thread's alone.
                        let one = unsafe {
                            MapViewOfFile(section as _, FILE_MAP_WRITE, 0, (page * PAGE) as u32, PAGE).Value as usize
                        };
                        assert_ne!(one, 0);
                        super::title_memory_remapped(one, PAGE);
                        crate::title_memory_view(one, PAGE, section, (page * PAGE) as u64);
                        unsafe { ((one + THREADS * 8) as *mut u64).write_volatile(round as u64) };
                        let (now, written) =
                            writes(all[asked] + page * PAGE, all[asked] + (page + 1) * PAGE, true).expect("a view");
                        let number = written.first().map_or(0, |w| w.1);
                        assert!(number > last[asked], "page {page}, through a new view: {number} is not after {}", last[asked]);
                        last[asked] = now.max(last[asked]);
                        {
                            let _changing = super::title_memory_remapping();
                            super::title_memory_unmapping(one, PAGE);
                            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: one as *mut _ }) };
                        }
                        last = [last[asked]; VIEWS];
                    }
                });
            }
            for t in 0..THREADS {
                let (by_bits, past, title_beside) = (&by_bits, &past, &title_beside);
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::UNLOCKED_IN_TEST.set(unlocked >> t & 1 != 0);
                    let mut last = [[0u64; PAGES]; VIEWS];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..500 {
                        let page = next(PAGES);
                        let from = page - next(page.min(3) + 1);
                        let to = page + 1 + next((PAGES - page).min(3));
                        // Written through one view, asked about at another.
                        let (through, asked) = (all[next(VIEWS)], next(VIEWS));
                        #[allow(unused_assignments)]
                        let mut how = 0;
                        let (at, last) = (all[asked], &mut last[asked]);
                        if next(4) != 0 {
                            // As in the test above, or after a word of ours,
                            // or past the guard.
                            let word = through + page * PAGE + t * 8;
                            // SAFETY (both): as above.
                            // (Waited for: other tests hold changes of mapping.)
                            // (Some as a copy of the title's, or a store of it, does.)
                            if next(3) == 0
                                && super::put_beside(word / PAGE, 1, |delta| unsafe {
                                    (word.wrapping_add(delta) as *mut u64).write_volatile(3);
                                }) == super::Beside::Done
                            {
                                title_beside.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                                let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                                assert!(number > last[page], "page {page}, beside: {number} is not after {}", last[page]);
                                for l in &mut last[from..to] {
                                    *l = now;
                                }
                                continue;
                            }
                            let reading = (next(3) == 0).then(super::title_memory_reading);
                            how = usize::from(reading.is_some());
                            let beside = reading.as_ref().and_then(|_| crate::inplace::beside(word, 8));
                            if let Some(to) = beside {
                                unsafe { (to as *mut u64).write_volatile(2) };
                                super::landed_beside(&[word / 4096], &[(word, 8)]);
                                past.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                assert_eq!(unsafe { (word as *const u64).read_volatile() }, 2, "put elsewhere");
                            } else {
                                how += 2;
                                if next(4) == 0 {
                                    super::writing(word, 8);
                                    how += 4;
                                }
                                unsafe { (word as *mut u64).write_volatile(1) };
                            }
                        } else {
                            // Nothing written: what is asked counts as before.
                            by_bits.fetch_add(
                                usize::from(super::published(at + from * PAGE, at + to * PAGE)),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            let (now, _) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                            for l in &mut last[from..to] {
                                *l = now;
                            }
                            continue;
                        }
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(
                            number > last[page],
                            "{VIEWS} views, page {page}, through {:x} ({how}), asked at {:x}: {number} is not after {}",
                            through / PAGE + page,
                            at / PAGE + page,
                            last[page]
                        );
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        assert!(past.into_inner() > 0, "nothing was put past the guards");
        assert!(title_beside.into_inner() > 0, "nothing of the title's was put in beside the guards");
        // (The view stays: at its address other tests' memory would be told
        // of these writes.)
    }

    /// A range of a placeholder with views in it is known whole, its holes
    /// among it, until something is mapped into one, unmapped from it or
    /// allocated there. A hole that is no placeholder's is asked about.
    #[test]
    fn holes_are_known_until_the_runtime_tells() {
        let _one = crate::watch::one_view_test();
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 8;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section)
        };
        let map = |block: usize| unsafe {
            let to = at + block * PAGE;
            VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                to as *const _,
                (block * PAGE) as u64,
                PAGE,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, to);
            super::title_memory_remapped(to, PAGE);
        };
        map(1);
        map(5);
        assert!(super::placeholder(at / PAGE) && super::placeholder(at / PAGE + 7) && !super::placeholder(at / PAGE + 5));
        let end = at + BLOCKS * PAGE;
        let ask = |since: u64| -> (u64, Vec<usize>) {
            let (now, written) = writes(at, end, true).expect("a view");
            (now, written.into_iter().filter(|w| w.1 > since).map(|w| w.0 - at / PAGE).collect())
        };
        let (first, all) = ask(0);
        assert_eq!(all, (0..BLOCKS).collect::<Vec<_>>());
        assert!(super::published(at, end), "with its holes");
        // Written; mapped into; unmapped.
        unsafe { ((at + 5 * PAGE) as *mut u8).write_volatile(1) };
        assert!(!super::published(at, end));
        let (second, all) = ask(first);
        assert_eq!(all, [5]);
        map(2);
        assert!(!super::published(at, end));
        let (third, all) = ask(second);
        assert_eq!(all, [2]);
        unsafe { ((at + 2 * PAGE) as *mut u8).write_volatile(1) };
        let (fourth, all) = ask(third);
        assert_eq!(all, [2]);
        super::title_memory_unmapping(at + 5 * PAGE, PAGE);
        unsafe {
            let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + 5 * PAGE) as *mut _ };
            UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
        }
        let (fifth, all) = ask(fourth);
        assert_eq!(all, [5]);
        assert!(super::published(at, end));
        // Told of memory there, though there is none: asked about again.
        super::title_memory_allocated(at, PAGE);
        assert!(!super::published(at, end));
        let (_, all) = ask(fifth);
        assert_eq!(all, []);
        // A reservation of the ordinary kind is no placeholder.
        let plain = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert!(!super::placeholder(plain / PAGE));
        super::look_at_holes();
        assert!(!super::published(at, end), "block 0 stays asked about");
        assert!(super::published(at + PAGE, end), "the others are as they were");
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// Pages mapped into a placeholder, written and unmapped again, each by a
    /// thread of its own as the runtime does it, while others ask about all
    /// of it: what was written, and that a page came or went, is told to
    /// whoever asks after it, and blocks are known by their bits meanwhile.
    #[test]
    fn no_mapping_is_lost_between_askers() {
        let _one = crate::watch::one_view_test();
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 12;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            for block in 0..BLOCKS - 1 {
                VirtualFree((at + block * PAGE) as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            }
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section as usize)
        };
        let end = at + BLOCKS * PAGE;
        let (stop, by_bits) = (AtomicBool::new(false), AtomicUsize::new(0));
        let number = |written: &[(usize, u64)], block: usize| written.iter().find(|w| w.0 == at / PAGE + block).map_or(0, |w| w.1);
        std::thread::scope(|s| {
            let mappers: Vec<_> = (0..4usize)
                .map(|t| {
                    let number = &number;
                    s.spawn(move || {
                        for round in 0..120 {
                            let block = t * 3 + round % 3;
                            let to = at + block * PAGE;
                            let (before, _) = writes(at, end, true).expect("a view");
                            unsafe {
                                let view = MapViewOfFile3(
                                    section as _,
                                    GetCurrentProcess(),
                                    to as *const _,
                                    (block * PAGE) as u64,
                                    PAGE,
                                    MEM_REPLACE_PLACEHOLDER,
                                    PAGE_READWRITE,
                                    std::ptr::null_mut(),
                                    0,
                                );
                                assert_eq!(view.Value as usize, to);
                                super::title_memory_remapped(to, PAGE);
                                (to as *mut u8).write_volatile(round as u8);
                            }
                            let (mapped, written) = writes(at, end, true).expect("a view");
                            assert!(number(&written, block) > before, "mapped and written: not told");
                            unsafe { ((to + 9) as *mut u8).write_volatile(round as u8) };
                            let (again, written) = writes(to, to + PAGE, true).expect("a view");
                            assert!(number(&written, block) > mapped, "written again: not told");
                            super::title_memory_unmapping(to, PAGE);
                            unsafe {
                                let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: to as *mut _ };
                                assert_ne!(UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER), 0);
                            }
                            let _ = again;
                        }
                    })
                })
                .collect();
            for t in 0..3usize {
                let (stop, by_bits) = (&stop, &by_bits);
                s.spawn(move || {
                    let mut k = t;
                    while !stop.load(Ordering::Relaxed) {
                        k = (k * 5 + 3) % 64;
                        let (from, to) = (at + k % 6 * PAGE, end - k / 8 % 5 * PAGE);
                        by_bits.fetch_add(usize::from(super::published(from, to)), Ordering::Relaxed);
                        assert!(writes(from, to, true).is_some());
                    }
                });
            }
            let failed = mappers.into_iter().map(|m| m.join()).filter(Result::is_err).count();
            stop.store(true, Ordering::Relaxed);
            assert_eq!(failed, 0);
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        // All unmapped: known whole, and nothing but holes.
        writes(at, end, true).expect("a view");
        assert!(super::published(at, end));
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// The two tests around, with write faults that take no lock.
    #[test]
    fn bits_and_holes_with_faults_that_take_no_lock() {
        let _one = crate::watch::one_view_test();
        super::UNLOCKED_IN_TEST.set(true);
        bits_go_with_the_guard();
        holes_are_known_until_the_runtime_tells();
        super::UNLOCKED_IN_TEST.set(false);
    }

    /// A block's bit goes with everything that makes it the title's to write,
    /// or forgets it.
    #[test]
    fn bits_go_with_the_guard() {
        let _one = crate::watch::one_view_test();
        // SAFETY: a view of a section of our own, which stays.
        let at = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (2 * PAGE) as u32, std::ptr::null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        let end = at + 2 * PAGE;
        let takes: [&dyn Fn(); 4] = [
            &|| super::title_memory_remapped(at, PAGE),
            // SAFETY: the view.
            &|| unsafe { ((at + 8) as *mut u8).write_volatile(1) },
            &|| super::writing(at, 1),
            // (Told again, as of a view mapped there next: it is read-only.)
            &|| {
                super::title_memory_unmapping(at, PAGE);
                assert!(!super::published(at, end), "forgotten");
                super::title_memory_remapped(at, PAGE);
                let mut old = 0;
                // SAFETY: the view.
                unsafe { VirtualProtect(at as *const _, PAGE, PAGE_READWRITE, &mut old) };
            },
        ];
        for (i, take) in takes.iter().enumerate() {
            writes(at, end, true).expect("a view");
            assert!(super::published(at, end), "{i}");
            take();
            assert!(!super::published(at, end), "{i}");
            assert!(super::published(at + PAGE, end), "{i}: the other block");
        }
        super::title_memory_unmapping(at, 2 * PAGE);
    }

    /// A range's bits are all of its blocks', whatever lies beside them.
    #[test]
    fn bits_of_ranges() {
        static BITS: super::Bits = super::Bits::new();
        let blocks = [0usize, 1, 63, 64, 65, 127, 128, 200, 65535, 65536, 65537, 1 << 20, (1 << 31) - 1];
        for &b in &blocks {
            assert!(!BITS.all(b, b + 1));
            BITS.set(b);
            assert!(BITS.all(b, b + 1));
        }
        assert!(BITS.all(0, 2) && BITS.all(63, 66) && BITS.all(127, 129) && BITS.all(65535, 65538));
        assert!(!BITS.all(0, 3) && !BITS.all(62, 64) && !BITS.all(65534, 65536) && !BITS.all(5, 5));
        for b in 300..700 {
            BITS.set(b);
        }
        assert!(BITS.all(300, 700) && !BITS.all(299, 700) && !BITS.all(300, 701));
        BITS.clear(511);
        assert!(!BITS.all(300, 700) && BITS.all(300, 511) && BITS.all(512, 700));
        assert!(!BITS.all(1 << 40, (1 << 40) + 1), "outside the address space");
        // Cleared by ranges, whatever lies beside them; to the end of all.
        BITS.clear_all(310, 400);
        assert!(!BITS.any(310, 400) && BITS.all(300, 310) && BITS.all(400, 511) && BITS.all(512, 700));
        BITS.clear_all(65535, 65536);
        assert!(!BITS.any(65535, 65536) && BITS.all(65536, 65538));
        BITS.clear_all(0, usize::MAX);
        assert!(!BITS.any(0, 1 << 31));
        assert!(!BITS.swap_on(70) && BITS.swap_on(70) && BITS.all(70, 71));
    }
}

#[cfg(test)]
mod ask_holds {
    use super::{Askings, merged, overlaps};
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
    use std::time::Duration;

    #[test]
    fn ranges_are_merged_in_order_and_told_apart() {
        assert_eq!(merged(vec![(9, 12), (1, 3), (3, 5), (4, 4), (11, 20), (30, 31)]), [(1, 5), (9, 20), (30, 31)]);
        assert!(merged(vec![(5, 5)]).is_empty());
        let held = [(1, 5), (9, 20), (30, 31)];
        assert!(overlaps(&held, 0, 2));
        assert!(overlaps(&held, 4, 9));
        assert!(!overlaps(&held, 5, 9), "touching is not overlapping");
        assert!(!overlaps(&held, 20, 30));
        assert!(overlaps(&held, 19, 21));
        assert!(overlaps(&held, 0, usize::MAX));
        assert!(!overlaps(&held, 31, usize::MAX));
        assert!(!overlaps(&[], 0, usize::MAX));
    }

    /// Pages held by one asking hold up an asking of any of them, and of no
    /// other page; several are taken all at once.
    #[test]
    fn an_asking_waits_only_for_the_pages_it_asks_about() {
        // Far above any page the other tests' memory has.
        const AT: usize = usize::MAX / 2;
        let held = Askings::hold(vec![(AT, AT + 4), (AT + 10, AT + 12)]);
        // Other pages: at once.
        drop(Askings::hold(vec![(AT + 4, AT + 10), (AT + 12, AT + 20)]));
        drop(super::Asking::hold(AT + 5, AT + 6));
        // One page in common: not before the first lets go.
        let done = AtomicBool::new(false);
        std::thread::scope(|s| {
            s.spawn(|| {
                let _second = Askings::hold(vec![(AT + 6, AT + 8), (AT + 11, AT + 13)]);
                done.store(true, SeqCst);
            });
            std::thread::sleep(Duration::from_millis(100));
            assert!(!done.load(SeqCst), "an asking of a held page went ahead");
            drop(held);
        });
        assert!(done.load(SeqCst));
        // And all of them are let go.
        drop(Askings::hold(vec![(AT, AT + 20)]));
    }

    #[test]
    fn fault_again_caps_rapid_retries_and_resets_across_addresses_or_delay() {
        use std::time::{Duration, Instant};
        let t0 = Instant::now();
        let addr_a = 0x1000_0000usize;
        let addr_b = 0x1000_1000usize;
        // Same address within 1 ms is allowed up to `most` times, then asks Windows.
        assert!(super::again_at(addr_a, 2, t0));
        assert!(super::again_at(addr_a, 2, t0 + Duration::from_micros(200)));
        assert!(!super::again_at(addr_a, 2, t0 + Duration::from_micros(400)));
        // After >= 1 ms at the same address, the counter resets.
        assert!(super::again_at(addr_a, 2, t0 + Duration::from_millis(2)));
        // A different address resets the counter immediately.
        assert!(super::again_at(addr_b, 1, t0 + Duration::from_millis(2)));
        assert!(!super::again_at(addr_b, 1, t0 + Duration::from_millis(2)));
        // Another thread's `AGAIN` state is isolated from this thread's exhaustion.
        std::thread::spawn(move || {
            assert!(super::again_at(addr_b, 1, t0 + Duration::from_millis(2)));
            assert!(!super::again_at(addr_b, 1, t0 + Duration::from_millis(2)));
        })
        .join()
        .expect("spawned thread completes");
        assert!(!super::again_at(addr_b, 1, t0 + Duration::from_millis(2)));
    }

    #[test]
    fn guard_later_dedups_pending_and_preserves_writes_across_64_blocks() {
        let _one = crate::watch::one_view_test();
        use std::sync::atomic::Ordering;
        use std::time::{Duration, Instant};
        use super::{BLOCK, LATER_IN_TEST, guard_batch, guards, title_memory_unmapping};
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            PAGE_READWRITE, UnmapViewOfFile,
        };

        assert_eq!(super::LATER_CHUNK_BLOCKS, 64);
        const BLOCKS: usize = 70;
        const SIZE: usize = BLOCKS * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_unmapping(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: pagefile-backed view for this test only.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let mapped = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!mapped.Value.is_null());
            View(mapped)
        };
        let start = view.0.Value as usize;
        let first = start / BLOCK;
        let last = first + BLOCKS;
        let expected: Vec<usize> = (first..last).collect();

        // Guard restore of thread-local `LATER_IN_TEST`.
        struct ResetLater;
        impl Drop for ResetLater {
            fn drop(&mut self) {
                LATER_IN_TEST.set(false);
            }
        }
        let _reset = ResetLater;
        LATER_IN_TEST.set(true);

        // 1. Hold `LATER.0` briefly while testing `PENDING_GUARD` dedup: first `guard_batch`
        //    would queue; even with `PENDING_GUARD` pre-set on all blocks, `guard_batch` MUST
        //    still report every unguarded block as written (100% write-loss-free) and push 0 runs!
        let before_queued = super::LATER_DONE[0].load(Ordering::Relaxed);
        for b in first..last {
            super::PENDING_GUARD.set(b);
        }
        let res_while_pending = guard_batch(&[(start, start + SIZE)]);
        assert_eq!(res_while_pending[0].as_deref(), Some(expected.as_slice()));
        assert_eq!(
            super::LATER_DONE[0].load(Ordering::Relaxed),
            before_queued,
            "blocks already in PENDING_GUARD must not be re-pushed to LATER"
        );
        super::PENDING_GUARD.clear_all(first, last);

        // 2. Real async guard pass across 70 blocks (> 64-block chunk boundary):
        //    queues once to `victory-guard`, protects all 70 blocks with `clean = false`,
        //    clears `PENDING_GUARD`, then 1 post-guard asking marks `g.clean` and stabilizes!
        let res1 = guard_batch(&[(start, start + SIZE)]);
        assert_eq!(res1[0].as_deref(), Some(expected.as_slice()));
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let all_protected = {
                let g = guards();
                g.protected.all(first, last) && !super::PENDING_GUARD.any(first, last)
            };
            if all_protected {
                break;
            }
            assert!(Instant::now() < deadline, "victory-guard did not finish protecting 70 blocks");
            std::thread::sleep(Duration::from_millis(2));
        }
        // First asking after `victory-guard` does 1 post-guard check (catches guard-window writes)
        // and promotes blocks to `g.clean`.
        let res2 = guard_batch(&[(start, start + SIZE)]);
        assert_eq!(res2[0].as_deref(), Some(expected.as_slice()));
        // Subsequent asking sees all 70 blocks clean -> empty written set!
        let res3 = guard_batch(&[(start, start + SIZE)]);
        assert_eq!(res3[0].as_deref(), Some(&[][..]));
    }

    #[test]
    fn guard_later_defaults_on_for_vulkan_bypass_and_honors_explicit_overrides() {
        assert!(super::guard_later_for(None, true));
        assert!(!super::guard_later_for(None, false));
        assert!(super::guard_later_for(Some(""), true));
        assert!(!super::guard_later_for(Some("0"), true));
        assert!(!super::guard_later_for(Some("false"), true));
        assert!(!super::guard_later_for(Some("OFF"), true));
        assert!(super::guard_later_for(Some("1"), false));
        assert!(super::guard_later_for(Some("true"), false));
        assert!(super::guard_later_for(Some("on"), false));
    }

    #[test]
    fn guard_batch_pending_guard_fast_path_skips_guards_lock_and_dedups() {
        let _one = crate::watch::one_view_test();
        use std::sync::atomic::Ordering;
        use super::{BLOCK, LATER_IN_TEST, guard_batch, guards, title_memory_unmapping};
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            PAGE_READWRITE, UnmapViewOfFile,
        };

        const BLOCKS: usize = 8;
        const SIZE: usize = BLOCKS * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_unmapping(self.0.Value as usize, SIZE);
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let mapped = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!mapped.Value.is_null());
            View(mapped)
        };
        let start = view.0.Value as usize;
        let first = start / BLOCK;
        let last = first + BLOCKS;
        let expected: Vec<usize> = (first..last).collect();

        struct ResetLater {
            first: usize,
            last: usize,
        }
        impl Drop for ResetLater {
            fn drop(&mut self) {
                super::PENDING_GUARD.clear_all(self.first, self.last);
                LATER_IN_TEST.set(false);
            }
        }
        let _reset = ResetLater { first, last };
        LATER_IN_TEST.set(true);
        for b in first..last {
            super::PENDING_GUARD.set(b);
        }

        // Hold `GUARDS` on THIS thread while calling `guard_batch`: if `guard_batch`
        // attempted to acquire `GUARDS`, this would deadlock; instead it takes the
        // lock-free `PENDING_GUARD` fast-path, preserves every block as written, and
        // enqueues 0 duplicate runs to `LATER`.
        let before_queued = super::LATER_DONE[0].load(Ordering::Relaxed);
        let _held = guards();
        let res = guard_batch(&[(start, start + SIZE)]);
        drop(_held);

        assert_eq!(res[0].as_deref(), Some(expected.as_slice()));
        assert_eq!(
            super::LATER_DONE[0].load(Ordering::Relaxed),
            before_queued,
            "blocks already in PENDING_GUARD must not be re-queued"
        );
    }
}

#[cfg(test)]
mod blocks_all_tests {
    use super::Blocks;

    /// `Blocks::all` answers as counting the range block by block did, across words and pieces.
    #[test]
    fn all_is_the_count_of_the_range() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let span = Blocks::IN_PIECE * 2 + 300;
        for round in 0..200 {
            let mut set = Blocks::new();
            let start = Blocks::IN_PIECE - 150;
            let hole = next() as usize % (span * 2);
            for block in start..start + span {
                if block != start + hole && (round % 7 != 0 || next() % 50 != 0) {
                    set.insert(block);
                }
            }
            for _ in 0..200 {
                let a = start.saturating_sub(70) + next() as usize % (span + 140);
                let b = a + next() as usize % 300;
                let counted = set.range(a..b).count() == b - a;
                assert_eq!(set.all(a, b), counted, "round {round}, [{a}, {b})");
            }
        }
        assert!(Blocks::new().all(5, 5));
        assert!(!Blocks::new().all(5, 6));
    }

    #[test]
    fn writecombine_and_nocache_modifier_masking_preserves_access_and_guard_bits() {
        const PAGE_NOACCESS: u32 = 0x01;
        const PAGE_READONLY: u32 = 0x02;
        const PAGE_READWRITE: u32 = 0x04;
        const PAGE_WRITECOPY: u32 = 0x08;
        const PAGE_EXECUTE_READ: u32 = 0x20;
        const PAGE_EXECUTE_READWRITE: u32 = 0x40;
        const PAGE_GUARD: u32 = 0x100;
        const PAGE_NOCACHE: u32 = 0x200;
        const PAGE_WRITECOMBINE: u32 = 0x400;

        #[cfg(windows)]
        let guardable = super::is_guardable_prot;
        #[cfg(not(windows))]
        let guardable = |p: u32| {
            matches!(
                p & !(PAGE_NOCACHE | PAGE_WRITECOMBINE),
                PAGE_READWRITE | PAGE_READONLY
            )
        };

        assert!(guardable(PAGE_READWRITE));
        assert!(guardable(PAGE_READONLY));
        assert!(guardable(PAGE_READWRITE | PAGE_WRITECOMBINE));
        assert!(guardable(PAGE_READONLY | PAGE_WRITECOMBINE));
        assert!(guardable(PAGE_READWRITE | PAGE_NOCACHE));
        assert!(guardable(PAGE_READONLY | PAGE_NOCACHE));
        assert!(guardable(PAGE_READWRITE | PAGE_NOCACHE | PAGE_WRITECOMBINE));

        // Guard pages, code pages, no-access, and copy-on-write MUST NOT be guarded.
        assert!(!guardable(PAGE_READWRITE | PAGE_GUARD));
        assert!(!guardable(PAGE_READWRITE | PAGE_GUARD | PAGE_WRITECOMBINE));
        assert!(!guardable(PAGE_NOACCESS));
        assert!(!guardable(PAGE_WRITECOPY));
        assert!(!guardable(PAGE_EXECUTE_READ));
        assert!(!guardable(PAGE_EXECUTE_READWRITE));
    }

    #[test]
    fn all_blocks_clean_enforces_bounds_and_conservative_flags() {
        use super::{ALIASED, BESIDE, BLOCK, CLEAN_BITS, OPENING, PUBLISHED, TOLD, WRITTEN_BUCKET_MAX, WRITTEN_BUCKETS, WRITTEN_BUCKET_SHIFT};

        // Bounds, empty, and overflow checks MUST return false.
        assert!(!super::all_blocks_clean(0x1_0000_0000, 0));
        assert!(!super::all_blocks_clean(u64::MAX - 16, 64));
        assert!(!super::all_blocks_clean(1u64 << 50, 4096));

        // Use a dedicated high-VA synthetic block span that does not collide with real mappings.
        let b0 = 0x10_0000usize; // VA = 0x10_0000 * 64 KiB = 64 GiB
        let va0 = (b0 * BLOCK) as u64;
        CLEAN_BITS.clear_all(b0, b0 + 4);
        BESIDE.clear_all(b0, b0 + 4);
        OPENING.clear_all(b0, b0 + 4);
        TOLD.clear_all(b0, b0 + 4);
        PUBLISHED.clear_all(b0, b0 + 4);
        ALIASED.clear_all(b0, b0 + 4);

        assert!(!super::all_blocks_clean(va0, 3 * BLOCK));

        for b in b0..b0 + 3 {
            CLEAN_BITS.set(b);
        }
        assert!(super::all_blocks_clean(va0, 3 * BLOCK));
        assert!(super::all_blocks_clean(va0 + 123, 3 * BLOCK - 200));
        // Extending into unguarded block b0+3 MUST return false.
        assert!(!super::all_blocks_clean(va0, 3 * BLOCK + 1));

        // Any block in BESIDE, OPENING, or TOLD MUST force false immediately.
        BESIDE.set(b0 + 1);
        assert!(!super::all_blocks_clean(va0, 3 * BLOCK));
        BESIDE.clear(b0 + 1);
        assert!(super::all_blocks_clean(va0, 3 * BLOCK));

        OPENING.set(b0 + 2);
        assert!(!super::all_blocks_clean(va0, 3 * BLOCK));
        OPENING.clear(b0 + 2);
        assert!(super::all_blocks_clean(va0, 3 * BLOCK));

        TOLD.set(b0);
        assert!(!super::all_blocks_clean(va0, 3 * BLOCK));
        TOLD.clear(b0);
        assert!(super::all_blocks_clean(va0, 3 * BLOCK));

        // `range_clean_unwritten_since` checks PUBLISHED, !ALIASED, and per-bucket write gen.
        for b in b0..b0 + 3 {
            PUBLISHED.set(b);
        }
        let bucket = (b0 >> WRITTEN_BUCKET_SHIFT) & (WRITTEN_BUCKETS - 1);
        let prev_gen = WRITTEN_BUCKET_MAX[bucket].load(std::sync::atomic::Ordering::Acquire);
        let test_gen = prev_gen.saturating_add(10);
        WRITTEN_BUCKET_MAX[bucket].store(test_gen, std::sync::atomic::Ordering::Release);
        assert!(!super::range_clean_unwritten_since(va0, 3 * BLOCK, test_gen - 1));
        assert!(super::range_clean_unwritten_since(va0, 3 * BLOCK, test_gen));

        // Aliased block MUST NOT pass the lock-free shortcut.
        ALIASED.set(b0 + 1);
        assert!(!super::range_clean_unwritten_since(va0, 3 * BLOCK, test_gen));
        ALIASED.clear(b0 + 1);
        assert!(super::range_clean_unwritten_since(va0, 3 * BLOCK, test_gen));

        // Clearing CLEAN_BITS on any block fails both helpers.
        CLEAN_BITS.clear(b0 + 1);
        assert!(!super::all_blocks_clean(va0, 3 * BLOCK));
        assert!(!super::range_clean_unwritten_since(va0, 3 * BLOCK, test_gen));

        // Cleanup synthetic bits.
        CLEAN_BITS.clear_all(b0, b0 + 4);
        PUBLISHED.clear_all(b0, b0 + 4);
    }

    #[test]
    fn is_range_all_absent_checks_all_overlapping_blocks_and_bounds() {
        use super::{ABSENT, BLOCK};

        assert!(!super::is_range_all_absent(0x2000_0000, 0));
        assert!(!super::is_range_all_absent(usize::MAX - 16, 64));

        // Synthetic high-VA block span isolated from real allocations and other tests.
        let b0 = 0x10_0100usize;
        let va0 = b0 * BLOCK;
        ABSENT.clear_all(b0, b0 + 4);

        assert!(!super::is_range_all_absent(va0, 3 * BLOCK));
        ABSENT.set(b0);
        ABSENT.set(b0 + 1);
        assert!(!super::is_range_all_absent(va0, 3 * BLOCK));
        assert!(super::is_range_all_absent(va0, 2 * BLOCK));
        assert!(super::is_range_all_absent(va0 + 123, 2 * BLOCK - 200));

        ABSENT.set(b0 + 2);
        assert!(super::is_range_all_absent(va0, 3 * BLOCK));
        // Extending 1 byte into non-absent block b0+3 MUST return false.
        assert!(!super::is_range_all_absent(va0, 3 * BLOCK + 1));

        // Clearing any interior block immediately flips to false.
        ABSENT.clear(b0 + 1);
        assert!(!super::is_range_all_absent(va0, 3 * BLOCK));

        ABSENT.clear_all(b0, b0 + 4);
    }

    #[test]
    fn lockfree_publish_ranges_respects_held_and_clean_dekker_invariant() {
        use super::{BESIDE, CLEAN_BITS, HELD_BITS, OPENING, PUBLISHED, guards, publish, publish_ranges};

        // Synthetic high-VA block span isolated from real allocations and other tests.
        let b0 = 0x10_0200usize;
        CLEAN_BITS.clear_all(b0, b0 + 5);
        HELD_BITS.clear_all(b0, b0 + 5);
        PUBLISHED.clear_all(b0, b0 + 5);
        BESIDE.clear_all(b0, b0 + 5);
        OPENING.clear_all(b0, b0 + 5);

        // Hold `GUARDS` on THIS thread while calling `publish_ranges` and `publish`:
        // proves both are 100% lock-free (would deadlock if they acquired `GUARDS`).
        let _guard_lock = guards();

        // b0: clean, b0+1: held, b0+2: neither (resting/pending), b0+3: clean+BESIDE, b0+4: clean+OPENING
        CLEAN_BITS.set(b0);
        HELD_BITS.set(b0 + 1);
        CLEAN_BITS.set(b0 + 3);
        BESIDE.set(b0 + 3);
        CLEAN_BITS.set(b0 + 4);
        OPENING.set(b0 + 4);

        publish_ranges(&[(b0, b0 + 5)]);
        assert!(PUBLISHED.any(b0, b0 + 1), "clean block must publish");
        assert!(PUBLISHED.any(b0 + 1, b0 + 2), "held block must publish");
        assert!(!PUBLISHED.any(b0 + 2, b0 + 3), "unclean/unheld block must not publish");
        assert!(!PUBLISHED.any(b0 + 3, b0 + 4), "BESIDE block must not publish");
        assert!(!PUBLISHED.any(b0 + 4, b0 + 5), "OPENING block must not publish");

        PUBLISHED.clear_all(b0, b0 + 5);
        publish(&[b0, b0 + 1, b0 + 2, b0 + 3, b0 + 4]);
        assert!(PUBLISHED.any(b0, b0 + 1));
        assert!(PUBLISHED.any(b0 + 1, b0 + 2));
        assert!(!PUBLISHED.any(b0 + 2, b0 + 3));
        assert!(!PUBLISHED.any(b0 + 3, b0 + 4));
        assert!(!PUBLISHED.any(b0 + 4, b0 + 5));

        CLEAN_BITS.clear_all(b0, b0 + 5);
        HELD_BITS.clear_all(b0, b0 + 5);
        PUBLISHED.clear_all(b0, b0 + 5);
        BESIDE.clear_all(b0, b0 + 5);
        OPENING.clear_all(b0, b0 + 5);
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn retain_retry_open_blocks_never_blocks_on_guards_contention() {
        use super::{ABSENT, BESIDE, PENDING_GUARD, PUBLISHED, guards, retain_retry_open_blocks};

        let b0 = 0x10_0300usize;
        ABSENT.clear_all(b0, b0 + 4);
        PUBLISHED.clear_all(b0, b0 + 4);
        BESIDE.clear_all(b0, b0 + 4);
        PENDING_GUARD.clear_all(b0, b0 + 4);

        // b0: published (must drop), b0+1: absent (must drop), b0+2: BESIDE (must keep), b0+3: resting/other (must conservatively keep when GUARDS contended)
        PUBLISHED.set(b0);
        ABSENT.set(b0 + 1);
        BESIDE.set(b0 + 2);

        // Hold `GUARDS` on THIS thread: proves `retain_retry_open_blocks` never blocks/deadlocks!
        let _guard_lock = guards();
        let mut blocks = vec![b0, b0 + 1, b0 + 2, b0 + 3];
        retain_retry_open_blocks(&mut blocks);
        assert_eq!(blocks, vec![b0 + 2, b0 + 3]);

        ABSENT.clear_all(b0, b0 + 4);
        PUBLISHED.clear_all(b0, b0 + 4);
        BESIDE.clear_all(b0, b0 + 4);
        PENDING_GUARD.clear_all(b0, b0 + 4);
    }
}
