//! What shaders wrote goes into title memory on a few threads
//! (`VICTORY_LAND`, on by default; `=0` merges piece by piece on the thread
//! that lands flights, as before).
//!
//! The relay's thread (`crate::host::relay`) was 58-60 ms of a 104 ms frame
//! landing (run record-1): some 1,500 pieces of 64 KiB, 98 MB, fetched from
//! copies in the card's memory, and each of them searched from both ends,
//! cleared room for, read from title memory, copied, merged and compared
//! again while it was put, one after the other; a lock and a protection
//! call to open the guard of each, and the kernel's fault on the first
//! write to each 4 KiB page of memory just made writable again.
//!
//! Here a piece is merged in one pass ([`crate::safecopy::merge`]): what
//! the card holds is compared with what it held 32 bytes at a time, title
//! memory is read only where they differ, just before the dwords that
//! change are stored. The pieces of a landing are cut into jobs for a few
//! threads kept for it ([`Pool`]).
//!
//! What stays in order: pieces in the same 64 KiB of title memory are in
//! one job, in the order they were given (two copies may hold the same
//! title memory); a landing's copies in the card's memory come before its
//! other copies; a landing is done, whole, before the title is told
//! anything and before the next one starts (`Host::relay_land`).
//!
//! With `VICTORY_LAND_BESIDE` (on by default) title memory that is a view of
//! the title's physical pages is written through a view of our own of the
//! same pages ([`crate::inplace::beside`]). The guards (`crate::watch`) are
//! read-only title views: they stay as they are, no protection changes, and
//! [`crate::watch::landed_beside`] notes the blocks written afterwards, so
//! that the next refresh takes them as before.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

/// The unit pieces are cut in (of title memory), and the guards' blocks.
pub(crate) const BLOCK: usize = 64 << 10;
/// The unit title memory is there or not in.
const PAGE: usize = 4096;
/// About this many bytes to a job.
const JOB: usize = 256 << 10;

/// See the file.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND").is_none_or(|v| v != "0") && crate::safecopy::on() && crate::shadow::exact_back())
}

/// How many threads land, the relay's own counted (`VICTORY_LAND_THREADS`).
fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let asked = std::env::var("VICTORY_LAND_THREADS").ok().and_then(|v| v.trim().parse().ok());
        asked.unwrap_or_else(|| std::thread::available_parallelism().map_or(2, |n| n.get() / 4).clamp(1, 4)).clamp(1, 16)
    })
}

/// Whether views of the title's pages are written through one of ours.
fn beside_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_BESIDE").is_none_or(|v| v != "0"))
}

/// Whether pieces an earlier fetch holds as they are now are left out
/// ([`Had`]; `VICTORY_LAND_SKIP=1`, off by default: counted either way).
pub(crate) fn skip_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_SKIP").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line; microseconds first.
pub(crate) mod stat {
    /// Which pieces to fetch; their list recorded and sent.
    pub(crate) const GATHER: usize = 0;
    /// Looking for what shaders wrote to copies in the PC's memory, the part
    /// done while the fetch was on its way.
    pub(crate) const SCAN_BESIDE: usize = 1;
    /// The same, with nothing else to wait for.
    pub(crate) const SCAN: usize = 2;
    /// Merging what was fetched: until the last job is done, and the jobs'
    /// time on all threads.
    pub(crate) const CARD: usize = 3;
    pub(crate) const CARD_ALL: usize = 4;
    /// Merging what the scan found.
    pub(crate) const BACK: usize = 5;
    pub(crate) const BACK_ALL: usize = 6;
    /// In the jobs: waiting for the lock against the title's bytes going in.
    pub(crate) const LOCK: usize = 7;
    /// In the jobs: guards opened before a write, or noted after one.
    pub(crate) const NOTES: usize = 8;
    /// The flights' ranges done with; reading back, resets; what the title
    /// is told; the rest (the line's account).
    pub(crate) const DONE: usize = 9;
    pub(crate) const READ_BACKS: usize = 10;
    pub(crate) const TOLD: usize = 11;
    pub(crate) const REST: usize = 12;
    /// Counts: pieces merged, those with a new byte, their 4 KiB pages,
    /// those with a new byte, blocks of 32 bytes with a new byte, dwords put.
    pub(crate) const PIECES: usize = 13;
    pub(crate) const NEW_PIECES: usize = 14;
    pub(crate) const PAGES: usize = 15;
    pub(crate) const NEW_PAGES: usize = 16;
    pub(crate) const NEW_BLOCKS: usize = 17;
    pub(crate) const DWORDS: usize = 18;
    /// Pieces put through a view of ours, through the title's; pages where
    /// title memory was not there.
    pub(crate) const BESIDE: usize = 19;
    pub(crate) const DIRECT: usize = 20;
    pub(crate) const MISSING: usize = 21;
    /// Bytes asked for twice in a landing (fetched once); pieces and bytes
    /// an earlier fetch held already.
    pub(crate) const TWICE: usize = 22;
    pub(crate) const HAD: usize = 23;
    pub(crate) const HAD_BYTES: usize = 24;
    /// Jobs.
    pub(crate) const JOBS: usize = 25;
    /// Burying what waited for the landed submissions (`host::bury`): the
    /// releasing itself, in "the rest" (`VICTORY_BURY_ASIDE=0`), or handing
    /// it to the thread that drops it, after the waiters are woken.
    pub(crate) const BURY: usize = 26;
    pub(crate) const COUNT: usize = 27;
}

static STATS: [AtomicU64; stat::COUNT] = [const { AtomicU64::new(0) }; stat::COUNT];

pub(crate) fn count(which: usize, n: u64) {
    STATS[which].fetch_add(n, Ordering::Relaxed);
}

/// Adds the microseconds since `from` to `which`; now.
pub(crate) fn spent(which: usize, from: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    count(which, (now - from).as_micros() as u64);
    now
}

/// For the frame-rate line: where landing went, per frame.
pub(crate) fn log(frames: f64) {
    reads::log(frames);
    leave::log(frames);
    let t: Vec<f64> = TAKEN.iter().map(|t| t.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if t[0] > 0.0 {
        tracing::info!(
            "blocks landed in beside the guards per frame: {:.0}, {:.0} of them held by the copy they were landed through, which takes \
             them no more (VICTORY_LAND_TAKEN={})",
            t[0],
            t[1],
            u8::from(taken()),
        );
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if s[stat::PIECES] == 0.0 && s[stat::REST] == 0.0 {
        return;
    }
    let ms = |i: usize| s[i] / 1000.0;
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "landing per frame (VICTORY_LAND={}, {} threads): which pieces to fetch {:.2} ms, then the fetches (the relay's line); \
         looking through copies in the PC's memory {:.2} ms beside them and {:.2} ms more; merging what was fetched {:.2} ms \
         ({:.2} ms on all threads, {:.0} jobs), merging the others {:.2} ms ({:.2} on all threads); of the threads' time \
         {:.2} ms waiting for the title's bytes going in, {:.2} ms opening or noting guards; then ranges done with {:.2} ms, \
         read-backs and lists {:.2}, the title told {:.2}, the rest {:.2}; burying what was let go {:.2} ms (VICTORY_BURY_ASIDE={}: \n         {})",
        u8::from(on()),
        threads(),
        ms(stat::GATHER),
        ms(stat::SCAN_BESIDE),
        ms(stat::SCAN),
        ms(stat::CARD),
        ms(stat::CARD_ALL),
        s[stat::JOBS],
        ms(stat::BACK),
        ms(stat::BACK_ALL),
        ms(stat::LOCK),
        ms(stat::NOTES),
        ms(stat::DONE),
        ms(stat::READ_BACKS),
        ms(stat::TOLD),
        ms(stat::REST),
        ms(stat::BURY),
        u8::from(crate::host::bury_aside()),
        if crate::host::bury_aside() { "handed to the thread that drops it, after the waiters are woken" } else { "released here, in the rest" },
    );
    tracing::info!(
        "landed per frame: {:.0} pieces, {:.0} with a new byte; of their {:.0} pages of 4 KiB {:.0} with a new byte ({:.1} MB), \
         {:.1} MB in blocks of 32 bytes with one, {:.2} MB put as dwords; {:.0} pieces through a view of ours \
         (VICTORY_LAND_BESIDE={}), {:.0} through the title's; {:.0} pages not there; asked for twice in a landing {:.1} MB; \
         held already by an earlier fetch {:.0} pieces {:.1} MB (VICTORY_LAND_SKIP={})",
        s[stat::PIECES],
        s[stat::NEW_PIECES],
        s[stat::PAGES],
        s[stat::NEW_PAGES],
        mb(s[stat::NEW_PAGES] * PAGE as f64),
        mb(s[stat::NEW_BLOCKS] * 32.0),
        mb(s[stat::DWORDS] * 4.0),
        s[stat::BESIDE],
        u8::from(beside_on()),
        s[stat::DIRECT],
        s[stat::MISSING],
        mb(s[stat::TWICE]),
        s[stat::HAD],
        mb(s[stat::HAD_BYTES]),
        u8::from(skip_on()),
    );
}

/// Threads kept for landing, and the work they are at. (Also kept by the Vulkan bridge for
/// the copies of a pass over title memory, under another name.)
pub(crate) struct Pool {
    state: Mutex<State>,
    more: Condvar,
    idle: Condvar,
    /// Lock-free index of the next work item in the current batch.
    next: AtomicUsize,
    /// One batch at a time.
    turn: Mutex<()>,
    threads: usize,
}

struct State {
    /// What to do with each number below `count`.
    work: Option<Work>,
    count: usize,
    /// Helpers inside a call.
    running: usize,
    panicked: bool,
}

#[derive(Clone, Copy)]
struct Work(*const (dyn Fn(usize) + Sync));

// SAFETY: the closure may be called from any thread (`Sync`), and
// `Pool::each` keeps it alive until no helper is inside a call.
unsafe impl Send for Work {}

impl Pool {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn new(name: &'static str, threads: usize) -> &'static Pool {
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            state: Mutex::new(State { work: None, count: 0, running: 0, panicked: false }),
            more: Condvar::new(),
            idle: Condvar::new(),
            next: AtomicUsize::new(0),
            turn: Mutex::new(()),
            threads,
        }));
        for i in 1..threads {
            // (A helper that is not there is only missed.)
            let _ = std::thread::Builder::new().name(format!("{name}-{i}")).spawn(move || {
                if name == "victory-land" {
                    crate::cores::keep_helper_on_fast_cores(name);
                } else {
                    crate::cores::keep_many_on_fast_cores(name);
                }
                pool.help()
            });
        }
        pool
    }

    fn help(&self) {
        // (The thread that calls `each` waits for this one's share.)
        let mut priority = crate::cores::Priority::new();
        let mut state = self.state();
        loop {
            let Some(work) = state.work else {
                state = self.more.wait(state).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            let count = state.count;
            if self.next.load(Ordering::Relaxed) >= count {
                state = self.more.wait(state).unwrap_or_else(|e| e.into_inner());
                continue;
            }
            state.running += 1;
            drop(state);
            let mut panicked = false;
            loop {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                if i >= count {
                    break;
                }
                let working = crate::timeline::span("a landing's job");
                // SAFETY: counted in `running`, so `each` has not returned.
                let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*work.0)(i) }));
                working.end();
                if ran.is_err() {
                    panicked = true;
                    break;
                }
            }
            priority.keep();
            state = self.state();
            state.running -= 1;
            state.panicked |= panicked;
            if state.running == 0 && state.work.is_none() {
                self.idle.notify_all();
            }
        }
    }

    /// Calls `f` with every number below `count`, on the pool's threads and
    /// this one, and returns when every call has.
    pub(crate) fn each(&self, count: usize, f: &(dyn Fn(usize) + Sync)) {
        if count < 2 || self.threads < 2 {
            (0..count).for_each(f);
            return;
        }
        let _spread = crate::timeline::span("landing: spread over threads");
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the lifetime is left out only until this call returns, and
        // it does not before no helper is inside `f` and none can enter.
        let work = Work(unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), *const (dyn Fn(usize) + Sync + 'static)>(f) });
        let mut state = self.state();
        self.next.store(0, Ordering::Release);
        (state.work, state.count, state.panicked) = (Some(work), count, false);
        drop(state);
        if count > self.threads {
            self.more.notify_all();
        } else {
            (1..count).for_each(|_| self.more.notify_one());
        }
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            loop {
                let i = self.next.fetch_add(1, Ordering::Relaxed);
                if i >= count {
                    break;
                }
                f(i);
            }
        }));
        // (After a panic here: nothing more is begun.)
        self.next.store(count, Ordering::Relaxed);
        let mut state = self.state();
        state.work = None;
        // Awake a little while for the helpers' last calls, if that is asked
        // for (`crate::shadow::wait_spin`): no helper can begin another now,
        // so `running` only falls; the wait below is the one that counts.
        let most = crate::shadow::wait_spin();
        if most > 0 && state.running > 0 {
            drop(state);
            crate::shadow::spin_for(most, || self.state.try_lock().is_ok_and(|state| state.running == 0));
            state = self.state();
        }
        while state.running > 0 {
            state = self.idle.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        let panicked = state.panicked;
        drop(state);
        if let Err(panic) = ran {
            std::panic::resume_unwind(panic);
        }
        assert!(!panicked, "a job of landing panicked");
    }
}

/// [`Pool::each`] on the threads kept for landing.
pub(crate) fn each(count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| Pool::new("victory-land", threads())).each(count, f);
}

/// [`Pool::each`] on threads kept for the title's bytes under flights' writes
/// (`VICTORY_UNDER_THREADS`, 6 with this one).
pub(crate) fn each_under(count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::env::var("VICTORY_UNDER_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(6usize);
        Pool::new("victory-under", threads.clamp(1, 16))
    })
    .each(count, f);
}

/// Calls `f` with every number below `count`, on this thread and on threads
/// kept for making descriptors (`VICTORY_VIEW_THREADS`, 4 with this one, 6 for records; 1:
/// on this one alone). Those for `records`, the heaps' records copied as
/// bytes, are others than those for the views picked by index: submissions
/// wait for the first, lists for the second, and each kept the other waiting.
pub(crate) fn each_view(records: bool, count: usize, f: &(dyn Fn(usize) + Sync)) {
    static POOLS: [OnceLock<&'static Pool>; 2] = [const { OnceLock::new() }; 2];
    POOLS[usize::from(records)]
        .get_or_init(|| {
            let threads = std::env::var("VICTORY_VIEW_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(if records { 6usize } else { 4 });
            Pool::new(if records { "victory-records" } else { "victory-views" }, threads.clamp(1, 16))
        })
        .each(count, f);
}

/// A piece to land: the copy's number, the title address, its bytes.
pub(crate) type Piece = (u64, usize, usize);

/// `pieces` in the order they are landed: by the 64 KiB block of title
/// memory they lie in, those in one block in the order given (each is
/// within one block). Where one copy alone has pieces in a block, those
/// that overlap or touch are one piece: a landing's flights declare parts
/// of the same memory, and what overlapped came down and was merged twice.
/// Each with the number of the piece given that it begins with.
pub(crate) fn ordered(pieces: &[Piece]) -> Vec<(usize, usize, usize)> {
    let mut order: Vec<usize> = (0..pieces.len()).collect();
    order.sort_by_key(|&i| pieces[i].1 / BLOCK);
    let mut out: Vec<(usize, usize, usize)> = Vec::with_capacity(order.len());
    for group in order.chunk_by(|&a, &b| pieces[a].1 / BLOCK == pieces[b].1 / BLOCK) {
        let alone = group.len() > 1 && group.iter().all(|&i| pieces[i].0 == pieces[group[0]].0);
        if !alone {
            out.extend(group.iter().map(|&i| (i, pieces[i].1, pieces[i].2)));
            continue;
        }
        let mut sorted = group.to_vec();
        sorted.sort_by_key(|&i| pieces[i].1);
        let begun = out.len();
        for i in sorted {
            let (_, at, len) = pieces[i];
            match out[begun..].last_mut() {
                Some(last) if at <= last.1 + last.2 => {
                    let end = (last.1 + last.2).max(at + len);
                    count(stat::TWICE, (last.2 + len - (end - last.1)) as u64);
                    last.2 = end - last.1;
                }
                _ => out.push((i, at, len)),
            }
        }
    }
    out
}

/// Pieces (title address, bytes; in [`ordered`]'s order) as jobs: runs of
/// about [`JOB`] bytes that end where a block ends.
pub(crate) fn jobs(pieces: &[(usize, usize)]) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    let (mut from, mut bytes) = (0, 0);
    for (i, &(at, len)) in pieces.iter().enumerate() {
        let new_block = i == 0 || pieces[i - 1].0 / BLOCK != at / BLOCK;
        if bytes >= JOB && new_block {
            out.push(from..i);
            (from, bytes) = (i, 0);
        }
        bytes += len;
    }
    if from < pieces.len() {
        out.push(from..pieces.len());
    }
    out
}

/// What earlier fetches brought, for as long as a flight they ran behind
/// has not landed: per fetch, the value the host's fence had been given
/// behind the last flight sent before it, and by copy (its number) and
/// piece the offsets it brought.
///
/// A fetch on the drawing queue runs behind everything sent before it, so
/// it brings what those flights' shaders wrote too, and the merge of it put
/// that into title memory. Their own landings flag the same pieces and
/// fetched them again, to find every byte merged. A piece that a fetch held
/// whole, behind the flight that flags it, has nothing more of that flight.
/// (Bytes left out of that merge, the title's that went up behind the
/// fetch, went up behind that flight too, and stand over what it wrote.)
#[derive(Default)]
pub(crate) struct Had(Vec<(u64, std::collections::HashMap<(u64, usize), (usize, usize)>)>);

impl Had {
    /// Flights from the one behind which `fence` is signalled on are landed
    /// next: what is of no use to them is dropped.
    pub(crate) fn landing(&mut self, fence: u64) {
        self.0.retain(|had| had.0 >= fence);
    }

    /// A fetch that ran behind every flight up to `fence` brought (copy,
    /// title address, bytes) `pieces`. They are merged before the next ask.
    pub(crate) fn fetched(&mut self, fence: u64, pieces: impl Iterator<Item = Piece>) {
        let mut all = std::collections::HashMap::new();
        for (copy, at, len) in pieces {
            // (Two parts of a block that do not touch: the longer one.)
            let had = all.entry((copy, at / BLOCK)).or_insert((at, at + len));
            if len > had.1 - had.0 {
                *had = (at, at + len);
            }
        }
        self.0.push((fence, all));
    }

    /// Whether a fetch behind the flight of `fence` brought all of the
    /// piece.
    pub(crate) fn holds(&self, fence: u64, (copy, at, len): Piece) -> bool {
        self.0.iter().any(|(behind, all)| *behind >= fence && all.get(&(copy, at / BLOCK)).is_some_and(|had| had.0 <= at && at + len <= had.1))
    }
}

/// Whether a piece is put through a view of ours while the runtime changes
/// a mapping too (`VICTORY_LAND_ANYTIME=0`: through the title's address, as
/// before).
///
/// While the world streams a change is under way nearly all the time (pages
/// are mapped in groups, eight threads side by side: 28 of 1,620 pieces a
/// frame went through a view of ours in run textures-4, 630 in run n03). Put
/// through the title's address a piece opens the guards of its blocks, 5,000
/// changes of protection a frame, which wait for the address-space lock the
/// mapping wants as well, and every refresh guards them again: the frame went
/// from 105 to 140 ms. The record names a run of a section only while it is
/// mapped there (it is taken out before a view goes and put in when one is
/// there), so the change is one of other memory, or one the title makes of
/// memory its shaders are writing at that moment, which it may not (its
/// fences are signalled after the landing).
fn anytime() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_ANYTIME").is_none_or(|v| v != "0"))
}

/// What a job wrote beside the guards, to be noted ([`Notes::flush`]).
#[derive(Default)]
pub(crate) struct Notes {
    /// Pages of 4 KiB, by number.
    pages: Vec<usize>,
    /// Per piece, from the first such page to the last: address, bytes.
    spans: Vec<(usize, usize)>,
    /// Per piece put beside the guards, all of it: its 64 KiB block and the
    /// copy it was landed through (which the job holds until the flush).
    landed: Vec<(usize, *const crate::shadow::Shadow)>,
}

// SAFETY: the pointers are used by the job that has the notes, in `flush`.
unsafe impl Send for Notes {}

/// Whether a copy a landing went through is noted as up to date with it
/// (`VICTORY_LAND_TAKEN=0`: it is not, and the next refresh copies the 64
/// KiB again and sends them up to the card, as before).
///
/// What a landing puts into title memory the copy holds already: the card
/// wrote it there, and a copy in the card's memory was given it on the CPU's
/// side by the same merge. But the block counted as written, for that copy
/// as for every other one, so the next refresh copied the whole block, sent
/// it up and had the card hash it again: some 900 blocks a frame landed
/// beside the guards, of the 103 MB a frame that went up (run record-1).
///
/// Why it may be left out ([`crate::shadow::Shadow::landed`]): the copy held
/// title memory's bytes of the block before the landing, if it had taken it
/// after the block's last noted write and no write was to be noted (the
/// block's bit, `crate::watch::block_published`), and the landing put the
/// same bytes into both. Only where one copy alone landed in the block.
fn taken() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_TAKEN").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: blocks landed in beside the guards, and
/// those of them the copy was noted as up to date with.
static TAKEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Notes {
    /// At the end of a job: what it wrote beside the guards is noted.
    pub(crate) fn flush(&mut self) {
        if self.pages.is_empty() {
            return;
        }
        let noting = std::time::Instant::now();
        let (now, blocks) = crate::watch::landed_beside(&self.pages, &self.spans);
        TAKEN[0].fetch_add(blocks.len() as u64, Ordering::Relaxed);
        if taken() {
            for (block, before) in blocks {
                let mut through = self.landed.iter().filter(|l| l.0 == block).map(|l| l.1);
                let Some(copy) = through.next() else {
                    continue;
                };
                if !copy.is_null() && through.all(|other| other == copy) {
                    // SAFETY: the job holds its copies until this is done.
                    let copy = unsafe { &*copy };
                    TAKEN[1].fetch_add(u64::from(copy.landed(block, before, now)), Ordering::Relaxed);
                }
            }
        }
        self.pages.clear();
        self.spans.clear();
        self.landed.clear();
        spent(stat::NOTES, noting);
    }
}

/// Lands one piece: `parts` (offsets from and to) of the bytes at `now`,
/// which the card wrote, go into title memory from `title` on and into
/// `held` ([`crate::safecopy::merge`] says how, and what `take` is). The
/// piece lies in one 64 KiB block of title memory. Returns the bytes put.
///
/// # Safety
/// `now` and `held` are ours from 0 to the last part's end, and nothing but
/// the card writes `now` there, nothing but this call `held`.
pub(crate) unsafe fn piece(
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: &[(usize, usize)],
    take: bool,
    notes: &mut Notes,
    copy: *const crate::shadow::Shadow,
) -> u64 {
    // SAFETY: the caller's.
    unsafe { piece_at(title, now, held, parts, take, notes, beside_on(), copy) }
}

/// [`piece`], and whether a view of ours is looked for.
///
/// # Safety
/// [`piece`]'s.
#[allow(clippy::too_many_arguments)]
unsafe fn piece_at(
    title: usize,
    now: *const u8,
    held: *mut u8,
    parts: &[(usize, usize)],
    take: bool,
    notes: &mut Notes,
    beside: bool,
    copy: *const crate::shadow::Shadow,
) -> u64 {
    let Some(end) = parts.last().map(|p| p.1) else {
        return 0;
    };
    // From here until the piece is put the runtime changes no mapping: our
    // view's address stays where the title sees `title`. Not waited for: if
    // a change is under way, what the record of the views says now does
    // ([`anytime`]), or the title's own address.
    let reading = beside.then(crate::watch::title_memory_reading_now).flatten();
    let beside = if reading.is_some() || beside && anytime() { crate::inplace::beside(title, end) } else { None };
    count(stat::PIECES, 1);
    count(if beside.is_some() { stat::BESIDE } else { stat::DIRECT }, 1);
    // The pages that differ, before any is written: none, and the guard
    // stays; else it is opened once for the piece.
    let mut differing = [true; BLOCK / PAGE + 1];
    let base = title / PAGE;
    if beside.is_none() {
        drop(reading);
        differing.fill(false);
        for_pages(title, parts, |from, n| {
            // SAFETY: the caller's.
            if unsafe { crate::safecopy::differ(now.add(from), held.add(from), n) } {
                differing[(title + from) / PAGE - base] = true;
            }
        });
        let Some(first) = differing.iter().position(|&d| d) else {
            for_pages(title, parts, |_, _| count(stat::PAGES, 1));
            return 0;
        };
        let last = differing.iter().rposition(|&d| d).unwrap_or(first);
        let (from, to) = (((base + first) * PAGE).max(title), ((base + last + 1) * PAGE).min(title + end));
        let opening = std::time::Instant::now();
        if reads::on() {
            reads::again(from, to - from);
        }
        crate::watch::landing(from, to - from);
        spent(stat::NOTES, opening);
    }
    let into = beside.unwrap_or(title);
    let since = crate::watch::changes();
    let (mut pages, mut new_pages, mut blocks, mut dwords, mut missing) = (0, 0u64, 0, 0, 0);
    let mut span: Option<(usize, usize)> = None;
    // Through the title's own address: the parts that changed
    // (`VICTORY_LAND_READS`).
    let mut apart: Vec<(usize, usize)> = Vec::new();
    for_pages(title, parts, |from, n| {
        pages += 1;
        if !differing[(title + from) / PAGE - base] {
            return;
        }
        // SAFETY: the caller's; title memory, by an address that shows it
        // (`beside`) or the title's own.
        let merge = |take| unsafe { crate::safecopy::merge(into.wrapping_add(from) as *mut u8, now.add(from), held.add(from), n, take) };
        let mut done = merge(take && beside.is_some());
        if !done.there && beside.is_none() {
            // Away only while the runtime changes a mapping beside it: the
            // rest of it when that is done. What is still not there then is
            // taken as the caller says.
            let mut put = done.dwords;
            let again = crate::watch::again_after_change(since, || {
                done = merge(false);
                put += done.dwords;
                done.there
            });
            if !again && take {
                done = merge(true);
                put += done.dwords;
            }
            done.dwords = put;
            // (What was new to the first try was new.)
            done.new = done.new.max(1);
        }
        blocks += done.new;
        dwords += done.dwords;
        missing += u64::from(!done.there);
        if done.new > 0 {
            new_pages += 1;
            if beside.is_some() {
                let page = (title + from) / PAGE;
                // (Two parts in one page.)
                if notes.pages.last() != Some(&page) {
                    notes.pages.push(page);
                }
                let s = span.get_or_insert((title + from, title + from + n));
                s.1 = title + from + n;
            } else if reads::on() {
                apart.push((title + from, n));
            }
        }
    });
    if let Some((from, to)) = span {
        notes.spans.push((from, to - from));
        // Not through a copy that is not to be noted, if that is asked: the
        // block then has two.
        let through = if missing == 0 { copy } else { std::ptr::null() };
        notes.landed.push((title / BLOCK, through));
    }
    if !apart.is_empty() {
        reads::watch(&apart);
    }
    count(stat::NEW_PIECES, u64::from(new_pages > 0));
    count(stat::PAGES, pages);
    count(stat::NEW_PAGES, new_pages);
    count(stat::NEW_BLOCKS, blocks);
    count(stat::DWORDS, dwords);
    count(stat::MISSING, missing);
    crate::shadow::PUT[0].fetch_add(u64::from(dwords > 0), Ordering::Relaxed);
    crate::shadow::PUT[2].fetch_add(dwords * 4, Ordering::Relaxed);
    dwords * 4
}

/// One 4 KiB page of title memory that some pair of [`words`] falls in.
struct Touched {
    /// The page's number in title memory (its address over 4 KiB).
    page: usize,
    /// Our own address of the page's first byte, as [`crate::inplace::beside`]
    /// gives it; 0: the page is put through the title's own address.
    view: usize,
    /// Some pair on it holds a value title memory does not (or title memory
    /// could not be read there): only set for pages put through the title's
    /// own address, where it decides whether the guards are opened.
    differs: bool,
    /// A dword was stored into it.
    stored: bool,
    /// A dword for it could not be read or stored (the page is not there).
    missing: bool,
}

/// Stores `value` at `at` (a multiple of 4). `Some(true)`: it differed and
/// is stored; `Some(false)`: it was there already; `None`: the page is not
/// there. `plain`: the caller holds `crate::watch::title_memory_reading`, so
/// the page is where our view says and one volatile load and store do; else
/// the store is [`crate::safecopy::merge`]'s, as [`piece`] makes it: the
/// 32 bytes of title memory around the dword are read, and only the dword,
/// and only if it differs, is stored with one masked store of a dword.
///
/// # Safety
/// `at` is a multiple of 4 and an address of title memory that may be read
/// and written (or, without `plain`, not mapped at all);
/// [`crate::safecopy::on`] has been asked.
unsafe fn put(at: usize, value: u32, plain: bool) -> Option<bool> {
    if plain {
        // SAFETY: the caller's; aligned, so each is one access, and the
        // title's own threads write other dwords beside it.
        unsafe {
            let p = at as *mut u32;
            if p.read_volatile() == value {
                return Some(false);
            }
            p.write_volatile(value);
        }
        return Some(true);
    }
    // `held` differs from `value` in every bit, so the merge looks at title
    // memory and stores the dword if that differs from `value`.
    let mut held = !value;
    // SAFETY: four bytes of ours on each side and the caller's address,
    // on 4 bytes, in one page; a fault leaves through the copier's failing exit.
    let merged = unsafe { crate::safecopy::merge(at as *mut u8, (&raw const value).cast::<u8>(), (&raw mut held).cast::<u8>(), 4, false) };
    merged.there.then_some(merged.dwords > 0)
}

/// Lands the pairs a gather made for one copy in the card's memory
/// (`VICTORY_IMAGE`): each is `[byte offset in the copy, value]`, in no
/// order, and `start` is the title address of the copy's first byte.
///
/// Where the bytes are: the pairs are in read-back memory (fetched from the
/// card by the copy queue) and each value goes to title memory with one
/// store of a dword, nothing in between: no copy of the pairs, no staging.
/// Who reads the result: the title's own CPU code. Runs on the relay thread
/// or one of the landing pool's ([`each`]), one call for each copy of a job;
/// the caller flushes `notes` at the end of the job, as for [`piece`].
///
/// Pages are put the way [`piece`] puts them. With a view of ours of the
/// title's pages ([`crate::inplace::beside`], `VICTORY_LAND_BESIDE`) the
/// store goes through it and the guards are left alone; the pages are noted
/// for [`Notes::flush`]. Else the title's own address is opened first
/// ([`crate::watch::landing`]), but only over the pages where some pair
/// differs (read through the fault-safe copier first, as `piece_at` does),
/// and every load and store goes through the fault-safe copier, because the
/// page may be gone; no notes are left there (`landing` has noted them), as
/// `piece` leaves none. A pair whose page is
/// not there is counted, not stored.
///
/// A pair whose offset, or whose address, is not a multiple of 4 is dropped
/// and not counted in the result (the caller's counter is of pages that were
/// not there); the first time in a process that happens it is logged. The
/// caller's pairs come from a gather over the copy's
/// parts, so nothing lies outside the copy; this does not know the copy's
/// length and cannot check it.
///
/// Returns the dwords stored (those equal to the value are not) and the
/// pairs not stored for lack of a page.
///
/// # Safety
/// `start` is the title address of a copy whose pairs these are, and `copy`
/// is that copy or null; title memory is as [`piece`]'s.
pub(crate) unsafe fn words(start: usize, pairs: &[[u32; 2]], notes: &mut Notes, copy: *const crate::shadow::Shadow) -> (u64, u64) {
    if pairs.is_empty() {
        return (0, 0);
    }
    // Logged once for the process: the relay calls this for every copy of
    // every submission.
    static COPIER_WARNED: AtomicBool = AtomicBool::new(false);
    static DROPPED_WARNED: AtomicBool = AtomicBool::new(false);
    if !crate::safecopy::on() {
        if !COPIER_WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!("{} pairs not landed: the fault-safe copier is off (VICTORY_SAFE_COPY=0)", pairs.len());
        }
        return (0, 0);
    }
    // The address of a pair's dword, if it is one we may store.
    let address = |offset: u32| {
        let at = start.checked_add(offset as usize)?;
        (offset.is_multiple_of(4) && at.is_multiple_of(4) && at.checked_add(4).is_some()).then_some(at)
    };
    // Pass one: the lowest and highest offset of the pairs we can store.
    let (mut lo, mut hi, mut dropped) = (usize::MAX, 0usize, 0u64);
    for &[offset, _] in pairs {
        if address(offset).is_some() {
            lo = lo.min(offset as usize);
            hi = hi.max(offset as usize);
        } else {
            dropped += 1;
        }
    }
    if dropped > 0 && !DROPPED_WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!("{dropped} of {} pairs dropped: an offset or an address is not on 4 bytes", pairs.len());
    }
    if lo > hi {
        return (0, 0);
    }
    // The pages touched, from the lowest to the highest: one bit each.
    let first = (start + lo) / PAGE;
    let span = (start + hi) / PAGE - first + 1;
    let mut bits = vec![0u64; span.div_ceil(64)];
    for &[offset, _] in pairs {
        if let Some(at) = address(offset) {
            let i = at / PAGE - first;
            bits[i / 64] |= 1 << (i % 64);
        }
    }
    let mut touched: Vec<Touched> = Vec::with_capacity(bits.iter().map(|w| w.count_ones() as usize).sum());
    for (w, &word) in bits.iter().enumerate() {
        let mut rest = word;
        while rest != 0 {
            touched.push(Touched { page: first + w * 64 + rest.trailing_zeros() as usize, view: 0, differs: false, stored: false, missing: false });
            rest &= rest - 1;
        }
    }
    // Where each page is written: the choice `piece_at` makes. The reading
    // guard is held while pages are put through our view, so the title sees
    // the same pages at its address meanwhile; if the runtime is changing a
    // mapping now, `anytime` says whether our view is still used.
    let beside = beside_on();
    let reading = beside.then(crate::watch::title_memory_reading_now).flatten();
    let plain = reading.is_some();
    if reading.is_some() || beside && anytime() {
        for t in &mut touched {
            t.view = crate::inplace::beside(t.page * PAGE, PAGE).unwrap_or(0);
        }
    }
    let (mut dwords, mut missing) = (0u64, 0u64);
    let page_of = |touched: &[Touched], at: usize| touched.binary_search_by_key(&(at / PAGE), |t| t.page).ok();
    // Pairs on pages with a view of ours, in the order given.
    if touched.iter().any(|t| t.view != 0) {
        for &[offset, value] in pairs {
            let Some(at) = address(offset) else {
                continue;
            };
            let Some(i) = page_of(&touched, at).filter(|&i| touched[i].view != 0) else {
                continue;
            };
            // SAFETY: our view of the page, held by `reading` or put through
            // the fault-safe copier; `at` is on 4 bytes.
            match unsafe { put(touched[i].view + at % PAGE, value, plain) } {
                Some(put) => {
                    dwords += u64::from(put);
                    touched[i].stored |= put;
                }
                None => {
                    touched[i].missing = true;
                    missing += 1;
                }
            }
        }
    }
    // The pages without one: the title's own address, after the guards are
    // told. `landing` takes locks the reading guard may not be held over
    // (`piece_at` lets it go first as well).
    drop(reading);
    if touched.iter().any(|t| t.view == 0) {
        // Which pages differ, before any guard is opened (a guarded block is
        // read-only, so a read needs no `landing`): none, and the guard
        // stays, as in `piece_at`. A dword that cannot be read marks its page
        // too, so the store below finds it missing and the retry is kept.
        for &[offset, value] in pairs {
            let Some(at) = address(offset) else {
                continue;
            };
            let Some(i) = page_of(&touched, at).filter(|&i| touched[i].view == 0) else {
                continue;
            };
            if touched[i].differs {
                continue;
            }
            let mut there = 0u32;
            // SAFETY: four bytes of ours and the caller's address, on 4 bytes; a
            // fault leaves through the copier's failing exit.
            let read = unsafe { crate::safecopy::copy((&raw mut there).cast::<u8>(), at as *const u8, 4) };
            touched[i].differs = !read || there != value;
        }
        for run in touched.chunk_by(|a, b| a.page + 1 == b.page && (a.view == 0 && a.differs) == (b.view == 0 && b.differs)) {
            if run[0].view == 0 && run[0].differs {
                crate::watch::landing(run[0].page * PAGE, run.len() * PAGE);
            }
        }
        let since = crate::watch::changes();
        // What was not there, with the pair's page: tried again when a
        // change of mapping that was under way is over.
        let mut failed: Vec<(usize, usize, u32)> = Vec::new();
        for &[offset, value] in pairs {
            let Some(at) = address(offset) else {
                continue;
            };
            // (A page where no pair differs holds every value already.)
            let Some(i) = page_of(&touched, at).filter(|&i| touched[i].view == 0 && touched[i].differs) else {
                continue;
            };
            // SAFETY: title memory through the fault-safe copier; `at` is on 4 bytes.
            match unsafe { put(at, value, false) } {
                Some(put) => {
                    dwords += u64::from(put);
                    touched[i].stored |= put;
                }
                None => failed.push((i, at, value)),
            }
        }
        if !failed.is_empty() {
            crate::watch::again_after_change(since, || {
                failed.retain(|&(i, at, value)| {
                    // SAFETY: as above.
                    match unsafe { put(at, value, false) } {
                        Some(put) => {
                            dwords += u64::from(put);
                            touched[i].stored |= put;
                            false
                        }
                        None => true,
                    }
                });
                failed.is_empty()
            });
            for &(i, _, _) in &failed {
                touched[i].missing = true;
            }
            missing += failed.len() as u64;
        }
    }
    // The notes, in the form `piece_at` leaves them, for the pages put
    // beside the guards: each page once, its span cut to the pairs' own
    // range (which lies in the copy), and each 64 KiB block once; a block
    // that has a page put the other way or a page missing is not noted as
    // landed through the copy.
    let (from, to) = (start + lo, start + hi + 4);
    for block in touched.chunk_by(|a, b| a.page / (BLOCK / PAGE) == b.page / (BLOCK / PAGE)) {
        let clean = block.iter().all(|t| t.view != 0 && !t.missing);
        let mut any = false;
        for t in block.iter().filter(|t| t.view != 0 && t.stored) {
            any = true;
            if notes.pages.last() != Some(&t.page) {
                notes.pages.push(t.page);
            }
            let (a, b) = ((t.page * PAGE).max(from), ((t.page + 1) * PAGE).min(to));
            notes.spans.push((a, b.saturating_sub(a)));
        }
        if any {
            notes.landed.push((block[0].page * PAGE / BLOCK, if clean { copy } else { std::ptr::null() }));
        }
    }
    count(stat::PAGES, touched.len() as u64);
    count(stat::DWORDS, dwords);
    count(stat::MISSING, touched.iter().filter(|t| t.missing).count() as u64);
    crate::shadow::PUT[0].fetch_add(u64::from(dwords > 0), Ordering::Relaxed);
    crate::shadow::PUT[2].fetch_add(dwords * 4, Ordering::Relaxed);
    (dwords, missing)
}

/// `parts` of a piece that begins at `title`, cut where 4 KiB pages of title
/// memory end: offset and bytes.
fn for_pages(title: usize, parts: &[(usize, usize)], mut f: impl FnMut(usize, usize)) {
    for &(from, to) in parts {
        let mut at = from;
        while at < to {
            let n = (PAGE - (title + at) % PAGE).min(to - at);
            f(at, n);
            at += n;
        }
    }
}

pub(crate) mod leave;
mod reads;
#[cfg(test)]
mod tests;
