//! The trace of the bottom levels a top level names that we have none for
//! (`VICTORY_RT_MISSING_TRACE=1`, off, read once): what the veto's causes on
//! the stats line count ("inside another", "refused (stream)", "never
//! built"), said address by address, so one run shows what those addresses
//! are.
//!
//! With the switch on, every call of the title's builder that the hardware's
//! structures see (`crate::rt`'s mirror: builds, updates, unpackings, statics
//! retried, top levels, copies), the title's unpackings as the interposer
//! sees them (`victory_hle`'s `bvh_builder`, [`rehydrated`]), the extents the
//! builder's calls name (`crate::memory::structure_extent`), the title's
//! frees and allocations (`crate::watch`) and every structure of ours let go
//! is noted in a [`History`]: a ring of the last [`CALLS_MOST`] of the
//! builder's events and [`MEMORY_MOST`] of memory's, each with its frame,
//! and an index of every title address a builder event ever began at (up to
//! [`EVER_MOST`] of them), with the frames it was first and last seen, the
//! kinds and the longest length.
//!
//! What is said, each line beginning "rt missing trace:", each address once:
//!
//! - "never built": the first [`NEVER_MOST`] distinct addresses that top
//!   levels' records name, that can be hit and that nothing of ours begins
//!   at or reaches over ([`super::Missing::Never`]), from the records the
//!   CPU patches (in upload memory) and from a read on the CPU of those the
//!   card's pass patches (title memory as the title's CPU sees it: what a
//!   shader of the title wrote there may not be in it), for the first
//!   [`RECORD_LOOKS_MOST`] top levels that miss some. Said: the record's
//!   fields, ours nearest below and above, what memory knows of the
//!   address, and the history over it and around it.
//! - "inside another": the first [`INSIDE_MOST`] of those ours below reaches
//!   over ([`super::Missing::Inside`]): ours that holds it, the offset, and
//!   the history of both addresses.
//! - "compressed": the first [`COMPRESSED_SAID_MOST`] bottom levels with a
//!   geometry of the title's own formats (a cluster stream or quantized
//!   positions, `crate::rt::decode`): the geometry as the title described
//!   it, word by word; the stream's header and its first triangle decoded
//!   on the CPU as the decode pass decodes it; the quantized positions'
//!   header and that triangle's three positions.
//!
//! Off, each place that notes asks [`on`] first: one relaxed load of a byte.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, MutexGuard};

use super::{Entry, GeometryDesc, INSTANCE_BYTES, InstanceRecord, Missing, Mirror, Refused, StructureMap};

// ---------------------------------------------------------------------------
// The switch
// ---------------------------------------------------------------------------

/// The switch's variable.
const SWITCH: &str = "VICTORY_RT_MISSING_TRACE";

/// The switch as read: 0 not read yet, 1 off, 2 on.
static STATE: AtomicU8 = AtomicU8::new(0);

/// Whether the trace is on: `VICTORY_RT_MISSING_TRACE=1`, read once. Every
/// place that notes an event asks this first, so off it costs one relaxed
/// load.
#[inline]
pub fn on() -> bool {
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => read_switch(),
    }
}

/// The first ask of [`on`]: the variable read and the answer kept (said
/// once when it is on, by whichever thread got there first).
#[cold]
fn read_switch() -> bool {
    let on = std::env::var_os(SWITCH).is_some_and(|v| v == "1");
    let state = if on { 2 } else { 1 };
    // (Two threads may read it at once: only the first one says so.)
    if STATE.compare_exchange(0, state, Relaxed, Relaxed).is_ok() && on {
        tracing::info!(
            "rt missing trace: on ({SWITCH}=1): the first {NEVER_MOST} never built, {INSIDE_MOST} inside another and {COMPRESSED_SAID_MOST} compressed bottom levels are said, each address once"
        );
    }
    on
}

// ---------------------------------------------------------------------------
// The history
// ---------------------------------------------------------------------------

/// Builder events the ring keeps at most (the oldest goes first).
pub(crate) const CALLS_MOST: usize = 1 << 16;
/// Memory events (frees and allocations) the ring keeps at most, apart from
/// the builder's so a burst of the title's allocations never pushes those
/// out.
pub(crate) const MEMORY_MOST: usize = 1 << 14;
/// Title addresses the index of builder events keeps at most; past it a new
/// address is counted, not kept (the ring still holds its event).
pub(crate) const EVER_MOST: usize = 1 << 18;
/// Bytes each side of an address its neighbourhood counts over.
pub(crate) const NEAR: u64 = 1 << 20;
/// Events over an address listed at most (the newest).
const LISTED_MOST: usize = 24;
/// Addresses of the index listed at most for one address.
const EVER_LISTED_MOST: usize = 8;

/// What an event is.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub(crate) enum Kind {
    /// The title built a bottom level at `at` (`len` its extent); `detail`
    /// what became of ours ([`ours_detail`]).
    Build,
    /// The title updated a bottom level at `at` from `other`.
    Update,
    /// The title unpacked a static at `at`, as the hardware's structures
    /// were handed it.
    Unpack,
    /// A static waiting for room tried again at `at`.
    Retry,
    /// The title built a top level at `at`, its records at `other`
    /// (`other_len` bytes); `detail` what ours was built as ([`top_detail`]).
    Top,
    /// The title copied `other` to `at` (`len` the copy's length, 0 not
    /// known); `detail` the mode and what became of ours ([`copy_detail`]).
    Copy,
    /// The title's unpacking call as the interposer saw it: `at` its
    /// destination, `other` its source; `detail` the level and whether the
    /// call succeeded ([`rehydrate_detail`]).
    Rehydrate,
    /// Ours for the title's structure at `at` let go; `detail` why ([`Gone`]).
    Gone,
    /// The builder's calls named `len` bytes from `at` (a structure, its
    /// scratch, or a top level's records) for the first time, or anew.
    Extent,
    /// The title freed or decommitted `len` bytes from `at`.
    Free,
    /// The title allocated `len` bytes from `at`.
    Alloc,
    /// Ours for the title's structure at `at` cut short to `len` bytes
    /// instead of being let go: `other` (`other_len` bytes) is what begins
    /// inside it (a structure put in above its start, or ours above a
    /// compaction whose slot's size reached over it).
    Trim,
}

impl Kind {
    /// Every kind, in the order of their bits in [`Ever::kinds`].
    pub(crate) const ALL: [Kind; 12] = [
        Kind::Build,
        Kind::Update,
        Kind::Unpack,
        Kind::Retry,
        Kind::Top,
        Kind::Copy,
        Kind::Rehydrate,
        Kind::Gone,
        Kind::Extent,
        Kind::Free,
        Kind::Alloc,
        Kind::Trim,
    ];

    /// Its place in [`Kind::ALL`].
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    /// Its name in the lines.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Kind::Build => "build",
            Kind::Update => "update",
            Kind::Unpack => "unpack",
            Kind::Retry => "retry",
            Kind::Top => "top",
            Kind::Copy => "copy",
            Kind::Rehydrate => "rehydrate",
            Kind::Gone => "gone",
            Kind::Extent => "extent",
            Kind::Free => "free",
            Kind::Alloc => "alloc",
            Kind::Trim => "trim",
        }
    }

    /// Whether it is memory's (kept in a ring of its own, not indexed).
    pub(crate) fn memory(self) -> bool {
        matches!(self, Kind::Free | Kind::Alloc)
    }
}

/// Why ours was let go ([`Kind::Gone`]'s detail).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Gone {
    /// Something of the title's was put where it overlapped (a bottom
    /// level of ours put in, a top level built over it).
    Overlapped = 0,
    /// Let go for room.
    Evicted = 1,
    /// A copy over it, or the list it was built in recorded nowhere.
    Dropped = 2,
}

/// The detail of a bottom level's event: 0 when ours was built, else one
/// past the refusal's [`Refused::index`].
pub(crate) fn ours_detail(refused: Option<Refused>) -> u32 {
    refused.map_or(0, |why| 1 + why.index() as u32)
}

/// What a top level of ours was built as ([`Kind::Top`]'s detail).
pub(crate) const TOP_WHOLE: u32 = 0;
pub(crate) const TOP_CARD: u32 = 1;
pub(crate) const TOP_VETO: u32 = 2;
pub(crate) const TOP_MISSING: u32 = 3;
pub(crate) const TOP_NO_SLOT: u32 = 4;

/// The detail of a top level's event, by what ours was built as.
pub(crate) fn top_detail(as_: Option<super::TopAs>) -> u32 {
    match as_ {
        Some(super::TopAs::Whole(_)) => TOP_WHOLE,
        Some(super::TopAs::Card(_)) => TOP_CARD,
        Some(super::TopAs::Veto(_)) => TOP_VETO,
        Some(super::TopAs::Missing(_)) => TOP_MISSING,
        None => TOP_NO_SLOT,
    }
}

/// What a copy did to ours ([`copy_detail`]'s second byte).
pub(crate) const COPY_ALIASED: u32 = 1;
pub(crate) const COPY_FROM_WAITING: u32 = 2;
pub(crate) const COPY_FROM_REFUSED: u32 = 3;
pub(crate) const COPY_FROM_NONE: u32 = 4;
pub(crate) const COPY_CLONED: u32 = 5;
pub(crate) const COPY_UNSIZED: u32 = 6;
pub(crate) const COPY_OTHER: u32 = 7;
pub(crate) const COPY_UNSIZED_MOVED: u32 = 8;

/// The detail of a copy's event: the title's mode in the low byte (as a
/// byte), what became of ours in the next.
pub(crate) fn copy_detail(mode: i32, outcome: u32) -> u32 {
    (mode as u32 & 0xFF) | outcome << 8
}

/// The detail of an unpacking call's event: the level (the title's kind) in
/// the low byte, 1 in the next when the call succeeded.
pub fn rehydrate_detail(kind: u32, ok: bool) -> u32 {
    (kind & 0xFF) | u32::from(ok) << 8
}

/// One event of the history.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Event {
    /// The frame it was noted in (`crate::frame::current`).
    pub frame: u64,
    pub kind: Kind,
    /// By kind: see [`Kind`].
    pub detail: u32,
    /// The title address it is at, and its bytes there (0 not known: taken
    /// as one byte).
    pub at: u64,
    pub len: u64,
    /// A second title address it reads (an update's or a copy's source, a
    /// top level's records, an unpacking's source), and its bytes; 0 none.
    pub other: u64,
    pub other_len: u64,
}

/// Whether `[start, start + len)` (one byte when `len` is 0) holds `addr`.
fn holds(start: u64, len: u64, addr: u64) -> bool {
    start != 0 && start <= addr && addr < start.saturating_add(len.max(1))
}

/// Whether `[start, start + len)` (one byte when `len` is 0) meets
/// `[from, to)`.
fn meets(start: u64, len: u64, from: u64, to: u64) -> bool {
    start != 0 && start < to && start.saturating_add(len.max(1)) > from
}

impl Event {
    /// Whether either of its ranges holds `addr`.
    pub(crate) fn touches(&self, addr: u64) -> bool {
        holds(self.at, self.len, addr) || holds(self.other, self.other_len, addr)
    }

    /// Whether either of its ranges meets the `span` bytes each side of
    /// `addr`.
    pub(crate) fn near(&self, addr: u64, span: u64) -> bool {
        let (from, to) = (addr.saturating_sub(span), addr.saturating_add(span).saturating_add(1));
        meets(self.at, self.len, from, to) || meets(self.other, self.other_len, from, to)
    }

    /// The event as a line's words: kind, frame, ranges and detail.
    pub(crate) fn said(&self) -> String {
        let other = if self.other != 0 { format!(" from {:#x}+{:#x}", self.other, self.other_len) } else { String::new() };
        let detail = match self.kind {
            Kind::Build | Kind::Update | Kind::Unpack | Kind::Retry => match self.detail {
                0 => "ours built".to_string(),
                n => format!("ours refused ({})", Refused::ALL.get(n as usize - 1).map_or("?", |why| why.name())),
            },
            Kind::Top => match self.detail {
                TOP_WHOLE => "ours whole".to_string(),
                TOP_CARD => "ours on the card".to_string(),
                TOP_VETO => "ours the veto".to_string(),
                TOP_MISSING => "ours missing bottom levels".to_string(),
                _ => "no slot".to_string(),
            },
            Kind::Copy => {
                let outcome = match self.detail >> 8 {
                    COPY_ALIASED => "ours moved",
                    COPY_FROM_WAITING => "a waiting build moved",
                    COPY_FROM_REFUSED => "a refusal carried",
                    COPY_FROM_NONE => "nothing of ours to move",
                    COPY_CLONED => "a clone (of ours, if ours was there)",
                    COPY_UNSIZED => "unsized, ours dropped",
                    COPY_UNSIZED_MOVED => "unsized, ours moved by its own length",
                    _ => "ours dropped",
                };
                format!("mode {} {outcome}", self.detail & 0xFF)
            }
            Kind::Rehydrate => format!("level {} {}", self.detail & 0xFF, if self.detail >> 8 & 1 != 0 { "ok" } else { "failed" }),
            Kind::Gone => match self.detail {
                0 => "overlapped".to_string(),
                1 => "evicted for room".to_string(),
                _ => "dropped".to_string(),
            },
            // (A cut says what cut it as its second range.)
            Kind::Trim => "ours cut short, kept".to_string(),
            Kind::Extent | Kind::Free | Kind::Alloc => String::new(),
        };
        // (Kinds with nothing more to say end at the range.)
        let detail = if detail.is_empty() { detail } else { format!(" {detail}") };
        format!("[{} f{} {:#x}+{:#x}{other}{detail}]", self.kind.name(), self.frame, self.at, self.len)
    }
}

/// What the index keeps of one title address builder events began at.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct Ever {
    /// The frames it was first and last seen in.
    pub first: u64,
    pub last: u64,
    /// The kinds seen there, a bit each by [`Kind::index`].
    pub kinds: u16,
    /// The longest length seen there.
    pub len: u64,
    /// Events seen there.
    pub times: u32,
}

impl Ever {
    /// The kinds seen, by name.
    pub(crate) fn kinds_said(&self) -> String {
        let names: Vec<&str> = Kind::ALL.into_iter().filter(|k| self.kinds >> k.index() & 1 != 0).map(Kind::name).collect();
        names.join("/")
    }
}

/// The history the trace answers from: the rings of the last events and
/// the index of every address builder events began at.
#[derive(Debug)]
pub(crate) struct History {
    calls: VecDeque<Event>,
    calls_most: usize,
    memory: VecDeque<Event>,
    memory_most: usize,
    ever: BTreeMap<u64, Ever>,
    ever_most: usize,
    /// Addresses not indexed for the index being full.
    pub unindexed: u64,
    /// The longest length indexed (how far below an address the index is
    /// looked at for a range that holds it).
    longest: u64,
    /// Events noted since the start.
    pub noted: u64,
}

impl History {
    /// An empty history keeping these many at most.
    pub(crate) fn new(calls_most: usize, memory_most: usize, ever_most: usize) -> History {
        History {
            calls: VecDeque::with_capacity(calls_most.min(1 << 12)),
            calls_most: calls_most.max(1),
            memory: VecDeque::new(),
            memory_most: memory_most.max(1),
            ever: BTreeMap::new(),
            ever_most,
            unindexed: 0,
            longest: 1,
            noted: 0,
        }
    }

    /// Notes `e`: into its ring (the oldest out past the most), and its
    /// addresses into the index (a builder event's).
    pub(crate) fn note(&mut self, e: Event) {
        self.noted += 1;
        let (ring, most) = if e.kind.memory() { (&mut self.memory, self.memory_most) } else { (&mut self.calls, self.calls_most) };
        if ring.len() >= most {
            ring.pop_front();
        }
        ring.push_back(e);
        if e.kind.memory() {
            return;
        }
        for (at, len) in [(e.at, e.len), (e.other, e.other_len)] {
            if at == 0 {
                continue;
            }
            // (Full: a new address is counted, one kept is still updated.)
            if self.ever.len() >= self.ever_most && !self.ever.contains_key(&at) {
                self.unindexed += 1;
                continue;
            }
            let seen = self.ever.entry(at).or_insert(Ever { first: e.frame, ..Ever::default() });
            seen.first = seen.first.min(e.frame);
            seen.last = seen.last.max(e.frame);
            seen.kinds |= 1 << e.kind.index();
            seen.len = seen.len.max(len);
            seen.times = seen.times.saturating_add(1);
            self.longest = self.longest.max(len);
        }
    }

    /// The events of both rings that touch `addr` ([`Event::touches`]), the
    /// oldest first, and how many of them there are (the list is the newest
    /// `most`).
    pub(crate) fn overlapping(&self, addr: u64, most: usize) -> (Vec<Event>, usize) {
        let mut all: Vec<Event> = self.calls.iter().chain(self.memory.iter()).filter(|e| e.touches(addr)).copied().collect();
        // (Two rings: put back in the order they were noted, by frame.)
        all.sort_by_key(|e| e.frame);
        let n = all.len();
        let cut = n.saturating_sub(most);
        (all.split_off(cut), n)
    }

    /// The events of both rings that meet the `span` bytes each side of
    /// `addr`, counted by kind ([`Kind::index`]).
    pub(crate) fn near_counts(&self, addr: u64, span: u64) -> [u64; Kind::ALL.len()] {
        let mut counts = [0u64; Kind::ALL.len()];
        for e in self.calls.iter().chain(self.memory.iter()).filter(|e| e.near(addr, span)) {
            counts[e.kind.index()] += 1;
        }
        counts
    }

    /// The addresses of the index whose longest length holds `addr`, the
    /// nearest below first, at most `most`.
    pub(crate) fn ever_over(&self, addr: u64, most: usize) -> Vec<(u64, Ever)> {
        let from = addr.saturating_sub(self.longest);
        self.ever.range(from..=addr).rev().filter(|&(&at, e)| holds(at, e.len, addr)).take(most).map(|(&at, &e)| (at, e)).collect()
    }

    /// The addresses of the index that begin within `span` bytes each side
    /// of `addr`.
    pub(crate) fn ever_near(&self, addr: u64, span: u64) -> usize {
        self.ever.range(addr.saturating_sub(span)..=addr.saturating_add(span)).count()
    }

    /// The frames the rings reach back to and up to (0, 0 when empty).
    pub(crate) fn frames(&self) -> (u64, u64) {
        let firsts = self.calls.front().into_iter().chain(self.memory.front()).map(|e| e.frame);
        let lasts = self.calls.back().into_iter().chain(self.memory.back()).map(|e| e.frame);
        (firsts.min().unwrap_or(0), lasts.max().unwrap_or(0))
    }

    /// Events in both rings now.
    pub(crate) fn held(&self) -> usize {
        self.calls.len() + self.memory.len()
    }

    /// Addresses in the index now.
    pub(crate) fn indexed(&self) -> usize {
        self.ever.len()
    }
}

// ---------------------------------------------------------------------------
// What has been said
// ---------------------------------------------------------------------------

/// Never-built addresses said at most.
pub(crate) const NEVER_MOST: usize = 64;
/// Inside-another addresses said at most.
pub(crate) const INSIDE_MOST: usize = 32;
/// Bottom levels of the title's compressed geometry said at most.
pub(crate) const COMPRESSED_SAID_MOST: usize = 16;

/// What was said so far: how many of each, and the addresses (each once).
#[derive(Debug, Default)]
pub(crate) struct Said {
    pub never: usize,
    pub inside: usize,
    pub compressed: usize,
    addrs: HashSet<u64>,
    compressed_at: HashSet<u64>,
    /// Never-built addresses said, with the frame each was first named in,
    /// waiting to be seen built later (at most [`NEVER_MOST`]).
    late: Vec<(u64, u64)>,
}

impl Said {
    /// Whether a record target `addr` of `cause` is still to be said: its
    /// cause one of the two traced, room left for it, and not said yet; if
    /// so it is counted as said from now on.
    pub(crate) fn take(&mut self, addr: u64, cause: Missing) -> bool {
        let room = match cause {
            Missing::Never => self.never < NEVER_MOST,
            Missing::Inside => self.inside < INSIDE_MOST,
            _ => false,
        };
        if !room || !self.addrs.insert(addr) {
            return false;
        }
        match cause {
            Missing::Never => self.never += 1,
            _ => self.inside += 1,
        }
        true
    }

    /// Whether a bottom level of compressed geometry at `dest` is still to
    /// be said (counted as said from now on).
    pub(crate) fn take_compressed(&mut self, dest: u64) -> bool {
        if self.compressed >= COMPRESSED_SAID_MOST || !self.compressed_at.insert(dest) {
            return false;
        }
        self.compressed += 1;
        true
    }

    /// Keeps a never-built `addr` named in `frame`, so a build of it after
    /// that is said (once). Bounded: only those said are kept.
    pub(crate) fn watch_late(&mut self, addr: u64, frame: u64) {
        if self.late.len() < NEVER_MOST {
            self.late.push((addr, frame));
        }
    }

    /// The first kept address that builder event `e` builds over, taken out
    /// of the kept (each is said once), with the frames since it was named.
    /// Nothing for an event that builds nothing.
    pub(crate) fn built_late(&mut self, e: &Event) -> Option<(u64, u64)> {
        if self.late.is_empty() || !matches!(e.kind, Kind::Build | Kind::Update | Kind::Unpack | Kind::Retry | Kind::Copy) {
            return None;
        }
        let i = self.late.iter().position(|&(addr, _)| holds(e.at, e.len, addr))?;
        let (addr, named) = self.late.swap_remove(i);
        Some((addr, e.frame.saturating_sub(named)))
    }

    /// Whether both kinds of record target have been said in full.
    pub(crate) fn records_done(&self) -> bool {
        self.never >= NEVER_MOST && self.inside >= INSIDE_MOST
    }
}

/// The trace's state: the history and what was said.
struct Trace {
    history: History,
    said: Said,
}

static TRACE: LazyLock<Mutex<Trace>> =
    LazyLock::new(|| Mutex::new(Trace { history: History::new(CALLS_MOST, MEMORY_MOST, EVER_MOST), said: Said::default() }));

/// Set once every record target the trace says has been said, or the
/// records have been looked at [`RECORD_LOOKS_MOST`] times: they are then
/// not looked at again.
static RECORDS_DONE: AtomicBool = AtomicBool::new(false);
/// Top levels whose records were looked at, so far.
static RECORD_LOOKS: AtomicU64 = AtomicU64::new(0);
/// Top levels whose records are looked at, at most: a run with fewer
/// targets than are said stops looking (a read of a card top level's
/// records is up to 2 MiB) after some minutes of the world.
pub(crate) const RECORD_LOOKS_MOST: u64 = 1 << 14;

/// The trace's state, locked. Taken inside the mirror's lock or alone, and
/// never holding it is another lock taken (so `crate::memory`'s locks are
/// asked with it let go).
fn trace() -> MutexGuard<'static, Trace> {
    TRACE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Notes an event of `kind` (see [`Kind`] for the fields), as of this
/// frame. Nothing when the trace is off.
#[inline]
pub(crate) fn note(kind: Kind, detail: u32, at: u64, len: u64, other: u64, other_len: u64) {
    if !on() {
        return;
    }
    let e = Event { frame: crate::frame::current(), kind, detail, at, len, other, other_len };
    let late = {
        let mut t = trace();
        t.history.note(e);
        t.said.built_late(&e)
    };
    // (Said with the lock let go.)
    if let Some((addr, frames)) = late {
        tracing::info!("rt missing trace: never built {addr:#x} later: {} ({frames} frames after first named)", e.said());
    }
}

/// The title's unpacking call as the interposer saw it, one description:
/// `dest` where the structure goes, `source` its packed bytes, `len` its
/// length when known (0 not), `detail` [`rehydrate_detail`]. Nothing when
/// the trace is off.
pub fn rehydrated(dest: u64, source: u64, len: u64, detail: u32) {
    note(Kind::Rehydrate, detail, dest, len, source, len);
}

/// Whether top levels' records are still worth looking at: the trace is on
/// and not everything it says of them is said.
pub(crate) fn wanted() -> bool {
    on() && !RECORDS_DONE.load(Relaxed)
}

// ---------------------------------------------------------------------------
// The records' targets
// ---------------------------------------------------------------------------

/// Ours near an address, as said.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Near {
    pub start: u64,
    pub title_len: u64,
    pub static_: bool,
    pub built_frame: u64,
    pub named_from: u64,
    pub named_frame: u64,
}

impl Near {
    fn of(start: u64, e: &Entry) -> Near {
        Near { start, title_len: e.title_len, static_: e.static_, built_frame: e.built_frame, named_from: e.named_from, named_frame: e.named_frame }
    }

    /// Its words in a line, with its distance from `addr`.
    fn said(&self, addr: u64) -> String {
        let distance = if self.start <= addr { format!("-{:#x}", addr - self.start) } else { format!("+{:#x}", self.start - addr) };
        format!(
            "{:#x} ({distance}, {:#x} bytes, {}, built f{}, named from f{}, last named f{})",
            self.start,
            self.title_len,
            if self.static_ { "static" } else { "dynamic" },
            self.built_frame,
            self.named_from,
            self.named_frame
        )
    }
}

/// One record target to be said: the address, why ours is missing, the
/// record that names it and where, and ours around it as of then.
#[derive(Clone, Debug)]
pub(crate) struct Target {
    pub addr: u64,
    pub cause: Missing,
    /// Its number among those of its cause said (1 the first).
    pub n: usize,
    pub record: InstanceRecord,
    /// The record's place among the top level's, and how many it has.
    pub index: u32,
    pub count: u32,
    /// The title address of the top level's records, and the frame.
    pub top: u64,
    pub frame: u64,
    /// Ours nearest below (for inside another: the one that holds it) and
    /// above.
    pub below: Option<Near>,
    pub above: Option<Near>,
    /// A static waiting for room whose extent holds it.
    pub waiting: Option<(u64, u64)>,
}

/// Ours nearest below `addr` and nearest above it.
pub(crate) fn neighbours(map: &StructureMap, addr: u64) -> (Option<Near>, Option<Near>) {
    let below = map.map.range(..addr).next_back().map(|(&at, e)| Near::of(at, e));
    let above = map.map.range(addr.saturating_add(1)..).next().map(|(&at, e)| Near::of(at, e));
    (below, above)
}

/// The record targets among `records` (the title's records' bytes from
/// title address `at`, whole records only) still to be said, as `map`
/// stands: each that can be hit and names a bottom level nothing of ours
/// begins at, of a cause traced ([`Said::take`]). Pure but for what is
/// said, which `said` keeps.
pub(crate) fn picked(map: &StructureMap, said: &mut Said, records: &[u8], at: u64, frame: u64) -> Vec<Target> {
    let count = records.len() / INSTANCE_BYTES;
    let mut targets = Vec::new();
    for i in 0..count {
        if said.records_done() {
            break;
        }
        // SAFETY: record i lies inside `records` (i < len / 64); read unaligned, as the title's bytes are.
        let record = unsafe { records.as_ptr().add(i * INSTANCE_BYTES).cast::<InstanceRecord>().read_unaligned() };
        // (Only those the veto's causes count: named, and can be hit.)
        if record.structure == 0 || record.id_mask >> 24 == 0 || map.get(record.structure).is_some() {
            continue;
        }
        let cause = map.missing(record.structure);
        if !said.take(record.structure, cause) {
            continue;
        }
        if cause == Missing::Never {
            said.watch_late(record.structure, frame);
        }
        let (below, above) = neighbours(map, record.structure);
        let n = if cause == Missing::Inside { said.inside } else { said.never };
        targets.push(Target {
            addr: record.structure,
            cause,
            n,
            record,
            index: i as u32,
            count: count as u32,
            top: at,
            frame,
            below,
            above,
            waiting: None,
        });
    }
    targets
}

/// [`picked`] of the mirror as it stands (its lock held by the caller), with
/// the statics waiting over each target; what is said is noted, and once
/// all is, the records are not looked at again.
pub(crate) fn targets(mirror: &Mirror, records: &[u8], at: u64, frame: u64) -> Vec<Target> {
    if !wanted() {
        return Vec::new();
    }
    // (Bounded: past the most looks the records are left alone.)
    let looks = RECORD_LOOKS.fetch_add(1, Relaxed);
    if looks >= RECORD_LOOKS_MOST {
        RECORDS_DONE.store(true, Relaxed);
        // (Said by the one look that crossed the line.)
        if looks == RECORD_LOOKS_MOST {
            tracing::info!("rt missing trace: records looked at {RECORD_LOOKS_MOST} times; no more record targets are looked for");
        }
        return Vec::new();
    }
    let mut t = trace();
    let mut found = picked(&mirror.map, &mut t.said, records, at, frame);
    if t.said.records_done() {
        RECORDS_DONE.store(true, Relaxed);
    }
    drop(t);
    for target in &mut found {
        target.waiting = mirror.retry.waiting_over(target.addr);
    }
    found
}

/// The record's fields as words of a line: id, mask, flags, contribution
/// and the matrix's translation (a real instance has a matrix that places
/// it; a record of zeros or of garbage shows here).
fn record_said(r: &InstanceRecord) -> String {
    let t = &r.transform;
    format!(
        "id {:#x} mask {:#x} flags {:#x} contribution {:#x} translation ({}, {}, {}) scale row lengths ({}, {}, {})",
        r.id_mask & 0xFF_FFFF,
        r.id_mask >> 24,
        r.contribution_flags >> 24,
        r.contribution_flags & 0xFF_FFFF,
        float(t[3]),
        float(t[7]),
        float(t[11]),
        float((t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt()),
        float((t[4] * t[4] + t[5] * t[5] + t[6] * t[6]).sqrt()),
        float((t[8] * t[8] + t[9] * t[9] + t[10] * t[10]).sqrt()),
    )
}

/// A float as a human reads it: fixed for the usual sizes, else with an
/// exponent (so a denormal or a huge one shows as what it is).
pub(crate) fn float(v: f32) -> String {
    if v == 0.0 || (v.is_finite() && (1e-3..1e7).contains(&v.abs())) { format!("{v:.3}") } else { format!("{v:e}") }
}

/// The history over `addr` and around it, as a line's words.
fn history_said(addr: u64) -> String {
    let t = trace();
    let h = &t.history;
    let (events, n) = h.overlapping(addr, LISTED_MOST);
    let ever = h.ever_over(addr, EVER_LISTED_MOST);
    let near = h.near_counts(addr, NEAR);
    let ever_near = h.ever_near(addr, NEAR);
    let (from, to) = h.frames();
    let (held, indexed, unindexed) = (h.held(), h.indexed(), h.unindexed);
    drop(t);
    let ever = if ever.is_empty() {
        "none".to_string()
    } else {
        let listed: Vec<String> = ever
            .iter()
            .map(|(at, e)| format!("{at:#x}+{:#x} ({}, {} times, f{}..f{})", e.len, e.kinds_said(), e.times, e.first, e.last))
            .collect();
        listed.join(", ")
    };
    let near: Vec<String> = Kind::ALL.into_iter().filter(|k| near[k.index()] != 0).map(|k| format!("{} {}", k.name(), near[k.index()])).collect();
    let near = if near.is_empty() { "none".to_string() } else { near.join(", ") };
    let listed: Vec<String> = events.iter().map(Event::said).collect();
    let listed = if listed.is_empty() { "none".to_string() } else { listed.join(" ") };
    format!(
        "ever began over it: {ever}; within 1 MiB: events {near}, addresses ever {ever_near}; events over it ({n}, the last {} listed): {listed}; (rings hold {held} events, f{from}..f{to}; index {indexed} addresses, {unindexed} not indexed)",
        events.len()
    )
}

/// Says each of `found` (no lock held by the caller): its record and ours
/// around it, what memory knows of the address, and its history. `from`
/// says where the records were read.
pub(crate) fn said(found: Vec<Target>, from: &str) {
    for target in found {
        let addr = target.addr;
        let place = format!(
            "named by record {} of {} at {:#x} in f{} (records {from}); record {}",
            target.index,
            target.count,
            target.top,
            target.frame,
            record_said(&target.record)
        );
        let waiting = target.waiting.map_or("none".to_string(), |(at, len)| format!("{at:#x}+{len:#x}"));
        let memory = memory_said(addr);
        match target.cause {
            Missing::Inside => {
                // (`picked` found it inside: the one below holds it.)
                let holder = target.below;
                let n = target.n;
                let within = holder.map_or("?".to_string(), |h| {
                    format!("ours for {} at offset {:#x}", h.said(addr), addr.saturating_sub(h.start))
                });
                tracing::info!("rt missing trace: inside another #{n} {addr:#x}: in {within}; {place}; waiting static over it {waiting}");
                tracing::info!("rt missing trace: inside another {addr:#x} memory: {memory}");
                tracing::info!("rt missing trace: inside another {addr:#x} history of it: {}", history_said(addr));
                if let Some(h) = holder {
                    tracing::info!("rt missing trace: inside another {addr:#x} history of {:#x}: {}", h.start, history_said(h.start));
                }
            }
            _ => {
                let n = target.n;
                let below = target.below.map_or("none".to_string(), |b| b.said(addr));
                let above = target.above.map_or("none".to_string(), |a| a.said(addr));
                tracing::info!(
                    "rt missing trace: never built #{n} {addr:#x}: {place}; ours below {below}; ours above {above}; waiting static over it {waiting}"
                );
                tracing::info!("rt missing trace: never built {addr:#x} memory: {memory}");
                tracing::info!("rt missing trace: never built {addr:#x} history: {}", history_said(addr));
            }
        }
    }
}

/// What memory knows of `addr` (no lock of the trace's held): the extent of
/// the builder's calls that holds it, whether a packed static's header
/// reads there, the upload memory and title buffers it lies in, whether its
/// page has a place on the card, and its first 16 bytes as the title's CPU
/// sees them.
#[cfg(windows)]
fn memory_said(addr: u64) -> String {
    let extent = crate::memory::structure_extent_holding(addr).map_or("none".to_string(), |(at, len)| format!("{at:#x}+{len:#x} (offset {:#x})", addr - at));
    let packed = crate::memory::packed_structure_len(addr).map_or("none".to_string(), |len| format!("{len:#x} bytes unpacked"));
    let upload = crate::upload::block(addr as usize).map_or("none".to_string(), |(at, len)| format!("{at:#x}+{len:#x}"));
    let buffers = crate::shadow::title_range_in_buffers(addr, 64);
    let card = crate::memory::card_pages(addr, 1, 1).first().is_some_and(Option::is_some);
    let mut bytes = [0u8; 16];
    let first = if crate::memory::read_title_memory(addr, &mut bytes) { dwords_said(&bytes) } else { "unreadable".to_string() };
    format!("builder extent {extent}; packed static header {packed}; upload block {upload}; title buffers {buffers:?}; card page {card}; first bytes {first}")
}

/// (Without Windows there is no title memory to ask.)
#[cfg(not(windows))]
fn memory_said(_addr: u64) -> String {
    "not known".to_string()
}

/// `bytes` as little-endian dwords in hex.
fn dwords_said(bytes: &[u8]) -> String {
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    words_said(&words)
}

/// Dwords in hex, as a line's words.
fn words_said(words: &[u32]) -> String {
    let words: Vec<String> = words.iter().map(|w| format!("{w:08x}")).collect();
    format!("[{}]", words.join(" "))
}

/// A geometry description's fourteen dwords in the order the title laid
/// them out (the 56 bytes [`GeometryDesc`] is a cast of), each qword low
/// half first.
pub(crate) fn description_words(g: &GeometryDesc) -> [u32; 14] {
    let split = |q: u64| [q as u32, (q >> 32) as u32];
    let [t0, t1] = split(g.transform);
    let [i0, i1] = split(g.indices);
    let [v0, v1] = split(g.vertices);
    let [s0, s1] = split(g.vertex_stride);
    [g.kind, g.flags, t0, t1, g.index_format, g.vertex_format, g.index_count, g.vertex_count, i0, i1, v0, v1, s0, s1]
}

// ---------------------------------------------------------------------------
// Compressed geometry
// ---------------------------------------------------------------------------

/// The geometry of `geometries` in the title's own formats the trace says:
/// the first with a cluster stream for indices or quantized positions.
pub(crate) fn compressed_at(geometries: &[GeometryDesc]) -> Option<usize> {
    use super::decode::{CLUSTER_FORMAT, QUANTIZED_FORMAT};
    geometries.iter().position(|g| g.kind == 0 && (g.index_format == CLUSTER_FORMAT || g.vertex_format == QUANTIZED_FORMAT))
}

/// A bottom level of the title's at `dest` (`title_len` bytes) with
/// compressed geometry (`geometries` as the title described them), about to
/// be planned: said for the first [`COMPRESSED_SAID_MOST`], each once.
/// Nothing when the trace is off.
pub(crate) fn compressed(dest: u64, title_len: u64, geometries: &[GeometryDesc]) {
    if !on() {
        return;
    }
    let Some(at) = compressed_at(geometries) else {
        return;
    };
    let n = {
        let mut t = trace();
        if !t.said.take_compressed(dest) {
            return;
        }
        t.said.compressed
    };
    let g = geometries[at];
    // The title's 56 bytes as it laid them out (the description is a cast
    // of them, with no padding), word by word in their order.
    let raw = description_words(&g);
    tracing::info!(
        "rt missing trace: compressed #{n} {dest:#x} ({title_len:#x} bytes): geometry {at} of {}: flags {:#x} transform {:#x} index format {} vertex format {} index count {} vertex count {} indices {:#x} vertices {:#x} stride {:#x} (step {}, flip {}); words {}",
        geometries.len(),
        g.flags,
        g.transform,
        g.index_format,
        g.vertex_format,
        g.index_count,
        g.vertex_count,
        g.indices,
        g.vertices,
        g.vertex_stride,
        g.vertex_stride & super::decode::STRIDE_BITS,
        g.vertex_stride & super::decode::STRIDE_FLIP != 0,
        words_said(&raw)
    );
    compressed_said(dest, &g);
}

/// Geometry `g` of the bottom level at `dest` decoded on the CPU, from
/// title memory as the title's CPU sees it: the stream's header and its
/// first triangle (or the first plain indices), the quantized positions'
/// header and the first triangle's positions.
#[cfg(windows)]
fn compressed_said(dest: u64, g: &GeometryDesc) {
    use super::decode::{CLUSTER_FORMAT, QUANTIZED_FORMAT, QUANTIZED_HEADER, Quantized, STRIDE_BITS, STRIDE_FLIP, cluster_triangle, dequantized, stream_header};
    let read = crate::memory::read_title_memory;
    // The value of `len` bytes (2 or 4) at title address `at`.
    let value = |at: u64, len: usize| {
        let mut b = [0u8; 4];
        read(at, &mut b[..len.min(4)]).then(|| u32::from_le_bytes(b))
    };
    // The first triangle's vertex indices, as the pass would write them.
    let first: Option<[u32; 3]> = if g.index_format == CLUSTER_FORMAT {
        match stream_header(g.indices, g.index_count, read) {
            Ok(stream) => {
                let flip = g.vertex_stride & STRIDE_FLIP != 0;
                let one = cluster_triangle(&stream, 0, flip, g.vertex_count, |off, len| value(g.indices.wrapping_add(off), len));
                tracing::info!(
                    "rt missing trace: compressed {dest:#x} stream at {:#x}: groups {} triangles {} entries {} ({:#x} bytes); triangle 0 {one:?}",
                    g.indices,
                    stream.groups,
                    stream.triangles,
                    stream.entries,
                    stream.bytes()
                );
                one.and_then(|d| d.indices.ok())
            }
            Err(why) => {
                tracing::info!("rt missing trace: compressed {dest:#x} stream at {:#x} refused as {}", g.indices, why.name());
                None
            }
        }
    } else if g.index_format == 0 {
        // No indices (quantized positions drawn as they lie): the vertices
        // are the triangles, so triangle 0 is vertices 0, 1 and 2.
        tracing::info!("rt missing trace: compressed {dest:#x} no indices: triangle 0 is vertices 0, 1, 2");
        Some([0, 1, 2])
    } else {
        // Plain indices, 16 or 32 bits.
        let bytes = if g.index_format == 42 { 4 } else { 2 };
        let one: Option<Vec<u32>> = (0..3u64).map(|n| value(g.indices.wrapping_add(n * bytes), bytes as usize)).collect();
        tracing::info!("rt missing trace: compressed {dest:#x} plain indices at {:#x}: triangle 0 {one:?}", g.indices);
        one.map(|v| [v[0], v[1], v[2]])
    };
    if g.vertex_format != QUANTIZED_FORMAT {
        return;
    }
    // The positions' header, 32 bytes before vertex 0.
    let mut head = [0u8; QUANTIZED_HEADER as usize];
    if !read(g.vertices.wrapping_sub(QUANTIZED_HEADER), &mut head) {
        tracing::info!("rt missing trace: compressed {dest:#x} positions' header at {:#x} unreadable", g.vertices.wrapping_sub(QUANTIZED_HEADER));
        return;
    }
    let q = Quantized::of(&head);
    let stride = g.vertex_stride & STRIDE_BITS;
    // The first triangle's three positions (or vertices 0, 1 and 2).
    let vertices = first.unwrap_or([0, 1, 2]);
    let positions: Vec<String> = vertices
        .iter()
        .map(|&v| {
            let at = g.vertices.wrapping_add(u64::from(v) * stride);
            match (value(at, 4), value(at.wrapping_add(4), 4)) {
                (Some(d0), Some(d1)) => {
                    let p = dequantized(&q, d0, d1);
                    format!("{v}: ({}, {}, {})", float(p[0]), float(p[1]), float(p[2]))
                }
                _ => format!("{v}: unreadable"),
            }
        })
        .collect();
    tracing::info!(
        "rt missing trace: compressed {dest:#x} positions: base ({}, {}, {}) order {} scale ({}, {}, {}); {}",
        float(q.base[0]),
        float(q.base[1]),
        float(q.base[2]),
        q.order,
        float(q.scale[0]),
        float(q.scale[1]),
        float(q.scale[2]),
        positions.join("; ")
    );
}

/// (Without Windows there is no title memory to read.)
#[cfg(not(windows))]
fn compressed_said(_dest: u64, _g: &GeometryDesc) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(frame: u64, kind: Kind, at: u64, len: u64) -> Event {
        Event { frame, kind, detail: 0, at, len, other: 0, other_len: 0 }
    }

    #[test]
    fn the_ring_keeps_the_newest_and_memory_apart() {
        let mut h = History::new(4, 2, 16);
        for f in 0..6 {
            h.note(event(f, Kind::Build, 0x1000 * (f + 1), 0x100));
        }
        // (Four kept, the oldest two gone; both still indexed.)
        assert_eq!(h.held(), 4);
        assert_eq!(h.frames(), (2, 5));
        assert_eq!(h.indexed(), 6);
        assert_eq!(h.noted, 6);
        // Memory's events have their own ring: they push no builder event
        // out, and are not indexed.
        for f in 6..10 {
            h.note(event(f, Kind::Free, 0x9000_0000, 0x1000));
        }
        assert_eq!(h.held(), 6);
        assert_eq!(h.indexed(), 6);
        assert_eq!(h.overlapping(0x3000, 8).1, 1, "the builder's ring still holds frame 2");
        assert_eq!(h.overlapping(0x9000_0800, 8).1, 2, "memory's ring keeps its last two");
    }

    #[test]
    fn overlaps_are_found_by_either_range() {
        let mut h = History::new(64, 8, 64);
        h.note(event(1, Kind::Build, 0x10_0000, 0x1000));
        // A copy from the build's memory to another place.
        h.note(Event { frame: 2, kind: Kind::Copy, detail: copy_detail(1, COPY_ALIASED), at: 0x20_0000, len: 0x800, other: 0x10_0000, other_len: 0 });
        h.note(event(3, Kind::Extent, 0x10_0800, 0x10));
        h.note(event(4, Kind::Free, 0x0F_0000, 0x2_0000));
        // The build's start: the build, the copy's source, the free.
        let (over, n) = h.overlapping(0x10_0000, 8);
        assert_eq!(n, 3);
        assert_eq!(over.iter().map(|e| e.frame).collect::<Vec<_>>(), [1, 2, 4]);
        // Inside the build: the build, the extent, the free; not the copy's
        // source, a length of 0 being one byte.
        let (over, _) = h.overlapping(0x10_0805, 8);
        assert_eq!(over.iter().map(|e| e.kind).collect::<Vec<_>>(), [Kind::Build, Kind::Extent, Kind::Free]);
        // The end is not inside.
        assert!(h.overlapping(0x10_1000, 8).0.iter().all(|e| e.kind == Kind::Free));
        // Listed at most: the newest.
        let (over, n) = h.overlapping(0x10_0000, 1);
        assert_eq!((over.len(), n, over[0].frame), (1, 3, 4));
        // Near: everything within a MiB, by kind.
        let near = h.near_counts(0x18_0000, NEAR);
        assert_eq!(near[Kind::Build.index()], 1);
        assert_eq!(near[Kind::Copy.index()], 1);
        assert_eq!(near[Kind::Extent.index()], 1);
        assert_eq!(near[Kind::Free.index()], 1);
        assert_eq!(h.near_counts(0x100_0000, NEAR).iter().sum::<u64>(), 0);
    }

    #[test]
    fn the_index_answers_ever_and_stops_growing_when_full() {
        let mut h = History::new(2, 2, 3);
        h.note(event(1, Kind::Unpack, 0x4000, 0x400));
        h.note(event(9, Kind::Build, 0x4000, 0x800));
        h.note(event(5, Kind::Top, 0x8000, 0x100));
        // Pushed out of the ring, still indexed.
        h.note(event(10, Kind::Gone, 0xC000, 0x100));
        h.note(event(11, Kind::Gone, 0xC000, 0x100));
        assert!(h.overlapping(0x4100, 8).0.is_empty());
        let ever = h.ever_over(0x4100, 8);
        assert_eq!(ever.len(), 1);
        let (at, e) = ever[0];
        assert_eq!((at, e.first, e.last, e.len, e.times), (0x4000, 1, 9, 0x800, 2));
        assert_eq!(e.kinds_said(), "build/unpack");
        // Past its longest length nothing holds it.
        assert!(h.ever_over(0x4800, 8).is_empty());
        // Full at three: a fourth address is counted, a kept one updated.
        h.note(event(12, Kind::Build, 0xF000, 0x10));
        assert_eq!((h.indexed(), h.unindexed), (3, 1));
        h.note(event(13, Kind::Retry, 0x8000, 0x100));
        assert_eq!(h.ever_over(0x8000, 8)[0].1.last, 13);
        // Starts within a span.
        assert_eq!(h.ever_near(0x8000, 0x4000), 3);
    }

    #[test]
    fn each_target_is_said_once_and_only_so_many() {
        let mut said = Said::default();
        assert!(said.take(0x1000, Missing::Never));
        assert!(!said.take(0x1000, Missing::Never), "once an address");
        assert!(!said.take(0x2000, Missing::NotYet { retried: false }), "only the two causes traced");
        assert!(!said.take(0x2000, Missing::Refused(Refused::Stride)));
        for n in 1..NEVER_MOST as u64 {
            assert!(said.take(0x10_0000 + n * 0x100, Missing::Never));
        }
        assert!(!said.take(0x99_0000, Missing::Never), "never built in full");
        assert!(said.take(0x99_0000, Missing::Inside), "inside has room of its own");
        assert!(!said.records_done());
        for n in 1..INSIDE_MOST as u64 {
            assert!(said.take(0xA0_0000 + n * 0x100, Missing::Inside));
        }
        assert!(said.records_done());
        for n in 0..COMPRESSED_SAID_MOST as u64 {
            assert!(said.take_compressed(n + 1));
        }
        assert!(!said.take_compressed(0x77));
        assert!(!said.take_compressed(1), "once an address");
    }

    #[test]
    fn a_never_built_address_built_later_is_found_once() {
        let mut said = Said::default();
        said.watch_late(0x5000, 10);
        let event = |frame: u64, kind: Kind, at: u64, len: u64| Event { frame, kind, detail: 0, at, len, other: 0, other_len: 0 };
        // Not a build, or not over it: nothing, and it stays kept.
        assert_eq!(said.built_late(&event(11, Kind::Extent, 0x5000, 0x100)), None);
        assert_eq!(said.built_late(&event(11, Kind::Build, 0x9000, 0x100)), None);
        // Built over it, 5 frames on: found, then not again.
        assert_eq!(said.built_late(&event(15, Kind::Build, 0x4F00, 0x400)), Some((0x5000, 5)));
        assert_eq!(said.built_late(&event(16, Kind::Build, 0x4F00, 0x400)), None);
    }

    #[test]
    fn the_targets_picked_are_the_missing_that_can_be_hit() {
        use super::super::{Alloc, Signature};
        let mut map = StructureMap::default();
        let alloc = Alloc { pool: 0, offset: 0, size: 256, va: 0xAB00 };
        let entry = Entry::new(0x1000, alloc, Signature::default(), 0, 3, true);
        assert!(map.insert(0x10_0000, entry).is_ok());
        let record = |structure: u64, mask: u32| InstanceRecord { transform: [0.0; 12], id_mask: mask << 24 | 7, contribution_flags: 0, structure };
        let records = [
            record(0x10_0000, 1),  // ours: not missing
            record(0x10_0800, 1),  // inside ours
            record(0x30_0000, 1),  // never built
            record(0x30_0000, 1),  // the same again: once
            record(0x40_0000, 0),  // a mask of 0: never hit
            record(0, 1),          // names nothing
        ];
        // SAFETY: the records as their 64 bytes each.
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(records.as_ptr().cast::<u8>(), size_of_val(&records)) };
        let mut said = Said::default();
        let found = picked(&map, &mut said, bytes, 0xD000, 7);
        assert_eq!(found.iter().map(|t| (t.addr, t.cause, t.index)).collect::<Vec<_>>(), [(0x10_0800, Missing::Inside, 1), (0x30_0000, Missing::Never, 2)]);
        // The one inside has ours below it as its holder, nothing above.
        assert_eq!(found[0].below.map(|n| (n.start, n.title_len, n.static_)), Some((0x10_0000, 0x1000, true)));
        assert!(found[0].above.is_none());
        assert_eq!((found[1].count, found[1].top, found[1].frame), (6, 0xD000, 7));
        // Said once: a second look finds nothing new.
        assert!(picked(&map, &mut said, bytes, 0xD000, 8).is_empty());
    }

    #[test]
    fn the_compressed_geometry_is_found_in_its_bottom_level() {
        let g = GeometryDesc {
            kind: 0,
            flags: 1,
            transform: 0,
            index_format: 57,
            vertex_format: 6,
            index_count: 3,
            vertex_count: 3,
            indices: 0x2_0000_0000,
            vertices: 0x2_0010_0000,
            vertex_stride: 12,
        };
        let stream = GeometryDesc { index_format: 53, ..g };
        let quantized = GeometryDesc { vertex_format: 16, vertex_stride: 0x8008, ..g };
        let boxes = GeometryDesc { kind: 1, index_format: 53, ..g };
        assert_eq!(compressed_at(&[g, stream]), Some(1));
        assert_eq!(compressed_at(&[g, quantized, stream]), Some(1));
        assert_eq!(compressed_at(&[g, boxes]), None);
        assert_eq!(compressed_at(&[g]), None);
        // The words are the title's bytes, in order (the cast's layout).
        // SAFETY: a description is 56 bytes of plain integers, no padding.
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts((&raw const quantized).cast::<u8>(), size_of::<GeometryDesc>()) };
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert_eq!(description_words(&quantized).to_vec(), words);
        assert_eq!(description_words(&quantized)[12], 0x8008);
    }

    #[test]
    fn events_and_floats_read_as_said() {
        let e = Event { frame: 4, kind: Kind::Build, detail: ours_detail(Some(Refused::Stride)), at: 0x100, len: 0x40, other: 0, other_len: 0 };
        assert_eq!(e.said(), "[build f4 0x100+0x40 ours refused (stride)]");
        let e = Event { frame: 5, kind: Kind::Copy, detail: copy_detail(1, COPY_FROM_NONE), at: 0x200, len: 0, other: 0x100, other_len: 0 };
        assert_eq!(e.said(), "[copy f5 0x200+0x0 from 0x100+0x0 mode 1 nothing of ours to move]");
        let e = Event { frame: 6, kind: Kind::Rehydrate, detail: rehydrate_detail(1, true), at: 0x300, len: 0, other: 0x300, other_len: 0 };
        assert_eq!(e.said(), "[rehydrate f6 0x300+0x0 from 0x300+0x0 level 1 ok]");
        // A cut: ours at the trace's 0xd6ca7cc00 kept as 0xc200 bytes, the next copy what cut it.
        let e = Event { frame: 10828, kind: Kind::Trim, detail: 0, at: 0xd_6ca7_cc00, len: 0xc200, other: 0xd_6ca8_8e00, other_len: 0x7040 };
        assert_eq!(e.said(), "[trim f10828 0xd6ca7cc00+0xc200 from 0xd6ca88e00+0x7040 ours cut short, kept]");
        // (Its own bit among the kinds, after every older one.)
        assert_eq!(Kind::ALL[Kind::Trim.index()], Kind::Trim);
        assert!(Kind::ALL.iter().enumerate().all(|(n, k)| k.index() == n));
        assert_eq!(float(1.5), "1.500");
        assert_eq!(float(0.0), "0.000");
        assert_eq!(float(1e-20), "1e-20");
        assert_eq!(float(f32::NAN), "NaN");
        assert_eq!(dwords_said(&[1, 0, 0, 0, 0xFF, 0, 0, 0x80]), "[00000001 800000ff]");
    }

    #[test]
    fn the_switch_is_off_by_default() {
        // (Tests do not set it: nothing is noted, no record looked at.)
        if std::env::var_os(SWITCH).is_none() {
            assert!(!on());
            assert!(!wanted());
        }
    }
}
