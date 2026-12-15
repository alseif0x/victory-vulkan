//! The stage times: milliseconds a frame by stage, in the top left corner of
//! the picture, while the stages are reworked and the numbers are to be
//! watched in play (`VICTORY_STAGE_TIMES`: unset or `0` off, `1` compact,
//! `2` full; the F1 menu's STAGE TIMES (MS) changes it live).
//!
//! Every number is one the layer already counts for its log lines, read here
//! without taking it:
//!
//! - the frame: the time between two presents, measured here (with frame
//!   generation those are the rendered frames; the frames shown are said
//!   from Streamline's count, as the stats panel says them);
//! - the submitting thread: the parts of its preparing the frame line adds up
//!   (`SPLIT`, `AFTER_SEND`, in every build), by the frame line's names, and
//!   how long it stood waiting for the card (`CARD_CLOCK_US[2]`);
//! - the card: how long it had nothing of ours queued (`CARD_CLOCK_US[0]`),
//!   and its time by kind of list from the card meter (`crate::cardmeter`,
//!   read a second after the frames, so its rows are of a second ago);
//! - the threads that translate lists (`VICTORY_THIN`): all of them from the
//!   counts of their line, and the busiest one from counts by thread made
//!   only while this is shown (`crate::list::thin::thread_us`);
//! - ray tracing: how it runs (emulated, or the card's ray tracing cores and
//!   in which mode), and while the builder's calls are stamped on the card
//!   (`crate::host::call_stamps`: with the cores on, or `VICTORY_BVH_STATS=1`)
//!   the card's time of the walks, of the title's builds and of ours;
//! - draws and dispatches run on the host.
//!
//! Each row is the average a frame over about half a second ([`EVERY`]), with
//! the longest single frame of that half second beside it where the counter
//! grows with the frame it belongs to; where it does not (the card's counts,
//! which come in a second or eight frames late and in bunches) there is a
//! dash.
//!
//! Threads and cost: [`Readout::frame`] and [`Readout::draw`] run on the
//! thread that presents, under the presenter's lock, after the frame's
//! present returned and outside every submission, so none of it lands in the
//! submitting thread's numbers. Off, each is one load of [`level`] and the
//! counters added for it (by thread, the card's time of the stamped calls)
//! are one load of the same flag where they are counted. On, a present reads
//! some fifty atomics into a fixed-size [`Raw`] and adds the difference to a
//! [`Window`]: no allocation and no lock. Twice a second the rows are made
//! (a few strings) and painted into an upload buffer, as the stats panel's
//! are; every frame copies the box out of a buffer in the card's memory onto
//! the back buffer. What this itself takes is the last row of the full view.
//!
//! Where it is drawn: as the F1 menu and the stats panel are, onto the swap
//! chain's buffer after the title's planes are composed, so DLSS, frame
//! generation and HDR output treat it as they treat the menu (the text is in
//! no frame generation input, and is put at paper white on an HDR10 chain).
//! At the left edge, under the stats panel when that is shown, else under
//! the frame-rate line, a dot as many pixels as the panel's (`panel::scale`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::panel::{Buffers, Shape};
use super::{Host, HostList};

/// How often the rows change: the window each average is taken over.
const EVERY: Duration = Duration::from_millis(500);

/// Characters a line: a label, then the average and the longest frame's.
const LABEL: usize = 26;
const NUMBER: usize = 7;
const COLUMNS: usize = LABEL + 2 * NUMBER;
/// Lines the box is made for; the full view's lines at most. Fewer are copied
/// down to the last one ([`super::panel::lines_high`]), so a view that grows
/// or shrinks makes no new buffers.
const LINES_MOST: usize = 28;

/// The box: text alone, as wide as a line.
const BOX: Shape = Shape::text(COLUMNS as u32, LINES_MOST as u32);

/// Shown: none, the compact rows, every row.
pub(super) const OFF: u8 = 0;
pub(super) const COMPACT: u8 = 1;
pub(super) const FULL: u8 = 2;

/// The level a value of `VICTORY_STAGE_TIMES` asks for: `1` or `compact`
/// compact, `2` or `full` full, anything else (unset, `0`, garbage) off.
pub(super) fn parse(value: &str) -> u8 {
    match value.trim() {
        "1" => COMPACT,
        "2" => FULL,
        v if v.eq_ignore_ascii_case("compact") => COMPACT,
        v if v.eq_ignore_ascii_case("full") => FULL,
        _ => OFF,
    }
}

/// What is shown now: read from `VICTORY_STAGE_TIMES` once, changed by the
/// F1 menu ([`set`]). The one flag the off path looks at.
fn level() -> &'static AtomicU8 {
    static LEVEL: OnceLock<AtomicU8> = OnceLock::new();
    LEVEL.get_or_init(|| {
        AtomicU8::new(parse(
            &std::env::var("VICTORY_STAGE_TIMES").unwrap_or_default(),
        ))
    })
}

/// Whether the stage times are shown: the counters kept only for them
/// (`crate::list::thin`, `super::call_stamps`) are counted while this holds.
/// Any thread.
pub(crate) fn on() -> bool {
    level().load(Ordering::Relaxed) != OFF
}

/// The F1 menu changed the switch to `value` (on the menu's thread): shown
/// so from the next present on.
pub(super) fn set(value: &str) {
    level().store(parse(value), Ordering::Relaxed);
}

/// Frame-rate lines so far, while this is shown: each one puts the counters
/// it prints back to 0, and a present that sees this changed since the last
/// knows its counters count from 0 ([`Raw::since`]).
static LINES: AtomicU64 = AtomicU64::new(0);

/// The frame-rate line is about to put its counters back to 0 (`Meter::frame`,
/// on the thread that presents, right after [`Readout::frame`] read them).
pub(crate) fn line_passed() {
    if on() {
        LINES.fetch_add(1, Ordering::Relaxed);
    }
}

// Re-exports for `crate::vk_hud` (keeps `host.rs` module declarations untouched).
#[cfg(feature = "vulkan")]
pub(crate) use super::font::colours_vk;
#[cfg(feature = "vulkan")]
pub(crate) use super::menu::{Menu, publish_vk_hud_metrics, set_vk_hud_last_record_us};
#[cfg(feature = "vulkan")]
pub(crate) use super::panel::{Advisor, HudPaint, Notice, Panel, process_memory};

/// The submitting thread's parts as the frame line names them: its place in
/// `super::SPLIT`, and the label. The parts add up to what that line says the
/// thread spent "in its submissions"; [`AFTER`] is the line's "after the
/// sending", the last of [`Raw::parts`].
const PARTS: [(usize, &str); 11] = [
    (11, "WAITING FOR SUBMIT LOCK"),
    (12, "PLANNING CARD STEPS"),
    (13, "WAITING FOR FLIGHTS"),
    (14, "HEAP RECORDS AND SWEEP"),
    (0, "ASKING THE WRITE WATCH"),
    (1, "BYTES UNDER FLIGHTS"),
    (2, "THE LISTS STEPS"),
    (3, "SNAPSHOTS"),
    (4, "COPIES IN CARD MEMORY"),
    (5, "SENDING THE LISTS"),
    (15, "WAITING FOR HEAP RECORDS"),
];
const AFTER: &str = "AFTER THE SENDING";
/// [`PARTS`] and [`AFTER`].
const SUBMIT_PARTS: usize = PARTS.len() + 1;
/// The parts the full view names, the largest first.
const PARTS_SHOWN: usize = 6;
/// Translating threads counted apart.
const THREADS: usize = crate::list::thin::THREADS_MOST;

/// The counters at one present, as they stand. Those marked "emptied" go back
/// to 0 at each frame-rate line; the others only grow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Raw {
    /// Emptied. Nanoseconds of the submitting thread's parts ([`PARTS`], then
    /// [`AFTER`]).
    parts: [u64; SUBMIT_PARTS],
    /// Emptied. Microseconds the card had nothing of ours queued, and that the
    /// submitting thread stood waiting for the card.
    card_idle: u64,
    stood: u64,
    /// Emptied. Card meter microseconds: the title's lists and our present
    /// copies, our sync lists, our compare lists.
    meter: [u64; 3],
    /// Emptied. Microseconds the list translating threads translated, all.
    translated: u64,
    /// Growing. The same by translating thread, counted while shown.
    by_thread: [u64; THREADS],
    /// Growing. Card microseconds of the walks, the title's builds and ours,
    /// counted while shown.
    rays: [u64; 3],
    /// Growing. Draws and dispatches run on the host.
    draws: u64,
    dispatches: u64,
}

impl Raw {
    /// The counters now: atomic loads, nothing taken.
    fn now() -> Raw {
        let get = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let mut parts = [0; SUBMIT_PARTS];
        for (part, &(at, _)) in parts.iter_mut().zip(PARTS.iter()) {
            *part = super::SPLIT.get(at).map_or(0, get);
        }
        parts[SUBMIT_PARTS - 1] = get(&super::AFTER_SEND);
        let (_, by_thread) = crate::list::thin::thread_us();
        Raw {
            parts,
            card_idle: get(&super::CARD_CLOCK_US[0]),
            stood: get(&super::CARD_CLOCK_US[2]),
            meter: crate::cardmeter::microseconds(),
            translated: crate::list::thin::translated_us(),
            by_thread,
            rays: super::call_stamps::shown_us(),
            draws: crate::draw::drawn(),
            dispatches: crate::draw::dispatched(),
        }
    }

    /// What came between `was` and these, a present apart; `line`: a
    /// frame-rate line emptied its counters in between (right after `was`
    /// was read), so those count from 0. An emptied counter below its last
    /// value without a line seen is taken as counting from 0 too (as the
    /// stats panel takes its counters); a growing one never goes back.
    fn since(&self, was: &Raw, line: bool) -> Raw {
        let emptied = |is: u64, was: u64| if line || is < was { is } else { is - was };
        let grown = |is: u64, was: u64| is.saturating_sub(was);
        Raw {
            parts: std::array::from_fn(|i| emptied(self.parts[i], was.parts[i])),
            card_idle: emptied(self.card_idle, was.card_idle),
            stood: emptied(self.stood, was.stood),
            meter: std::array::from_fn(|i| emptied(self.meter[i], was.meter[i])),
            translated: emptied(self.translated, was.translated),
            by_thread: std::array::from_fn(|i| grown(self.by_thread[i], was.by_thread[i])),
            rays: std::array::from_fn(|i| grown(self.rays[i], was.rays[i])),
            draws: grown(self.draws, was.draws),
            dispatches: grown(self.dispatches, was.dispatches),
        }
    }

    /// Adds `d` to these, never past the counters' range.
    fn add(&mut self, d: &Raw) {
        let add = |sum: &mut u64, n: u64| *sum = sum.saturating_add(n);
        self.parts
            .iter_mut()
            .zip(d.parts)
            .for_each(|(s, n)| add(s, n));
        add(&mut self.card_idle, d.card_idle);
        add(&mut self.stood, d.stood);
        self.meter
            .iter_mut()
            .zip(d.meter)
            .for_each(|(s, n)| add(s, n));
        add(&mut self.translated, d.translated);
        self.by_thread
            .iter_mut()
            .zip(d.by_thread)
            .for_each(|(s, n)| add(s, n));
        self.rays
            .iter_mut()
            .zip(d.rays)
            .for_each(|(s, n)| add(s, n));
        add(&mut self.draws, d.draws);
        add(&mut self.dispatches, d.dispatches);
    }

    /// Nanoseconds of the submitting thread's work: its parts together. The
    /// time it stood waiting for the card is among them (it is spent inside
    /// the part that waits for the flights), so it is not added on top.
    fn submit_ns(&self) -> u64 {
        self.parts
            .iter()
            .fold(0u64, |sum, &n| sum.saturating_add(n))
    }

    /// Nanoseconds of the submitting thread's own work: [`Raw::submit_ns`]
    /// less the stand for the card (microseconds), never below 0.
    fn work_ns(&self) -> u64 {
        self.submit_ns()
            .saturating_sub(self.stood.saturating_mul(1_000))
    }
}

/// An average a frame and the longest single frame's, in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Stat {
    avg: f64,
    worst: f64,
}

/// The frames of one half second: what came in them added up, and of the
/// kinds that grow with their own frame the longest frame's share.
#[derive(Clone, Copy, Debug, Default)]
struct Window {
    frames: u32,
    /// Milliseconds between presents, added up, and the longest.
    ms: f64,
    worst_ms: f64,
    sum: Raw,
    /// The longest frame's: the submitting thread's work and each part
    /// (nanoseconds), its stand for the card and the lists translated
    /// (microseconds).
    worst_submit: u64,
    worst_parts: [u64; SUBMIT_PARTS],
    worst_stood: u64,
    /// The longest frame's own work of the submitting thread (nanoseconds).
    worst_work: u64,
    worst_translated: u64,
}

impl Window {
    /// A frame of `ms` (since the last present) in which `d` came. A time
    /// that is not a time (negative, not finite) leaves the frame out.
    fn add(&mut self, ms: f64, d: &Raw) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        self.frames = self.frames.saturating_add(1);
        self.ms += ms;
        self.worst_ms = self.worst_ms.max(ms);
        self.sum.add(d);
        self.worst_submit = self.worst_submit.max(d.submit_ns());
        self.worst_parts
            .iter_mut()
            .zip(d.parts)
            .for_each(|(w, n)| *w = (*w).max(n));
        self.worst_stood = self.worst_stood.max(d.stood);
        self.worst_work = self.worst_work.max(d.work_ns());
        self.worst_translated = self.worst_translated.max(d.translated);
    }

    /// The averages a frame; none for a window with no frame.
    fn averages(&self) -> Option<Averages> {
        if self.frames == 0 {
            return None;
        }
        let frames = f64::from(self.frames);
        let ns = |n: u64| n as f64 / 1e6;
        let us = |n: u64| n as f64 / 1e3;
        let stat = |sum: f64, worst: f64| Stat {
            avg: sum / frames,
            worst,
        };
        let ms = self.ms / frames;
        let idle = us(self.sum.card_idle) / frames;
        Some(Averages {
            frames: self.frames,
            frame: Stat {
                avg: ms,
                worst: self.worst_ms,
            },
            submit: stat(ns(self.sum.submit_ns()), ns(self.worst_submit)),
            parts: std::array::from_fn(|i| stat(ns(self.sum.parts[i]), ns(self.worst_parts[i]))),
            stood: stat(us(self.sum.stood), us(self.worst_stood)),
            work: stat(ns(self.sum.work_ns()), ns(self.worst_work)),
            card_busy: (ms - idle).clamp(0.0, ms.max(0.0)),
            meter: self.sum.meter.map(|n| us(n) / frames),
            translated: stat(us(self.sum.translated), us(self.worst_translated)),
            busiest: self
                .sum
                .by_thread
                .iter()
                .map(|&n| us(n) / frames)
                .fold(0.0, f64::max),
            rays: self.sum.rays.map(|n| us(n) / frames),
            draws: self.sum.draws as f64 / frames,
            dispatches: self.sum.dispatches as f64 / frames,
        })
    }
}

/// A half second's averages a frame, in milliseconds (draws and dispatches:
/// a count).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Averages {
    frames: u32,
    frame: Stat,
    submit: Stat,
    parts: [Stat; SUBMIT_PARTS],
    /// The stand for the card: part of `submit`, not beside it.
    stood: Stat,
    /// `submit` less `stood`: the submitting thread's own work.
    work: Stat,
    /// The frame less the card's time with nothing of ours queued.
    card_busy: f64,
    meter: [f64; 3],
    translated: Stat,
    /// The busiest translating thread's average.
    busiest: f64,
    rays: [f64; 3],
    draws: f64,
    dispatches: f64,
}

/// What the rows say beside the numbers, read when they are made.
#[derive(Clone, Debug, Default, PartialEq)]
struct Facts {
    /// Frame generation's line (`panel::generated`), none while it is off.
    framegen: Option<String>,
    /// Translating threads running (0: `VICTORY_THIN` is off).
    list_threads: usize,
    /// The card meter runs (`VICTORY_CARD_METER` is not 0).
    card_meter: bool,
    /// How ray tracing runs ([`rays_said`]), none while it is off.
    rays: Option<&'static str>,
    /// The ray tracing calls are stamped on the card, so their rows have numbers.
    stamped: bool,
    /// What this took a frame, in microseconds.
    cost_us: f64,
}

impl Facts {
    /// As they are now, `fps` the frames rendered a second (for frame
    /// generation's line).
    fn now(fps: f64) -> Facts {
        let framegen = match crate::streamline::framegen_reading() {
            crate::streamline::FramegenReading::Off => None,
            reading => Some(super::panel::generated(fps, reading)),
        };
        let rays = rays_said(
            crate::pipeline::builder_asked(),
            (crate::rt::on() && crate::rt::working()).then(crate::rt::mode),
        );
        Facts {
            framegen,
            list_threads: crate::list::thin::thread_us().0,
            card_meter: crate::cardmeter::on(),
            rays,
            stamped: super::call_stamps::on(),
            cost_us: 0.0,
        }
    }
}

/// How the walks run: none without the title's ray tracing (`asked`: the
/// builder switches, `pipeline::builder_asked`), the card's cores in `hw`'s
/// mode while those structures are on and ready, else emulated (the title's
/// own walks, translated).
fn rays_said(asked: bool, hw: Option<crate::rt::Mode>) -> Option<&'static str> {
    use crate::rt::Mode;
    if !asked {
        return None;
    }
    Some(match hw {
        Some(Mode::On) => "RTX CORES",
        Some(Mode::Bound) => "RTX CORES (BOUND ONLY)",
        Some(Mode::Check) => "RTX CORES (CHECK)",
        Some(Mode::CheckGuided) => "RTX CORES (CHECK GUIDED)",
        Some(Mode::Native) => "RTX CORES (NATIVE)",
        Some(Mode::NativeCard) => "RTX CORES (NATIVE CARD)",
        Some(Mode::CheckNative) => "RTX CORES (CHECK NATIVE)",
        Some(Mode::Off) | None => "EMULATED",
    })
}

/// A number as a column: one decimal, right-aligned, kept to the column
/// (garbage and negatives as 0).
fn number(ms: f64) -> String {
    let ms = if ms.is_finite() {
        // Up to 9999.9: the widest number leaves one space before the next column.
        ms.clamp(0.0, 9_999.9)
    } else {
        0.0
    };
    format!("{ms:>NUMBER$.1}")
}

/// A row: the label (cut to its column), the average, and the longest
/// frame's or a dash where the source cannot say it.
fn row(label: &str, avg: f64, worst: Option<f64>) -> String {
    let label: String = label.chars().take(LABEL).collect();
    let worst = worst.map_or_else(|| format!("{:>NUMBER$}", "-"), number);
    format!("{label:<LABEL$}{}{worst}", number(avg))
}

/// A line of text alone, cut to the box.
fn text(line: String) -> String {
    line.chars().take(COLUMNS).collect()
}

/// The rows of `a` with `facts`: the compact view, or every row (`full`).
fn rows(a: &Averages, facts: &Facts, full: bool) -> Vec<String> {
    let mut out = Vec::with_capacity(LINES_MOST);
    out.push(format!(
        "{:<LABEL$}{:>NUMBER$}{:>NUMBER$}",
        "MS A FRAME, LAST 0.5 S", "AVG", "WORST"
    ));
    // The frame, rendered; with frame generation the frames shown under it.
    let fps = if a.frame.avg > 0.0 {
        1e3 / a.frame.avg
    } else {
        0.0
    };
    out.push(row(
        &format!("FRAME ({fps:.1} FPS)"),
        a.frame.avg,
        Some(a.frame.worst),
    ));
    if let Some(line) = &facts.framegen {
        out.push(text(line.clone()));
    }
    // The submitting thread, and in the full view its largest parts.
    out.push(row("SUBMIT THREAD", a.submit.avg, Some(a.submit.worst)));
    if full {
        let mut parts: Vec<(usize, Stat)> = a
            .parts
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, s)| s.avg >= 0.05)
            .collect();
        parts.sort_by(|x, y| y.1.avg.total_cmp(&x.1.avg));
        for (i, s) in parts.into_iter().take(PARTS_SHOWN) {
            let name = PARTS.get(i).map_or(AFTER, |&(_, name)| name);
            out.push(row(&format!("  {name}"), s.avg, Some(s.worst)));
        }
    }
    // The wait for the card is spent inside the thread's time above, so it is
    // shown as part of it, with what is left as its own work.
    out.push(row(
        "  OF IT, WAITING FOR CARD",
        a.stood.avg,
        Some(a.stood.worst),
    ));
    out.push(row("  OF IT, WORKING", a.work.avg, Some(a.work.worst)));
    // The card: busy by its clock, and by kind of list a second ago.
    out.push(row("CARD BUSY", a.card_busy, None));
    if full && facts.card_meter {
        out.push(row("  CARD: TITLE LISTS", a.meter[0], None));
        out.push(row("  CARD: OUR SYNC LISTS", a.meter[1], None));
        out.push(row("  CARD: OUR COMPARE LISTS", a.meter[2], None));
    }
    // The threads that translate lists, with THIN on.
    if facts.list_threads > 0 {
        out.push(row(
            // Every list translated, the title's own threads' included (the
            // per-thread counters below count the list threads alone).
            "LISTS TRANSLATED, ALL",
            a.translated.avg,
            Some(a.translated.worst),
        ));
        if full {
            out.push(row(
                &format!("  BUSIEST OF {} THREADS", facts.list_threads),
                a.busiest,
                None,
            ));
        }
    }
    // Ray tracing: how it runs, and its card time while that is stamped.
    if let Some(how) = facts.rays {
        out.push(text(format!("RAY TRACING: {how}")));
        if facts.stamped {
            out.push(row("  TRACE (CARD)", a.rays[0], None));
            if full {
                out.push(row("  TITLE BUILDS (CARD)", a.rays[1], None));
                out.push(row("  OURS: BUILDS, PASSES", a.rays[2], None));
            }
        }
    }
    if full {
        out.push(text(format!(
            "DRAWS {:.0}  DISPATCHES {:.0} A FRAME",
            a.draws, a.dispatches
        )));
        out.push(text(format!(
            "THIS READOUT {:.0} US A FRAME",
            facts.cost_us.max(0.0)
        )));
    }
    out.truncate(LINES_MOST);
    out
}

/// The stage times of a presenter.
pub(crate) struct Readout {
    /// The last present's time, counters and [`LINES`]; none while off.
    last: Option<(Instant, Raw, u64)>,
    window: Window,
    /// When the window began.
    since: Instant,
    /// What this took since the window began.
    cost: Duration,
    lines: Vec<String>,
    /// The lines are not in the buffers yet.
    changed: bool,
    buffers: Option<Buffers>,
    failed: bool,
}

impl Readout {
    pub(crate) fn new() -> Readout {
        Readout {
            last: None,
            window: Window::default(),
            since: Instant::now(),
            cost: Duration::ZERO,
            lines: Vec::new(),
            changed: false,
            buffers: None,
            failed: false,
        }
    }

    /// A frame was presented (on the thread that presents, before the frame
    /// meter's line can empty the counters). Off: one load, and what was
    /// gathered is let go, so a later start counts afresh.
    pub(crate) fn frame(&mut self) {
        let level = level().load(Ordering::Relaxed);
        if level == OFF {
            if self.last.is_some() || !self.lines.is_empty() {
                self.stop();
            }
            return;
        }
        let began = Instant::now();
        // The rows are due: the stamped pairs old enough are read first, so
        // the ray tracing rows hold this half second's.
        if began.duration_since(self.since) >= EVERY && super::call_stamps::on() {
            super::call_stamps::read_old();
        }
        self.step(
            level,
            began,
            LINES.load(Ordering::Relaxed),
            Raw::now,
            Facts::now,
        );
        self.cost += began.elapsed();
    }

    /// Nothing gathered, nothing shown (the buffers stay: the card may still
    /// read them, and a later start uses them again).
    fn stop(&mut self) {
        (self.last, self.window, self.lines, self.changed) =
            (None, Window::default(), Vec::new(), false);
        self.cost = Duration::ZERO;
    }

    /// [`Readout::frame`] at `now` with `lines` frame-rate lines seen, the
    /// counters as `raw` reads them and the facts as `facts` says them: the
    /// frame is added to the window, and once the window is [`EVERY`] long
    /// its rows are made. Whether they were. Off, neither is asked.
    fn step(
        &mut self,
        level: u8,
        now: Instant,
        lines: u64,
        raw: impl FnOnce() -> Raw,
        facts: impl FnOnce(f64) -> Facts,
    ) -> bool {
        if level == OFF {
            return false;
        }
        let raw = raw();
        let Some((at, was, was_lines)) = self.last.replace((now, raw, lines)) else {
            // (The first present shown counts from here.)
            (self.window, self.since, self.cost) = (Window::default(), now, Duration::ZERO);
            return false;
        };
        let ms = now.saturating_duration_since(at).as_secs_f64() * 1e3;
        self.window.add(ms, &raw.since(&was, lines != was_lines));
        if now.saturating_duration_since(self.since) < EVERY {
            return false;
        }
        let Some(averages) = self.window.averages() else {
            return false;
        };
        let fps = if averages.frame.avg > 0.0 {
            1e3 / averages.frame.avg
        } else {
            0.0
        };
        let mut facts = facts(fps);
        facts.cost_us = self.cost.as_secs_f64() * 1e6 / f64::from(averages.frames.max(1));
        self.lines = rows(&averages, &facts, level == FULL);
        self.changed = true;
        (self.window, self.since, self.cost) = (Window::default(), now, Duration::ZERO);
        true
    }

    /// Records the copy of the box onto `back`, a buffer of the swap chain of
    /// that size and format in the state to be copied into (on the thread that
    /// presents, after the menu's draw): at the left edge, under the stats
    /// panel or the frame-rate line.
    pub(super) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
    ) {
        if level().load(Ordering::Relaxed) == OFF
            || self.lines.is_empty()
            || self.failed
            || width == 0
            || height == 0
        {
            return;
        }
        let began = Instant::now();
        // Not the title's: the frame recorder leaves it out.
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        let scale = super::panel::scale(height);
        if self
            .buffers
            .as_ref()
            .is_none_or(|b| b.made_for() != (format, scale))
        {
            // (What the card may still read stays: a picture's size changes once or twice in a run.)
            std::mem::forget(self.buffers.take());
            self.buffers = Buffers::new(host, BOX, format, scale);
            self.failed = self.buffers.is_none();
            self.changed = true;
        }
        let Some(buffers) = &mut self.buffers else {
            return;
        };
        if std::mem::take(&mut self.changed) {
            buffers.write(&self.lines, &[]);
        }
        let top = if super::panel::shown().load(Ordering::Relaxed) {
            super::panel::panel_high(scale)
        } else {
            super::menu::corner_high()
        };
        let high = super::panel::lines_high(self.lines.len() as u32, scale);
        buffers.copy_high(&list.list, back, (0, top), (width, height), high);
        self.cost += began.elapsed();
    }

    /// Queries placement and dirty state for Vulkan CPU HUD painting.
    #[cfg(feature = "vulkan")]
    pub(crate) fn vk_state(
        &self,
        (width, height): (u32, u32),
        bpp: usize,
    ) -> Option<super::panel::HudPaint> {
        if level().load(Ordering::Relaxed) == OFF
            || self.lines.is_empty()
            || width == 0
            || height == 0
        {
            return None;
        }
        let scale = super::panel::scale(height);
        let top = if super::panel::shown().load(Ordering::Relaxed) {
            super::panel::panel_high(scale)
        } else {
            super::menu::corner_high()
        };
        let (w, full_h) = super::panel::size(BOX, scale);
        let h = super::panel::lines_high(self.lines.len() as u32, scale).min(full_h);
        if h == 0 {
            return None;
        }
        Some(super::panel::HudPaint {
            x: 0,
            y: top,
            w,
            h,
            bpp,
            dirty: self.changed,
            tag: self.lines.len() as u64,
        })
    }

    /// Paints the active stage-time rows into `out` (tight row pitch `w * bpp`) and clears dirty.
    #[cfg(feature = "vulkan")]
    pub(crate) fn vk_paint(
        &mut self,
        height: u32,
        max_h: u32,
        colours: [&[u8]; 2],
        out: &mut Vec<u8>,
    ) {
        let began = Instant::now();
        let scale = super::panel::scale(height);
        let (w, _) = super::panel::size(BOX, scale);
        let pitch = w as usize * colours[0].len();
        super::panel::painted_into(&self.lines, &[], BOX, scale, colours, pitch, max_h, out);
        self.changed = false;
        self.cost += began.elapsed();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::font::glyph;

    /// Counters of a frame: `steps_ns` in the lists' steps (`PARTS[6]`), `stood` and
    /// `idle` us, `translated` us, as constructed numbers.
    fn frame_of(steps_ns: u64, stood_us: u64, idle_us: u64, translated_us: u64) -> Raw {
        let mut raw = Raw::default();
        raw.parts[6] = steps_ns;
        (raw.stood, raw.card_idle, raw.translated) = (stood_us, idle_us, translated_us);
        raw
    }

    #[test]
    fn the_switch_reads_off_compact_and_full() {
        assert_eq!(parse(""), OFF);
        assert_eq!(parse("0"), OFF);
        assert_eq!(parse("1"), COMPACT);
        assert_eq!(parse(" 2 "), FULL);
        assert_eq!(parse("Compact"), COMPACT);
        assert_eq!(parse("FULL"), FULL);
        assert_eq!(parse("3"), OFF);
        assert_eq!(parse("on\u{0}"), OFF);
    }

    /// The parts are the frame line's: each of `SPLIT`'s once, none past it.
    #[test]
    fn the_parts_are_the_frame_lines() {
        let mut seen: Vec<usize> = PARTS.iter().map(|&(at, _)| at).collect();
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1, 2, 3, 4, 5, 11, 12, 13, 14, 15]);
        assert!(seen.iter().all(|&at| at < 16));
    }

    /// Emptied counters count from 0 after a line, and from their last value
    /// otherwise; growing ones never go back.
    #[test]
    fn counters_are_taken_across_the_frame_line() {
        let mut was = Raw {
            stood: 900,
            draws: 5_000,
            ..Raw::default()
        };
        was.parts[2] = 4_000;
        was.by_thread[3] = 70;
        let mut is = Raw {
            stood: 1_000,
            draws: 5_400,
            ..Raw::default()
        };
        is.parts[2] = 6_000;
        is.by_thread[3] = 100;
        let d = is.since(&was, false);
        assert_eq!(
            (d.stood, d.parts[2], d.draws, d.by_thread[3]),
            (100, 2_000, 400, 30)
        );
        // A line in between: what stands now came since it.
        let d = is.since(&was, true);
        assert_eq!(
            (d.stood, d.parts[2], d.draws, d.by_thread[3]),
            (1_000, 6_000, 400, 30)
        );
        // Below its last value with no line seen: from 0, as the panel takes it.
        let low = Raw {
            stood: 40,
            ..Raw::default()
        };
        assert_eq!(low.since(&was, false).stood, 40);
        // A growing counter that went back gives nothing, never a wrap.
        assert_eq!(low.since(&was, false).draws, 0);
    }

    /// The averages of constructed frames, and the longest frame's share.
    #[test]
    fn a_window_averages_its_frames() {
        let mut w = Window::default();
        assert!(w.averages().is_none());
        w.add(30.0, &frame_of(10_000_000, 2_000, 6_000, 8_000));
        w.add(40.0, &frame_of(14_000_000, 4_000, 4_000, 4_000));
        // Not a time: left out.
        w.add(f64::NAN, &frame_of(99_000_000, 0, 0, 0));
        w.add(-1.0, &frame_of(99_000_000, 0, 0, 0));
        let a = w.averages().unwrap();
        assert_eq!(a.frames, 2);
        assert_eq!(
            a.frame,
            Stat {
                avg: 35.0,
                worst: 40.0
            }
        );
        assert!(
            (a.submit.avg - 12.0).abs() < 1e-9 && (a.submit.worst - 14.0).abs() < 1e-9,
            "{:?}",
            a.submit
        );
        assert!((a.parts[6].avg - 12.0).abs() < 1e-9);
        assert_eq!(
            a.stood,
            Stat {
                avg: 3.0,
                worst: 4.0
            }
        );
        // Busy: 35 ms less 5 ms idle.
        assert!((a.card_busy - 30.0).abs() < 1e-9);
        assert_eq!(
            a.translated,
            Stat {
                avg: 6.0,
                worst: 8.0
            }
        );
    }

    /// The card is never busier than the frame nor less than idle.
    #[test]
    fn the_card_is_busy_within_the_frame() {
        let mut w = Window::default();
        w.add(10.0, &frame_of(0, 0, 50_000, 0));
        assert_eq!(w.averages().unwrap().card_busy, 0.0);
        let mut w = Window::default();
        w.add(10.0, &frame_of(0, 0, 0, 0));
        assert_eq!(w.averages().unwrap().card_busy, 10.0);
    }

    /// The busiest translating thread is the one with the most a frame.
    #[test]
    fn the_busiest_list_thread_is_named() {
        let mut d = Raw::default();
        (d.by_thread[0], d.by_thread[5]) = (2_000, 6_000);
        let mut w = Window::default();
        w.add(20.0, &d);
        w.add(20.0, &d);
        assert!((w.averages().unwrap().busiest - 6.0).abs() < 1e-9);
    }

    fn facts() -> Facts {
        Facts {
            framegen: Some(super::super::panel::generated(
                30.0,
                crate::streamline::FramegenReading::Dlss(Some(2)),
            )),
            list_threads: 8,
            card_meter: true,
            rays: rays_said(true, Some(crate::rt::Mode::CheckGuided)),
            stamped: true,
            cost_us: 14.4,
        }
    }

    fn averages() -> Averages {
        let mut w = Window::default();
        let mut d = frame_of(6_100_000, 3_000, 2_000, 9_000);
        // ASKING THE WRITE WATCH (`PARTS[4]`).
        d.parts[4] = 1_500_000;
        d.parts[SUBMIT_PARTS - 1] = 400_000;
        // SNAPSHOTS (`PARTS[7]`), under 0.05 ms: not named.
        d.parts[7] = 10_000;
        d.meter = [25_000, 1_200, 800];
        d.rays = [4_000, 1_000, 2_500];
        (d.draws, d.dispatches) = (2_400, 310);
        w.add(33.3, &d);
        w.averages().unwrap()
    }

    /// Every line fits the box, has a picture for each character, and the
    /// numbers sit in their columns.
    #[test]
    fn the_rows_fit_and_line_up() {
        for full in [false, true] {
            let lines = rows(&averages(), &facts(), full);
            assert!(lines.len() <= LINES_MOST);
            for line in &lines {
                assert!(line.len() <= COLUMNS, "{line}");
                assert!(
                    line.bytes()
                        .all(|b| b == b' ' || glyph(b.to_ascii_uppercase()) != glyph(b'~')),
                    "{line}"
                );
            }
            assert!(lines[0].ends_with("    AVG  WORST"), "{}", lines[0]);
            assert_eq!(
                lines[1],
                format!("{:<26}{:>7}{:>7}", "FRAME (30.0 FPS)", "33.3", "33.3")
            );
            assert_eq!(lines[2], "FRAME GEN ON 2X  SHOWN 60.0 FPS");
            assert_eq!(
                lines[3],
                format!("{:<26}{:>7}{:>7}", "SUBMIT THREAD", "8.0", "8.0")
            );
        }
        let full = rows(&averages(), &facts(), true);
        // The largest parts first, by the frame line's names; one under 0.05 ms left out.
        assert_eq!(
            full[4],
            format!("{:<26}{:>7}{:>7}", "  THE LISTS STEPS", "6.1", "6.1")
        );
        assert_eq!(
            full[5],
            format!("{:<26}{:>7}{:>7}", "  ASKING THE WRITE WATCH", "1.5", "1.5")
        );
        assert_eq!(
            full[6],
            format!("{:<26}{:>7}{:>7}", "  AFTER THE SENDING", "0.4", "0.4")
        );
        assert!(!full.iter().any(|l| l.contains("SNAPSHOTS")), "{full:?}");
        // The wait is shown as part of the thread, with its own work beside it
        // (8.0 ms less 3.0 ms of wait).
        assert!(
            full.contains(&format!(
                "{:<26}{:>7}{:>7}",
                "  OF IT, WAITING FOR CARD", "3.0", "3.0"
            )),
            "{full:?}"
        );
        assert!(
            full.contains(&format!(
                "{:<26}{:>7}{:>7}",
                "  OF IT, WORKING", "5.0", "5.0"
            )),
            "{full:?}"
        );
        assert!(
            full.contains(&format!("{:<26}{:>7}{:>7}", "CARD BUSY", "31.3", "-")),
            "{full:?}"
        );
        assert!(
            full.contains(&format!(
                "{:<26}{:>7}{:>7}",
                "  CARD: TITLE LISTS", "25.0", "-"
            )),
            "{full:?}"
        );
        assert!(
            full.contains(&format!(
                "{:<26}{:>7}{:>7}",
                "LISTS TRANSLATED, ALL", "9.0", "9.0"
            )),
            "{full:?}"
        );
        assert!(
            full.contains(&"RAY TRACING: RTX CORES (CHECK GUIDED)".to_owned()),
            "{full:?}"
        );
        assert!(
            full.contains(&format!(
                "{:<26}{:>7}{:>7}",
                "  OURS: BUILDS, PASSES", "2.5", "-"
            )),
            "{full:?}"
        );
        assert!(
            full.contains(&"DRAWS 2400  DISPATCHES 310 A FRAME".to_owned()),
            "{full:?}"
        );
        assert_eq!(full.last().unwrap(), "THIS READOUT 14 US A FRAME");
        // The compact view leaves the parts, the card by kind and the counts out.
        let compact = rows(&averages(), &facts(), false);
        assert!(compact.len() < full.len());
        assert!(
            !compact
                .iter()
                .any(|l| l.contains("CARD:") || l.contains("DRAWS") || l.starts_with("  THE")),
            "{compact:?}"
        );
    }

    /// Rows of what is not running are not shown: no list threads, no ray
    /// tracing, no frame generation, ray tracing not stamped.
    #[test]
    fn rows_without_numbers_are_left_out() {
        let none = Facts {
            card_meter: false,
            ..Facts::default()
        };
        let lines = rows(&averages(), &none, true);
        assert!(
            !lines.iter().any(|l| l.contains("LISTS TRANSLATED")
                || l.contains("RAY")
                || l.contains("FRAME GEN")
                || l.contains("CARD:")),
            "{lines:?}"
        );
        let unstamped = Facts {
            rays: rays_said(true, None),
            stamped: false,
            ..Facts::default()
        };
        let lines = rows(&averages(), &unstamped, true);
        assert!(
            lines.contains(&"RAY TRACING: EMULATED".to_owned()),
            "{lines:?}"
        );
        assert!(
            !lines.iter().any(|l| l.contains("TRACE (CARD)")),
            "{lines:?}"
        );
        assert_eq!(rays_said(false, Some(crate::rt::Mode::On)), None);
        assert_eq!(
            rays_said(true, Some(crate::rt::Mode::On)),
            Some("RTX CORES")
        );
    }

    /// Numbers that are not numbers, or too large for their column, keep the
    /// row its width.
    #[test]
    fn garbage_numbers_keep_their_column() {
        for ms in [f64::NAN, f64::INFINITY, -5.0, 1e12] {
            assert_eq!(row("X", ms, Some(ms)).len(), COLUMNS);
        }
        assert_eq!(row(&"L".repeat(80), 1.0, None).len(), COLUMNS);
        // One space always stays between the two numbers.
        for ms in [1e4, 1e12, 9_999.9] {
            assert_eq!(row("X", ms, Some(ms)).as_bytes()[LABEL + NUMBER], b' ');
        }
    }

    /// Off, a present reads no counter and makes nothing.
    #[test]
    fn off_does_no_work() {
        let mut r = Readout::new();
        let now = Instant::now();
        let made = r.step(
            OFF,
            now,
            0,
            || panic!("read the counters while off"),
            |_| panic!("read the facts while off"),
        );
        assert!(!made && r.last.is_none() && r.lines.is_empty() && r.window.frames == 0);
    }

    /// On, the first present is the start, the next ones are added, and the
    /// rows come once half a second has gone by; a line between two presents
    /// counts the emptied counters from 0.
    #[test]
    fn the_rows_come_every_half_second() {
        let mut r = Readout::new();
        let t0 = Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        let raw = |stood: u64| {
            move || Raw {
                stood,
                ..Raw::default()
            }
        };
        assert!(!r.step(COMPACT, at(0), 0, raw(1_000), |_| unreachable!()));
        assert!(!r.step(COMPACT, at(250), 0, raw(3_000), |_| unreachable!()));
        // A line: the counter went back to 0 and grew to 800 since.
        assert!(r.step(COMPACT, at(500), 1, raw(800), |_| Facts::default()));
        // Two frames of 250 ms: 2 ms and 0.8 ms of stand, 1.4 on average.
        assert!(
            r.lines.iter().any(|l| *l
                == format!(
                    "{:<26}{:>7}{:>7}",
                    "  OF IT, WAITING FOR CARD", "1.4", "2.0"
                )),
            "{:?}",
            r.lines
        );
        assert!(r.lines[1].starts_with("FRAME (4.0 FPS)"), "{:?}", r.lines);
        assert!(r.changed);
        // Off: what was gathered goes.
        r.stop();
        assert!(r.last.is_none() && r.lines.is_empty());
    }
}
