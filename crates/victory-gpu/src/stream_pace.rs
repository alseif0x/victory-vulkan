//! Pacing of streamed work: the texture pass's slots are told apart into urgent and ahead, and the
//! ahead ones are brought in at a rate that follows how the frames and the storage are doing.
//!
//! The plan for the streaming stutter found that frames of 50 to 100 ms are many small additions
//! when textures arrive, and that the texture pass takes 8 to 10 ms of each frame while the title
//! streams (a budget of `VICTORY_TEXSPK_PASS_MS`, doubled on a big card: [`crate::draw`]'s
//! `texspk_cap_ms`). The pass takes every slot due in the same breath. Two classes of slot are
//! in it:
//!
//! - urgent: the slot shows nothing of its texture yet (the neutral texture, a null view, or
//!   another record), so a shader that picks it by a computed index draws the neutral one until
//!   the pass serves it;
//! - ahead: the slot already shows this very texture (`HostHeap::texture_slot_shows`), and
//!   what is due is an update of it: bytes that arrived since, more levels, or a look again.
//!   Showing the older bytes for some frames longer costs nothing a draw of this frame needs.
//!
//! With `VICTORY_STREAM_PACE=1` (off unless exactly `1`, read once: `asked_for!`) a frame's pass
//! serves the urgent slots as it does today, with the whole of its time and bytes, and gives the
//! ahead ones only a share of its time, in eighths: 8 when the frames are as long as the usual
//! frame and the storage is quiet, down to 1 when the last frame ran 50 % over the usual one or
//! the storage finished 2 MiB in it ([`share_eighths`]). A slot not served stays due and is taken
//! by a later pass, by a bake pass (which is never paced) or by a table read, as a slot past the
//! pass's time is today. So that nothing waits for ever, once ahead slots have been left waiting
//! for [`BOUND_FRAMES`] frames every frame pass serves at least one and may run [`RESERVE`] past
//! its span for them, until none is left ([`lifted`]).
//!
//! Copies: no byte moves in this module. The split reads 12 bytes of a title descriptor slot and
//! two atomics per due slot (`texture_slot_shows`); the pass's own work is as before.
//!
//! Threads: [`present`] runs on the thread that presents, once a frame ([`crate::host`]'s
//! `Meter::frame`). The pass runs on whichever thread records a frame (several with
//! `VICTORY_THIN`) and each run applies the share to its own span; [`pass_done`] and [`share`] are
//! atomics and no lock. Unset, every function here returns at the flag or is not called.

use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

/// Whether the pacing is on (`VICTORY_STREAM_PACE=1`; any other value or none: off).
pub(crate) fn on() -> bool {
    crate::asked_for!("VICTORY_STREAM_PACE")
}

/// Frames ahead slots may be left waiting before the pass serves one in every frame.
pub(crate) const BOUND_FRAMES: u64 = 4;
/// What a pass lifted by [`BOUND_FRAMES`] may run past its span for the ahead slots.
pub(crate) const RESERVE: Duration = Duration::from_millis(2);
/// Minimum ahead share of the pass's span, in eighths (5/8 = 62.5 %, boosted to 7/8
/// during cutscene/transition bursts so coarse-to-sharp mip upgrades finish in 2–4 frames
/// instead of 1–2s pop-in during 3D cutscenes and scene transitions).
const MIN_SHARE: u64 = 5;
/// The frame, in percent of the usual one, at and under which the frame term of the share is
/// 8 eighths, and at and over which it is [`MIN_SHARE`].
const FRAME_FULL_PCT: u64 = 110;
const FRAME_NONE_PCT: u64 = 150;
/// Bytes the storage finished in the last frame at and under which the storage term of the share
/// is 8 eighths, and at and over which it is [`MIN_SHARE`]: the bands of 8 and 70 MB/s the study
/// found, at 30 frames a second.
const STORAGE_FULL: u64 = 256 << 10;
const STORAGE_NONE: u64 = 2 << 20;
/// The most slots a snapshot is made bigger for slots left waiting: the queue's own limit for a
/// bake pass less the snapshot of an ordinary one.
const LEFT_MOST: u64 = (1 << 16) - 4096;
/// The slot of [`PACE`] and its meaning, in order.
const URGENT: usize = 0;
const AHEAD: usize = 1;
const LEFT: usize = 2;
const STOPPED: usize = 3;
const LIFTED: usize = 4;
const URGENT_NS: usize = 5;
const AHEAD_NS: usize = 6;
const SORTING_NS: usize = 7;

/// What the passes did, growing and never put back: urgent slots reached, ahead slots reached,
/// ahead slots left waiting at the end of a pass (summed over passes), passes stopped at the
/// ahead share, passes lifted by [`BOUND_FRAMES`], nanoseconds on urgent slots, on ahead slots,
/// and telling them apart. The one-second line and the long-frame line each take differences
/// of it, so neither empties it for the other.
pub(crate) static PACE: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The share of the pass's span for ahead slots, in eighths, for the frame being recorded.
static SHARE: AtomicU64 = AtomicU64::new(8);
/// The usual frame and the last one, in microseconds, and the bytes the storage finished in the
/// last frame ([`present`]).
static USUAL_US: AtomicU64 = AtomicU64::new(0);
static LAST_US: AtomicU64 = AtomicU64::new(0);
static ARRIVED: AtomicU64 = AtomicU64::new(0);
/// `DSTORAGE_DONE[1]` at the last present.
static DONE_BYTES: AtomicU64 = AtomicU64::new(0);
/// The share the frame just presented ran with: what [`SHARE`] held before [`present`] stored the
/// one for the coming frame. The long-frame line prints this one.
static FRAME_SHARE: AtomicU64 = AtomicU64::new(8);
/// How long ahead slots had waited, in frames, when the last pass ended; 0 when it left none.
static AGE: AtomicU64 = AtomicU64::new(0);
/// The longest wait, in frames, seen since the one-second line last said it.
static WAITED: AtomicU64 = AtomicU64::new(0);
/// [`PACE`] at the last present (the long-frame line's reading) and the last one-second line.
static AT_PRESENT: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static AT_LINE: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// What the passes did in the frame that was just presented, kept for [`describe_frame`].
static FRAME: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The usual frame after one of `frame_us`: the first frame is the usual one, then a sixteenth
/// of each, clamped to twice the usual one so that a frame of a second moves it by a sixteenth
/// at most (the rule of `host::long_frame`'s usual frame).
pub(crate) fn usual_next(usual_us: u64, frame_us: u64) -> u64 {
    if usual_us == 0 {
        return frame_us;
    }
    let sample = frame_us.min(usual_us.saturating_mul(2)) as i64;
    (usual_us as i64 + (sample - usual_us as i64) / 16).max(0) as u64
}

/// The ahead share of the pass's span, in eighths from [`MIN_SHARE`] (4) to 8, for a last frame
/// of `frame_us` against a usual `usual_us` and `arrived_bytes` finished by the storage in it:
/// the lower of two terms. The frame term is 8 up to 110 % of the usual frame and 4 from 150 %,
/// falling in a straight line between; the storage term is 8 up to 256 KiB and 4 from 2 MiB.
/// No usual frame yet (0) gives 8 for the frame term.
pub(crate) fn share_eighths(frame_us: u64, usual_us: u64, arrived_bytes: u64) -> u64 {
    // (no usual frame yet: the division has no answer, and the term is 8)
    let by_frame = frame_us
        .saturating_mul(100)
        .checked_div(usual_us)
        .map_or(8, |pct| falling(pct, FRAME_FULL_PCT, FRAME_NONE_PCT));
    let by_storage = falling(arrived_bytes, STORAGE_FULL, STORAGE_NONE);
    by_frame.min(by_storage).clamp(MIN_SHARE, 8)
}

/// 8 at and under `full`, [`MIN_SHARE`] at and over `none`, and between them a straight line down.
fn falling(x: u64, full: u64, none: u64) -> u64 {
    if x <= full {
        8
    } else if x >= none {
        MIN_SHARE
    } else {
        8 - (8 - MIN_SHARE) * (x - full) / (none - full)
    }
}

/// `eighths` of `span`.
pub(crate) fn ahead_span(span: Duration, eighths: u64) -> Duration {
    span.saturating_mul(eighths.min(8) as u32) / 8
}

/// Whether ahead slots have been left waiting long enough that the pass serves one regardless:
/// a streak began at `streak_from` (`u64::MAX`: none) and `frame` is [`BOUND_FRAMES`] on from it.
pub(crate) fn lifted(frame: u64, streak_from: u64) -> bool {
    streak_from != u64::MAX && frame.saturating_sub(streak_from) >= BOUND_FRAMES
}

/// `items` with those `ahead` says are ahead moved behind the others, each group in the order it
/// was in, and the place of the first ahead item (the length when there is none).
pub(crate) fn split<T>(items: Vec<T>, ahead: impl Fn(&T) -> bool) -> (Vec<T>, usize) {
    let mut urgent = Vec::with_capacity(items.len());
    let mut later = Vec::new();
    for item in items {
        if ahead(&item) {
            later.push(item)
        } else {
            urgent.push(item)
        }
    }
    let first = urgent.len();
    urgent.append(&mut later);
    (urgent, first)
}

/// The share for the frame being recorded, in eighths.
pub(crate) fn share() -> u64 {
    SHARE.load(Relaxed)
}

/// The ahead slots one queue (a host heap's) has left waiting. The queue is the heap's, so the
/// streak and the count are kept per heap: with two view heaps due in a frame, one heap's pass
/// that leaves nothing must not end the other's streak or size its snapshot.
pub(crate) struct Backlog {
    /// The frame from which ahead slots have been left waiting without a break, or `u64::MAX`.
    streak: AtomicU64,
    /// Ahead slots the last pass over this queue left waiting.
    left: AtomicU64,
}

impl Backlog {
    pub(crate) const fn new() -> Self {
        Backlog { streak: AtomicU64::new(u64::MAX), left: AtomicU64::new(0) }
    }

    /// The frame from which ahead slots have been left waiting, `u64::MAX` for none.
    pub(crate) fn streak_from(&self) -> u64 {
        self.streak.load(Relaxed)
    }

    /// How many more slots a pass's snapshot holds so that the ahead slots left waiting do not
    /// take the places of others in it: those the last pass left, when `paced`, else 0.
    pub(crate) fn left_waiting(&self, paced: bool) -> usize {
        if !paced {
            return 0;
        }
        self.left.load(Relaxed).min(LEFT_MOST) as usize
    }
}

/// What a pass over the slots did, told to [`pass_done`].
pub(crate) struct Ended {
    /// The frame it ran in.
    pub(crate) frame: u64,
    /// Urgent and ahead slots it reached.
    pub(crate) urgent: u64,
    pub(crate) ahead: u64,
    /// Ahead slots of its snapshot it did not reach.
    pub(crate) left: u64,
    /// Nanoseconds spent on urgent slots, on ahead slots, and telling them apart.
    pub(crate) urgent_ns: u64,
    pub(crate) ahead_ns: u64,
    pub(crate) sorting_ns: u64,
    /// It stopped at the ahead share, and it was lifted ([`lifted`]).
    pub(crate) stopped: bool,
    pub(crate) lifted: bool,
}

/// A pass over the slots of `queue` has ended. When it left no ahead slot the queue's streak ends;
/// else one begins at its frame if none is on.
pub(crate) fn pass_done(queue: &Backlog, e: Ended) {
    PACE[URGENT].fetch_add(e.urgent, Relaxed);
    PACE[AHEAD].fetch_add(e.ahead, Relaxed);
    PACE[LEFT].fetch_add(e.left, Relaxed);
    PACE[STOPPED].fetch_add(u64::from(e.stopped), Relaxed);
    PACE[LIFTED].fetch_add(u64::from(e.lifted), Relaxed);
    PACE[URGENT_NS].fetch_add(e.urgent_ns, Relaxed);
    PACE[AHEAD_NS].fetch_add(e.ahead_ns, Relaxed);
    PACE[SORTING_NS].fetch_add(e.sorting_ns, Relaxed);
    queue.left.store(e.left, Relaxed);
    if e.left == 0 {
        queue.streak.store(u64::MAX, Relaxed);
        AGE.store(0, Relaxed);
        return;
    }
    // a plain store: two runs at once may both begin it, and the lift then moves by a frame
    let from = queue.streak.load(Relaxed);
    if from == u64::MAX {
        queue.streak.store(e.frame, Relaxed);
        AGE.store(0, Relaxed);
    } else {
        let age = e.frame.saturating_sub(from);
        WAITED.fetch_max(age, Relaxed);
        AGE.store(age, Relaxed);
    }
}

/// A frame of `ms` was presented: the usual frame moves, and the share for the coming frame is
/// worked out from this one and from what the storage finished in it. Returns at once when
/// the pacing is off. On the thread that presents.
pub(crate) fn present(ms: f64) {
    if !on() || !ms.is_finite() || ms < 0.0 {
        return;
    }
    let frame_us = (ms * 1000.0) as u64;
    let usual = USUAL_US.load(Relaxed);
    // finished bytes only grow; what this frame saw is the difference
    let done = crate::loading::DSTORAGE_DONE[1].load(Relaxed);
    let arrived = done.saturating_sub(DONE_BYTES.swap(done, Relaxed));
    ARRIVED.store(arrived, Relaxed);
    LAST_US.store(frame_us, Relaxed);
    // the share the frame that just ended ran with is kept for its long-frame line
    FRAME_SHARE.store(SHARE.swap(share_eighths(frame_us, usual, arrived), Relaxed), Relaxed);
    USUAL_US.store(usual_next(usual, frame_us), Relaxed);
    // what the passes did since the last present, for the long-frame line
    for ((total, seen), kept) in PACE.iter().zip(&AT_PRESENT).zip(&FRAME) {
        let now = total.load(Relaxed);
        kept.store(now.saturating_sub(seen.swap(now, Relaxed)), Relaxed);
    }
}

/// The paced part of a long-frame line: what the passes did in the frame, appended to `text`.
/// Nothing when the pacing is off. On the thread that presents, after [`present`]; the share it
/// names is the one the frame's own passes ran with.
pub(crate) fn describe_frame(text: &mut String) {
    if !on() {
        return;
    }
    let f = |i: usize| FRAME[i].load(Relaxed);
    let _ = write!(
        text,
        "; paced: {} urgent slots in {:.1} ms, {} ahead in {:.1} ms, {} left waiting, share {}/8, waited {} frames",
        f(URGENT),
        f(URGENT_NS) as f64 / 1e6,
        f(AHEAD),
        f(AHEAD_NS) as f64 / 1e6,
        f(LEFT),
        FRAME_SHARE.load(Relaxed),
        AGE.load(Relaxed),
    );
}

/// The one-second line, written only when the pacing is on and the passes did something since
/// the last line. `frames` is the frames in the second. On the thread that presents.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let moved: [u64; 8] = std::array::from_fn(|i| {
        let now = PACE[i].load(Relaxed);
        now.saturating_sub(AT_LINE[i].swap(now, Relaxed))
    });
    if moved.iter().all(|&n| n == 0) {
        return;
    }
    let per = |i: usize| moved[i] as f64 / frames;
    tracing::info!(
        "streamed work paced, per frame (VICTORY_STREAM_PACE=1): {:.1} urgent slots in {:.2} ms, {:.1} ahead slots in \
         {:.2} ms, {:.1} left waiting at the end of passes, {} passes stopped at the ahead share, {} lifted, {:.2} ms \
         telling them apart; the share is {}/8 (the last frame {:.1} ms against a usual {:.1}, storage finished {:.2} MB \
         in it); ahead slots have waited {} frames",
        per(URGENT),
        per(URGENT_NS) / 1e6,
        per(AHEAD),
        per(AHEAD_NS) / 1e6,
        per(LEFT),
        moved[STOPPED],
        moved[LIFTED],
        per(SORTING_NS) / 1e6,
        share(),
        LAST_US.load(Relaxed) as f64 / 1e3,
        USUAL_US.load(Relaxed) as f64 / 1e3,
        ARRIVED.load(Relaxed) as f64 / 1e6,
        WAITED.swap(0, Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_frame_term_falls_between_110_and_150_percent() {
        assert_eq!(share_eighths(33000, 33000, 0), 8);
        assert_eq!(share_eighths(36300, 33000, 0), 8);
        assert_eq!(share_eighths(42900, 33000, 0), 7);
        assert_eq!(share_eighths(49500, 33000, 0), 5);
        // a frame far over stays at the 5/8 floor
        assert_eq!(share_eighths(500_000, 33000, 0), 5);
    }

    #[test]
    fn the_storage_term_falls_between_256_kib_and_2_mib() {
        assert_eq!(share_eighths(33000, 33000, 2 << 20), 5);
        assert_eq!(share_eighths(33000, 33000, 1179648), 7);
        assert_eq!(share_eighths(33000, 33000, 256 << 10), 8);
        // no usual frame yet: the frame term is 8
        assert_eq!(share_eighths(40000, 0, 0), 8);
        // the lower term wins
        assert_eq!(share_eighths(42900, 33000, 2 << 20), 5);
    }

    #[test]
    fn the_share_is_always_from_one_to_eight() {
        for frame in [0, 1, 33000, 99999, u64::MAX] {
            for usual in [0, 1, 33000, u64::MAX] {
                for bytes in [0, 1 << 20, u64::MAX] {
                    assert!((MIN_SHARE..=8).contains(&share_eighths(frame, usual, bytes)));
                }
            }
        }
    }

    #[test]
    fn the_usual_frame_is_the_meters_running_mean() {
        assert_eq!(usual_next(0, 30000), 30000);
        // a sixteenth of the sample clamped to twice the mean
        assert_eq!(usual_next(32000, 300000), 34000);
        assert_eq!(usual_next(32000, 16000), 31000);
    }

    #[test]
    fn the_ahead_span_is_its_eighths_of_the_span() {
        let span = Duration::from_millis(16);
        assert_eq!(ahead_span(span, 1), Duration::from_millis(2));
        assert_eq!(ahead_span(span, 8), span);
        assert_eq!(ahead_span(span, 20), span);
    }

    #[test]
    fn a_streak_is_lifted_after_the_bound() {
        assert!(!lifted(100, u64::MAX));
        assert!(!lifted(103, 100));
        assert!(lifted(104, 100));
        // a frame number before the streak's start is no streak's age
        assert!(!lifted(3, 100));
    }

    #[test]
    fn a_split_keeps_order_and_puts_ahead_behind() {
        let (items, first) = split(vec![(1, false), (2, true), (3, false), (4, true)], |x| x.1);
        assert_eq!(items.iter().map(|x| x.0).collect::<Vec<_>>(), [1, 3, 2, 4]);
        assert_eq!(first, 2);
        let (items, first) = split(vec![(1, false), (2, false)], |x| x.1);
        assert_eq!((items.len(), first), (2, 2));
        let (items, first) = split(Vec::<(i32, bool)>::new(), |x| x.1);
        assert_eq!((items.len(), first), (0, 0));
        // all ahead: the place is 0
        let (_, first) = split(vec![(1, true), (2, true)], |x| x.1);
        assert_eq!(first, 0);
    }

    /// One test for everything that moves the statics, as the tests of a binary run in parallel.
    #[test]
    fn a_streak_begins_holds_and_ends_with_the_slots_left() {
        let ended = |frame, left, lifted| Ended {
            frame,
            urgent: 1,
            ahead: 2,
            left,
            urgent_ns: 10,
            ahead_ns: 20,
            sorting_ns: 30,
            stopped: false,
            lifted,
        };
        let (a, b) = (Backlog::new(), Backlog::new());
        pass_done(&a, ended(100, 5, false));
        assert_eq!(a.streak_from(), 100);
        assert_eq!(a.left_waiting(true), 5);
        assert_eq!(a.left_waiting(false), 0);
        pass_done(&a, ended(104, 3, false));
        assert_eq!(a.streak_from(), 100);
        assert_eq!(a.left_waiting(true), 3);
        assert!(PACE[URGENT].load(Relaxed) >= 2);
        // another queue's pass that leaves nothing does not end this one's streak
        pass_done(&b, ended(105, 0, false));
        assert_eq!((a.streak_from(), a.left_waiting(true)), (100, 3));
        assert_eq!((b.streak_from(), b.left_waiting(true)), (u64::MAX, 0));
        pass_done(&a, ended(105, 0, true));
        assert_eq!(a.streak_from(), u64::MAX);
        assert_eq!(a.left_waiting(true), 0);
    }

    #[test]
    fn nothing_is_said_when_off() {
        // the switch is off in a test run
        let mut text = String::from("long frame");
        describe_frame(&mut text);
        assert_eq!(text, "long frame");
        line(30.0);
        present(100.0);
        assert_eq!(share(), 8);
    }
}
