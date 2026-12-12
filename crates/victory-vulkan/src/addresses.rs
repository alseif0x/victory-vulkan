//! The card addresses of the buffers shaders can reach by address, kept so that a lost
//! device's fault address (`VulkanDevice::fault_report`) can be placed: inside a buffer that
//! lives, inside one destroyed a while ago (a use after free), or in neither (the memory of an
//! image, or no memory at all).
//!
//! A buffer is noted when its address is taken and struck when it is destroyed; the last
//! [`GONE_KEPT`] destroyed ones are kept with the time.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;
use std::time::Instant;

/// Destroyed buffers remembered.
const GONE_KEPT: usize = 1024;

struct Known {
    /// By address: bytes and what the buffer is.
    live: BTreeMap<u64, (u64, &'static str)>,
    /// Address, bytes, what, when destroyed: oldest first.
    gone: VecDeque<(u64, u64, &'static str, Instant)>,
}

static KNOWN: Mutex<Known> = Mutex::new(Known { live: BTreeMap::new(), gone: VecDeque::new() });

/// A buffer of `bytes` at card address `at` lives from now on.
pub fn note(at: u64, bytes: u64, what: &'static str) {
    if at == 0 {
        return;
    }
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    known.live.insert(at, (bytes, what));
}

/// The buffer at card address `at` is destroyed.
pub fn gone(at: u64) {
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((bytes, what)) = known.live.remove(&at) {
        if known.gone.len() == GONE_KEPT {
            known.gone.pop_front();
        }
        known.gone.push_back((at, bytes, what, Instant::now()));
    }
}

/// Where `[at, at + span)` lies among the buffers known: every live buffer it touches, every
/// destroyed one it touches with how long ago, or the nearest live buffers on either side.
pub fn said_of(at: u64, span: u64) -> String {
    let known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    said_of_in(&known, at, span, Instant::now())
}

fn said_of_in(known: &Known, at: u64, span: u64, now: Instant) -> String {
    let end = at.saturating_add(span.max(1));
    let touches = |start: u64, bytes: u64| start < end && at < start.saturating_add(bytes);
    let mut out = Vec::new();
    for (&start, &(bytes, what)) in known.live.range(..end).rev() {
        if touches(start, bytes) {
            out.push(format!("inside the live {what} {start:#x}+{bytes:#x} at +{:#x}", at.saturating_sub(start)));
        } else if start.saturating_add(bytes) <= at {
            // (sorted by start: none before this one reaches further only if buffers nest,
            // which they do not)
            break;
        }
    }
    for &(start, bytes, what, when) in known.gone.iter().rev() {
        if touches(start, bytes) {
            out.push(format!(
                "inside the {what} {start:#x}+{bytes:#x} at +{:#x}, DESTROYED {} ms before",
                at.saturating_sub(start),
                now.saturating_duration_since(when).as_millis()
            ));
            if out.len() >= 4 {
                break;
            }
        }
    }
    if out.is_empty() {
        let below = known.live.range(..at).next_back().map(|(&s, &(b, w))| format!("{w} {s:#x}+{b:#x} ends {:#x} below", at - s.saturating_add(b).min(at)));
        let above = known.live.range(at..).next().map(|(&s, &(b, w))| format!("{w} {s:#x}+{b:#x} starts {:#x} above", s - at));
        return format!(
            "in no buffer known, live ({}) or destroyed (the last {}); nearest: {}; {}",
            known.live.len(),
            known.gone.len(),
            below.unwrap_or_else(|| "none below".into()),
            above.unwrap_or_else(|| "none above".into())
        );
    }
    out.join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_is_placed_in_live_and_destroyed_buffers_and_between_them() {
        let now = Instant::now();
        let mut known = Known { live: BTreeMap::new(), gone: VecDeque::new() };
        known.live.insert(0x1000, (0x1000, "a"));
        known.live.insert(0x4000, (0x2000, "b"));
        known.gone.push_back((0x8000, 0x1000, "c", now));
        assert!(said_of_in(&known, 0x1800, 0x10, now).starts_with("inside the live a 0x1000+0x1000 at +0x800"));
        // (a fault's precision can reach across the end of one buffer into the next)
        let both = said_of_in(&known, 0x1ff0, 0x3000, now);
        assert!(both.contains("live a") && both.contains("live b"), "{both}");
        let freed = said_of_in(&known, 0x8800, 0x1000, now);
        assert!(freed.contains("the c 0x8000+0x1000 at +0x800, DESTROYED 0 ms before"), "{freed}");
        let none = said_of_in(&known, 0x3000, 0x100, now);
        assert!(none.starts_with("in no buffer known"), "{none}");
        assert!(none.contains("a 0x1000+0x1000 ends 0x1000 below") && none.contains("b 0x4000+0x2000 starts 0x1000 above"), "{none}");
        // the end of a buffer is outside it
        assert!(said_of_in(&known, 0x2000, 1, now).starts_with("in no buffer known"));
        // high address + size must saturate rather than overflow
        known.live.insert(u64::MAX - 0x10, (0x100, "high"));
        let high = said_of_in(&known, u64::MAX, 1, now);
        assert!(high.starts_with("in no buffer known"), "{high}");
    }
}
