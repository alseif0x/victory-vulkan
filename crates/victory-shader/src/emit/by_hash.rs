//! Per-program rules keyed by container BLAKE3 64-bit hash prefix.
//!
//! The data files in `emit/by_hash/` are parsed per-hash by `crates/victory-gpu/build.rs`
//! (`fingerprint.rs`) so editing or adding an entry only invalidates the cache key for that
//! specific shader hash, leaving all untouched cached shaders warm.

use crate::dxbc::Container;

/// What wave32 lowering form is selected first for a console wave64 compute program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rule {
    /// One-console-wave thread group widened on the program as-is (no skips left out),
    /// with the two host waves exchanging through group memory.
    WaveWide,
    /// Two console lanes per host thread via DXIL bitcode pairing (`bitcode/pairs.rs`),
    /// no group barriers or exchange LDS needed.
    LanePairs,
    /// Like [`Rule::WaveWide`], plus first-lane reads of values made of scalars alone
    /// are evaluated per-thread without an exchange (`lower::with_made`, `emit::made`).
    WaveWideMade,
}

const WHOLE: &[(u64, Rule)] = include!("by_hash/whole.rs");

/// Programs whose LDS reads stay inside the group's memory in lanes outside EXEC
/// (`lower::with_idle_lds_reads`), clamping inactive lanes' read index to dword 0.
const IDLE_LDS_READS: &[u64] = include!("by_hash/idle_lds_reads.rs");

/// Programs that are one console wave per group and keep wave-uniform data in VGPRs:
/// lowering asks [`super::alike`] what every lane holds alike and which branches the wave
/// takes together (including maker-aware widening for `CS_IrradianceCache_Shade`).
const ALIKE: &[u64] = include!("by_hash/alike.rs");

/// Programs whose stripped forms (`ir::without_early_outs`, `ir::without_skips`) keep each
/// `s_cbranch_execz` they leave out as a mark and keep an empty wave from running scalar
/// loads/loops behind it (`ir::gone_on`, `lower::Lower::gone`).
pub(super) const STRIPPED_GONE: &[u64] = include!("by_hash/stripped_gone.rs");

/// Per-program lowering details switched on for one program.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Lowering {
    /// [`ALIKE`].
    pub alike: bool,
}

thread_local! {
    /// The lowering details of the program being emitted on this thread ([`enter_lowering`]).
    static LOWERING: std::cell::Cell<Lowering> = const { std::cell::Cell::new(Lowering { alike: false }) };
}

/// Restores the lowering details that held before [`enter_lowering`] when dropped.
pub(super) struct EnteredLowering(Lowering);

impl Drop for EnteredLowering {
    fn drop(&mut self) {
        LOWERING.set(self.0);
    }
}

/// Makes `l` the current lowering details on this thread until the guard is dropped.
pub(super) fn enter_lowering(l: Lowering) -> EnteredLowering {
    EnteredLowering(LOWERING.replace(l))
}

/// The lowering details of the program being emitted on this thread.
pub(super) fn current_lowering() -> Lowering {
    LOWERING.get()
}

/// First 64 bits (big-endian) of the BLAKE3 hash of `c.raw` (`0` for empty synthetic containers).
pub(super) fn hash(c: &Container) -> u64 {
    if c.raw.is_empty() {
        return 0;
    }
    let h = blake3::hash(c.raw);
    u64::from_be_bytes(h.as_bytes()[..8].try_into().expect("8 bytes"))
}

/// The wave32 form rule for `c`, if any.
pub(super) fn rule(c: &Container) -> Option<Rule> {
    let h = hash(c);
    WHOLE.iter().find(|e| e.0 == h).map(|e| e.1)
}

/// Whether `c` is in [`IDLE_LDS_READS`].
pub(super) fn idle_lds_reads(c: &Container) -> bool {
    IDLE_LDS_READS.contains(&hash(c))
}

/// Whether `c` is in [`STRIPPED_GONE`].
pub(super) fn stripped_gone(c: &Container) -> bool {
    STRIPPED_GONE.contains(&hash(c))
}

/// The lowering details for `c`.
pub(super) fn lowering(c: &Container) -> Lowering {
    let h = hash(c);
    Lowering {
        alike: ALIKE.contains(&h),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Duplicate-hash guard across all `by_hash` tables (from upstream #1691).
    #[test]
    fn tables_name_each_program_once() {
        let tables: [(&str, Vec<u64>); 4] = [
            ("WHOLE", WHOLE.iter().map(|e| e.0).collect()),
            ("IDLE_LDS_READS", IDLE_LDS_READS.to_vec()),
            ("ALIKE", ALIKE.to_vec()),
            ("STRIPPED_GONE", STRIPPED_GONE.to_vec()),
        ];
        for (name, table) in tables {
            let mut seen = std::collections::HashSet::new();
            let twice: Vec<String> = table
                .iter()
                .filter(|&&h| !seen.insert(h))
                .map(|h| format!("{h:016x}"))
                .collect();
            assert!(twice.is_empty(), "{name} names {twice:?} more than once");
        }
    }
}
