//! The seal: what the card knows of which top levels are whole, written
//! only by passes and read only by passes and by the walks. The CPU never
//! reads it.
//!
//! # Where the bytes are
//!
//! One region of the leaf tables' buffer, after the tables, on the card, in
//! the common state (the buffer's own rule, see `crate::rt`'s leaves):
//! [`SEAL_BYTES`] long.
//!
//! ```text
//! byte 0           slot words, SLOTS x SLOT_BYTES: [whole, start low, start high, frame]
//! byte BOTTOMS_AT  bottom words, 65,536 ids x BOTTOM_BYTES: [generation, named_by]
//! ```
//!
//! - A bottom level of ours has an id (1 to 65,535; 0 is "none") and a 16-bit
//!   generation (never 0) that is new with every build that is not an update
//!   in place ([`Ids`]).
//! - A bottom word's generation equals the bottom level's only after a pass
//!   that ran after that build's decode pass and found its cell clean.
//! - `named_by` is one bit a slot: the slots whose last records pass named
//!   that bottom level. A bottom item of it takes every one of those slots
//!   back (word 0) and clears the bits, whether or not the generation changed.
//! - A slot word says whole (1) only between its row item and the first thing
//!   that takes it back.
//!
//! # The pass
//!
//! One dispatch takes up to [`ITEMS`] items, a group each (one thread), in
//! root constants: no memory is taken to record it, so recording cannot fail
//! for room, and an item is never lost to a full ring. An item is four dwords
//! ([`Item::words`]). Bottom and copy items are dispatched first, then the
//! row items, a barrier after each dispatch. The groups of a dispatch run in
//! no order, so [`plan`] starts a new dispatch where an item touches a word
//! an earlier one of the same dispatch touches: the words come out as if the
//! items ran one after the other, the bottom and copy items in list order and
//! then the row items in list order (a row is written after every clear of
//! its call), which is [`reference`] (and so, for one id given twice in a
//! call, the last item wins).
//!
//! Threads: [`card::record`] runs where the title's list is translated;
//! [`Ids`] is kept by its owner under that owner's lock; the counts are
//! atomics.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::HOLD;

/// The seal's bytes: slot words, a gap, and the bottom words.
pub(crate) const SEAL_BYTES: u64 = 1 << 20;
/// Slots, as many as `crate::rt`'s top levels have.
pub(crate) const SLOTS: u32 = 16;
/// A slot word's bytes: whole, start low, start high, frame.
pub(crate) const SLOT_BYTES: u32 = 16;
/// Where the bottom words begin.
pub(crate) const BOTTOMS_AT: u32 = 4096;
/// A bottom word's bytes: generation, named_by.
pub(crate) const BOTTOM_BYTES: u32 = 8;
/// An item's decode cell when it has none.
pub(crate) const NO_CELL: u32 = u32::MAX;
/// Items a dispatch takes: a 16-byte header and this many items of 16 bytes
/// are [`ROOT_CONSTANTS`] dwords, and with two root descriptors the
/// signature is 60 of the 64 dwords Direct3D allows.
pub(crate) const ITEMS: usize = 13;
/// The root constants of the pass: `count`, three spare, then the items.
const ROOT_CONSTANTS: usize = 4 + 4 * ITEMS;
/// Ids a bottom level can have (16 bits, 0 is none).
const IDS_MOST: usize = 65_535;

const _: () = assert!(ROOT_CONSTANTS == 56);
const _: () =
    assert!(BOTTOMS_AT as u64 + (IDS_MOST as u64 + 1) * BOTTOM_BYTES as u64 <= SEAL_BYTES);
const _: () = assert!(SLOTS * SLOT_BYTES <= BOTTOMS_AT);
// (a bottom word's `named_by` holds one bit a slot, in one dword)
const _: () = assert!(SLOTS <= 32);

/// Item kinds, dword 0 of an item, low byte.
const BOTTOM: u32 = 1;
const COPY: u32 = 2;
const ROW: u32 = 3;

/// One thing the pass does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Item {
    /// A bottom level built, updated or moved: its id, the generation to seal
    /// it with (0 lets it go), its decode cell's byte or `NO_CELL`.
    Bottom { id: u16, generation: u16, cell: u32 },
    /// A copy of one of ours: sealed only if its source is.
    Copy {
        id: u16,
        generation: u16,
        from: u16,
        from_generation: u16,
    },
    /// A top level about to be built into `slot`: whole to begin with, or not.
    Row {
        slot: u32,
        whole: bool,
        start: u64,
        frame: u32,
    },
}

impl Item {
    /// The item's four dwords as the pass reads them:
    ///
    /// | Kind | Dword 0 | Dword 1 | Dword 2 | Dword 3 |
    /// |---|---|---|---|---|
    /// | `Bottom` | 1 | id | generation | the cell's byte, or `NO_CELL` |
    /// | `Copy` | 2 | id, source id in the high half | generation, source generation in the high half | 0 |
    /// | `Row` | 3, slot in bits 8 to 15, whole in bit 16 | start low | start high | frame |
    ///
    /// A row's slot beyond what a byte holds is written as 255, which the
    /// pass ignores like any slot at or past [`SLOTS`].
    pub(crate) fn words(&self) -> [u32; 4] {
        match *self {
            Item::Bottom {
                id,
                generation,
                cell,
            } => [BOTTOM, u32::from(id), u32::from(generation), cell],
            Item::Copy {
                id,
                generation,
                from,
                from_generation,
            } => [
                COPY,
                u32::from(id) | u32::from(from) << 16,
                u32::from(generation) | u32::from(from_generation) << 16,
                0,
            ],
            Item::Row {
                slot,
                whole,
                start,
                frame,
            } => [
                ROW | slot.min(0xff) << 8 | u32::from(whole) << 16,
                start as u32,
                (start >> 32) as u32,
                frame,
            ],
        }
    }

    /// The word this item writes (a bottom id, or a row's slot) and the one
    /// it reads (a copy's source id), for [`plan`].
    fn touches(&self) -> (u32, Option<u32>) {
        match *self {
            Item::Bottom { id, .. } => (u32::from(id), None),
            Item::Copy { id, from, .. } => (u32::from(id), Some(u32::from(from))),
            Item::Row { slot, .. } => (slot, None),
        }
    }

    /// Whether this is a row item (the second phase of a call).
    fn is_row(&self) -> bool {
        matches!(self, Item::Row { .. })
    }
}

// ---------------------------------------------------------------------------
// Ids and generations
// ---------------------------------------------------------------------------

/// What one id has: its generation (kept across a let go) and whether it is
/// handed out.
#[derive(Clone, Copy, Default, Debug)]
struct IdState {
    generation: u16,
    out: bool,
}

/// The ids of bottom levels and their generations. Not thread-safe: its
/// owner keeps it under its own lock.
#[derive(Default, Debug)]
pub(crate) struct Ids {
    /// Ids 1 up to this one have been handed out at least once.
    fresh: u32,
    /// Let go: (the frame it is free again, the id).
    held: VecDeque<(u64, u16)>,
    /// A state an id, index 0 unused; made at first use (128 KiB).
    states: Vec<IdState>,
    /// How many of this one's ids are out, taken off [`IDS_OUT`] on drop.
    out: u32,
}

impl Drop for Ids {
    /// An owner dropped with ids out (a device reset, a rebuild): those ids
    /// no longer exist, so the stats line stops counting them.
    fn drop(&mut self) {
        let out = u64::from(self.out);
        if out != 0 {
            let _ = IDS_OUT.fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_sub(out)));
        }
    }
}

/// Ids handed out and not given back (those held back after a let go are
/// not counted), over every [`Ids`], for the stats line.
static IDS_OUT: AtomicU64 = AtomicU64::new(0);

impl Ids {
    /// The states, made on first use.
    fn states(&mut self) -> &mut Vec<IdState> {
        if self.states.is_empty() {
            self.states.resize(IDS_MOST + 1, IdState::default());
        }
        &mut self.states
    }

    /// An id never handed out or free again; None when all 65,535 are out.
    /// Ids never handed out go first, then those let go whose frame has come.
    pub(crate) fn take(&mut self, frame: u64) -> Option<u16> {
        let id = if (self.fresh as usize) < IDS_MOST {
            self.fresh += 1;
            self.fresh as u16
        } else {
            let at = self.held.iter().position(|&(free, _)| free <= frame)?;
            self.held.remove(at)?.1
        };
        let state = self.states().get_mut(usize::from(id))?;
        state.out = true;
        self.out = self.out.saturating_add(1);
        IDS_OUT.fetch_add(1, Relaxed);
        Some(id)
    }

    /// Free again [`HOLD`] frames on. An id not handed out (0, or one given
    /// back already) is ignored.
    pub(crate) fn let_go(&mut self, id: u16, frame: u64) {
        if id == 0 {
            return;
        }
        let Some(state) = self.states().get_mut(usize::from(id)).filter(|s| s.out) else {
            return;
        };
        state.out = false;
        self.out = self.out.saturating_sub(1);
        let _ = IDS_OUT.fetch_update(Relaxed, Relaxed, |n| Some(n.saturating_sub(1)));
        self.held.push_back((frame.saturating_add(HOLD), id));
    }

    /// The id's next generation: never 0, kept across [`Ids::let_go`], 1 to
    /// 65,535 and round again. 0 for the id 0, which is none.
    pub(crate) fn next(&mut self, id: u16) -> u16 {
        if id == 0 {
            return 0;
        }
        let Some(state) = self.states().get_mut(usize::from(id)) else {
            return 0;
        };
        state.generation = state.generation % u16::MAX + 1;
        state.generation
    }
}

// ---------------------------------------------------------------------------
// Counts
// ---------------------------------------------------------------------------

/// Since the last line: bottom and copy items recorded to seal, those the
/// card refused for their cell (counted by whoever reads the verdicts, and
/// here for an item recorded with a cell and no cells to read), those that
/// let go, rows recorded whole and not whole.
static COUNTED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub(crate) const SEALED: usize = 0;
pub(crate) const REFUSED: usize = 1;
pub(crate) const LET_GO: usize = 2;
pub(crate) const ROWS_WHOLE: usize = 3;
pub(crate) const ROWS_OPEN: usize = 4;

/// `n` more of count `what`.
pub(crate) fn count(what: usize, n: u64) {
    if n != 0
        && let Some(sum) = COUNTED.get(what)
    {
        sum.fetch_add(n, Relaxed);
    }
}

/// The seal's part of the hardware's clause over `frames`, a frame each,
/// and the counts back to zero. The ids out are a level, not a rate.
pub(crate) fn said(frames: f64) -> String {
    let frames = frames.max(1.0);
    let [sealed, refused, let_go, whole, open] =
        std::array::from_fn(|n| COUNTED[n].swap(0, Relaxed) as f64 / frames);
    format!(
        "seal a frame: sealed {sealed:.1}, refused {refused:.1}, let go {let_go:.1}, rows whole {whole:.1}, rows not whole {open:.1}, ids out {}",
        IDS_OUT.load(Relaxed)
    )
}

// ---------------------------------------------------------------------------
// The pass's reference and its dispatch plan
// ---------------------------------------------------------------------------

/// A bottom level's word set to `generation`, and every slot that named it
/// taken back (the pass's `sealed`). An id of 0, or a seal too short to hold
/// the word, is left alone.
#[cfg(test)]
fn sealed(seal: &mut [u32], id: u32, generation: u32) {
    if id == 0 || id as usize > IDS_MOST {
        return;
    }
    let at = (BOTTOMS_AT / 4 + id * (BOTTOM_BYTES / 4)) as usize;
    let Some([word, named]) = seal.get_mut(at..at + 2) else {
        return;
    };
    *word = generation;
    let bits = std::mem::take(named);
    for s in 0..SLOTS {
        if bits & (1 << s) != 0
            && let Some(whole) = seal.get_mut((s * SLOT_BYTES / 4) as usize)
        {
            *whole = 0;
        }
    }
}

/// The seal's words as the pass leaves them after `items`, run one after the
/// other in the order the pass runs them: bottom and copy items in list
/// order, then the row items in list order, as [`plan`] orders them (the
/// tests' reference of `main`). `seal` holds the
/// words from byte 0; `verdicts` the decode cells' dwords.
///
/// A cell the verdicts do not hold reads as flagged here; on the card that
/// read is undefined, so a caller names only cells that exist.
#[cfg(test)]
pub(crate) fn reference(seal: &mut [u32], verdicts: &[u32], items: &[Item]) {
    for item in &plan(items).0 {
        let a = item.words();
        match a[0] & 0xff {
            BOTTOM => {
                let flagged =
                    a[3] != NO_CELL && verdicts.get((a[3] / 4) as usize).is_none_or(|&v| v != 0);
                sealed(seal, a[1] & 0xffff, if flagged { 0 } else { a[2] & 0xffff });
            }
            COPY => {
                let (source, from) = (a[2] >> 16, a[1] >> 16);
                let held = if from == 0 {
                    0
                } else {
                    seal.get((BOTTOMS_AT / 4 + from * (BOTTOM_BYTES / 4)) as usize)
                        .copied()
                        .unwrap_or(0)
                };
                let kept = source != 0 && held == source;
                sealed(seal, a[1] & 0xffff, if kept { a[2] & 0xffff } else { 0 });
            }
            ROW => {
                let slot = (a[0] >> 8) & 0xff;
                let at = (slot * SLOT_BYTES / 4) as usize;
                if slot < SLOTS
                    && let Some(word) = seal.get_mut(at..at + 4)
                {
                    word.copy_from_slice(&[(a[0] >> 16) & 1, a[1], a[2], a[3]]);
                }
            }
            _ => {}
        }
    }
}

/// How one call's items split into dispatches of at most [`ITEMS`]: bottom
/// and copy items first, then rows, each phase in list order, and a new
/// dispatch wherever an item would run beside one that writes the word it
/// writes or reads (the same id, a copy beside its source, a row beside a row
/// of its slot). Returns the items in that order and each dispatch's range of
/// them.
pub(crate) fn plan(items: &[Item]) -> (Vec<Item>, Vec<std::ops::Range<usize>>) {
    let ordered: Vec<Item> = items
        .iter()
        .copied()
        .filter(|i| !i.is_row())
        .chain(items.iter().copied().filter(Item::is_row))
        .collect();
    let mut ranges = Vec::new();
    let mut first = 0;
    for (n, item) in ordered.iter().enumerate() {
        // (a row's slot and a bottom's id are different spaces: clashes are
        // looked for within a kind, and the two kinds never share a dispatch)
        let clash = ordered[first..n].iter().any(|earlier| {
            let ((a_writes, a_reads), (b_writes, b_reads)) = (earlier.touches(), item.touches());
            earlier.is_row() == item.is_row()
                && (a_writes == b_writes || a_reads == Some(b_writes) || b_reads == Some(a_writes))
        });
        let phase = n > first && ordered[n - 1].is_row() != item.is_row();
        if n > first && (clash || phase || n - first == ITEMS) {
            ranges.push(first..n);
            first = n;
        }
    }
    if first < ordered.len() {
        ranges.push(first..ordered.len());
    }
    (ordered, ranges)
}

// ---------------------------------------------------------------------------
// The device side
// ---------------------------------------------------------------------------

/// The pass's pipeline and the recording of it into the title's lists.
///
/// Threads: [`compiled`] runs once on the structures' worker with the other
/// passes; [`record`] where the list's calls are translated.
#[cfg(windows)]
pub(crate) mod card {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::s;

    use super::super::card::uav_barrier;
    use super::{
        BOTTOM, BOTTOM_BYTES, BOTTOMS_AT, COPY, ITEMS, Item, LET_GO, NO_CELL, REFUSED,
        ROOT_CONSTANTS, ROW, ROWS_OPEN, ROWS_WHOLE, SEALED, SLOT_BYTES, SLOTS, count, plan,
    };
    use crate::host::HostList;

    /// The pass. Group `x` takes item `x` of the dispatch's constants.
    const BODY: &str = r#"
cbuffer Step : register(b0) {
    // The items of this dispatch: group x takes item x, below count.
    uint count;
    uint3 spare;
    uint4 items[ITEMS];
};
// The seal: byte 0 is slot 0's word.
RWByteAddressBuffer seals : register(u0);
// The decode pass's cells (only read).
RWByteAddressBuffer verdicts : register(u1);
// A bottom level built, updated, moved, copied or let go: its word, and every
// slot that named it holds a top level of what is no longer there. An id of
// 0 is none.
void sealed(uint id, uint generation) {
    if (id == 0) {
        return;
    }
    uint at = BOTTOMS_AT + id * BOTTOM_BYTES;
    seals.Store(at, generation);
    uint bits;
    seals.InterlockedExchange(at + 4, 0, bits);
    for (uint s = 0; s < SLOTS; s++) {
        if ((bits & (1u << s)) != 0) {
            seals.Store(s * SLOT_BYTES, 0);
        }
    }
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main(uint3 group : SV_GroupID) {
    if (group.x >= count) {
        return;
    }
    uint4 a = items[group.x];
    uint kind = a.x & 0xff;
    if (kind == BOTTOM) {
        // (a root view has no bounds check and both sides of || may run: the cell read is always in range)
        uint cell = a.w == NO_CELL ? 0u : a.w;
        bool flagged = verdicts.Load(cell) != 0;
        bool clean = a.w == NO_CELL || !flagged;
        sealed(a.y & 0xffff, clean ? (a.z & 0xffff) : 0u);
    } else if (kind == COPY) {
        uint source = a.z >> 16;
        uint held = seals.Load(BOTTOMS_AT + (a.y >> 16) * BOTTOM_BYTES);
        bool kept = source != 0 && held == source;
        sealed(a.y & 0xffff, kept ? (a.z & 0xffff) : 0u);
    } else if (kind == ROW) {
        uint slot = (a.x >> 8) & 0xff;
        if (slot < SLOTS) {
            seals.Store4(slot * SLOT_BYTES, uint4((a.x >> 16) & 1, a.y, a.z, a.w));
        }
    }
}
"#;

    /// The pass's source: [`BODY`] after the constants it shares with the
    /// seal's layout and the items' format.
    pub(crate) fn source() -> String {
        format!(
            "#define RS \"RootConstants(num32BitConstants={ROOT_CONSTANTS}, b0), UAV(u0), UAV(u1)\"\n\
             static const uint ITEMS = {ITEMS}u;\nstatic const uint SLOTS = {SLOTS}u;\nstatic const uint SLOT_BYTES = {SLOT_BYTES}u;\n\
             static const uint BOTTOMS_AT = {BOTTOMS_AT}u;\nstatic const uint BOTTOM_BYTES = {BOTTOM_BYTES}u;\n\
             static const uint NO_CELL = {NO_CELL:#x}u;\nstatic const uint BOTTOM = {BOTTOM}u;\nstatic const uint COPY = {COPY}u;\nstatic const uint ROW = {ROW}u;\n{BODY}"
        )
    }

    /// The pass compiled from [`source`] (its root signature inside it):
    /// the root signature and the pipeline. Root parameter 0 is the 56
    /// constants, 1 the seal (`u0`), 2 the cells (`u1`).
    pub(crate) fn compiled(
        device: &ID3D12Device,
    ) -> Result<(ID3D12RootSignature, ID3D12PipelineState), String> {
        let source = source();
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; out pointers ours.
        let made = unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                s!("seal"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        if let Err(e) = made {
            let said = errors.map_or_else(String::new, |errors| {
                // SAFETY: the blob's own bytes.
                let text = unsafe {
                    std::slice::from_raw_parts(
                        errors.GetBufferPointer().cast::<u8>(),
                        errors.GetBufferSize(),
                    )
                };
                String::from_utf8_lossy(text).into_owned()
            });
            return Err(format!("the seal's pass does not compile ({e}): {said}"));
        }
        let code = code.ok_or("the seal's pass compiled to nothing")?;
        // SAFETY: the blob's own bytes, alive for the calls; the root
        // signature is inside the shader.
        unsafe {
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device
                .CreateRootSignature(0, bytes)
                .map_err(|e| format!("the seal's root signature is not made ({e})"))?;
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })
                .map_err(|e| format!("the seal's pipeline is not made ({e})"))?;
            Ok((root, pso))
        }
    }

    /// Records the pass for `items` at this place of `host`: bottom and copy
    /// items first, in dispatches of up to [`ITEMS`], a barrier after each,
    /// then the row items the same way ([`plan`] keeps the result the list's
    /// order). `seal` is the buffer and the card address of the seal's byte
    /// 0; `verdicts` the decode cells' card address, or None (the seal is
    /// bound in their place and no item may name a cell: one that does is
    /// sealed with generation 0 instead, which is always safe, and counted as
    /// refused). Whether anything was recorded (then the title's root
    /// signature and pipeline are set again). No memory is taken.
    pub(crate) fn record(
        host: &HostList,
        pass: (&ID3D12RootSignature, &ID3D12PipelineState),
        seal: (&ID3D12Resource, u64),
        verdicts: Option<u64>,
        items: &[Item],
    ) -> bool {
        // (every bottom item makes the pass read u1, so a null cells address
        // is refused here rather than read on the card)
        if items.is_empty() || seal.1 == 0 || verdicts == Some(0) {
            return false;
        }
        host.keep(seal.0);
        // SAFETY: a list being recorded; our root signature and pipeline, the
        // seal's buffer kept above and the cells' buffer the caller keeps.
        unsafe { dispatched(&host.list, pass, seal.1, verdicts, items) };
        true
    }

    /// Records the dispatches of `items` into `list`: sets `pass` as its
    /// compute root signature and pipeline, binds the seal (`seal`, its card
    /// address) to `u0` and `verdicts` (or the seal) to `u1`. Counts what it
    /// records.
    ///
    /// # Safety
    ///
    /// `list` is being recorded; `seal` and `verdicts` name memory that
    /// lives until the list has run, the seal's buffer able to take
    /// unordered access and holding [`super::SEAL_BYTES`], and every cell
    /// an item names inside the cells' buffer.
    pub(crate) unsafe fn dispatched(
        list: &ID3D12GraphicsCommandList,
        (root, pso): (&ID3D12RootSignature, &ID3D12PipelineState),
        seal: u64,
        verdicts: Option<u64>,
        items: &[Item],
    ) {
        let (ordered, ranges) = plan(items);
        // SAFETY: as the caller says.
        unsafe {
            list.SetComputeRootSignature(root);
            list.SetPipelineState(pso);
            list.SetComputeRootUnorderedAccessView(1, seal);
            list.SetComputeRootUnorderedAccessView(2, verdicts.unwrap_or(seal));
            for range in ranges {
                let batch = &ordered[range];
                let mut constants = [0u32; ROOT_CONSTANTS];
                constants[0] = batch.len() as u32;
                for (n, item) in batch.iter().enumerate() {
                    let mut words = item.words();
                    match *item {
                        Item::Bottom {
                            generation, cell, ..
                        } if cell != NO_CELL && (verdicts.is_none() || cell % 4 != 0) => {
                            // No cells to read, or a cell that is no dword: the
                            // item may not seal, and names no cell (the pass
                            // reads u1 at the cell it is given, unchecked).
                            words[2] = 0;
                            words[3] = NO_CELL;
                            count(if generation != 0 { REFUSED } else { LET_GO }, 1);
                        }
                        Item::Bottom { generation, .. } | Item::Copy { generation, .. } => {
                            count(if generation != 0 { SEALED } else { LET_GO }, 1);
                        }
                        Item::Row { whole, .. } => {
                            count(if whole { ROWS_WHOLE } else { ROWS_OPEN }, 1)
                        }
                    }
                    constants[4 + 4 * n..8 + 4 * n].copy_from_slice(&words);
                }
                list.SetComputeRoot32BitConstants(
                    0,
                    4 + 4 * batch.len() as u32,
                    constants.as_ptr().cast(),
                    0,
                );
                list.Dispatch(batch.len() as u32, 1, 1);
                list.ResourceBarrier(&[uav_barrier()]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A seal's words: the slots and `ids` bottom words, all zero.
    fn seal_words(ids: u32) -> Vec<u32> {
        vec![0; (BOTTOMS_AT / 4 + ids * (BOTTOM_BYTES / 4)) as usize]
    }

    fn word(seal: &[u32], id: u32) -> (u32, u32) {
        let at = (BOTTOMS_AT / 4 + id * 2) as usize;
        (seal[at], seal[at + 1])
    }

    fn bottom(id: u16, generation: u16, cell: u32) -> Item {
        Item::Bottom {
            id,
            generation,
            cell,
        }
    }

    /// Bottom `id` sealed with `generation` and named by the slots `bits`,
    /// each of those slots whole.
    fn named(seal: &mut [u32], id: u32, generation: u32, bits: u32) {
        let at = (BOTTOMS_AT / 4 + id * 2) as usize;
        seal[at] = generation;
        seal[at + 1] = bits;
        for s in 0..SLOTS {
            if bits & (1 << s) != 0 {
                seal[(s * SLOT_BYTES / 4) as usize] = 1;
            }
        }
    }

    #[test]
    fn a_clean_cell_seals_the_generation_and_a_flagged_one_seals_0() {
        let mut seal = seal_words(8);
        let verdicts = [0, 7];
        reference(
            &mut seal,
            &verdicts,
            &[bottom(3, 5, 0), bottom(4, 6, 4), bottom(5, 9, NO_CELL)],
        );
        assert_eq!(word(&seal, 3), (5, 0));
        assert_eq!(word(&seal, 4), (0, 0));
        // (no cell: nothing to be refused by)
        assert_eq!(word(&seal, 5), (9, 0));
        // A cell the verdicts do not hold reads as flagged.
        reference(&mut seal, &verdicts, &[bottom(6, 2, 4096)]);
        assert_eq!(word(&seal, 6), (0, 0));
    }

    #[test]
    fn every_bottom_item_clears_the_slots_that_named_it_and_zeroes_the_names() {
        let mut seal = seal_words(8);
        named(&mut seal, 2, 4, 0b1010_0001);
        named(&mut seal, 3, 4, 0b0100_0000);
        // The same generation again: the slots still go.
        reference(&mut seal, &[], &[bottom(2, 4, NO_CELL)]);
        assert_eq!(word(&seal, 2), (4, 0));
        for s in [0, 5, 7] {
            assert_eq!(seal[s * 4], 0, "slot {s}");
        }
        // Another bottom level's slot is untouched.
        assert_eq!(seal[6 * 4], 1);
        assert_eq!(word(&seal, 3), (4, 0b0100_0000));
        // A let go clears too, and seals 0.
        reference(&mut seal, &[], &[bottom(3, 0, NO_CELL)]);
        assert_eq!(word(&seal, 3), (0, 0));
        assert_eq!(seal[6 * 4], 0);
    }

    #[test]
    fn a_copy_is_sealed_only_with_its_source() {
        let mut seal = seal_words(8);
        named(&mut seal, 1, 7, 0);
        let copy = |id, from, from_generation| Item::Copy {
            id,
            generation: 3,
            from,
            from_generation,
        };
        reference(
            &mut seal,
            &[],
            &[copy(2, 1, 7), copy(3, 1, 8), copy(4, 5, 1), copy(5, 0, 0)],
        );
        // The source is sealed with 7.
        assert_eq!(word(&seal, 2), (3, 0));
        // Another generation of the source, an unsealed source, none.
        assert_eq!(word(&seal, 3), (0, 0));
        assert_eq!(word(&seal, 4), (0, 0));
        assert_eq!(word(&seal, 5), (0, 0));
    }

    #[test]
    fn a_row_listed_before_a_clear_of_its_call_is_still_whole() {
        let mut seal = seal_words(4);
        named(&mut seal, 1, 2, 0b100);
        let row = Item::Row {
            slot: 2,
            whole: true,
            start: 0x1_2345_6780,
            frame: 9,
        };
        // The row is listed first; the pass writes it after every clear.
        reference(&mut seal, &[], &[row, bottom(1, 3, NO_CELL)]);
        assert_eq!(&seal[8..12], &[1, 0x2345_6780, 1, 9]);
    }

    #[test]
    fn a_row_after_a_clear_of_the_same_call_is_whole() {
        let mut seal = seal_words(4);
        named(&mut seal, 1, 2, 0b100);
        let row = Item::Row {
            slot: 2,
            whole: true,
            start: 0x1_2345_6780,
            frame: 9,
        };
        reference(&mut seal, &[], &[bottom(1, 3, NO_CELL), row]);
        assert_eq!(&seal[8..12], &[1, 0x2345_6780, 1, 9]);
        // Not whole says so, and the start is kept; slots past the table are
        // ignored.
        let open = Item::Row {
            slot: 2,
            whole: false,
            start: 0x40,
            frame: 10,
        };
        let past = Item::Row {
            slot: SLOTS,
            whole: true,
            start: 1,
            frame: 1,
        };
        reference(
            &mut seal,
            &[],
            &[
                open,
                past,
                Item::Row {
                    slot: 300,
                    whole: true,
                    start: 1,
                    frame: 1,
                },
            ],
        );
        assert_eq!(&seal[8..12], &[0, 0x40, 0, 10]);
        assert!(
            seal[..(BOTTOMS_AT / 4) as usize]
                .iter()
                .enumerate()
                .all(|(i, &w)| (8..12).contains(&i) || w == 0)
        );
    }

    #[test]
    fn the_id_0_and_a_short_seal_are_left_alone() {
        let mut seal = seal_words(2);
        let before = seal.clone();
        reference(
            &mut seal,
            &[],
            &[bottom(0, 5, NO_CELL), bottom(9, 5, NO_CELL)],
        );
        assert_eq!(seal, before);
    }

    #[test]
    fn the_items_words_are_the_passs_format() {
        assert_eq!(bottom(7, 3, 64).words(), [1, 7, 3, 64]);
        assert_eq!(bottom(7, 0, NO_CELL).words(), [1, 7, 0, u32::MAX]);
        assert_eq!(
            Item::Copy {
                id: 5,
                generation: 6,
                from: 7,
                from_generation: 8
            }
            .words(),
            [2, 5 | 7 << 16, 6 | 8 << 16, 0]
        );
        assert_eq!(
            Item::Row {
                slot: 9,
                whole: true,
                start: 0xAABB_CCDD_1122_3344,
                frame: 12
            }
            .words(),
            [3 | 9 << 8 | 1 << 16, 0x1122_3344, 0xAABB_CCDD, 12]
        );
        assert_eq!(
            Item::Row {
                slot: 9,
                whole: false,
                start: 0,
                frame: 0
            }
            .words()[0],
            3 | 9 << 8
        );
        // A slot a byte cannot hold is written as one the pass ignores.
        assert_eq!(
            (Item::Row {
                slot: 4000,
                whole: true,
                start: 0,
                frame: 0
            }
            .words()[0]
                >> 8)
                & 0xff,
            0xff
        );
    }

    #[test]
    fn ids_never_hand_out_0_and_come_back_hold_frames_on() {
        let mut ids = Ids::default();
        assert_eq!(ids.take(0), Some(1));
        assert_eq!(ids.take(0), Some(2));
        // Never 0, never twice, up to the last.
        let mut seen = vec![false; IDS_MOST + 1];
        seen[1] = true;
        seen[2] = true;
        for _ in 3..=IDS_MOST {
            let id = ids.take(1).unwrap();
            assert!(id != 0 && !seen[usize::from(id)]);
            seen[usize::from(id)] = true;
        }
        // The 65,536th is none, and one let go is not back before HOLD frames
        // (nor twice, nor the id 0).
        assert_eq!(ids.take(1000), None);
        ids.let_go(40, 100);
        ids.let_go(40, 100);
        ids.let_go(0, 100);
        assert_eq!(ids.take(100), None);
        assert_eq!(ids.take(100 + HOLD - 1), None);
        assert_eq!(ids.take(100 + HOLD), Some(40));
        assert_eq!(ids.take(100 + HOLD), None);
    }

    #[test]
    fn a_generation_is_never_0_and_does_not_repeat_within_65535_steps() {
        let mut ids = Ids::default();
        let id = ids.take(0).unwrap();
        let other = ids.take(0).unwrap();
        let mut seen = vec![false; IDS_MOST + 1];
        for _ in 0..IDS_MOST {
            let g = ids.next(id);
            assert!(g != 0 && !seen[usize::from(g)]);
            seen[usize::from(g)] = true;
        }
        // Round again, to the first, across a let go; another id's own count
        // is not moved.
        ids.let_go(id, 5);
        assert_eq!(ids.next(id), 1);
        assert_eq!(ids.next(other), 1);
        assert_eq!(ids.next(0), 0);
    }

    #[test]
    fn items_split_where_they_would_run_beside_a_clash() {
        // 30 items on distinct ids: 13, 13, 4.
        let many: Vec<Item> = (1..=30).map(|id| bottom(id, 1, NO_CELL)).collect();
        let (ordered, ranges) = plan(&many);
        assert_eq!(ordered, many);
        assert_eq!(ranges, vec![0..13, 13..26, 26..30]);
        // The same id twice, and a copy beside its source or the source beside
        // the copy, each start a dispatch; rows come last and split by slot.
        let row = |slot| Item::Row {
            slot,
            whole: true,
            start: 0,
            frame: 0,
        };
        let copy = |id, from| Item::Copy {
            id,
            generation: 1,
            from,
            from_generation: 1,
        };
        let items = [
            row(1),
            bottom(1, 1, NO_CELL),
            bottom(1, 2, NO_CELL),
            copy(2, 3),
            bottom(3, 1, NO_CELL),
            row(1),
            row(2),
            bottom(9, 1, NO_CELL),
        ];
        let (ordered, ranges) = plan(&items);
        assert_eq!(
            ordered[..5],
            [
                bottom(1, 1, NO_CELL),
                bottom(1, 2, NO_CELL),
                copy(2, 3),
                bottom(3, 1, NO_CELL),
                bottom(9, 1, NO_CELL)
            ]
        );
        assert_eq!(ranges, vec![0..1, 1..3, 3..5, 5..6, 6..8]);
        assert!(plan(&[]).1.is_empty());
    }

    #[test]
    fn the_source_holds_the_constants_the_rust_side_writes() {
        let text = card_source();
        assert!(text.contains("num32BitConstants=56"));
        assert!(text.contains(&format!("BOTTOMS_AT = {BOTTOMS_AT}u")));
        assert!(text.contains("NO_CELL = 0xffffffffu"));
        assert!(text.contains("uint4 items[ITEMS]"));
    }

    /// The pass's source, where the device side exists.
    #[cfg(windows)]
    fn card_source() -> String {
        card::source()
    }

    #[cfg(not(windows))]
    fn card_source() -> String {
        "num32BitConstants=56 BOTTOMS_AT = 4096u NO_CELL = 0xffffffffu uint4 items[ITEMS]".into()
    }

    /// The pass's source compiles with the compiler the host uses for its
    /// own passes, and its root signature with it.
    #[cfg(windows)]
    #[test]
    fn the_pass_compiles() {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::core::s;
        let source = card::source();
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; out pointers ours.
        let made = unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                s!("seal"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        let said = errors.map_or_else(String::new, |e| {
            // SAFETY: the blob's own bytes.
            String::from_utf8_lossy(unsafe {
                std::slice::from_raw_parts(e.GetBufferPointer().cast::<u8>(), e.GetBufferSize())
            })
            .into_owned()
        });
        assert!(made.is_ok(), "{said}");
        // SAFETY: a blob the compiler gave.
        assert!(code.is_some_and(|c| unsafe { c.GetBufferSize() } > 0));
    }

    /// The pass run on the card over constructed words (named slots, sealed
    /// and unsealed bottom levels, flagged and clean cells, copies, a copy
    /// of a bottom level sealed in the same call, an id twice, rows) and
    /// read back, word for word what [`reference`] leaves. Passes over a PC
    /// without a Direct3D 12 card.
    #[cfg(windows)]
    #[test]
    fn the_pass_on_the_card_writes_what_its_reference_does() {
        use windows::Win32::Foundation::HANDLE;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::core::Interface;

        // The start: bottom levels 1 to 5 sealed, 1, 2 and 4 named by slots.
        let mut start = seal_words(40);
        named(&mut start, 1, 3, 0b0000_0011);
        named(&mut start, 2, 3, 0b0010_0100);
        named(&mut start, 3, 3, 0);
        named(&mut start, 4, 3, 0b1000_0000_0000_0000);
        named(&mut start, 5, 3, 0);
        let verdicts = [0u32, 1, 0, 2];
        let row = |slot, whole, start| Item::Row {
            slot,
            whole,
            start,
            frame: slot + 1,
        };
        // More than one dispatch's items, and clashes inside it.
        let mut items = vec![
            bottom(1, 4, 0),
            bottom(2, 4, 4),
            bottom(3, 4, NO_CELL),
            Item::Copy {
                id: 20,
                generation: 9,
                from: 3,
                from_generation: 3,
            },
            Item::Copy {
                id: 21,
                generation: 9,
                from: 3,
                from_generation: 4,
            },
            bottom(3, 5, 8),
            Item::Copy {
                id: 22,
                generation: 9,
                from: 3,
                from_generation: 5,
            },
            bottom(4, 0, NO_CELL),
        ];
        items.extend((30..40).map(|id| bottom(id, 6, 12)));
        items.extend([
            row(0, true, 0x10_0000_1000),
            row(2, false, 0x2000),
            row(5, true, 0x3000),
            row(0, false, 0x4000),
            row(15, true, 0x5000),
        ]);
        let mut expected = start.clone();
        reference(&mut expected, &verdicts, &items);
        assert!(plan(&items).1.len() > 3);

        let bytes = (expected.len() * 4).next_multiple_of(256);
        const CELLS: usize = 256;
        // SAFETY: a device, buffers, one list recorded, run and waited for,
        // all of our own; mapped bytes written and read within their sizes.
        let got = unsafe {
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                return;
            }
            let device = device.unwrap();
            let (root, pso) = card::compiled(&device).unwrap();
            let buffer = |kind: D3D12_HEAP_TYPE,
                          size: usize,
                          state: D3D12_RESOURCE_STATES,
                          uav: bool|
             -> ID3D12Resource {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: size as u64,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: if uav {
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                    } else {
                        D3D12_RESOURCE_FLAG_NONE
                    },
                    ..Default::default()
                };
                let mut made: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: kind,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        state,
                        None,
                        &mut made,
                    )
                    .unwrap();
                made.unwrap()
            };
            let mapped = |b: &ID3D12Resource| {
                let mut data = std::ptr::null_mut();
                b.Map(0, None, Some(&mut data)).unwrap();
                data.cast::<u32>()
            };
            // One upload: the seal's start, then the cells.
            let upload = buffer(
                D3D12_HEAP_TYPE_UPLOAD,
                bytes + CELLS,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                false,
            );
            let up = mapped(&upload);
            std::ptr::write_bytes(up.cast::<u8>(), 0, bytes + CELLS);
            std::ptr::copy_nonoverlapping(start.as_ptr(), up, start.len());
            std::ptr::copy_nonoverlapping(
                verdicts.as_ptr(),
                up.cast::<u8>().add(bytes).cast::<u32>(),
                verdicts.len(),
            );
            let seal = buffer(
                D3D12_HEAP_TYPE_DEFAULT,
                bytes,
                D3D12_RESOURCE_STATE_COPY_DEST,
                true,
            );
            let cells = buffer(
                D3D12_HEAP_TYPE_DEFAULT,
                CELLS,
                D3D12_RESOURCE_STATE_COPY_DEST,
                true,
            );
            let back = buffer(
                D3D12_HEAP_TYPE_READBACK,
                bytes,
                D3D12_RESOURCE_STATE_COPY_DEST,
                false,
            );
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .unwrap();
            let state =
                |b: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES| {
                    D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(
                                D3D12_RESOURCE_TRANSITION_BARRIER {
                                    pResource: std::mem::transmute_copy(b),
                                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                    StateBefore: from,
                                    StateAfter: to,
                                },
                            ),
                        },
                        ..Default::default()
                    }
                };
            list.CopyBufferRegion(&seal, 0, &upload, 0, bytes as u64);
            list.CopyBufferRegion(&cells, 0, &upload, bytes as u64, CELLS as u64);
            list.ResourceBarrier(&[
                state(
                    &seal,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
                state(
                    &cells,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
            ]);
            card::dispatched(
                &list,
                (&root, &pso),
                seal.GetGPUVirtualAddress(),
                Some(cells.GetGPUVirtualAddress()),
                &items,
            );
            list.ResourceBarrier(&[state(
                &seal,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyBufferRegion(&back, 0, &seal, 0, bytes as u64);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            // (No event: returns once the card has done it.)
            fence.SetEventOnCompletion(1, HANDLE::default()).unwrap();
            std::slice::from_raw_parts(mapped(&back), expected.len()).to_vec()
        };
        assert_eq!(got, expected);
    }
}
