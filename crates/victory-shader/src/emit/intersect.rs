//! The console's ray-tracing node test, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`, as inline DXIL: the host has no instruction
//! that tests one ray against one node of the title's own structures.
//!
//! [`crate::bvh`] says what the instruction computes and is the reference:
//! the code made here does the same float operations in the same order
//! (DXIL float operations carry no fast-math flags, so the host may not
//! reorder or fuse them), and the tests in `intersect_tests.rs` run it on
//! the card against the reference.
//!
//! The title's nodes are in title memory, named by address: they are read
//! through the host's copies of title memory ([`Lower::memory`]), one look
//! in its directory per node (a second one only for a 128-byte box node
//! that ends a 64 KiB page, [`Lower::bvh_second_words`]).
//!
//! Shape of the code, under the instruction's lane guard:
//!
//! ```text
//! kind = pointer & 7
//! box (4, 5):  4 child pointers; 24 box floats (kind 5) or 24 halves widened (kind 4);
//!              four slab tests; the sorting network
//! triangle (0-3): the id dword, three vertices at the bytes it names; the watertight test
//! other (6, 7): all ones (-1, as the hardware returns)
//! ```
//!
//! Each lane reads only the dwords its node's kind needs: 28 for a 32-bit
//! box node, 16 for a 16-bit one, 10 for a triangle.
//!
//! # Walks that ask the card's ray tracing cores
//!
//! With the host's hardware walks on (`lower.rs` `set_host_ray_query`) and
//! the program's walks recognised ([`super::super::walks`]), a node test of
//! a walk first asks where along its ray the walk may begin:
//!
//! ```text
//! node in a top level the host mirrors (slot table row k)?  world test
//!   k is the slot this walk traced, with this ray, and no miss short of
//!   the extent: nothing to do; else trace slot k's DXR structure with the
//!   ray (FORCE_OPAQUE, every instance) and keep k and from = hw_start(t)
//!   of a triangle hit, 0 otherwise
//! no row holds the walk's root, or the ray cannot be traced: the walk is
//!   marked unassisted (from = 0); outside check mode the rows are read
//!   once a walk, so its later node tests, the bottom levels' too, read
//!   only the lane's slot and `from`
//! boxes: entered only by a ray still in them at `from` or past it; none
//!   at all in a walk whose trace missed (`guide.rs`, on and check guided)
//! triangles: the title's test, untouched
//! ```
//!
//! `from` is below the nearest hit the card found ([`bvh::hw_start`]) and
//! the card hits wherever the console's test does inside a mesh, so every
//! box holding a hit of the title's is still entered, in the same order,
//! and the walk ends on the title's own hit. Only a hit is a bound: on a
//! mesh's outer border, exactly on it, the card misses rays the console
//! counts as hits (`rayquery_tests.rs`), so a miss of the card's leaves the
//! walk as it was. Within one walk the distance along the ray is the same
//! in every space (an instance's ray is the world ray put through an affine
//! transform, its direction not made unit), so a bottom level's boxes are
//! tested from the same `from`; the walk's resets (`lower.rs`) let it go
//! where a lane starts a new walk.
//!
//! In [`RAY_QUERY_ON`] and [`RAY_QUERY_CHECK_GUIDED`] a miss of the card's
//! also ends the walk: the lane is told so (`walk_guide`), and each of its
//! box tests then enters no child, so the title's walk stops at its root
//! (`guide.rs` says why that holds, and the one case where it does not).
//! In the same modes a lane walk whose trace hit a triangle is guided
//! (`guide.rs`): its root's box test hands the title the instance the
//! card's hit is in, the bottom level's root hands it the leaf, and once
//! the title's own hit is in, the root, come back to, ends the walk.
//!
//! # Walks the card drives
//!
//! In the native modes ([`RAY_QUERY_NATIVE`], [`RAY_QUERY_NATIVE_CARD`] and
//! [`RAY_QUERY_CHECK_NATIVE`]) a lane walk is not asked where to begin but
//! driven: its first box test traces once with every triangle a candidate, and
//! its box tests then hand the title the instance and leaf of each candidate in
//! turn, so that the title's own loop decides what is hit (`native.rs`, with
//! [`bvh::native_box`] as its reference). A wave walk keeps what the guided
//! modes give it, and is traced only where the seal says its slot is whole.
//!
//! # Check mode
//!
//! With the host's walks in check mode (`RAY_QUERY_CHECK`) the walks trace
//! as above but never begin past the origin, and count, per program, into
//! the counts buffer (`shader.rs` `rt_count`, [`Lower::hw_count`]): the
//! traces, those that missed and those the veto ended; the title's own
//! triangle hits in the walks, those nearer than the bound the walk would
//! have been given (which must be none) and those in a walk whose trace
//! missed; walks that found no slot; and traces of another slot within one
//! walk (which the resets rest on never happening). Each count is added up
//! over the wave and added once a wave. Check guided (`RAY_QUERY_CHECK_GUIDED`)
//! counts the same, and besides counts its guided lane walks against the
//! title's whole walk, which they go on as once done (`guide.rs`, "Check
//! guided").

use super::{Attr, Bin, Cast, Fields, Inst, Lower, Operand, Reg, Term, V, Why, flags, pred};
use super::super::shader::{
    Query, QueryVector, RT_COUNT_BYTES, RT_LEAF_VIEW, RT_ROW_BYTES, RT_SLOTS, RayDesc, SLOT_RT_COUNTS, SLOT_RT_TABLE, USER_RT_COUNTS,
    USER_RT_VIEWS, candidate, committed, ray_flags, rt_count,
};
use super::super::walks::Shape;
use crate::bvh;
use crate::native::RootType;
use crate::resource::{BvhNodes, Site};

/// What a walk's trace tells it, and the box test that heeds it: a child
/// of this module so it reaches the node test's own pieces.
#[path = "guide.rs"]
mod guide;

/// The lane walk the card drives, one candidate at a time (`native.rs`): a
/// child of this module for the same reason.
#[path = "native.rs"]
mod native;
#[cfg(test)]
pub(in crate::emit) use native::{TEST_MASKS, TEST_PLACES_AT, TEST_SEAL_AT};

/// The slot a lane's walk is marked with once it is known to run without a
/// trace (-2: neither a slot's number nor -1, none traced): its first node
/// test, at the top level's root, found no row, or its ray could not be
/// traced. Outside check mode its later node tests then skip the rows, the
/// bottom levels' too; in check mode it is counted once as run without a
/// slot.
const UNASSISTED: u32 = -2i32 as u32;

/// [`set_host_ray_query`]: the title's walks stay the console's node tests
/// in shader arithmetic, on the trees its own builder makes.
pub const RAY_QUERY_OFF: u32 = 0;
/// [`set_host_ray_query`]: the walks the lowering recognises ask the card's
/// ray tracing cores (inline RayQuery on the host's DXR mirror of the
/// title's structures, `shader.rs` `SLOT_RT_TABLE`) where to begin, and
/// the title's own walk settles the rest; a walk whose trace hit nothing
/// ends at once, and a lane walk whose trace hit a triangle is handed the
/// title's instance and leaf of the hit and ends once its own hit is in
/// (`guide.rs`).
pub const RAY_QUERY_ON: u32 = 1;
/// [`set_host_ray_query`]: as [`RAY_QUERY_ON`], and the walks count, into
/// `shader.rs` `SLOT_RT_COUNTS`, how often the hardware's answer was used
/// and how often the title's own walk went past it (which must never be).
pub const RAY_QUERY_CHECK: u32 = 2;
/// [`set_host_ray_query`]: the hardware's bound alone, exactly as
/// [`RAY_QUERY_ON`] was before a walk could end on the card's miss or be
/// guided to the title's leaf: one trace a walk gives where its boxes begin,
/// and the title's own walk runs from the root down to its hit. Kept so a
/// run can be measured against the build the bound first shipped in.
pub const RAY_QUERY_BOUND: u32 = 3;
/// [`set_host_ray_query`]: [`RAY_QUERY_CHECK`]'s counts of the bound, with
/// the walks shaped as in [`RAY_QUERY_ON`] beside them, so a run proves the
/// walks the card ends or guides answer as the title's full walk does.
pub const RAY_QUERY_CHECK_GUIDED: u32 = 4;
/// [`set_host_ray_query`] (`VICTORY_RT_HW=native`): the lane walks are driven
/// by the card (`native.rs`): a second ray query with every triangle a
/// candidate, each handed to the title's own loop as its instance and leaf
/// by scripting the answers of its box tests, so the title's own mask test,
/// transform, culling, opacity rule and commit decide, and no lane tests a
/// box of the title's tree. Wave walks keep the miss end and the bound.
pub const RAY_QUERY_NATIVE: u32 = 5;
/// [`set_host_ray_query`] (`VICTORY_RT_HW=native-card`): as
/// [`RAY_QUERY_NATIVE`], the handed leaf's triangle answer made from the
/// card's distance, barycentrics and face instead of the title's own test.
pub const RAY_QUERY_NATIVE_CARD: u32 = 6;
/// [`set_host_ray_query`] (`VICTORY_RT_HW=check-native`): as
/// [`RAY_QUERY_NATIVE`], then the title's whole walk runs behind the driven
/// one, and both are counted (`shader.rs` `rt_count` from `NATIVE` on). Slow.
pub const RAY_QUERY_CHECK_NATIVE: u32 = 7;
/// Or'ed into a native mode ([`RAY_QUERY_NATIVE`] to
/// [`RAY_QUERY_CHECK_NATIVE`]): the trace uses the walk's own instance mask
/// where one is recognised (`VICTORY_RT_HW_MASK=1`).
pub const RAY_QUERY_MASKED: u32 = 0x100;
/// Or'ed into a native mode ([`RAY_QUERY_NATIVE`] to
/// [`RAY_QUERY_CHECK_NATIVE`]), beside [`RAY_QUERY_MASKED`] or alone: the
/// resolve finds the title's instance node of a candidate by the table of
/// places the host fills on the card, not at the candidate's own index
/// (`VICTORY_RT_HW_PLACES=1`, `guide.rs` `hw_resolve`).
pub const RAY_QUERY_PLACES: u32 = 0x200;

static HOST_RAY_QUERY: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(RAY_QUERY_OFF);

/// Tells the translator whether the title's walks ask the card's ray
/// tracing cores: [`RAY_QUERY_OFF`], [`RAY_QUERY_ON`], [`RAY_QUERY_CHECK`],
/// [`RAY_QUERY_BOUND`], [`RAY_QUERY_CHECK_GUIDED`], [`RAY_QUERY_NATIVE`],
/// [`RAY_QUERY_NATIVE_CARD`] or [`RAY_QUERY_CHECK_NATIVE`] (a native one with
/// [`RAY_QUERY_MASKED`] or'ed in). The host says so once
/// its device is made: on only
/// with `VICTORY_RT_HW` asked for and the device at raytracing tier 1.1.
/// Any other value is taken as off. Part of the translation: the shader
/// cache keys on it ([`super::host_settings`]).
pub fn set_host_ray_query(mode: u32) {
    HOST_RAY_QUERY.store(ray_query_mode(mode), std::sync::atomic::Ordering::Relaxed);
}

/// The mode [`set_host_ray_query`] keeps for `word`: itself when it is one
/// of the eight, or a native one with [`RAY_QUERY_MASKED`] or
/// [`RAY_QUERY_PLACES`] (or both) or'ed in, else [`RAY_QUERY_OFF`]. Pure, for
/// testing.
pub(crate) fn ray_query_mode(word: u32) -> u32 {
    let (mode, flags) = (word & 0xFF, word & !0xFF);
    if mode > RAY_QUERY_CHECK_NATIVE {
        return RAY_QUERY_OFF;
    }
    if flags == 0 {
        return mode;
    }
    if flags & !(RAY_QUERY_MASKED | RAY_QUERY_PLACES) == 0 && mode >= RAY_QUERY_NATIVE { word } else { RAY_QUERY_OFF }
}

/// The mode of a host word without its flags ([`RAY_QUERY_MASKED`],
/// [`RAY_QUERY_PLACES`]).
pub(in crate::emit) fn base(mode: u32) -> u32 {
    mode & 0xFF
}

/// Whether the host word is one of the native modes ([`RAY_QUERY_NATIVE`],
/// [`RAY_QUERY_NATIVE_CARD`], [`RAY_QUERY_CHECK_NATIVE`]), flags or none.
pub(in crate::emit) fn native(mode: u32) -> bool {
    (RAY_QUERY_NATIVE..=RAY_QUERY_CHECK_NATIVE).contains(&base(mode))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`host_ray_query`], for its thread only.
    pub(crate) static TEST_RAY_QUERY: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Whether the walks ask the card's ray tracing cores on this host
/// ([`set_host_ray_query`]).
pub(crate) fn host_ray_query() -> u32 {
    #[cfg(test)]
    if let Some(mode) = TEST_RAY_QUERY.get() {
        return mode;
    }
    HOST_RAY_QUERY.load(std::sync::atomic::Ordering::Relaxed)
}

/// A program whose walks ask the card's ray tracing cores
/// ([`super::super::walks`]): the walks, where lanes start them, and what the
/// lowering made for them in the entry block.
pub(super) struct HardwareWalks<'a> {
    pub(super) walks: &'a super::super::walks::Walks,
    /// The IR blocks at whose end a lane starts a new walk (every walk's
    /// resets): what it knew of the last trace is let go there.
    pub(super) resets: crate::structure::Set<usize>,
    /// The host's check modes ([`RAY_QUERY_CHECK`] and
    /// [`RAY_QUERY_CHECK_GUIDED`]): the walks trace as in [`RAY_QUERY_ON`]
    /// but never begin past the ray's origin, and count the bound.
    pub(super) check: bool,
    /// [`RAY_QUERY_ON`] and [`RAY_QUERY_CHECK_GUIDED`]: a walk whose trace
    /// hit nothing enters no box (`guide.rs`, [`ends_on_miss`]).
    pub(super) miss_end: bool,
    /// [`RAY_QUERY_ON`] and [`RAY_QUERY_CHECK_GUIDED`]: a lane walk whose
    /// trace hit a triangle is guided to the title's instance and leaf
    /// (`guide.rs`, [`guides_to_leaves`]); wave walks are not.
    pub(super) guide: bool,
    /// The native modes ([`native`]): lane walks are driven by the card
    /// (`native.rs`), wave walks read the seal before they trace.
    pub(super) native: bool,
    /// [`RAY_QUERY_NATIVE_CARD`]: the handed leaf's answer is the card's.
    pub(super) card: bool,
    /// [`RAY_QUERY_MASKED`] is or'ed into the host word: a driven walk's trace
    /// uses the walk's own instance mask where one is recognised
    /// ([`super::super::walks::WalkMask`], `native.rs` `nat_mask`).
    pub(super) masked: bool,
    /// [`RAY_QUERY_PLACES`] is or'ed into the host word: the resolve takes the
    /// title's instance node of a candidate from the table of places
    /// (`native.rs` `nat_advance`).
    pub(super) places: bool,
    /// Made in the entry block before the first IR block is lowered.
    pub(super) made: Option<HardwareMade>,
}

impl<'a> HardwareWalks<'a> {
    /// The recognised `walks` of a program, lowered for the host's ray
    /// query `mode` ([`set_host_ray_query`]): every mode but off traces,
    /// the two check modes count the bound, and on and check guided end a
    /// walk on the card's miss. [`RAY_QUERY_BOUND`] is the bound alone.
    pub(super) fn new(walks: &'a super::super::walks::Walks, word: u32) -> Self {
        // (the flags of the word do not change the modes compared below)
        let mode = base(word);
        HardwareWalks {
            walks,
            // (a lane starts a new walk at the end of each of these blocks)
            resets: walks.nests.iter().flat_map(|n| n.resets.iter().copied()).collect(),
            check: counts_bound(mode),
            miss_end: ends_on_miss(mode),
            guide: guides_to_leaves(mode),
            native: native(word),
            card: mode == RAY_QUERY_NATIVE_CARD,
            masked: native(word) && word & RAY_QUERY_MASKED != 0,
            places: native(word) && word & RAY_QUERY_PLACES != 0,
            made: None,
        }
    }
}

/// Whether walks lowered for the host's `mode` count the bound into the
/// counts buffer: the three check modes, and no other. Pure, for testing.
pub(crate) fn counts_bound(mode: u32) -> bool {
    let mode = base(mode);
    mode == RAY_QUERY_CHECK || mode == RAY_QUERY_CHECK_GUIDED || mode == RAY_QUERY_CHECK_NATIVE
}

/// Whether walks lowered for the host's `mode` end where the card's trace
/// hit nothing (`guide.rs`): [`RAY_QUERY_ON`] and [`RAY_QUERY_CHECK_GUIDED`],
/// and the native modes, whose wave walks keep the miss end. Not
/// [`RAY_QUERY_BOUND`], the bound exactly as it first shipped, nor
/// [`RAY_QUERY_CHECK`], whose `ON_MISS` count is the title's hits such an
/// end would lose. Pure, for testing.
pub(in crate::emit) fn ends_on_miss(mode: u32) -> bool {
    let mode = base(mode);
    mode == RAY_QUERY_ON || mode == RAY_QUERY_CHECK_GUIDED || (RAY_QUERY_NATIVE..=RAY_QUERY_CHECK_NATIVE).contains(&mode)
}

/// Whether lane walks lowered for the host's `mode` are guided to the
/// title's instance and leaf the card's trace hit (`guide.rs`): the modes
/// that end a walk on the card's miss ([`ends_on_miss`]), whose guide the
/// guided walk's states share (in the native modes the leaves' view and the
/// guide's variables are made, and the driven walk is made of them). Check
/// guided's walks go on past their end to be counted. Pure, for testing.
pub(in crate::emit) fn guides_to_leaves(mode: u32) -> bool {
    ends_on_miss(mode)
}

/// What the walks asking the hardware share, made in the entry block.
#[derive(Clone, Copy)]
pub(super) struct HardwareMade {
    /// The ray query every walk of the program traces with (FORCE_OPAQUE:
    /// every triangle is committed without a step).
    pub(super) query: V,
    /// The slot table (`shader.rs` `SLOT_RT_TABLE`).
    pub(super) table: V,
    /// The view-heap slot of top-level slot 0's structure (`USER_RT_VIEWS`).
    pub(super) views: V,
    /// Per lane, kept across blocks: the top-level slot the lane's last
    /// trace in this walk was of, -1 for none (an `i32` variable).
    pub(super) slot: V,
    /// Per lane, kept across blocks: where the lane's walk may begin along
    /// its ray, 0 for its origin (an `f32` variable).
    pub(super) from: V,
    /// Per lane, kept across blocks, where a walk ends on the card's miss
    /// ([`HardwareWalks::miss_end`]): what the lane's last trace in this
    /// walk told it, [`bvh::GUIDE_NONE`] or [`bvh::GUIDE_MISS`] (an `i32`
    /// variable). None in the other modes, which declare no such variable.
    pub(super) guide: Option<V>,
    /// Where lane walks are guided ([`HardwareWalks::guide`]): what a
    /// guided walk keeps of its trace's hit. None in the other modes.
    pub(super) guided: Option<HardwareGuide>,
    /// Where lane walks are driven by the card ([`HardwareWalks::native`]):
    /// the query and the state a lane keeps (`native.rs`). None otherwise.
    pub(super) native: Option<HardwareNative>,
    /// In check mode, what the counts need ([`RAY_QUERY_CHECK`]).
    pub(super) check: Option<HardwareCheck>,
}

/// What a lane keeps of a walk the card drives (`native.rs`, `bvh::NAT_*`),
/// made in the entry block beside [`HardwareGuide`], whose `extent`, `root`,
/// `instance`, `root_pointer`, `bottom`, `leaf` and `leaves` it shares: per
/// lane, kept across blocks, private globals like the slot (12 dwords).
#[derive(Clone, Copy)]
pub(super) struct HardwareNative {
    /// The ray query the driven walks trace with: `FORCE_NON_OPAQUE`, so the
    /// card commits nothing by itself and every triangle is a candidate.
    pub(super) query: V,
    /// The lane's state (`bvh::NAT_START` to `NAT_AFTER`; an `i32`).
    pub(super) state: V,
    /// The instance index the title is inside (-1 for none; an `i32`).
    pub(super) cur: V,
    /// The instance index the title declined last (-1 for none; an `i32`).
    pub(super) skip: V,
    /// The waiting candidate's instance index (-1 for none; an `i32`).
    pub(super) index: V,
    /// The bottom level's root pointer as the title pushes it (`bvh::NONE`
    /// for none; an `i32`).
    pub(super) bottom_ptr: V,
    /// The top level's header address, the row's start, low and high dwords.
    pub(super) head: [V; 2],
    /// The handed leaf's node address: the low dword with the half (0 or 1)
    /// or'ed in (`bvh::NONE` for none), then the high dword.
    pub(super) tri: [V; 2],
    /// `check-native` with the mask asked for: whether the instance the last
    /// candidate resolved to is one the walk's recognised mask would have
    /// hidden from the trace, 0 or 1 (an `i32`; `native.rs` `nat_advance`
    /// writes it, `nat_boxes` counts [`rt_count::MASK_WRONG`] from it). None
    /// otherwise, which declare no such variable.
    pub(super) hidden: Option<V>,
    /// `check-native`: whether any step of this walk found a candidate, 0 or 1
    /// (an `i32`, set by `native.rs` `nat_boxes`, reset with the state): a
    /// hit of the title's after the card's end in a walk that never had one
    /// is counted apart ([`rt_count::LOST_ON_MISS`]). None otherwise.
    pub(super) had: Option<V>,
}

/// What a guided lane walk keeps of its trace's hit (`guide.rs`), made in
/// the entry block: per lane, kept across blocks, `i32` and `f32`
/// variables like the slot (9 dwords a lane), written where the trace hit
/// and read only once the walk's guide says so ([`bvh::GUIDE_ROOT`] on).
#[derive(Clone, Copy)]
pub(super) struct HardwareGuide {
    /// The tables of the title's leaves: the raw view [`RT_LEAF_VIEW`] of
    /// the heap's run from [`USER_RT_VIEWS`].
    pub(super) leaves: V,
    /// The card's hit distance (`CommittedRayT`).
    pub(super) t: V,
    /// The ray's extent the trace was made to (its TMax): back at the root,
    /// an extent still this long is no commit of the title's
    /// (`bvh::arrived`).
    pub(super) extent: V,
    /// The top level's root, low and high dwords of its title address.
    pub(super) root: [V; 2],
    /// The instance's pointer as the title's box nodes hold it (kind 6).
    pub(super) instance: V,
    /// The top level's root pointer (header dword 12).
    pub(super) root_pointer: V,
    /// The instance's bottom level's root, low and high dwords.
    pub(super) bottom: [V; 2],
    /// The title's leaf the hit is in (a kind-0 pointer), or `bvh::NONE`.
    pub(super) leaf: V,
    /// In check guided ([`RAY_QUERY_CHECK_GUIDED`]), what its counts of the
    /// guided walk keep besides (`guide.rs`); none on.
    pub(super) check: Option<GuideCheck>,
}

/// What check guided keeps of a guided lane walk to count it against the
/// title's own walk (`guide.rs`, `shader.rs` `rt_count` from `GUIDED` on),
/// made in the entry block: per lane, kept across blocks, 7 dwords a lane,
/// written where the walk is guided and read only while its guide says so.
#[derive(Clone, Copy)]
pub(super) struct GuideCheck {
    /// Node tests of the walk's guided part so far (`bvh::guide_visit`; an
    /// `i32`, 0 where it is guided).
    pub(super) visits: V,
    /// The ray's extent when the walk was done (`bvh::GUIDE_DONE`), -inf
    /// once a nearer one was counted (an `f32`).
    pub(super) done_extent: V,
    /// The triangle the card hit as the title's walk names it: its node's
    /// title address, low dword with the triangle's kind (0 or 1) in its
    /// low bits, then the high dword; `bvh::NONE` low for no leaf.
    pub(super) triangle: [V; 2],
    /// The card's barycentrics of its hit (`CommittedTriangleBarycentrics`).
    pub(super) uv: [V; 2],
    /// The card's face of its hit, 1 front (`CommittedTriangleFrontFace`).
    pub(super) front: V,
}

/// What check mode's counts share, made in the entry block
/// (`intersect.rs`, [`Lower::hw_count`]).
#[derive(Clone, Copy)]
pub(super) struct HardwareCheck {
    /// The counts buffer (`shader.rs` `SLOT_RT_COUNTS`).
    pub(super) counts: V,
    /// The byte the program's counts begin at (`USER_RT_COUNTS`).
    pub(super) base: V,
    /// Per lane, kept across blocks: 1 when the lane's last trace in this
    /// walk missed, else 0 (an `i32` variable).
    pub(super) missed: V,
}

#[cfg(test)]
thread_local! {
    /// The tests' stand-in for title memory ([`Lower::bvh_memory`]): a
    /// heap slot holding a raw buffer, and the title address of its first
    /// byte. (The card tests have no host to keep copies of title memory
    /// and their directory.)
    pub(in crate::emit) static TEST_MEMORY: std::cell::Cell<Option<(u32, u64)>> =
        const { std::cell::Cell::new(None) };
    /// The tests' way to translate as with `VICTORY_BVH_NO_HIT=1`
    /// ([`no_hit`]).
    pub(in crate::emit) static TEST_NO_HIT: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// The tests' way to translate as with `VICTORY_BVH_MISS=1`
    /// ([`bvh_miss`]).
    pub(in crate::emit) static TEST_MISS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Whether a node test answers "no hit" and reads nothing
/// (opt-in via `VICTORY_BVH_NO_HIT=1`; off by default; never active with
/// `VICTORY_BVH_BUILDER=1`).
///
/// With the structure builder off, ray-traced passes still run and walk
/// unrehydrated packed memory. Answering no hit lets every ray leave on its
/// first node test without loading `SLOT_MEMORY` or touching `SLOT_FAULTS`.
/// Ported from `fxceless/victory-fork`.
fn no_hit() -> bool {
    // Unit tests opt in via `TEST_NO_HIT` so existing traversal tests keep
    // running the full node test without environment mutation.
    #[cfg(test)]
    {
        TEST_NO_HIT.get()
    }
    #[cfg(not(test))]
    {
        crate::emit::bvh_no_hit()
    }
}

/// Where the instruction's node is.
#[derive(Clone, Copy)]
enum NodeAt {
    /// At this byte of a raw buffer of the host.
    Buffer { handle: V, byte: V },
    /// In title memory: the raw view of the host copy holding the node's
    /// first 64 bytes and the node's byte in it ([`Lower::bvh_memory`]),
    /// the node's address, for the second half of a 128-byte node, and
    /// whether there is a copy.
    Memory { handle: V, byte: V, low: V, high: V, mapped: V },
}

/// The ray operands, as floats.
struct Ray {
    extent: V,
    origin: [V; 3],
    direction: [V; 3],
    inverse: [V; 3],
}

/// `VICTORY_BVH_MISS=1`: the node test misses every node. While the title's
/// structure builder is off its structures are never built, and a walk of
/// what lies in their memory brings back garbage light (purple/magenta on
/// plants). Ported from rorodev6's victory-nvidia-megafork. Lowered as
/// [`no_hit`] is: a box returns no child, anything else the triangle miss,
/// and nothing is read, so a walk ends at its first node.
/// Part of the translation: the shader cache keys on it
/// ([`crate::emit::bvh_miss`]).
pub(in crate::emit) fn bvh_miss() -> bool {
    #[cfg(test)]
    if TEST_MISS.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // Never while the title's own builder or native/hardware RT runs
    // (`VICTORY_BVH_BUILDER=1`, `VICTORY_RT_NATIVE=1`, or active `VICTORY_RT_HW`):
    // then the structures are real.
    *ON.get_or_init(|| {
        bvh_miss_for(
            std::env::var_os("VICTORY_BVH_MISS").as_deref(),
            std::env::var_os("VICTORY_BVH_BUILDER").as_deref(),
            std::env::var_os("VICTORY_RT_NATIVE").as_deref(),
            std::env::var_os("VICTORY_RT_HW").as_deref(),
        )
    })
}

/// Pure decision for [`bvh_miss`], for testing.
pub(in crate::emit) fn bvh_miss_for(
    miss_env: Option<&std::ffi::OsStr>,
    builder_env: Option<&std::ffi::OsStr>,
    rt_native_env: Option<&std::ffi::OsStr>,
    rt_hw_env: Option<&std::ffi::OsStr>,
) -> bool {
    miss_env.is_some_and(|v| v == "1") && !crate::emit::rt_active_for(builder_env, rt_native_env, rt_hw_env)
}

impl<'a> Lower<'a> {
    /// `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`.
    pub(super) fn bvh(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
            return Err("a ray-tracing node test with 16-bit operands or a partial result");
        }
        let wide = inst.name() == "image_bvh64_intersect_ray";
        // Operand VGPRs in order: the node pointer (two dwords in the
        // 64-bit form), the ray's extent, origin, direction and inverse
        // direction.
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + u16::from(k)));
            }
        }
        if regs.len() != if wide { 12 } else { 11 } {
            return Err("a ray-tracing node test's operands");
        }
        let Operand::Vector { reg: dst, .. } = *data else {
            return Err("a ray-tracing node test's result");
        };
        let site = (b, i);
        let nodes = self
            .x
            .res
            .bvh
            .iter()
            .find(|n| n.0 == site)
            .map(|n| n.1)
            .ok_or("an untracked ray-tracing structure")?;
        let (sort, barycentrics) = match nodes {
            BvhNodes::Resource => (true, true),
            BvhNodes::Memory { word1, word3 } => (
                word1 & bvh::BOX_SORT != 0,
                word3 & bvh::RETURN_BARYCENTRICS != 0,
            ),
        };
        if !barycentrics {
            // Mode 0 returns a triangle id and a hit status in the last two
            // dwords; no program of the title asks for it.
            return Err("a ray-tracing structure that returns triangle ids");
        }
        let guard = self.effect_guard(b, i)?;
        let mut x = Vec::with_capacity(regs.len());
        for &r in &regs {
            let v = inst.read(Reg::V(r)).ok_or("an unread operand")?;
            x.push(self.i32_of(v)?);
        }
        let pointer = x[0];
        let pointer_high = wide.then(|| x[1]);
        let f: Vec<V> = x[1 + usize::from(wide)..]
            .iter()
            .map(|&v| self.as_float(v))
            .collect();
        let ray = Ray {
            extent: f[0],
            origin: [f[1], f[2], f[3]],
            direction: [f[4], f[5], f[6]],
            inverse: [f[7], f[8], f[9]],
        };
        let c = self.cur;
        if no_hit() || bvh_miss() {
            // No structures: a box enters no child, anything else is missed
            // ([`no_hit`], [`bvh_miss`]). Nothing is read, and nothing is
            // asked of the directory of title memory: a look there for a
            // node no branch reads cost a directory load per test, and a
            // page without a copy was noted, so that the host made and sent
            // up 64 KiB of the card's memory for it (`take_faults`).
            let _ = &ray;
            let (k4, k6) = (self.s.m.i32(4), self.s.m.i32(6));
            let pair = self.s.m.bin(c, Bin::And, pointer, k6);
            let is_box = self.s.m.cmp(c, pred::EQ, pair, k4);
            let none = self.s.m.i32(bvh::NONE);
            for (k, miss) in bvh::MISS.into_iter().enumerate() {
                let miss = self.s.m.i32(miss.to_bits());
                let r = self.s.m.select(c, is_box, none, miss);
                self.write(inst, Reg::V(dst + k as u16), r, guard);
            }
            return Ok(());
        }
        let at = match nodes {
            BvhNodes::Resource => {
                let src = self
                    .descriptors
                    .get(&(site, false))
                    .copied()
                    .ok_or("an untracked ray-tracing structure")?;
                let handle = self.handle(site, src, false, (11, 0))?;
                // (pointer >> 3) << 6 from the buffer's start.
                let (kind_bits, k3) = (self.s.m.i32(!7), self.s.m.i32(3));
                let byte = self.s.m.bin(c, Bin::And, pointer, kind_bits);
                let byte = self.s.m.bin(c, Bin::Shl, byte, k3);
                NodeAt::Buffer { handle, byte }
            }
            BvhNodes::Memory { .. } => {
                let Operand::Scalar { code, .. } = *rsrc else {
                    return Err("a ray-tracing structure descriptor not in SGPRs");
                };
                let mut words = [pointer; 2];
                for (k, w) in words.iter_mut().enumerate() {
                    let v = inst
                        .read(Reg::S(code + k as u8))
                        .ok_or("an unread operand")?;
                    *w = self.i32_of(v)?;
                }
                let (low, high) = self.bvh_address(words[0], words[1], pointer, pointer_high);
                // One look for the node's copy, before the branches: a
                // node is 64 bytes on 64, so its first half lies in one
                // 64 KiB page whatever its kind.
                let (handle, byte, mapped) = self.bvh_memory(low, high, guard, true);
                NodeAt::Memory {
                    handle,
                    byte,
                    low,
                    high,
                    mapped,
                }
            }
        };
        let zero = self.s.m.i32(0);
        let gate = self.begin_guarded(guard);
        // A lane walk the card drives (`native.rs`): no bound and no world
        // test of its own.
        let native = self.nat_site(site);
        // A walk asking the hardware: where along the ray its boxes are
        // tested from (lanes that run the instruction only).
        let start = match at {
            NodeAt::Memory { low, high, .. } if native.is_none() => self.hw_bound(site, low, high, &ray),
            _ => None,
        };
        // Check guided: the node test counted as one of a guided walk's, and
        // a nearer commit than the one a done walk ended on (`guide.rs`).
        if start.is_some() {
            self.hw_visit(site, &ray);
        }
        let head = self.cur;
        let (k4, k6, k7) = (self.s.m.i32(4), self.s.m.i32(6), self.s.m.i32(7));
        let kind = self.s.m.bin(head, Bin::And, pointer, k7);
        let pair = self.s.m.bin(head, Bin::And, pointer, k6);
        let is_box = self.s.m.cmp(head, pred::EQ, pair, k4);
        let is_triangle = self.s.m.cmp(head, pred::IULT, kind, k4);
        let (box_block, leaf_block) = (self.s.m.new_block(), self.s.m.new_block());
        let (triangle_block, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s
            .m
            .terminate(head, Term::CondBr(is_box, box_block, leaf_block));
        self.s
            .m
            .terminate(leaf_block, Term::CondBr(is_triangle, triangle_block, join));
        self.cur = box_block;
        // (a walk the card said misses enters no box, one it guides is
        // handed its instance and leaf: `guide.rs`)
        let guided = self.hw_guides(site);
        let boxes = match (native, at) {
            (Some(n), NodeAt::Memory { low, high, .. }) => self.nat_boxes(n, site, at, [low, high], kind, &ray, sort),
            _ => self.hw_boxes(at, kind, &ray, sort, start, guided),
        };
        let box_end = self.cur;
        self.s.m.terminate(box_end, Term::Br(join));
        self.cur = triangle_block;
        let triangle = match (native, at) {
            (Some(n), NodeAt::Memory { low, high, .. }) => self.nat_triangle(n, at, [low, high], kind, &ray),
            _ => self.bvh_triangle(at, kind, &ray),
        };
        // Check mode: the title's own hits against the bound the walk had.
        if start.is_some() {
            self.hw_candidates(&triangle, &ray);
            // (check guided: the title's answer at the triangle the card hit
            // against the card's, and hits a done walk would not have tested)
            if guided {
                self.hw_guided_triangle(site, at, kind, &triangle, &ray);
            }
        }
        let triangle_end = self.cur;
        self.s.m.terminate(triangle_end, Term::Br(join));
        self.cur = join;
        // Kinds 6 and 7 (an instance, a procedural primitive): the hardware
        // returns 0xFFFFFFFF in all four dwords (AMD GPURT
        // IntersectCommon.hlsl: "User defined node. HW returns -1"); a
        // traversal tells such a node by that answer and handles it itself
        // (an instance: the ray goes into the object's structure).
        let other = [u32::MAX; 4].map(|v| self.s.m.i32(v));
        let i32t = self.s.t.i32;
        let mut results = Vec::with_capacity(4);
        for k in 0..4 {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                vec![
                    (boxes[k], box_end),
                    (triangle[k], triangle_end),
                    (other[k], leaf_block),
                ],
            );
            results.push((phi, zero));
        }
        let results = self.end_guarded(gate, &results);
        for (k, &r) in results.iter().enumerate() {
            self.write(inst, Reg::V(dst + k as u16), r, guard);
        }
        Ok(())
    }

    /// Title memory at `low`/`high` for a node's bytes: the raw view of the
    /// host copy holding the address and the byte in that view
    /// ([`Lower::memory`]: a page the host has no copy of reads zeros and
    /// is left for the host to fetch, for lanes that run).
    /// `top`: the code is in no branch of the instruction's own, so the loads
    /// that come after it may take the node's page from this look
    /// ([`Lower::memory_near`]).
    fn bvh_memory(&mut self, low: V, high: V, guard: Option<V>, top: bool) -> (V, V, V) {
        #[cfg(test)]
        if let Some((slot, base)) = TEST_MEMORY.get() {
            // The buffer at heap slot `slot` holds the bytes from title
            // address `base` on; any other address reads past its end,
            // which is zeros.
            let c = self.cur;
            let slot = self.s.m.i32(slot);
            let handle = self.s.heap_handle(c, slot, false, false, (11, 0));
            let (base_low, base_high) =
                (self.s.m.i32(base as u32), self.s.m.i32((base >> 32) as u32));
            let at = self.s.m.bin(c, Bin::Sub, low, base_low);
            let in_low = self.s.m.cmp(c, pred::IUGE, low, base_low);
            let in_high = self.s.m.cmp(c, pred::EQ, high, base_high);
            let inside = self.s.m.bin(c, Bin::And, in_low, in_high);
            let outside = self.s.m.i32(0xffff_ff00);
            let at = self.s.m.select(c, inside, at, outside);
            return (handle, at, inside);
        }
        let (handle, byte) = if top {
            self.memory_near(low, high, (low, high), guard)
        } else {
            self.memory(low, high, guard, false)
        };
        let mapped = self.page_there.expect("memory says");
        (handle, byte, mapped)
    }

    /// The 12 dwords of the second 64 bytes of a 128-byte node, and for a
    /// node in title memory whether those bytes have a copy. Goes on in
    /// another block.
    ///
    /// In title memory the second half lies in the first half's 64 KiB page
    /// unless the node begins in the page's last 64 bytes: the same directory
    /// entry, so the same copy, 64 bytes on, and a page that is not there was
    /// noted by the first half's look. Only a node that ends a page is looked
    /// up again (one node in 1,024, in a branch of its own): every other box
    /// node of 128 bytes cost a second look in the directory, a second fault
    /// test and a second view picked by index, with every step of every ray.
    fn bvh_second_words(&mut self, at: NodeAt) -> (Vec<V>, Option<V>) {
        match at {
            NodeAt::Buffer { handle, byte } => {
                let size = self.s.m.i32(64);
                let byte = self.s.m.bin(self.cur, Bin::Add, byte, size);
                (self.bvh_node_words(NodeAt::Buffer { handle, byte }, None, 0, 12), None)
            }
            NodeAt::Memory { low, high, .. } if !crate::emit::memory_near() => {
                // (As it was: `VICTORY_MEMORY_NEAR=0`.)
                let (low, high) = self.address_plus(low, high, 64);
                let (handle, byte, mapped) = self.bvh_memory(low, high, None, false);
                let second = NodeAt::Memory { handle, byte, low, high, mapped };
                (self.bvh_node_words(second, None, 0, 12), Some(mapped))
            }
            NodeAt::Memory { handle, byte, low, high, mapped } => {
                let head = self.cur;
                let (in_page, last_whole, size) = (self.s.m.i32(0xFFFF), self.s.m.i32(0xFF80), self.s.m.i32(64));
                let within = self.s.m.bin(head, Bin::And, low, in_page);
                // The second half ends at `within` + 127: inside the page up
                // to 0xFF80, whether the address is on 64 bytes (a node's
                // always is, [`Lower::bvh_address`]) or not.
                let leaves = self.s.m.cmp(head, pred::IUGT, within, last_whole);
                let (far, near, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
                self.s.m.terminate(head, Term::CondBr(leaves, far, near));
                // The same page: the same copy, 64 bytes on.
                self.cur = near;
                let near_byte = self.s.m.bin(near, Bin::Add, byte, size);
                let near_at = NodeAt::Memory { handle, byte: near_byte, low, high, mapped };
                let near_words = self.bvh_node_words(near_at, None, 0, 12);
                let near_end = self.cur;
                self.s.m.terminate(near_end, Term::Br(join));
                // The next page: a place, and a copy, of its own maybe.
                self.cur = far;
                let (far_low, far_high) = self.address_plus(low, high, 64);
                // Every lane in this block runs the instruction.
                let (far_handle, far_byte, far_mapped) = self.bvh_memory(far_low, far_high, None, false);
                let far_at = NodeAt::Memory {
                    handle: far_handle,
                    byte: far_byte,
                    low: far_low,
                    high: far_high,
                    mapped: far_mapped,
                };
                let far_words = self.bvh_node_words(far_at, None, 0, 12);
                let far_end = self.cur;
                self.s.m.terminate(far_end, Term::Br(join));
                self.cur = join;
                let i32t = self.s.t.i32;
                let words = near_words
                    .iter()
                    .zip(&far_words)
                    .map(|(&n, &f)| {
                        let phi = self.s.m.phi(join, i32t);
                        self.s.m.set_phi(phi, vec![(n, near_end), (f, far_end)]);
                        phi
                    })
                    .collect();
                let i1t = self.s.m.type_of(mapped);
                let there = self.s.m.phi(join, i1t);
                self.s.m.set_phi(there, vec![(mapped, near_end), (far_mapped, far_end)]);
                (words, Some(there))
            }
        }
    }

    /// The second 64 bytes of a 128-byte node: in a page, and in a copy, of
    /// their own maybe. Goes on in another block.
    fn bvh_second_half(&mut self, at: NodeAt) -> NodeAt {
        match at {
            NodeAt::Buffer { handle, byte } => {
                let size = self.s.m.i32(64);
                let byte = self.s.m.bin(self.cur, Bin::Add, byte, size);
                NodeAt::Buffer { handle, byte }
            }
            NodeAt::Memory { low, high, .. } => {
                let (low, high) = self.address_plus(low, high, 64);
                // Every lane in this block runs the instruction; the look is
                // not offered to later loads (`top` false).
                let (handle, byte, mapped) = self.bvh_memory(low, high, None, false);
                NodeAt::Memory { handle, byte, low, high, mapped }
            }
        }
    }

    /// `count` dwords of 64 bytes of a node from their byte `base` + `offset`
    /// (`base` computed, `offset` fixed), read four at a time.
    fn bvh_node_words(&mut self, at: NodeAt, base: Option<V>, offset: u32, count: u32) -> Vec<V> {
        let (undef, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let (handle, start_byte) = match at {
            NodeAt::Buffer { handle, byte } | NodeAt::Memory { handle, byte, .. } => (handle, byte),
        };
        let mut out = Vec::with_capacity(count as usize);
        for start in (0..count).step_by(4) {
            let n = (count - start).min(4);
            let node_byte = offset + 4 * start;
            let mut byte = start_byte;
            let c = self.cur;
            if let Some(b) = base {
                byte = self.s.m.bin(c, Bin::Add, byte, b);
            }
            let k = self.s.m.i32(node_byte);
            let byte = self.s.m.bin(c, Bin::Add, byte, k);
            let mask = self.s.m.i8((1u8 << n) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[handle, byte, undef, mask, align],
            );
            for k in 0..n {
                let f = self.s.m.extract(c, r, k);
                out.push(self.as_int(f));
            }
        }
        out
    }

    /// The node's title address, [`bvh::node_address`]: the descriptor's
    /// base (dword 0 and the low byte of dword 1, in 256-byte units) plus
    /// `(pointer >> 3) << 6`.
    fn bvh_address(&mut self, word0: V, word1: V, pointer: V, pointer_high: Option<V>) -> (V, V) {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let (zero, byte) = (self.s.m.i32(0), self.s.m.i32(0xff));
        let base_high = self.s.m.bin(c, Bin::And, word1, byte);
        let base = self.join64(word0, base_high);
        let k8 = self.s.m.int_const(i64t, 8);
        let base = self.s.m.bin(c, Bin::Shl, base, k8);
        let p = self.join64(pointer, pointer_high.unwrap_or(zero));
        let (k3, k6) = (self.s.m.int_const(i64t, 3), self.s.m.int_const(i64t, 6));
        let p = self.s.m.bin(c, Bin::LShr, p, k3);
        let p = self.s.m.bin(c, Bin::Shl, p, k6);
        let a = self.s.m.bin(c, Bin::Add, base, p);
        self.s.flags |= flags::INT64;
        self.split64(a)
    }

    /// The box test ([`bvh::boxes`]): four result dwords. Starts in the
    /// current block and leaves `self.cur` at the block it ends in.
    /// `start`: where along the ray a walk asking the hardware begins
    /// ([`bvh::boxes_from`]); none, its origin.
    fn bvh_boxes(&mut self, at: NodeAt, kind: V, ray: &Ray, sort: bool, start: Option<V>) -> [V; 4] {
        let head = self.cur;
        let children = self.bvh_node_words(at, None, 0, 4);
        let k5 = self.s.m.i32(5);
        let wide = self.s.m.cmp(head, pred::EQ, kind, k5);
        let (wide_block, half_block) = (self.s.m.new_block(), self.s.m.new_block());
        let join = self.s.m.new_block();
        self.s
            .m
            .terminate(head, Term::CondBr(wide, wide_block, half_block));
        // 32-bit floats: 24 dwords from byte 16.
        self.cur = wide_block;
        let k16 = self.s.m.i32(16);
        let mut words = self.bvh_node_words(at, None, 16, 12);
        let (second, second_there) = self.bvh_second_words(at);
        words.extend(second);
        let floats: Vec<V> = words.iter().map(|&w| self.as_float(w)).collect();
        // (The look for the second half goes on in another block.)
        let wide_block = self.cur;
        self.s.m.terminate(wide_block, Term::Br(join));
        // 16-bit floats: 24 halves in 12 dwords from byte 16, the low half
        // of a dword first.
        self.cur = half_block;
        let words = self.bvh_node_words(at, None, 16, 12);
        let f32t = self.s.t.f32;
        let mut halves = Vec::with_capacity(24);
        for n in 0..24 {
            let mut h = words[n / 2];
            if n % 2 == 1 {
                h = self.s.m.bin(half_block, Bin::LShr, h, k16);
            }
            // The conversion reads the low 16 bits.
            halves.push(self.s.op(
                half_block,
                "legacyF16ToF32",
                Attr::ReadNone,
                f32t,
                131,
                &[h],
            ));
        }
        self.s.m.terminate(half_block, Term::Br(join));
        self.cur = join;
        // A page that is not there reads zeros, which are a child and a box:
        // no child of it is hit. (The last two boxes of a 128-byte node are in
        // its second half.)
        let there = match (at, second_there) {
            (NodeAt::Memory { mapped: first, .. }, Some(last)) => {
                let i1t = self.s.m.type_of(first);
                let mapped = self.s.m.phi(join, i1t);
                self.s
                    .m
                    .set_phi(mapped, vec![(last, wide_block), (first, half_block)]);
                let both = self.s.m.bin(join, Bin::And, first, mapped);
                Some([first, first, both, both])
            }
            _ => None,
        };
        let mut coords = Vec::with_capacity(24);
        for n in 0..24 {
            let phi = self.s.m.phi(join, f32t);
            self.s
                .m
                .set_phi(phi, vec![(floats[n], wide_block), (halves[n], half_block)]);
            coords.push(phi);
        }
        // The inverse direction held finite ([`bvh::boxes`]).
        let (most, least) = (
            self.s.m.f32(f32::MAX.to_bits()),
            self.s.m.f32((-f32::MAX).to_bits()),
        );
        let inverse = ray.inverse.map(|x| {
            let x = self.binary(35, x, least);
            self.binary(36, x, most)
        });
        let c = join;
        let (none, infinity, fzero) = (
            self.s.m.i32(bvh::NONE),
            self.s.m.f32(f32::INFINITY.to_bits()),
            self.s.m.f32(0),
        );
        let mut ids = [none; 4];
        let mut distances = [infinity; 4];
        for n in 0..4 {
            let bx = &coords[6 * n..6 * n + 6];
            let (mut near, mut far) = ([fzero; 3], [fzero; 3]);
            for a in 0..3 {
                let low = self.s.m.bin(c, Bin::Sub, bx[a], ray.origin[a]);
                let low = self.s.m.bin(c, Bin::Mul, low, inverse[a]);
                let high = self.s.m.bin(c, Bin::Sub, bx[3 + a], ray.origin[a]);
                let high = self.s.m.bin(c, Bin::Mul, high, inverse[a]);
                near[a] = self.binary(36, low, high);
                far[a] = self.binary(35, low, high);
            }
            let enter = self.binary(35, near[0], near[1]);
            let enter = self.binary(35, enter, near[2]);
            let leave = self.binary(36, far[0], far[1]);
            let leave = self.binary(36, leave, far[2]);
            // (from the hardware's start when the walk asked it, which is
            // 0 or more: the same maximum)
            let from = self.binary(35, enter, start.unwrap_or(fzero));
            // Ordered compares: a NaN anywhere is a miss.
            let through = self.s.m.cmp(c, pred::OGE, leave, from);
            let before = self.s.m.cmp(c, pred::OLT, enter, ray.extent);
            let off = self.is_nan_f32(bx[0]);
            let on = self.s.m.bool(true);
            let on = self.s.m.bin(c, Bin::Xor, off, on);
            let hit = self.s.m.bin(c, Bin::And, through, before);
            let hit = self.s.m.bin(c, Bin::And, hit, on);
            let child = self.s.m.cmp(c, pred::NE, children[n], none);
            let hit = self.s.m.bin(c, Bin::And, hit, child);
            let hit = match there {
                Some(there) => self.s.m.bin(c, Bin::And, hit, there[n]),
                None => hit,
            };
            ids[n] = self.s.m.select(c, hit, children[n], none);
            distances[n] = self.s.m.select(c, hit, enter, infinity);
        }
        if sort {
            for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
                let swap = self.s.m.cmp(c, pred::OLT, distances[b], distances[a]);
                let (da, db) = (distances[a], distances[b]);
                distances[a] = self.s.m.select(c, swap, db, da);
                distances[b] = self.s.m.select(c, swap, da, db);
                let (ia, ib) = (ids[a], ids[b]);
                ids[a] = self.s.m.select(c, swap, ib, ia);
                ids[b] = self.s.m.select(c, swap, ia, ib);
            }
        }
        ids
    }

    /// The triangle test ([`bvh::triangle`] of [`bvh::triangle_vertices`]):
    /// four result dwords, made in the current block.
    fn bvh_triangle(&mut self, at: NodeAt, kind: V, ray: &Ray) -> [V; 4] {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        // The triangle's byte of the dword at byte 60: which of its
        // vertices barycentric I and J weigh.
        let id = self.bvh_node_words(at, None, 60, 1)[0];
        let (k2, k3, k12, k15) = (k(self, 2), k(self, 3), k(self, 12), k(self, 15));
        let shift = self.s.m.bin(c, Bin::Shl, kind, k3);
        let id = self.s.m.bin(c, Bin::LShr, id, shift);
        let i = self.s.m.bin(c, Bin::And, id, k3);
        let j = self.s.m.bin(c, Bin::LShr, id, k2);
        let j = self.s.m.bin(c, Bin::And, j, k3);
        let first = self.s.m.bin(c, Bin::Sub, k3, i);
        let first = self.s.m.bin(c, Bin::Sub, first, j);
        let first = self.s.m.bin(c, Bin::And, first, k3);
        // The node's vertices the triangle is made of, four bits each.
        let (k0, k1) = (k(self, 0), k(self, 1));
        let maps: [V; 4] = std::array::from_fn(|n| k(self, bvh::vertex_map(n as u32)));
        let (is0, is1, is2) = (
            self.s.m.cmp(c, pred::EQ, kind, k0),
            self.s.m.cmp(c, pred::EQ, kind, k1),
            self.s.m.cmp(c, pred::EQ, kind, k2),
        );
        let map = self.s.m.select(c, is2, maps[2], maps[3]);
        let map = self.s.m.select(c, is1, maps[1], map);
        let map = self.s.m.select(c, is0, maps[0], map);
        let mut p = Vec::with_capacity(3);
        for n in [first, i, j] {
            let nibble = self.s.m.bin(c, Bin::Shl, n, k2);
            let vertex = self.s.m.bin(c, Bin::LShr, map, nibble);
            let vertex = self.s.m.bin(c, Bin::And, vertex, k15);
            let byte = self.s.m.bin(c, Bin::Mul, vertex, k12);
            let words = self.bvh_node_words(at, Some(byte), 0, 3);
            // Relative to the ray's origin.
            let r: Vec<V> = (0..3)
                .map(|a| {
                    let f = self.as_float(words[a]);
                    self.s.m.bin(c, Bin::Sub, f, ray.origin[a])
                })
                .collect();
            p.push([r[0], r[1], r[2]]);
        }
        // The ray's largest axis z, and x and y after it in an order that
        // keeps the winding.
        let fzero = self.s.m.f32(0);
        let size = ray.direction.map(|d| self.unary(6, d));
        let xy = self.s.m.cmp(c, pred::OGE, size[0], size[1]);
        let xz = self.s.m.cmp(c, pred::OGE, size[0], size[2]);
        let yz = self.s.m.cmp(c, pred::OGE, size[1], size[2]);
        let z0 = self.s.m.bin(c, Bin::And, xy, xz);
        let on = self.s.m.bool(true);
        let not_xy = self.s.m.bin(c, Bin::Xor, xy, on);
        let z1 = self.s.m.bin(c, Bin::And, not_xy, yz);
        // Component (kz + n) % 3 of `q`.
        let pick = |l: &mut Self, q: [V; 3], n: usize| {
            let rest = l.s.m.select(c, z1, q[(1 + n) % 3], q[(2 + n) % 3]);
            l.s.m.select(c, z0, q[n % 3], rest)
        };
        let dz = pick(self, ray.direction, 0);
        let backwards = self.s.m.cmp(c, pred::OLT, dz, fzero);
        // (x, y, z) of `q`: the two after the largest axis, swapped for a
        // ray that runs backwards along it.
        let axes = |l: &mut Self, q: [V; 3]| {
            let (x, y) = (pick(l, q, 1), pick(l, q, 2));
            [
                l.s.m.select(c, backwards, y, x),
                l.s.m.select(c, backwards, x, y),
                pick(l, q, 0),
            ]
        };
        let d = axes(self, ray.direction);
        let sz = pick(self, ray.inverse, 0);
        let sx = self.s.m.bin(c, Bin::Mul, d[0], sz);
        let sy = self.s.m.bin(c, Bin::Mul, d[1], sz);
        let mut sheared = Vec::with_capacity(3);
        for r in p {
            let r = axes(self, r);
            let x = self.s.m.bin(c, Bin::Mul, sx, r[2]);
            let x = self.s.m.bin(c, Bin::Sub, r[0], x);
            let y = self.s.m.bin(c, Bin::Mul, sy, r[2]);
            let y = self.s.m.bin(c, Bin::Sub, r[1], y);
            let z = self.s.m.bin(c, Bin::Mul, sz, r[2]);
            sheared.push((x, y, z));
        }
        let [(ax, ay, az), (bx, by, bz), (cx, cy, cz)] = sheared[..] else {
            unreachable!()
        };
        // p * q - r * s.
        let cross = |l: &mut Self, p: V, q: V, r: V, s: V| {
            let a = l.s.m.bin(c, Bin::Mul, p, q);
            let b = l.s.m.bin(c, Bin::Mul, r, s);
            l.s.m.bin(c, Bin::Sub, a, b)
        };
        let u = cross(self, cx, by, cy, bx);
        let v = cross(self, ax, cy, ay, cx);
        let w = cross(self, bx, ay, by, ax);
        let any = |l: &mut Self, p: u8| {
            let a = l.s.m.cmp(c, p, u, fzero);
            let b = l.s.m.cmp(c, p, v, fzero);
            let d = l.s.m.cmp(c, p, w, fzero);
            let a = l.s.m.bin(c, Bin::Or, a, b);
            l.s.m.bin(c, Bin::Or, a, d)
        };
        let behind = any(self, pred::OLT);
        let before = any(self, pred::OGT);
        let outside = self.s.m.bin(c, Bin::And, behind, before);
        let inside = self.s.m.bin(c, Bin::Xor, outside, on);
        let det = self.s.m.bin(c, Bin::Add, v, w);
        let det = self.s.m.bin(c, Bin::Add, u, det);
        let t = self.s.m.bin(c, Bin::Mul, u, az);
        let t2 = self.s.m.bin(c, Bin::Mul, v, bz);
        let t = self.s.m.bin(c, Bin::Add, t, t2);
        let t2 = self.s.m.bin(c, Bin::Mul, w, cz);
        let t = self.s.m.bin(c, Bin::Add, t, t2);
        // The distance is not negative: the numerator has the
        // denominator's sign (or is 0). Ordered compares: a denominator
        // of 0 or a NaN is a miss.
        let front = self.s.m.cmp(c, pred::OGT, det, fzero);
        let front_ahead = self.s.m.cmp(c, pred::OGE, t, fzero);
        let front = self.s.m.bin(c, Bin::And, front, front_ahead);
        let back = self.s.m.cmp(c, pred::OLT, det, fzero);
        let back_ahead = self.s.m.cmp(c, pred::OLE, t, fzero);
        let back = self.s.m.bin(c, Bin::And, back, back_ahead);
        let ahead = self.s.m.bin(c, Bin::Or, front, back);
        let hit = self.s.m.bin(c, Bin::And, inside, ahead);
        let miss = bvh::MISS.map(|f| self.s.m.f32(f.to_bits()));
        let out = [t, det, v, w];
        std::array::from_fn(|n| {
            let f = self.s.m.select(c, hit, out[n], miss[n]);
            self.as_int(f)
        })
    }
}

/// The walks that ask the card's ray tracing cores (the module's doc).
impl<'a> Lower<'a> {
    /// In the entry block, for a program whose walks ask the hardware: the
    /// ray query, the slot table, the view-heap slot of the slots'
    /// structures, and the two values each lane keeps across blocks (its
    /// last trace's slot, -1, and where its walk begins, 0).
    pub(super) fn hw_entry(&mut self) {
        let Some(hw) = self.hw.as_ref() else {
            return;
        };
        if hw.made.is_some() {
            return;
        }
        let (check_mode, miss_end, guiding) = (hw.check, hw.miss_end, hw.guide);
        // The native modes: lane walks are driven by the card, so the guide's
        // own counts (check guided's) are not made, and a lane walk's state
        // is (`native.rs`).
        let (native_mode, masked) = (hw.native, hw.masked);
        let lanes = hw.walks.nests.iter().any(|n| matches!(n.shape, Shape::Lane { .. }));
        // FORCE_OPAQUE: every triangle is committed as the card finds it,
        // without a step; only the veto's box is a candidate.
        let query = self.s.ray_query(ray_flags::FORCE_OPAQUE);
        let table = self.s.root_srv_handle(SLOT_RT_TABLE);
        let views = self.host_word(RootType::Other(USER_RT_VIEWS), 0, 0);
        // (each thread has its own: HLSL's `static`)
        let none = self.s.m.i32(u32::MAX);
        let slot = self.s.m.private_global("walk_slot", none);
        let origin = self.s.m.f32(0);
        let from = self.s.m.private_global("walk_from", origin);
        // A walk that may end on the card's miss: what its trace told it,
        // nothing until it traces.
        let guide = miss_end.then(|| {
            let nothing = self.s.m.i32(bvh::GUIDE_NONE);
            self.s.m.private_global("walk_guide", nothing)
        });
        // A lane walk the card guides: the tables of the title's leaves (the
        // view past the slots' structures), and what it keeps of the hit.
        let guided = (guiding && guide.is_some()).then(|| {
            let c = self.cur;
            let at = self.s.m.i32(RT_LEAF_VIEW);
            let index = self.s.m.bin(c, Bin::Add, views, at);
            // (11 | 0x1000: a raw buffer, unordered access as the copies of
            // title memory are, so the pass's writes and these reads share
            // one state; inside the host's heap already, as the slots'
            // views are)
            let leaves = self.s.heap_handle_at(c, index, false, false, (11 | 0x1000, 0), true);
            let (word, far) = (self.s.m.i32(0), self.s.m.f32(0));
            let none = self.s.m.i32(bvh::NONE);
            // Check guided: what the counts of the guided walk keep.
            let check = (check_mode && !native_mode).then(|| GuideCheck {
                visits: self.s.m.private_global("walk_visits", word),
                done_extent: self.s.m.private_global("walk_done_extent", far),
                triangle: [self.s.m.private_global("walk_tri_lo", none), self.s.m.private_global("walk_tri_hi", word)],
                uv: [self.s.m.private_global("walk_u", far), self.s.m.private_global("walk_v", far)],
                front: self.s.m.private_global("walk_front", word),
            });
            HardwareGuide {
                leaves,
                t: self.s.m.private_global("walk_t", far),
                extent: self.s.m.private_global("walk_extent", far),
                root: [self.s.m.private_global("walk_root_lo", word), self.s.m.private_global("walk_root_hi", word)],
                instance: self.s.m.private_global("walk_inst", none),
                root_pointer: self.s.m.private_global("walk_rootptr", none),
                bottom: [self.s.m.private_global("walk_blas_lo", word), self.s.m.private_global("walk_blas_hi", word)],
                leaf: self.s.m.private_global("walk_leaf", none),
                check,
            }
        });
        // A lane walk the card drives (`native.rs`): its own query, with every
        // triangle a candidate, and the state a lane keeps (per thread: HLSL's
        // `static`). Made after the guide's variables, whose `extent`, `root`,
        // `instance`, `root_pointer`, `bottom` and `leaf` it shares.
        let native = (native_mode && lanes && guided.is_some()).then(|| {
            // Sealed whole slots hold triangle BLASes only (no procedural
            // veto AABBs, see `native.rs`), so `SKIP_PROCEDURAL_PRIMITIVES`
            // enables the RT-core triangle-only traversal fast path.
            // (`made.query` above intentionally omits it because unsealed
            // `hw_trace` slots can still contain procedural veto boxes.)
            let query = self.s.ray_query(
                ray_flags::FORCE_NON_OPAQUE | ray_flags::SKIP_PROCEDURAL_PRIMITIVES,
            );
            let (start, minus, word, none) = (self.s.m.i32(bvh::NAT_START), self.s.m.i32(u32::MAX), self.s.m.i32(0), self.s.m.i32(bvh::NONE));
            HardwareNative {
                query,
                state: self.s.m.private_global("walk_nat_state", start),
                cur: self.s.m.private_global("walk_nat_cur", minus),
                skip: self.s.m.private_global("walk_nat_skip", minus),
                index: self.s.m.private_global("walk_nat_index", minus),
                bottom_ptr: self.s.m.private_global("walk_nat_bottom", none),
                head: [self.s.m.private_global("walk_nat_head_lo", word), self.s.m.private_global("walk_nat_head_hi", word)],
                tri: [self.s.m.private_global("walk_nat_tri_lo", none), self.s.m.private_global("walk_nat_tri_hi", word)],
                hidden: (check_mode && masked).then(|| self.s.m.private_global("walk_nat_hidden", word)),
                had: check_mode.then(|| self.s.m.private_global("walk_nat_had", word)),
            }
        });
        // Check mode: the counts buffer, where this program's counts begin,
        // and per lane whether its last trace missed (0 until it traces).
        let check = check_mode.then(|| {
            let counts = self.s.root_uav_handle(SLOT_RT_COUNTS);
            let base = self.host_word(RootType::Other(USER_RT_COUNTS), 0, 0);
            let hit = self.s.m.i32(0);
            let missed = self.s.m.private_global("walk_missed", hit);
            HardwareCheck { counts, base, missed }
        });
        if let Some(hw) = self.hw.as_mut() {
            hw.made = Some(HardwareMade {
                query,
                table,
                views,
                slot,
                from,
                guide,
                guided,
                native,
                check,
            });
        }
    }

    /// At the end of a block a lane leaves to start a walk (the resets of
    /// [`super::super::walks::Nest`]): no trace of an earlier walk holds
    /// for it, and its boxes are tested from the ray's origin until it
    /// traces again.
    pub(super) fn hw_reset(&mut self) {
        let Some(made) = self.hw.as_ref().and_then(|h| h.made) else {
            return;
        };
        let c = self.cur;
        let (none, origin) = (self.s.m.i32(u32::MAX), self.s.m.f32(0));
        self.s.m.store(c, made.slot, none);
        self.s.m.store(c, made.from, origin);
        // (nor has a trace told the new walk anything)
        if let Some(guide) = made.guide {
            let nothing = self.s.m.i32(bvh::GUIDE_NONE);
            self.s.m.store(c, guide, nothing);
        }
        // (check mode: no trace of this walk has missed yet)
        if let Some(check) = made.check {
            let hit = self.s.m.i32(0);
            self.s.m.store(c, check.missed, hit);
        }
        // (native: the new walk has tested no node, has no instance entered
        // or declined, and hands no leaf)
        if let Some(n) = made.native {
            let (start, minus, none) = (self.s.m.i32(bvh::NAT_START), self.s.m.i32(u32::MAX), self.s.m.i32(bvh::NONE));
            self.s.m.store(c, n.state, start);
            self.s.m.store(c, n.cur, minus);
            self.s.m.store(c, n.skip, minus);
            self.s.m.store(c, n.tri[0], none);
            if let Some(had) = n.had {
                let unseen = self.s.m.i32(0);
                self.s.m.store(c, had, unseen);
            }
        }
        // (check guided: the new walk has no triangle of the card's yet, so
        // a test of the last walk's is not counted as one of its own; only
        // where a lane walk is guided, the wave walks keeping none)
        let lanes = self.hw.as_ref().is_some_and(|h| h.walks.nests.iter().any(|n| matches!(n.shape, Shape::Lane { .. })));
        if let (true, Some(gc)) = (lanes, made.guided.and_then(|g| g.check)) {
            let none = self.s.m.i32(bvh::NONE);
            self.s.m.store(c, gc.triangle[0], none);
        }
    }

    /// For the node test `site` of a walk asking the hardware, under its
    /// lane guard: where along the ray its box test begins (an `f32`, 0 or
    /// more). A node in a top level the host mirrors is a test in world
    /// space, which traces the card's structure of that level when this
    /// walk has no trace of it with this ray yet ([`Lower::hw_world`]);
    /// the bottom levels' nodes are tested from where that trace left the
    /// walk. None: a node test of no such walk (its boxes tested from the
    /// origin). In check mode the walk traces but begins at the origin.
    fn hw_bound(&mut self, site: Site, low: V, high: V, ray: &Ray) -> Option<V> {
        let hw = self.hw.as_ref()?;
        let nest = *hw.walks.nest_of.get(&site)?;
        let made = hw.made?;
        let check = hw.check;
        // The wave shape's bottom-level test is in a bottom level always:
        // no row of the table can hold its node.
        let shape = hw.walks.nests.get(nest)?.shape;
        let world = !matches!(shape, Shape::Wave { bottom, .. } if bottom == site);
        // (lane walks only are guided to the title's leaf: `guide.rs`)
        let guided = made.guided.is_some() && matches!(shape, Shape::Lane { .. });
        if world {
            self.hw_world(made, low, high, ray, guided);
        }
        if check {
            return Some(self.s.m.f32(0));
        }
        let c = self.cur;
        Some(self.s.m.load(c, made.from))
    }

    /// The world test of a walk asking the hardware: the slot table's row
    /// holding the node at `low`/`high` (the first, if rows overlapped), and
    /// when there is one and the lane's last trace in this walk was not of
    /// that slot with this ray (or missed short of today's extent), a trace
    /// of the slot's structure. Leaves `self.cur` at the block after.
    ///
    /// Outside check mode the rows are read once a walk, at its first node
    /// test (the top level's root): a lane whose slot is no longer -1 skips
    /// all of it, whether it traced (its slot 0 or more) or was marked
    /// [`UNASSISTED`] (no row held the root, or its ray could not be
    /// traced). Within one walk the world ray stays the same and its extent
    /// only shortens, so neither the rows nor the query can say anything
    /// new, and a bottom level's node, tested with the ray in instance
    /// space, is never matched against the rows; the walk's resets put -1
    /// back before the next walk. Check mode keeps the whole test at every
    /// node, to count changes of slot. `guided`: a lane walk the card
    /// guides, whose trace is told the row's start and the node too.
    fn hw_world(&mut self, made: HardwareMade, low: V, high: V, ray: &Ray, guided: bool) {
        // (Outside check mode: decided in this walk already, nothing to do.)
        let skip = if made.check.is_none() {
            let c = self.cur;
            let none = self.s.m.i32(u32::MAX);
            let last = self.s.m.load(c, made.slot);
            let traced = self.s.m.cmp(c, pred::NE, last, none);
            let (scan, after) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(c, Term::CondBr(traced, after, scan));
            self.cur = scan;
            Some(after)
        } else {
            None
        };
        let c = self.cur;
        let i1 = self.s.t.i1;
        self.s.flags |= flags::INT64;
        let node = self.join64(low, high);
        // (native: the starts too, for the seal's comparison below)
        let native = made.guided.filter(|_| self.hw.as_ref().is_some_and(|h| h.native));
        let (mut k, header) = self.hw_rows(made.table, node, guided || native.is_some());
        let (zero, none) = (self.s.m.i32(0), self.s.m.i32(u32::MAX));
        // Native: a wave walk, like a lane's, is traced only where the seal
        // says the slot is whole (`native.rs`); else it has no slot and runs
        // as the console's. Where the bytes are: the seal is in the leaf
        // tables' buffer on the card, read here by the lane.
        let c = match native {
            Some(kept) => {
                let found = self.s.m.cmp(c, pred::SGE, k, zero);
                let whole = self.nat_sealed(kept.leaves, k, found, header);
                if let Some(check) = made.check {
                    let (c, on) = (self.cur, self.s.m.bool(true));
                    let unsealed = self.s.m.bin(c, Bin::Xor, whole, on);
                    let not_whole = self.s.m.bin(c, Bin::And, found, unsealed);
                    // Once a walk, as UNASSISTED is: only at its first world
                    // test, where the slot is still -1 (a not-whole walk's
                    // slot is marked unassisted after that test).
                    let last = self.s.m.load(c, made.slot);
                    let fresh = self.s.m.cmp(c, pred::EQ, last, none);
                    let not_whole = self.s.m.bin(c, Bin::And, not_whole, fresh);
                    self.hw_count(check, &[(rt_count::NOT_WHOLE, not_whole)]);
                }
                let c = self.cur;
                k = self.s.m.select(c, whole, k, none);
                c
            }
            None => c,
        };
        let mirrored = self.s.m.cmp(c, pred::SGE, k, zero);
        // Is the query this walk's trace of slot k? Only then is it read:
        // the lane has traced it, with this ray or another.
        let last = self.s.m.load(c, made.slot);
        // A walk whose world test finds no slot before it ever traced runs
        // as the console's: the lane's slot is then marked with a number no
        // slot has. Outside check mode its later tests skip the rows (this
        // was its root); in check mode they are not counted again (and a
        // slot found later traces, as with -1, and counts as a change of
        // slot), the walk counted once.
        let unmirrored = self.s.m.cmp(c, pred::SLT, k, zero);
        let fresh = self.s.m.cmp(c, pred::EQ, last, none);
        let unassisted = self.s.m.bin(c, Bin::And, unmirrored, fresh);
        let marked = self.s.m.i32(UNASSISTED);
        let slot = self.s.m.select(c, unassisted, marked, last);
        self.s.m.store(c, made.slot, slot);
        let c = match made.check {
            Some(check) => {
                self.hw_count(check, &[(rt_count::UNASSISTED, unassisted)]);
                self.cur
            }
            None => c,
        };
        let same_slot = self.s.m.cmp(c, pred::EQ, k, last);
        let known = self.s.m.bin(c, Bin::And, mirrored, same_slot);
        let (ask, decide) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(known, ask, decide));
        self.cur = ask;
        let q = made.query;
        let on = self.s.m.bool(true);
        let mut same = on;
        // (as integers: a driver's fast-math may not fold them; a -0 for a
        // +0 only traces again)
        for a in 0..3u8 {
            for (what, mine) in [
                (QueryVector::WorldRayOrigin, ray.origin[a as usize]),
                (QueryVector::WorldRayDirection, ray.direction[a as usize]),
            ] {
                let traced = self.s.query_vector(ask, q, what, a);
                let traced = self.as_int(traced);
                let mine = self.as_int(mine);
                let eq = self.s.m.cmp(ask, pred::EQ, traced, mine);
                same = self.s.m.bin(ask, Bin::And, same, eq);
            }
        }
        // A miss says nothing past the distance it was traced to: a longer
        // ray traces again.
        let status = self.s.query(ask, q, Query::CommittedStatus);
        let t = self.s.query(ask, q, Query::CommittedRayT);
        let nothing = self.s.m.i32(committed::NOTHING);
        let missed = self.s.m.cmp(ask, pred::EQ, status, nothing);
        let longer = self.s.m.cmp(ask, pred::OGT, ray.extent, t);
        let short = self.s.m.bin(ask, Bin::And, missed, longer);
        let fresh = self.s.m.bin(ask, Bin::Xor, short, on);
        let keep = self.s.m.bin(ask, Bin::And, same, fresh);
        self.s.m.terminate(ask, Term::Br(decide));
        // Trace again where the node is mirrored and the query is not kept.
        let off = self.s.m.bool(false);
        let kept = self.s.m.phi(decide, i1);
        self.s.m.set_phi(kept, vec![(off, c), (keep, ask)]);
        let stale = self.s.m.bin(decide, Bin::Xor, kept, on);
        let retrace = self.s.m.bin(decide, Bin::And, mirrored, stale);
        let (trace, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(decide, Term::CondBr(retrace, trace, join));
        let guiding = guided.then_some([header[0], header[1], low, high]);
        self.hw_trace(made, k, last, ray, trace, join, guiding);
        self.cur = join;
        // (Both ways meet past the test.)
        if let Some(after) = skip {
            self.s.m.terminate(join, Term::Br(after));
            self.cur = after;
        }
    }

    /// The trace of slot `k`'s structure with the node test's ray, from the
    /// block `trace` on, every path ending in a branch to `join`: the lane
    /// then keeps `k` and where its walk begins (below a triangle hit's
    /// distance, else the origin), or the origin and no slot for a ray the
    /// card cannot be given (a NaN or an infinity in its origin or
    /// direction, a direction of zeros, an extent not above 0 or a NaN):
    /// [`UNASSISTED`] outside check mode, so the walk's later node tests
    /// skip the rows, and -1 in check mode, which tests at every node.
    /// `last`: the lane's slot before it (check mode counts a change of
    /// slot). `guiding`, for a lane walk the card guides: the start of the
    /// slot's row (its top level's header) and the node tested, low and
    /// high dwords; a triangle hit then guides the walk ([`Lower::hw_guide`]).
    #[allow(clippy::too_many_arguments)]
    fn hw_trace(&mut self, made: HardwareMade, k: V, last: V, ray: &Ray, trace: usize, join: usize, guiding: Option<[V; 4]>) {
        let (none, at_origin) = (self.s.m.i32(u32::MAX), self.s.m.f32(0));
        let untraced = if made.check.is_some() { none } else { self.s.m.i32(UNASSISTED) };
        self.cur = trace;
        let fine = self.hw_finite(trace, ray);
        let (cast, refused) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(trace, Term::CondBr(fine, cast, refused));
        // Not traced: the walk is the title's alone.
        self.s.m.store(refused, made.slot, untraced);

        self.s.m.store(refused, made.from, at_origin);
        // (a ray the card was not given tells the walk nothing)
        if let Some(guide) = made.guide {
            let nothing = self.s.m.i32(bvh::GUIDE_NONE);
            self.s.m.store(refused, guide, nothing);
        }
        if let Some(check) = made.check {
            let hit = self.s.m.i32(0);
            self.s.m.store(refused, check.missed, hit);
        }
        self.s.m.terminate(refused, Term::Br(join));
        // The trace: every instance (mask 0xFF), no flags of its own beyond
        // the query's; from 0 to the extent the title tests boxes to.
        let index = self.s.m.bin(cast, Bin::Add, made.views, k);
        let structure = self.s.structure_handle(cast, index, true);
        let (no_flags, every) = (self.s.m.i32(ray_flags::NONE), self.s.m.i32(0xFF));
        let desc = RayDesc {
            origin: ray.origin,
            t_min: at_origin,
            direction: ray.direction,
            t_max: ray.extent,
        };
        let q = made.query;
        self.s.trace_ray_inline(cast, q, structure, no_flags, every, &desc);
        let (step, candidate_block, done) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(cast, Term::Br(step));
        // Proceed's result only as the branch's condition (`Shader::proceed`).
        let more = self.s.proceed(step, q);
        self.s.m.terminate(step, Term::CondBr(more, candidate_block, done));
        // A candidate: the veto's box (everything may be hit from the
        // origin: committed at 0, the walk over), or a triangle, which
        // FORCE_OPAQUE never leaves one but is committed if it is.
        let kind = self.s.query(candidate_block, q, Query::CandidateType);
        let procedural = self.s.m.i32(candidate::PROCEDURAL_PRIMITIVE);
        let is_box = self.s.m.cmp(candidate_block, pred::EQ, kind, procedural);
        let (veto, triangle) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(candidate_block, Term::CondBr(is_box, veto, triangle));
        self.s.commit_procedural(veto, q, at_origin);
        self.s.abort(veto, q);
        self.s.m.terminate(veto, Term::Br(step));
        self.s.commit_triangle(triangle, q);
        self.s.m.terminate(triangle, Term::Br(step));
        // Done: a triangle hit is a bound; a miss or the veto is none.
        self.cur = done;
        let status = self.s.query(done, q, Query::CommittedStatus);
        let t = self.s.query(done, q, Query::CommittedRayT);
        let triangle_hit = self.s.m.i32(committed::TRIANGLE_HIT);
        let hit = self.s.m.cmp(done, pred::EQ, status, triangle_hit);
        let start = self.hw_start(t);
        let start = self.s.m.select(done, hit, start, at_origin);
        self.s.m.store(done, made.slot, k);
        self.s.m.store(done, made.from, start);
        // Where a walk ends on the card's miss: a trace that committed
        // nothing tells it so; a triangle hit (a bound only) and the veto's
        // box (anything may be hit) tell it nothing.
        if let Some(guide) = made.guide {
            let nothing = self.s.m.i32(committed::NOTHING);
            let none_hit = self.s.m.cmp(done, pred::EQ, status, nothing);
            let (miss, told) = (self.s.m.i32(bvh::GUIDE_MISS), self.s.m.i32(bvh::GUIDE_NONE));
            let word = self.s.m.select(done, none_hit, miss, told);
            self.s.m.store(done, guide, word);
        }
        // Check mode: the trace counted, how it ended, whether it missed
        // kept for the title's hits that follow, and a slot other than the
        // one this walk traced before.
        if let Some(check) = made.check {
            let nothing = self.s.m.i32(committed::NOTHING);
            let missed = self.s.m.cmp(done, pred::EQ, status, nothing);
            let procedural = self.s.m.i32(committed::PROCEDURAL_PRIMITIVE_HIT);
            let vetoed = self.s.m.cmp(done, pred::EQ, status, procedural);
            let (one, hit) = (self.s.m.i32(1), self.s.m.i32(0));
            let word = self.s.m.select(done, missed, one, hit);
            self.s.m.store(done, check.missed, word);
            let had = self.s.m.cmp(done, pred::NE, last, none);
            let other = self.s.m.cmp(done, pred::NE, last, k);
            let changed = self.s.m.bin(done, Bin::And, had, other);
            let traced = self.s.m.bool(true);
            self.hw_count(
                check,
                &[
                    (rt_count::TRACED, traced),
                    (rt_count::MISSED, missed),
                    (rt_count::VETOED, vetoed),
                    (rt_count::SLOT_CHANGES, changed),
                ],
            );
        }
        // A lane walk the card guides: a triangle hit is checked against the
        // title's instance and leaf, and guides the walk where it holds. Only
        // a walk's first trace guides it: check mode traces again where a
        // ray's bits differ, and a walk guided twice would be handed its
        // instance again at every return to the root.
        if let (Some(at), Some(guided), Some(guide)) = (guiding, made.guided, made.guide) {
            let c = self.cur;
            let (hit_block, after) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(c, Term::CondBr(hit, hit_block, after));
            self.cur = hit_block;
            let first = self.s.m.cmp(hit_block, pred::EQ, last, none);
            self.hw_guide(guided, guide, q, at, first, ray.extent);
            let hit_end = self.cur;
            self.s.m.terminate(hit_end, Term::Br(after));
            self.cur = after;
        }
        let end = self.cur;
        self.s.m.terminate(end, Term::Br(join));
    }

    /// Whether the card can be given `ray`, made in `block`: an origin and a
    /// direction of finite floats, the direction not all zeros, and an extent
    /// above +0 that is a number or +infinity (DXR's TMax may be it). Shared
    /// by the guided trace and the driven walk's (`native.rs`). Every lane
    /// in the block runs it, in the shader of the title's thread.
    fn hw_finite(&mut self, block: usize, ray: &Ray) -> V {
        // Finite: below the infinities' exponent once the sign is gone (in
        // integers, as `is_nan_f32`).
        let (sign, infinity, zero) = (self.s.m.i32(0x7FFF_FFFF), self.s.m.i32(0x7F80_0000), self.s.m.i32(0));
        let mut fine = self.s.m.bool(true);
        let mut moving = self.s.m.bool(false);
        for a in 0..3 {
            for (x, direction) in [(ray.origin[a], false), (ray.direction[a], true)] {
                let bits = self.as_int(x);
                let size = self.s.m.bin(block, Bin::And, bits, sign);
                let finite = self.s.m.cmp(block, pred::IULT, size, infinity);
                fine = self.s.m.bin(block, Bin::And, fine, finite);
                if direction {
                    let some = self.s.m.cmp(block, pred::NE, size, zero);
                    moving = self.s.m.bin(block, Bin::Or, moving, some);
                }
            }
        }
        // The extent: above +0, +infinity at most (DXR's TMax may be it).
        let extent = self.as_int(ray.extent);
        let positive = self.s.m.cmp(block, pred::SGT, extent, zero);
        let number = self.s.m.cmp(block, pred::IULE, extent, infinity);
        fine = self.s.m.bin(block, Bin::And, fine, moving);
        fine = self.s.m.bin(block, Bin::And, fine, positive);
        self.s.m.bin(block, Bin::And, fine, number)
    }

    /// The slot table's rows (`table`, the buffer of [`SLOT_RT_TABLE`])
    /// searched for the one that holds `node`, a 64-bit title address, in
    /// the current block `self.cur`: the slot's number (-1 for none) and,
    /// where `starts`, the row's start, low and high dwords (zeros else).
    /// The rows are read last to first so the first that holds the node is
    /// kept: the start, the length and whether it may be traced (a row of
    /// zeros holds nothing; a row being rewritten is not traced until its
    /// last dword is set again). Sixteen loads of four dwords from the
    /// table, which the host keeps in an upload buffer; the title's thread
    /// runs it, in the lanes the node test's guard lets through.
    fn hw_rows(&mut self, table: V, node: V, starts: bool) -> (V, [V; 2]) {
        let c = self.cur;
        let (i32t, i64t, res) = (self.s.t.i32, self.s.m.int(64), self.s.t.res_ret);
        let (undef, all, align) = (self.s.m.undef(i32t), self.s.m.i8(0xF), self.s.m.i32(4));
        let (zero, none) = (self.s.m.i32(0), self.s.m.i32(u32::MAX));
        let mut k = none;
        // (a guided walk: the start of the row kept, its top level's header)
        let mut header = [zero; 2];
        for r in (0..RT_SLOTS).rev() {
            let at = self.s.m.i32(r * RT_ROW_BYTES);
            let row = self.s.op(c, "rawBufferLoad.f32", Attr::ReadOnly, res, 139, &[table, at, undef, all, align]);
            let words: [V; 4] = std::array::from_fn(|n| {
                let f = self.s.m.extract(c, row, n as u32);
                self.as_int(f)
            });
            let start = self.join64(words[0], words[1]);
            let len = self.s.m.cast(c, Cast::ZExt, words[2], i64t);
            // (node - start) < len, unsigned: inside, past the start
            let past = self.s.m.bin(c, Bin::Sub, node, start);
            let inside = self.s.m.cmp(c, pred::IULT, past, len);
            let traced = self.s.m.cmp(c, pred::NE, words[3], zero);
            let here = self.s.m.bin(c, Bin::And, inside, traced);
            let slot = self.s.m.i32(r);
            k = self.s.m.select(c, here, slot, k);
            if starts {
                header = [self.s.m.select(c, here, words[0], header[0]), self.s.m.select(c, here, words[1], header[1])];
            }
        }
        (k, header)
    }

    /// Check mode, in the triangle test's block of a walk asking the
    /// hardware: the title's own hit (`triangle`, the test's four result
    /// dwords) counted when it is one, a distance of 0 or more short of the
    /// extent; and of those, the ones nearer than where the walk's boxes
    /// would be tested from (the bound passed) and the ones in a walk whose
    /// trace missed. Leaves `self.cur` at the block after.
    fn hw_candidates(&mut self, triangle: &[V; 4], ray: &Ray) {
        let Some(made) = self.hw.as_ref().and_then(|h| h.made) else {
            return;
        };
        let Some(check) = made.check else {
            return;
        };
        let c = self.cur;
        // A hit: not the miss's numerator (as bits; the miss's is +inf).
        let miss = self.s.m.i32(bvh::MISS[0].to_bits());
        let hit = self.s.m.cmp(c, pred::NE, triangle[0], miss);
        // Its distance, the numerator over the denominator (ordered
        // compares: a NaN is no candidate).
        let (num, den) = (self.as_float(triangle[0]), self.as_float(triangle[1]));
        let t = self.s.m.bin(c, Bin::SDiv, num, den);
        let fzero = self.s.m.f32(0);
        let ahead = self.s.m.cmp(c, pred::OGE, t, fzero);
        let short = self.s.m.cmp(c, pred::OLT, t, ray.extent);
        let candidate = self.s.m.bin(c, Bin::And, hit, ahead);
        let candidate = self.s.m.bin(c, Bin::And, candidate, short);
        // Nearer than the bound (0 when the walk has none: never nearer).
        let from = self.s.m.load(c, made.from);
        let near = self.s.m.cmp(c, pred::OLT, t, from);
        let before = self.s.m.bin(c, Bin::And, candidate, near);
        // In a walk whose trace missed.
        let missed = self.s.m.load(c, check.missed);
        let zero = self.s.m.i32(0);
        let missed = self.s.m.cmp(c, pred::NE, missed, zero);
        let on_miss = self.s.m.bin(c, Bin::And, candidate, missed);
        self.hw_count(
            check,
            &[(rt_count::CANDIDATES, candidate), (rt_count::BEFORE_BOUND, before), (rt_count::ON_MISS, on_miss)],
        );
    }

    /// Check mode: adds, for each `(count, condition)`, the lanes here where
    /// the condition holds to the program's count (`shader.rs` `rt_count`):
    /// summed over the wave, then added by its first lane, one atomic add
    /// a count, and only when one of them is not 0. A count is 64-bit, its
    /// low dword added to and the carry, when the add went past it, added
    /// to the high one. Starts in the current block and leaves `self.cur`
    /// at the block after.
    fn hw_count(&mut self, check: HardwareCheck, counts: &[(u32, V)]) {
        let c = self.cur;
        let (i32t, i1t) = (self.s.t.i32, self.s.t.i1);
        let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
        let (sum, unsigned) = (self.s.m.i8(0), self.s.m.i8(1));
        // Each count over the wave's lanes that are here.
        let mut totals = Vec::with_capacity(counts.len());
        let mut any = self.s.m.bool(false);
        for &(n, holds) in counts {
            let lane = self.s.m.select(c, holds, one, zero);
            let total = self.s.op(c, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[lane, sum, unsigned]);
            let some = self.s.m.cmp(c, pred::NE, total, zero);
            any = self.s.m.bin(c, Bin::Or, any, some);
            totals.push((n, total));
        }
        let first = self.s.op(c, "waveIsFirstLane", Attr::NoUnwind, i1t, 110, &[]);
        self.s.flags |= flags::WAVE_OPS;
        let adding = self.s.m.bin(c, Bin::And, first, any);
        let (add, carry, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(adding, add, join));
        // The wave's first lane: each count's low dword, and whether its add
        // went past 2^32 (what was there is more than all ones less the add).
        let (iu, code, ones) = (self.s.m.undef(i32t), self.s.m.i32(0), self.s.m.i32(u32::MAX));
        let mut carries = Vec::with_capacity(totals.len());
        let mut past = self.s.m.bool(false);
        for &(n, total) in &totals {
            let at = self.s.m.i32(n * RT_COUNT_BYTES);
            let byte = self.s.m.bin(add, Bin::Add, check.base, at);
            let was = self.s.op(add, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[check.counts, code, byte, iu, iu, total]);
            let room = self.s.m.bin(add, Bin::Xor, total, ones);
            let over = self.s.m.cmp(add, pred::IUGT, was, room);
            past = self.s.m.bin(add, Bin::Or, past, over);
            carries.push((byte, over));
        }
        self.s.m.terminate(add, Term::CondBr(past, carry, join));
        // A carry (once in 2^32 of a count): the high dwords.
        let four = self.s.m.i32(4);
        for (byte, over) in carries {
            let high = self.s.m.bin(carry, Bin::Add, byte, four);
            let up = self.s.m.select(carry, over, one, zero);
            self.s.op(carry, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[check.counts, code, high, iu, iu, up]);
        }
        self.s.m.terminate(carry, Term::Br(join));
        self.cur = join;
    }

    /// [`bvh::hw_start`] of `t`, in the current block, the same float
    /// operations in the same order.
    fn hw_start(&mut self, t: V) -> V {
        let c = self.cur;
        let slack = self.s.m.f32(bvh::HW_START_SLACK.to_bits());
        let near = self.s.m.f32(bvh::HW_START_NEAR.to_bits());
        let part = self.s.m.bin(c, Bin::Mul, t, slack);
        let less = self.s.m.bin(c, Bin::Sub, t, part);
        let less = self.s.m.bin(c, Bin::Sub, less, near);
        let fzero = self.s.m.f32(0);
        self.binary(35, less, fzero)
    }
}
