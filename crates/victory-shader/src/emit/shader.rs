//! A DXIL vertex, pixel, compute or mesh shader under construction: the module,
//! the `dx.op` declarations it calls, its signatures and bound resources,
//! and the metadata and container that wrap it up (SM 6.6, validator 1.6).

use super::bitcode::{Attr, Md, Module, Ty, V};
use super::container::{self, Binding, Psv, SigElement};

/// Where the shader reads its user data: `b0` in this space.
pub const USER_DATA_SPACE: u32 = 0;
/// Where immediate samplers are bound: `s<n>` in this space.
pub const SAMPLER_SPACE: u32 = 0;
/// Where root CBVs and SRVs are bound: `b<root parameter index>` and
/// `t<root parameter index>` in this space.
pub const ROOT_CBV_SPACE: u32 = 1;

/// The root SRV `t<SLOT_STRIDES>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads buffers through descriptors it picks from the view heap at an
/// index it computes (SM 6.6 dynamic resources): a raw buffer of
/// [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the bytes per
/// element of the buffer view at heap slot `i` (0: none or not a buffer).
/// The console's descriptor holds that stride and its hardware multiplies
/// the element index by it; the program's code does not say it, and the
/// used-resource list only names what tables hold. A shader that has this
/// root SRV also tells the host that the buffer views of the whole heap
/// must be ready when it runs, not only those its tables name.
pub const SLOT_STRIDES: u8 = 255;
/// The same table of strides and format kinds as [`SLOT_STRIDES`], bound for
/// shaders that only inspect views from descriptor tables (`RootType::Table`).
/// Kept distinct from [`SLOT_STRIDES`] so the host binds the table without
/// running the full bindless heap buffer sweep.
pub const SLOT_TABLE_STRIDES: u8 = 252;
/// Root SRV of guest buffer addresses by resource-heap slot. The first
/// 64-bit entry holds the title slot count, followed by one address per
/// title slot and a zero address for an out-of-range index.
pub const SLOT_VIEW_ADDRESSES: u8 = 250;
/// The program's constant table ([`super::HostShader::code_table`]): a raw
/// root SRV in [`ROOT_CBV_SPACE`] the host fills once per shader. Kept in the
/// shader as an internal constant array, the table becomes a SPIR-V `Private`
/// per-thread array on the host that NVIDIA's Vulkan driver puts in permanent
/// per-thread scratch VRAM (~125 MB per KB of table).
/// Non-PS stages (`cs`, `vs`, `ms`) bind [`SLOT_CODE_TABLE`] (`249`); pixel
/// shaders bind [`SLOT_CODE_TABLE_PS`] (`248`) so both stages can coexist in a
/// shared Vulkan push-constant root table without colliding.
/// `VICTORY_CODE_TABLE_PRIVATE=1` keeps the old in-shader array.
pub const SLOT_CODE_TABLE: u8 = 249;
/// Pixel-stage counterpart of [`SLOT_CODE_TABLE`] in [`ROOT_CBV_SPACE`].
pub const SLOT_CODE_TABLE_PS: u8 = 248;
/// The bits of a [`SLOT_STRIDES`] dword that hold the stride.
pub const VIEW_STRIDE_BITS: u32 = (1 << 30) - 1;
/// In a [`SLOT_STRIDES`] dword: a typed buffer view of an integer format
/// (`UINT` or `SINT`), whose 16-bit typed accesses (`_d16`) pass bits.
/// (After VIctory 4243a96a.)
pub const VIEW_INTEGER: u32 = 1 << 31;
/// With [`VIEW_INTEGER`]: a signed (`SINT`) format.
pub const VIEW_SIGNED: u32 = 1 << 30;
/// Dwords of the [`SLOT_STRIDES`] buffer: heap indices are clamped to it.
pub const SLOT_STRIDES_COUNT: u32 = 1 << 21;

/// Title memory by address (`resource::MEMORY`): console code reads and
/// writes through raw 40-bit addresses it takes from root constants,
/// descriptors and other memory (the ray-tracing structure builder and the
/// programs that walk its structures). The host keeps copies of the title
/// memory shaders use; a shader with such an access finds the copy by the
/// address:
///
/// - the root SRV `t<SLOT_MEMORY>` in [`ROOT_CBV_SPACE`] is a directory of
///   [`MEMORY_PAGES`] entries of two dwords, one per 64 KiB of title
///   address space: the number of the host copy holding that page (0: none
///   yet; with [`MEMORY_READ_ONLY`]: stores there are dropped) and the page's
///   byte offset in that copy;
/// - copy `n` is the raw buffer view at view-heap slot `base + n`, `base`
///   the user-data dword of kind [`USER_MEMORY_BASE`]; slot `base` itself
///   reads zeros and drops writes;
/// - the root UAV `u<SLOT_FAULTS>` takes the page numbers of accesses that
///   found no copy ([`MEMORY_FAULTS`] dwords, dword 0 a sink), which the
///   host reads afterwards to make those copies for the frames to come.
pub const SLOT_MEMORY: u8 = 254;
/// See [`SLOT_MEMORY`].
pub const SLOT_FAULTS: u8 = 253;
/// With `VICTORY_SAMPLED_MARKS=1`: the root UAV `u<SLOT_SAMPLED>` in
/// [`ROOT_CBV_SPACE`], one bit per view heap slot ([`SAMPLED_MARKS`]
/// dwords), set by every texture read or sample through a slot picked from
/// the heap. The host reads from it which of the textures shaders pick by
/// index they use.
pub const SLOT_SAMPLED: u8 = 251;
/// Dwords of the [`SLOT_SAMPLED`] buffer: a bit for each of 2^22 slots
/// (the largest host view heap, raw twins included).
pub const SAMPLED_MARKS: u32 = 1 << 17;
/// Root UAV `u<SLOT_MEET>`: three dwords the face-relocation compute adds to,
/// meetings, wait iterations and wait atomics. Ours, not the title's.
pub const SLOT_MEET: u8 = 252;

/// The root UAV `u<SLOT_PAIR_MISSES>` in [`ROOT_CBV_SPACE`]: where the two
/// host waves of a console wave note a meeting that ran out (one half waited
/// its bound for the other, `lower/pair.rs`). [`PAIR_MISS_ENTRIES`] pairs of
/// dwords: a program's key ([`program_key`] of its container) at entry
/// `key % PAIR_MISS_ENTRIES`, then the number of waves that ran out. The host
/// reads it back and names the programs in its frame log.
pub const SLOT_PAIR_MISSES: u8 = 250;
/// Entries of the [`SLOT_PAIR_MISSES`] buffer (two dwords each).
pub const PAIR_MISS_ENTRIES: u32 = 256;

/// The 32-bit key a translated program notes in [`SLOT_PAIR_MISSES`] by: the
/// FNV-1a hash of its container's bytes, which the host computes the same way
/// for the containers it translates.
pub fn program_key(container: &[u8]) -> u32 {
    container
        .iter()
        .fold(0x811C_9DC5u32, |h, &b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193))
}

/// Entries of the [`SLOT_MEMORY`] directory: title addresses below 128 GiB.
pub const MEMORY_PAGES: u32 = 1 << 21;
/// In a directory entry's first dword: shaders do not store there by address
/// (a title buffer the structure builder has not been given to write).
pub const MEMORY_READ_ONLY: u32 = 1 << 31;
/// Dwords of the [`SLOT_FAULTS`] buffer.
pub const MEMORY_FAULTS: u32 = 4096;
/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot of the memory copies' views ([`SLOT_MEMORY`]).
pub const USER_MEMORY_BASE: u32 = 0x100;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address of the buffer view at dword `dword` of the
/// descriptor table of root parameter `slot`; [`USER_VIEW_ADDRESS`] + 1:
/// its bits from 32 up. (Console code reads the address out of a buffer
/// descriptor and uses it as a pointer.)
pub const USER_VIEW_ADDRESS: u32 = 0x101;
/// `RootType::Other` code of a user-data dword the host computes: the
/// bytes (0 to 15) by which the raw view the host binds for the root view
/// of root parameter `slot` begins before the title's address. A raw view
/// begins on 16 bytes of its host buffer; the console's root views begin
/// anywhere (the structure builder's counters sit at addresses ending in
/// 4 and c). The shader adds the dword to every byte offset through that
/// view. Asked for every root UAV.
pub const USER_VIEW_BIAS: u32 = 0x103;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address in the root view of root parameter `slot`;
/// [`USER_ROOT_ADDRESS`] + 1: its bits from 32 up. Programs with a spilled
/// user-data table (the ray-tracing structure builder's) reach what their
/// root views name as title memory by address ([`SLOT_MEMORY`]): a root view
/// has no size, and the host's copy of what it names may end in the middle of
/// it (a structure of megabytes crosses the 4 MiB windows).
pub const USER_ROOT_ADDRESS: u32 = 0x104;
/// `RootType::Other` code of a user-data dword the host sets at a dispatch
/// counted in threads (the console's `DispatchX`): how many of the threads
/// numbered along X run (0: all of every group). The metadata's `dword` is
/// the group's width. Asked for by the structure builder's programs
/// ([`crate::spill::is_spilled`]).
pub const USER_DISPATCH_THREADS_X: u32 = 0x106;
/// `RootType::Other` code of a user-data dword the host sets at a draw of a
/// pixel program translated for the console's sample mask
/// ([`super::with_pixel_mask`]): bit `i` set when pixel `i` of each 2x2 quad
/// is drawn (`i` = x & 1 | (y & 1) << 1 in render-target pixels). The
/// console's `OMSetSampleMaskX` gives 16 sample bits a pixel; a host target of
/// one sample keeps a pixel when its sample 0 bit is set.
pub const USER_PIXEL_MASK: u32 = 0x108;

/// The card's ray tracing cores for the title's walks (`VICTORY_RT_HW`):
/// the host builds DXR structures from the title's own builder calls and
/// mirrors each top level the title builds into one of [`RT_SLOTS`] fixed
/// slots of its own. A walk learns which slot holds the top level it is
/// in by the node address it tests, however the program came by that
/// address (a view in a table, a dword it loaded, a register it shifted):
///
/// - the root SRV `t<SLOT_RT_TABLE>` in [`ROOT_CBV_SPACE`] is a raw buffer
///   of [`RT_SLOTS`] rows of four dwords: the low and high dwords of the
///   title address of the top level held in that slot, its length in
///   bytes, and 1 while the slot may be traced; a row of zeros is a slot
///   not to be traced (none tied, not built yet, or too old);
/// - slot `n`'s structure is the RTAS view at view-heap slot `base + n`,
///   `base` the user-data dword of kind [`USER_RT_VIEWS`] (read through
///   [`Shader::structure_handle`]).
///
/// The host writes the table from the CPU (an upload buffer it keeps
/// mapped); the shader only reads it, one row per node it looks up.
pub const SLOT_RT_TABLE: u8 = 251;
/// Rows of the [`SLOT_RT_TABLE`] table, and RTAS views from
/// [`USER_RT_VIEWS`] on: the host's top-level slots (`victory-gpu`'s
/// `rt::TOP_SLOTS` is the same number).
pub const RT_SLOTS: u32 = 16;
/// Bytes of one row of the [`SLOT_RT_TABLE`] table.
pub const RT_ROW_BYTES: u32 = 16;
/// The root UAV `u<SLOT_RT_COUNTS>` in [`ROOT_CBV_SPACE`] of a shader
/// translated in check mode (`RAY_QUERY_CHECK`): a raw buffer of dwords
/// the walks add their counts to (how often the hardware's answer was
/// used, and how often the title's own walk went past it, which must never
/// happen), each program's from the byte the user-data dword of kind
/// [`USER_RT_COUNTS`] names. The same register number as
/// [`SLOT_RT_TABLE`]: one is a `t` register, the other a `u` one.
pub const SLOT_RT_COUNTS: u8 = 251;
/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot of the RTAS view of top-level slot 0; slot `n`'s is this plus
/// `n` ([`SLOT_RT_TABLE`]). The host holds the run of [`RT_SLOTS`] views
/// and the tables' view ([`RT_LEAF_VIEW`]) for the heap's life and writes
/// them once.
pub const USER_RT_VIEWS: u32 = 0x107;
/// The view of the tables of the title's leaves in a heap's run from
/// [`USER_RT_VIEWS`], past the slots' structures: a raw buffer of
/// [`LEAF_TABLE_BYTES`] (`victory-gpu`'s `rt_leaves.rs`, its `LEAVES_VIEW`),
/// a null raw view when the host has none (it reads zeros). For each
/// bottom level of the host's, a table at a [`RT_LEAF_STEP`]-byte step,
/// named by the instance's contribution (`CommittedInstanceContribution`,
/// its low 24 bits): dword 0 the geometries `g`, dwords 1 to `g + 1` the
/// triangles before each geometry, then per geometry `G` and primitive `P`
/// at dword `2 + g + prefix[G] + P` the title's kind-0 pointer of the
/// triangle node that holds it, `0xffff_ffff` for none. A guided walk
/// (`guide.rs`) reads the entry of the card's hit there and checks it
/// against the node it names.
pub const RT_LEAF_VIEW: u32 = RT_SLOTS;
/// Bytes of the buffer of the [`RT_LEAF_VIEW`]; a table's step past it is
/// none.
pub const LEAF_TABLE_BYTES: u32 = 64 << 20;
/// Bytes of the step a table of the [`RT_LEAF_VIEW`] is named by.
pub const RT_LEAF_STEP: u32 = 256;
/// The byte of the [`RT_LEAF_VIEW`] buffer at which the seal begins (the
/// native walks, `native.rs`): just past the tables. The seal is on the card
/// only, written by passes and read by passes and walks, one slot word of
/// [`RT_SEAL_SLOT_BYTES`] for each of [`RT_SLOTS`]: `[whole, start low,
/// start high, frame]`. A walk traces a slot only while its word says whole
/// (1) with the row's start. (`victory-gpu`'s `rt_leaves.rs` makes the buffer
/// that much longer.)
pub const RT_SEAL_AT: u32 = LEAF_TABLE_BYTES;
/// Bytes of one slot's word of the seal ([`RT_SEAL_AT`]).
pub const RT_SEAL_SLOT_BYTES: u32 = 16;
/// The byte of the [`RT_LEAF_VIEW`] buffer at which the instance places begin
/// (`VICTORY_RT_HW_PLACES`, `native.rs`): one megabyte past [`RT_SEAL_AT`], the
/// seal's own length (`victory-gpu`'s `rt_seal.rs` `SEAL_BYTES`). A table of
/// [`RT_PLACES_COUNT`] dwords for each of [`RT_SLOTS`], [`RT_PLACES_STEP`] bytes
/// apart: for a top level built on the card into slot `s`, dword `q` of its
/// table is the place of the title's instance node whose dword 28 names
/// instance `q` in its low 16 bits, or `0xffff_ffff`. On the card only,
/// written by a pass after the title's own top-level build, read by the walks.
pub const RT_PLACES_AT: u32 = RT_SEAL_AT + (1 << 20);
/// Instances one slot's table of places holds (`victory-gpu`'s `TOP_CAPACITY`).
pub const RT_PLACES_COUNT: u32 = 32_768;
/// Bytes of one slot's table of places ([`RT_PLACES_AT`]).
pub const RT_PLACES_STEP: u32 = RT_PLACES_COUNT * 4;
/// `RootType::Other` code of a user-data dword the host computes: the byte
/// in the [`SLOT_RT_COUNTS`] buffer at which the counts of the dispatch's
/// program begin (check mode only).
pub const USER_RT_COUNTS: u32 = 0x109;

/// The check counts of one program in the [`SLOT_RT_COUNTS`] buffer: one
/// 64-bit count for each of [`rt_count`], its low dword first, added to as
/// two dwords (the high one gets the carry of the low one's add, from the
/// one wave whose add went past it). The host never zeroes them: it reads
/// what they are and takes the last read away.
pub const RT_COUNTS: u32 = 46;
/// Bytes of one count (a low and a high dword).
pub const RT_COUNT_BYTES: u32 = 8;
/// Bytes of one program's counts: the step between two programs'
/// [`USER_RT_COUNTS`] places.
pub const RT_PROGRAM_BYTES: u32 = RT_COUNTS * RT_COUNT_BYTES;

/// Which count of a program's [`RT_COUNTS`] is which (the check modes,
/// `RAY_QUERY_CHECK` and `RAY_QUERY_CHECK_GUIDED`), added up over the
/// program's lanes. From [`GUIDED`](rt_count::GUIDED) on they are the guided
/// lane walks' (`guide.rs`), counted in check guided only: there a guided
/// walk does not end at the card's hit but goes on as the title's whole
/// walk, so what the end would have lost is counted.
pub mod rt_count {
    /// Traces of a top-level slot made (a ray the card could be given).
    pub const TRACED: u32 = 0;
    /// Of those, nothing committed: the card found no hit up to the extent.
    pub const MISSED: u32 = 1;
    /// Of those, the veto's box committed: a bottom level was missing.
    pub const VETOED: u32 = 2;
    /// Hits of the title's own triangle test in a walk asking the hardware
    /// (a distance of 0 or more, short of the extent).
    pub const CANDIDATES: u32 = 3;
    /// Of those, nearer than where the walk's boxes would be tested from
    /// (`bvh::hw_start` of the card's hit): the bound passed, which must
    /// never be.
    pub const BEFORE_BOUND: u32 = 4;
    /// Of those, in a walk whose trace missed: a hit of the title's the
    /// card did not find (a ray on a mesh's border).
    pub const ON_MISS: u32 = 5;
    /// Walks whose first world test found no slot that holds its node, so
    /// they run as the console's whatever the switch says.
    pub const UNASSISTED: u32 = 6;
    /// Traces of a slot other than the one the walk traced before (or after
    /// it ran unassisted): one walk spanning two entries, which the resets
    /// rest on never happening.
    pub const SLOT_CHANGES: u32 = 7;
    /// Lane walks' first traces whose triangle hit checked out against the
    /// title's own top level, in an instance with a table of leaves: the
    /// walks guided (`bvh::GUIDE_ROOT`).
    pub const GUIDED: u32 = 8;
    /// Lane walks' first traces that hit a triangle the title's top level
    /// does not agree with: the instance node the hit's index names does not
    /// say it is that one (its dword 28), the walk is not at the header's
    /// root, the instance lies past a 32-bit pointer, or a page of the
    /// header, the instance or its second half has no copy. Not 0 means the
    /// host's instances are not the title's records in order.
    pub const INSTANCE_BAD: u32 = 9;
    /// Of the walks guided, those whose hit has no leaf to hand over: an
    /// entry out of the table, none, one that is not among the bottom
    /// level's elements, or one the node it names does not hold (a stale or
    /// unread table).
    pub const LEAF_REFUSED: u32 = 10;
    /// Box tests of a guided walk handed its instance at the bottom level's
    /// root: the title entered the instance the card hit.
    pub const ENTERED: u32 = 11;
    /// Of those, the ones handed the hit's leaf (`bvh::GuideBox::Leaf`).
    pub const LEAF_GIVEN: u32 = 12;
    /// Guided walks back at their root with the title's own hit at the
    /// card's (`bvh::GUIDE_DONE`): on, they end there.
    pub const REVISIT_DONE: u32 = 13;
    /// Guided walks that gave up their instance without a box test in it:
    /// back at the root, or a node other than the bottom level's root
    /// tested first (the title's mask or culling skipped the instance, or
    /// it took the root before the instance).
    pub const DECLINED_INSTANCE: u32 = 14;
    /// Guided walks back at their root from inside the instance with no
    /// hit at the card's: the title's code let the triangle go (any-hit,
    /// culling, a ray on an edge).
    pub const DECLINED_TRIANGLE: u32 = 15;
    /// Guided walks, done, whose extent at a later node test is below what
    /// it was when they were done (once a walk): a nearer hit of the
    /// title's that ending at the card's would have lost. Must be 0.
    pub const LATE_COMMIT: u32 = 16;
    /// The title's triangle hits short of the extent in guided walks once
    /// done: work an ended walk skips (0 for a walk that commits its nearest
    /// hit; a program that counts every hit on its way finds them here).
    pub const LATE_CANDIDATE: u32 = 17;
    /// The title's triangle tests of the triangle the card hit, in the leaf
    /// it was handed, and again in the bounded walk after a decline: what
    /// the three counts after it are of. Past `LEAF_GIVEN`, the title's
    /// candidate block ran twice for one triangle.
    pub const LEAF_TESTED: u32 = 18;
    /// Of those, a distance further from the card's than the walks' slack
    /// (`bvh::hit_t_off`), a miss among them.
    pub const T_OFF: u32 = 19;
    /// Of those, barycentrics (the title's I and J over its denominator)
    /// further than `bvh::UV_SLACK` from the card's (`bvh::uv_off`).
    pub const UV_OFF: u32 = 20;
    /// Of those, a face the title's winding and the card's disagree on
    /// (`bvh::facing_off`).
    pub const FACING_OFF: u32 = 21;
    /// Node tests of guided walks until they are done: with
    /// [`GUIDED`] the tests a walk on makes.
    pub const VISITS: u32 = 22;
    /// Guided walks past `bvh::LONG_WALK` node tests before done (a loop
    /// through the root handed back, or the title's restart).
    pub const LONG: u32 = 23;
    /// Walks traced with the native query (`native.rs`): the card drives
    /// them. Native modes only.
    pub const NATIVE: u32 = 24;
    /// Commits passed on to the card: the title's extent shortened at a
    /// candidate it was handed, at `bvh::arrived`.
    pub const COMMITS: u32 = 25;
    /// Lanes that left the driven walk after its trace (an anomaly, or a node
    /// they were not sent to): the title's own walk ran on from the origin.
    pub const NAT_OWN: u32 = 26;
    /// Instances the title entered that the recognised instance mask would
    /// have hidden (`VICTORY_RT_HW_MASK`).
    pub const MASK_WRONG: u32 = 27;
    /// Box and triangle tests of a driven walk in one of its states past the
    /// first test (`bvh::NAT_TOP`, `NAT_ENTER`, `NAT_LEAF`, `NAT_DONE`).
    pub const ROUNDS: u32 = 28;
    /// Walks whose row held the node and whose seal word said the slot is
    /// not whole: they run as the console's.
    pub const NOT_WHOLE: u32 = 29;
    /// Title hits short of the extent in `bvh::NAT_AFTER` (check native):
    /// an upper bound of what the driven walk lost.
    pub const NATIVE_LOST: u32 = 30;
    /// The lane walks left to the title's own walk, told apart by why (check
    /// native only; each lane walk once, the first reason that holds, so this
    /// one and the nine after it add up to [`NAT_OWN`]): the lane was at a
    /// node it was not sent to.
    pub const OWN_STRAY: u32 = 31;
    /// The card's step after the first found an anomaly (a candidate that did
    /// not resolve, or a procedural one, at a later round).
    pub const OWN_LATER: u32 = 32;
    /// At the first step: the candidate was procedural.
    pub const OWN_PROCEDURAL: u32 = 33;
    /// At the first step: a page of the header, the instance node or its
    /// second half had no copy, or the instance lies past a 32-bit pointer.
    /// (An instance node that does not name itself is counted apart, by what
    /// its dword 28 holds: [`OWN_NAMED_LOW`], [`OWN_NAMED_OTHER`],
    /// [`OWN_NAMED_NONE`].)
    pub const OWN_UNMAPPED: u32 = 34;
    /// At the first step: the first node tested is not the header's root.
    pub const OWN_ROOT: u32 = 35;
    /// At the first step: the instance has no table of leaves.
    pub const OWN_NO_TABLE: u32 = 36;
    /// At the first step: the candidate's (geometry, primitive) lies outside
    /// the instance's table.
    pub const OWN_ENTRY_OUT: u32 = 37;
    /// At the first step: the table's entry for it is `bvh::NONE`.
    pub const OWN_NO_ENTRY: u32 = 38;
    /// At the first step: the entry is not one of the bottom level's elements
    /// at the title's instance's base (or a page of its header or node had no
    /// copy).
    pub const OWN_NOT_ELEMENT: u32 = 39;
    /// At the first step: the node the entry names holds another geometry or
    /// primitive.
    pub const OWN_OTHER_LEAF: u32 = 40;
    /// Of [`NATIVE_LOST`], the title's hits in walks in which no step of the
    /// card found a candidate (the card said miss; the title's structure has
    /// a hit).
    pub const LOST_ON_MISS: u32 = 41;
    /// At the first step, with every page of the resolve there: the title's
    /// instance node at the candidate's place does not hold the candidate's
    /// index in all 32 bits of its dword 28, but its low 16 bits do. Exclusive
    /// with the two after it; together with them and [`OWN_UNMAPPED`] they add
    /// up to what [`OWN_UNMAPPED`] counted before the split. With places it is
    /// always 0 (the place proves the low 16 bits).
    pub const OWN_NAMED_LOW: u32 = 42;
    /// As [`OWN_NAMED_LOW`], the low 16 bits of dword 28 differ from the index
    /// and are below the header's instance count (dword 3): the node holds
    /// another instance's number. With places: the table's place holds a node
    /// naming another instance (a stale or unfilled table).
    pub const OWN_NAMED_OTHER: u32 = 43;
    /// As [`OWN_NAMED_LOW`], neither of the above: the low 16 bits are past the
    /// instance count, or no node names the index (with places: the table's
    /// entry is none, never filled, or the conflict value of two nodes that
    /// name one number).
    pub const OWN_NAMED_NONE: u32 = 44;
    /// With places (`VICTORY_RT_HW_PLACES`): instances offered to the title's
    /// walk (a part of entered + declined) whose instance node is not at the
    /// place of the candidate's own index. Not exclusive with any other count.
    pub const PLACE_MOVED: u32 = 45;
}
const _: () = assert!(rt_count::PLACE_MOVED + 1 == RT_COUNTS);

/// Ray flags of DXR (`RAY_FLAG_*`), for [`Shader::ray_query`] and
/// [`Shader::trace_ray_inline`].
pub mod ray_flags {
    pub const NONE: u32 = 0;
    pub const FORCE_OPAQUE: u32 = 0x01;
    pub const FORCE_NON_OPAQUE: u32 = 0x02;
    pub const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x04;
    pub const SKIP_CLOSEST_HIT_SHADER: u32 = 0x08;
    pub const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
    pub const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
    pub const CULL_OPAQUE: u32 = 0x40;
    pub const CULL_NON_OPAQUE: u32 = 0x80;
    pub const SKIP_TRIANGLES: u32 = 0x100;
    pub const SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;
}

/// What a ray query's `CommittedStatus` says (`COMMITTED_*`).
pub mod committed {
    /// Nothing was committed: `CommittedRayT` is the trace's TMax.
    pub const NOTHING: u32 = 0;
    pub const TRIANGLE_HIT: u32 = 1;
    pub const PROCEDURAL_PRIMITIVE_HIT: u32 = 2;
}

/// What a ray query's `CandidateType` says (`CANDIDATE_*`).
pub mod candidate {
    pub const NON_OPAQUE_TRIANGLE: u32 = 0;
    pub const PROCEDURAL_PRIMITIVE: u32 = 1;
}

/// A ray query's state read with one scalar (`dx.op.rayQuery_StateScalar`),
/// by its DXIL opcode. The result type is [`Query::kind`]'s.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Query {
    CommittedStatus = 184,
    CandidateType = 185,
    CandidateProceduralPrimitiveNonOpaque = 190,
    CandidateTriangleFrontFace = 191,
    CommittedTriangleFrontFace = 192,
    RayFlags = 195,
    RayTMin = 198,
    CandidateTriangleRayT = 199,
    CommittedRayT = 200,
    CandidateInstanceIndex = 201,
    CandidateInstanceId = 202,
    CandidateGeometryIndex = 203,
    CandidatePrimitiveIndex = 204,
    CommittedInstanceIndex = 207,
    CommittedInstanceId = 208,
    CommittedGeometryIndex = 209,
    CommittedPrimitiveIndex = 210,
    CandidateInstanceContribution = 214,
    CommittedInstanceContribution = 215,
}

#[cfg(test)]
thread_local! {
    /// The states of ray queries this thread's shaders read
    /// ([`Shader::query`]), in order: the tests take them to see what a
    /// lowering reads.
    pub(crate) static TEST_QUERIES: std::cell::RefCell<Vec<Query>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The type a [`Query`] returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QueryKind {
    Bool,
    Int,
    Float,
}

impl Query {
    /// The result's type, as DXC declares the opcode: the front faces and
    /// the procedural candidate's opacity are `i1`, TMin and the two
    /// distances `float`, everything else `i32`.
    pub fn kind(self) -> QueryKind {
        match self {
            Query::CandidateProceduralPrimitiveNonOpaque
            | Query::CandidateTriangleFrontFace
            | Query::CommittedTriangleFrontFace => QueryKind::Bool,
            Query::RayTMin | Query::CandidateTriangleRayT | Query::CommittedRayT => QueryKind::Float,
            _ => QueryKind::Int,
        }
    }
}

/// A ray query's state read one component at a time
/// (`dx.op.rayQuery_StateVector.f32`), by its DXIL opcode: barycentrics
/// have two components, the rest three.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QueryVector {
    CandidateTriangleBarycentrics = 193,
    CommittedTriangleBarycentrics = 194,
    WorldRayOrigin = 196,
    WorldRayDirection = 197,
    CandidateObjectRayOrigin = 205,
    CandidateObjectRayDirection = 206,
    CommittedObjectRayOrigin = 211,
    CommittedObjectRayDirection = 212,
}

impl QueryVector {
    /// How many components it has.
    pub fn components(self) -> u8 {
        match self {
            QueryVector::CandidateTriangleBarycentrics | QueryVector::CommittedTriangleBarycentrics => 2,
            _ => 3,
        }
    }
}

/// The ray of one [`Shader::trace_ray_inline`], as floats: DXR's `RayDesc`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RayDesc {
    pub origin: [V; 3],
    pub t_min: V,
    pub direction: [V; 3],
    pub t_max: V,
}

/// `ShaderFlags` bits (metadata) and their `SFI0` feature bits.
pub(crate) mod flags {
    /// ForceEarlyDepthStencil: HLSL's `[earlydepthstencil]` (no `SFI0` bit).
    pub const EARLY_DEPTH_STENCIL: u64 = 1 << 3;
    pub const RAW_BUFFERS: u64 = 1 << 4;
    pub const DOUBLES: u64 = 1 << 2;
    pub const STENCIL_REF: u64 = 1 << 11;
    pub const TYPED_UAV_LOADS: u64 = 1 << 13;
    /// Unordered views in a vertex, geometry or mesh program.
    pub const UAVS_EVERY_STAGE: u64 = 1 << 16;
    pub const ROVS: u64 = 1 << 18;
    pub const WAVE_OPS: u64 = 1 << 19;
    /// Inline ray tracing (RayQuery, raytracing tier 1.1).
    pub const RAY_QUERY: u64 = 1 << 25;
    pub const BARYCENTRICS: u64 = 1 << 22;
    pub const INT64: u64 = 1 << 20;
    pub const ATOMIC_TYPED64: u64 = 1 << 27;
    pub const ATOMIC_HEAP64: u64 = 1 << 32;
    pub const RESOURCE_HEAP: u64 = 1 << 30;
    pub const SAMPLER_HEAP: u64 = 1 << 31;
}

pub(crate) struct Types {
    pub void: Ty,
    pub i1: Ty,
    pub i32: Ty,
    pub f32: Ty,
    pub handle: Ty,
    pub props: Ty,
    pub bind: Ty,
    pub cbuf_ret: Ty,
    pub res_ret: Ty,
}

/// What a mesh shader declares beyond its thread-group size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mesh {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
}

/// What a geometry shader declares: triangles in, triangle strips out on
/// stream 0, one instance.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Geometry {
    pub max_vertices: u32,
}

/// The null slot every host view heap keeps at its end (0: no limit). Shaders translated while
/// it is set read that slot for any view index at or past it. A read past a heap's end is
/// undefined: a host that caps its heap (NVIDIA at 1 000 000 views; a retail game's heap is
/// larger) hung its GPU (GPU-based validation: "descriptor heap index out of bounds"), and AMD
/// RDNA3 took a page fault and removed the device.
static VIEW_LIMIT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(test)]
thread_local! {
    /// For a test's thread alone.
    static VIEW_LIMIT_HERE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with [`view_heap_limit`] overridden to `null_slot` on the current
/// thread (tests only; restores the previous override on unwind).
#[cfg(test)]
pub(crate) fn with_view_heap_limit<R>(null_slot: u32, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<u32>);
    impl Drop for Reset {
        fn drop(&mut self) {
            VIEW_LIMIT_HERE.with(|c| c.set(self.0));
        }
    }
    let prev = VIEW_LIMIT_HERE.with(|c| c.replace(Some(null_slot)));
    let _reset = Reset(prev);
    f()
}

/// See [`VIEW_LIMIT`]: `null_slot` is the last slot of the host's view heap, kept null.
pub fn set_view_heap_limit(null_slot: u32) {
    VIEW_LIMIT.store(null_slot, std::sync::atomic::Ordering::Relaxed);
}

/// See [`VIEW_LIMIT`]: the null slot shaders translated now clamp view indices to (0: none).
pub fn view_heap_limit() -> u32 {
    #[cfg(test)]
    if let Some(limit) = VIEW_LIMIT_HERE.with(std::cell::Cell::get) {
        return limit;
    }
    VIEW_LIMIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Where the host's raw twins of its buffer views start in its view heaps (0: there are none).
///
/// A buffer a shader picks from the heap by an index it computes is read as raw bytes whatever
/// view the title has there, and the index comes from data: a record of a mesh long gone, a list
/// entry nothing wrote. On AMD a raw load through a view that is not raw (typed, structured, a
/// constant buffer's) has no end: it reads whatever lies there, up to 4 GiB on, and loses the
/// device where nothing does; and a texture's descriptor read as a buffer's is a wild address.
/// So the host keeps, for slot `i`, a raw view of the same bytes at this place + `i` (a constant
/// buffer view of a constant buffer in a title slot, a null raw view of everything else), and
/// shaders translated while this is set read picked buffers there, and tables' buffers that they
/// read as raw bytes.
/// A power of two above every slot index.
static RAW_VIEWS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(test)]
thread_local! {
    /// For a test's thread alone.
    pub(crate) static RAW_VIEWS_HERE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// See [`RAW_VIEWS`].
pub fn set_raw_views(first: u32) {
    debug_assert!(first == 0 || first.is_power_of_two());
    RAW_VIEWS.store(first, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// For a test's thread alone: [`constants_raw`].
    pub(crate) static CONSTANTS_RAW_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Renderer port 5 (`VICTORY_PORT_CBV=1`; off by default): constant buffers are read as raw
/// bytes, a table's through the raw twin of its slot ([`raw_views`]), a root one as a root SRV,
/// so the host can give the card the title's bytes where they are (16-byte aligned, which a
/// constant buffer view cannot take) instead of a copy made at every submission. The host's
/// views must follow: the twin of every constant buffer's slot a raw view of its bytes. Part of
/// the translation: the shader cache keys on the switch.
pub fn constants_raw() -> bool {
    #[cfg(test)]
    if let Some(on) = CONSTANTS_RAW_HERE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_PORT_CBV").is_ok_and(|v| v.trim() == "1"))
}

/// See [`RAW_VIEWS`]: where shaders translated now read the buffers they pick (0: in place).
pub fn raw_views() -> u32 {
    #[cfg(test)]
    if let Some(first) = RAW_VIEWS_HERE.get() {
        return first;
    }
    RAW_VIEWS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) struct Shader {
    pub m: Module,
    pub t: Types,
    pub pixel: bool,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    /// A mesh shader's per-primitive outputs.
    pub prims: Vec<SigElement>,
    /// A mesh shader (`threads` is its thread-group size).
    pub mesh: Option<Mesh>,
    /// A geometry shader (the rectangle stage, `rect.rs`); `pixel` is false.
    pub geometry: Option<Geometry>,
    /// Dwords of user data the shader reads (0: no user-data buffer).
    pub user_data: u32,
    /// Immediate samplers, bound as `s0..` in [`SAMPLER_SPACE`].
    pub samplers: u32,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    /// Root CBVs read, by root parameter index, with their handles.
    pub root_cbvs: Vec<(u8, V)>,
    /// Root SRVs (raw buffers) read, likewise.
    pub root_srvs: Vec<(u8, V)>,
    /// Root UAVs (raw buffers) read or written, likewise.
    pub root_uavs: Vec<(u8, V)>,
    pub flags: u64,
    /// Heap handles made with a non-uniform index.
    pub nonuniform_handles: u32,
    /// A compute shader with this thread-group size.
    pub threads: Option<[u32; 3]>,
    /// The wave size a compute shader requires (`WaveSize`).
    pub wave_size: Option<u32>,
    /// Thread-group shared memory, in dwords.
    pub lds_dwords: u32,
    /// Of those, the program's own (the first ones; ours follow).
    pub title_lds_dwords: u32,
    lds: Option<V>,
    main: V,
    pub entry: usize,
}

impl Shader {
    pub fn new(pixel: bool) -> Self {
        let mut m = Module::default();
        let void = m.void();
        let i1 = m.int(1);
        let i8 = m.int(8);
        let i32 = m.int(32);
        let f32 = m.float();
        let i8p = m.ptr(i8);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32, i32]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32, i32, i32, i8]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32, f32, f32, f32, i32]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let main = m.function("main", main_ty, None, true);
        let entry = m.new_block();
        Shader {
            m,
            t: Types {
                void,
                i1,
                i32,
                f32,
                handle,
                props,
                bind,
                cbuf_ret,
                res_ret,
            },
            pixel,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh: None,
            geometry: None,
            user_data: 0,
            samplers: 0,
            cmp_samplers: 0,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            flags: 0,
            nonuniform_handles: 0,
            threads: None,
            wave_size: None,
            lds_dwords: 0,
            title_lds_dwords: 0,
            lds: None,
            main,
            entry,
        }
    }

    /// A compute shader written for waves of 64 lanes, rewritten for host waves of 32 whose
    /// threads each carry console lanes `n` and `n + 32` ([`super::bitcode`]'s lane pairs): it
    /// then requires waves of 32 and declares half the console's threads, in one row (a
    /// width that is a multiple of the wave size, so the host fills its waves). A group of
    /// several console waves gets one dword of group memory, from which its host waves take
    /// their console wave's number behind a group barrier of `mode` in the entry block.
    pub fn pair_lanes(&mut self, mode: u32) -> Result<(), &'static str> {
        let threads = self.threads.map(|t| t.iter().product::<u32>());
        let group = match (threads, self.wave_size, self.mesh) {
            (Some(g), Some(64), None) if g % 64 == 0 && self.lds_dwords == 0 && self.lds.is_none() => g,
            _ => return Err("lane pairs: not a compute program of whole 64-lane waves without group memory"),
        };
        let counter = if group > 64 {
            self.lds_dwords = 1;
            Some((self.lds(), 0, mode))
        } else {
            None
        };
        self.m.pair_lanes(counter)?;
        self.threads = Some([group / 2, 1, 1]);
        self.wave_size = Some(32);
        self.flags |= flags::WAVE_OPS;
        Ok(())
    }

    /// The thread-group shared memory: `[lds_dwords x i32]` in address
    /// space 3.
    pub fn lds(&mut self) -> V {
        if let Some(g) = self.lds {
            return g;
        }
        let arr = self.m.array(self.lds_dwords, self.t.i32);
        let g = self.m.global("lds", arr, 3);
        self.lds = Some(g);
        g
    }

    /// Calls `dx.op.<name>` (class and overload) with `opcode` and `args`.
    pub fn op(
        &mut self,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        #[cfg(test)]
        record(|| name.to_owned());
        let mut params = vec![self.t.i32];
        params.extend(args.iter().map(|&a| self.m.type_of(a)));
        let fty = self.m.func_ty(ret, params);
        self.m.ptr(fty);
        let f = self
            .m
            .function(&format!("dx.op.{name}"), fty, Some(attr), false);
        let mut all = vec![self.m.i32(opcode)];
        all.extend(args);
        self.m.call(block, f, all)
    }

    /// The handle of the user-data constant buffer, made in the entry block.
    pub fn user_data_handle(&mut self) -> V {
        let bind = [
            self.m.i32(0),
            self.m.i32(0),
            self.m.i32(USER_DATA_SPACE),
            self.m.i8(2), // CBV
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let block = self.entry;
        let (i, f) = (self.m.i32(0), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        // The size is known in `finish`, which fixes this placeholder.
        self.annotate(block, h, 13, u32::MAX)
    }

    /// The handle of the root CBV of root parameter `slot`, made in the
    /// entry block.
    pub fn root_cbv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_cbvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(2)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 13, 65536);
        self.root_cbvs.push((slot, h));
        h
    }

    /// The handle of the root SRV (a raw buffer) of root parameter `slot`.
    pub fn root_srv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_srvs.push((slot, h));
        h
    }

    /// The handle of the root UAV (a raw buffer) of root parameter `slot`:
    /// `u<slot>` in [`ROOT_CBV_SPACE`].
    pub fn root_uav_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_uavs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_uavs.push((slot, h));
        h
    }

    /// The handle of immediate sampler `n` (a comparison sampler when its
    /// bit in `cmp_samplers` is set).
    pub fn sampler_handle(&mut self, block: usize, n: u32) -> V {
        let bind = [
            self.m.i32(n),
            self.m.i32(n),
            self.m.i32(SAMPLER_SPACE),
            self.m.i8(3), // sampler
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let (i, f) = (self.m.i32(n), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        let cmp = if self.cmp_samplers >> n & 1 != 0 {
            0x8000
        } else {
            0
        };
        self.annotate(block, h, 14 | cmp, 0)
    }

    pub fn annotate(&mut self, block: usize, h: V, props0: u32, props1: u32) -> V {
        #[cfg(test)]
        record(|| format!("handle {props0:#x} {props1:#x}"));
        let p = [self.m.i32(props0), self.m.i32(props1)];
        let p = self.m.aggregate(self.t.props, &p);
        self.op(
            block,
            "annotateHandle",
            Attr::ReadNone,
            self.t.handle,
            216,
            &[h, p],
        )
    }

    /// A descriptor heap handle, annotated with `props`; `nonuniform` when
    /// the index may differ between lanes (`NonUniformResourceIndex`).
    #[cfg(test)]
    pub fn heap_handle(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
    ) -> V {
        self.heap_handle_at(block, index, sampler, nonuniform, props, false)
    }

    /// [`Shader::heap_handle`]; `bounded`: the index is inside the host's heap already
    /// ([`raw_views`]).
    pub fn heap_handle_at(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
        bounded: bool,
    ) -> V {
        // a view index past the host heap (`set_view_heap_limit`) reads its null slot instead
        // (the raw twins of buffer views lie past it: such an index comes bounded)
        let limit = if bounded { 0 } else { view_heap_limit() };
        // (as `dx.op.binary` UMin: a compare and select emitted here made the bitcode invalid)
        let index = if !sampler && limit != 0 {
            let null = self.m.i32(limit);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, null]);
            self.m.tag(v, super::bitcode::Tag::Clamp);
            v
        } else if sampler {
            // A sampler heap has at most 2,048 samplers on any host: an
            // index past that (a number read from memory the host has not
            // got yet) stays inside the largest heap there is.
            // shortcut: not the bound heap's own count, which a title
            // heap smaller than 2,048 would need.
            let last = self.m.i32(2047);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, last]);
            self.m.tag(v, super::bitcode::Tag::Clamp);
            v
        } else {
            index
        };
        self.flags |= if sampler {
            flags::SAMPLER_HEAP
        } else {
            flags::RESOURCE_HEAP
        };
        self.nonuniform_handles += u32::from(nonuniform);
        #[cfg(test)]
        HEAP_HANDLES.with(|h| h.borrow_mut().push((sampler, nonuniform)));
        let (s, n) = (self.m.bool(sampler), self.m.bool(nonuniform));
        let h = self.op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &[index, s, n],
        );
        self.annotate(block, h, props.0, props.1)
    }

}

/// Inline ray tracing (RayQuery): what the walks that ask the card's ray
/// tracing cores are made of (the tests make them too).
impl Shader {
    /// The handle of a DXR acceleration structure (an RTAS view) at view
    /// heap slot `index`; `nonuniform` when the index may differ between
    /// lanes. The index is the host word [`USER_RT_VIEWS`] plus a slot below
    /// [`RT_SLOTS`], inside the host's heap already: it is not clamped to the
    /// heap's null slot ([`set_view_heap_limit`]), which holds no RTAS view
    /// and could not be traced.
    pub fn structure_handle(&mut self, block: usize, index: V, nonuniform: bool) -> V {
        // (16: the RTAccelerationStructure resource kind, as DXC annotates it)
        self.heap_handle_at(block, index, false, nonuniform, (16, 0), true)
    }

    /// A ray query (`dx.op.allocateRayQuery`), made in the entry block as
    /// DXC makes it: `fixed` the ray flags every trace of it has besides its
    /// own (HLSL's `RayQuery<flags>`), a constant. The query is the `i32` the
    /// other ray query calls take.
    pub fn ray_query(&mut self, fixed: u32) -> V {
        let block = self.entry;
        let fixed = self.m.i32(fixed);
        self.flags |= flags::RAY_QUERY;
        let i32t = self.t.i32;
        // (NoUnwind: a call with an effect, never merged with another one)
        self.op(block, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[fixed])
    }

    /// `TraceRayInline`: the query begins a walk of `structure` (a handle
    /// from [`Shader::structure_handle`]) with `ray_flags` (an `i32`, or'ed
    /// with the query's own), the instance mask `mask` (an `i32`, its low
    /// byte counts) and `ray`. Nothing is walked until [`Shader::proceed`].
    pub fn trace_ray_inline(&mut self, block: usize, query: V, structure: V, ray_flags: V, mask: V, ray: &RayDesc) {
        self.flags |= flags::RAY_QUERY;
        let void = self.t.void;
        let [ox, oy, oz] = ray.origin;
        let [dx, dy, dz] = ray.direction;
        let args = [query, structure, ray_flags, mask, ox, oy, oz, ray.t_min, dx, dy, dz, ray.t_max];
        self.op(block, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
    }

    /// `Proceed`: walks on to the next candidate the program must decide (a
    /// non-opaque triangle or a procedural primitive) and says whether there
    /// is one (`i1`); false once the walk is over. It changes the query's
    /// state: a read of it before is never the same value as one after.
    /// Branch on the result and nothing else: read as a value (extended,
    /// selected on) it was 0 on the RTX 5090 even where the branch on it
    /// was taken (`rayquery_tests.rs`); what the walk did is learnt from the
    /// edges taken.
    pub fn proceed(&mut self, block: usize, query: V) -> V {
        self.flags |= flags::RAY_QUERY;
        let i1 = self.t.i1;
        self.op(block, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[query])
    }

    /// `Abort`: the walk is over; the committed hit stays what it is.
    pub fn abort(&mut self, block: usize, query: V) {
        self.flags |= flags::RAY_QUERY;
        let void = self.t.void;
        self.op(block, "rayQuery_Abort", Attr::NoUnwind, void, 181, &[query]);
    }

    /// `CommitNonOpaqueTriangleHit`: the candidate triangle becomes the
    /// committed hit, at its own distance.
    pub fn commit_triangle(&mut self, block: usize, query: V) {
        self.flags |= flags::RAY_QUERY;
        let void = self.t.void;
        self.op(block, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[query]);
    }

    /// `CommitProceduralPrimitiveHit`: the candidate procedural primitive
    /// becomes the committed hit at distance `t` (a `float` the program
    /// works out; DXR takes it between TMin and the committed distance).
    pub fn commit_procedural(&mut self, block: usize, query: V, t: V) {
        self.flags |= flags::RAY_QUERY;
        let void = self.t.void;
        self.op(block, "rayQuery_CommitProceduralPrimitiveHit", Attr::NoUnwind, void, 183, &[query, t]);
    }

    /// One scalar of the query's state (`rayQuery_StateScalar`), of
    /// [`Query::kind`]'s type. A read of the state: two reads in a block
    /// with nothing between that changes it are one value; a
    /// [`Shader::proceed`] or a commit between them keeps them apart.
    pub fn query(&mut self, block: usize, query: V, what: Query) -> V {
        self.flags |= flags::RAY_QUERY;
        // (the tests see which states a lowering reads)
        #[cfg(test)]
        TEST_QUERIES.with_borrow_mut(|read| read.push(what));
        let (name, ty) = match what.kind() {
            QueryKind::Bool => ("rayQuery_StateScalar.i1", self.t.i1),
            QueryKind::Int => ("rayQuery_StateScalar.i32", self.t.i32),
            QueryKind::Float => ("rayQuery_StateScalar.f32", self.t.f32),
        };
        self.op(block, name, Attr::ReadOnly, ty, what as u32, &[query])
    }

    /// Component `component` of a vector of the query's state
    /// (`rayQuery_StateVector.f32`), a `float`. A component past the
    /// vector's last reads its last one (DXIL refuses one past it).
    pub fn query_vector(&mut self, block: usize, query: V, what: QueryVector, component: u8) -> V {
        self.flags |= flags::RAY_QUERY;
        let component = self.m.i8(component.min(what.components() - 1));
        let f32t = self.t.f32;
        self.op(block, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, what as u32, &[query, component])
    }

}

impl Shader {
    /// The finished container.
    pub fn finish(mut self) -> Vec<u8> {
        if self.pixel {
            // Reading a per-vertex value with attributeAtVertex needs a
            // constant input, even when the source declaration was smooth.
            // D3D requires all components packed into the same register to
            // share a mode, including the ones the shader never reads.
            for index in 0..self.inputs.len() {
                let unused = &self.inputs[index];
                if unused.kind != 0 || unused.usage != 0 || unused.row.is_none() {
                    continue;
                }
                let mut modes = self.inputs.iter()
                    .filter(|e| e.row == unused.row && e.usage != 0)
                    .map(|e| e.interp);
                if let Some(mode) = modes.next()
                    && (mode == 1 || unused.comp == 9)
                    && modes.all(|other| other == mode)
                {
                    self.inputs[index].interp = mode;
                }
            }
        }
        let ud_size = (self.user_data * 4).next_multiple_of(16);
        self.fix_user_data_size(ud_size);
        // The clean-up, before anything is declared about the code: a
        // feature whose last use it removed must not be declared (the
        // validator compares the flags with what the code uses).
        let passes = super::shader_opt() & super::bitcode::opt::MODULE;
        if passes != 0 {
            self.m.optimise(passes);
            let used = self.m.usage();
            for (flag, used) in [
                (flags::ROVS, used.rovs),
                (flags::WAVE_OPS, used.wave_ops),
                (flags::INT64, used.int64),
                (flags::TYPED_UAV_LOADS, used.typed_uav_loads),
                (flags::RESOURCE_HEAP, used.heap_views),
                (flags::SAMPLER_HEAP, used.heap_samplers),
                (flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64, used.atomic64),
                (flags::RAY_QUERY, used.ray_query),
            ] {
                if !used {
                    self.flags &= !flag;
                }
            }
        }
        // Unordered views outside pixel and compute programs (memory by
        // address), as DXC counts them: ranges declared below, not views
        // picked from the heap (VIctory a1a2077a).
        let compute = self.threads.is_some() && self.mesh.is_none() && self.geometry.is_none();
        if !self.root_uavs.is_empty() && !self.pixel && !compute {
            self.flags |= flags::UAVS_EVERY_STAGE;
        }
        let mut resources = None;
        let mut bindings = Vec::new();
        let i32c = |s: &mut Self, v: u32| {
            let c = s.m.i32(v);
            s.m.md_value(c)
        };
        if self.user_data > 0
            || self.samplers > 0
            || !self.root_cbvs.is_empty()
            || !self.root_srvs.is_empty()
            || !self.root_uavs.is_empty()
        {
            let empty = self.m.md_str("");
            let mut cbvs = None;
            let mut cbv_list = Vec::new();
            if self.user_data > 0 {
                let arr = self.m.array(self.user_data.next_multiple_of(4), self.t.i32);
                let ty = self.m.named_struct("UserData", vec![arr]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let ops = vec![
                    Some(i32c(&mut self, 0)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, USER_DATA_SPACE)),
                    Some(i32c(&mut self, 0)),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, ud_size)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: USER_DATA_SPACE,
                    register: 0,
                    dxil_kind: 13,
                });
            }
            let blob = self.m.array(16384, self.t.i32);
            let ty = self.m.named_struct("RootCbv", vec![blob]);
            let p = self.m.ptr(ty);
            let u = self.m.undef(p);
            for (slot, _) in self.root_cbvs.clone() {
                let ops = vec![
                    Some(i32c(&mut self, cbv_list.len() as u32)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, ROOT_CBV_SPACE)),
                    Some(i32c(&mut self, u32::from(slot))),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, 65536)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: ROOT_CBV_SPACE,
                    register: u32::from(slot),
                    dxil_kind: 13,
                });
            }
            if !cbv_list.is_empty() {
                cbvs = Some(self.m.md_node(cbv_list));
            }
            let mut srvs = None;
            if !self.root_srvs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.ByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_srvs.clone().into_iter().enumerate() {
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(i32c(&mut self, 0)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 4,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                srvs = Some(self.m.md_node(list));
            }
            let mut uavs = None;
            if !self.root_uavs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.RWByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let no = self.m.bool(false);
                let no = self.m.md_value(no);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_uavs.clone().into_iter().enumerate() {
                    // Id, variable, name, space, lower bound, range size,
                    // shape (11: raw buffer), globally coherent, counter,
                    // rasterizer ordered, no extra properties.
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(no),
                        Some(no),
                        Some(no),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 7,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                uavs = Some(self.m.md_node(list));
            }
            let mut samplers = None;
            if self.samplers > 0 {
                let ty = self.m.named_struct("struct.SamplerState", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for n in 0..self.samplers {
                    let kind = (self.cmp_samplers >> n & 1) as u32;
                    let ops = vec![
                        Some(i32c(&mut self, n)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, SAMPLER_SPACE)),
                        Some(i32c(&mut self, n)),
                        Some(i32c(&mut self, 1)),
                        // Sampler kind: 1 comparison.
                        Some(i32c(&mut self, kind)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 1,
                        space: SAMPLER_SPACE,
                        register: n,
                        dxil_kind: 14,
                    });
                }
                samplers = Some(self.m.md_node(list));
            }
            resources = Some(self.m.md_node(vec![srvs, uavs, cbvs, samplers]));
            // PSV0 lists them as the module does: CBVs, samplers, SRVs, UAVs.
            bindings.sort_by_key(|b| match b.kind {
                2 => 0,
                1 => 1,
                7 => 3,
                _ => 2,
            });
        }
        if let Some(r) = resources {
            self.m.named_md("dx.resources", vec![r]);
        }

        let graphics = self.threads.is_none() || self.mesh.is_some();
        if graphics {
            // shortcut: every output is declared to depend on every input; the
            // exact sets need a dependence pass. Drivers read this state.
            let scalars = |els: &[SigElement]| {
                els.iter()
                    .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                    .max()
                    .unwrap_or(0)
            };
            let (ni, no) = (scalars(&self.inputs), scalars(&self.outputs));
            let mut view = vec![ni, no];
            // Mesh shaders have no inputs: then the primitive outputs' count.
            if self.mesh.is_some() {
                view.push(scalars(&self.prims));
            }
            for _ in 0..ni {
                for k in 0..no.div_ceil(32) {
                    let bits = (no - 32 * k).min(32);
                    view.push(if bits == 32 {
                        u32::MAX
                    } else {
                        (1 << bits) - 1
                    });
                }
            }
            // A geometry shader lists four streams: the other three have
            // no outputs.
            if self.geometry.is_some() {
                view.extend([0, 0, 0]);
            }
            let arr = self.m.array(view.len() as u32, self.t.i32);
            let elems: Vec<V> = view.iter().map(|&v| self.m.i32(v)).collect();
            let arr = self.m.aggregate(arr, &elems);
            let arr = self.m.md_value(arr);
            let view_node = self.m.md_node(vec![Some(arr)]);
            self.m.named_md("dx.viewIdState", vec![view_node]);
        }

        // DXIL requires every signature element packed into the same row to
        // share one interpolation mode. Integer / SV_IsFrontFace elements must
        // stay constant (1); otherwise a read element's mode wins over unread
        // siblings in the same row.
        if self.pixel {
            reconcile_row_interp(&mut self.inputs);
        } else if graphics {
            reconcile_row_interp(&mut self.outputs);
        }

        let sigs = if graphics {
            let ins = self.signature_md(self.inputs.clone());
            let outs = self.signature_md(self.outputs.clone());
            let prims = self.signature_md(self.prims.clone());
            Some(self.m.md_node(vec![ins, outs, prims]))
        } else {
            None
        };
        // A pixel shader with an SV_StencilRef output (as DXC collects it).
        if self.pixel && self.outputs.iter().any(|o| o.kind == 20) {
            self.flags |= flags::STENCIL_REF;
        }
        // Entry properties: shader flags (tag 0), geometry state (1),
        // thread-group size (4), wave size (11).
        let mut props = Vec::new();
        if self.flags != 0 {
            props.push(i32c(&mut self, 0));
            let i64t = self.m.int(64);
            let f = self.m.int_const(i64t, self.flags as i64);
            props.push(self.m.md_value(f));
        }
        if let Some(g) = self.geometry {
            // Input primitive (3: triangles), maximum vertices, stream
            // mask, output topology (5: triangle strips), instances.
            props.push(i32c(&mut self, 1));
            let state = [3, g.max_vertices, 1, 5, 1].map(|n| Some(i32c(&mut self, n)));
            props.push(self.m.md_node(state.to_vec()));
        }
        if let Some(threads) = self.threads {
            let t = threads.map(|n| Some(i32c(&mut self, n)));
            let t = self.m.md_node(t.to_vec());
            match self.mesh {
                // Mesh state (tag 9): threads, maximum vertices and
                // primitives, topology, payload bytes.
                Some(mesh) => {
                    props.push(i32c(&mut self, 9));
                    let state = [
                        mesh.max_vertices,
                        mesh.max_primitives,
                        mesh.topology.into(),
                        0,
                    ]
                    .map(|n| Some(i32c(&mut self, n)));
                    let mut node = vec![Some(t)];
                    node.extend(state);
                    props.push(self.m.md_node(node));
                }
                None => {
                    props.push(i32c(&mut self, 4));
                    props.push(t);
                }
            }
        }
        if let Some(n) = self.wave_size {
            props.push(i32c(&mut self, 11));
            let n = Some(i32c(&mut self, n));
            props.push(self.m.md_node(vec![n]));
        }
        let props =
            (!props.is_empty()).then(|| self.m.md_node(props.into_iter().map(Some).collect()));
        let main = self.m.md_value(self.main);
        let name = self.m.md_str("main");
        let entry = self
            .m
            .md_node(vec![Some(main), Some(name), sigs, resources, props]);

        let ident = self.m.md_str("victory");
        let ident = self.m.md_node(vec![Some(ident)]);
        self.m.named_md("llvm.ident", vec![ident]);
        let one = i32c(&mut self, 1);
        let six = i32c(&mut self, 6);
        let version = self.m.md_node(vec![Some(one), Some(six)]);
        self.m.named_md("dx.version", vec![version]);
        self.m.named_md("dx.valver", vec![version]);
        // Program kinds: 0 pixel, 1 vertex, 2 geometry, 5 compute, 13 mesh.
        let (name, kind) = match (self.threads, self.pixel) {
            _ if self.mesh.is_some() => ("ms", 13u32),
            _ if self.geometry.is_some() => ("gs", 2),
            (Some(_), _) => ("cs", 5u32),
            (None, true) => ("ps", 0),
            (None, false) => ("vs", 1),
        };
        let name = self.m.md_str(name);
        let sm = self.m.md_node(vec![Some(name), Some(six), Some(six)]);
        self.m.named_md("dx.shaderModel", vec![sm]);
        self.m.named_md("dx.entryPoints", vec![entry]);

        self.m.single_latches();
        let bitcode = self.m.write();
        super::bitcode::census::note(&self.m, &bitcode);
        let mut dxil = Vec::with_capacity(24 + bitcode.len());
        dxil.extend((kind << 16 | 0x66).to_le_bytes());
        dxil.extend((((24 + bitcode.len()) / 4) as u32).to_le_bytes());
        dxil.extend(b"DXIL");
        dxil.extend(0x106u32.to_le_bytes());
        dxil.extend(16u32.to_le_bytes());
        dxil.extend((bitcode.len() as u32).to_le_bytes());
        dxil.extend(&bitcode);

        let mut features = 0u64;
        if self.flags & flags::DOUBLES != 0 {
            features |= 0x1;
        }
        if self.flags & flags::UAVS_EVERY_STAGE != 0 {
            features |= 0x4;
        }
        if self.flags & flags::STENCIL_REF != 0 {
            features |= 0x200;
        }
        if self.flags & flags::TYPED_UAV_LOADS != 0 {
            features |= 0x800;
        }
        if self.flags & flags::ROVS != 0 {
            features |= 0x1000;
        }
        if self.flags & flags::WAVE_OPS != 0 {
            features |= 0x4000;
        }
        if self.flags & flags::INT64 != 0 {
            features |= 0x8000;
        }
        if self.flags & flags::BARYCENTRICS != 0 {
            features |= 0x2_0000;
        }
        if self.flags & flags::RESOURCE_HEAP != 0 {
            features |= 0x200_0000;
        }
        if self.flags & flags::SAMPLER_HEAP != 0 {
            features |= 0x400_0000;
        }
        if self.flags & flags::ATOMIC_TYPED64 != 0 {
            features |= 0x40_0000;
        }
        if self.flags & flags::ATOMIC_HEAP64 != 0 {
            features |= 0x1000_0000;
        }
        // (Raytracing_Tier_1_1: the device must have inline ray tracing)
        if self.flags & flags::RAY_QUERY != 0 {
            features |= 0x10_0000;
        }
        let sfi0 = features.to_le_bytes();
        let isg1 = container::signature(&self.inputs, true);
        let osg1 = container::signature(&self.outputs, false);
        let flag = if self.pixel {
            self.outputs.iter().any(|o| (17..=19).contains(&o.kind))
        } else {
            self.outputs.iter().any(|o| o.kind == 3)
        };
        let psv0 = container::psv(&Psv {
            stage: kind as u8,
            flag: flag && self.threads.is_none(),
            inputs: &self.inputs,
            outputs: &self.outputs,
            prims: &self.prims,
            mesh: self.mesh.map(|m| (m, self.lds_dwords * 4)),
            geometry: self.geometry.map(|g| g.max_vertices),
            bindings: &bindings,
            threads: self.threads.unwrap_or_default(),
            wave_size: self.wave_size,
        });
        let hash = [0u8; 20];
        let psg1 = container::signature(&self.prims, false);
        let mut parts: Vec<(&[u8; 4], &[u8])> =
            vec![(b"SFI0", &sfi0), (b"ISG1", &isg1), (b"OSG1", &osg1)];
        if self.mesh.is_some() {
            parts.push((b"PSG1", &psg1));
        }
        parts.extend([(b"PSV0", &psv0[..]), (b"HASH", &hash), (b"DXIL", &dxil)]);
        container::build(&parts)
    }

    /// The user-data buffer's annotation carries its size, known only now.
    fn fix_user_data_size(&mut self, size: u32) {
        let old = [self.m.i32(13), self.m.i32(u32::MAX)];
        let old = self.m.aggregate(self.t.props, &old);
        let new = [self.m.i32(13), self.m.i32(size)];
        let new = self.m.aggregate(self.t.props, &new);
        self.m.replace_const(old, new);
    }

    fn signature_md(&mut self, elements: Vec<SigElement>) -> Option<Md> {
        if elements.is_empty() {
            return None;
        }
        let mut list = Vec::new();
        for (id, e) in elements.iter().enumerate() {
            let c32 = |s: &mut Self, v: u32| {
                let c = s.m.i32(v);
                Some(s.m.md_value(c))
            };
            let c8 = |s: &mut Self, v: u8| {
                let c = s.m.i8(v);
                Some(s.m.md_value(c))
            };
            let idx = c32(self, e.index);
            let indices = Some(self.m.md_node(vec![idx]));
            let usage = if e.usage != 0 {
                let (tag, mask) = (c32(self, 3), c32(self, u32::from(e.usage)));
                Some(self.m.md_node(vec![tag, mask]))
            } else {
                None
            };
            let ops = vec![
                c32(self, id as u32),
                Some(self.m.md_str(&e.name)),
                c8(self, e.comp),
                c8(self, e.kind),
                indices,
                c8(self, e.interp),
                c32(self, 1),
                c8(self, e.cols),
                c32(self, e.row.unwrap_or(u32::MAX)),
                c8(self, if e.row.is_some() { e.col } else { u8::MAX }),
                usage,
            ];
            list.push(Some(self.m.md_node(ops)));
        }
        Some(self.m.md_node(list))
    }
}

/// Ensures elements sharing a signature row declare one DXIL interpolation
/// mode. Any integer or `SV_IsFrontFace` element forces the row to `constant`
/// (`1`); otherwise, a used element's mode overrides unread siblings.
fn reconcile_row_interp(elems: &mut [SigElement]) {
    let mut row_mode: crate::structure::Map<u32, (bool, Option<u8>)> =
        crate::structure::Map::default();
    for e in elems.iter() {
        let Some(row) = e.row else { continue };
        if e.interp == 0 {
            continue;
        }
        let entry = row_mode.entry(row).or_insert((false, None));
        if e.kind == 13 || e.comp != 9 {
            entry.0 = true;
        } else if e.usage != 0 && entry.1.is_none() {
            entry.1 = Some(e.interp);
        }
    }
    for e in elems.iter_mut() {
        let Some(row) = e.row else { continue };
        if e.interp == 0 {
            continue;
        }
        if let Some(&(force_const, used_mode)) = row_mode.get(&row) {
            if force_const {
                e.interp = 1;
            } else if e.usage == 0
                && let Some(m) = used_mode
            {
                e.interp = m;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn elem(name: &str, kind: u8, comp: u8, interp: u8, row: u32, col: u8, usage: u8) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp,
            row: Some(row),
            col,
            cols: 1,
            usage,
            half: false,
        }
    }

    #[test]
    fn reconcile_row_interp_matches_constant_and_used_siblings() {
        let mut elems = vec![
            elem("TEXCOORD", 0, 9, 2, 7, 0, 0),
            elem("SV_IsFrontFace", 13, 5, 1, 7, 1, 1),
            elem("TEXCOORD", 0, 9, 2, 8, 0, 0),
            elem("TEXCOORD", 0, 9, 3, 8, 1, 1),
        ];
        reconcile_row_interp(&mut elems);
        assert_eq!(elems[0].interp, 1);
        assert_eq!(elems[1].interp, 1);
        assert_eq!(elems[2].interp, 3);
        assert_eq!(elems[3].interp, 3);
    }

    #[test]
    fn user_data_codes_are_distinct() {
        assert_ne!(USER_RT_COUNTS, USER_PIXEL_MASK);
        assert_eq!(USER_RT_COUNTS, 0x109);
        let codes: &[(&str, u32)] = &[
            ("USER_MEMORY_BASE", USER_MEMORY_BASE),
            ("USER_VIEW_ADDRESS_LO", USER_VIEW_ADDRESS),
            ("USER_VIEW_ADDRESS_HI", USER_VIEW_ADDRESS + 1),
            ("USER_VIEW_BIAS", USER_VIEW_BIAS),
            ("USER_ROOT_ADDRESS_LO", USER_ROOT_ADDRESS),
            ("USER_ROOT_ADDRESS_HI", USER_ROOT_ADDRESS + 1),
            ("USER_DISPATCH_THREADS_X", USER_DISPATCH_THREADS_X),
            ("USER_RT_VIEWS", USER_RT_VIEWS),
            ("USER_PIXEL_MASK", USER_PIXEL_MASK),
            ("USER_RT_COUNTS", USER_RT_COUNTS),
            ("VERTEX_BUFFERS", crate::native::VERTEX_BUFFERS),
            ("PIXEL_PIECES", crate::native::PIXEL_PIECES),
            ("COMPUTE_PIECES", crate::native::COMPUTE_PIECES),
        ];
        for (i, &(name_a, code_a)) in codes.iter().enumerate() {
            for &(name_b, code_b) in &codes[i + 1..] {
                assert_ne!(
                    code_a, code_b,
                    "{name_a} ({code_a:#x}) collides with {name_b} ({code_b:#x})"
                );
            }
        }
    }

    #[test]
    fn bounded_heap_handle_does_not_clamp_past_view_heap_limit() {
        with_view_heap_limit(999_999, || {
            let mut s = Shader::new(false);
            let b = s.entry;
            let ud = s.user_data_handle();
            let row0 = s.m.i32(0);
            let loaded = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[ud, row0]);
            let base = s.m.extract(b, loaded, 0);
            let copy = s.m.i32(42);
            let slot = s.m.bin(b, super::super::bitcode::Bin::Add, base, copy);
            let _clamped = s.heap_handle(b, slot, false, true, (11 | 0x1000, 0));
            let _unclamped = s.heap_handle_at(b, slot, false, true, (11 | 0x1000, 0), true);
            let calls: Vec<_> = s.m.call_args("dx.op.createHandleFromHeap").collect();
            assert_eq!(calls.len(), 2);
            // Bounded = false clamps VK_MEMORY_VIEWS_BASE + 42 to VIEW_LIMIT (999_999).
            assert_eq!(s.m.umin_const_bound(calls[0][1]), Some(999_999));
            assert_eq!(s.m.address_value(calls[0][1], &[1_000_032]), Some(999_999));
            // Bounded = true preserves VK_MEMORY_VIEWS_BASE + 42 unclamped.
            assert_eq!(s.m.umin_const_bound(calls[1][1]), None);
            assert_eq!(s.m.address_value(calls[1][1], &[1_000_032]), Some(1_000_074));
        });
    }
}

#[cfg(test)]
thread_local! {
    /// `(sampler, nonuniform)` of each view-heap handle made on this thread
    /// ([`Shader::heap_handle_at`]), for tests.
    pub(crate) static HEAP_HANDLES: std::cell::RefCell<Vec<(bool, bool)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// While set ([`recording`]): the `dx.op` calls a translation on this
    /// thread emits, by name, and its handles' properties, in order.
    static RECORDED: std::cell::RefCell<Option<Vec<String>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn record(what: impl FnOnce() -> String) {
    RECORDED.with(|r| {
        if let Some(all) = r.borrow_mut().as_mut() {
            all.push(what());
        }
    });
}

/// Runs `f`, and gives what it emitted ([`RECORDED`]) with its result.
#[cfg(test)]
pub(crate) fn recording<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
    RECORDED.with(|r| *r.borrow_mut() = Some(Vec::new()));
    let out = f();
    let all = RECORDED.with(|r| r.borrow_mut().take()).unwrap_or_default();
    (out, all)
}
