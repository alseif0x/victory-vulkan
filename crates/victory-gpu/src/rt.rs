//! The hardware's own ray tracing structures beside the title's
//! (`VICTORY_RT_HW`, with `VICTORY_RT_NATIVE=1`): every bottom and top level
//! the title's builder is asked for is built a second time through DXR, from
//! the same descriptions, so the card's ray tracing cores can walk them while
//! the title's own walk keeps the last word on every hit.
//!
//! This file holds what that needs to decide, without the device: which of
//! the title's build flags and formats DXR takes, which geometry it refuses
//! and why, which of our structures stands for which title address (and
//! when one may be let go), the instance records with the title's bottom
//! levels swapped for ours, the fixed slots the top levels are built into,
//! and where in our pools a structure lives. The `#[cfg(windows)]` parts
//! fill Direct3D's descriptions from those decisions, and the device side
//! (`card`) notes whether the card can at all (tier 1.1), makes our memory
//! on a worker and records our builds into the title's lists.
//!
//! Where the bytes are: nothing here moves any but the instance records.
//! Geometry is read by the card where the host copies of title memory hold
//! it (the title's compressed geometry and every index decoded there first,
//! into card memory of ours that the builds read: `rt_decode.rs`);
//! [`patch_instances`] reads the title's records where they lie (the
//! list's upload memory, written by the title's CPU) and writes them, with
//! one qword changed, into the memory the top level is built from. That is
//! the one move, 64 bytes an instance (some 300 KB a frame at the 4,768
//! instances a frame run F counted). Records that are not in upload memory
//! (the title's builder or its shaders wrote them, so only the card's copy
//! of title memory holds them) are read on the card instead, at the build's
//! place in the list, by a pass that writes them patched into a ring of the
//! card's own (`rt_records.rs`): the card holds them at the build's place,
//! where the title's own build reads them.
//!
//! The native modes (`VICTORY_RT_HW=native`, `native-card`, `check-native`)
//! add one thing: the card, not the CPU, says which top levels may be traced.
//! Every bottom level has an id and a generation, every build and let go is
//! an item of the seal's pass on the card (`rt_seal.rs`), and the records
//! pass writes a slot's word whole only when each record that can be hit
//! names a bottom level sealed with the generation the lookup table's tag
//! carries. The CPU writes the rows the walks look a top level up by
//! ([`TopSlots::table_native`]) and never reads the seal; a walk traces a
//! slot only when its row and the slot's word on the card agree. Each call is
//! recorded in one order, at its place in the title's list
//! (`card::record_native`).

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex, MutexGuard, OnceLock};

// The tables of the title's leaves: for each bottom level of ours, the node
// of the title's structure each of its triangles lies in, filled on the card
// after each build and named by our instance records.
#[path = "rt_leaves.rs"]
pub(crate) mod leaves;

// The seal: which top levels the card may trace, written and read by passes
// on the card alone, in the leaf tables' buffer (`rt_seal.rs`).
#[path = "rt_seal.rs"]
pub(crate) mod seal;

// (The translator's walks read the seal where the leaf tables' buffer ends,
// a slot word every `RT_SEAL_SLOT_BYTES`: the same bytes the passes write.)
const _: () = assert!(
    victory_shader::emit::RT_SEAL_AT as u64 == leaves::LEAF_TABLE_BYTES && victory_shader::emit::RT_SEAL_SLOT_BYTES == seal::SLOT_BYTES
);

// The title's own geometry formats (its cluster index streams, its
// quantized positions, the stride's winding flip) and the pass that
// decodes them, and every geometry's indices, on the card before our
// bottom levels are built from them.
#[path = "rt_decode.rs"]
pub(crate) mod decode;

// The top levels' instance records that lie on the card: the lookup table
// of ours, the runs the records are read in, the pass that patches them and
// what its counts say of the top level built from them.
#[path = "rt_records.rs"]
pub(crate) mod records;

// The trace of what the veto's causes count (`VICTORY_RT_MISSING_TRACE=1`):
// the history of the title's builder calls and memory, and the lines said
// of the addresses top levels name that we have none for.
#[path = "rt_missing.rs"]
pub(crate) mod missing_trace;

/// Frames a thing of ours is kept after the title's last use of it: lists
/// land up to three frames after the title records them (as
/// `crate::host::call_stamps` assumes), so a structure, a slot or pool memory
/// let go this late is named by no list still to run.
pub(crate) const HOLD: u64 = 8;
/// Instances a top level holds at most: the capacity the title's own size
/// calls ask for (run F: 32,768, with flags 0x4 or 0).
pub(crate) const TOP_CAPACITY: u32 = 32_768;
/// Slots for top levels ([`TopSlots`]): run F built 5 top levels a frame.
pub(crate) const TOP_SLOTS: usize = 16;
/// Bytes of one pool of structure memory ([`Suballocator`]).
pub(crate) const POOL_BYTES: u64 = 64 << 20;
/// What DXR wants a structure's start aligned to
/// (`D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT`).
pub(crate) const STRUCTURE_ALIGN: u64 = 256;
/// Refused static builds kept for another try, at most ([`StaticRetry`]).
pub(crate) const STATIC_RETRY_MOST: usize = 4096;
/// Structures of ours kept at most ([`StructureMap`]); run F had some 3,000
/// unpacked statics and a few hundred built ones.
const STRUCTURES_MOST: usize = 1 << 16;
/// Title addresses whose last build of ours was refused, kept at most for
/// the veto's causes ([`StructureMap::refused`]): past this one older one is
/// forgotten for each new (only the stats line reads them).
const REFUSED_MOST: usize = 8192;
/// The largest count of vertices, indices or triangles taken at its word (as
/// the interposer's `plausible` takes): a larger one is a misread description.
const COUNT_MOST: u32 = 1 << 26;
/// The box of the veto bottom level, min x, y, z then max x, y, z: one
/// procedural box over everything, so a top level of it alone answers
/// "something may be hit anywhere" and settles nothing.
pub(crate) const VETO_BOX: [f32; 6] = [-1e30, -1e30, -1e30, 1e30, 1e30, 1e30];

// ---------------------------------------------------------------------------
// The switch
// ---------------------------------------------------------------------------

/// What `VICTORY_RT_HW` asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    /// Nothing is built and nothing is bound: the layer as before.
    Off,
    /// The hardware's structures are built and the walks use them.
    On,
    /// As `On`, and the walks count whether the hardware's answer was ever
    /// passed by the title's own (it must never be).
    Check,
    /// The hardware's bound alone (`bound`): one trace a walk says where its
    /// boxes begin and the title's walk runs from the root to its hit, as
    /// `On` first shipped, so a run can be measured against that build.
    Bound,
    /// As `Check`'s counts of the bound, with the walks the card ends or
    /// guides beside them (`check-guided`), to prove their answers are the
    /// title's full walk's.
    CheckGuided,
    /// The lane walks are driven by the card (`native`): one trace with
    /// every triangle a candidate, each handed to the title's own loop, which
    /// tests and commits as it does. Whether a top level may be traced is
    /// decided on the card, by the seal ([`seal`]).
    Native,
    /// As `Native`, the handed leaf's triangle answer made from the card's
    /// distance, barycentrics and face (`native-card`).
    NativeCard,
    /// As `Native`, then the title's whole walk runs behind the driven one
    /// and both are counted (`check-native`). Slow.
    CheckNative,
}

/// `VICTORY_RT_HW` (`hw`, unset: None) with `VICTORY_RT_NATIVE=1` (`native`):
/// `1` or `on` is [`Mode::On`], `check` is [`Mode::Check`], `bound` is
/// [`Mode::Bound`], `check-guided` is [`Mode::CheckGuided`], `native` is
/// [`Mode::Native`], `native-card` is [`Mode::NativeCard`], `check-native`
/// is [`Mode::CheckNative`] (case ignored), anything else [`Mode::Off`].
/// Without the title's ray tracing running there is nothing to mirror, so it
/// is Off then whatever `hw` says.
pub(crate) fn parse_mode(hw: Option<&str>, native: bool) -> Mode {
    // (No native ray tracing: no builder calls, no walks.)
    if !native {
        return Mode::Off;
    }
    match hw.map(str::trim) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("on") => Mode::On,
        Some(v) if v.eq_ignore_ascii_case("check") => Mode::Check,
        Some(v) if v.eq_ignore_ascii_case("bound") => Mode::Bound,
        Some(v) if v.eq_ignore_ascii_case("check-guided") => Mode::CheckGuided,
        Some(v) if v.eq_ignore_ascii_case("native") => Mode::Native,
        Some(v) if v.eq_ignore_ascii_case("native-card") => Mode::NativeCard,
        Some(v) if v.eq_ignore_ascii_case("check-native") => Mode::CheckNative,
        _ => Mode::Off,
    }
}

/// Whether `mode` is one of the three native modes: the card drives the lane
/// walks and the seal, not the CPU's rows and verdicts, says which top
/// levels may be traced.
pub(crate) fn native(mode: Mode) -> bool {
    matches!(mode, Mode::Native | Mode::NativeCard | Mode::CheckNative)
}

/// The switch, read once: `VICTORY_RT_HW=1` (or `on`, `check`, `bound`,
/// `check-guided`, `native`, `native-card` or `check-native`) builds the
/// hardware's structures from the title's build calls and lets the walks use
/// them; it needs `VICTORY_RT_NATIVE=1`, and says so once when that is
/// missing. Unset: off, and nothing of this file runs.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let hw = std::env::var("VICTORY_RT_HW").ok();
        let native = std::env::var_os("VICTORY_RT_NATIVE").is_some_and(|v| v == "1");
        let mode = parse_mode(hw.as_deref(), native);
        // (Asked for, but the title's ray tracing is off: said once, here.)
        if mode == Mode::Off && parse_mode(hw.as_deref(), true) != Mode::Off {
            tracing::warn!("host ray tracing: VICTORY_RT_HW needs VICTORY_RT_NATIVE=1; the hardware's structures stay off");
        }
        mode
    })
}

/// What the translator is told of the walks (`victory_shader::emit`
/// `set_host_ray_query`) for the switch's `mode`, a device that takes
/// inline ray tracing or not (`inline`), and whether the table of no slots
/// was made for the walks that cannot have ours (`no_slots`): the switch's
/// own mode only with all three, else off, and the walks are lowered as
/// before. `masked` (`VICTORY_RT_HW_MASK=1`) or's the translator's mask bit
/// into a native mode (the trace uses the walk's own instance mask) and is
/// dropped for every other; `places` (`VICTORY_RT_HW_PLACES=1`, [`places_asked`])
/// or's the places bit in the same way (the resolve finds the title's
/// instance node by the table of places).
fn walks_asked(mode: Mode, inline: bool, no_slots: bool, masked: bool, places: bool) -> u32 {
    use victory_shader::emit::{
        RAY_QUERY_BOUND, RAY_QUERY_CHECK, RAY_QUERY_CHECK_GUIDED, RAY_QUERY_CHECK_NATIVE, RAY_QUERY_MASKED, RAY_QUERY_NATIVE, RAY_QUERY_NATIVE_CARD, RAY_QUERY_OFF,
        RAY_QUERY_ON, RAY_QUERY_PLACES,
    };
    // (No tier, or nothing to bind where ours cannot be: no walk asks.)
    if !inline || !no_slots {
        return RAY_QUERY_OFF;
    }
    let asked = match mode {
        Mode::Off => RAY_QUERY_OFF,
        Mode::On => RAY_QUERY_ON,
        Mode::Check => RAY_QUERY_CHECK,
        Mode::Bound => RAY_QUERY_BOUND,
        Mode::CheckGuided => RAY_QUERY_CHECK_GUIDED,
        Mode::Native => RAY_QUERY_NATIVE,
        Mode::NativeCard => RAY_QUERY_NATIVE_CARD,
        Mode::CheckNative => RAY_QUERY_CHECK_NATIVE,
    };
    // (The walk's own mask on the trace, and the places, are for the native
    // modes alone.)
    let mut asked = asked;
    if native(mode) {
        if masked {
            asked |= RAY_QUERY_MASKED;
        }
        if places {
            asked |= RAY_QUERY_PLACES;
        }
    }
    asked
}

/// `VICTORY_RT_HW_PLACES=1` (read once, off by default; the native modes
/// alone): the resolve of a candidate finds the title's instance node of it
/// by a table of places made on the card after each top level's build
/// ([`leaves::Places`]), not at the candidate's own index. For a title whose
/// instance nodes do not lie in the order of its records, where the node at
/// the index names another instance and the resolve never held. Off, the
/// tables' buffer is made without them and no pass fills one.
#[cfg(windows)]
pub(crate) fn places_asked() -> bool {
    native(mode()) && crate::asked_for!("VICTORY_RT_HW_PLACES")
}

/// Whether the walks of `mode` read the tables of the title's leaves: only
/// those the card guides to the title's leaf (on, check guided and the three
/// native modes, as the translator's `guides_to_leaves`). In the others no
/// table is made, filled or named, so bound and check cost what they did
/// before the tables.
pub(crate) fn guides(mode: Mode) -> bool {
    matches!(mode, Mode::On | Mode::CheckGuided | Mode::Native | Mode::NativeCard | Mode::CheckNative)
}

// ---------------------------------------------------------------------------
// The descriptions, as the title hands them over
// ---------------------------------------------------------------------------

/// One geometry of a bottom level (`D3D12_RAYTRACING_GEOMETRY_DESC`) as
/// Direct3D 12 lays it out on the PC: type (0 triangles, 1 procedural boxes)
/// and flags (1 opaque, 2 any-hit once), then the triangles' description. For
/// boxes the same bytes hold the box count where `transform` is, and the boxes'
/// address where `index_format` and `vertex_format` are. A guess: whether the
/// console's library is handed this layout is what the interposer's
/// `plausible` and the stats line check in a run.
///
/// The formats seen are read off traced calls (20 runs, 766 traced builds):
/// every geometry of those named index format 53 with vertex format 6 and a
/// stride of 12 or vertex format 16 and a stride of 8. Run F's stats line,
/// of all builds: v6/i53 some 312 a frame, v6/i57 some 47, v16/i53 0.2
/// (some 30 while streaming, with a stride of 0x8008), geometry flags 1
/// (opaque). The numbers are Direct3D's, but two of them are not what
/// Direct3D means by them: the title's builder library reads index format
/// 53 as a cluster stream of its own and vertex format 16 as a quantized
/// position, and bit 15 of the stride as a winding flip
/// ([`decode`]'s module comment). Until that was read off the library, every
/// v6/i53 bottom level of ours was built from the stream's bytes taken as
/// plain 16-bit indices.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeometryDesc {
    pub kind: u32,
    pub flags: u32,
    pub transform: u64,
    pub index_format: u32,
    pub vertex_format: u32,
    pub index_count: u32,
    pub vertex_count: u32,
    pub indices: u64,
    pub vertices: u64,
    pub vertex_stride: u64,
}

const _: () = assert!(size_of::<GeometryDesc>() == 56);
// (The same bytes as Direct3D's own, so a description is cast, not copied.)
#[cfg(windows)]
const _: () = assert!(size_of::<GeometryDesc>() == size_of::<windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_GEOMETRY_DESC>());

/// One instance of a top level as the title hands it to a build
/// (`D3D12_RAYTRACING_INSTANCE_DESC`, 64 bytes), read off run F's traced
/// dwords:
///
/// - dwords 0-11: a 3x4 matrix, rows of four (a matrix of zeros was seen);
/// - dword 12 (`id_mask`): the instance id in the low 24 bits and the mask in
///   the high 8 (masks seen 0x08, 0x10 and 0x40, as in 0x08000000,
///   0x1000001d, 0x40000000);
/// - dword 13 (`contribution_flags`): the hit-group contribution in the low
///   24 bits (2 seen) and the instance flags in the high 8 (0x08 force
///   non-opaque, 0x09 that and culling off, as in 0x09000000, 0x08000002);
/// - dwords 14-15 (`structure`): the bottom level's title address, a plain
///   64-bit address (0xd5d19b300 seen), not the console's 256-byte units.
///
/// The console's own top level holds 128-byte records of its own; these are
/// the ones the build is given, before the title's builder converts them.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InstanceRecord {
    pub transform: [f32; 12],
    pub id_mask: u32,
    pub contribution_flags: u32,
    pub structure: u64,
}

const _: () = assert!(size_of::<InstanceRecord>() == 64);
// (The ring the top level is built from is Direct3D's array of these.)
#[cfg(windows)]
const _: () = assert!(size_of::<InstanceRecord>() == size_of::<windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_INSTANCE_DESC>());

// ---------------------------------------------------------------------------
// Pure decisions on what DXR is given
// ---------------------------------------------------------------------------

// Direct3D 12's build flags (`D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`).
// (0x02, allow compaction, is never passed on: see `dxr_flags`.)
pub(crate) const ALLOW_UPDATE: u32 = 0x01;
pub(crate) const PREFER_FAST_TRACE: u32 = 0x04;
pub(crate) const PREFER_FAST_BUILD: u32 = 0x08;
pub(crate) const MINIMIZE_MEMORY: u32 = 0x10;
pub(crate) const PERFORM_UPDATE: u32 = 0x20;

/// The build flags our DXR build is given for the title's `title` flags:
/// allow update, prefer fast trace, prefer fast build and minimise memory are
/// kept; perform update only when `update_ok` (our structure at that address
/// can be updated: built allowing it, same geometry); compaction and every
/// bit Direct3D has no meaning for are dropped (our copies are not
/// compacted, the title's copy only renames ours: [`StructureMap::alias`]).
/// Fast trace and fast build together are not allowed: fast trace is kept,
/// since what is built here is only ever traced.
pub(crate) fn dxr_flags(title: u32, update_ok: bool) -> u32 {
    let mut flags = title & (ALLOW_UPDATE | PREFER_FAST_TRACE | PREFER_FAST_BUILD | MINIMIZE_MEMORY);
    // (One of the two preferences, never both.)
    if flags & PREFER_FAST_TRACE != 0 {
        flags &= !PREFER_FAST_BUILD;
    }
    // An update needs a structure of ours that can take it.
    if update_ok && title & PERFORM_UPDATE != 0 {
        flags |= PERFORM_UPDATE;
    }
    flags
}

/// The index format DXR is given for the title's (Direct3D's numbering):
/// none (0) as it is; every other the title's builder reads, 32 bits (42),
/// 16 bits unsigned (57) and its cluster stream (53, Direct3D's 16 bits
/// typeless), as the 32-bit indices the decode pass writes
/// ([`decode::DECODED_INDEX_FORMAT`]): a stream is no index buffer DXR can
/// read, and plain indices go through the pass so none past the vertex count
/// reaches a build. None for any other.
pub(crate) fn index_format(format: u32) -> Option<u32> {
    match format {
        0 => Some(0),
        42 | 53 | 57 => Some(decode::DECODED_INDEX_FORMAT),
        _ => None,
    }
}

/// Bytes an index of `format` takes: DXR's 32 bits ([`index_format`]'s
/// answer for any indexed geometry) or the title's plain 16 bits.
fn index_bytes(format: u32) -> Option<u64> {
    match format {
        42 => Some(4),
        57 => Some(2),
        _ => None,
    }
}

/// For a vertex format built from: the bytes of one component and of the
/// position read. Three floats (6), the title's quantized position (16: two
/// dwords, which the decode pass reads and DXR is given as three floats),
/// four halves (10), four 16-bit signed normalised (13), two halves (34),
/// two 16-bit signed normalised (37); DXR reads the first three of four.
fn vertex_bytes(format: u32) -> Option<(u64, u64)> {
    match format {
        6 => Some((4, 12)),
        16 => Some((4, 8)),
        10 | 13 => Some((2, 8)),
        34 | 37 => Some((2, 4)),
        _ => None,
    }
}

/// Whether vertices of `format` are read at the title's `stride`: one of
/// the formats built from ([`vertex_bytes`]), and a stride whose low 15 bits
/// ([`decode::STRIDE_BITS`], what the title's loaders step by; bit 15 is the
/// winding flip and nothing above is read) are not zero and a whole number
/// of components. Run F's 0x8008 is a stride of 8, flipped.
///
/// Before that was known, 0x8008 was taken as a stride and built as it
/// stood (as BOUND and the CHECK modes once did): DXR read some 2 GB past
/// the copy of the vertices, the card never finished the frame, and the
/// title's own 30 s watchdog ended the run with a write to 0.
pub(crate) fn vertex_ok(format: u32, stride: u64) -> bool {
    let stride = stride & decode::STRIDE_BITS;
    vertex_bytes(format).is_some_and(|(component, _)| stride != 0 && stride.is_multiple_of(component))
}

/// Why a structure of ours is not built (said by name on the stats line).
/// Public: the builder's interposer says with it why a bottom level's
/// descriptions could not be read ([`BottomBuild::geometries`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Refused {
    /// The description does not read as Direct3D's (kind, flags, counts, a
    /// null address).
    Unread,
    /// Procedural boxes: the title's walks would need its intersection code.
    Boxes,
    IndexFormat,
    VertexFormat,
    Stride,
    /// An address DXR wants aligned is not, or a count is not whole triangles.
    Align,
    /// Title memory a geometry reads is in no host copy on the card; for a
    /// top level built from records on the card, the pages of the records
    /// had no place when its build was recorded (the veto was built).
    NoCopy,
    /// No pool memory, scratch or slot for it (yet).
    NoRoom,
    /// An update of a structure whose geometry changed shape.
    Signature,
    /// Descriptions laid out as pointers, or more than are read.
    Layout,
    /// A top level's instances: none, or more than a top level of ours
    /// holds.
    Instances,
    /// A top level's records not in the list's upload memory (where only
    /// the title's CPU, before the call, wrote them): written by the card,
    /// or in memory the layer does not know as upload memory, and the card's
    /// pass over records is not made (it is off, or its memory is not there:
    /// [`TopAs::Card`]).
    NotInUpload,
    /// A top level's records not all patched: none read, or fewer than the
    /// title's count (the instance ring had less room).
    ShortRecords,
    /// The title's indices do not read or do not check, at the builder's
    /// call: a cluster stream's header, counts or any triangle (a group it
    /// has not, an entry past its table, a vertex past the count:
    /// [`decode::stream_checked`]), or plain indices past the vertex count
    /// ([`decode::plain_checked`]). Or the decode pass found such a
    /// triangle on the card (bytes changed after the call): the bottom level
    /// is let go when that verdict is read, this its cause.
    Stream,
}

impl Refused {
    /// Every reason, in the order [`Refused::index`] numbers them.
    pub(crate) const ALL: [Refused; 14] = [
        Refused::Unread,
        Refused::Boxes,
        Refused::IndexFormat,
        Refused::VertexFormat,
        Refused::Stride,
        Refused::Align,
        Refused::NoCopy,
        Refused::NoRoom,
        Refused::Signature,
        Refused::Layout,
        Refused::Instances,
        Refused::NotInUpload,
        Refused::ShortRecords,
        Refused::Stream,
    ];

    /// Its place in [`Refused::ALL`], for counting by reason.
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    /// Its name on the stats line.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Refused::Unread => "unread",
            Refused::Boxes => "boxes",
            Refused::IndexFormat => "index format",
            Refused::VertexFormat => "vertex format",
            Refused::Stride => "stride",
            Refused::Align => "align",
            Refused::NoCopy => "no copy",
            Refused::NoRoom => "no room",
            Refused::Signature => "signature",
            Refused::Layout => "layout",
            Refused::Instances => "instances",
            Refused::NotInUpload => "not in upload",
            Refused::ShortRecords => "short records",
            Refused::Stream => "stream",
        }
    }
}

/// What a triangle geometry the hardware can build from reads, and how DXR
/// is to be told about it ([`geometry_plan`]). Ranges are title memory, as
/// (address, bytes); the device side finds the host copy of each.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Plan {
    /// The indices, None without: the cluster stream whole, or the plain
    /// indices, with every dword the decode pass loads of them
    /// ([`decode::Part::read_range`]).
    pub indices: Option<(u64, u64)>,
    /// The vertices, up to the last byte of the last vertex's position
    /// (quantized ones from their header on, 32 bytes before vertex 0).
    pub vertices: (u64, u64),
    /// The 3x4 matrix of floats the vertices are moved by, None without.
    pub transform: Option<(u64, u64)>,
    /// DXR's index format ([`index_format`]: the decode pass's 32 bits, 0
    /// without indices).
    pub index_format: u32,
    /// DXR's vertex format and stride: the decode pass's three floats 12
    /// bytes apart for quantized positions, else the title's format at its
    /// stride's low 15 bits.
    pub vertex_format: u32,
    pub vertex_stride: u64,
    /// 0 without indices.
    pub index_count: u32,
    pub vertex_count: u32,
    /// The geometry's flags, as Direct3D's (1 opaque, 2 any-hit once).
    pub flags: u32,
    /// What the decode pass writes for DXR, with the title address it reads
    /// it from: the indices of every indexed geometry (from the stream's
    /// start or the first index), the positions of a quantized one (from
    /// its header).
    pub decode_indices: Option<(u64, decode::Part)>,
    pub decode_positions: Option<(u64, decode::Part)>,
}

/// Bytes of a geometry's transform: a 3x4 matrix of floats.
const TRANSFORM_BYTES: u64 = 48;
/// What DXR wants a geometry's transform aligned to
/// (`D3D12_RAYTRACING_TRANSFORM3X4_BYTE_ALIGNMENT`).
const TRANSFORM_ALIGN: u64 = 16;

/// Whether the card addresses DXR is given are aligned as it wants them:
/// vertices to a component, indices to an index, the transform to 16
/// bytes, by DXR's formats of the plan (what the decode pass writes is
/// placed so; a host copy keeps the title's alignment only when it is
/// placed so: [`geometry_fill`]). The title's own addresses are checked
/// for what reads them where they lie ([`geometry_plan`]).
pub(crate) fn aligned(plan: &Plan, indices: u64, vertices: u64, transform: u64) -> bool {
    // (`geometry_plan` only makes plans of formats that have sizes.)
    let Some((component, _)) = vertex_bytes(plan.vertex_format) else {
        return false;
    };
    let index_ok = match plan.indices {
        Some(_) => index_bytes(plan.index_format).is_some_and(|bytes| indices != 0 && indices.is_multiple_of(bytes)),
        None => true,
    };
    let transform_ok = plan.transform.is_none() || (transform != 0 && transform.is_multiple_of(TRANSFORM_ALIGN));
    vertices != 0 && vertices.is_multiple_of(component) && index_ok && transform_ok
}

/// What a geometry of the title's reads and how DXR is told about it, or
/// why it is not built. Only triangles are: boxes are refused, and so is a
/// description that does not read as Direct3D's, a format the title's
/// builder does not read the way it is built here, an address not aligned
/// as what reads it wants, counts that are not whole triangles, or indices
/// that do not read or check: a cluster stream's header or any of its
/// triangles, plain indices past the vertex count (read through `read`,
/// title address and bytes, false when they could not be read: the
/// fault-safe reader on the card side; nothing is read of a geometry
/// refused for any of the reasons checked before them).
#[cfg(test)]
pub(crate) fn geometry_plan(g: &GeometryDesc, read: impl FnMut(u64, &mut [u8]) -> bool) -> Result<Plan, Refused> {
    geometry_plan_kept(g, read, None)
}

/// [`geometry_plan`] with the check of the indices `kept` from an earlier
/// plan of the same geometry: when it was made of the same address, format
/// and counts as this description says, the indices are not read again and
/// the earlier check's finding is used. The caller has to know the bytes did
/// not change since ([`KeptIndices::asked`], [`untouched_since`]); here only
/// what the description itself says is held against the kept finding, and
/// anything that differs is checked in full.
pub(crate) fn geometry_plan_kept(g: &GeometryDesc, read: impl FnMut(u64, &mut [u8]) -> bool, kept: Option<&KeptIndices>) -> Result<Plan, Refused> {
    use decode::{CLUSTER_FORMAT, Part, QUANTIZED_FORMAT, QUANTIZED_HEADER};
    // Triangles only; any other kind is not one Direct3D has.
    match g.kind {
        0 => {}
        1 => return Err(Refused::Boxes),
        _ => return Err(Refused::Unread),
    }
    // (Flags: opaque and any-hit once, nothing else.)
    if g.flags > 3 || g.vertices == 0 || g.vertex_count == 0 || g.vertex_count > COUNT_MOST {
        return Err(Refused::Unread);
    }
    let format = index_format(g.index_format).ok_or(Refused::IndexFormat)?;
    let Some((component, position)) = vertex_bytes(g.vertex_format) else {
        return Err(Refused::VertexFormat);
    };
    if !vertex_ok(g.vertex_format, g.vertex_stride) {
        return Err(Refused::Stride);
    }
    // The stride the title's loaders step by, and the winding flip above it
    // (only a cluster stream's triangles are flipped by it).
    let stride = g.vertex_stride & decode::STRIDE_BITS;
    let flip = g.vertex_stride & decode::STRIDE_FLIP != 0;
    // The indices, if there are any: whole triangles of them.
    let indexed = format != 0;
    if indexed {
        if g.indices == 0 || g.index_count == 0 || g.index_count > COUNT_MOST {
            return Err(Refused::Unread);
        }
        if !g.index_count.is_multiple_of(3) {
            return Err(Refused::Align);
        }
    } else if !g.vertex_count.is_multiple_of(3) {
        // (Without indices the vertices are the triangles, three each.)
        return Err(Refused::Align);
    }
    // The title's own addresses aligned as what reads them where they lie
    // wants: vertices to a component (dwords for quantized positions, whose
    // stride `vertex_ok` keeps to dwords too), plain indices to an index,
    // the transform to 16 bytes (DXR reads it in place). A stream's start
    // is checked to a dword when its header is read.
    let plain = (indexed && g.index_format != CLUSTER_FORMAT).then(|| index_bytes(g.index_format)).flatten();
    let indices_ok = plain.is_none_or(|bytes| g.indices.is_multiple_of(bytes));
    let transform_ok = g.transform == 0 || g.transform.is_multiple_of(TRANSFORM_ALIGN);
    if !g.vertices.is_multiple_of(component) || !indices_ok || !transform_ok {
        return Err(Refused::Align);
    }
    // Quantized positions: decoded from their header on, 32 bytes before
    // vertex 0. (A header below address 0 is a misread description.)
    let quantized = g.vertex_format == QUANTIZED_FORMAT;
    let decode_positions = if quantized {
        let header = g.vertices.checked_sub(QUANTIZED_HEADER).ok_or(Refused::Unread)?;
        Some((header, Part::Positions { vertices: g.vertex_count, stride: stride as u32 }))
    } else {
        None
    };
    // The indices, decoded whatever their format, and read and checked here
    // first, every triangle as the pass checks it (nothing is read of a
    // geometry refused for anything above): a cluster stream whole, plain
    // ones against the vertex count. A triangle the pass would write
    // as vertex 0 alone is a hole the title's structure has not, walked
    // until its verdict is read; refused here, its top levels get the veto
    // instead ([`decode::stream_checked`]).
    let decode_indices = match (indexed, plain) {
        (false, _) => None,
        (true, Some(bytes)) => {
            let triangles = g.index_count / 3;
            let part = Part::Plain { bytes: bytes as u32, triangles, vertex_count: g.vertex_count };
            // (A kept check is of this very part at this very address.)
            if !kept.is_some_and(|k| k.at == g.indices && k.decode == part) {
                decode::plain_checked(g.indices, bytes as u32, triangles, g.vertex_count, read)?;
            }
            Some((g.indices, part))
        }
        (true, None) => {
            // (A kept stream's header counts three indices a triangle as
            // this description does, and was read for this flip and vertex
            // count: the check passed for exactly these.)
            let held = kept.filter(|k| k.at == g.indices).and_then(|k| match k.decode {
                Part::Clusters { stream, flip: kept_flip, vertex_count }
                    if kept_flip == flip && vertex_count == g.vertex_count && u64::from(stream.triangles) * 3 == u64::from(g.index_count) =>
                {
                    Some(stream)
                }
                _ => None,
            });
            let stream = match held {
                Some(stream) => stream,
                None => decode::stream_checked(g.indices, g.index_count, g.vertex_count, flip, read)?,
            };
            Some((g.indices, Part::Clusters { stream, flip, vertex_count: g.vertex_count }))
        }
    };
    // What each reads, every dword the pass loads inside it; vertices DXR
    // reads in place up to the last byte of the last one's position.
    let indices = match decode_indices {
        Some((at, part)) => Some(part.read_range(at).ok_or(Refused::Unread)?),
        None => None,
    };
    let vertices = match decode_positions {
        Some((at, part)) => part.read_range(at).ok_or(Refused::Unread)?,
        None => (g.vertices, u64::from(g.vertex_count - 1) * stride + position),
    };
    let transform = (g.transform != 0).then_some((g.transform, TRANSFORM_BYTES));
    // (A range past the end of the address space is a misread one.)
    let ends = [indices, Some(vertices), transform].into_iter().flatten().all(|(at, len)| at.checked_add(len).is_some());
    if !ends {
        return Err(Refused::Unread);
    }
    Ok(Plan {
        indices,
        vertices,
        transform,
        index_format: format,
        vertex_format: if quantized { decode::DECODED_VERTEX_FORMAT } else { g.vertex_format },
        vertex_stride: if quantized { decode::DECODED_STRIDE } else { stride },
        index_count: if indexed { g.index_count } else { 0 },
        vertex_count: g.vertex_count,
        flags: g.flags,
        decode_indices,
        decode_positions,
    })
}

/// One geometry's shape as far as an update has to keep it ([`Signature`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Shape {
    kind: u32,
    flags: u32,
    /// The title's index format: a cluster stream (53) is not plain 16-bit
    /// indices (57) of the same count, nor are those 32-bit ones (42),
    /// though all are built from the decode pass's 32-bit indices.
    index_format: u32,
    vertex_format: u32,
    index_count: u32,
    vertex_count: u32,
    transform: bool,
    /// A cluster stream's winding flip (the stride's bit 15,
    /// [`decode::STRIDE_FLIP`]): it swaps each triangle's first and third
    /// index, so the decoded index values change with it. False for every
    /// other format, which the bit does not touch.
    flip: bool,
}

/// What a bottom level's geometry has to keep for DXR to update our
/// structure in place instead of building it again: as many geometries, and
/// each of the same kind, flags, formats and counts, with or without a
/// transform alike, and a cluster stream flipped alike. Addresses, the
/// stride's low 15 bits and the vertices' positions may change; the stride's
/// flip may not, as it changes a stream's decoded indices. (DXR also wants
/// the indices' values kept; they are not read here, and the title's builder
/// refits by the same rule.)
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub(crate) struct Signature {
    shapes: Vec<Shape>,
}

impl Signature {
    /// The signature of a bottom level of `geometries`.
    pub(crate) fn of(geometries: &[GeometryDesc]) -> Signature {
        let shapes = geometries
            .iter()
            .map(|g| Shape {
                kind: g.kind,
                flags: g.flags,
                index_format: g.index_format,
                vertex_format: g.vertex_format,
                index_count: g.index_count,
                vertex_count: g.vertex_count,
                transform: g.transform != 0,
                // (Only a cluster stream is decoded by the flip.)
                flip: g.index_format == decode::CLUSTER_FORMAT && g.vertex_stride & decode::STRIDE_FLIP != 0,
            })
            .collect();
        Signature { shapes }
    }

    /// Whether a structure built with `self` can be updated to `other`.
    pub(crate) fn same(&self, other: &Signature) -> bool {
        !self.shapes.is_empty() && self.shapes == other.shapes
    }
}

// ---------------------------------------------------------------------------
// Which structure of ours stands for which title address
// ---------------------------------------------------------------------------

/// Pool memory of ours ([`Suballocator`]): the pool, where in it, how much,
/// and the card address that is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Alloc {
    pub pool: u32,
    pub offset: u64,
    pub size: u64,
    pub va: u64,
}

/// What DXR says a build takes: our structure's bytes, and its scratch
/// for a build and for an update.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Sizes {
    pub result: u64,
    pub scratch: u64,
    pub update_scratch: u64,
}

/// What the CPU's check of one geometry's indices left, kept with the
/// structure built from them so that an update of the same indices need not
/// read them again ([`Kept`], `VICTORY_RT_UNCHANGED_UPDATES`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct KeptIndices {
    /// The title address the indices were read from (the geometry's own).
    pub at: u64,
    /// The title memory the check read ([`Plan::indices`]): a cluster stream
    /// whole, or the plain indices.
    pub range: (u64, u64),
    /// What the check found of them: a stream's header, or the plain
    /// indices' shape. It is what the decode pass is told.
    pub decode: decode::Part,
    /// The write-watch asking (`crate::watch::writes`) taken just BEFORE the
    /// read; 0 when the memory could not say.
    pub asked: u64,
    /// The frame of the read, for shader writes that landed since.
    pub frame: u64,
}

/// The kept checks of a bottom level, a geometry each (None for one with no
/// indices, or whose positions are decoded: those are always checked).
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub(crate) struct Kept {
    pub geometries: Vec<Option<KeptIndices>>,
}

/// A structure of ours, built for the title's structure at its key in
/// [`StructureMap`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct Entry {
    /// Bytes of title memory the title's structure takes from its start.
    pub title_len: u64,
    /// Whether [`Entry::title_len`] is only an upper bound of what the
    /// title's structure takes: a build's is the builder's size of a fresh
    /// build (the structure need not fill it), and a compaction's is what the
    /// size slot held when the copy was recorded (often an older structure's
    /// size: the compacted-size race). False for a static, whose length is
    /// what its packed header says it takes. One of these that a structure
    /// put in begins inside is cut short to end there instead of being
    /// dropped ([`StructureMap::take_overlapping`]).
    pub len_bound: bool,
    pub alloc: Alloc,
    /// What its geometry was built of (whether an update may be done).
    pub signature: Signature,
    /// DXR's build flags it was built with ([`dxr_flags`], never perform
    /// update): an update of it has to name the same ones.
    pub flags: u32,
    /// Built allowing update.
    pub allows_update: bool,
    /// The frame it was last built or updated in.
    pub built_frame: u64,
    /// The last frame a top level named it ([`StructureMap::lookup`]), or
    /// was built in, if none has yet.
    pub named_frame: u64,
    /// Unpacked by the title once (a static): never built by the title again,
    /// so losing ours is for good.
    pub static_: bool,
    /// The first frame a top level may name it ([`StructureMap::lookup`]).
    /// 0 for one whose memory holds a built structure for every list that
    /// can name it: built where the title builds its own, ahead of any top
    /// level of the title's that reads it, or built or updated over ours in
    /// place. [`HOLD`] frames on for one whose build no title build orders:
    /// a static from the retry queue, recorded into whatever list makes the
    /// next call, and one moved to new memory where ours stood before (a
    /// top level recorded after it on another thread may run before it).
    /// Until then a top level naming it is short of it, and gets the veto.
    pub named_from: u64,
    /// The slots whose top level named it, a bit a slot (set by
    /// [`StructureMap::lookup`]): when it is built again, moved or written
    /// over, those slots hold a top level of what is no longer there, and
    /// are not traced until a build into them is recorded
    /// ([`TopSlots::stale`]). A bit may outlive its slot's tie; it then only
    /// keeps that slot untraced until its next recorded build.
    pub named_by: u16,
    /// Its memory was last built into by a static from the retry queue
    /// whose [`Entry::named_from`] has not come yet: that build is ordered
    /// after no build of the title's, so no build of ours goes into this
    /// memory before then ([`reusable`]). Also what the veto's causes say
    /// of it ([`Missing::NotYet`]).
    pub retried: bool,
    /// Its table of the title's leaves ([`leaves`]): memory of the tables'
    /// buffer, filled by the pass recorded after its build, kept by an
    /// update, moved with its memory when that is reused, and let go with
    /// it. None when it has none (not triangles, no room).
    pub leaves: Option<Alloc>,
    /// The build of ours whose decoded geometry it holds, by the title's
    /// address and the frame it was built in (what its verdict cell was
    /// handed out for, `decode::cell`): kept when a compaction moves it,
    /// copied by a clone. A verdict that says that build was wrong lets go
    /// of every structure it went into, and of every later build at that
    /// address ([`StructureMap::take_decoded`]). None for a build the pass
    /// wrote nothing for.
    pub decoded_in: Option<(u64, u64)>,
    /// What DXR said it takes ([`Sizes`]): kept for an update of it, which
    /// has the same shape and flags, so the driver is not asked again.
    pub sizes: Option<Sizes>,
    /// The CPU's checks of the indices it was built from, kept for an update
    /// ([`Kept`]).
    pub checked: Kept,
    /// Its id in the seal ([`seal`], native modes alone): 1 to 65,535, kept
    /// by every build over the same title start; 0 for none (an older mode,
    /// or no id was left), and then it is never sealed, so its records read
    /// as not ours.
    pub seal: u16,
    /// Its generation in the seal: new with every build that is not an
    /// update in place, never 0 while it has an id. Rides with the id in the
    /// lookup table's word 7 ([`StructureMap::card_table`]).
    pub generation: u16,
    /// The number of the job that last built, updated or copied it, where jobs have one
    /// (the bridge to Vulkan; 0 for none): an update is recorded with the job it relies
    /// on, and is made a build if that job is not the last the card has run there.
    pub job: u64,
}

impl Entry {
    /// A structure just built in `frame` with DXR's `flags`, named as of
    /// then.
    pub(crate) fn new(title_len: u64, alloc: Alloc, signature: Signature, flags: u32, frame: u64, static_: bool) -> Entry {
        // (Perform update says how it was built this time, not what it is.)
        let flags = flags & !PERFORM_UPDATE;
        let allows_update = flags & ALLOW_UPDATE != 0;
        Entry {
            title_len,
            // (A static's length is its packed header's; every other is the
            // most the title's structure can take.)
            len_bound: !static_,
            alloc,
            signature,
            flags,
            allows_update,
            built_frame: frame,
            named_frame: frame,
            static_,
            named_from: 0,
            named_by: 0,
            retried: false,
            leaves: None,
            decoded_in: None,
            sizes: None,
            checked: Kept::default(),
            seal: 0,
            generation: 0,
            job: 0,
        }
    }
}

/// Whether a build of ours for the title's structure may go into the memory
/// of ours `held` there (at least `need` bytes of it), in `frame`: that
/// memory, or None (new memory is taken, and ours counts as moved). A build
/// `retried` from the queue is the new one.
///
/// Memory whose own build may not have run yet (before its
/// [`Entry::named_from`]) is reused all the same, unless that build was a
/// retried static's. Ours for one of the title's builds is recorded right
/// after it in the title's own list, and the title has to order its own
/// successive builds of one structure (an update reads the last one; two
/// builds of the same memory must not overlap): ours follow each other the
/// same way, so ours of the last frame has run by the time this one does,
/// and an update of it reads a built structure. Before, such memory was
/// never reused, which moved ours to new memory, held it back from the top
/// levels another [`HOLD`] frames, and so moved it again at the title's next
/// build: a bottom level the title builds every frame was never named again
/// once it had moved, and every top level naming it got the veto. A retried
/// static is recorded into whatever list makes the next call, ordered after
/// none of the title's builds: its memory still waits for its frame, and a
/// retried build goes only into memory whose build has surely run, as before.
pub(crate) fn reusable(held: Option<&Entry>, retried: bool, frame: u64, need: u64) -> Option<Alloc> {
    let held = held?;
    // (A retried static's build may still be on the way: not built over; and
    // a retried build follows nothing that would order it after held's.)
    if (held.retried || retried) && frame < held.named_from {
        return None;
    }
    // (Only while it holds the build: an update's always does.)
    Some(held.alloc).filter(|a| a.size >= need)
}

/// The first frame a top level may name ours just built in `frame`
/// ([`Entry::named_from`]): [`HOLD`] frames on for a retried static and for
/// one moved to new memory (no title build orders its build ahead of a top
/// level recorded on another thread), else at once; and never before the
/// frame of what stood in the memory it reuses (`kept`), whose own build is
/// what a top level recorded meanwhile may still find there.
pub(crate) fn named_from_after(retried: bool, moved: bool, kept: Option<u64>, frame: u64) -> u64 {
    let own = if retried || moved { frame.saturating_add(HOLD) } else { 0 };
    own.max(kept.unwrap_or(0))
}

/// Why a top level's instance names no bottom level of ours
/// ([`StructureMap::lookup`]): the veto's causes on the stats line.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Missing {
    /// Ours is there, but its [`Entry::named_from`] has not come yet: a
    /// retried static's, or one moved to new memory (`retried` false).
    NotYet { retried: bool },
    /// Nothing of ours begins there, but ours for a structure below it
    /// reaches over it: a copy or an offset into it we did not alias.
    Inside,
    /// Our last build for it was refused, for this reason.
    Refused(Refused),
    /// None of the above: never built for us, or let go since (a copy that
    /// dropped it, a top level built over it, room made).
    Never,
}

/// Places of [`Missing::index`]: not yet (moved, then retried), inside,
/// never, then refused by [`Refused::index`].
pub(crate) const MISSING_CAUSES: usize = 4 + Refused::ALL.len();

impl Missing {
    /// Its place in counts kept by cause ([`MISSING_CAUSES`] of them).
    pub(crate) fn index(self) -> usize {
        match self {
            Missing::NotYet { retried: false } => 0,
            Missing::NotYet { retried: true } => 1,
            Missing::Inside => 2,
            Missing::Never => 3,
            Missing::Refused(why) => 4 + why.index(),
        }
    }

    /// The cause of a place of [`Missing::index`], the inverse of it (what
    /// the lookup table of the card's pass says); anything unknown is
    /// `Never`. (The shader keeps the index; this is the reference's.)
    #[cfg(test)]
    pub(crate) fn from_index(index: u32) -> Missing {
        match index {
            0 => Missing::NotYet { retried: false },
            1 => Missing::NotYet { retried: true },
            2 => Missing::Inside,
            3 => Missing::Never,
            n => Refused::ALL.get(n as usize - 4).map_or(Missing::Never, |&why| Missing::Refused(why)),
        }
    }
}

/// Our structures by the title address of the title's structure they stand
/// for. The title reuses memory for structures of other sizes, so a
/// structure put in drops every one its title extent overlaps (as
/// `crate::memory`'s extents do); what is dropped is handed back to have its
/// memory freed.
#[derive(Default, Debug)]
pub(crate) struct StructureMap {
    map: BTreeMap<u64, Entry>,
    /// Title addresses whose last build of ours was refused, with why
    /// (only for [`Missing::Refused`]): gone again when ours is put in there,
    /// all forgotten past [`REFUSED_MOST`].
    refused_at: std::collections::HashMap<u64, Refused>,
    /// Moves with everything that changes what [`StructureMap::card_table`]
    /// would say (an entry put in, taken out, changed or refused), so a
    /// table written for it is used again until it does.
    generation: u64,
    /// The frames of the tables built on the card whose verdicts (which of ours
    /// their passes named) have not come in yet, with how many each ([`StructureMap::card_marks`]).
    card_pending: BTreeMap<u64, u32>,
    /// Since the stats line last took them ([`StructureMap::take_cuts`]):
    /// ours cut short to end where a structure put in begins instead of
    /// being dropped (one below it, or a compaction cut at ours inside it),
    /// and compactions cut to their source's own length.
    trimmed: u64,
    clamped: u64,
}

impl StructureMap {
    /// What the table of [`StructureMap::card_table`] would say moves with
    /// this number.
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    /// How many are held.
    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }

    /// Ours cut short instead of dropped, and compactions cut to their
    /// source's length, since the last call (back to zero).
    pub(crate) fn take_cuts(&mut self) -> (u64, u64) {
        (std::mem::take(&mut self.trimmed), std::mem::take(&mut self.clamped))
    }

    /// Bytes of pool memory those held take.
    pub(crate) fn bytes(&self) -> u64 {
        self.map.values().map(|e| e.alloc.size).sum()
    }

    /// Ours for the title's structure that begins at `start`.
    pub(crate) fn get(&self, start: u64) -> Option<&Entry> {
        self.map.get(&start)
    }

    /// The card address of ours for the title's structure at `addr`, which a
    /// top level built in `frame` into `slot` names (so it is in use as of
    /// `frame`, and `slot` is noted in [`Entry::named_by`]), and its table of
    /// leaves (found by the same walk of the map, so [`StructureMap::named`]
    /// takes one lookup an instance).
    /// Err before its [`Entry::named_from`]: its build may not have run
    /// when a list still to run builds the top level over it (it is noted as
    /// in use all the same, so it is not let go for room meanwhile). Err with
    /// the cause for one we have none for ([`Missing`]).
    pub(crate) fn lookup(&mut self, addr: u64, frame: u64, slot: usize) -> Result<(u64, Option<Alloc>), Missing> {
        let Some(entry) = self.map.get_mut(&addr) else {
            return Err(self.missing(addr));
        };
        // (Lists of several threads name it, not always in frame order.)
        entry.named_frame = entry.named_frame.max(frame);
        // (Not yet: its memory may still be another structure's, or zeros.)
        if frame < entry.named_from {
            return Err(Missing::NotYet { retried: entry.retried });
        }
        // (A slot past the table's names nothing a walk can trace.)
        if slot < TOP_SLOTS {
            entry.named_by |= 1 << slot;
        }
        Ok((entry.alloc.va, entry.leaves))
    }

    /// [`StructureMap::lookup`], and the contribution our instance record of
    /// it carries: its table of leaves' step ([`leaves::contribution`]),
    /// [`leaves::NO_LEAVES`] when it has none.
    pub(crate) fn named(&mut self, addr: u64, frame: u64, slot: usize) -> Result<(u64, u32), Missing> {
        // (One lookup an instance: this runs for every instance of every
        // top level, under the mirror's lock.)
        let (va, table) = self.lookup(addr, frame, slot)?;
        Ok((va, leaves::contribution(table.map(|t| t.offset))))
    }

    /// Ours for the title's structure that begins at `start`, to be changed.
    pub(crate) fn get_mut(&mut self, start: u64) -> Option<&mut Entry> {
        // (Its address or its table of leaves may change: the contribution
        // the card's table says is one of them.)
        self.generation += 1;
        self.map.get_mut(&start)
    }

    /// Why nothing of ours begins at `addr`: our last build for it refused,
    /// ours below it reaching over it, or neither.
    fn missing(&self, addr: u64) -> Missing {
        if let Some(&why) = self.refused_at.get(&addr) {
            return Missing::Refused(why);
        }
        // (At most one below reaches it: extents do not overlap.)
        let over = self.map.range(..addr).next_back().is_some_and(|(at, e)| at.saturating_add(e.title_len) > addr);
        if over { Missing::Inside } else { Missing::Never }
    }

    /// Our build for the title's structure at `start` was refused for `why`
    /// (nothing of ours is left there), noted for the veto's causes.
    pub(crate) fn refused(&mut self, start: u64, why: Refused) {
        if start == 0 {
            return;
        }
        // (Bounded: a title that builds at ever new addresses forgets one
        // older cause for each, never grows the note, and never turns every
        // refusal into "never built" at once.)
        if self.refused_at.len() >= REFUSED_MOST && !self.refused_at.contains_key(&start) {
            // (Any one: only the veto's labels read them.)
            if let Some(&old) = self.refused_at.keys().next() {
                self.refused_at.remove(&old);
            }
        }
        self.refused_at.insert(start, why);
        self.generation += 1;
    }

    /// Why our last build for the title's structure at `at` was refused, if
    /// the note of it is still kept ([`StructureMap::refused`]).
    pub(crate) fn refused_cause(&self, at: u64) -> Option<Refused> {
        self.refused_at.get(&at).copied()
    }

    /// Every structure of ours the decode pass's verdict on the build at the
    /// title's `dest` in `frame` says may hold a hole the title's has not,
    /// taken out by the title's address it is held for: each whose decoded
    /// geometry ([`Entry::decoded_in`]) is that build's (where a compaction
    /// moved it, a clone copied it) or a later build's at the same address.
    ///
    /// A later build there is taken too: the title rebuilds and refits most
    /// of its bottom levels every frame, so by the time a verdict is read
    /// ([`HOLD`] frames on) what is there is always newer than the build it
    /// was of; it decoded the same stream at the same address, so is just as
    /// suspect, and was not held back (the address was marked only now).
    /// Matched by its own build alone, a stream wrong at every build would
    /// never be let go. Nothing in the map at all for a verdict on an older
    /// build, or one at another address.
    pub(crate) fn take_decoded(&mut self, dest: u64, frame: u64) -> Vec<(u64, Entry)> {
        if dest == 0 {
            return Vec::new();
        }
        // (Rare, a whole walk of the map: only for a verdict that said
        // something.)
        let starts: Vec<u64> = self
            .map
            .iter()
            .filter(|(_, e)| e.decoded_in.is_some_and(|(at, built)| at == dest && built >= frame))
            .map(|(&start, _)| start)
            .collect();
        let gone: Vec<(u64, Entry)> = starts.into_iter().filter_map(|start| self.map.remove(&start).map(|e| (start, e))).collect();
        if !gone.is_empty() {
            self.generation += 1;
        }
        gone
    }

    /// Ours for `start` taken out (the title's structure there is gone, or
    /// its memory is to be reused for the next build).
    pub(crate) fn remove(&mut self, start: u64) -> Option<Entry> {
        let gone = self.map.remove(&start);
        if gone.is_some() {
            self.generation += 1;
        }
        gone
    }

    /// Puts `entry` in for the title's structure at `start`, dropping every
    /// one whose extent overlaps it: one that begins inside it (the same
    /// start too) and one that reaches into it from below. Gives back what
    /// was dropped, or `entry` itself when it is not taken (no start, no
    /// length, a length past the address space, or the map full).
    pub(crate) fn insert(&mut self, start: u64, entry: Entry) -> Result<Vec<Entry>, Entry> {
        let Some(end) = start.checked_add(entry.title_len).filter(|_| start != 0 && entry.title_len != 0) else {
            return Err(entry);
        };
        let dropped = self.take_overlapping(start, end);
        // (Full: the new one is not kept; what it overlapped is gone anyway.)
        if self.map.len() >= STRUCTURES_MOST {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(STRUCTURES_MOST, "host ray tracing: more structures than are kept; the newest are not built"));
            return Err(entry);
        }
        // (Ours is there now: an older refusal no longer says anything.)
        self.refused_at.remove(&start);
        self.map.insert(start, entry);
        self.generation += 1;
        Ok(dropped)
    }

    /// Takes out every one whose title extent overlaps `start..end`: one
    /// that begins inside it (the same start too), and one that reaches into
    /// it from below whose length is exact (a static's). One below whose
    /// length is only an upper bound ([`Entry::len_bound`]) is cut short to
    /// end at `start` and kept.
    ///
    /// Why the cut keeps the veto's guarantee (a top level of ours never
    /// misses what the title's would hit). The title packs its compacted
    /// structures back to back at their real sizes, and ours below took
    /// the slot's size, or the builder's size of a fresh build: both can be
    /// longer than the structure (the trace: a compaction at 0xd6ca7cc00
    /// of 0x30ac0, the title's next one at +0xc200). What begins at `start`
    /// writes title memory from `start` on, never at ours' own start, so the
    /// title's structure there, if a top level still names it, is the one
    /// ours was built (or moved) for: the title placed the new one at
    /// `start` because its own ends there (or it is dead, and then nothing
    /// names it until a build or copy at its start replaces ours). Ours is
    /// a whole DXR structure of all of its geometry in memory of ours; its
    /// title length is only where the title's bytes are said to be, so
    /// shortening it takes nothing away from what ours can hit. Were the
    /// title's structure longer after all, the new one has written over its
    /// tail, and ours still holds all of it: more than the title's, never
    /// less. One whose start is covered is dropped as before: its first
    /// bytes are the new structure's now.
    pub(crate) fn take_overlapping(&mut self, start: u64, end: u64) -> Vec<Entry> {
        // (An empty or upside-down range overlaps nothing, and a range of
        // the map's would panic on it.)
        if end <= start {
            return Vec::new();
        }
        // Those that begin inside it.
        let inside: Vec<u64> = self.map.range(start..end).map(|(&at, _)| at).collect();
        // The one below it that reaches into it (at most one: they do not
        // overlap); cut short when its length is only an upper bound.
        let mut below = self.map.range(..start).next_back().filter(|(at, e)| at.saturating_add(e.title_len) > start).map(|(&at, _)| at);
        if let Some(at) = below
            && let Some(e) = self.map.get_mut(&at).filter(|e| e.len_bound)
        {
            // (`at` is below `start`: the cut leaves at least a byte.)
            e.title_len = start - at;
            self.trimmed += 1;
            self.generation += 1;
            // (With the trace on: noted as cut, with what cut it.)
            missing_trace::note(missing_trace::Kind::Trim, 0, at, start - at, start, end - start);
            below = None;
        }
        // (With the trace on, each one let go is noted by its address.)
        if missing_trace::on() {
            for &at in inside.iter().chain(below.iter()) {
                let len = self.map.get(&at).map_or(0, |e| e.title_len);
                missing_trace::note(missing_trace::Kind::Gone, missing_trace::Gone::Overlapped as u32, at, len, start, end - start);
            }
        }
        let mut dropped: Vec<Entry> = inside.into_iter().filter_map(|at| self.map.remove(&at)).collect();
        if let Some(at) = below.and_then(|at| self.map.remove(&at)) {
            dropped.push(at);
        }
        if !dropped.is_empty() {
            self.generation += 1;
        }
        dropped
    }

    /// The length a compaction of `dest_len` bytes (its slot's size) from
    /// `source` to `dest` is keyed by, by [`StructureMap::alias`]'s bounds:
    /// no longer than ours at `source`, and no further than the first of
    /// ours that begins above `dest` inside it (ours at `source` aside: that
    /// is what the compaction moves). Gives the length, whether ours at
    /// `source` shortened it, and the start and length of ours that cut it.
    /// None when `dest` and `dest_len` do not read. Changes nothing, so the
    /// copy's other bookkeeping can be bounded by the same length first.
    pub(crate) fn compacted_len(&self, dest: u64, dest_len: u64, source: u64) -> Option<(u64, bool, Option<(u64, u64)>)> {
        if dest == 0 || dest_len == 0 || dest.checked_add(dest_len).is_none() {
            return None;
        }
        // (No longer than what it is a copy of.)
        let mut len = dest_len;
        let mut clamped = false;
        if let Some(from) = self.map.get(&source)
            && from.title_len != 0
            && from.title_len < len
        {
            len = from.title_len;
            clamped = true;
        }
        // (No further than ours that begins above `dest`, inside it; `dest`
        // plus `len` was checked above, and `len` only got shorter.)
        let next = self.map.range(dest + 1..dest + len).find(|(at, _)| **at != source).map(|(&at, e)| (at, e.title_len));
        if let Some((at, _)) = next {
            len = at - dest;
        }
        Some((len, clamped, next))
    }

    /// The title copied its structure at `source` to `dest` and took
    /// `dest_len` bytes there for it (a compaction): ours is not copied but
    /// moves to `dest` with that extent, and `source` has none from now on
    /// (its memory is free for the title's next structure, which is built
    /// anew). Gives back what the move dropped at `dest`; None when there is
    /// nothing of ours at `source`, or `dest` and `dest_len` do not read.
    ///
    /// `dest_len` is the size the compaction's slot held when the copy was
    /// recorded, and that is often not this structure's: the title asks the
    /// card for the compacted size, reads the slot a frame or two later on
    /// its CPU, and what is in the slot by then can be an older structure's
    /// size (the compacted-size race; the run's trace has the same lengths,
    /// 0x26380 and 0x19f240, on copies of unrelated structures frames apart,
    /// and lengths many times the title's own spacing of its next copy). The
    /// real size is not on the CPU at the call (the structure's bytes are the
    /// card's), so the length is bounded by what is known to be true:
    ///
    /// - never more than ours at `source` takes: a compaction is never longer
    ///   than the structure it compacts (counted as clamped);
    /// - never past the start of another of ours above `dest`: the title
    ///   packs its compactions back to back and does not hand a compaction
    ///   memory where a structure it still names begins; one that is dead
    ///   there is named by nothing until a build or copy at its start
    ///   replaces it (counted as trimmed). This is the cut of
    ///   [`StructureMap::take_overlapping`] seen from the other side: a
    ///   compaction's own length is no more than an upper bound, so ours
    ///   that begins inside it is not taken as written over. Only ours at
    ///   `dest` itself is (that is the memory the copy writes first).
    ///
    /// The veto's guarantee holds for the same reason as there: ours moved
    /// here is the whole structure, whatever length it is keyed by, and ours
    /// kept above it is the structure the title's at that start is, or one
    /// nothing names.
    pub(crate) fn alias(&mut self, dest: u64, dest_len: u64, source: u64) -> Option<Vec<Entry>> {
        // The length it is keyed by, worked out before anything changes.
        let (len, clamped, next) = self.compacted_len(dest, dest_len, source)?;
        let mut entry = self.map.remove(&source)?;
        self.generation += 1;
        // (Counted only for a move that happens: ours at `source` was there.)
        if clamped {
            self.clamped += 1;
        }
        if let Some((at, at_len)) = next {
            self.trimmed += 1;
            // (With the trace on: the copy's length as cut, and what cut it.)
            missing_trace::note(missing_trace::Kind::Trim, 0, dest, len, at, at_len);
        }
        entry.title_len = len;
        // (A compaction's length is never more than an upper bound.)
        entry.len_bound = true;
        // (Taken out first, so the source is never among what is dropped.)
        match self.insert(dest, entry) {
            Ok(dropped) => Some(dropped),
            // (Not kept: given back as dropped, so its memory is freed.)
            Err(entry) => Some(vec![entry]),
        }
    }

    /// Lets go of ours, to make room for `need` bytes: only structures no top
    /// level has named for [`HOLD`] frames as of `frame` (or as of the oldest
    /// table built on the card that is still waiting for its verdict, if
    /// that is older), built ones before
    /// statics (the title builds those again; a static lost is lost for
    /// good), the least recently named first, until their memory adds up to
    /// `need`. A structure named in the last [`HOLD`] frames is never let go,
    /// static or not. Gives back what was let go.
    pub(crate) fn evict(&mut self, frame: u64, need: u64) -> Vec<Entry> {
        // (Top levels built on the card say what they named some frames late:
        // idle frames are counted up to the oldest table still waiting.)
        let horizon = self.horizon(frame);
        // Those that may go, in the order they go in.
        let mut idle: Vec<(bool, u64, u64)> = self
            .map
            .iter()
            .filter(|(_, e)| horizon.saturating_sub(e.named_frame) >= HOLD)
            .map(|(&at, e)| (e.static_, e.named_frame, at))
            .collect();
        idle.sort_unstable();
        let mut freed = 0u64;
        let mut gone = Vec::new();
        for (_, _, at) in idle {
            if freed >= need {
                break;
            }
            if let Some(entry) = self.map.remove(&at) {
                freed = freed.saturating_add(entry.alloc.size);
                // (With the trace on: noted as let go for room.)
                missing_trace::note(missing_trace::Kind::Gone, missing_trace::Gone::Evicted as u32, at, entry.title_len, 0, 0);
                gone.push(entry);
            }
        }
        if !gone.is_empty() {
            self.generation += 1;
        }
        gone
    }

    /// A top level is built on the card in `frame`: its table names every
    /// structure we hold, and which of them its pass names is known only
    /// when its verdict comes in ([`StructureMap::card_named`], some frames
    /// later). Until then what any structure was last named in is not known
    /// past the oldest such table, so [`StructureMap::evict`] counts the idle
    /// frames up to that table's frame, never up to `frame`.
    pub(crate) fn card_marks(&mut self, frame: u64) {
        // (A table whose verdict never comes in, its cell lost, stops
        // counting once its slot's trace is over anyway.)
        self.card_pending.retain(|&at, _| frame.saturating_sub(at) <= 2 * HOLD);
        *self.card_pending.entry(frame).or_insert(0) += 1;
    }

    /// The verdict of a table built on the card in `frame` has come in (or
    /// will not): it is no longer a table whose naming is unknown.
    pub(crate) fn card_resolved(&mut self, frame: u64) {
        if let Some(n) = self.card_pending.get_mut(&frame) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                self.card_pending.remove(&frame);
            }
        }
    }

    /// Whether some table built on the card is still waiting for its verdict.
    #[cfg(test)]
    pub(crate) fn card_waiting(&self) -> bool {
        !self.card_pending.is_empty()
    }

    /// The frame idle frames are counted up to in `frame`: the oldest table
    /// built on the card that has no verdict yet (within `2 * HOLD` frames),
    /// else `frame` itself.
    fn horizon(&self, frame: u64) -> u64 {
        let oldest = self.card_pending.keys().next().copied().unwrap_or(frame);
        oldest.max(frame.saturating_sub(2 * HOLD)).min(frame)
    }

    /// The verdict of the table built on the card in `frame` into `slot` has
    /// come in: its pass named the rows of `rows` (the title starts of that
    /// table, sorted) whose bit in `bits` is set (a row past the bits is
    /// taken as named). Each such structure we still hold is in use as of
    /// `frame` and named by `slot`; each one that table held and its pass
    /// did not name is no longer named by `slot` (a build of it again leaves
    /// that slot untraced). A structure put in since the table is not in
    /// `rows` and is left as it is.
    pub(crate) fn card_named(&mut self, frame: u64, slot: usize, rows: &[u64], bits: &[u32]) {
        if slot >= TOP_SLOTS {
            return;
        }
        let bit = 1u16 << slot;
        let mut next = 0usize;
        // (Both are in order of title start: one walk of the two.)
        for (&start, entry) in self.map.iter_mut() {
            while rows.get(next).is_some_and(|&row| row < start) {
                next += 1;
            }
            if rows.get(next) != Some(&start) {
                continue;
            }
            let named = next >= records::NAMED_ROWS || bits.get(next / 32).is_some_and(|word| word >> (next % 32) & 1 != 0);
            if named {
                entry.named_frame = entry.named_frame.max(frame);
                entry.named_by |= bit;
            } else {
                entry.named_by &= !bit;
            }
        }
    }

    /// What the card's pass over a top level's records is told of ours, as
    /// of `frame`: every structure by its title address (ours with its
    /// card address and contribution once it may be named, else why not
    /// yet), and every refused address, each sorted. Says what
    /// [`StructureMap::named`] and `missing` would say of each address.
    ///
    /// `native`: every row of ours is `OURS` whatever `named_from` says (the
    /// seal answers "not yet" on the card, in list order, from the build's
    /// own generation), and word 7 carries the tag the pass checks the seal
    /// against: the id, and the generation in the high half. A row with no
    /// id has tag 0, which the pass reads as not ours.
    pub(crate) fn card_table(&self, frame: u64, native: bool) -> records::LookupTable {
        let rows = self
            .map
            .iter()
            .map(|(&start, e)| {
                let (status, va, contribution) = if native || frame >= e.named_from {
                    (records::OURS, e.alloc.va, leaves::contribution(e.leaves.map(|t| t.offset)))
                } else {
                    (Missing::NotYet { retried: e.retried }.index() as u32, 0, 0)
                };
                let tag = if native { u32::from(e.seal) | u32::from(e.generation) << 16 } else { 0 };
                [start as u32, (start >> 32) as u32, e.title_len.min(u64::from(u32::MAX)) as u32, status, va as u32, (va >> 32) as u32, contribution, tag]
            })
            .collect();
        let mut refused: Vec<[u32; 4]> =
            self.refused_at.iter().map(|(&start, &why)| [start as u32, (start >> 32) as u32, Missing::Refused(why).index() as u32, 0]).collect();
        refused.sort_unstable_by_key(|r| (r[1], r[0]));
        records::LookupTable { rows, refused }
    }
}

// ---------------------------------------------------------------------------
// Instance records
// ---------------------------------------------------------------------------

/// What [`patch_instances`] found.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct Patched {
    /// Records written.
    pub records: usize,
    /// Instances with a mask that name a bottom level we have none for: the
    /// hardware's top level would miss what the title's finds.
    pub missing_active: u32,
    /// Those by cause, at [`Missing::index`]: they add up to
    /// `missing_active`.
    pub missing: [u32; MISSING_CAUSES],
    /// Instances that can never be hit: a mask of 0, or no bottom level named.
    pub inactive: u32,
}

/// Bytes of one instance record.
pub(crate) const INSTANCE_BYTES: usize = size_of::<InstanceRecord>();

/// Writes the title's instance records `src` (its bytes where the title put
/// them, unaligned, whole records only) into `dst`, the memory our top level
/// is built from, with each record's bottom level swapped for ours by
/// `lookup` (title address to card address, and the contribution that names
/// the table of leaves of ours, [`StructureMap::named`]). Only those change: the
/// bottom level's qword, and the contribution, the low 24 bits of dword 13
/// (no hit group reads it: our walks trace inline, and read it back to find
/// the table). The matrix, id, mask and flags go over as they are, record i
/// to place i (DXR's InstanceIndex is the title's record index). A bottom
/// level `lookup` does not know becomes 0, which DXR takes as an instance
/// that is never hit, and counts as missing, by `lookup`'s cause, when its
/// mask is not 0; its contribution stays the title's.
///
/// `dst` is only written, never read: it is upload memory, write-combined.
pub(crate) fn patch_instances(src: &[u8], dst: &mut [InstanceRecord], mut lookup: impl FnMut(u64) -> Result<(u64, u32), Missing>) -> Patched {
    let records = (src.len() / INSTANCE_BYTES).min(dst.len());
    let mut patched = Patched { records, ..Patched::default() };
    for (i, out) in dst.iter_mut().take(records).enumerate() {
        // SAFETY: record i lies inside `src` (i < src.len() / 64); read unaligned, as the title's bytes are.
        let mut record = unsafe { src.as_ptr().add(i * INSTANCE_BYTES).cast::<InstanceRecord>().read_unaligned() };
        let active = record.id_mask >> 24 != 0;
        // (No bottom level named: the title's own walk skips it too.)
        if record.structure == 0 {
            patched.inactive += 1;
        } else {
            match lookup(record.structure) {
                Ok((va, table)) => {
                    record.structure = va;
                    record.contribution_flags = leaves::with_contribution(record.contribution_flags, table);
                    if !active {
                        patched.inactive += 1;
                    }
                }
                Err(why) => {
                    record.structure = 0;
                    if active {
                        patched.missing_active += 1;
                        patched.missing[why.index()] += 1;
                    } else {
                        patched.inactive += 1;
                    }
                }
            }
        }
        // One 64-byte write into the destination.
        *out = record;
    }
    patched
}

// ---------------------------------------------------------------------------
// The top levels' slots
// ---------------------------------------------------------------------------

/// A slot's [`TopSlot::trusted_from`] while no build into it for its
/// address has been recorded since it was tied or spoiled.
const UNTRUSTED: u64 = u64::MAX;

/// One slot of [`TopSlots`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct TopSlot {
    /// The title address of the top level built into it.
    start: u64,
    /// Bytes of title memory that top level takes (its extent).
    len: u64,
    /// The last frame the title built it in.
    built_frame: u64,
    /// The first frame its row may say it is to be traced: [`HOLD`] frames
    /// after the first build into it that was recorded for this address
    /// ([`UNTRUSTED`] until one is). Until then a list still to run may walk
    /// the title's structure at its address while the slot holds what was
    /// built into it before (another address's, or nothing of this one's).
    trusted_from: u64,
    tied: bool,
    /// The last build recorded into it was the title's top level whole
    /// ([`TopAs::Whole`]), not the veto: a trace of it can bound a walk.
    whole: bool,
    /// The last build recorded into it was built on the card from the
    /// title's records there ([`TopAs::Card`]): whether it is whole is
    /// known only once the pass has run, and said by `card_whole`.
    card: bool,
    /// The card's pass over the records of the build into it said that
    /// every record that can be hit names a bottom level of ours (the late
    /// verdict, [`TopSlots::card_verdict`]): kept until the next verdict, a
    /// build that is not on the card, or the slot is tied to another top
    /// level. Only then does a card build bound a walk.
    card_whole: bool,
    /// A bottom level of ours its last build named was built again, moved
    /// or written over since ([`TopSlots::stale`]): its instances name old
    /// geometry, or bound it by old boxes, and its row is not traced until
    /// the next build into it is recorded ([`TopSlots::recorded`]).
    stale: bool,
}

impl Default for TopSlot {
    fn default() -> Self {
        TopSlot { start: 0, len: 0, built_frame: 0, trusted_from: UNTRUSTED, tied: false, whole: false, card: false, card_whole: false, stale: false }
    }
}

/// What [`TopSlots::tie`] did.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Tie {
    pub slot: usize,
    /// The slot was tied to this address just now (or its length changed):
    /// its row in [`TopSlots::table`] is another one from now on.
    pub changed: bool,
}

/// Fixed places for the top levels of ours, each tied to one title top-level
/// address. A walk finds which of ours to trace by matching the node address
/// it is at against the table of these ([`TopSlots::table`]), however the
/// program came by that address. A slot is tied when its address is first
/// built and stays tied while the title builds there; it is tied to another
/// address only once its own has not been built for [`HOLD`] frames, so no
/// list still to run sees its entry change under a walk.
///
/// A row says "trace this slot" only while what the slot holds is the
/// title's top level at its address as any list still to run would walk it:
/// from [`HOLD`] frames after the first build recorded into it for that
/// address, every build since recorded, and the last one less than
/// `HOLD - 1` frames ago (the bottom levels that build named may be let go
/// [`HOLD`] frames after it, so the row is gone before their memory can be
/// another structure's).
#[derive(Default, Debug)]
pub(crate) struct TopSlots {
    slots: [TopSlot; TOP_SLOTS],
}

impl TopSlots {
    /// The slot for the title's top level at `start`, `len` bytes long,
    /// built in `frame`: the one tied to it (its length brought up to date
    /// if it changed), else a free one, else the one built longest ago if
    /// that is [`HOLD`] frames or more. None when all are held, or `start`
    /// and `len` do not read (the table holds lengths of 32 bits).
    pub(crate) fn tie(&mut self, start: u64, len: u64, frame: u64) -> Option<Tie> {
        if start == 0 || len == 0 || len > u64::from(u32::MAX) || start.checked_add(len).is_none() {
            return None;
        }
        // Already tied: built again, perhaps of another length.
        if let Some(slot) = self.slots.iter().position(|s| s.tied && s.start == start) {
            let s = &mut self.slots[slot];
            let changed = s.len != len;
            s.len = len;
            s.built_frame = s.built_frame.max(frame);
            return Some(Tie { slot, changed });
        }
        // A free slot, else the one built longest ago, if it is old enough.
        let slot = self.slots.iter().position(|s| !s.tied).or_else(|| {
            let (slot, s) = self.slots.iter().enumerate().min_by_key(|(_, s)| s.built_frame)?;
            (frame.saturating_sub(s.built_frame) >= HOLD).then_some(slot)
        })?;
        self.slots[slot] = TopSlot { start, len, built_frame: frame, trusted_from: UNTRUSTED, tied: true, whole: false, card: false, card_whole: false, stale: false };
        Some(Tie { slot, changed: true })
    }

    /// The slot tied to the title's top level at `start`.
    #[cfg(test)]
    pub(crate) fn slot_of(&self, start: u64) -> Option<usize> {
        self.slots.iter().position(|s| s.tied && s.start == start)
    }

    /// How many slots are tied.
    pub(crate) fn tied(&self) -> usize {
        self.slots.iter().filter(|s| s.tied).count()
    }

    /// Returns the tied top-level slot currently holding title TLAS address `start`, if any.
    pub(crate) fn slot_for(&self, start: u64) -> Option<usize> {
        if start == 0 {
            return None;
        }
        self.slots.iter().position(|s| s.tied && s.start == start)
    }

    /// A build into `slot` was recorded in `frame`, the title's top level
    /// `whole`, built on the card from its records there (`card`: not known
    /// whole until its verdict, [`TopSlots::card_verdict`]) or the veto:
    /// the first since it was tied (or spoiled) starts the [`HOLD`] frames
    /// after which its row is traced.
    pub(crate) fn recorded(&mut self, slot: usize, frame: u64, whole: bool, card: bool) {
        let Some(s) = self.slots.get_mut(slot).filter(|s| s.tied) else { return };
        s.whole = whole;
        s.card = card;
        // (What an earlier verdict said holds only of a build on the card;
        // the next one's own replaces it.)
        if !card {
            s.card_whole = false;
        }
        // (Built again: it names what its bottom levels are now.)
        s.stale = false;
        if s.trusted_from == UNTRUSTED {
            s.trusted_from = frame.saturating_add(HOLD);
        }
    }

    /// A build into `slot` was not recorded: it holds an older top level
    /// than the title's at its address, and is not traced again until a
    /// build is recorded and [`HOLD`] frames have passed.
    pub(crate) fn unrecorded(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.trusted_from = UNTRUSTED;
            s.whole = false;
            s.card = false;
            s.card_whole = false;
        }
    }

    /// The card's pass over the records of a build into `slot` of the title's
    /// top level at `start` has run and found it `whole` (every record that
    /// can be hit names a bottom level of ours) or not. Ignored when the slot
    /// is tied to another address by now. Whether the slot's verdict
    /// changed (it assists or stops assisting).
    pub(crate) fn card_verdict(&mut self, slot: usize, start: u64, whole: bool) -> bool {
        let Some(s) = self.slots.get_mut(slot).filter(|s| s.tied && s.start == start) else { return false };
        let changed = s.card_whole != whole;
        s.card_whole = whole;
        changed
    }

    /// The title built or copied something other than a top level over
    /// `start..start + len`: every slot whose address lies in it holds what
    /// is no longer there, and is not traced until the title builds a top
    /// level there again (as [`TopSlots::unrecorded`]). How many were.
    pub(crate) fn spoil(&mut self, start: u64, len: u64) -> usize {
        self.spoil_but(start, len, None)
    }

    /// The title builds a top level at `start`, `len` bytes long: every
    /// other slot whose extent overlaps it holds a top level whose memory
    /// the title has taken back (spoiled as by [`TopSlots::spoil`]), so a
    /// walk of the new one never matches an older slot's row. The slot tied
    /// at `start` itself is kept: built again there, it is the same top
    /// level, and its trust stands. How many were spoiled.
    pub(crate) fn spoil_others(&mut self, start: u64, len: u64) -> usize {
        self.spoil_but(start, len, Some(start))
    }

    /// [`TopSlots::spoil`] of the slots overlapping `start..start + len`,
    /// all but the one tied at `but`.
    fn spoil_but(&mut self, start: u64, len: u64, but: Option<u64>) -> usize {
        let end = start.saturating_add(len.max(1));
        let mut spoiled = 0;
        let overlaps = |s: &TopSlot| s.tied && Some(s.start) != but && s.start < end && s.start.saturating_add(s.len) > start;
        for s in self.slots.iter_mut().filter(|s| overlaps(s)) {
            s.trusted_from = UNTRUSTED;
            spoiled += 1;
        }
        spoiled
    }

    /// A bottom level of ours that the slots in `named_by` (a bit a slot,
    /// [`Entry::named_by`]) named was built again, moved or written over:
    /// each of those still tied is not traced until its next recorded build
    /// (its trust stands; only the build it holds is old). How many were
    /// marked.
    pub(crate) fn stale(&mut self, named_by: u16) -> usize {
        let mut marked = 0;
        for (n, s) in self.slots.iter_mut().enumerate() {
            // (Bit n is slot n; a slot no longer tied holds nothing traced.)
            if s.tied && named_by & (1 << n) != 0 {
                s.stale = true;
                marked += 1;
            }
        }
        marked
    }

    /// The slots whose last build recorded was built on the card, a bit a
    /// slot ([`Entry::named_by`]): the ones a structure put in is taken as
    /// named by until a verdict says which of them its pass named
    /// ([`StructureMap::card_named`]).
    pub(crate) fn card_mask(&self) -> u16 {
        self.slots.iter().enumerate().filter(|(_, s)| s.tied && s.card).fold(0u16, |bits, (n, _)| bits | 1 << n)
    }

    /// The table the walks read in `frame`, a row a slot: the start's low
    /// and high dwords, the length, and 1, for a slot that is to be traced
    /// ([`TopSlots`]) and holds a whole build ([`TopSlot::whole_build`]);
    /// zeros for every other.
    ///
    /// A slot traced but holding no whole build gets zeros as well, and a
    /// walk into that top level finds no row and runs unassisted, exactly
    /// as the console's: no trace and no guide. Two kinds of slot are left
    /// out. One vetoed on the CPU's path holds the veto's top level alone
    /// (one box, [`TopAs::Veto`], [`TopAs::Missing`]): its trace is one box
    /// test that ends at 0, cheap but settling nothing. One built on the
    /// card before its verdict says whole may hold the top level's real
    /// instances plus a per-record veto box for each record naming none of
    /// ours (`rt_records.rs`), and a trace of such a build is the costly
    /// one: the logs indicate it is what ran ON 3-12 times slower than
    /// emulated. Such a build may be whole, too, so leaving its row out
    /// until the verdict comes in (up to [`HOLD`] frames late) delays a
    /// trace that could have bounded and guided: a deliberate delay, not a
    /// no-op.
    pub(crate) fn table(&self, frame: u64) -> [[u32; 4]; TOP_SLOTS] {
        let mut table = [[0u32; 4]; TOP_SLOTS];
        for (row, s) in table.iter_mut().zip(&self.slots) {
            if s.traced(frame) && s.whole_build() {
                // (`tie` keeps the length within 32 bits.)
                *row = [s.start as u32, (s.start >> 32) as u32, s.len as u32, 1];
            }
        }
        table
    }

    /// Whether, in `frame`, some row of [`TopSlots::table`] is traced: only
    /// a slot holding the title's top level whole (or one built on the card
    /// that its pass said was) has one, so only then can a walk bound to the
    /// table be bounded by the card (with no row, no walk traces).
    pub(crate) fn assisting(&self, frame: u64) -> bool {
        self.slots.iter().any(|s| s.traced(frame) && s.whole_build())
    }

    /// The table the walks read in `frame` in the native modes, a row a
    /// slot as [`TopSlots::table`] has it: a row for a slot that is tied,
    /// whose last recorded build was made on the card (`card`), whose trust
    /// is not lost ([`TopSlot::trusted_from`] is not `UNTRUSTED`) and that was
    /// built less than `HOLD - 1` frames ago; zeros for every other. The row
    /// says only where a top level may be looked for: whether it may be
    /// traced is the card's own word of the slot ([`seal`]), compared with
    /// the row's start in the walk.
    ///
    /// Not waited for, against [`TopSlots::table`]: `trusted_from` (the slot
    /// word carries the start the walk compares), `stale` (every bottom
    /// level's seal item takes the slots that named it back, in list order)
    /// and the late verdict (the records pass writes the slot word itself).
    /// Kept: `trusted_from` is lost for a build that was not recorded
    /// ([`TopSlots::unrecorded`]) or a spoiled address, and the seal cannot
    /// see a build that never ran; and the build's age, which is the one rule
    /// left between a slot and bottom levels let go without a seal item
    /// (they are free again [`HOLD`] frames after the build that named them).
    pub(crate) fn table_native(&self, frame: u64) -> [[u32; 4]; TOP_SLOTS] {
        let mut table = [[0u32; 4]; TOP_SLOTS];
        for (row, s) in table.iter_mut().zip(&self.slots) {
            if s.native_row(frame) {
                // (`tie` keeps the length within 32 bits.)
                *row = [s.start as u32, (s.start >> 32) as u32, s.len as u32, 1];
            }
        }
        table
    }

    /// For the report of a lost device: every tied slot as it stands in `frame`, and whether
    /// [`TopSlots::table_native`] would give it a row now (`ROW`).
    pub(crate) fn said(&self, frame: u64) -> String {
        let slots: Vec<String> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.tied)
            .map(|(i, s)| {
                format!(
                    "slot {i}: {:#x}+{:#x} built {} frames ago{}{}{}{}{}",
                    s.start,
                    s.len,
                    frame.saturating_sub(s.built_frame),
                    if s.card { " card" } else { "" },
                    if s.card_whole { " whole" } else { "" },
                    if s.trusted_from == UNTRUSTED { " untrusted" } else { "" },
                    if s.stale { " stale" } else { "" },
                    if s.native_row(frame) { " ROW" } else { "" },
                )
            })
            .collect();
        if slots.is_empty() { "no slot tied".to_string() } else { slots.join("; ") }
    }

    /// Whether, in `frame`, some row of [`TopSlots::table_native`] is set.
    pub(crate) fn assisting_native(&self, frame: u64) -> bool {
        self.slots.iter().any(|s| s.native_row(frame))
    }

    /// How many slots, in `frame`, would be traced but hold no whole build
    /// (the veto, or a build on the card before its verdict): the rows
    /// [`TopSlots::table`] leaves out. Only the stats line reads it.
    pub(crate) fn rows_left_out(&self, frame: u64) -> usize {
        self.slots.iter().filter(|s| s.traced(frame) && !s.whole_build()).count()
    }
}

impl TopSlot {
    /// Its row says it is traced in `frame` ([`TopSlots`]): tied, held for
    /// [`HOLD`] frames since its first recorded build, built less than
    /// `HOLD - 1` frames ago, and no bottom level it names built again
    /// since (`stale`).
    fn traced(&self, frame: u64) -> bool {
        let fresh = frame.saturating_sub(self.built_frame) < HOLD - 1;
        self.tied && frame >= self.trusted_from && fresh && !self.stale
    }

    /// Its row in the native modes' table ([`TopSlots::table_native`]): tied,
    /// last built on the card, trusted at all, and built less than `HOLD - 1`
    /// frames ago.
    fn native_row(&self, frame: u64) -> bool {
        let fresh = frame.saturating_sub(self.built_frame) < HOLD - 1;
        self.tied && self.card && self.trusted_from != UNTRUSTED && fresh
    }

    /// Whether its last build recorded is the title's top level whole: by
    /// the CPU's path, or built on the card with its pass's verdict saying
    /// so. (A card slot whose verdict said whole keeps saying so for a newer
    /// card build until that one's own verdict comes in: its per-record
    /// veto boxes keep such a build correct while it is traced. They do not
    /// keep it cheap: a newer build that turns out missing is traced, veto
    /// boxes and all, until its own verdict, so each time a slot goes from
    /// whole to missing ON runs slower than emulated for up to [`HOLD`]
    /// frames. With a build every frame and verdicts late, only the
    /// verdict itself could say sooner.)
    fn whole_build(&self) -> bool {
        self.whole || (self.card && self.card_whole)
    }
}

// ---------------------------------------------------------------------------
// Pool memory
// ---------------------------------------------------------------------------

/// One pool: its card address, its bytes, and its free runs (offset,
/// bytes), in order of offset, none touching another.
#[derive(Debug)]
struct Pool {
    va: u64,
    bytes: u64,
    free: Vec<(u64, u64)>,
}

impl Pool {
    /// Gives `offset..offset + len` back to the free runs, joined to its
    /// neighbours. False (and nothing changed) if any of it is free already
    /// or it is not inside the pool.
    fn give_back(&mut self, offset: u64, len: u64) -> bool {
        let Some(end) = offset.checked_add(len).filter(|&end| len != 0 && end <= self.bytes) else {
            return false;
        };
        // Where it goes among the runs, and that it overlaps neither neighbour.
        let at = self.free.partition_point(|&(o, _)| o < offset);
        if at > 0 && self.free[at - 1].0 + self.free[at - 1].1 > offset {
            return false;
        }
        if at < self.free.len() && self.free[at].0 < end {
            return false;
        }
        // Joined to the run before and to the one after where they touch.
        let joins_before = at > 0 && self.free[at - 1].0 + self.free[at - 1].1 == offset;
        let joins_after = at < self.free.len() && self.free[at].0 == end;
        match (joins_before, joins_after) {
            (true, true) => {
                self.free[at - 1].1 += len + self.free[at].1;
                self.free.remove(at);
            }
            (true, false) => self.free[at - 1].1 += len,
            (false, true) => self.free[at] = (offset, self.free[at].1 + len),
            (false, false) => self.free.insert(at, (offset, len)),
        }
        true
    }

    /// The first free run that holds `size` bytes, taken from its front.
    fn take(&mut self, size: u64) -> Option<u64> {
        let at = self.free.iter().position(|&(_, len)| len >= size)?;
        let (offset, len) = self.free[at];
        if len == size {
            self.free.remove(at);
        } else {
            self.free[at] = (offset + size, len - size);
        }
        Some(offset)
    }
}

/// What has to be made before [`Suballocator::alloc`] can answer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Short {
    /// Another pool of [`POOL_BYTES`].
    Pool,
    /// A pool of its own of these bytes, for a structure longer than a pool.
    Dedicated(u64),
}

/// Our structures' memory: pools of [`POOL_BYTES`] (or one structure's own,
/// when it is longer) that the device side makes on a worker, handed out
/// first fit in [`STRUCTURE_ALIGN`]-byte steps. Memory let go is taken again
/// only [`HOLD`] frames later: a list still to run may build into it or
/// trace it until then.
#[derive(Default, Debug)]
pub(crate) struct Suballocator {
    pools: Vec<Pool>,
    /// Let go and not yet free again: the frame it is free from, and what.
    held: Vec<(u64, Alloc)>,
}

impl Suballocator {
    /// Takes a pool the device made, at card address `va`, `bytes` long; its
    /// number. None when it does not read (no bytes, an address DXR cannot
    /// build at, past the address space).
    pub(crate) fn add_pool(&mut self, va: u64, bytes: u64) -> Option<u32> {
        let bytes = bytes / STRUCTURE_ALIGN * STRUCTURE_ALIGN;
        if va == 0 || bytes == 0 || !va.is_multiple_of(STRUCTURE_ALIGN) || va.checked_add(bytes).is_none() {
            return None;
        }
        let pool = u32::try_from(self.pools.len()).ok()?;
        self.pools.push(Pool { va, bytes, free: vec![(0, bytes)] });
        Some(pool)
    }

    /// How many pools there are.
    #[cfg(test)]
    pub(crate) fn pools(&self) -> usize {
        self.pools.len()
    }

    /// Bytes free now, in all pools (not what is held).
    pub(crate) fn free_bytes(&self) -> u64 {
        self.pools.iter().flat_map(|p| &p.free).map(|&(_, len)| len).sum()
    }

    /// Bytes let go and still held.
    #[cfg(test)]
    pub(crate) fn held_bytes(&self) -> u64 {
        self.held.iter().map(|(_, a)| a.size).sum()
    }

    /// `size` bytes for a structure built in `frame`, or what has to be made
    /// first: another pool, or one of its own for a structure longer than a
    /// pool.
    pub(crate) fn alloc(&mut self, size: u64, frame: u64) -> Result<Alloc, Short> {
        self.reclaim(frame);
        // Whole steps, at least one.
        let size = size.max(1).checked_next_multiple_of(STRUCTURE_ALIGN).unwrap_or(u64::MAX);
        for (n, pool) in self.pools.iter_mut().enumerate() {
            if let Some(offset) = pool.take(size) {
                // (`add_pool` numbers pools in 32 bits.)
                return Ok(Alloc { pool: n as u32, offset, size, va: pool.va + offset });
            }
        }
        if size > POOL_BYTES { Err(Short::Dedicated(size)) } else { Err(Short::Pool) }
    }

    /// Lets go of `alloc` in `frame`: free again [`HOLD`] frames later.
    /// False (and nothing held) for memory that is not one of ours.
    pub(crate) fn free(&mut self, alloc: Alloc, frame: u64) -> bool {
        let ours = self.pools.get(alloc.pool as usize).is_some_and(|p| alloc.offset.checked_add(alloc.size).is_some_and(|end| end <= p.bytes));
        if !ours || alloc.size == 0 {
            return false;
        }
        self.held.push((frame.saturating_add(HOLD), alloc));
        true
    }

    /// What was let go [`HOLD`] frames before `frame` is free again.
    fn reclaim(&mut self, frame: u64) {
        let pools = &mut self.pools;
        self.held.retain(|&(from, a)| {
            if from > frame {
                return true;
            }
            // (Given back twice, or outside its pool: dropped, not freed.)
            let _ = pools.get_mut(a.pool as usize).is_some_and(|p| p.give_back(a.offset, a.size));
            false
        });
    }
}

// ---------------------------------------------------------------------------
// Statics waiting for room
// ---------------------------------------------------------------------------

/// A bottom level the title will not build again whose build was refused for
/// room (an unpacked static, or one of its own builds that is not an
/// update): what it is to be built from, owned (the title's descriptions
/// are not kept by the title).
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct StaticBuild {
    /// The title's structure it stands for, and its extent.
    pub dest: u64,
    pub title_len: u64,
    /// The title's build flags.
    pub flags: u32,
    pub geometries: Vec<GeometryDesc>,
}

/// The bottom levels the title will not build again whose build was refused
/// for room ([`Refused::NoRoom`]): the title unpacks a static once, and
/// builds the rest of its structures that are not updates once, so one that
/// is not built then is built later from here, the oldest first, or never.
/// At most
/// [`STATIC_RETRY_MOST`]; past that they are counted lost.
#[derive(Default, Debug)]
pub(crate) struct StaticRetry {
    queue: VecDeque<StaticBuild>,
    lost: u64,
}

impl StaticRetry {
    /// How many wait.
    pub(crate) fn len(&self) -> usize {
        self.queue.len()
    }

    /// Statics lost since the start: refused with the queue full.
    pub(crate) fn lost(&self) -> u64 {
        self.lost
    }

    /// Keeps `build` for later. One already waiting for the same structure
    /// is replaced where it waits (the title unpacked it again). False, and
    /// counted lost, when the queue is full.
    pub(crate) fn push(&mut self, build: StaticBuild) -> bool {
        if let Some(waiting) = self.queue.iter_mut().find(|b| b.dest == build.dest) {
            *waiting = build;
            return true;
        }
        if self.queue.len() >= STATIC_RETRY_MOST {
            self.lost += 1;
            return false;
        }
        self.queue.push_back(build);
        true
    }

    /// Up to `most` of those waiting, the oldest first, to be built now.
    pub(crate) fn take(&mut self, most: usize) -> Vec<StaticBuild> {
        let n = most.min(self.queue.len());
        self.queue.drain(..n).collect()
    }

    /// Builds taken that still found no room, back at the front in the
    /// order given (they are still the oldest). Past the most kept, the
    /// newest at the back are lost.
    pub(crate) fn give_back(&mut self, builds: Vec<StaticBuild>) {
        for build in builds.into_iter().rev() {
            self.queue.push_front(build);
        }
        while self.queue.len() > STATIC_RETRY_MOST {
            self.queue.pop_back();
            self.lost += 1;
        }
    }

    /// The title compacted its structure at `source` into `dest` (`len` bytes
    /// there): a build waiting for `source` now waits for `dest`. False when
    /// none waits there or `dest`/`len` do not read.
    pub(crate) fn moved(&mut self, source: u64, dest: u64, len: u64) -> bool {
        if dest == 0 || len == 0 || dest.checked_add(len).is_none() {
            return false;
        }
        let Some(b) = self.queue.iter_mut().find(|b| b.dest == source) else {
            return false;
        };
        b.dest = dest;
        b.title_len = len;
        true
    }

    /// The build waiting whose title extent holds `addr`, as its start and
    /// length (for the trace of what the veto's causes count).
    pub(crate) fn waiting_over(&self, addr: u64) -> Option<(u64, u64)> {
        self.queue.iter().find(|b| b.dest <= addr && addr < b.dest.saturating_add(b.title_len.max(1))).map(|b| (b.dest, b.title_len))
    }

    /// Forgets those waiting whose title extent overlaps `start..start +
    /// len`: the title has built something else there, so the static is
    /// gone. How many were forgotten.
    pub(crate) fn forget_overlapping(&mut self, start: u64, len: u64) -> usize {
        let end = start.saturating_add(len);
        let before = self.queue.len();
        self.queue.retain(|b| b.dest.saturating_add(b.title_len) <= start || b.dest >= end);
        before - self.queue.len()
    }
}

// ---------------------------------------------------------------------------
// Bottom levels mirrored from the title's calls
// ---------------------------------------------------------------------------

/// Refused statics taken into one build call at most ([`StaticRetry`]): the
/// title records its builds 16 to a batch, so a list is never made much
/// longer by those waiting.
pub(crate) const RETRIES_A_CALL: usize = 32;

/// One bottom level the title's builder is asked to build, update or unpack,
/// as the interposer (victory-hle's `bvh_builder`) hands it over: where the
/// title's structure goes and how many bytes it takes there (the builder's
/// own size), where an update reads from, the title's build flags, and every
/// one of its geometry descriptions, read where the title put them, or why
/// they could not be read ([`Refused::Layout`], [`Refused::Unread`]).
#[derive(Clone, Debug)]
pub struct BottomBuild {
    pub dest: u64,
    pub source: u64,
    pub title_len: u64,
    pub flags: u32,
    pub geometries: Result<Vec<GeometryDesc>, Refused>,
}

/// One geometry of a bottom level to be built: its plan, and the copy of
/// title memory each of its ranges is read from (`C`: on the card, the host
/// copy, `crate::shadow::Shadow`; in the tests, anything).
pub(crate) struct Geometry<C> {
    pub plan: Plan,
    pub indices: Option<C>,
    pub vertices: C,
    pub transform: Option<C>,
    /// Its indices were not read: the kept check of an earlier build stands
    /// for them ([`Reuse`]).
    pub reused: bool,
}

/// What a bottom level's planning may keep of the checks of the build it
/// updates: the checks themselves, and the test that says whether the title
/// memory they read is as it was (given the check and the copy that holds
/// its range).
pub(crate) struct Reuse<'a, C> {
    pub kept: &'a Kept,
    pub unwritten: &'a mut dyn FnMut(&KeptIndices, &C) -> bool,
}

/// The geometries of a bottom level planned ([`geometry_plan`], a cluster
/// stream's header read through `read`), each range with the copy `find`
/// has for it (asked by title address and bytes), or why not: the first
/// geometry refused says why, a range no copy holds is
/// [`Refused::NoCopy`], and a bottom level of no geometry is
/// [`Refused::Layout`]. Nothing is kept: a refusal leaves nothing behind.
///
/// With `reuse`, a geometry whose indices have a kept check at the same
/// address, with the title memory that check read unwritten since
/// ([`Reuse::unwritten`]), is planned from the kept finding and its indices
/// are not read ([`Geometry::reused`]); every other geometry is checked as
/// without it. A geometry whose positions are decoded is always checked.
pub(crate) fn planned<C>(
    geometries: &[GeometryDesc],
    mut find: impl FnMut(u64, u64) -> Option<C>,
    mut read: impl FnMut(u64, &mut [u8]) -> bool,
    mut reuse: Option<Reuse<'_, C>>,
) -> Result<Vec<Geometry<C>>, Refused> {
    if geometries.is_empty() {
        return Err(Refused::Layout);
    }
    let mut planned = Vec::with_capacity(geometries.len());
    for (n, g) in geometries.iter().enumerate() {
        // The kept check of this geometry, if its memory stands as it was.
        // (The copy of its range is looked up for that test, and used again
        // below when the plan's range is the one it was found for.)
        let mut found: Option<((u64, u64), C)> = None;
        let mut kept = None;
        if let Some(r) = reuse.as_mut()
            && g.vertex_format != decode::QUANTIZED_FORMAT
            && let Some(k) = r.kept.geometries.get(n).copied().flatten()
            && k.at == g.indices
            && k.asked != 0
            && let Some(copy) = find(k.range.0, k.range.1)
        {
            if (r.unwritten)(&k, &copy) {
                kept = Some(k);
            }
            found = Some((k.range, copy));
        }
        // (A plan that reads nothing of the indices took the kept finding.)
        let mut reads = 0u32;
        let plan = geometry_plan_kept(
            g,
            |at, into| {
                reads += 1;
                read(at, into)
            },
            kept.as_ref(),
        )?;
        let reused = kept.is_some() && reads == 0;
        // Each range the plan has, from the copy that holds it.
        let mut copy = |range: Option<(u64, u64)>| -> Result<Option<C>, Refused> {
            match range {
                None => Ok(None),
                Some((at, len)) => match found.take_if(|(held, _)| *held == (at, len)) {
                    Some((_, copy)) => Ok(Some(copy)),
                    None => find(at, len).map(Some).ok_or(Refused::NoCopy),
                },
            }
        };
        let indices = copy(plan.indices)?;
        let vertices = copy(Some(plan.vertices))?.ok_or(Refused::NoCopy)?;
        let transform = copy(plan.transform)?;
        planned.push(Geometry { plan, indices, vertices, transform, reused });
    }
    Ok(planned)
}

/// Whether title memory read after an asking `asked` is unwritten as of the
/// answer `now` with the pages found written, `(page, asking that found it)`
/// ([`crate::watch::writes`]). `asked` is taken BEFORE the read: a number
/// `writes` returned is already allocated, so every note of a write made
/// after the read (by the kernel's answer or by the owner of the memory)
/// carries a number above it. Every written page has to be found by an
/// asking no later than `asked` (a page found by it was written before the
/// read; a later number is a write that may follow the read), and the
/// answer has to be of a later asking than `asked` (one asking's answer
/// cannot say what was written after it). Never for memory that could not
/// say (`asked` 0).
pub(crate) fn untouched_since(asked: u64, now: u64, written: &[(usize, u64)]) -> bool {
    asked != 0 && now > asked && written.iter().all(|&(_, found)| found <= asked)
}

/// Whether the title memory a kept check read is as it was, from the answers
/// that say so: no shader of a submission not yet copied back is declared to
/// write it (`pending`), none landed in a frame since (`landed`), and the
/// journal (`writes`, asked only when the first two are clear) finds nothing
/// written after the check's asking ([`untouched_since`]).
pub(crate) fn range_unwritten(asked: u64, pending: bool, landed: bool, writes: impl FnOnce() -> Option<(u64, Vec<(usize, u64)>)>) -> bool {
    if pending || landed {
        return false;
    }
    writes().is_some_and(|(now, written)| untouched_since(asked, now, &written))
}

/// The sizes an update of `held` takes without asking DXR: the ones it gave
/// the structure being updated (same shape and flags, which [`bottom_how`]
/// held against ours). None for a fresh build, a rebuild, no structure held,
/// or with the switch off (`keeping`).
pub(crate) fn sizes_kept(over: Over, held: Option<&Entry>, keeping: bool) -> Option<Sizes> {
    held.filter(|_| keeping && over == Over::Update).and_then(|e| e.sizes)
}

/// The kept checks an update of `held` may plan from: those of ours at the
/// address when this build is an update of it (`over`), and the address has
/// no verdict cell held for it (`marked`: the pass found a build there wrong
/// before, and its next build is held back until its own verdict is read,
/// which must not wait on a check skipped); `allowed` is the switch.
pub(crate) fn kept_checks(over: Over, held: Option<&Entry>, marked: bool, allowed: bool) -> Option<&Kept> {
    let held = held.filter(|_| allowed && !marked && over == Over::Update)?;
    (!held.checked.geometries.is_empty()).then_some(&held.checked)
}

/// The checks to keep of a bottom level just planned: a reused geometry
/// keeps the check it took ([`Kept`] of the build before), any other has the
/// one just read, with the asking of its geometry in `asked` (by geometry
/// index), taken before the read (see [`untouched_since`]; 0 when it could
/// not say or none was taken). Only geometries with checked indices, and
/// none that decodes its positions.
pub(crate) fn kept_after<C>(planned: &[Geometry<C>], before: Option<&Kept>, frame: u64, asked: &[u64]) -> Kept {
    let geometries = planned
        .iter()
        .enumerate()
        .map(|(n, g)| match (g.plan.decode_indices, g.plan.indices, g.plan.decode_positions) {
            (Some((at, decode)), Some(range), None) if g.reused => before.and_then(|b| b.geometries.get(n).copied().flatten()).filter(|k| k.at == at && k.decode == decode && k.range == range),
            (Some((at, decode)), Some(range), None) => Some(KeptIndices { at, range, decode, asked: asked.get(n).copied().unwrap_or(0), frame }),
            _ => None,
        })
        .collect();
    Kept { geometries }
}

/// How a bottom level of ours is built over what of ours stood at its
/// address ([`bottom_how`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Over {
    /// Built anew: nothing of ours stood there, or the title builds anew too.
    Fresh,
    /// Updated in place: the title updates its own over itself, and ours was
    /// built allowing that, with the same flags and of geometry of the same
    /// shape ([`Signature::same`]).
    Update,
    /// Built anew where the title updates: ours could not take the update
    /// (its geometry changed shape, its flags differ, it was not built
    /// allowing one, or the title's update goes to another place).
    Rebuild,
}

/// How the title's bottom level at `dest`, built with the title's
/// `title_flags` (an update reads `source`) out of geometry of `signature`,
/// is built for us, given ours `held` there, and with which of DXR's flags.
/// A build that is not an update keeps allow update when the title asks for
/// it, so the title's next update can be one of ours as well.
pub(crate) fn bottom_how(held: Option<&Entry>, signature: &Signature, title_flags: u32, dest: u64, source: u64) -> (Over, u32) {
    let built = dxr_flags(title_flags, false);
    // (Nothing of ours there, or the title builds anew: so do we.)
    let Some(held) = held.filter(|_| title_flags & PERFORM_UPDATE != 0) else {
        return (Over::Fresh, built);
    };
    // Ours are updated over themselves only: an update into another place
    // than its source is built anew.
    let takes_it = source == dest && held.allows_update && held.flags == built && held.signature.same(signature);
    if takes_it { (Over::Update, dxr_flags(title_flags, true)) } else { (Over::Rebuild, built) }
}

/// The title length ours for the title's bottom level at `dest` is keyed
/// by: for an update over itself with ours `held` there, the shorter of
/// ours and the length asked (ours moved by a compaction has the compacted
/// size); else the length asked.
pub(crate) fn kept_title_len(held: Option<&Entry>, title_flags: u32, dest: u64, source: u64, asked: u64) -> u64 {
    match held {
        Some(h) if title_flags & PERFORM_UPDATE != 0 && source == dest && h.title_len != 0 && asked != 0 => h.title_len.min(asked),
        _ => asked,
    }
}

/// What became of the bottom levels mirrored and the copies of them since
/// the last line ([`Tally`] adds a call's counts at once).
pub(crate) struct Mirrored {
    pub(crate) built: AtomicU64,
    pub(crate) updated: AtomicU64,
    pub(crate) rebuilt: AtomicU64,
    /// The title's updates that found nothing of ours at their address.
    pub(crate) over_nothing: AtomicU64,
    /// Builds refused for room, by what ran short: scratch, or pool memory.
    pub(crate) short_scratch: AtomicU64,
    pub(crate) short_pool: AtomicU64,
    /// The title's own builds (not updates) that waited for room.
    pub(crate) built_waited: AtomicU64,
    /// Compactions of a size that did not read: ours at both ends let go
    /// (nothing of ours at the source), and ours at the source moved by its
    /// own length.
    pub(crate) unsized_: AtomicU64,
    pub(crate) unsized_moved: AtomicU64,
    /// Compactions whose source held nothing of ours, by what was known of
    /// it: a build waiting there, a refusal noted there, or neither.
    pub(crate) from_waiting: AtomicU64,
    pub(crate) from_refused: AtomicU64,
    pub(crate) from_none: AtomicU64,
    /// Statics built when the title unpacked them, built later from the
    /// queue, lost (the queue full, or refused for good when tried again),
    /// and structures of ours let go for room.
    pub(crate) statics: AtomicU64,
    pub(crate) retried: AtomicU64,
    pub(crate) lost: AtomicU64,
    pub(crate) evicted: AtomicU64,
    /// By [`Refused::index`].
    pub(crate) refused: [AtomicU64; Refused::ALL.len()],
    /// The title's copies: compactions that moved ours, clones built of ours,
    /// and copies that left nothing of ours at the copy's address.
    pub(crate) aliased: AtomicU64,
    pub(crate) cloned: AtomicU64,
    pub(crate) dropped: AtomicU64,
}

pub(crate) static MIRRORED: Mirrored = Mirrored {
    built: AtomicU64::new(0),
    updated: AtomicU64::new(0),
    rebuilt: AtomicU64::new(0),
    over_nothing: AtomicU64::new(0),
    short_scratch: AtomicU64::new(0),
    short_pool: AtomicU64::new(0),
    built_waited: AtomicU64::new(0),
    unsized_: AtomicU64::new(0),
    unsized_moved: AtomicU64::new(0),
    from_waiting: AtomicU64::new(0),
    from_refused: AtomicU64::new(0),
    from_none: AtomicU64::new(0),
    statics: AtomicU64::new(0),
    retried: AtomicU64::new(0),
    lost: AtomicU64::new(0),
    evicted: AtomicU64::new(0),
    refused: [const { AtomicU64::new(0) }; Refused::ALL.len()],
    aliased: AtomicU64::new(0),
    cloned: AtomicU64::new(0),
    dropped: AtomicU64::new(0),
};

/// One call's counts, added to [`MIRRORED`] once the call's builds are
/// recorded (a call whose list records nowhere counts its builds refused).
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct Tally {
    pub(crate) built: u64,
    pub(crate) updated: u64,
    pub(crate) rebuilt: u64,
    pub(crate) statics: u64,
    pub(crate) retried: u64,
    pub(crate) lost: u64,
    pub(crate) refused: [u64; Refused::ALL.len()],
}

impl Tally {
    /// A bottom level built over what stood there (`over`); a static's
    /// first build counts as a static, whatever stood there.
    pub(crate) fn made(&mut self, over: Over, static_: bool) {
        match (static_, over) {
            (true, _) => self.statics += 1,
            (false, Over::Fresh) => self.built += 1,
            (false, Over::Update) => self.updated += 1,
            (false, Over::Rebuild) => self.rebuilt += 1,
        }
    }

    pub(crate) fn refused(&mut self, why: Refused) {
        self.refused[why.index()] += 1;
    }

    /// The builds were not recorded after all: `jobs` of them, refused for
    /// room (their counts as built are taken back).
    pub(crate) fn unrecorded(&mut self, jobs: u64) {
        *self = Tally { lost: self.lost, refused: self.refused, ..Tally::default() };
        self.refused[Refused::NoRoom.index()] += jobs;
    }

    /// Added to [`MIRRORED`].
    pub(crate) fn add(&self) {
        let m = &MIRRORED;
        for (sum, n) in [
            (&m.built, self.built),
            (&m.updated, self.updated),
            (&m.rebuilt, self.rebuilt),
            (&m.statics, self.statics),
            (&m.retried, self.retried),
            (&m.lost, self.lost),
        ] {
            if n != 0 {
                sum.fetch_add(n, Relaxed);
            }
        }
        for (sum, &n) in m.refused.iter().zip(&self.refused) {
            if n != 0 {
                sum.fetch_add(n, Relaxed);
            }
        }
    }
}

/// The hardware's clause of the builder's stats line, over the `frames`
/// since the last one, and the counts back to zero: the bottom levels a
/// frame (built, updated in place, rebuilt where an update could not be
/// done), the updates that found nothing of ours, the statics since the last line (built, built later from the
/// queue, lost, still waiting), the refusals a frame by reason, the copies,
/// ours cut short instead of dropped and compactions cut to their source
/// (`cuts`, [`StructureMap::take_cuts`]), and what is held: `held`
/// structures in `bytes` of pool memory.
fn mirrored_said(frames: f64, held: usize, bytes: u64, waiting: usize, cuts: (u64, u64)) -> String {
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let m = &MIRRORED;
    let frames = frames.max(1.0);
    let per = |a: &AtomicU64| take(a) as f64 / frames;
    let refused: Vec<String> = Refused::ALL
        .iter()
        .filter_map(|why| {
            let n = take(&m.refused[why.index()]);
            (n != 0).then(|| format!("{} {:.1}", why.name(), n as f64 / frames))
        })
        .collect();
    let refused = if refused.is_empty() { "none".to_string() } else { refused.join(", ") };
    // (Compactions of nothing of ours, by what was known of the source.)
    let (gone_w, gone_r, gone_n) = (per(&m.from_waiting), per(&m.from_refused), per(&m.from_none));
    format!(
        "bottom built {:.1}, updated {:.1}, rebuilt {:.1} a frame; updates over nothing {:.1} a frame; statics built {}, retried {}, lost {}, waiting {waiting} (of the title's builds {});          refused a frame: {refused}; room short a frame: scratch {:.1}, pool {:.1}; copies aliased {:.1} (unsized {}), cloned {:.1}, dropped {:.1} a frame (unsized {}); trimmed {:.1} a frame (compactions cut to their source {:.1}); compacted from nothing {:.1} (waiting {:.1}, refused {:.1}, none {:.1}) a frame; let go for room {};          held {held} structures, {:.0} MiB",
        per(&m.built),
        per(&m.updated),
        per(&m.rebuilt),
        per(&m.over_nothing),
        take(&m.statics),
        take(&m.retried),
        take(&m.lost),
        take(&m.built_waited),
        per(&m.short_scratch),
        per(&m.short_pool),
        per(&m.aliased),
        take(&m.unsized_moved),
        per(&m.cloned),
        per(&m.dropped),
        take(&m.unsized_),
        cuts.0 as f64 / frames,
        cuts.1 as f64 / frames,
        gone_w + gone_r + gone_n,
        gone_w,
        gone_r,
        gone_n,
        take(&m.evicted),
        bytes as f64 / f64::from(1u32 << 20),
    )
}

// ---------------------------------------------------------------------------
// Top levels mirrored from the title's calls
// ---------------------------------------------------------------------------

/// DXR's build flags of every top level of ours: built anew each time the
/// title builds or updates its own (a few thousand instances, a small build
/// next to the walks that trace it), and only ever traced. The slots are
/// made as large as DXR says a top level of [`TOP_CAPACITY`] instances
/// built with these takes.
pub(crate) const TOP_FLAGS: u32 = PREFER_FAST_TRACE;

/// One top level the title's builder is asked to build or update, as the
/// interposer (victory-hle's `bvh_builder`) hands it over: where the title's
/// structure goes and how many bytes it takes there (the builder's own
/// size), the title's build flags, and where its instance records are and
/// how many (title address and count), or why they cannot be read
/// ([`Refused::Layout`]: laid out as pointers to records).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopBuild {
    pub dest: u64,
    pub title_len: u64,
    pub flags: u32,
    pub instances: Result<(u64, u32), Refused>,
}

/// The title's records a top level of ours is built from (title address and
/// count), or why the veto alone is built instead: records laid out other
/// than as an array, none, more than a top level of ours holds, or at an
/// address that does not read.
pub(crate) fn top_asked(build: &TopBuild) -> Result<(u64, u32), Refused> {
    let (at, count) = build.instances?;
    if count == 0 || count > TOP_CAPACITY {
        return Err(Refused::Instances);
    }
    // (Whole records up to the end of the address space.)
    let bytes = u64::from(count) * INSTANCE_BYTES as u64;
    if at == 0 || at.checked_add(bytes).is_none() {
        return Err(Refused::Unread);
    }
    Ok((at, count))
}

/// Whether a top level's `bytes` of records from title address `at` lie
/// whole in the upload memory allocation `block` (`crate::upload::block`'s
/// answer for `at`: where the allocation begins and its bytes, None when
/// `at` is in none). Else [`Refused::NotInUpload`]: only records the title's
/// CPU wrote before the call are what its build reads.
pub(crate) fn records_in_upload(at: u64, bytes: u64, block: Option<(usize, usize)>) -> Result<(), Refused> {
    let Some((from, len)) = block else {
        return Err(Refused::NotInUpload);
    };
    // (Widened: an allocation's end may lie past what a usize adds up to.)
    let (from, len) = (from as u64, len as u64);
    let end = at.checked_add(bytes).ok_or(Refused::NotInUpload)?;
    if at >= from && from.checked_add(len).is_some_and(|block_end| end <= block_end) {
        Ok(())
    } else {
        Err(Refused::NotInUpload)
    }
}

/// What a top level of ours is built as.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum TopAs {
    /// The title's records, this many, with our bottom levels in them.
    Whole(u32),
    /// The title's records, this many, which lie on the card: patched by a
    /// pass recorded before the build (the per-record veto for those that
    /// name no bottom level of ours), what became of them said by the
    /// pass's verdict, some frames later.
    Card(u32),
    /// The veto alone, for this reason.
    Veto(Refused),
    /// The veto alone: instances that can be hit name a bottom level we
    /// have none for (ours would miss what the title's finds), this many by
    /// cause ([`Missing::index`]).
    Missing([u32; MISSING_CAUSES]),
}

/// What a top level of ours is built as: `asked` is its count of records
/// ([`top_asked`]) or the refusal met on the way to building it, `patched`
/// what [`patch_instances`] found in its records (None: not read). The
/// whole of it only when every record was read and patched and none that
/// can be hit is missing; else the veto alone, which settles nothing, so the
/// title's own walk answers as it would without ours.
pub(crate) fn top_as(asked: Result<u32, Refused>, patched: Option<Patched>) -> TopAs {
    let count = match asked {
        Ok(count) => count,
        Err(why) => return TopAs::Veto(why),
    };
    let Some(patched) = patched else {
        return TopAs::Veto(Refused::ShortRecords);
    };
    // (A record short: the ring had less room than the title's records.)
    if patched.records != count as usize {
        return TopAs::Veto(Refused::ShortRecords);
    }
    if patched.missing_active > 0 {
        return TopAs::Missing(patched.missing);
    }
    TopAs::Whole(count)
}

/// What became of the title's top levels since the last line
/// ([`TopTally`] adds a call's counts at once).
struct Topped {
    /// Top levels of ours whose build was recorded, whole or the veto.
    built: AtomicU64,
    whole: AtomicU64,
    /// Instances of those built whole.
    instances: AtomicU64,
    /// Built as the veto alone, by [`Refused::index`], and for missing
    /// bottom levels (with the instances missing).
    vetoed: [AtomicU64; Refused::ALL.len()],
    missing: AtomicU64,
    missing_instances: AtomicU64,
    /// The instances missing, by cause ([`Missing::index`]).
    missing_by: [AtomicU64; MISSING_CAUSES],
    /// Built on the card from records there ([`TopAs::Card`]) and their
    /// instances; their verdicts count into `whole`, `missing` and `vetoed`
    /// when the card's pass has run. Verdicts of lists whose pass wrote
    /// nothing (not run), and of those with no copy of the records at the
    /// build (the veto was built).
    card: AtomicU64,
    card_instances: AtomicU64,
    card_unrun: AtomicU64,
    card_unread: AtomicU64,
    /// Not built: no slot was free, or the list recorded nowhere.
    unslotted: AtomicU64,
    unrecorded: AtomicU64,
    /// Dispatches of programs whose walks ask the hardware, bound to our
    /// slot table and views, and bound to the table of no slots instead
    /// ([`walk_bound`]).
    walks_slotted: AtomicU64,
    walks_unslotted: AtomicU64,
    /// Of those bound to our table, the ones bound while some slot's row
    /// was left out of it for holding no whole build (the veto, or a card
    /// build before its verdict: [`TopSlots::rows_left_out`]): walks into
    /// such a top level run unassisted instead of tracing to the veto.
    walks_left_out: AtomicU64,
}

static TOPPED: Topped = Topped {
    built: AtomicU64::new(0),
    whole: AtomicU64::new(0),
    instances: AtomicU64::new(0),
    vetoed: [const { AtomicU64::new(0) }; Refused::ALL.len()],
    missing: AtomicU64::new(0),
    missing_instances: AtomicU64::new(0),
    missing_by: [const { AtomicU64::new(0) }; MISSING_CAUSES],
    card: AtomicU64::new(0),
    card_instances: AtomicU64::new(0),
    card_unrun: AtomicU64::new(0),
    card_unread: AtomicU64::new(0),
    unslotted: AtomicU64::new(0),
    unrecorded: AtomicU64::new(0),
    walks_slotted: AtomicU64::new(0),
    walks_unslotted: AtomicU64::new(0),
    walks_left_out: AtomicU64::new(0),
};

/// One dispatch of a program whose walks ask the hardware, as it was
/// bound: to our slot table and the slots' views (`slotted`), or to the
/// table of no slots, with which none of its walks traces; and whether our
/// table had a slot's row left out then, for its veto or a pending
/// verdict (`left_out`).
fn walk_bound(slotted: bool, left_out: bool) {
    let sum = if slotted { &TOPPED.walks_slotted } else { &TOPPED.walks_unslotted };
    sum.fetch_add(1, Relaxed);
    // (Counted apart: the dispatches whose walks into a vetoed top level
    // skip the trace that could only have ended on the veto's box.)
    if left_out {
        TOPPED.walks_left_out.fetch_add(1, Relaxed);
    }
}

/// One call's counts of top levels, added to [`TOPPED`] once its builds
/// were recorded or not.
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct TopTally {
    pub(crate) whole: u64,
    pub(crate) instances: u64,
    pub(crate) vetoed: [u64; Refused::ALL.len()],
    pub(crate) missing: u64,
    pub(crate) missing_instances: u64,
    pub(crate) missing_by: [u64; MISSING_CAUSES],
    pub(crate) card: u64,
    pub(crate) card_instances: u64,
    pub(crate) unslotted: u64,
}

impl TopTally {
    /// A top level of ours made as `as_`, to be recorded.
    pub(crate) fn made(&mut self, as_: TopAs) {
        match as_ {
            TopAs::Whole(count) => {
                self.whole += 1;
                self.instances += u64::from(count);
            }
            TopAs::Card(count) => {
                self.card += 1;
                self.card_instances += u64::from(count);
            }
            TopAs::Veto(why) => self.vetoed[why.index()] += 1,
            TopAs::Missing(by) => {
                self.missing += 1;
                // (Every instance missing has one cause: they add up.)
                for (sum, &n) in self.missing_by.iter_mut().zip(&by) {
                    *sum += u64::from(n);
                    self.missing_instances += u64::from(n);
                }
            }
        }
    }

    /// How many were made to be recorded.
    fn jobs(&self) -> u64 {
        self.whole + self.card + self.missing + self.vetoed.iter().sum::<u64>()
    }

    /// Added to [`TOPPED`]: as built when `recorded`, else only as not
    /// recorded (those that found no slot counted either way).
    pub(crate) fn add(&self, recorded: bool) {
        let t = &TOPPED;
        if self.unslotted != 0 {
            t.unslotted.fetch_add(self.unslotted, Relaxed);
        }
        let jobs = self.jobs();
        if jobs == 0 {
            return;
        }
        if !recorded {
            t.unrecorded.fetch_add(jobs, Relaxed);
            return;
        }
        t.built.fetch_add(jobs, Relaxed);
        let sums = [
            (&t.whole, self.whole),
            (&t.instances, self.instances),
            (&t.missing, self.missing),
            (&t.missing_instances, self.missing_instances),
            (&t.card, self.card),
            (&t.card_instances, self.card_instances),
        ];
        for (sum, n) in sums {
            if n != 0 {
                sum.fetch_add(n, Relaxed);
            }
        }
        for (sum, &n) in t.vetoed.iter().zip(&self.vetoed).chain(t.missing_by.iter().zip(&self.missing_by)) {
            if n != 0 {
                sum.fetch_add(n, Relaxed);
            }
        }
    }
}

/// What the card's pass said of a top level built on the card from `count`
/// records, counted as the CPU's path counts its own: whole with its
/// instances, missing with its causes, the veto by reason; a pass that wrote
/// nothing or whose records had no copy are counted by themselves (the
/// latter also as a veto for no copy), and a list that was not recorded is
/// counted nowhere (its build was counted as not recorded when it was made).
pub(crate) fn card_verdict(v: records::Verdict, count: u32) {
    let t = &TOPPED;
    let add = |sum: &AtomicU64, n: u64| {
        if n != 0 {
            sum.fetch_add(n, Relaxed);
        }
    };
    match v {
        records::Verdict::Unrecorded => {}
        records::Verdict::NotRun => add(&t.card_unrun, 1),
        records::Verdict::Unread => {
            add(&t.vetoed[Refused::NoCopy.index()], 1);
            add(&t.card_unread, 1);
        }
        records::Verdict::As(TopAs::Whole(_) | TopAs::Card(_)) => {
            add(&t.whole, 1);
            add(&t.instances, u64::from(count));
        }
        records::Verdict::As(TopAs::Veto(why)) => add(&t.vetoed[why.index()], 1),
        records::Verdict::As(TopAs::Missing(by)) => {
            add(&t.missing, 1);
            for (sum, &n) in t.missing_by.iter().zip(&by) {
                add(sum, u64::from(n));
                add(&t.missing_instances, u64::from(n));
            }
        }
    }
}

/// The top levels' part of the hardware's clause, over the `frames` since
/// the last one, and the counts back to zero: built a frame (whole, with
/// their instances, and the veto alone by reason, the bottom levels missing
/// with their instances by cause, each an average over those top levels),
/// the slots `tied` now,
/// and those not built (no slot free, not recorded); then the dispatches
/// of walks asking the hardware, bound to the slots or to none.
fn topped_said(frames: f64, tied: usize) -> String {
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let t = &TOPPED;
    let frames = frames.max(1.0);
    let per = |n: u64| n as f64 / frames;
    let whole = take(&t.whole);
    let instances = take(&t.instances);
    let missing = take(&t.missing);
    let missing_instances = take(&t.missing_instances);
    let by: [u64; MISSING_CAUSES] = std::array::from_fn(|i| take(&t.missing_by[i]));
    let (card, card_instances, card_unrun, card_unread) = (take(&t.card), take(&t.card_instances), take(&t.card_unrun), take(&t.card_unread));
    // The veto's reasons, the bottom levels missing first, with why ours
    // were not there (an average a top level, as the instances are).
    let mut vetoed = Vec::new();
    let mut vetoes = missing;
    if missing != 0 {
        let each = |n: u64| n as f64 / missing as f64;
        let refused = |why: Refused| by[Missing::Refused(why).index()];
        let reasons: Vec<String> =
            Refused::ALL.into_iter().filter(|&why| refused(why) != 0).map(|why| format!("{} {:.0}", why.name(), each(refused(why)))).collect();
        let reasons = if reasons.is_empty() { String::new() } else { format!(" ({})", reasons.join(", ")) };
        let not_yet = by[Missing::NotYet { retried: false }.index()] + by[Missing::NotYet { retried: true }.index()];
        vetoed.push(format!(
            "bottom levels missing {:.1} ({:.0} instances each: not yet named {:.0} (retried {:.0}), inside another {:.0}, refused {:.0}{reasons}, never built {:.0})",
            per(missing),
            each(missing_instances),
            each(not_yet),
            each(by[Missing::NotYet { retried: true }.index()]),
            each(by[Missing::Inside.index()]),
            each(Refused::ALL.into_iter().map(refused).sum()),
            each(by[Missing::Never.index()]),
        ));
    }
    for why in Refused::ALL {
        let n = take(&t.vetoed[why.index()]);
        vetoes += n;
        if n != 0 {
            vetoed.push(format!("{} {:.1}", why.name(), per(n)));
        }
    }
    let vetoed = if vetoed.is_empty() { "none".to_string() } else { vetoed.join(", ") };
    // The top levels built on the card: their verdicts are counted above
    // as they come in, up to HOLD frames after the build. Not run and no
    // copy at the build are said as counts since the last line too: a rate
    // of 0.0 a frame can hide a few events over ten seconds.
    let on_the_card = format!(
        "on the card {:.1} a frame ({:.0} instances each; verdicts up to {HOLD} frames late; not run {:.1} ({card_unrun} since the last line), \
         no copy at the build {:.1} ({card_unread} since the last line))",
        per(card),
        card_instances as f64 / card.max(1) as f64,
        per(card_unrun),
        per(card_unread),
    );
    format!(
        "top built {:.1} a frame, whole {:.1} ({:.0} instances each), vetoed {:.1} ({vetoed}); {on_the_card}; slots tied {tied} of {TOP_SLOTS}, none free {:.1} a frame, not recorded {}; walk dispatches bound to the slots {:.1}, to none {:.1} a frame (with a slot's row left out for its veto or a pending verdict {:.1})",
        per(take(&t.built)),
        per(whole),
        instances as f64 / whole.max(1) as f64,
        per(vetoes),
        per(take(&t.unslotted)),
        take(&t.unrecorded),
        per(take(&t.walks_slotted)),
        per(take(&t.walks_unslotted)),
        per(take(&t.walks_left_out)),
    )
}

// ---------------------------------------------------------------------------
// Check mode's counts
// ---------------------------------------------------------------------------

/// Counts a program keeps in check mode (`victory_shader::emit::rt_count`).
const COUNTS: usize = victory_shader::emit::RT_COUNTS as usize;

/// Programs whose check counts are kept apart (`VICTORY_RT_HW=check`): the
/// title walks in some 64; any past these share place 0 with key 0.
pub(crate) const CHECK_PROGRAMS: usize = 256;

/// Bytes of the check counts on the card: every place's 64-bit counts.
pub(crate) const CHECK_BYTES: u64 = CHECK_PROGRAMS as u64 * victory_shader::emit::RT_PROGRAM_BYTES as u64;

/// What one program's walks counted in check mode since the last look
/// (`rt_check_taken`), for the builder's stats line: how the traces of
/// the slots went, and the title's own hits against the bound its walks
/// would have been given. `before_bound` must be 0: a hit of the title's
/// nearer than where the bound would have its boxes tested from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RtCheck {
    /// The program's key (the walking dispatches' stamp key without
    /// `CALL_STAMP_ASSISTED`), 0 for the programs past [`CHECK_PROGRAMS`].
    pub key: u64,
    /// Traces of a top-level slot, and of those the misses and the vetoed.
    pub traced: u64,
    pub missed: u64,
    pub vetoed: u64,
    /// Walks that found no slot holding their nodes (run as the console's).
    pub unassisted: u64,
    /// The title's triangle hits in those walks, those nearer than the
    /// bound, and those in a walk whose trace missed.
    pub candidates: u64,
    pub before_bound: u64,
    pub on_miss: u64,
    /// Traces of another slot within one walk (the resets missed a start).
    pub slot_changes: u64,
    /// Check guided (`VICTORY_RT_HW=check-guided`), the guided lane walks
    /// (`victory_shader::emit` `rt_count` from `GUIDED` on, each said there):
    /// first traces that guided a walk, those whose hit the title's top
    /// level did not agree with, and walks guided with no leaf to hand over.
    pub guided: u64,
    pub instance_bad: u64,
    pub leaf_refused: u64,
    /// The steps the guided walks took: the bottom level's root reached, the
    /// leaf handed over there, done at the root, and the instance or the
    /// triangle given up.
    pub entered: u64,
    pub leaf_given: u64,
    pub revisit_done: u64,
    pub declined_instance: u64,
    pub declined_triangle: u64,
    /// After done: a nearer commit (must be 0), and the title's hits short of
    /// the extent (what an ended walk skips).
    pub late_commit: u64,
    pub late_candidate: u64,
    /// The title's tests of the triangle the card hit, in the leaf handed
    /// over, and of those the distance, barycentrics and face off the card's.
    pub leaf_tested: u64,
    pub t_off: u64,
    pub uv_off: u64,
    pub facing_off: u64,
    /// Node tests of the guided walks' guided part, and walks past
    /// `bvh::LONG_WALK` of them.
    pub visits: u64,
    pub long: u64,
    /// Native modes (`victory_shader::emit` `rt_count` from `NATIVE` on, each
    /// said there): walks the card drove, commits passed on, lanes that left
    /// the driven walk, instances the recognised mask would have hidden, box
    /// and triangle tests past a driven walk's first, walks whose seal said
    /// not whole, and title hits short of the driven walk's extent.
    pub native: u64,
    pub commits: u64,
    pub nat_own: u64,
    pub mask_wrong: u64,
    pub rounds: u64,
    pub not_whole: u64,
    pub native_lost: u64,
    /// The lanes left to the title's own walk, by cause (`rt_count` `OWN_STRAY`
    /// on, check native; each lane walk in one of them, so they add up to
    /// `nat_own`): sent astray, at a later step, and at the first step a
    /// procedural candidate, a page with no copy, not at the root, no table,
    /// outside the table, no entry, not an element, another leaf. At the first
    /// step with every page there and the instance node not holding the index:
    /// its dword 28 holds it in the low 16 bits only (`own_named_low`), another
    /// instance's number (`own_named_other`), or neither (`own_named_none`);
    /// `own_unmapped` is then a page with no copy or an instance past a 32-bit
    /// pointer. `place_moved` (`VICTORY_RT_HW_PLACES`, not one of the causes):
    /// resolved lanes whose instance node is not at the place of their index.
    pub own_stray: u64,
    pub own_later: u64,
    pub own_procedural: u64,
    pub own_unmapped: u64,
    pub own_named_low: u64,
    pub own_named_other: u64,
    pub own_named_none: u64,
    pub own_root: u64,
    pub own_no_table: u64,
    pub own_entry_out: u64,
    pub own_no_entry: u64,
    pub own_not_element: u64,
    pub own_other_leaf: u64,
    /// Of `native_lost`, those in walks whose card found no candidate.
    pub lost_on_miss: u64,
    pub place_moved: u64,
}

impl RtCheck {
    /// A program's counts as the card keeps them (`rt_count`'s order).
    fn of(key: u64, counts: &[u64; COUNTS]) -> RtCheck {
        use victory_shader::emit::rt_count::*;
        let at = |n: u32| counts[n as usize];
        RtCheck {
            key,
            traced: at(TRACED),
            missed: at(MISSED),
            vetoed: at(VETOED),
            unassisted: at(UNASSISTED),
            candidates: at(CANDIDATES),
            before_bound: at(BEFORE_BOUND),
            on_miss: at(ON_MISS),
            slot_changes: at(SLOT_CHANGES),
            guided: at(GUIDED),
            instance_bad: at(INSTANCE_BAD),
            leaf_refused: at(LEAF_REFUSED),
            entered: at(ENTERED),
            leaf_given: at(LEAF_GIVEN),
            revisit_done: at(REVISIT_DONE),
            declined_instance: at(DECLINED_INSTANCE),
            declined_triangle: at(DECLINED_TRIANGLE),
            late_commit: at(LATE_COMMIT),
            late_candidate: at(LATE_CANDIDATE),
            leaf_tested: at(LEAF_TESTED),
            t_off: at(T_OFF),
            uv_off: at(UV_OFF),
            facing_off: at(FACING_OFF),
            visits: at(VISITS),
            long: at(LONG),
            native: at(NATIVE),
            commits: at(COMMITS),
            nat_own: at(NAT_OWN),
            mask_wrong: at(MASK_WRONG),
            rounds: at(ROUNDS),
            not_whole: at(NOT_WHOLE),
            native_lost: at(NATIVE_LOST),
            own_stray: at(OWN_STRAY),
            own_later: at(OWN_LATER),
            own_procedural: at(OWN_PROCEDURAL),
            own_unmapped: at(OWN_UNMAPPED),
            own_named_low: at(OWN_NAMED_LOW),
            own_named_other: at(OWN_NAMED_OTHER),
            own_named_none: at(OWN_NAMED_NONE),
            own_root: at(OWN_ROOT),
            own_no_table: at(OWN_NO_TABLE),
            own_entry_out: at(OWN_ENTRY_OUT),
            own_no_entry: at(OWN_NO_ENTRY),
            own_not_element: at(OWN_NOT_ELEMENT),
            own_other_leaf: at(OWN_OTHER_LEAF),
            lost_on_miss: at(LOST_ON_MISS),
            place_moved: at(PLACE_MOVED),
        }
    }
}

/// The programs' places among the check counts, by key, handed out in the
/// order they are first bound and kept for the run (the counts are added
/// to for the run, never moved). Place 0 is key 0's: a key past the most
/// kept is counted there.
#[derive(Debug)]
struct CheckPlaces {
    keys: Vec<u64>,
    by_key: std::collections::HashMap<u64, u32>,
}

impl Default for CheckPlaces {
    fn default() -> Self {
        CheckPlaces { keys: vec![0], by_key: std::collections::HashMap::new() }
    }
}

impl CheckPlaces {
    /// The place of `key`'s counts: its own, given on its first ask while
    /// there is one free, else 0.
    fn place(&mut self, key: u64) -> u32 {
        if key == 0 {
            return 0;
        }
        if let Some(&at) = self.by_key.get(&key) {
            return at;
        }
        if self.keys.len() >= CHECK_PROGRAMS {
            return 0;
        }
        let at = self.keys.len() as u32;
        self.keys.push(key);
        self.by_key.insert(key, at);
        at
    }
}

/// A 64-bit count from its high dword, its low dword and its high dword
/// again, read in that order while the card may be adding to it: None when
/// the high dword changed between (read it again).
fn joined(high: u32, low: u32, again: u32) -> Option<u64> {
    (high == again).then_some(u64::from(high) << 32 | u64::from(low))
}

/// What a count rose by since `last`, which then becomes `now`. A count
/// that reads lower has had its low dword's add go past 2^32 and its carry
/// not yet added: nothing now, and it is read again next time.
fn risen(now: u64, last: &mut u64) -> u64 {
    if now < *last {
        return 0;
    }
    let by = now - *last;
    *last = now;
    by
}

/// The places handed out, and by place the counts as last read.
#[derive(Debug)]
struct Check {
    places: CheckPlaces,
    last: Vec<[u64; COUNTS]>,
}

static CHECK: LazyLock<Mutex<Check>> =
    LazyLock::new(|| Mutex::new(Check { places: CheckPlaces::default(), last: vec![[0; COUNTS]; CHECK_PROGRAMS] }));

/// Ours by title address, the statics waiting for room, the top levels'
/// slots, and the slot table as it was last written for the walks.
#[derive(Default, Debug)]
pub(crate) struct Mirror {
    pub(crate) map: StructureMap,
    pub(crate) retry: StaticRetry,
    pub(crate) slots: TopSlots,
    pub(crate) table: [[u32; 4]; TOP_SLOTS],
    /// The ids and generations of the seal (native modes alone: nothing is
    /// taken in the others).
    pub(crate) seals: seal::Ids,
    /// Seal items that no list carries yet (a bottom level let go: its word
    /// goes to generation 0 and the slots that named it are taken back),
    /// recorded by the next builder call's seal pass or the next copy's
    /// ([`card::structures_hw`], [`card::seal_hw`]), ahead of that call's own
    /// items so a call that gives the id out again seals it last.
    pub(crate) sealing: Vec<seal::Item>,
}

impl Mirror {
    /// The id and generation a bottom level just built in `frame` is sealed
    /// with: the replaced entry's id (`carried`, its id and generation) with
    /// the same generation for an update in place and the id's next for any
    /// other build; else a new id and its first generation. (0, 0) when all
    /// 65,535 ids are out: such a bottom level is never sealed and its
    /// records read as not ours.
    pub(crate) fn seal_built(&mut self, carried: Option<(u16, u16)>, update: bool, frame: u64) -> (u16, u16) {
        match carried {
            Some((id, generation)) if id != 0 && update && generation != 0 => (id, generation),
            Some((id, _)) if id != 0 => (id, self.seals.next(id)),
            _ => match self.seals.take(frame) {
                Some(id) => (id, self.seals.next(id)),
                None => (0, 0),
            },
        }
    }

    /// The id of a bottom level of ours that is let go as of `frame`: a
    /// seal item that sets its word to generation 0 (and takes back every
    /// slot that named it) is queued, and the id is free again [`HOLD`]
    /// frames on. No id: nothing.
    pub(crate) fn seal_gone(&mut self, id: u16, frame: u64) {
        if id == 0 {
            return;
        }
        self.sealing.push(seal::Item::Bottom { id, generation: 0, cell: seal::NO_CELL });
        self.seals.let_go(id, frame);
    }

    /// [`Mirror::seal_gone`] for each entry of `gone` that has an id, in the
    /// native modes (`sealing`) alone: one that has none queues nothing.
    pub(crate) fn gone_items(&mut self, gone: &[Entry], sealing: bool, frame: u64) {
        if !sealing {
            return;
        }
        for entry in gone.iter().filter(|e| e.seal != 0) {
            self.seal_gone(entry.seal, frame);
        }
    }
}

/// The id and generation the replaced entry `held` carries into its
/// replacement, taken out of it so that whatever lets go of it lets go of no
/// id; None outside the native modes (`sealing` false) or when it has none.
pub(crate) fn carried_seal(held: &mut Option<Entry>, sealing: bool) -> Option<(u16, u16)> {
    held.as_mut().filter(|_| sealing).and_then(|e| (e.seal != 0).then(|| (std::mem::take(&mut e.seal), e.generation)))
}

/// The bottom item that seals a bottom level built with `id` and
/// `generation`: its decode cell's byte (a dword each in the decode cells)
/// or [`seal::NO_CELL`]. None for no id: never sealed.
pub(crate) fn bottom_item(id: u16, generation: u16, cell: Option<decode::Cell>) -> Option<seal::Item> {
    (id != 0).then(|| seal::Item::Bottom { id, generation, cell: cell.map_or(seal::NO_CELL, |c| c.index.saturating_mul(4)) })
}

/// The copy item of a bottom level of ours moved (a compaction put it where
/// it stands): its own word onto itself, which the pass writes only if it is
/// sealed now. None for one with no id or no generation: never sealed.
pub(crate) fn moved_item(entry: &Entry) -> Option<seal::Item> {
    (entry.seal != 0 && entry.generation != 0).then(|| seal::Item::Copy { id: entry.seal, generation: entry.generation, from: entry.seal, from_generation: entry.generation })
}

static MIRROR: LazyLock<Mutex<Mirror>> = LazyLock::new(Default::default);

/// [`TopSlots::assisting`] as of the slot table last published: a walk
/// bound to the table can be bounded by the card (the stats line's
/// `hardware` for its program, `walk_binding`'s `slotted`). Read at every
/// walking dispatch, so kept apart from the mirror's lock.
pub(crate) static ASSISTING: AtomicBool = AtomicBool::new(false);

/// Whether, as of the slot table last published, some slot traced but
/// holding no whole build had its row left out of the table
/// ([`TopSlots::rows_left_out`]). Only the stats line reads it, through
/// [`walk_bound`].
pub(crate) static ROWS_LEFT_OUT: AtomicBool = AtomicBool::new(false);

/// Whether the native modes are on for the run (`VICTORY_RT_HW=native`,
/// `native-card` or `check-native`, on a card of tier 1.1): false until the
/// host's device is made, so asked each time.
pub fn native_on() -> bool {
    on() && native(mode())
}

/// The seal's part of the builder's stats line over `frames`
/// ([`seal::said`]), and its counts back to zero; empty outside the native
/// modes, where the seal is never written.
pub fn seal_said(frames: f64) -> String {
    if native(mode()) { seal::said(frames) } else { String::new() }
}

/// The mirror's state, locked (held for map work only, never across a call
/// of the driver's).
pub(crate) fn mirror() -> MutexGuard<'static, Mirror> {
    MIRROR.lock().unwrap_or_else(|e| e.into_inner())
}

/// The mirror if nothing holds it: for the report of a lost device, which must not wait
/// for a thread that may never come back.
pub(crate) fn mirror_if_free() -> Option<MutexGuard<'static, Mirror>> {
    match MIRROR.try_lock() {
        Ok(m) => Some(m),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

// ---------------------------------------------------------------------------
// Direct3D's descriptions
// ---------------------------------------------------------------------------

/// Where on the card a geometry's ranges ([`Plan`]) are: card addresses of
/// the host copies at the title's bytes (0 for a range the plan has none of).
#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct Placed {
    pub indices: u64,
    pub vertices: u64,
    pub transform: u64,
}

/// DXR's description of a planned geometry at the card addresses `at`, or
/// [`Refused::Align`] when a host copy is not placed so that they are
/// aligned as DXR wants them (the title's own were: [`geometry_plan`]).
#[cfg(windows)]
pub(crate) fn geometry_fill(plan: &Plan, at: Placed) -> Result<windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_GEOMETRY_DESC, Refused> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    if !aligned(plan, at.indices, at.vertices, at.transform) {
        return Err(Refused::Align);
    }
    // (Formats and flags are small numbers Direct3D holds as i32.)
    let triangles = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
        Transform3x4: if plan.transform.is_some() { at.transform } else { 0 },
        IndexFormat: DXGI_FORMAT(plan.index_format as i32),
        VertexFormat: DXGI_FORMAT(plan.vertex_format as i32),
        IndexCount: plan.index_count,
        VertexCount: plan.vertex_count,
        IndexBuffer: if plan.indices.is_some() { at.indices } else { 0 },
        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: at.vertices, StrideInBytes: plan.vertex_stride },
    };
    Ok(D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(plan.flags as i32),
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 { Triangles: triangles },
    })
}

/// The veto bottom level's one box ([`VETO_BOX`]) as Direct3D's.
#[cfg(windows)]
pub(crate) fn veto_box() -> windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_AABB {
    let [min_x, min_y, min_z, max_x, max_y, max_z] = VETO_BOX;
    windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_AABB { MinX: min_x, MinY: min_y, MinZ: min_z, MaxX: max_x, MaxY: max_y, MaxZ: max_z }
}

// ---------------------------------------------------------------------------
// The device side, what it decides without the device
// ---------------------------------------------------------------------------

/// Pools made as soon as the device is ([`POOL_BYTES`] each), so they are
/// there before the world loads and the title unpacks its statics.
const POOLS_FIRST: usize = 16;
/// Another pool is asked for once less than this is free in all of them
/// (a world's first frames build in bursts of hundreds of structures).
const POOL_LOW: u64 = 4 * POOL_BYTES;
/// Pool memory made at most, dedicated pools with it.
const POOLS_MOST: u64 = 8 << 30;
/// Bytes of one region of the scratch ring to begin with; a region that
/// runs out is made again twice as large, up to [`SCRATCH_MOST`].
const SCRATCH_FIRST: u64 = 64 << 20;
const SCRATCH_MOST: u64 = 1 << 30;
/// Bytes of one region of the decode ring (what the decode pass writes for
/// a frame's builds: run F's rates would be some 5 MB a frame) to begin
/// with; a region that runs out is made again twice as large, up to
/// [`DECODE_MOST`].
const DECODE_FIRST: u64 = 16 << 20;
const DECODE_MOST: u64 = 256 << 20;
/// What the decode pass's output is aligned to in its ring (DXR wants an
/// index or a component's bytes; a dword store wants 4).
pub(crate) const DECODE_ALIGN: u64 = 16;
/// Bytes of one region of the instance ring: 65,536 records, two whole top
/// levels of [`TOP_CAPACITY`] (run F: 4,768 instances a frame).
const INSTANCES_BYTES: u64 = 4 << 20;
/// What DXR wants instance records aligned to
/// (`D3D12_RAYTRACING_INSTANCE_DESCS_BYTE_ALIGNMENT`).
pub(crate) const INSTANCE_ALIGN: u64 = 16;
/// Regions of each ring: one a frame, used again [`HOLD`] frames later.
const RING: usize = HOLD as usize;

/// Whether the device takes inline ray tracing (DXR tier 1.1, and the
/// interface that builds), noted once from the device being made
/// (`note_device`). Unset before that, and on a PC without Direct3D.
static TIER: OnceLock<bool> = OnceLock::new();

/// Whether the hardware's structures are on for the run: `VICTORY_RT_HW`
/// ([`mode`]) and a device with tier 1.1. False until the device is made,
/// so it is asked each time and never kept by a caller. (Whether the memory
/// is ready, and nothing failed since, is `working`'s question.)
pub fn on() -> bool {
    TIER.get() == Some(&true) && mode() != Mode::Off
}

/// Direct3D's ray tracing tier as it is said: "none" for 0, "1.1" for 11.
fn tier_name(raw: i32) -> String {
    if raw <= 0 { "none".to_string() } else { format!("{}.{}", raw / 10, raw % 10) }
}

/// One region of a ring, handed out in order within a frame: its first take
/// in a frame other than its last starts it again from the front. A region
/// is the ring's for frame `n % RING`, so what it handed out is reused
/// [`HOLD`] frames later at the soonest.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Bump {
    frame: u64,
    used: u64,
    bytes: u64,
}

impl Bump {
    /// The offset of `want` bytes (at least one), `align`ed, taken in
    /// `frame`; None when the region does not hold them.
    fn take(&mut self, frame: u64, want: u64, align: u64) -> Option<u64> {
        if frame != self.frame {
            self.frame = frame;
            self.used = 0;
        }
        let at = self.used.checked_next_multiple_of(align.max(1))?;
        let end = at.checked_add(want.max(1))?;
        if end > self.bytes {
            return None;
        }
        self.used = end;
        Some(at)
    }
}

/// The bytes a scratch region of `now` bytes that could not give `want` is
/// made again with: twice as large, or as large as `want` if that is more.
/// None past [`SCRATCH_MOST`]: a build that wants more is refused.
fn grown(now: u64, want: u64) -> Option<u64> {
    grown_within(now, want, SCRATCH_FIRST, SCRATCH_MOST)
}

/// [`grown`] for a ring whose regions begin at `first` bytes and are made no
/// larger than `most` (the decode ring's, [`DECODE_FIRST`] and
/// [`DECODE_MOST`]).
fn grown_within(now: u64, want: u64, first: u64, most: u64) -> Option<u64> {
    let want = want.max(1).checked_next_multiple_of(STRUCTURE_ALIGN)?;
    let bytes = now.saturating_mul(2).max(want).max(first);
    (bytes <= most).then_some(bytes)
}

/// What pool to ask the worker for, if any: after an allocation that found
/// room (`short` None), another pool once less than [`POOL_LOW`] is free;
/// after one that did not, the pool it was short of. Never while one is
/// asked for (`asked`), and never past [`POOLS_MOST`] made in all.
fn pool_ask(free: u64, made: u64, asked: bool, short: Option<Short>) -> Option<u64> {
    if asked {
        return None;
    }
    let bytes = match short {
        None if free < POOL_LOW => POOL_BYTES,
        None => return None,
        Some(Short::Pool) => POOL_BYTES,
        Some(Short::Dedicated(bytes)) => bytes,
    };
    (made.checked_add(bytes)? <= POOLS_MOST).then_some(bytes)
}

// ---------------------------------------------------------------------------
// The device side
// ---------------------------------------------------------------------------

#[cfg(windows)]
pub(crate) use card::*;
/// Check mode's counts by program, for the builder's stats line.
#[cfg(windows)]
pub use card::rt_check_taken;

/// Our structures' memory on the card, the rings builds take scratch and
/// instance records from, the veto, and the recording of builds into the
/// title's lists.
///
/// Where the bytes are: geometry is read in place from the host copies of
/// title memory, on the card where the copy is (`crate::shadow`); nothing is
/// staged for a build. What a build writes, our structure and its scratch,
/// is made on the card and stays there. Only the 64-byte instance records
/// move, once: from where the title wrote them (the list's upload block)
/// into the instance ring, an upload heap mapped once, some 300 KB a frame
/// at run F's 4,768 instances ([`patch_instances`] writes the ring and never
/// reads it, since it is write-combined). The veto's one record and box, 88
/// bytes, are written once; the slot table, 16 bytes a slot, is written
/// where a row changes, a few times a run. A top level that cannot be
/// mirrored whole is the veto cloned on the card into its slot, nothing
/// moved by the CPU.
///
/// Threads: `note_device` runs while the host is made (inside its
/// `OnceLock`, so nothing here may ask for the host); the memory is made on
/// a worker of its own, which the title's threads only ask, never wait for;
/// the rest is called on the title's recording threads, and the recording
/// closure runs where the list's calls are translated.
#[cfg(windows)]
mod card {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering::{Acquire, Relaxed, Release, SeqCst}, fence};
    use std::sync::{Arc, Mutex, OnceLock, mpsc};

    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::core::Interface;

    use super::{
        Alloc, Bump, DECODE_ALIGN, DECODE_FIRST, DECODE_MOST, Geometry, HOLD, INSTANCE_ALIGN, INSTANCE_BYTES, INSTANCES_BYTES, InstanceRecord,
        PERFORM_UPDATE, POOL_BYTES, POOLS_FIRST, POOLS_MOST, PREFER_FAST_TRACE, Placed, RING, Refused, SCRATCH_FIRST, STRUCTURE_ALIGN,
        Suballocator, TIER, TOP_CAPACITY, TOP_FLAGS, TOP_SLOTS, geometry_fill, grown, grown_within, on, pool_ask, tier_name, veto_box,
        walk_bound, walks_asked,
    };
    use super::decode::{self, ITEM_WORDS, Part};
    use super::Sizes;
    use super::{CHECK, CHECK_BYTES, CHECK_PROGRAMS, COUNTS, Check, RtCheck, TopAs, card_verdict, joined, risen};
    use super::records::{self, CELL_WORDS, RECORD_PAGES_MOST, UNREAD_WORD};
    use super::seal;
    use crate::host::HostList;
    use crate::host::call_stamps::{CALL_STAMP_HW_BOTTOM, CALL_STAMP_HW_TOP, stamp_done, stamp_here_keyed};
    use crate::shadow::Shadow;

    /// Where in the veto's upload memory its box is (its instance record is
    /// at 0, 16-aligned; a box wants 8).
    const VETO_BOX_AT: usize = INSTANCE_BYTES;

    /// What the worker is asked to make.
    enum Ask {
        /// A pool of these bytes.
        Pool(u64),
        /// Scratch region `at` again, of these bytes.
        Scratch { at: usize, bytes: u64 },
        /// Decode region `at` again, of these bytes.
        Decoded { at: usize, bytes: u64 },
    }

    /// The pools and what of them is handed out.
    #[derive(Default)]
    struct Memory {
        alloc: Suballocator,
        /// The pools' buffers, by the number the suballocator gave each.
        pools: Vec<ID3D12Resource>,
        /// Bytes of all pools made.
        made: u64,
        /// A pool is asked for and not made yet, or one could not be made
        /// (then none is asked for again).
        asked: bool,
        /// A pool could not be made: no more will be.
        failed: bool,
    }

    /// One region of a ring: its buffer, the card address and the mapping
    /// (0 for card memory) of its start, and what of it is handed out.
    #[derive(Default)]
    struct Region {
        buffer: Option<ID3D12Resource>,
        va: u64,
        data: usize,
        bump: Bump,
        /// It is asked to be made larger (scratch and decode only).
        asked: bool,
    }

    /// The veto: one box over everything as a bottom level, and a top level
    /// of that alone (what a walk is bound to when the title's top level
    /// could not be mirrored), in pool memory for the run.
    struct Veto {
        bottom: Alloc,
        top: Alloc,
    }

    /// The top levels' slots ([`super::TopSlots`]): one buffer of
    /// [`TOP_SLOTS`] structures `stride` bytes apart, each as large as a top
    /// level of [`TOP_CAPACITY`] instances, made for the run so a slot never
    /// moves (a list that runs before or after the build into it names the
    /// same memory); and the slot table the walks read, an upload buffer of
    /// a row a slot, mapped once and written only where a row changes.
    struct Tops {
        buffer: ID3D12Resource,
        va: u64,
        stride: u64,
        // (The table's buffer, held for the run: the walks are bound to its
        // card address at their dispatches, `walk_binding`.)
        #[allow(dead_code)]
        table: ID3D12Resource,
        table_va: u64,
        /// The table's mapping, written, never read (write-combined).
        table_data: usize,
    }

    /// Everything of the device side, made once with the device.
    struct Hw {
        device: ID3D12Device5,
        asks: mpsc::Sender<Ask>,
        memory: Mutex<Memory>,
        scratch: [Mutex<Region>; RING],
        instances: [Mutex<Region>; RING],
        /// The card's own ring of records: where the pass over a top level's
        /// records on the card writes them, one region a frame as the
        /// instance ring has, in card memory (never mapped: `data` is 0).
        cards: [Mutex<Region>; RING],
        /// The pass over those records, made with the rings; unset when it
        /// could not be (the card path is off then, [`card_path`]).
        patch: OnceLock<(ID3D12RootSignature, ID3D12PipelineState)>,
        /// The native modes' variant of that pass (the seal bound, no veto
        /// box written), made where the leaves' tables are; unset outside the
        /// native modes and when it could not be made.
        patch_native: OnceLock<(ID3D12RootSignature, ID3D12PipelineState)>,
        /// The seal's pass ([`seal`]), made with the native variant; unset
        /// outside the native modes and when it could not be made.
        seal: OnceLock<(ID3D12RootSignature, ID3D12PipelineState)>,
        /// The decode ring: what the decode pass writes for the builds of a
        /// frame (indices and positions DXR reads in the same list), one
        /// region a frame, in card memory (never mapped: `data` is 0), in
        /// the common state between lists.
        decoded: [Mutex<Region>; RING],
        /// The decode pass, made with its ring; unset when either could not
        /// be (then every geometry that needs decoding, every indexed or
        /// quantized one, is refused for room: [`decode_space`]).
        decode: OnceLock<(ID3D12RootSignature, ID3D12PipelineState)>,
        veto: OnceLock<Veto>,
        tops: OnceLock<Tops>,
        /// The pools, the rings and the veto are made: builds may be asked.
        ready: AtomicBool,
        /// Turned off for the run by a failure ([`turn_off`]).
        off: AtomicBool,
    }

    static HW: OnceLock<Hw> = OnceLock::new();

    /// The table of no slots: [`TOP_SLOTS`] rows of zeros in an upload
    /// buffer of ours, its card address, made once with the device. What a
    /// walk asking the hardware is bound to while ours cannot be had (the
    /// memory not made yet, turned off, or no run of the slots' views free
    /// in the dispatch's heap): no row is traced, so it walks as the
    /// console does. Without it no program is translated to ask.
    struct NoSlots {
        // (Held for the run: walks are bound to its card address.)
        _table: ID3D12Resource,
        va: u64,
    }

    static NO_SLOTS: OnceLock<NoSlots> = OnceLock::new();

    /// Notes whether `device` takes inline ray tracing (tier 1.1, and
    /// `ID3D12Device5` to build with) and says so once; with
    /// `VICTORY_RT_HW` on and the tier there, starts the worker that makes
    /// the structures' memory. Called once while the host is made, with its
    /// device: it must not ask for the host, whose `OnceLock` is being
    /// filled on this very thread.
    pub(crate) fn note_device(device: &ID3D12Device) {
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        // SAFETY: writes `o5`, of the size given.
        let asked = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, (&raw mut o5).cast(), size_of_val(&o5) as u32) }.is_ok();
        let tier = if asked { o5.RaytracingTier.0 } else { 0 };
        let device5 = device.cast::<ID3D12Device5>().ok();
        let inline = tier >= D3D12_RAYTRACING_TIER_1_1.0 && device5.is_some();
        // (Noted once: a second device made later finds it set.)
        if TIER.set(inline).is_err() {
            return;
        }
        let walks = on();
        tracing::info!("host ray tracing: tier {}, hardware walks {walks}", tier_name(tier));
        // Asked for, and the card cannot: said, and the walks stay emulated.
        if !inline && super::mode() != super::Mode::Off {
            tracing::warn!("host ray tracing: VICTORY_RT_HW needs ray tracing tier 1.1; the walks stay emulated");
        }
        // The translator's host fact, set here before any program is
        // translated (the shader cache keys on it): the walks ask the card
        // only with the switch and the tier, and only once there is a table
        // of no slots to bind where ours cannot be had.
        let no_slots = inline
            && super::mode() != super::Mode::Off
            && match make_no_slots(device) {
                Ok(()) => true,
                Err(why) => {
                    tracing::warn!("host ray tracing: {why}; the walks stay emulated");
                    false
                }
            };
        // `VICTORY_RT_HW_MASK=1` (read once here, off by default): a native
        // mode's trace uses the instance mask the walk's own code tests, where
        // one is recognised; the other modes ignore it.
        let masked = super::native(super::mode()) && crate::asked_for!("VICTORY_RT_HW_MASK");
        victory_shader::emit::set_host_ray_query(walks_asked(super::mode(), inline, no_slots, masked, super::places_asked()));
        if let (true, Some(device5)) = (walks, device5)
            && !NO_MEMORY.load(Relaxed)
        {
            start(device5);
        }
    }

    /// Initializes hardware ray tracing under native Vulkan bypass (`VICTORY_VK_BYPASS_D3D12=1`),
    /// allocating **0 bytes** of D3D12 RT pools/rings and delegating all RT storage, builds,
    /// helper compute passes, and async compaction to `vk_rt`.
    pub(crate) fn note_vulkan_device() {
        let inline = crate::vulkan_bridge::has_hardware_rt();
        if TIER.set(inline).is_err() {
            return;
        }
        let m = super::mode();
        let walks = on();
        tracing::info!(
            mode = ?m,
            inline,
            walks,
            "host ray tracing (Vulkan): hardware RT capabilities probed (0 B D3D12 RT)"
        );
        if !inline && m != super::Mode::Off {
            tracing::warn!(
                "host ray tracing (Vulkan): VICTORY_RT_HW needs VK_KHR_acceleration_structure + VK_KHR_ray_query + rayTraversalPrimitiveCulling; walks stay emulated"
            );
        }
        let no_memory = NO_MEMORY.load(Relaxed);
        let ready_or_no_slots = if walks {
            if no_memory {
                true
            } else {
                #[cfg(feature = "vulkan")]
                {
                    crate::vk_rt::init(m, super::places_asked())
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    false
                }
            }
        } else {
            false
        };
        let masked = super::native(m) && crate::asked_for!("VICTORY_RT_HW_MASK");
        victory_shader::emit::set_host_ray_query(walks_asked(
            m,
            inline,
            ready_or_no_slots,
            masked,
            super::places_asked(),
        ));
    }

    /// Set by a process that only makes pipelines ([`without_memory`]).
    static NO_MEMORY: AtomicBool = AtomicBool::new(false);

    /// For `victory warm`'s processes (`VICTORY_WARM_NO_RT_MEMORY=1`): [`note_device`] does not
    /// start the worker that makes the structures' memory. A process that makes pipelines builds
    /// no structure, and the memory is about 1.6 GB of commit a process. Everything else
    /// `note_device` notes (the tier, the table of no slots, the translator's ray tracing facts,
    /// which the shader cache keys on) is noted as ever, so the pipelines made are the same. Called
    /// before the host's device is made.
    pub(crate) fn without_memory() {
        NO_MEMORY.store(true, Relaxed);
    }

    /// Makes [`NO_SLOTS`]: zeros written once through a mapping let go at
    /// once, and waited for until the card has the buffer mapped (made with
    /// the device, as the host is: nothing here asks for the host).
    fn make_no_slots(device: &ID3D12Device) -> Result<(), String> {
        let rows = (TOP_SLOTS * size_of::<[u32; 4]>()) as u64;
        let table = committed(device, D3D12_HEAP_TYPE_UPLOAD, rows, D3D12_RESOURCE_STATE_GENERIC_READ, false)
            .map_err(|e| format!("no memory for the table of no slots ({e})"))?;
        crate::host::name(&table, || "ray tracing table of no slots".into());
        let mut data = std::ptr::null_mut();
        // SAFETY: an upload buffer of ours, mapped once to be zeroed.
        unsafe { table.Map(0, Some(&D3D12_RANGE::default()), Some(&mut data)) }.map_err(|e| format!("the table of no slots is not mapped ({e})"))?;
        if data.is_null() {
            return Err("the table of no slots is not mapped".into());
        }
        // SAFETY: `rows` mapped bytes of ours, written before anything names
        // the buffer; the mapping is let go after.
        unsafe {
            data.cast::<u8>().write_bytes(0, rows as usize);
            table.Unmap(0, None);
        }
        crate::host::mapped(device).map_err(|e| format!("the table of no slots is not mapped ({e})"))?;
        // SAFETY: a live buffer.
        let va = unsafe { table.GetGPUVirtualAddress() };
        if va == 0 {
            return Err("the table of no slots has no card address".into());
        }
        // (Noted once: a second device made later finds it set.)
        let _ = NO_SLOTS.set(NoSlots { _table: table, va });
        Ok(())
    }

    /// Makes the shared state and starts the worker, which makes the first
    /// pools, the rings and the veto at once and then waits for asks.
    fn start(device: ID3D12Device5) {
        let (asks, wait) = mpsc::channel();
        let hw = Hw {
            device,
            asks,
            memory: Mutex::new(Memory::default()),
            scratch: std::array::from_fn(|_| Mutex::new(Region::default())),
            instances: std::array::from_fn(|_| Mutex::new(Region::default())),
            cards: std::array::from_fn(|_| Mutex::new(Region::default())),
            patch: OnceLock::new(),
            patch_native: OnceLock::new(),
            seal: OnceLock::new(),
            decoded: std::array::from_fn(|_| Mutex::new(Region::default())),
            decode: OnceLock::new(),
            veto: OnceLock::new(),
            tops: OnceLock::new(),
            ready: AtomicBool::new(false),
            off: AtomicBool::new(false),
        };
        if HW.set(hw).is_err() {
            return;
        }
        if std::thread::Builder::new().name("victory-rt-memory".into()).spawn(move || worker(wait)).is_err() {
            turn_off("no worker thread for the structures' memory");
        }
    }

    /// Turns the hardware's structures off for the run, saying why once:
    /// nothing more is built, and every walk stays emulated (the slot table
    /// is cleared, so no walk still to run traces a slot that is built into
    /// no more).
    fn turn_off(why: &str) {
        if let Some(hw) = HW.get()
            && !hw.off.swap(true, Relaxed)
        {
            if let Some(tops) = hw.tops.get() {
                // (After `off`, under the table's lock: a write of rows that
                // looked before `off` was set is done by now, and cleared
                // here; one that looks after finds it set and writes none.)
                let _writing = TABLE_WRITE.lock().unwrap_or_else(|e| e.into_inner());
                let rows = tops.table_data as *mut [u32; 4];
                for n in 0..TOP_SLOTS {
                    // SAFETY: row n of the mapped table, only written; the
                    // dword that says it is traced first.
                    unsafe { rows.add(n).cast::<u32>().add(3).write_volatile(0) };
                }
                // (Write-combined: the cleared marks drained to the card
                // before the warning says the walks stay emulated.)
                fence(SeqCst);
            }
            tracing::warn!("host ray tracing: {why}; the hardware's structures are off for the run, the walks stay emulated");
        }
    }

    /// The state, when builds may be asked of it: on, made and not failed.
    fn hw() -> Option<&'static Hw> {
        HW.get().filter(|hw| hw.ready.load(Acquire) && !hw.off.load(Relaxed))
    }

    /// Whether builds may be recorded now ([`structures_hw`]): the switch,
    /// the tier, the memory made and nothing failed since. Until then every
    /// build is refused for room, and statics wait to be built later.
    pub(crate) fn working() -> bool {
        if crate::vulkan_bridge::bypass_d3d12() {
            return crate::vulkan_bridge::rt_is_working();
        }
        hw().is_some()
    }

    // -- the worker -------------------------------------------------------

    /// The worker: the first pools, both rings and the veto, then the pools
    /// and larger scratch regions the title's threads ask for. A failure in
    /// the first part turns the whole off.
    fn worker(wait: mpsc::Receiver<Ask>) {
        let Some(hw) = HW.get() else { return };
        let started = std::time::Instant::now();
        if let Err(why) = first(hw) {
            turn_off(&why);
            return;
        }
        hw.ready.store(true, Release);
        tracing::info!(
            "host ray tracing: the hardware's structures can be built: {POOLS_FIRST} pools of {} MiB, scratch {RING} x {} MiB, \
             instances {RING} x {} MiB, {TOP_SLOTS} top-level slots of {:.1} MiB and the veto made in {:.1} ms",
            POOL_BYTES >> 20,
            SCRATCH_FIRST >> 20,
            INSTANCES_BYTES >> 20,
            hw.tops.get().map_or(0.0, |t| t.stride as f64 / f64::from(1u32 << 20)),
            started.elapsed().as_secs_f64() * 1e3
        );
        // (The sender lives in the shared state for the run: this waits for
        // asks until the process ends.)
        while let Ok(ask) = wait.recv() {
            match ask {
                Ask::Pool(bytes) => {
                    if let Err(why) = add_pool(hw, bytes) {
                        // (The ask stays up: no further pool is asked for,
                        // and room is made by letting ours go.)
                        hw.memory.lock().unwrap_or_else(|e| e.into_inner()).failed = true;
                        tracing::warn!("host ray tracing: {why}; no further pools are made, builds that find no room are refused");
                    }
                }
                Ask::Scratch { at, bytes } => {
                    if let Err(why) = scratch_region(hw, at, bytes) {
                        tracing::warn!("host ray tracing: {why}; builds that want more scratch are refused");
                    }
                }
                Ask::Decoded { at, bytes } => {
                    if let Err(why) = decode_region(hw, at, bytes) {
                        tracing::warn!("host ray tracing: {why}; builds whose geometry wants more decoding room are refused");
                    }
                }
            }
        }
    }

    /// The first part of the worker's work: [`POOLS_FIRST`] pools, the
    /// scratch ring, the instance ring, the top levels' slots and their
    /// table, then the veto built (and cloned into every slot) and waited
    /// for.
    fn first(hw: &Hw) -> Result<(), String> {
        for _ in 0..POOLS_FIRST {
            add_pool(hw, POOL_BYTES)?;
        }
        for at in 0..RING {
            scratch_region(hw, at, SCRATCH_FIRST)?;
        }
        for region in &hw.instances {
            let buffer = committed(&hw.device, D3D12_HEAP_TYPE_UPLOAD, INSTANCES_BYTES, D3D12_RESOURCE_STATE_GENERIC_READ, false)
                .map_err(|e| format!("no instance ring ({e})"))?;
            crate::host::name(&buffer, || "ray tracing instance ring".into());
            let mut data = std::ptr::null_mut();
            // SAFETY: an upload buffer of ours, mapped once for the run and only written.
            unsafe { buffer.Map(0, Some(&D3D12_RANGE::default()), Some(&mut data)) }.map_err(|e| format!("the instance ring is not mapped ({e})"))?;
            if data.is_null() {
                return Err("the instance ring is not mapped".into());
            }
            let mut r = region.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: a live buffer.
            r.va = unsafe { buffer.GetGPUVirtualAddress() };
            r.data = data as usize;
            r.bump = Bump { bytes: INSTANCES_BYTES, ..Bump::default() };
            r.buffer = Some(buffer);
        }
        let tops = make_tops(hw)?;
        // The card's ring of records and the pass over them: asked of the
        // same wait as the rest. Without them every top level whose records
        // lie outside the list's upload memory is built as the veto, as
        // before; they are not needed for anything else.
        if let Err(why) = make_cards(hw) {
            tracing::warn!("host ray tracing: {why}; top levels whose records are not in upload memory are built as the veto");
        }
        // The decode ring and its pass: without them no indexed or quantized
        // geometry is built (refused for room), which leaves only the
        // geometry without indices of three floats or halves.
        if let Err(why) = make_decode(hw) {
            tracing::warn!("host ray tracing: {why}; bottom levels with indices or quantized positions are refused");
        }
        crate::host::mapped(&hw.device).map_err(|e| format!("the structures' memory is not mapped ({e})"))?;
        let veto = build_veto(hw, &tops)?;
        let _ = hw.veto.set(veto);
        // The tables of the title's leaves and their pass: without them the
        // structures still work, and no bottom level has a table. Only for
        // the modes whose walks read them (`guides`): bound and check make
        // none, and the walks' view of them is a view of nothing. Made
        // before the slots are published: a heap's run of views is written
        // once, at its first walk dispatch once the slots are there
        // (`views_base`), so tables made after it would leave that heap's
        // view of them a view of nothing for the run.
        // In the native modes the buffer is made longer by the seal
        // (`seal::SEAL_BYTES`, after the tables), which the walks' one view
        // of it reaches, and the seal's passes are made with it.
        if super::guides(super::mode()) {
            let native = super::native(super::mode());
            // (with the places asked for: the tables of places after the seal)
            let places = if super::places_asked() { super::leaves::PLACES_BYTES } else { 0 };
            let made = if native { super::leaves::make_with(&hw.device, seal::SEAL_BYTES + places) } else { super::leaves::make(&hw.device) };
            match made {
                Err(why) => tracing::warn!("host ray tracing: {why}; no bottom level has a table of the title's leaves"),
                Ok(()) if native => make_seal(hw),
                Ok(()) => {}
            }
        }
        let _ = hw.tops.set(tops);
        Ok(())
    }

    /// The native modes' two passes: the seal's and the records' native
    /// variant. A failure of either is safe without a fallback: a slot word
    /// is written by one and checked against by both, so with either missing
    /// no slot word is ever set (the memory is the card's new memory, zeros;
    /// guess), no walk traces, and every walk runs as the console's. Said
    /// once, here, and a call is then recorded as in the older modes
    /// ([`native_ready`]).
    fn make_seal(hw: &Hw) {
        match seal::card::compiled(&hw.device) {
            Ok(pass) => {
                let _ = hw.seal.set(pass);
            }
            Err(why) => tracing::warn!("host ray tracing: {why}; no top level is ever whole in the native modes, every walk runs as the console's"),
        }
        match records::card::compiled_native(&hw.device) {
            Ok(pass) => {
                let _ = hw.patch_native.set(pass);
            }
            Err(why) => tracing::warn!("host ray tracing: {why}; no top level is ever whole in the native modes, every walk runs as the console's"),
        }
    }

    /// Whether a call is recorded in the order of the native modes
    /// ([`record_native`]): the mode, the seal's pass, the records pass's
    /// native variant and the seal's memory, all made.
    fn native_ready(hw: &Hw) -> bool {
        super::native(super::mode()) && hw.seal.get().is_some() && hw.patch_native.get().is_some() && super::leaves::seal_memory().is_some()
    }

    /// The card's ring of records ([`INSTANCES_BYTES`] a region, card memory
    /// made to take unordered access, in the common state) and the pass that
    /// writes them. Nothing is set until all of it was made: a failure leaves
    /// the card path off ([`card_path`]) and nothing half made.
    fn make_cards(hw: &Hw) -> Result<(), String> {
        let pass = records::card::compiled(&hw.device)?;
        let mut made = Vec::with_capacity(RING);
        for at in 0..RING {
            let buffer = committed(&hw.device, D3D12_HEAP_TYPE_DEFAULT, INSTANCES_BYTES, D3D12_RESOURCE_STATE_COMMON, true)
                .map_err(|e| format!("no card ring of records ({e})"))?;
            crate::host::name(&buffer, || format!("ray tracing card records {at}"));
            // SAFETY: a live buffer.
            let va = unsafe { buffer.GetGPUVirtualAddress() };
            made.push((buffer, va));
        }
        for (region, (buffer, va)) in hw.cards.iter().zip(made) {
            let mut r = region.lock().unwrap_or_else(|e| e.into_inner());
            r.va = va;
            r.data = 0;
            r.bump = Bump { bytes: INSTANCES_BYTES, ..Bump::default() };
            r.buffer = Some(buffer);
        }
        let _ = hw.patch.set(pass);
        Ok(())
    }

    /// The decode ring ([`DECODE_FIRST`] a region, card memory made to take
    /// unordered access, in the common state) and the decode pass. Nothing
    /// is set until all of it was made: a failure leaves decoding off and
    /// nothing half made.
    fn make_decode(hw: &Hw) -> Result<(), String> {
        let pass = decode::compiled(&hw.device)?;
        let mut made = Vec::with_capacity(RING);
        for at in 0..RING {
            let buffer = committed(&hw.device, D3D12_HEAP_TYPE_DEFAULT, DECODE_FIRST, D3D12_RESOURCE_STATE_COMMON, true)
                .map_err(|e| format!("no decode ring ({e})"))?;
            crate::host::name(&buffer, || format!("ray tracing decode ring {at}"));
            // SAFETY: a live buffer.
            let va = unsafe { buffer.GetGPUVirtualAddress() };
            made.push((buffer, va));
        }
        for (region, (buffer, va)) in hw.decoded.iter().zip(made) {
            let mut r = region.lock().unwrap_or_else(|e| e.into_inner());
            r.va = va;
            r.data = 0;
            r.bump = Bump { bytes: DECODE_FIRST, ..Bump::default() };
            r.buffer = Some(buffer);
        }
        let _ = hw.decode.set(pass);
        Ok(())
    }

    /// Decode region `at` made again with `bytes`: what an old buffer handed
    /// out this frame stays in it, kept by the lists that name it.
    fn decode_region(hw: &Hw, at: usize, bytes: u64) -> Result<(), String> {
        let Some(region) = hw.decoded.get(at) else { return Ok(()) };
        let buffer = committed(&hw.device, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_STATE_COMMON, true)
            .and_then(|buffer| crate::host::mapped(&hw.device).map(|()| buffer))
            .map_err(|e| format!("no decode region of {} MiB ({e})", bytes >> 20))?;
        crate::host::name(&buffer, || format!("ray tracing decode ring {at}"));
        let mut r = region.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a live buffer.
        r.va = unsafe { buffer.GetGPUVirtualAddress() };
        r.bump = Bump { frame: r.bump.frame, used: 0, bytes };
        r.buffer = Some(buffer);
        r.asked = false;
        Ok(())
    }

    /// The top levels' slots, as large as DXR says a top level of
    /// [`TOP_CAPACITY`] instances built with [`TOP_FLAGS`] takes, in one
    /// buffer in the structures' state, and the slot table, zeros (no slot
    /// is traced) until a row is written.
    fn make_tops(hw: &Hw) -> Result<Tops, String> {
        let Some(sizes) = prebuild(&hw.device, &top_inputs(0, TOP_CAPACITY, TOP_FLAGS)) else {
            return Err("the top levels' sizes are not given".into());
        };
        let stride = sizes.result.checked_next_multiple_of(STRUCTURE_ALIGN).ok_or("the top levels' sizes do not read")?;
        let bytes = stride.checked_mul(TOP_SLOTS as u64).ok_or("the top levels' sizes do not read")?;
        let buffer = committed(&hw.device, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, true)
            .map_err(|e| format!("no memory for the top levels' slots ({e})"))?;
        crate::host::name(&buffer, || "ray tracing top-level slots".into());
        let rows = (TOP_SLOTS * size_of::<[u32; 4]>()) as u64;
        let table = committed(&hw.device, D3D12_HEAP_TYPE_UPLOAD, rows, D3D12_RESOURCE_STATE_GENERIC_READ, false)
            .map_err(|e| format!("no memory for the slot table ({e})"))?;
        crate::host::name(&table, || "ray tracing slot table".into());
        let mut data = std::ptr::null_mut();
        // SAFETY: an upload buffer of ours, mapped once for the run and only written.
        unsafe { table.Map(0, Some(&D3D12_RANGE::default()), Some(&mut data)) }.map_err(|e| format!("the slot table is not mapped ({e})"))?;
        if data.is_null() {
            return Err("the slot table is not mapped".into());
        }
        // SAFETY: `rows` mapped bytes of ours; no slot is traced until its row is written.
        unsafe { data.cast::<u8>().write_bytes(0, rows as usize) };
        // SAFETY: live buffers.
        let (va, table_va) = unsafe { (buffer.GetGPUVirtualAddress(), table.GetGPUVirtualAddress()) };
        Ok(Tops { buffer, va, stride, table, table_va, table_data: data as usize })
    }

    /// A buffer of ours: `bytes` in a heap of `kind`, in `state`, writable
    /// by the card if `writable`, made resident (the caller waits for it to
    /// be mapped, `crate::host::mapped`, before anything names it).
    pub(super) fn committed(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, bytes: u64, state: D3D12_RESOURCE_STATES, writable: bool) -> windows::core::Result<ID3D12Resource> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if writable { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer with a valid description.
        unsafe {
            device.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() }, crate::host::not_resident(), &desc, state, None, &mut made)?;
        }
        let made = made.ok_or_else(windows::core::Error::empty)?;
        crate::host::resident(device, &made)?;
        Ok(made)
    }

    /// A pool of `bytes` made, waited for until the card has it mapped, and
    /// given to the suballocator. Made here and not by the host's
    /// `uav_buffer`: a structure's memory has to be made in the state it is
    /// always in, which a buffer of the common state is never moved to.
    fn add_pool(hw: &Hw, bytes: u64) -> Result<(), String> {
        let pool = committed(&hw.device, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, true)
            .and_then(|pool| crate::host::mapped(&hw.device).map(|()| pool))
            .map_err(|e| format!("no pool of {} MiB for the structures ({e})", bytes >> 20))?;
        // SAFETY: a live buffer.
        let va = unsafe { pool.GetGPUVirtualAddress() };
        let mut m = hw.memory.lock().unwrap_or_else(|e| e.into_inner());
        crate::host::name(&pool, || format!("ray tracing structures, pool {}", m.pools.len()));
        // (Numbered by the suballocator in the order added, as `pools` is.)
        if m.alloc.add_pool(va, bytes).is_none() {
            return Err(format!("a pool at {va:#x} of {bytes} bytes is not one the structures can be built in"));
        }
        m.pools.push(pool);
        m.made += bytes;
        m.asked = false;
        Ok(())
    }

    /// Scratch region `at` made (again) with `bytes`: what an old buffer
    /// handed out this frame stays in it, kept by the lists that name it.
    fn scratch_region(hw: &Hw, at: usize, bytes: u64) -> Result<(), String> {
        let Some(region) = hw.scratch.get(at) else { return Ok(()) };
        let buffer = committed(&hw.device, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_STATE_COMMON, true)
            .and_then(|buffer| crate::host::mapped(&hw.device).map(|()| buffer))
            .map_err(|e| format!("no scratch region of {} MiB ({e})", bytes >> 20))?;
        crate::host::name(&buffer, || format!("ray tracing scratch {at}"));
        let mut r = region.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a live buffer.
        r.va = unsafe { buffer.GetGPUVirtualAddress() };
        r.bump = Bump { frame: r.bump.frame, used: 0, bytes };
        r.buffer = Some(buffer);
        r.asked = false;
        Ok(())
    }

    /// The veto's bottom level (one box, [`super::VETO_BOX`]) and its top
    /// level (one instance of it, every mask bit, no transform), built once
    /// on a queue of the worker's own and waited for, then cloned into every
    /// slot of `tops`, so a slot holds a structure the card can walk before
    /// anything is built into it. Its record and box are written into an
    /// upload buffer that goes when the build is done; the two structures
    /// stay in pool memory for the run.
    fn build_veto(hw: &Hw, tops: &Tops) -> Result<Veto, String> {
        let device = &hw.device;
        let upload = committed(device, D3D12_HEAP_TYPE_UPLOAD, 256, D3D12_RESOURCE_STATE_GENERIC_READ, false).map_err(|e| format!("no memory for the veto ({e})"))?;
        let mut data = std::ptr::null_mut();
        // SAFETY: an upload buffer of ours, only written.
        unsafe { upload.Map(0, Some(&D3D12_RANGE::default()), Some(&mut data)) }.map_err(|e| format!("the veto's memory is not mapped ({e})"))?;
        if data.is_null() {
            return Err("the veto's memory is not mapped".into());
        }
        // SAFETY: a live buffer.
        let va = unsafe { upload.GetGPUVirtualAddress() };
        let aabb = D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                    AABBCount: 1,
                    AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: va + VETO_BOX_AT as u64,
                        StrideInBytes: size_of::<D3D12_RAYTRACING_AABB>() as u64,
                    },
                },
            },
        };
        let bottom_in = bottom_inputs(std::slice::from_ref(&aabb), PREFER_FAST_TRACE);
        let top_in = top_inputs(va, 1, PREFER_FAST_TRACE);
        let (Some(b), Some(t)) = (prebuild(device, &bottom_in), prebuild(device, &top_in)) else {
            return Err("the veto's sizes are not given".into());
        };
        // Its memory, the first of the pools'.
        let (bottom, top) = {
            let frame = crate::frame::current();
            let mut m = hw.memory.lock().unwrap_or_else(|e| e.into_inner());
            let bottom = m.alloc.alloc(b.result, frame).map_err(|_| "no room for the veto")?;
            let top = m.alloc.alloc(t.result, frame).map_err(|_| "no room for the veto")?;
            (bottom, top)
        };
        // The one record, then the box, written once.
        let record = InstanceRecord {
            transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            id_mask: 0xFF00_0000,
            contribution_flags: 0,
            structure: bottom.va,
        };
        // SAFETY: 256 mapped bytes: the record at 0 (64 bytes, 16-aligned), the box at 64 (24 bytes).
        unsafe {
            data.cast::<InstanceRecord>().write(record);
            data.cast::<u8>().add(VETO_BOX_AT).cast::<D3D12_RAYTRACING_AABB>().write_unaligned(veto_box());
        }
        let scratch = committed(device, D3D12_HEAP_TYPE_DEFAULT, b.scratch.max(t.scratch), D3D12_RESOURCE_STATE_COMMON, true)
            .and_then(|s| crate::host::mapped(device).map(|()| s))
            .map_err(|e| format!("no scratch for the veto ({e})"))?;
        // SAFETY: plain object creation and one list recorded, sent and waited
        // for; everything it names lives until the wait is over.
        let built = unsafe {
            (|| -> windows::core::Result<()> {
                let scratch_va = scratch.GetGPUVirtualAddress();
                let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })?;
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList4 = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                let build = |dest: u64, inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS| D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: dest,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch_va,
                };
                // The bottom level, then the top level, which reads it (and
                // shares its scratch).
                list.BuildRaytracingAccelerationStructure(&build(bottom.va, bottom_in), None);
                list.ResourceBarrier(&[uav_barrier()]);
                list.BuildRaytracingAccelerationStructure(&build(top.va, top_in), None);
                list.ResourceBarrier(&[uav_barrier()]);
                // Every slot a clone of it (they write apart: no barriers between).
                for slot in 0..TOP_SLOTS as u64 {
                    list.CopyRaytracingAccelerationStructure(tops.va + slot * tops.stride, top.va, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE);
                }
                list.Close()?;
                queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>()?)]);
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                queue.Signal(&fence, 1)?;
                // (No event: returns once the card has done it.)
                fence.SetEventOnCompletion(1, HANDLE::default())
            })()
        };
        built.map_err(|e| format!("the veto is not built ({e})"))?;
        Ok(Veto { bottom, top })
    }

    /// A barrier between any two writes and reads of unordered-access
    /// memory, ours and the title's alike: builds before and after it are
    /// ordered.
    pub(super) fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
        D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }
    }

    // -- memory for one build, on the title's threads ---------------------

    /// DXR's sizes for `inputs` (a call of the driver's, on the CPU); None
    /// when it gives none.
    fn prebuild(device: &ID3D12Device5, inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS) -> Option<Sizes> {
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: inputs whose descriptions live for the call; writes `info`.
        unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(inputs, &mut info) };
        (info.ResultDataMaxSizeInBytes != 0).then_some(Sizes {
            result: info.ResultDataMaxSizeInBytes,
            scratch: info.ScratchDataSizeInBytes,
            update_scratch: info.UpdateScratchDataSizeInBytes,
        })
    }

    /// The inputs of a bottom level of `descs` with DXR's `flags`.
    fn bottom_inputs(descs: &[D3D12_RAYTRACING_GEOMETRY_DESC], flags: u32) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            // (Flags are small numbers Direct3D holds as i32.)
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags as i32),
            NumDescs: descs.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: descs.as_ptr() },
        }
    }

    /// The inputs of a top level of `count` records at card address
    /// `instances` with DXR's `flags`.
    fn top_inputs(instances: u64, count: u32, flags: u32) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags as i32),
            NumDescs: count,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: instances },
        }
    }

    /// DXR's sizes for a bottom level of `descs` ([`place`]) with DXR's
    /// `flags` ([`super::dxr_flags`]).
    pub(crate) fn sizes_bottom(descs: &[D3D12_RAYTRACING_GEOMETRY_DESC], flags: u32) -> Option<Sizes> {
        if descs.is_empty() {
            return None;
        }
        prebuild(&hw()?.device, &bottom_inputs(descs, flags))
    }

    /// DXR's sizes for a top level of `count` instances with DXR's `flags`
    /// (the records' address is not read for the sizes).
    pub(crate) fn sizes_top(count: u32, flags: u32) -> Option<Sizes> {
        if count == 0 || count > TOP_CAPACITY {
            return None;
        }
        prebuild(&hw()?.device, &top_inputs(0, count, flags))
    }

    /// Pool memory for a structure of `size` bytes built in this frame, and
    /// the pool's buffer (for the list to keep); [`Refused::NoRoom`] until
    /// the memory is ready and while the pool it needs is being made. A pool
    /// is asked for when one runs short, and ahead of that once less than
    /// 32 MiB is free; the title's thread never waits for it.
    pub(crate) fn structure_memory(size: u64) -> Result<(Alloc, ID3D12Resource), Refused> {
        let hw = hw().ok_or(Refused::NoRoom)?;
        let frame = crate::frame::current();
        let (got, ask) = {
            let mut m = hw.memory.lock().unwrap_or_else(|e| e.into_inner());
            let got = m.alloc.alloc(size, frame);
            let ask = pool_ask(m.alloc.free_bytes(), m.made, m.asked, got.err());
            m.asked |= ask.is_some();
            let got = got.ok().and_then(|a| m.pools.get(a.pool as usize).map(|pool| (a, pool.clone())));
            (got, ask)
        };
        if let Some(bytes) = ask {
            let _ = hw.asks.send(Ask::Pool(bytes));
        }
        got.ok_or(Refused::NoRoom)
    }

    /// The buffer of pool `pool` (for a list that builds into memory of ours
    /// it already has to keep it).
    pub(crate) fn pool_buffer(pool: u32) -> Option<ID3D12Resource> {
        hw()?.memory.lock().unwrap_or_else(|e| e.into_inner()).pools.get(pool as usize).cloned()
    }

    /// Whether more pool memory can still come: none failed to be made and
    /// another pool stays within the most made. When it cannot, room is made
    /// by letting go of structures no top level names.
    pub(crate) fn growing() -> bool {
        let Some(hw) = HW.get() else { return false };
        let m = hw.memory.lock().unwrap_or_else(|e| e.into_inner());
        !m.failed && m.made.saturating_add(POOL_BYTES) <= POOLS_MOST
    }

    /// The last frame a top level was built on the card (0 for none yet).
    pub(crate) static CARD_BUILT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// Lets go of pool memory [`structure_memory`] gave: free again
    /// [`HOLD`] frames from now, and another [`HOLD`] frames on while top
    /// levels are built on the card: a table of theirs may name it without
    /// our knowing yet (its verdict comes in some frames late), and a slot
    /// built from it is traced for up to `HOLD - 1` frames after that.
    /// False for memory that is not ours.
    pub(crate) fn structure_free(alloc: Alloc) -> bool {
        let Some(hw) = HW.get() else { return false };
        let now = crate::frame::current();
        let built = CARD_BUILT.load(Relaxed);
        let late = if built != 0 && now.saturating_sub(built) <= 2 * HOLD { HOLD } else { 0 };
        hw.memory.lock().unwrap_or_else(|e| e.into_inner()).alloc.free(alloc, now.saturating_add(late))
    }

    /// `size` bytes of scratch for a build in this frame: the card address
    /// and the region's buffer. [`Refused::NoRoom`] when this frame's region
    /// is used up; the region is then asked to be made twice as large.
    pub(crate) fn scratch(size: u64) -> Result<(u64, ID3D12Resource), Refused> {
        let hw = hw().ok_or(Refused::NoRoom)?;
        let frame = crate::frame::current();
        let at = (frame % HOLD) as usize;
        let ask = {
            let mut r = hw.scratch[at].lock().unwrap_or_else(|e| e.into_inner());
            if let Some(buffer) = r.buffer.clone()
                && let Some(offset) = r.bump.take(frame, size, STRUCTURE_ALIGN)
            {
                return Ok((r.va + offset, buffer));
            }
            // Short: asked once to be made larger.
            // (The flag is raised in the loop below, for this region too: it
            // is asked like the others, once.)
            if r.asked { None } else { grown(r.bump.bytes, size) }
        };
        if let Some(bytes) = ask {
            // (Every region of the ring sees the same frames' builds: each
            // grown to the new size now, not after each has overflowed once
            // in its own frame.)
            for (n, region) in hw.scratch.iter().enumerate() {
                let mut r = region.lock().unwrap_or_else(|e| e.into_inner());
                if !r.asked && r.bump.bytes < bytes {
                    r.asked = true;
                    let _ = hw.asks.send(Ask::Scratch { at: n, bytes });
                }
            }
        }
        Err(Refused::NoRoom)
    }

    /// `size` bytes of this frame's region of the decode ring, for what the
    /// decode pass writes for one bottom level: the card address, the byte
    /// offset in the region's buffer (what the pass's items name) and the
    /// buffer. [`Refused::NoRoom`] without the ring or its pass, or when this
    /// frame's region is used up; the region is then asked to be made twice
    /// as large (every region of the ring, as the scratch ring's are).
    pub(crate) fn decode_space(size: u64) -> Result<(u64, u32, ID3D12Resource), Refused> {
        let hw = hw().filter(|hw| hw.decode.get().is_some()).ok_or(Refused::NoRoom)?;
        let frame = crate::frame::current();
        let at = (frame % HOLD) as usize;
        let ask = {
            let mut r = hw.decoded[at].lock().unwrap_or_else(|e| e.into_inner());
            if let Some(buffer) = r.buffer.clone()
                && let Some(offset) = r.bump.take(frame, size, DECODE_ALIGN)
            {
                // (A region is no larger than DECODE_MOST, so its offsets fit 32 bits.)
                let Ok(offset32) = u32::try_from(offset) else { return Err(Refused::NoRoom) };
                return Ok((r.va + offset, offset32, buffer));
            }
            if r.asked { None } else { grown_within(r.bump.bytes, size, DECODE_FIRST, DECODE_MOST) }
        };
        if let Some(bytes) = ask {
            for (n, region) in hw.decoded.iter().enumerate() {
                let mut r = region.lock().unwrap_or_else(|e| e.into_inner());
                if !r.asked && r.bump.bytes < bytes {
                    r.asked = true;
                    let _ = hw.asks.send(Ask::Decoded { at: n, bytes });
                }
            }
        }
        Err(Refused::NoRoom)
    }

    /// Room for a top level's `count` instance records in this frame's
    /// region of the instance ring, written once ([`super::patch_instances`])
    /// and read by the card when the build runs.
    pub(crate) struct InstanceSpace {
        pub va: u64,
        pub buffer: ID3D12Resource,
        /// The records, in write-combined memory: written, never read.
        pub records: &'static mut [InstanceRecord],
    }

    /// Room for `count` instance records in this frame
    /// ([`InstanceSpace`]); [`Refused::Instances`] for none or more than a
    /// top level holds, [`Refused::NoRoom`] when the region is used up.
    pub(crate) fn instance_space(count: u32) -> Result<InstanceSpace, Refused> {
        if count == 0 || count > TOP_CAPACITY {
            return Err(Refused::Instances);
        }
        let hw = hw().ok_or(Refused::NoRoom)?;
        let frame = crate::frame::current();
        let mut r = hw.instances[(frame % HOLD) as usize].lock().unwrap_or_else(|e| e.into_inner());
        let Some(buffer) = r.buffer.clone().filter(|_| r.data != 0) else { return Err(Refused::NoRoom) };
        let offset = r.bump.take(frame, u64::from(count) * INSTANCE_BYTES as u64, INSTANCE_ALIGN).ok_or(Refused::NoRoom)?;
        // SAFETY: inside the region's mapping, which lives for the run (the
        // ring's buffers are never replaced); 16-aligned, where a record
        // wants 8; handed out once in this frame and again HOLD frames later
        // at the soonest, when the lists that read it have run.
        let records = unsafe { std::slice::from_raw_parts_mut((r.data + offset as usize) as *mut InstanceRecord, count as usize) };
        Ok(InstanceSpace { va: r.va + offset, buffer, records })
    }

    /// Whether top levels may be built from records on the card: the
    /// structures work, and the card's ring of records and the pass over them
    /// were made.
    pub(crate) fn card_path() -> bool {
        hw().is_some_and(|hw| hw.patch.get().is_some())
    }

    /// Room for `count` instance records in this frame's region of the card's
    /// ring ([`Hw::cards`]): the card address and the buffer, written by the
    /// pass over a top level's records, read by its build. The same rules as
    /// [`instance_space`]; the records are never mapped.
    pub(crate) fn card_instance_space(count: u32) -> Result<(u64, ID3D12Resource), Refused> {
        if count == 0 || count > TOP_CAPACITY {
            return Err(Refused::Instances);
        }
        let hw = hw().filter(|hw| hw.patch.get().is_some()).ok_or(Refused::NoRoom)?;
        let frame = crate::frame::current();
        let mut r = hw.cards[(frame % HOLD) as usize].lock().unwrap_or_else(|e| e.into_inner());
        let buffer = r.buffer.clone().ok_or(Refused::NoRoom)?;
        let offset = r.bump.take(frame, u64::from(count) * INSTANCE_BYTES as u64, INSTANCE_ALIGN).ok_or(Refused::NoRoom)?;
        Ok((r.va + offset, buffer))
    }

    /// The veto's bottom level and top level (card addresses) and the pool
    /// buffer of the top level, once the veto is built.
    pub(crate) fn veto_parts() -> Option<(u64, u64, ID3D12Resource)> {
        let veto = hw()?.veto.get()?;
        let pool = pool_buffer(veto.top.pool)?;
        Some((veto.bottom.va, veto.top.va, pool))
    }

    // -- the verdicts of the top levels built on the card -------------------

    /// Cells of verdict memory a region has: a top level built on the card a
    /// cell, in a frame.
    const CELLS: usize = 64;
    /// Bytes of one cell.
    const CELL_BYTES: usize = CELL_WORDS * 4;
    /// Bytes of all the cells: a region a frame of the ring.
    const VERDICT_BYTES: u64 = (RING * CELLS * CELL_BYTES) as u64;

    /// The cells the card's passes add their counts to, in the card's own
    /// memory the CPU maps where the system offers it, else in PC memory the
    /// card writes (as the check counts are). Held for the run, so no list
    /// need keep it; zeroed once, before anything is bound to it, and each
    /// cell again once its verdict was taken.
    struct VerdictMemory {
        _buffer: ID3D12Resource,
        /// The mapping, as an address (read and written with volatile
        /// accesses only).
        data: usize,
        va: u64,
    }

    static VERDICTS: OnceLock<Option<VerdictMemory>> = OnceLock::new();

    /// [`VERDICTS`], made on the first top level built on the card (on its
    /// title thread). None when it cannot be made: kept, and no top level is
    /// built on the card then.
    fn verdict_memory() -> Option<&'static VerdictMemory> {
        if let Some(made) = VERDICTS.get() {
            return made.as_ref();
        }
        // (No host yet is asked again by the next build; only a failed
        // creation is kept.)
        let host = crate::host::host()?;
        VERDICTS
            .get_or_init(|| {
                let made = host.mapped_card_buffer(VERDICT_BYTES, true).or_else(|| host.shared_buffer_now(VERDICT_BYTES));
                let Some((buffer, data)) = made.filter(|(_, data)| !data.is_null()) else {
                    tracing::warn!("host ray tracing: no memory for the verdicts of the top levels built on the card; they are built as the veto");
                    return None;
                };
                crate::host::name(&buffer, || "ray tracing card verdicts".into());
                // SAFETY: `VERDICT_BYTES` mapped bytes of ours, written before
                // anything is bound to the buffer.
                unsafe { data.write_bytes(0, VERDICT_BYTES as usize) };
                // SAFETY: a live buffer.
                let va = unsafe { buffer.GetGPUVirtualAddress() };
                if va == 0 {
                    tracing::warn!("host ray tracing: the verdicts have no card address; the top levels built on the card are built as the veto");
                    return None;
                }
                Some(VerdictMemory { _buffer: buffer, data: data as usize, va })
            })
            .as_ref()
    }

    /// What a region of cells holds: the frame its cells were handed out in,
    /// and for each cell the count of records, the slot and the title's
    /// address of its top level, and (once its table is made,
    /// [`cell_table`]) the frame it was built in with the title starts of
    /// the table's rows, which the bits of the cell's rows name.
    type Cells = (u64, Vec<(u32, usize, u64, Option<(u64, Option<std::sync::Arc<[u64]>>)>)>);

    /// What a cell said once the list ran, the verdict taken ([`verdict_cell`]).
    pub(crate) struct Said {
        /// The slot of the top level, and its title address.
        pub slot: usize,
        pub start: u64,
        /// Whether the pass found it whole; None when the list was not
        /// recorded (it says nothing of the slot).
        pub whole: Option<bool>,
        /// The frame its table was built in, when the cell's table was
        /// made ([`StructureMap::card_marks`] was told of it).
        pub frame: Option<u64>,
        /// The title starts of its table's rows, sorted.
        pub rows: Option<std::sync::Arc<[u64]>>,
        /// The bits of the rows its pass named; None unless the pass ran and
        /// counted (a pass that did not run named none, which says nothing).
        pub named: Option<Vec<u32>>,
    }

    static VERDICT_REGIONS: [Mutex<Cells>; RING] = [const { Mutex::new((0, Vec::new())) }; RING];

    /// A cell for a top level of `count` records built on the card into
    /// `slot`, whose title address is `start`: the card address of the cell
    /// and its mapping, None past the region's cells (or without the
    /// memory). With it come the verdicts of the cells of the region's
    /// frame before, when this is the region's first use in a new frame
    /// (its lists have run by now, [`HOLD`] frames on): each read with
    /// volatile loads, counted ([`card_verdict`]), the cell zeroed again,
    /// and what it said ([`Said`]: of its slot, and of the rows of its table
    /// its pass named). The verdicts are given back even when no cell is.
    pub(crate) fn verdict_cell(count: u32, slot: usize, start: u64) -> (Option<(u64, usize)>, Vec<Said>) {
        let mut said = Vec::new();
        let Some(memory) = verdict_memory() else { return (None, said) };
        let frame = crate::frame::current();
        let region = (frame % HOLD) as usize;
        let mut r = VERDICT_REGIONS[region].lock().unwrap_or_else(|e| e.into_inner());
        // (A thread a frame behind adds to the region's frame: only a later
        // frame takes what the cells of the one before it say.)
        if frame > r.0 {
            let words = memory.data as *mut u32;
            for (n, (count, slot, start, table)) in r.1.iter().enumerate() {
                let (count, slot, start) = (*count, *slot, *start);
                let base = region * CELLS * CELL_WORDS + n * CELL_WORDS;
                // The words of the cell that can be set: the counts and the
                // CPU's word, and the bits of the rows its table has. A cell
                // with no table made has no pass that wrote bits.
                let rows = table.as_ref().and_then(|(_, rows)| rows.clone());
                let used = rows.as_ref().map_or(CELL_WORDS, |rows| records::NAMED_AT + records::named_words(rows.len()));
                let mut cell = [0u32; CELL_WORDS];
                for (w, word) in cell.iter_mut().enumerate().take(used) {
                    // SAFETY: a word of cell n of this region, inside the
                    // mapping (n < CELLS), which the card writes whole dwords of.
                    *word = unsafe { words.add(base + w).read_volatile() };
                }
                let said_of = records::verdict(count, &cell);
                card_verdict(said_of, count);
                // What the slot is to say: whole only for a pass that found
                // it so; any other verdict that is about it says it is not.
                let whole = match said_of {
                    records::Verdict::As(TopAs::Whole(_)) => Some(true),
                    records::Verdict::As(_) | records::Verdict::Unread | records::Verdict::NotRun => Some(false),
                    records::Verdict::Unrecorded => None,
                };
                // The rows its pass named, from a pass that ran and counted
                // every record (whole, or short of ours).
                let ran = matches!(said_of, records::Verdict::As(TopAs::Whole(_) | TopAs::Missing(_)));
                let named = rows.as_ref().filter(|_| ran).map(|rows| cell[records::NAMED_AT..records::NAMED_AT + records::named_words(rows.len())].to_vec());
                said.push(Said { slot, start, whole, frame: table.as_ref().map(|(f, _)| *f), rows, named });
                for w in 0..used {
                    // SAFETY: as above.
                    unsafe { words.add(base + w).write_volatile(0) };
                }
            }
            // (Drained to the card before the cells are handed out again.)
            fence(SeqCst);
            r.1.clear();
            r.0 = frame;
        }
        if r.1.len() >= CELLS {
            return (None, said);
        }
        let n = r.1.len();
        r.1.push((count, slot, start, None));
        let at = (region * CELLS + n) * CELL_BYTES;
        (Some((memory.va + at as u64, memory.data + at)), said)
    }

    /// The table of the cell at `data` (a mapping [`verdict_cell`] gave) was
    /// built in `frame`, its rows at the title starts `rows` (sorted; None
    /// when no table was written for it): what the bits of the cell's rows
    /// are read against when its verdict is taken.
    pub(crate) fn cell_table(data: usize, frame: u64, rows: Option<std::sync::Arc<[u64]>>) {
        let Some(memory) = VERDICTS.get().and_then(|m| m.as_ref()) else { return };
        let Some(at) = data.checked_sub(memory.data).filter(|at| at % CELL_BYTES == 0) else { return };
        let (region, n) = (at / CELL_BYTES / CELLS, at / CELL_BYTES % CELLS);
        let Some(cells) = VERDICT_REGIONS.get(region) else { return };
        let mut r = cells.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cell) = r.1.get_mut(n) {
            cell.3 = Some((frame, rows));
        }
    }

    /// Writes `code` ([`records::UNREAD_NO_COPY`], or
    /// [`records::UNREAD_UNRECORDED`]) into the CPU's word of the cell at
    /// `data` (a mapping [`verdict_cell`] gave): its pass was not recorded,
    /// or its list was not.
    pub(crate) fn cell_unread(data: usize, code: u32) {
        if data == 0 {
            return;
        }
        // SAFETY: the CPU's word of a cell inside the verdict memory's
        // mapping, which lives for the run; only this word is written here.
        unsafe { (data as *mut u32).add(UNREAD_WORD).write_volatile(code) };
        // (Drained to the card: the verdict is read much later.)
        fence(SeqCst);
    }

    /// Bytes for a pass's job list in this frame's region of the instance
    /// ring ([`job_space`]), written once and read by the card when the
    /// list runs.
    pub(crate) struct JobSpace {
        pub va: u64,
        pub buffer: ID3D12Resource,
        /// The bytes as dwords, in write-combined memory: written in order,
        /// never read.
        pub data: *mut u32,
    }

    /// Room for `bytes` of a job list in this frame, beside the instance
    /// records ([`instance_space`]); None for none or more than a region
    /// holds, and when it is used up.
    pub(crate) fn job_space(bytes: u64) -> Option<JobSpace> {
        if bytes == 0 || bytes > INSTANCES_BYTES {
            return None;
        }
        let hw = hw()?;
        let frame = crate::frame::current();
        let mut r = hw.instances[(frame % HOLD) as usize].lock().unwrap_or_else(|e| e.into_inner());
        let buffer = r.buffer.clone().filter(|_| r.data != 0)?;
        let offset = r.bump.take(frame, bytes, INSTANCE_ALIGN)?;
        // (Inside the region's mapping, which lives for the run; 16-aligned,
        // handed out once in this frame and again HOLD frames later at the
        // soonest, when the lists that read it have run.)
        Some(JobSpace { va: r.va + offset, buffer, data: (r.data + offset as usize) as *mut u32 })
    }

    // -- the top levels' slots, on the title's threads ---------------------

    /// Slot `slot`'s card address and the slots' buffer (for the list to
    /// keep), once they are made.
    pub(crate) fn slot(slot: usize) -> Option<(u64, ID3D12Resource)> {
        if slot >= TOP_SLOTS {
            return None;
        }
        let tops = hw()?.tops.get()?;
        Some((tops.va + slot as u64 * tops.stride, tops.buffer.clone()))
    }

    /// Bytes of one slot: the most a top level of ours may take.
    pub(crate) fn slot_bytes() -> u64 {
        hw().and_then(|hw| hw.tops.get()).map_or(0, |t| t.stride)
    }

    /// The job that clones the veto's top level into ours at `dest` (a
    /// slot, kept with `slots`): what a slot holds when the title's top
    /// level cannot be mirrored whole. None until the veto is built.
    pub(crate) fn veto_job(dest: u64, slots: ID3D12Resource) -> Option<Job> {
        let veto = hw()?.veto.get()?;
        let pool = pool_buffer(veto.top.pool)?;
        Some(Job { dest, flags: 0, scratch: 0, of: Of::Clone { source: veto.top.va }, keep: vec![slots, pool], leaves: None, seal: None })
    }

    /// Held while the slot table's mapped rows are written ([`write_table`])
    /// or cleared ([`turn_off`]), and for nothing else: the two never
    /// interleave. (Taken last, inside the mirror's lock or none.)
    static TABLE_WRITE: Mutex<()> = Mutex::new(());

    /// Writes the slot table's rows `now` where they differ from `was` (what
    /// the walks read: [`super::TopSlots::table`]). A row's last dword, the
    /// one that says it is traced, is cleared first and set last, so a walk
    /// that reads the row while it is written finds it not traced. False
    /// until the table is made (nothing written).
    pub(crate) fn write_table(now: &[[u32; 4]; TOP_SLOTS], was: &[[u32; 4]; TOP_SLOTS]) -> bool {
        // Whether the structures are on is looked at under the table's lock,
        // which `turn_off` takes to clear the rows: a row is never set again
        // after they were turned off and cleared.
        let _writing = TABLE_WRITE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(tops) = hw().and_then(|hw| hw.tops.get()) else { return false };
        let rows = tops.table_data as *mut [u32; 4];
        for (n, (row, _)) in now.iter().zip(was).enumerate().filter(|(_, (row, old))| row != old) {
            // SAFETY: row n of the mapped table (TOP_SLOTS rows of 16 bytes),
            // written dword by dword, never read.
            unsafe {
                let words = rows.add(n).cast::<u32>();
                words.add(3).write_volatile(0);
                // The table is write-combined: its stores leave in no set
                // order unless drained, so each phase is fenced (an mfence,
                // which empties the write-combining buffers) before the
                // next. The cleared mark reaches the card before the row's
                // new words, and those before the mark is set again.
                fence(SeqCst);
                for (w, &word) in row.iter().enumerate().take(3) {
                    words.add(w).write_volatile(word);
                }
                fence(SeqCst);
                words.add(3).write_volatile(row[3]);
            }
        }
        // (The last mark out before the lock is let go.)
        fence(SeqCst);
        true
    }

    /// The card address of the slot table the walks read: [`TOP_SLOTS`]
    /// rows of the title's top-level start (low and high dwords), its
    /// length, and 1 for a slot that is to be traced. None while the
    /// memory is not made, or is off. (Its buffer is held for the run, so a
    /// list need not keep it.)
    fn slot_table() -> Option<u64> {
        Some(hw()?.tops.get()?.table_va)
    }

    /// Heaps a run of slot views is held in at most: one run a title view
    /// heap, and the title makes a handful.
    const VIEW_HEAPS_MOST: usize = 4096;

    /// By the host heap's identity, the first of its run of [`TOP_SLOTS`]
    /// views of the slots and the view of the tables of leaves
    /// ([`views_base`]).
    static VIEWS: std::sync::LazyLock<std::sync::RwLock<std::collections::HashMap<u64, u32>>> = std::sync::LazyLock::new(Default::default);

    /// The first of `heap`'s [`TOP_SLOTS`] views of the slots, a view of
    /// slot n at its index plus n, then the view of the tables of the title's
    /// leaves (at [`super::leaves::LEAVES_VIEW`]: a raw view of the tables'
    /// whole buffer, whose reads past it return zeros): a run of its dynamic
    /// slots held for the heap's life (not given back with a list's),
    /// written once, since a slot and the tables never move; the walks
    /// bound to `heap` name ours through it.
    /// None until the slots are made, or when the heap has no such run free.
    /// (Asked for by the walks' binding at their dispatches, [`walk_binding`].)
    fn views_base(heap: &crate::descriptor::host::HostHeap) -> Option<u32> {
        let tops = hw()?.tops.get()?;
        let id = heap.id();
        if let Some(&base) = VIEWS.read().unwrap_or_else(|e| e.into_inner()).get(&id) {
            return Some(base);
        }
        let mut views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
        // (Made by another thread meanwhile.)
        if let Some(&base) = views.get(&id) {
            return Some(base);
        }
        if views.len() >= VIEW_HEAPS_MOST {
            return None;
        }
        let base = heap.dynamic(TOP_SLOTS as u32 + 1)?;
        for slot in 0..TOP_SLOTS as u32 {
            heap.structure_at(base + slot, tops.va + u64::from(slot) * tops.stride);
        }
        super::leaves::view(heap, base + super::leaves::LEAVES_VIEW);
        views.insert(id, base);
        Some(base)
    }

    /// How a dispatch of a program whose walks ask the hardware is bound
    /// ([`walk_binding`]).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct WalkBinding {
        /// The card address of the slot table its root view (`t251`) names.
        pub table: u64,
        /// The view-heap slot of slot 0's structure, its `USER_RT_VIEWS`
        /// word (0 with the table of no slots, which never reads it); the
        /// tables of the title's leaves are the view
        /// [`super::leaves::LEAVES_VIEW`] slots past it.
        pub views: u32,
        /// Bound to ours while some traced row holds a whole build
        /// ([`super::TopSlots::assisting`]): its walks can be bounded by the
        /// card (the stamp key's `CALL_STAMP_ASSISTED`, `hardware` on the
        /// stats line). False with the table of no slots, and with ours while
        /// every row is held, stale or the veto.
        pub slotted: bool,
        /// In check mode, where the program's counts go (`u251` and its
        /// `USER_RT_COUNTS` word, [`check_counts`]); set by the binding of a
        /// program that declares them, none otherwise.
        pub counts: Option<CountsAt>,
    }

    /// Where a program translated in check mode adds its counts: the card
    /// address of the counts buffer (its root view `u251`) and the byte its
    /// own begin at (its `USER_RT_COUNTS` word).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct CountsAt {
        pub va: u64,
        pub byte: u32,
    }

    /// The check counts' buffer: in the card's own memory the CPU maps
    /// where the system offers it (the walks add to it once a wave, and a
    /// read of the mapping every ten seconds crosses the bus a dword at a
    /// time), else in PC memory the card writes. Held for the run, so no
    /// list need keep it; zeroed once, before anything is bound to it.
    struct CheckMemory {
        _buffer: ID3D12Resource,
        /// The mapping, as an address (read with volatile loads only).
        data: usize,
        va: u64,
    }

    static CHECK_MEMORY: OnceLock<Option<CheckMemory>> = OnceLock::new();

    /// [`CHECK_MEMORY`], made on the first program bound in check mode (one
    /// small buffer, on the thread that binds it). None when it cannot be
    /// made: kept, and every such program's draws are dropped.
    fn check_memory() -> Option<&'static CheckMemory> {
        if let Some(made) = CHECK_MEMORY.get() {
            return made.as_ref();
        }
        // (No host yet is asked again by the next bind; only a failed
        // creation is kept.)
        let host = crate::host::host()?;
        CHECK_MEMORY
            .get_or_init(|| {
                let made = host.mapped_card_buffer(CHECK_BYTES, true).or_else(|| host.shared_buffer_now(CHECK_BYTES));
                let Some((buffer, data)) = made.filter(|(_, data)| !data.is_null()) else {
                    tracing::warn!("host ray tracing: no memory for the check counts; the programs that count are not run");
                    return None;
                };
                crate::host::name(&buffer, || "ray tracing check counts".into());
                // SAFETY: `CHECK_BYTES` mapped bytes of ours, written before
                // anything is bound to the buffer.
                unsafe { data.write_bytes(0, CHECK_BYTES as usize) };
                // SAFETY: a live buffer.
                let va = unsafe { buffer.GetGPUVirtualAddress() };
                if va == 0 {
                    tracing::warn!("host ray tracing: the check counts have no card address; the programs that count are not run");
                    return None;
                }
                tracing::info!("host ray tracing: check mode counts the walks of {CHECK_PROGRAMS} programs at most");
                Some(CheckMemory { _buffer: buffer, data: data as usize, va })
            })
            .as_ref()
    }

    /// Where the program keyed `key` (`crate::pipeline::Shader`'s key) adds
    /// its check counts: its own place, given on its first bind, or place 0
    /// once [`CHECK_PROGRAMS`] are given. None when the counts' buffer
    /// cannot be had, and the draw must be dropped: its program adds to
    /// `u251` whatever it is bound to.
    pub(crate) fn check_counts(key: u64) -> Option<CountsAt> {
        let va = if crate::vulkan_bridge::bypass_d3d12() {
            crate::vulkan_bridge::vk_rt_counts_info()?.0
        } else {
            check_memory()?.va
        };
        let at = CHECK.lock().unwrap_or_else(|e| e.into_inner()).places.place(key);
        Some(CountsAt { va, byte: at * victory_shader::emit::RT_PROGRAM_BYTES })
    }

    /// What each program's walks counted in check mode since the last call,
    /// the programs that counted anything, the most traces first. The
    /// counts are read where they are, as the card has added to them so far
    /// (what lists still running add is in the next look), and the last
    /// read is taken away. Empty when nothing was bound in check mode.
    pub fn rt_check_taken() -> Vec<RtCheck> {
        let data = if crate::vulkan_bridge::bypass_d3d12() {
            let Some((_, ptr)) = crate::vulkan_bridge::vk_rt_counts_info() else {
                return Vec::new();
            };
            ptr
        } else {
            let Some(memory) = CHECK_MEMORY.get().and_then(Option::as_ref) else {
                return Vec::new();
            };
            memory.data
        };
        if data == 0 {
            return Vec::new();
        }
        let mut check = CHECK.lock().unwrap_or_else(|e| e.into_inner());
        let Check { places, last } = &mut *check;
        let words = data as *const u32;
        // Dword `w` of the mapping.
        let read = |w: usize| {
            // SAFETY: inside the mapping (a place below CHECK_PROGRAMS and a
            // count below COUNTS, two dwords each); the card writes whole
            // dwords.
            unsafe { words.add(w).read_volatile() }
        };
        let mut taken = Vec::new();
        for (at, &key) in places.keys.iter().enumerate() {
            let Some(last) = last.get_mut(at) else { break };
            let mut by = [0u64; COUNTS];
            for (n, was) in last.iter_mut().enumerate() {
                // The count's low dword, then its high one.
                let low = (at * COUNTS + n) * 2;
                // (A few tries: the card's carry may land between reads.)
                let now = (0..4).find_map(|_| joined(read(low + 1), read(low), read(low + 1)));
                if let Some(now) = now {
                    by[n] = risen(now, was);
                }
            }
            if by.iter().any(|&n| n != 0) {
                taken.push(RtCheck::of(key, &by));
            }
        }
        taken.sort_by(|a, b| b.traced.cmp(&a.traced).then(b.candidates.cmp(&a.candidates)));
        taken
    }

    /// The binding of a dispatch whose walks ask the hardware, with `heap`
    /// the host heap of its bound view heap: our slot table and the heap's
    /// run of the slots' views while the memory works and the heap has the
    /// run, else the table of no slots, with which no walk traces, so the
    /// title's walk runs as the console's; counted either way for the stats
    /// line. Never one without the other: the table is ours only with the
    /// views. None only when not even the table of no slots was made, which
    /// no program translated to ask the hardware runs without.
    pub(crate) fn walk_binding(heap: Option<&crate::descriptor::host::HostHeap>) -> Option<WalkBinding> {
        if crate::vulkan_bridge::bypass_d3d12() {
            let table = crate::vulkan_bridge::vk_rt_table_bda();
            if table == 0 {
                return None;
            }
            let mine = crate::vulkan_bridge::rt_is_working();
            let binding = WalkBinding {
                table,
                views: if mine { crate::vulkan_bridge::vk_rt_views_base() } else { 0 },
                slotted: mine && super::ASSISTING.load(Relaxed),
                counts: None,
            };
            let left_out = mine && super::ROWS_LEFT_OUT.load(Relaxed);
            walk_bound(binding.slotted, left_out);
            return Some(binding);
        }
        // Ours: the table, then the heap's run of views (made on first ask).
        let ours = slot_table().and_then(|table| Some((table, views_base(heap?)?)));
        // (Given ours, it is `slotted` only while some row is traced: only a
        // slot holding a whole build has one, so with none no walk traces,
        // and the walk is the console's. A slot holding the veto, or a card
        // build before its verdict, has no row: [`TopSlots::table`] says
        // what each would cost traced.)
        let mine = ours.is_some();
        let binding = match ours {
            Some((table, views)) => WalkBinding { table, views, slotted: super::ASSISTING.load(Relaxed), counts: None },
            None => WalkBinding { table: NO_SLOTS.get()?.va, views: 0, slotted: false, counts: None },
        };
        // (Rows are left out only of our table: the table of no slots has
        // none to leave out.)
        let left_out = mine && super::ROWS_LEFT_OUT.load(Relaxed);
        walk_bound(binding.slotted, left_out);
        Some(binding)
    }

    // -- recording --------------------------------------------------------

    /// A bottom level's geometries as DXR is given them, at the card
    /// addresses of the host copies (and of the decode ring, for what the
    /// decode pass writes), the title ranges those copies are brought up to
    /// date over when the list is submitted, and the decode pass that runs
    /// before the build (None when nothing of it is decoded).
    pub(crate) struct Placement {
        pub descs: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
        reads: Vec<(Arc<Shadow>, u64, u64)>,
        decode: Option<decode::Job>,
        /// The verdict cell of the decode pass's part, None when it writes
        /// nothing for this bottom level.
        pub cell: Option<decode::Cell>,
    }

    /// Where `range` is on the card in `copy`, noted in `reads`: 0 for no
    /// range, [`Refused::NoCopy`] for a range the copy does not hold whole.
    fn card_at(range: Option<(u64, u64)>, copy: Option<Arc<Shadow>>, reads: &mut Vec<(Arc<Shadow>, u64, u64)>) -> Result<u64, Refused> {
        let Some((at, len)) = range else { return Ok(0) };
        let copy = copy.filter(|c| c.offset_in(at).is_some() && c.left(at) >= len).ok_or(Refused::NoCopy)?;
        let va = copy.gpu(at);
        reads.push((copy, at, len));
        Ok(va)
    }

    /// The byte offset of title address `at` in the buffer of `copy` (what
    /// the decode pass's items name: a dispatch is bound to the buffer's
    /// start), and the buffer's card address. [`Refused::Align`] when the
    /// copy does not keep the address's place in its dword (the pass reads
    /// dwords, and a 16-bit index with the dword it lies in, which the
    /// plan's range holds only in the title's own alignment); [`Refused::NoCopy`]
    /// for an offset past 32 bits, or one whose `len` bytes read from it
    /// would be.
    fn source_offset(copy: &Shadow, at: u64, len: u64) -> Result<(u32, u64), Refused> {
        // SAFETY: a live buffer of the copy's.
        let base = unsafe { copy.buffer.GetGPUVirtualAddress() };
        let offset = copy.gpu(at).checked_sub(base).ok_or(Refused::NoCopy)?;
        if offset % 4 != at % 4 {
            return Err(Refused::Align);
        }
        // (The pass adds to the offset in 32 bits: all of its reads stay below.)
        if offset.checked_add(len).is_none_or(|end| end > u64::from(u32::MAX)) {
            return Err(Refused::NoCopy);
        }
        Ok((offset as u32, base))
    }

    /// `geometries` of the title's bottom level at `dest` placed for DXR,
    /// or why one cannot be: a range its copy does not hold whole, a copy
    /// not placed so that DXR's alignment (or the decode pass's) holds, or
    /// no room for what the decode pass writes, its verdict cell or its job
    /// list ([`Refused::NoRoom`]). What the pass writes is taken in one piece
    /// of this frame's region of the decode ring for the whole bottom level,
    /// each part 16-aligned; the pass's items are written into this frame's
    /// region of the instance ring now (48 bytes an item, written once and
    /// never read), side by side by the copy they read. On the title's
    /// thread, before anything is noted as built: a refusal here leaves
    /// nothing behind but ring room of this frame, which is not reused
    /// before the ring comes round. `frame` is the builder call's, the one
    /// the bottom level is noted as built in: its verdict cell is handed out
    /// for that frame, so the verdict names the build it is of.
    pub(crate) fn place(geometries: Vec<Geometry<Arc<Shadow>>>, dest: u64, frame: u64) -> Result<Placement, Refused> {
        let mut placement = Placement {
            descs: Vec::with_capacity(geometries.len()),
            reads: Vec::with_capacity(2 * geometries.len()),
            decode: None,
            cell: None,
        };
        // What the pass writes for every geometry, in one piece (each part
        // from a 16-byte step of it).
        let parts = |g: &Geometry<Arc<Shadow>>| [g.plan.decode_indices, g.plan.decode_positions].into_iter().flatten().map(|(_, part)| part);
        let out: u64 = geometries.iter().flat_map(parts).map(|p| p.out_bytes().next_multiple_of(DECODE_ALIGN)).sum();
        let ring = if out != 0 {
            let space = decode_space(out).inspect_err(|_| decode::count(decode::NO_ROOM, 1))?;
            let cell = decode::cell(dest, frame).ok_or(Refused::NoRoom)?;
            placement.cell = Some(cell);
            Some((space, cell.index))
        } else {
            None
        };
        let mut items: Vec<(Arc<Shadow>, u64, [u32; ITEM_WORDS])> = Vec::new();
        let mut counted = [0u64; 4];
        let mut next = 0u64;
        for g in geometries {
            let reads = &mut placement.reads;
            let (index_copy, vertex_copy) = (g.indices.clone(), g.vertices.clone());
            let mut at = Placed {
                indices: card_at(g.plan.indices, g.indices, reads)?,
                vertices: card_at(Some(g.plan.vertices), Some(g.vertices), reads)?,
                transform: card_at(g.plan.transform, g.transform, reads)?,
            };
            // Each decoded part: read where its copy holds it, written into
            // its step of the ring, which DXR is given instead.
            let decoded = [(g.plan.decode_indices, g.plan.indices, index_copy), (g.plan.decode_positions, Some(g.plan.vertices), Some(vertex_copy))];
            for (n, (part, range, copy)) in decoded.into_iter().enumerate() {
                let Some((from, part)) = part else { continue };
                let (Some(((va, offset, _), cell)), Some(copy), Some((start, len))) = (ring.as_ref(), copy, range) else {
                    return Err(Refused::NoCopy);
                };
                // (The part's reads from `from` on stay inside its range.)
                let (src, base) = source_offset(&copy, from, len - (from - start))?;
                let dst = u32::try_from(u64::from(*offset) + next).map_err(|_| Refused::NoRoom)?;
                if n == 0 {
                    at.indices = va + next;
                } else {
                    at.vertices = va + next;
                }
                items.extend(part.items(src, dst, *cell).into_iter().map(|item| (copy.clone(), base, item)));
                let kind = match part {
                    Part::Clusters { .. } => decode::CLUSTERS,
                    Part::Plain { .. } => decode::PLAIN,
                    Part::Positions { .. } => decode::POSITIONS,
                };
                counted[kind] += 1;
                counted[decode::BYTES] += part.out_bytes();
                next += part.out_bytes().next_multiple_of(DECODE_ALIGN);
            }
            placement.descs.push(geometry_fill(&g.plan, at)?);
        }
        // The job list, its items side by side by the copy they read (one
        // dispatch a run), written once into this frame's instance ring.
        if let Some(((_, _, ring), _)) = ring {
            items.sort_by_key(|(copy, _, _)| copy.id());
            let bytes = (items.len() * ITEM_WORDS * 4) as u64;
            let Some(space) = job_space(bytes) else {
                decode::count(decode::NO_ROOM, 1);
                return Err(Refused::NoRoom);
            };
            let mut runs: Vec<(Arc<Shadow>, u64, u32, u32)> = Vec::new();
            for (n, (copy, base, item)) in items.iter().enumerate() {
                // SAFETY: item n of the `bytes` handed out from `space.data`
                // for this bottom level alone, written in order, never read.
                unsafe { std::ptr::copy_nonoverlapping(item.as_ptr(), space.data.add(n * ITEM_WORDS), ITEM_WORDS) };
                match runs.last_mut() {
                    Some(run) if run.0.id() == copy.id() => run.3 = n as u32 + 1,
                    _ => runs.push((copy.clone(), *base, n as u32, n as u32 + 1)),
                }
            }
            // SAFETY: a live buffer.
            let ring_va = unsafe { ring.GetGPUVirtualAddress() };
            placement.decode = Some(decode::Job { jobs: space.va, jobs_buffer: space.buffer, ring, ring_va, runs, parts: counted });
        }
        Ok(placement)
    }

    /// What one build is of.
    pub(crate) enum Of {
        /// A bottom level of these geometries.
        Bottom(Placement),
        /// A top level of `count` records at card address `instances` (the
        /// instance ring, [`instance_space`]).
        Top { instances: u64, count: u32 },
        /// A top level cloned from ours at card address `source` (the veto's,
        /// [`veto_job`]): no records, no scratch.
        Clone { source: u64 },
        /// A top level of `count` records at card address `instances` (the
        /// card's ring, `ring` its buffer, [`card_instance_space`]), which
        /// the pass over the title's records on the card writes just before
        /// ([`CardPatch`]). Cloned from the veto instead when no copy of the
        /// title's records is there when it is recorded.
        Card { instances: u64, count: u32, ring: ID3D12Resource, patch: CardPatch },
    }

    /// What the pass over a top level's records on the card is bound to:
    /// the title's records (address, and the count of the build), the lookup
    /// table of ours and its lists' lengths, the cell the pass adds its
    /// counts to (its card address and its mapping, which the CPU writes
    /// its own word of), and the veto's bottom level (for a record that
    /// names none of ours) and top level (what is built instead when the
    /// records have no place).
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct CardPatch {
        pub at: u64,
        pub table: u64,
        pub rows: u32,
        pub refused: u32,
        pub verdict: u64,
        pub verdict_data: usize,
        pub veto_bottom: u64,
        pub veto_top: u64,
        /// The slot the top level is built into, the title's top level's
        /// address and the frame, for the native variant of the pass and the
        /// row item of the seal ([`seal::Item::Row`]).
        pub slot: u32,
        pub start: u64,
        pub frame: u32,
        /// The title's top level's length in bytes (`TopBuild::title_len`): the
        /// places' pass reads the instance nodes in it.
        pub len: u64,
    }

    /// One build of ours, owning all it names: into `dest` (pool memory,
    /// [`structure_memory`]) with DXR's `flags` ([`super::dxr_flags`]; with
    /// perform update it is updated over itself), with `scratch` (a card
    /// address of [`scratch`]), and the buffers it names, kept until the
    /// list is reset (the pool's, the scratch region's, the instance ring's).
    pub(crate) struct Job {
        pub dest: u64,
        pub flags: u32,
        pub scratch: u64,
        pub of: Of,
        pub keep: Vec<ID3D12Resource>,
        /// A bottom level's table of leaves, filled by the pass recorded
        /// after the builds ([`super::leaves::record`]).
        pub leaves: Option<super::leaves::Fill>,
        /// The seal's item for this build (native modes alone): a bottom
        /// level's id, generation and decode cell, or a top level's row.
        pub seal: Option<seal::Item>,
    }

    impl Job {
        fn bottom(&self) -> bool {
            matches!(self.of, Of::Bottom(_))
        }

        /// Its inputs, pointing into the job (alive while it is); None for a
        /// clone, which is not built.
        fn inputs(&self) -> Option<D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS> {
            match &self.of {
                Of::Bottom(p) => Some(bottom_inputs(&p.descs, self.flags)),
                Of::Top { instances, count } => Some(top_inputs(*instances, *count, self.flags)),
                Of::Card { instances, count, .. } => Some(top_inputs(*instances, *count, self.flags)),
                Of::Clone { .. } => None,
            }
        }
    }

    /// Records `jobs` at this place of title list `list`: now, or with
    /// `VICTORY_THIN=1` where its calls are translated, in their order. The
    /// bottom levels go first and the top levels after a barrier (a top
    /// level may name a bottom level built here), each kind between card
    /// stamps of its own when they are on; a barrier before orders the
    /// builds after the title's own work, one after orders the walks after
    /// them. Then the pass that fills the bottom levels' tables of leaves
    /// from the title's structures ([`super::leaves::record`]). False, and
    /// nothing recorded, when builds are not working or the list records
    /// nowhere. A build changes no pipeline or root state; the pass does,
    /// and then what the title set is set again.
    ///
    /// In the native modes the call is recorded in the order of
    /// [`record_native`] (the seal's items of the bottom levels let go since
    /// the last call taken from the mirror first, under its lock for that one
    /// move), when the seal's passes and memory were made; if they were not,
    /// the call is recorded as in the older modes and the queue is dropped
    /// (no slot word is ever set then).
    pub(crate) fn structures_hw(list: *const c_void, jobs: Vec<Job>) -> bool {
        if list.is_null() || jobs.is_empty() || !working() {
            return false;
        }
        // The let-go queue is emptied here, on the thread that records the
        // call, so it holds what was let go before this place of the list:
        // with thin lists the closure below runs later on a translating
        // thread while the title keeps recording, and takes no lock of the
        // mirror's.
        let native = super::native(super::mode());
        let queued = if native { std::mem::take(&mut super::mirror().sealing) } else { Vec::new() };
        let kept = queued.clone();
        let done = crate::list::external(
            list.cast(),
            Box::new(move |host| {
                if native && hw().is_some_and(native_ready) {
                    return record_native(host, &jobs, &queued);
                }
                // (Both change the pipeline when they record anything: the
                // title's is set again if either did.)
                let patched = record(host, &jobs);
                let fills: Vec<&super::leaves::Fill> = jobs.iter().filter_map(|j| j.leaves.as_ref()).collect();
                let filled = super::leaves::record(host, &fills);
                patched | filled
            }),
        );
        if !done {
            // Nothing recorded: the items stay queued, ahead of any since.
            requeue(kept);
        }
        done
    }

    /// Puts seal items that were taken from the queue but not recorded back
    /// at its front.
    fn requeue(kept: Vec<seal::Item>) {
        if kept.is_empty() {
            return;
        }
        let mut m = super::mirror();
        let later = std::mem::replace(&mut m.sealing, kept);
        m.sealing.extend(later);
    }

    /// Records the seal's `items` alone at this place of title list `list`
    /// (a compaction that moved ours, or a clone of ours, after the copy
    /// itself), with the items of bottom levels let go since the last call
    /// ahead of them, as [`structures_hw`] takes them. False when there is no
    /// seal to write (not the native modes, or its passes or memory are not
    /// made), the list records nowhere, or there is nothing to record. An
    /// item not recorded leaves its bottom level unsealed, which the walks
    /// read as not ours: safe, and counted by the records pass.
    ///
    /// Threads: where the list's calls are translated.
    pub(crate) fn seal_hw(list: *const c_void, items: Vec<seal::Item>) -> bool {
        if list.is_null() || items.is_empty() || !hw().is_some_and(native_ready) {
            return false;
        }
        // The queue is emptied here, at the call's place (see
        // [`structures_hw`]), ahead of this call's own items.
        let mut all = std::mem::take(&mut super::mirror().sealing);
        let queued = all.len();
        all.extend(items.iter().copied());
        let kept = all[..queued].to_vec();
        let done = crate::list::external(
            list.cast(),
            Box::new(move |host| {
                let Some(hw) = hw() else { return false };
                let (Some(pass), Some((buffer, seals))) = (hw.seal.get(), super::leaves::seal_memory()) else { return false };
                seal::card::record(host, (&pass.0, &pass.1), (&buffer, seals), decode::verdicts_va(), &all)
            }),
        );
        if !done {
            requeue(kept);
        }
        done
    }

    /// Records a clone of our structure at card address `source` into ours
    /// at `dest` at this place of title list `list` (the title's clone of
    /// its own, `CopyRaytracingAccelerationStructure` with mode clone),
    /// between barriers, timed with our bottom levels, keeping `keep` (both
    /// pools' buffers) until the list is reset. False, and nothing recorded,
    /// as [`structures_hw`].
    pub(crate) fn clone_hw(list: *const c_void, dest: u64, source: u64, keep: Vec<ID3D12Resource>) -> bool {
        if list.is_null() || dest == 0 || source == 0 || !working() {
            return false;
        }
        crate::list::external(
            list.cast(),
            Box::new(move |host| {
                let Ok(list) = host.list.cast::<ID3D12GraphicsCommandList4>() else {
                    turn_off("the host's command list cannot copy structures (no ID3D12GraphicsCommandList4)");
                    return false;
                };
                for buffer in &keep {
                    host.keep(buffer);
                }
                let stamp = if crate::host::call_stamps::on() { stamp_here_keyed(host, CALL_STAMP_HW_BOTTOM, 0) } else { None };
                // SAFETY: a list being recorded; both structures are pool
                // memory of ours, kept above, in the structures' state.
                unsafe {
                    host.list.ResourceBarrier(&[uav_barrier()]);
                    list.CopyRaytracingAccelerationStructure(dest, source, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE);
                }
                if let Some(stamp) = stamp {
                    stamp_done(host, stamp);
                }
                // SAFETY: as above.
                unsafe { host.list.ResourceBarrier(&[uav_barrier()]) };
                false
            }),
        )
    }

    /// What a call's passes share, found by [`begin`]: the decode passes of
    /// its bottom levels and the pass they are recorded with.
    struct Passes<'a> {
        decodes: Vec<&'a decode::Job>,
        decode_pass: Option<(&'static (ID3D12RootSignature, ID3D12PipelineState), u64)>,
    }

    /// The first part of a call's recording, in every mode: the decode
    /// passes of the bottom levels that have one, and the pass they are
    /// recorded with. Never a build without its pass: the pass
    /// and the cells were there when its geometry was placed and neither
    /// is ever let go, so their absence is a state that cannot be, and
    /// turns the structures off before anything is recorded (None). What the
    /// builds read is brought up to date when the list is
    /// submitted, and what they name lives until it is reset (the decode
    /// pass's job list, its ring and every copy it reads too).
    fn begin<'a>(host: &HostList, jobs: &'a [Job]) -> Option<Passes<'a>> {
        let decodes: Vec<&decode::Job> = jobs.iter().filter_map(|j| if let Of::Bottom(p) = &j.of { p.decode.as_ref() } else { None }).collect();
        let decode_pass = match (decodes.is_empty(), HW.get().and_then(|hw| hw.decode.get()), decode::verdicts_va()) {
            (true, _, _) => None,
            (false, Some(pass), Some(verdicts)) => Some((pass, verdicts)),
            _ => {
                turn_off("the decode pass or its verdicts are gone while builds that need them are recorded");
                return None;
            }
        };
        for job in jobs {
            if let Of::Bottom(p) = &job.of {
                for (copy, at, len) in &p.reads {
                    copy.refresh(host, *at, *len);
                }
                if let Some(d) = &p.decode {
                    host.keep(&d.jobs_buffer);
                    host.keep(&d.ring);
                    for (copy, _, _, _) in &d.runs {
                        host.keep(&copy.buffer);
                    }
                }
            }
            for buffer in &job.keep {
                host.keep(buffer);
            }
        }
        Some(Passes { decodes, decode_pass })
    }

    /// Where the title's records of a card top level of `count` records are
    /// on the card, now: what its own builder's dispatch before this place
    /// reads, as the runs a dispatch of the pass reads them in. None when
    /// they have no place (no run, or none that a root view of dwords can
    /// read).
    fn card_runs(count: u32, patch: &CardPatch) -> Option<Vec<records::Run<std::sync::Arc<Shadow>>>> {
        let pages = crate::memory::card_pages(patch.at, u64::from(count) * INSTANCE_BYTES as u64, RECORD_PAGES_MOST);
        records::runs(patch.at, count, crate::memory::PAGE, pages, |c| c.id()).filter(|r| !r.is_empty())
    }

    /// What a dispatch of the records pass is bound to for a card top level.
    fn card_binds(instances: u64, count: u32, patch: &CardPatch) -> records::card::Binds {
        records::card::Binds {
            at: patch.at,
            count,
            instances,
            table: patch.table,
            rows: patch.rows,
            refused: patch.refused,
            verdict: patch.verdict,
            veto_bottom: patch.veto_bottom,
        }
    }

    /// The card ring's buffers dispatched into, once each.
    fn ring_noted<'a>(rings: &mut Vec<&'a ID3D12Resource>, ring: &'a ID3D12Resource) {
        if !rings.iter().any(|r| r.as_raw() == ring.as_raw()) {
            rings.push(ring);
        }
    }

    /// The records are read by the builds as a shader resource: the ring
    /// moves from what the pass wrote it in (promoted from the common state)
    /// and goes back to it after the builds, so the next pass over it in this
    /// list is promoted again.
    fn rings_to_read(host: &HostList, rings: &[&ID3D12Resource]) {
        for ring in rings {
            // SAFETY: a list being recorded; the ring's buffers are kept by the jobs.
            unsafe {
                host.list.ResourceBarrier(&[crate::host::transition(
                    ring,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )])
            };
        }
    }

    /// The pass over the records on the card, one run of dispatches a top
    /// level (the barrier before it orders them after the title's writes), of
    /// the older modes. A top level whose records have no place on the card
    /// is built as a clone of the veto instead, its cell told so (`vetoed`).
    /// The card ring's buffers dispatched into come back, and whether
    /// anything was recorded.
    fn records_part<'a>(host: &HostList, jobs: &'a [Job], vetoed: &mut [bool], stamped: bool) -> (Vec<&'a ID3D12Resource>, bool) {
        let mut rings: Vec<&ID3D12Resource> = Vec::new();
        let mut patched = false;
        if jobs.iter().any(|j| matches!(j.of, Of::Card { .. })) {
            let pass = HW.get().and_then(|hw| hw.patch.get());
            let stamp = if stamped { stamp_here_keyed(host, CALL_STAMP_HW_TOP, 0) } else { None };
            for (n, job) in jobs.iter().enumerate() {
                let Of::Card { instances, count, ring, patch } = &job.of else { continue };
                // Where the title's records are on the card, now: what its
                // own builder's dispatch before this place reads.
                let runs = card_runs(*count, patch);
                let (Some(runs), Some((root, pso))) = (runs, pass) else {
                    cell_unread(patch.verdict_data, records::UNREAD_NO_COPY);
                    vetoed[n] = true;
                    continue;
                };
                // (Each copy a dispatch reads lives until the list is reset.)
                for run in &runs {
                    host.keep(&run.copy.buffer);
                }
                let binds = card_binds(*instances, *count, patch);
                // SAFETY: a list being recorded; our root signature and
                // pipeline, the table, the card ring's region and the cell
                // kept above (by the job), every copy kept just now.
                unsafe {
                    records::card::dispatched(&host.list, (root, pso), &binds, &runs, |c| c.buffer.GetGPUVirtualAddress());
                }
                patched = true;
                ring_noted(&mut rings, ring);
            }
            if let Some(stamp) = stamp {
                stamp_done(host, stamp);
            }
            rings_to_read(host, &rings);
        }
        (rings, patched)
    }

    /// The decode pass of every bottom level that has one (after the
    /// barrier that orders it after the title's writes of what it
    /// reads), then its ring moved to what the builds read it as, as the
    /// card's ring of records is. The rings moved, and whether anything was
    /// recorded.
    fn decode_part<'a>(host: &HostList, passes: &Passes<'a>, stamped: bool) -> (Vec<&'a ID3D12Resource>, bool) {
        let mut decoded: Vec<&ID3D12Resource> = Vec::new();
        let mut patched = false;
        if let Some(((root, pso), verdicts)) = passes.decode_pass {
            let stamp = if stamped { stamp_here_keyed(host, CALL_STAMP_HW_BOTTOM, 0) } else { None };
            // SAFETY: a list being recorded; our root signature and pipeline,
            // and every buffer the jobs name, kept by `begin`; the cells are ours
            // for the run.
            unsafe { decode::recorded(&host.list, (root, pso), verdicts, &passes.decodes) };
            if let Some(stamp) = stamp {
                stamp_done(host, stamp);
            }
            patched = true;
            for job in &passes.decodes {
                if !decoded.iter().any(|r| r.as_raw() == job.ring.as_raw()) {
                    decoded.push(&job.ring);
                }
            }
            for ring in &decoded {
                // SAFETY: a list being recorded; the ring's buffers are kept by `begin`.
                unsafe {
                    host.list.ResourceBarrier(&[crate::host::transition(
                        ring,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    )])
                };
            }
        }
        (decoded, patched)
    }

    /// The builds of one kind (the bottom levels, or the top levels after a
    /// barrier: a top level may name a bottom level built in the same call),
    /// between a card stamp of the kind's own when they are on, and a
    /// barrier after. `vetoed` top levels are cloned from the veto instead.
    fn builds_part(host: &HostList, list: &ID3D12GraphicsCommandList4, jobs: &[Job], vetoed: &[bool], stamped: bool, kind: usize, bottom: bool) {
        if !jobs.iter().any(|j| j.bottom() == bottom) {
            return;
        }
        let stamp = if stamped { stamp_here_keyed(host, kind, 0) } else { None };
        for (n, job) in jobs.iter().enumerate().filter(|(_, j)| j.bottom() == bottom) {
            // A top level whose records have no place: the veto's.
            if vetoed[n]
                && let Of::Card { patch, .. } = &job.of
            {
                // SAFETY: both structures are memory of ours, kept
                // by the jobs, in the structures' state.
                unsafe { list.CopyRaytracingAccelerationStructure(job.dest, patch.veto_top, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE) };
                continue;
            }
            // A clone of ours (the veto into a top level's slot).
            let Some(inputs) = job.inputs() else {
                if let Of::Clone { source } = job.of {
                    // SAFETY: both structures are memory of ours, kept
                    // by the jobs, in the structures' state.
                    unsafe { list.CopyRaytracingAccelerationStructure(job.dest, source, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE) };
                }
                continue;
            };
            let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: job.dest,
                Inputs: inputs,
                SourceAccelerationStructureData: if job.flags & PERFORM_UPDATE != 0 { job.dest } else { 0 },
                ScratchAccelerationStructureData: job.scratch,
            };
            // SAFETY: pool memory, scratch and records of ours, and host
            // copies refreshed and kept by `begin`; the inputs point into `job`,
            // alive for the call.
            unsafe { list.BuildRaytracingAccelerationStructure(&desc, None) };
        }
        if let Some(stamp) = stamp {
            stamp_done(host, stamp);
        }
        // SAFETY: a list being recorded; a global barrier names no resource.
        unsafe { host.list.ResourceBarrier(&[uav_barrier()]) };
    }

    /// The card ring and the decode ring back in the common state: a read
    /// state is not promoted to a write state again within the same list.
    fn rings_to_common(host: &HostList, rings: &[&ID3D12Resource], decoded: &[&ID3D12Resource]) {
        for ring in rings.iter().chain(decoded) {
            // SAFETY: a list being recorded; the rings' buffers are kept by the jobs.
            unsafe {
                host.list.ResourceBarrier(&[crate::host::transition(
                    ring,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COMMON,
                )])
            };
        }
    }

    /// [`structures_hw`]'s work on the host list in the older modes: the pass
    /// over the records of each top level built on the card first (the
    /// title's own builder wrote them before this place of the list), then
    /// the decode passes, then the builds. Whether
    /// the pass was recorded for any (it sets a root signature and a
    /// pipeline of its own: the title's are set again).
    fn record(host: &HostList, jobs: &[Job]) -> bool {
        let Ok(list) = host.list.cast::<ID3D12GraphicsCommandList4>() else {
            turn_off("the host's command list cannot build structures (no ID3D12GraphicsCommandList4)");
            return false;
        };
        let Some(passes) = begin(host, jobs) else { return false };
        let stamped = crate::host::call_stamps::on();
        // SAFETY: a list being recorded; a global barrier names no resource.
        unsafe { host.list.ResourceBarrier(&[uav_barrier()]) };
        // A top level whose records have no place on the card is built as a
        // clone of the veto instead, its cell told so.
        let mut vetoed = vec![false; jobs.len()];
        let (rings, mut patched) = records_part(host, jobs, &mut vetoed, stamped);
        let (decoded, decode_patched) = decode_part(host, &passes, stamped);
        patched |= decode_patched;
        for (kind, bottom) in [(CALL_STAMP_HW_BOTTOM, true), (CALL_STAMP_HW_TOP, false)] {
            builds_part(host, &list, jobs, &vetoed, stamped, kind, bottom);
        }
        rings_to_common(host, &rings, &decoded);
        patched
    }

    /// [`structures_hw`]'s work on the host list in the native modes, all at
    /// the call's place in the title's list, so no walk runs between its
    /// steps: a global barrier after the title's own writes; the decode pass
    /// of every bottom level that has one, and its ring to the read state; the
    /// bottom builds, a barrier; the leaves' pass; the runs of the title's
    /// records of each card top level worked out (one with none is the
    /// veto's clone, its row item not whole); the seal pass (the bottom items
    /// of this call and the queued let-go items, a barrier, the row items, a
    /// barrier); the records pass of each card top level with the seal bound
    /// and its slot, its ring to the read state; the top builds; the rings
    /// back to the common state.
    ///
    /// Today's order differs in one thing: the records pass runs before the
    /// bottom builds. In the native modes it must come after the seal pass,
    /// which must come after the builds' decode pass (a bottom level is
    /// sealed only once its cell says clean). `queued` are the items of
    /// bottom levels let go since the last call, which go first so that an id
    /// given out again is sealed last. Whether anything was recorded (then
    /// the title's root signature and pipeline are set again).
    ///
    /// Threads: where the list's calls are translated.
    fn record_native(host: &HostList, jobs: &[Job], queued: &[seal::Item]) -> bool {
        let Ok(list) = host.list.cast::<ID3D12GraphicsCommandList4>() else {
            turn_off("the host's command list cannot build structures (no ID3D12GraphicsCommandList4)");
            return false;
        };
        // (`structures_hw` asked `native_ready`: the passes and the seal's
        // memory are made together and never let go.)
        let Some(hw) = HW.get() else { return false };
        let (Some(seal_pass), Some((records_root, records_pso)), Some((seal_buffer, seals))) = (hw.seal.get(), hw.patch_native.get(), super::leaves::seal_memory())
        else {
            return false;
        };
        let Some(passes) = begin(host, jobs) else { return false };
        let stamped = crate::host::call_stamps::on();
        // 1. A global barrier: after the title's own writes.
        // SAFETY: a list being recorded; a global barrier names no resource.
        unsafe { host.list.ResourceBarrier(&[uav_barrier()]) };
        // 2. The decode passes, and the decode ring to the read state.
        let (decoded, mut patched) = decode_part(host, &passes, stamped);
        // 3. The bottom builds, then a barrier.
        let mut vetoed = vec![false; jobs.len()];
        builds_part(host, &list, jobs, &vetoed, stamped, CALL_STAMP_HW_BOTTOM, true);
        // 4. The tables of the title's leaves, filled from the title's
        // structures as in the older modes.
        // With the places asked for, the table of places of each card top
        // level is filled in the same pass: the title's own build of it is
        // done (it is earlier in this list), and its instance nodes are read
        // where the title's builder wrote them.
        let fills: Vec<&super::leaves::Fill> = jobs.iter().filter_map(|j| j.leaves.as_ref()).collect();
        let places: Vec<super::leaves::Places> = if super::places_asked() {
            jobs.iter()
                .filter_map(|j| match &j.of {
                    Of::Card { patch, .. } => Some(super::leaves::Places { slot: patch.slot, dest: patch.start, title_len: patch.len }),
                    _ => None,
                })
                .collect()
        } else {
            Vec::new()
        };
        patched |= super::leaves::record_with(host, &fills, &places);
        // 5. Where the title's records are now, for each card top level. One
        // with no place on the card, or that the pass cannot be bound for, is
        // the veto's clone (its cell told so) and its row item says not whole.
        let slot_ok = |slot: u32| slot < seal::SLOTS && seals != 0 && seals % 4 == 0;
        let runs: Vec<Option<Vec<records::Run<std::sync::Arc<Shadow>>>>> = jobs
            .iter()
            .enumerate()
            .map(|(n, job)| {
                let Of::Card { count, patch, .. } = &job.of else { return None };
                let runs = card_runs(*count, patch).filter(|_| slot_ok(patch.slot));
                if runs.is_none() {
                    cell_unread(patch.verdict_data, records::UNREAD_NO_COPY);
                    vetoed[n] = true;
                }
                runs
            })
            .collect();
        // 6. The seal pass: the bottom items (let go since the last call
        // first, then this call's builds and updates), a barrier, the row
        // items, a barrier. No walk reads a slot word between them.
        let mut items: Vec<seal::Item> = queued.to_vec();
        items.extend(jobs.iter().filter(|j| j.bottom()).filter_map(|j| j.seal));
        for (n, job) in jobs.iter().enumerate().filter(|(_, j)| !j.bottom()) {
            match (&job.of, job.seal) {
                // (A card top level is whole unless its records had no place.)
                (Of::Card { patch, .. }, _) => items.push(seal::Item::Row { slot: patch.slot, whole: !vetoed[n], start: patch.start, frame: patch.frame }),
                (_, Some(item)) => items.push(item),
                (_, None) => {}
            }
        }
        patched |= seal::card::record(host, (&seal_pass.0, &seal_pass.1), (&seal_buffer, seals), decode::verdicts_va(), &items);
        // 7. The records pass of each card top level, with the seal bound and
        // its slot; the card ring to the read state.
        let mut rings: Vec<&ID3D12Resource> = Vec::new();
        if runs.iter().any(Option::is_some) {
            host.keep(&seal_buffer);
            let stamp = if stamped { stamp_here_keyed(host, CALL_STAMP_HW_TOP, 0) } else { None };
            for (n, job) in jobs.iter().enumerate() {
                let (Of::Card { instances, count, ring, patch }, Some(runs)) = (&job.of, &runs[n]) else { continue };
                // (Each copy a dispatch reads lives until the list is reset.)
                for run in runs {
                    host.keep(&run.copy.buffer);
                }
                let binds = card_binds(*instances, *count, patch);
                let native = records::card::NativeBinds { seals, slot: patch.slot };
                // SAFETY: a list being recorded; our root signature and
                // pipeline, the table, the card ring's region and the cell
                // kept by the job, every copy kept just now, the seal's
                // buffer kept above.
                let recorded = unsafe {
                    records::card::dispatched_native(&host.list, (records_root, records_pso), &binds, &native, runs, |c| c.buffer.GetGPUVirtualAddress())
                };
                if !recorded {
                    // (Cannot be: `slot_ok` held. The clone of the veto stands.)
                    cell_unread(patch.verdict_data, records::UNREAD_NO_COPY);
                    vetoed[n] = true;
                    continue;
                }
                patched = true;
                ring_noted(&mut rings, ring);
            }
            if let Some(stamp) = stamp {
                stamp_done(host, stamp);
            }
            rings_to_read(host, &rings);
        }
        // 8. The top builds, or the veto's clone, then a barrier.
        builds_part(host, &list, jobs, &vetoed, stamped, CALL_STAMP_HW_TOP, false);
        // 9. The rings back to the common state.
        rings_to_common(host, &rings, &decoded);
        patched
    }
}

#[cfg(windows)]
pub use mirror::{rt_bottom_said, rt_top_said, structure_copied_hw, structures_built_hw, structures_static_hw};

/// The bottom levels of ours, built, updated, unpacked statics built and
/// built again from the queue, and moved or cloned with the title's copies,
/// and the top levels of ours built into their slots, on the title's
/// recording threads, as the interposer hands each call over.
///
/// Every refusal leaves nothing of ours at the title's address: what stood
/// there is let go (its memory free again [`HOLD`] frames later), so a top
/// level never names a structure of ours that is stale or was not built.
/// Ours is put in the map only once its build is placed, sized and has its
/// memory, and taken out again if the list records nowhere. A top level of
/// the title's that cannot be mirrored whole still gets one build into its
/// slot: the veto's, which settles nothing.
#[cfg(windows)]
mod mirror {
    use std::ffi::c_void;
    use std::sync::atomic::Ordering::Relaxed;

    use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

    use super::card::{
        CARD_BUILT, CardPatch, Job, Of, card_instance_space, card_path, cell_table, cell_unread, clone_hw, growing, instance_space, job_space, place, pool_buffer, scratch,
        seal_hw, sizes_bottom, sizes_top, slot, slot_bytes, structure_free, structure_memory, structures_hw, verdict_cell, veto_job, veto_parts, working,
        write_table,
    };
    use super::records::UNREAD_UNRECORDED;
    use super::seal;
    use super::{
        ALLOW_UPDATE, BottomBuild, bottom_item, carried_seal, moved_item, Entry, GeometryDesc, HOLD, INSTANCE_BYTES, KeptIndices, MIRRORED, Mirror, Over, PERFORM_UPDATE, Patched, RETRIES_A_CALL, Refused, Reuse, Signature,
        StaticBuild, TOP_FLAGS, Tally, TopAs, TopBuild, TopTally, bottom_how, guides, kept_title_len, mirror, mirrored_said, mode, named_from_after, native, on, patch_instances,
        kept_after, kept_checks, planned, range_unwritten, sizes_kept, records_in_upload, reusable, top_as, top_asked, topped_said, untouched_since,
    };
    use super::decode;
    use super::leaves::{self, Fill, NOT_TRIANGLES, ONCE, leaves_hw, table_free, table_memory};
    use super::missing_trace::{self, Kind};

    // Direct3D's copy modes the title's copies name.
    const COPY_CLONE: i32 = 0;
    const COPY_COMPACT: i32 = 1;

    /// One bottom level of ours to be built for the title's at `dest`.
    #[derive(Clone, Copy)]
    struct Want<'a> {
        dest: u64,
        source: u64,
        title_len: u64,
        flags: u32,
        geometries: Result<&'a [GeometryDesc], Refused>,
        static_: bool,
        /// Taken from the retry queue: no build of the title's orders it
        /// ahead of the top levels that name it ([`Entry::named_from`]).
        retried: bool,
    }

    /// Lets go of every structure of ours in `gone`, and of its table of
    /// leaves with it. In the native modes the seal's id of each goes too: a
    /// seal item that sets its word to generation 0 (taking back the slots
    /// that named it) is queued for the next call's pass, and the id is free
    /// again [`HOLD`] frames on, as its memory is. (Called with the mirror
    /// unlocked: it is taken here, once, in the native modes alone.)
    fn let_go(gone: impl IntoIterator<Item = Entry>) {
        let sealing = native(mode());
        let gone: Vec<Entry> = gone.into_iter().collect();
        if sealing {
            mirror().gone_items(&gone, sealing, crate::frame::current());
        }
        for entry in gone {
            leaves::freed(
                entry,
                |alloc| {
                    structure_free(alloc);
                },
                table_free,
            );
        }
    }

    /// The table of leaves of ours at the title's `dest` filled again from
    /// the title's structure there, by a pass recorded into `list` after the
    /// title's copy that put it there (a compaction moved ours, a clone made
    /// it): one is made for ours that has none, or a larger one for ours
    /// whose table is too small. Nothing for ours that is not triangles.
    fn refill(list: *const c_void, dest: u64) {
        let fill = {
            let mut m = mirror();
            let Some(entry) = m.map.get_mut(dest) else { return };
            // (No walk of this mode reads a table: none is made.)
            if !guides(mode()) {
                return;
            }
            // (a geometry that asks its any-hit code once: no table, the
            // walks only bound it, `leaves::once`)
            if leaves::once_signed(&entry.signature) {
                leaves::count(ONCE, 1);
                return;
            }
            let Some(layout) = leaves::layout_signed(&entry.signature) else {
                leaves::count(NOT_TRIANGLES, 1);
                return;
            };
            let kept = leaves::reuse(entry.leaves, false, Some(layout.bytes()));
            if let Some(gone) = kept.free {
                table_free(gone);
            }
            entry.leaves = kept.keep.or_else(|| table_memory(layout.bytes()));
            entry.leaves.map(|table| Fill { table, dest, title_len: entry.title_len, layout })
        };
        if let Some(fill) = fill {
            leaves_hw(list, vec![fill]);
        }
    }

    /// Ours at the title's address `start` let go (the title's structure
    /// there is gone or something else is there now); whether one was.
    fn drop_at(start: u64) -> bool {
        let gone = mirror().map.remove(start);
        let was = gone.is_some();
        // (With the trace on: noted as dropped, by its address.)
        if let Some(entry) = gone.as_ref() {
            missing_trace::note(Kind::Gone, missing_trace::Gone::Dropped as u32, start, entry.title_len, 0, 0);
        }
        let_go(gone);
        was
    }

    /// Room for `need` bytes made, once no more pool memory can come: ours
    /// that no top level named for [`super::HOLD`] frames let go, built ones
    /// first. (Free again that much later, so the build that found no room
    /// is still refused.)
    fn make_room(frame: u64, need: u64) {
        let gone = {
            let mut m = mirror();
            let gone = m.map.evict(frame, need);
            // (A slot whose table may name one let go is not traced until a
            // build into it is recorded: its verdict may not be in yet.)
            let named_by = gone.iter().fold(0u16, |bits, e| bits | e.named_by);
            if m.slots.stale(named_by) != 0 {
                publish(&mut m, frame);
            }
            gone
        };
        // (Nothing to let go: every structure was named by a top level in
        // the last HOLD frames, or by a table built on the card whose
        // verdict is not in yet.)
        if gone.is_empty() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    need,
                    "host ray tracing: no structure of ours could be let go for room: every one was named by a top level in the last {} frames; builds that find no room are refused",
                    super::HOLD
                )
            });
        }
        MIRRORED.evicted.fetch_add(gone.len() as u64, Relaxed);
        let_go(gone);
    }

    /// The job that builds ours for `want`, and how it is built over what
    /// stood there; ours is in the map from now on. Or why not, and nothing
    /// of ours is left at `dest` (the reason noted there for the veto's
    /// causes, `StructureMap::refused`).
    fn bottom_job(want: &Want<'_>) -> Result<(Job, Over), Refused> {
        if want.dest == 0 {
            return Err(Refused::Unread);
        }
        // What of ours stood there is taken out: whatever becomes of this
        // build, the title's structure there is replaced.
        let frame = crate::frame::current();
        let held = {
            let mut m = mirror();
            let held = m.map.remove(want.dest);
            // (An update over itself keeps the extent ours has there: keyed
            // by the fresh build's size it would reach over the structures
            // packed behind it.)
            let len = kept_title_len(held.as_ref(), want.flags, want.dest, want.source, want.title_len);
            if want.flags & PERFORM_UPDATE != 0 && held.is_none() {
                MIRRORED.over_nothing.fetch_add(1, Relaxed);
            }
            // (The title builds or unpacks over builds still waiting: they
            // are gone. A retried one is the waiting build itself, already
            // taken from the queue.)
            if !want.retried {
                m.retry.forget_overlapping(want.dest, len);
            }
            // (A top level's slot whose address this is holds what is no
            // longer there: not traced from now on. Those whose top level
            // named ours here name old geometry, or bound it by old boxes:
            // not traced until a build into them is recorded.)
            let spoiled = m.slots.spoil(want.dest, len);
            let marked = held.as_ref().map_or(0, |e| m.slots.stale(e.named_by));
            if spoiled + marked != 0 {
                publish(&mut m, frame);
            }
            // The slots built on the card that name the new one: those that
            // named the one it replaces (its build is the same structure
            // again), else every one, until a verdict says which.
            let card = m.slots.card_mask();
            let carried = held.as_ref().map_or(card, |e| e.named_by & card);
            (held, carried, len)
        };
        let (held, carried, len) = held;
        let want = &Want { title_len: len, ..*want };
        let (job, entry, over) = match made(want, held, frame) {
            Ok(got) => got,
            Err(why) => {
                mirror().map.refused(want.dest, why);
                return Err(why);
            }
        };
        // Noted only now that it is to be built (what it overlapped is gone,
        // and the slots that named that are not traced until built again).
        let kept = {
            let mut m = mirror();
            let mut entry = entry;
            entry.named_by |= carried;
            let kept = m.map.insert(want.dest, entry);
            // (Not kept: refused for room, as the caller counts it.)
            if kept.is_err() {
                m.map.refused(want.dest, Refused::NoRoom);
            }
            let named_by = kept.as_ref().map_or(0, |dropped| dropped.iter().fold(0u16, |bits, e| bits | e.named_by));
            if m.slots.stale(named_by) != 0 {
                publish(&mut m, frame);
            }
            kept
        };
        match kept {
            Ok(dropped) => {
                let_go(dropped);
                Ok((job, over))
            }
            // (The map is full or the title's length does not read.)
            Err(entry) => {
                let_go([entry]);
                Err(Refused::NoRoom)
            }
        }
    }

    /// [`built`], and in the native modes the seal's id and generation of
    /// what it built ([`Mirror::seal_built`]): the replaced entry's id
    /// (taken out of it first, so that whatever lets go of it lets go of no
    /// id), the same generation for an update in place and the next for any
    /// other build, else a new id; the entry carries them and the job the
    /// bottom item that seals it once its decode cell says clean. A refusal
    /// gives the replaced entry's id back. No id left: never sealed, its
    /// records read as not ours.
    fn made(want: &Want<'_>, held: Option<Entry>, frame: u64) -> Result<(Job, Entry, Over), Refused> {
        let sealing = native(mode());
        let mut held = held;
        let carried = carried_seal(&mut held, sealing);
        match built(want, held, frame) {
            Ok((mut job, mut entry, over)) if sealing => {
                let (id, generation) = mirror().seal_built(carried, over == Over::Update, frame);
                entry.seal = id;
                entry.generation = generation;
                let cell = match &job.of {
                    Of::Bottom(p) => p.cell,
                    _ => None,
                };
                job.seal = bottom_item(id, generation, cell);
                Ok((job, entry, over))
            }
            Ok(got) => Ok(got),
            Err(why) => {
                if let Some((id, _)) = carried {
                    mirror().seal_gone(id, frame);
                }
                Err(why)
            }
        }
    }

    /// [`bottom_job`]'s build: planned with the host copies of what it
    /// reads (`crate::shadow::find_any`, which makes the copy of a buffer on
    /// first use), placed, sized by DXR, its memory (ours that stood there,
    /// when it is updated or still fits; else new) and scratch. `held` is
    /// taken: kept in what is built, or let go.
    fn built(want: &Want<'_>, held: Option<Entry>, frame: u64) -> Result<(Job, Entry, Over), Refused> {
        // (A refusal lets go of what stood there.)
        let refuse = |held: Option<Entry>, why: Refused| -> Result<(Job, Entry, Over), Refused> {
            let_go(held);
            Err(why)
        };
        let geometries = match want.geometries {
            Ok(g) => g,
            Err(why) => return refuse(held, why),
        };
        // (With the trace on, the first bottom levels of the title's
        // compressed geometry are said, decoded on the CPU.)
        missing_trace::compressed(want.dest, want.title_len, geometries);
        // Planned (a cluster stream's header read through the fault-safe
        // reader) and placed, with the decode pass's part of it.
        // Update or build is decided first, from the descriptions alone
        // (it reads no title memory): an update of ours of the same shape
        // has the same indices checked and the same sizes, unless the title
        // wrote them since.
        let signature = Signature::of(geometries);
        let (mut over, mut flags) = bottom_how(held.as_ref(), &signature, want.flags, want.dest, want.source);
        // `VICTORY_RT_UNCHANGED_UPDATES=1` (read once, off by default): an
        // update of ours whose indices the title has not written since the
        // CPU read and checked them is planned from that check, and its
        // sizes are the ones DXR gave the structure it updates. The card's
        // decode pass is still recorded and its verdict still read: it is
        // the backstop for bytes that change after the builder's call.
        // Measured: nothing yet (the check is 2.36 to 3.69 ms a frame of
        // the title's threads in the RTX ON log of the plan this is from).
        let keeping = crate::asked_for!("VICTORY_RT_UNCHANGED_UPDATES");
        let before = kept_checks(over, held.as_ref(), keeping && decode::marked(want.dest), keeping);
        // Whether the title memory a kept check read is as it was: no page
        // of it written since the asking taken after that read (the title's
        // writes, and what shaders wrote and landed there, both reach the
        // journal), no shader of a submission not yet copied back declared
        // to write it, and none landed in a frame since.
        let mut unwritten = |k: &KeptIndices, copy: &std::sync::Arc<crate::shadow::Shadow>| -> bool {
            let (from, to) = (k.range.0 as usize, k.range.0.saturating_add(k.range.1) as usize);
            if from >= to {
                return false;
            }
            range_unwritten(k.asked, copy.writes_pending_in(from, to), crate::watch::landed_lately(from, to - from, frame.saturating_sub(k.frame).saturating_add(1)), || {
                crate::watch::writes(from, to, true)
            })
        };
        // The askings a geometry read now is kept with, taken BEFORE the
        // reads: a number `writes` returned is already allocated, so every
        // later write of those pages is noted above it, and one made between
        // the read and a later asking can never be mistaken for older. (One
        // per geometry with indices; a reused geometry keeps its old one.)
        let askings: Vec<u64> = if keeping && flags & ALLOW_UPDATE != 0 {
            geometries
                .iter()
                .map(|g| match g.indices {
                    0 => 0,
                    at => crate::watch::writes(at as usize, (at as usize).saturating_add(1), true).map_or(0, |(now, _)| now),
                })
                .collect()
        } else {
            Vec::new()
        };
        let reuse = before.map(|kept| Reuse { kept, unwritten: &mut unwritten });
        let geoms = match planned(geometries, crate::shadow::find_any, crate::memory::read_title_memory, reuse) {
            Ok(g) => g,
            Err(why) => return refuse(held, why),
        };
        // The checks this build leaves for the next update of it, with the
        // askings taken before the reads. Only for a structure that can be
        // updated.
        let kept_now = if keeping && flags & ALLOW_UPDATE != 0 {
            let kept = kept_after(&geoms, before, frame, &askings);
            decode::count(decode::KEPT, geoms.iter().filter(|g| g.reused).count() as u64);
            kept
        } else {
            super::Kept::default()
        };
        let placement = match place(geoms, want.dest, frame) {
            Ok(p) => p,
            Err(why) => return refuse(held, why),
        };
        // (No extent of the title's to key ours by: after the geometry, so
        // a refusal says the geometry's reason first.)
        if want.title_len == 0 {
            return refuse(held, Refused::Unread);
        }
        // DXR's sizes of the build (an update's are its structure's: the
        // same shape and flags, which `bottom_how` held against ours, so
        // the driver is not asked again).
        let sizes = match sizes_kept(over, held.as_ref(), keeping) {
            Some(sizes) => {
                decode::count(decode::KEPT_SIZES, 1);
                sizes
            }
            None => match sizes_bottom(&placement.descs, flags & !PERFORM_UPDATE) {
                Some(sizes) => sizes,
                None => return refuse(held, Refused::NoRoom),
            },
        };
        // The memory: ours that stood there while it holds the build, else
        // new. (An update's always does, its shape being the same; one that
        // would not is built anew in new memory, never past ours.) Never a
        // retried static's whose own build may not have run yet (before its
        // `Entry::named_from`): no build of the title's orders that build,
        // so an update would read memory that is not a built structure, and
        // a build there could be written over by that one when it runs. It
        // is built anew in new memory, and held back from the top levels as
        // one moved. Ours not yet named otherwise is reused: its build was
        // recorded right after the title's last build of this structure,
        // which the title orders ahead of its build now (`reusable`), where
        // before such memory was never reused, and a bottom level the title
        // builds every frame moved, and was held back, at every build.
        let reused = reusable(held.as_ref(), want.retried, frame, sizes.result);
        if over == Over::Update && reused.is_none() {
            over = Over::Rebuild;
            flags &= !PERFORM_UPDATE;
        }
        // Named only once its build has surely run, for one retried or moved
        // to new memory from ours that stood there, and not before the
        // memory it reuses was to be named (`Entry::named_from`): a top level
        // recorded meanwhile on another thread may find only that one's
        // build there, so naming still waits the whole hold after the move.
        let moved = held.is_some() && reused.is_none();
        let kept = reused.and(held.as_ref().map(|e| e.named_from));
        let mut named_from = named_from_after(want.retried, moved, kept, frame);
        // (At an address the decode pass found wrong before, not named until
        // its own verdict is read, `HOLD` frames on, and one more for a frame
        // that moves on mid-call: one whose verdict says anything is let go
        // before any top level names it, `decode::Marks`.)
        let cell = placement.cell;
        if cell.is_some_and(|c| c.held) {
            named_from = named_from.max(frame.saturating_add(HOLD + 1));
            decode::count(decode::HELD, 1);
        }
        // (A retried static's memory reused before its frame: never, by
        // `reusable`; carried all the same so its build is never built over
        // early whatever that rule becomes.)
        let retried = want.retried || (reused.is_some() && held.as_ref().is_some_and(|e| e.retried && frame < e.named_from));
        // The table of leaves of ours that stood there goes with its memory
        // when that is reused (kept, filled again, or let go below); with
        // ours let go otherwise.
        let held_table = reused.and(held.as_ref().and_then(|e| e.leaves));
        let (alloc, pool) = match reused {
            Some(alloc) => match pool_buffer(alloc.pool) {
                Some(pool) => (alloc, pool),
                None => return refuse(held, Refused::NoRoom),
            },
            None => {
                let_go(held);
                match structure_memory(sizes.result) {
                    Ok(got) => got,
                    Err(why) => {
                        // (No more memory can come: room for the next one.)
                        if !growing() {
                            make_room(frame, sizes.result);
                        }
                        MIRRORED.short_pool.fetch_add(1, Relaxed);
                        return Err(why);
                    }
                }
            }
        };
        // Scratch of this frame's region, an update's own size for one.
        let need = if over == Over::Update { sizes.update_scratch } else { sizes.scratch };
        let (scratch_va, scratch_buffer) = match scratch(need) {
            Ok(got) => got,
            Err(why) => {
                MIRRORED.short_scratch.fetch_add(1, Relaxed);
                structure_free(alloc);
                if let Some(table) = held_table {
                    table_free(table);
                }
                return Err(why);
            }
        };
        // Its table of the title's leaves: an update's kept as it is (a refit
        // moves no leaf), any other build's filled by the pass after it, in
        // the table that stood with the memory while it holds the layout,
        // else in a new one. None for a bottom level that can have none, or
        // with no room for it.
        // (None in a mode whose walks read no table, `guides`: ours keeps
        // no table, and its instances carry NO_LEAVES.)
        // (None too for a geometry that asks its any-hit code once,
        // `leaves::once`: the walks only bound it.)
        let guided = guides(mode());
        let once = guided && leaves::once(geometries);
        let layout = leaves::layout(geometries).filter(|_| guided && !once);
        if once {
            leaves::count(ONCE, 1);
        } else if guided && layout.is_none() {
            leaves::count(NOT_TRIANGLES, 1);
        }
        let kept = leaves::reuse(held_table, over == Over::Update, layout.as_ref().map(leaves::Layout::bytes));
        if let Some(gone) = kept.free {
            table_free(gone);
        }
        let table = match (kept.fill, &layout) {
            (true, Some(layout)) => kept.keep.or_else(|| table_memory(layout.bytes())),
            _ => kept.keep,
        };
        let fill = match (kept.fill, table, layout) {
            (true, Some(table), Some(layout)) => Some(Fill { table, dest: want.dest, title_len: want.title_len, layout }),
            _ => None,
        };
        let job = Job { dest: alloc.va, flags, scratch: scratch_va, of: Of::Bottom(placement), keep: vec![pool, scratch_buffer], leaves: fill, seal: None };
        let mut entry = Entry::new(want.title_len, alloc, signature, flags, frame, want.static_);
        entry.named_from = named_from;
        entry.retried = retried;
        entry.leaves = table;
        entry.sizes = Some(sizes);
        entry.checked = kept_now;
        // (The build its verdict cell is of, which the verdict names.)
        entry.decoded_in = cell.map(|_| (want.dest, frame));
        Ok((job, entry, over))
    }

    /// Up to [`RETRIES_A_CALL`] statics refused for room tried again, the
    /// oldest first, into `jobs` (and `noted`, by title address with what
    /// they are built of). Each is planned again: one whose copy is gone,
    /// or refused for anything but room, is lost for good; one that still
    /// finds no room goes back to the front.
    fn retries(tally: &mut Tally, jobs: &mut Vec<Job>, noted: &mut Vec<(u64, Option<StaticBuild>)>) {
        let taken = mirror().retry.take(RETRIES_A_CALL);
        if taken.is_empty() {
            return;
        }
        let mut back = Vec::new();
        for build in taken {
            let want = Want {
                dest: build.dest,
                source: 0,
                title_len: build.title_len,
                flags: build.flags,
                geometries: Ok(&build.geometries),
                static_: true,
                retried: true,
            };
            let made = bottom_job(&want);
            missing_trace::note(Kind::Retry, missing_trace::ours_detail(made.as_ref().err().copied()), build.dest, build.title_len, 0, 0);
            match made {
                Ok((job, _)) => {
                    tally.retried += 1;
                    jobs.push(job);
                    noted.push((build.dest, Some(build)));
                }
                Err(Refused::NoRoom) => back.push(build),
                Err(why) => {
                    tally.refused(why);
                    tally.lost += 1;
                }
            }
        }
        if !back.is_empty() {
            let mut m = mirror();
            let before = m.retry.lost();
            m.retry.give_back(back);
            tally.lost += m.retry.lost() - before;
        }
    }

    /// `builds` waiting for room again (the list they were to be built in
    /// records nowhere, or they found none); those past the most kept are
    /// counted lost.
    fn wait(tally: &mut Tally, builds: impl IntoIterator<Item = StaticBuild>) {
        let mut m = mirror();
        for build in builds {
            if !m.retry.push(build) {
                tally.lost += 1;
            }
        }
    }

    /// `jobs` recorded into title list `list`, and the counts of the call
    /// added (`tally` of its bottom levels, `topped` of its top levels). If
    /// the list records nowhere, ours noted for the bottom levels are taken
    /// out again and the statics among them wait for another try. The top
    /// levels' `slots` are noted as built into, or not (then they are not
    /// traced until a build into them is), and the slot table is written
    /// where that changed it.
    fn record(list: *const c_void, jobs: Vec<Job>, noted: Vec<(u64, Option<StaticBuild>)>, mut tally: Tally, slots: Vec<(usize, bool, bool)>, topped: TopTally) {
        let bottoms = jobs.iter().filter(|j| matches!(j.of, Of::Bottom(_))).count() as u64;
        // The cells of the top levels built on the card, before the jobs go
        // into the list's work: a list that records nowhere says so in them
        // (else each would be read later as a pass that never ran, and
        // counted a second time, as not recorded here).
        let cells: Vec<usize> = jobs.iter().filter_map(|j| if let Of::Card { patch, .. } = &j.of { Some(patch.verdict_data) } else { None }).collect();
        let recorded = jobs.is_empty() || structures_hw(list, jobs);
        if !recorded {
            for data in cells {
                cell_unread(data, UNREAD_UNRECORDED);
            }
            let mut statics = Vec::new();
            for (dest, build) in noted {
                drop_at(dest);
                // (Counted refused for room: so said by the veto's causes.)
                mirror().map.refused(dest, Refused::NoRoom);
                statics.extend(build);
            }
            tally.unrecorded(bottoms);
            wait(&mut tally, statics);
        }
        tally.add();
        topped.add(recorded);
        if slots.is_empty() {
            return;
        }
        let frame = crate::frame::current();
        let mut m = mirror();
        for (slot, whole, card) in slots {
            if recorded {
                m.slots.recorded(slot, frame, whole, card);
            } else {
                m.slots.unrecorded(slot);
            }
        }
        publish(&mut m, frame);
    }

    /// The slot table written again as of `frame` where a row changed (a
    /// slot tied, spoiled, trusted after its hold, or built too long ago to
    /// be traced: [`super::TopSlots::table`]), with the mirror locked as
    /// `m`. Not written until the table is made; then written whole.
    fn publish(m: &mut Mirror, frame: u64) {
        // (The native modes' rows say where a top level may be looked for;
        // the card's own word of each slot, the seal, says whether it may be
        // traced: `TopSlots::table_native`.)
        let sealed = native(mode());
        let now = if sealed { m.slots.table_native(frame) } else { m.slots.table(frame) };
        if now != m.table && write_table(&now, &m.table) {
            m.table = now;
        }
        // (Whether a traced row holds a whole build: it changes with what is
        // built into a slot as well as with the rows.)
        let assisting = m.table == now && if sealed { m.slots.assisting_native(frame) } else { m.slots.assisting(frame) };
        super::ASSISTING.store(assisting, Relaxed);
        // (And whether a slot's row was left out of what is written, for its
        // veto or a pending verdict,
        // for the stats line. No row is left out in the native modes: the
        // seal decides.)
        let left_out = !sealed && m.table == now && m.slots.rows_left_out(frame) != 0;
        super::ROWS_LEFT_OUT.store(left_out, Relaxed);
    }

    /// [`publish`] as of this frame, first thing in every call: a slot
    /// built too long ago stops being traced before any memory of ours its
    /// top level names can be let go and taken again in the call. First,
    /// the bottom levels the decode pass found something wrong in
    /// ([`decode::flagged`]) are let go: the build the verdict was of,
    /// wherever a compaction moved it or a clone copied it, and every later
    /// build at its address ([`StructureMap::take_decoded`]; the address is
    /// marked, and its builds from now on are held back until their own
    /// verdict is read, `decode::Marks`), the slots that named them not
    /// traced until built again, the cause noted as [`Refused::Stream`].
    ///
    /// What the pass wrote for them was walked till now, a triangle of
    /// vertex 0 alone where anything was wrong: memory-safe, but not the
    /// title's, and a hole the title's structure has not, so a walk could
    /// have ended at a miss (or taken a bound) where the title's would hit.
    /// That window is only open for bytes that changed after the builder's
    /// call: at the call, every triangle is checked on the CPU and a stream
    /// with any wrong is refused (`geometry_plan`), and once an address is
    /// marked none of its builds is named before its verdict.
    fn slots_now() {
        let frame = crate::frame::current();
        let flagged = decode::flagged();
        let mut said = Vec::new();
        let gone: Vec<Entry> = {
            let mut m = mirror();
            let mut gone = Vec::new();
            for f in &flagged {
                let taken = m.map.take_decoded(f.dest, f.frame);
                if taken.is_empty() {
                    continue;
                }
                // (Each address one was held for is noted for the veto's
                // causes: nothing of ours is there now.)
                for (start, entry) in taken {
                    m.map.refused(start, Refused::Stream);
                    gone.push(entry);
                }
                said.push(*f);
            }
            let named_by = gone.iter().fold(0u16, |bits, e| bits | e.named_by);
            m.slots.stale(named_by);
            publish(&mut m, frame);
            gone
        };
        // (Said, counted and let go outside the mirror's lock.)
        for f in &said {
            tracing::debug!(
                "host ray tracing: the decode pass found the bottom level at {:#x} built in frame {} wrong ({:#x}): let go, with what it went into and the builds there since",
                f.dest,
                f.frame,
                f.bits
            );
        }
        decode::count(decode::FLAGGED, gone.len() as u64);
        MIRRORED.refused[Refused::Stream.index()].fetch_add(gone.len() as u64, Relaxed);
        let_go(gone);
    }

    /// One top level of ours for the title's `top` built in `frame`: its
    /// slot, the job that builds it there, and what it is built as (the
    /// whole of it, or the veto alone). Ours that stood at its address (the
    /// title has had bottom levels in that memory) are let go first, and
    /// statics waiting there forgotten. Err(None): no slot is free (nothing
    /// is built; no walk finds it in the table); Err(Some(slot)): not even
    /// the veto could be had for its slot.
    fn top_job(top: &TopBuild, frame: u64) -> Result<(usize, Job, TopAs), Option<usize>> {
        let len = top.title_len.max(1);
        let (tie, gone) = {
            let mut m = mirror();
            let gone = m.map.take_overlapping(top.dest, top.dest.saturating_add(len));
            m.retry.forget_overlapping(top.dest, len);
            // Other slots whose top level stood in this memory hold what the
            // title no longer has: not traced from now on, so a walk of this
            // one never matches an older row (the walks keep the first row
            // that holds their node). Slots whose top level named ours just
            // taken out name what is gone: not traced until built again.
            let named_by = gone.iter().fold(0u16, |bits, e| bits | e.named_by);
            let changed = m.slots.spoil_others(top.dest, len) + m.slots.stale(named_by);
            let tie = m.slots.tie(top.dest, top.title_len, frame);
            if changed != 0 {
                publish(&mut m, frame);
            }
            (tie, gone)
        };
        let_go(gone);
        let tie = tie.ok_or(None)?;
        let Some((dest, slots)) = slot(tie.slot) else { return Err(Some(tie.slot)) };
        // The whole of it, when its records read and every bottom level they
        // name that can be hit is ours; records that lie outside the list's
        // upload memory are read on the card instead, each that names none
        // of ours becoming the veto's (what became of them comes later).
        let (as_, job) = match top_asked(top) {
            Err(why) => (TopAs::Veto(why), None),
            Ok((at, count)) => match whole(at, count, frame, tie.slot, dest, &slots) {
                Ok((job, patched)) => (top_as(Ok(count), Some(patched)), Some(job)),
                Err(Refused::NotInUpload) => match on_card(at, count, frame, tie.slot, top.dest, top.title_len, dest, &slots) {
                    Ok(job) => (TopAs::Card(count), Some(job)),
                    Err(why) => {
                        // Said once, with what the upload memory answered, so
                        // a run shows why the world's top levels are not
                        // built from their records.
                        static SAID: std::sync::Once = std::sync::Once::new();
                        SAID.call_once(|| {
                            tracing::warn!(
                                "host ray tracing: a top level's {count} records at {at:#x} are not in the list's upload memory (its allocation there: {:x?}) and cannot be built on the card ({}); it is built as the veto",
                                crate::upload::block(at as usize),
                                why.name()
                            )
                        });
                        (TopAs::Veto(why), None)
                    }
                },
                Err(why) => (TopAs::Veto(why), None),
            },
        };
        // Else the veto into its slot: one build for every one of the title's.
        let mut job = match (as_, job) {
            (TopAs::Whole(_) | TopAs::Card(_), Some(job)) => job,
            _ => veto_job(dest, slots).ok_or(Some(tie.slot))?,
        };
        // The slot's row item for the seal (native modes). A top level built
        // from records in upload memory, or the veto's clone, is never traced
        // in those modes: its row says not whole. One built on the card from
        // its records there is the only one the walks trace; its row is made
        // where its records pass is recorded, from its `CardPatch` (whole
        // unless the records had no place, `card::record_native`).
        if native(mode()) && !matches!(job.of, Of::Card { .. }) {
            job.seal = Some(seal::Item::Row { slot: tie.slot as u32, whole: false, start: top.dest, frame: frame as u32 });
        }
        Ok((tie.slot, job, as_))
    }

    /// The build of a top level of ours into slot `slot` at `dest` (kept
    /// with `slots`) from the title's `count` records at `at`, in `frame`: DXR's
    /// sizes, which a slot holds, scratch, and room in this frame's region
    /// of the instance ring, which the records are patched into in one move
    /// ([`patch_instances`], each bottom level named swapped for ours, its
    /// use noted as of `frame`). What patching found comes back with it.
    ///
    /// The records are read where they lie, and only when the list's upload
    /// memory holds them whole: the title's CPU wrote them there before it
    /// recorded the build, as `crate::memory`'s scan of the same memory
    /// assumes, so they are what the title's build reads. Records anywhere
    /// else are refused here ([`Refused::NotInUpload`]): shaders of a list not
    /// yet submitted, or the title's CPU after the call, may still write
    /// them, and records older than the title's would bound a walk past a
    /// hit it has now. Those are read on the card, at the build's place in
    /// the list ([`on_card`]).
    fn whole(at: u64, count: u32, frame: u64, slot: usize, dest: u64, slots: &ID3D12Resource) -> Result<(Job, Patched), Refused> {
        let bytes = count as usize * INSTANCE_BYTES;
        // (`top_asked` checked that the records end inside the address space.)
        records_in_upload(at, bytes as u64, crate::upload::block(at as usize))?;
        // DXR's sizes (a slot holds the most a top level may take), scratch,
        // and the records' room.
        let sizes = sizes_top(count, TOP_FLAGS).ok_or(Refused::NoRoom)?;
        if sizes.result > slot_bytes() {
            return Err(Refused::NoRoom);
        }
        let (scratch_va, scratch_buffer) = scratch(sizes.scratch)?;
        let space = instance_space(count)?;
        // The one move, with the map locked for the lookups.
        let (patched, found) = {
            let mut m = mirror();
            // SAFETY: an allocation of the list's upload memory that holds
            // the `bytes` from `at` (its arena stays mapped for the process's
            // life), written by the title before the build call.
            let src: &[u8] = unsafe { std::slice::from_raw_parts(at as *const u8, bytes) };
            let patched = patch_instances(src, space.records, |structure| m.map.named(structure, frame, slot));
            // (With the trace on: the records' targets we have none for,
            // as the map stood for the lookups.)
            let found = if patched.missing_active != 0 && missing_trace::wanted() { missing_trace::targets(&m, src, at, frame) } else { Vec::new() };
            (patched, found)
        };
        // (Said with the mirror let go: memory's locks are asked.)
        if !found.is_empty() {
            missing_trace::said(found, "in upload memory, as patched");
        }
        let job = Job {
            dest,
            flags: TOP_FLAGS,
            scratch: scratch_va,
            of: Of::Top { instances: space.va, count },
            keep: vec![slots.clone(), space.buffer, scratch_buffer],
            leaves: None,
            seal: None,
        };
        Ok((job, patched))
    }

    /// The lookup table of ours as last written for a top level built on the
    /// card, kept while the map says the same thing in the same frame (each
    /// top level of a frame would otherwise write its own, a few tens of KB
    /// to some MB of the upload ring, and sort the refused again).
    struct CardTable {
        frame: u64,
        generation: u64,
        va: u64,
        rows: u32,
        /// The title starts of its rows, in their order (what the bits of a
        /// cell's rows are read against, [`cell_table`]).
        starts: std::sync::Arc<[u64]>,
        refused: u32,
        /// The upload ring's buffer it is in (kept by each build that names it).
        buffer: ID3D12Resource,
    }

    /// (Taken inside the mirror's lock, or none, and takes no other lock.)
    static CARD_TABLE: std::sync::Mutex<Option<CardTable>> = std::sync::Mutex::new(None);

    /// The build of a top level of ours into slot `slot` at `dest` (kept with
    /// `slots`) from the title's `count` records at `at`, in `frame`, where
    /// the records are not in the list's upload memory: DXR's sizes, scratch,
    /// room in this frame's region of the card's ring for the records the
    /// pass over them writes ([`records`]), the table of ours that pass
    /// looks the bottom levels up in (the frame noted until its pass says which
    /// of ours it named: [`StructureMap::card_marks`]) and a cell for its
    /// counts and the rows it named. `start`
    /// is the title's top level's address. The records are read on the card,
    /// at this build's place in the list, where the title's own build reads
    /// them, so what a shader of the list wrote is read too; what the pass
    /// found comes back as the cell's verdict, some frames later, and the
    /// verdicts of the frames before come in with this call.
    #[allow(clippy::too_many_arguments)]
    fn on_card(at: u64, count: u32, frame: u64, slot: usize, start: u64, len: u64, dest: u64, slots: &ID3D12Resource) -> Result<Job, Refused> {
        if !card_path() {
            return Err(Refused::NotInUpload);
        }
        // (A root view of dwords reads them.)
        if !at.is_multiple_of(4) {
            return Err(Refused::Align);
        }
        // DXR's sizes (a slot holds the most a top level may take), scratch,
        // and the records' room on the card.
        let sizes = sizes_top(count, TOP_FLAGS).ok_or(Refused::NoRoom)?;
        if sizes.result > slot_bytes() {
            return Err(Refused::NoRoom);
        }
        let (scratch_va, scratch_buffer) = scratch(sizes.scratch)?;
        let (instances, ring) = card_instance_space(count)?;
        let (veto_bottom, veto_top, veto_pool) = veto_parts().ok_or(Refused::NoRoom)?;
        // The cell, and the verdicts of the frames before.
        let (cell, said) = verdict_cell(count, slot, start);
        // The table, with the map locked: each verdict that came in is
        // applied to its slot and to the structures its pass named, this
        // table is noted as one whose naming is not known yet, and the last
        // table written is the one if the map says the same.
        let table = {
            let mut m = mirror();
            let mut changed = false;
            for s in said {
                // (A list that was not recorded says nothing of its slot.)
                if let Some(whole) = s.whole {
                    changed |= m.slots.card_verdict(s.slot, s.start, whole);
                }
                // Which of ours its pass named: those are in use as of its
                // frame and named by its slot, the others of its table are
                // not named by the slot (a rebuild of one leaves the slot
                // traced). Without a pass that ran, nothing is learnt.
                if let Some(frame) = s.frame {
                    if let (Some(rows), Some(bits)) = (s.rows.as_deref(), s.named.as_deref()) {
                        m.map.card_named(frame, s.slot, rows, bits);
                    }
                    m.map.card_resolved(frame);
                }
            }
            if changed {
                publish(&mut m, frame);
            }
            let Some((verdict, verdict_data)) = cell else { return Err(Refused::NoRoom) };
            m.map.card_marks(frame);
            CARD_BUILT.fetch_max(frame, std::sync::atomic::Ordering::Relaxed);
            let generation = m.map.generation();
            let held = CARD_TABLE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .filter(|t| t.frame == frame && t.generation == generation)
                .map(|t| (t.va, t.rows, t.refused, t.buffer.clone(), t.starts.clone()));
            match held {
                Some(held) => Ok((held, verdict, verdict_data)),
                None => Err((m.map.card_table(frame, super::native(mode())), generation, verdict, verdict_data)),
            }
        };
        // A table to write: room for it in the upload ring, written once.
        let (table_va, rows, refused, table_buffer, verdict, verdict_data) = match table {
            Ok(((va, rows, refused, buffer, starts), verdict, verdict_data)) => {
                cell_table(verdict_data, frame, Some(starts));
                (va, rows, refused, buffer, verdict, verdict_data)
            }
            Err((table, generation, verdict, verdict_data)) => {
                // (Room for at least a word: a table of no structure is read by nothing.)
                let Some(space) = job_space(table.bytes().max(INSTANCE_BYTES as u64)) else {
                    // The cell is handed out and read later: said not to
                    // be a pass that will run (and its table, noted when
                    // the map was locked, to name nothing).
                    cell_table(verdict_data, frame, None);
                    cell_unread(verdict_data, UNREAD_UNRECORDED);
                    return Err(Refused::NoRoom);
                };
                // SAFETY: `table.bytes()` mapped bytes of this frame's region
                // from `space.data`, handed out for this table alone.
                unsafe { table.written(space.data) };
                let (rows, refused) = (table.rows.len() as u32, table.refused.len() as u32);
                // (The rows are sorted by title start, as the map is.)
                let starts: std::sync::Arc<[u64]> = table.rows.iter().map(|row| u64::from(row[0]) | u64::from(row[1]) << 32).collect();
                cell_table(verdict_data, frame, Some(starts.clone()));
                *CARD_TABLE.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(CardTable { frame, generation, va: space.va, rows, starts, refused, buffer: space.buffer.clone() });
                (space.va, rows, refused, space.buffer, verdict, verdict_data)
            }
        };
        // (With the trace on: the records as the title's CPU sees them, their
        // targets we have none for looked up as the table says them. The
        // card's pass reads the card's copy, which a shader of the title may
        // have written: the CPU's bytes may be older, or zeros.)
        if missing_trace::wanted() {
            let mut records = vec![0u8; count as usize * INSTANCE_BYTES];
            if crate::memory::read_title_memory(at, &mut records) {
                let found = missing_trace::targets(&mirror(), &records, at, frame);
                missing_trace::said(found, &format!("read on the CPU for the card's pass, top level {start:#x}"));
            }
        }
        let patch = CardPatch { at, table: table_va, rows, refused, verdict, verdict_data, veto_bottom, veto_top, slot: slot as u32, start, frame: frame as u32, len };
        Ok(Job {
            dest,
            flags: TOP_FLAGS,
            scratch: scratch_va,
            of: Of::Card { instances, count, ring: ring.clone(), patch },
            keep: vec![slots.clone(), ring, scratch_buffer, table_buffer, veto_pool],
            leaves: None,
            seal: None,
        })
    }

    /// The title's builder records `builds` and `tops` (its bottom and top
    /// levels of one batch call, built or updated) into title list `list`,
    /// and ours are recorded right after them: first one of ours for each of
    /// the title's bottom levels, updated in place where ours can take the
    /// title's update and built anew otherwise (one of its builds that is
    /// not an update, refused for room, waits for another try like a
    /// static, with its descriptions owned), then statics still waiting for
    /// room, then one build into its slot for each of its top levels (after
    /// the bottom levels, which they may name), whole or the veto alone.
    /// Nothing with the hardware's structures off.
    pub fn structures_built_hw(list: *const c_void, builds: Vec<BottomBuild>, tops: Vec<TopBuild>) {
        if !on() {
            return;
        }
        #[cfg(feature = "vulkan")]
        if crate::vulkan_bridge::bypass_d3d12() {
            crate::vk_rt::structures_built_hw(list, builds, tops);
            return;
        }
        slots_now();
        let mut tally = Tally::default();
        let mut jobs = Vec::with_capacity(builds.len());
        let mut noted = Vec::with_capacity(builds.len());
        // (Pools and larger scratch come on the worker: tried while it serves.)
        if working() {
            // Statics waiting where this batch builds are gone first: one
            // retried now would be built into the same memory of ours as the
            // batch's build there, both in the bottom pass with no barrier
            // between them.
            {
                let mut m = mirror();
                for build in &builds {
                    m.retry.forget_overlapping(build.dest, build.title_len);
                }
                for top in &tops {
                    m.retry.forget_overlapping(top.dest, top.title_len.max(1));
                }
            }
        }
        // The title's own builds that are not updates are not built again by
        // the title either: one refused for room waits like a static, built
        // of its descriptions, owned (an update is the title's to repeat).
        // Only in the modes that count a difference (not ON, nor the native
        // modes that trace without counting one, native and native-card): the
        // build is read from the host copies when tried, frames later, and the
        // title may have reused its vertex memory since; those would trace the
        // difference unseen, so there a refused build stays refused (veto).
        let waits_ok = !matches!(super::mode(), super::Mode::On | super::Mode::Native | super::Mode::NativeCard);
        let owned = |b: BottomBuild| {
            (waits_ok && b.flags & PERFORM_UPDATE == 0)
                .then_some(b)
                .and_then(|b| b.geometries.ok().map(|geometries| StaticBuild { dest: b.dest, title_len: b.title_len, flags: b.flags, geometries }))
        };
        let mut later = Vec::new();
        for build in builds {
            let want = Want {
                dest: build.dest,
                source: build.source,
                title_len: build.title_len,
                flags: build.flags,
                geometries: build.geometries.as_deref().map_err(|why| *why),
                static_: false,
                retried: false,
            };
            let made = bottom_job(&want);
            // (With the trace on: the title's build or update, and what
            // became of ours.)
            if missing_trace::on() {
                let kind = if build.flags & PERFORM_UPDATE != 0 { Kind::Update } else { Kind::Build };
                let source = if build.source != build.dest { build.source } else { 0 };
                missing_trace::note(kind, missing_trace::ours_detail(made.as_ref().err().copied()), build.dest, build.title_len, source, 0);
            }
            match made {
                Ok((job, over)) => {
                    tally.made(over, false);
                    jobs.push(job);
                    noted.push((build.dest, owned(build)));
                }
                Err(why) => {
                    tally.refused(why);
                    if why == Refused::NoRoom {
                        let waits = owned(build);
                        MIRRORED.built_waited.fetch_add(u64::from(waits.is_some()), Relaxed);
                        later.extend(waits);
                    }
                }
            }
        }
        // Statics waiting come after the title's own builds of the batch,
        // which take the frame's room first (the bottoms are one pass with a
        // barrier before the tops: their order in `jobs` does not matter).
        if working() {
            retries(&mut tally, &mut jobs, &mut noted);
        }
        // The top levels, each into its slot (with the memory not made yet,
        // none: no slot is tied, and the walks stay emulated).
        let mut topped = TopTally::default();
        let mut slots = Vec::with_capacity(tops.len());
        if working() {
            let frame = crate::frame::current();
            for top in &tops {
                let made = top_job(top, frame);
                // (With the trace on: the title's top level, its records,
                // and what ours was built as.)
                if missing_trace::on() {
                    let (at, count) = top.instances.unwrap_or((0, 0));
                    let as_ = made.as_ref().ok().map(|&(_, _, as_)| as_);
                    missing_trace::note(Kind::Top, missing_trace::top_detail(as_), top.dest, top.title_len, at, u64::from(count) * INSTANCE_BYTES as u64);
                }
                match made {
                    Ok((slot, job, as_)) => {
                        topped.made(as_);
                        jobs.push(job);
                        slots.push((slot, matches!(as_, TopAs::Whole(_)), matches!(as_, TopAs::Card(_))));
                    }
                    Err(None) => topped.unslotted += 1,
                    // (Its slot is not traced until a build into it is
                    // recorded: said to the walks at once.)
                    Err(Some(slot)) => {
                        {
                            let mut m = mirror();
                            m.slots.unrecorded(slot);
                            publish(&mut m, frame);
                        }
                        // In the native modes the slot's word on the card says
                        // not whole from this place of the list on, until a
                        // recorded build's row item writes it again: a later
                        // build at the same start would else bring the row
                        // back while the word still says whole. (The lock is
                        // not held: the item is taken at the call's place.)
                        if native(mode()) {
                            seal_hw(list, vec![seal::Item::Row { slot: slot as u32, whole: false, start: top.dest, frame: frame as u32 }]);
                        }
                    }
                }
            }
        }
        wait(&mut tally, later);
        record(list, jobs, noted, tally, slots, topped);
    }

    /// The title's builder unpacked `builds` (its statics' bottom levels,
    /// packed once and never built by the title again) into title list
    /// `list`: ours are built from their geometry right after, each as a
    /// full build (the title's flags as DXR takes them, never an update).
    /// One refused for room waits for another try, with its descriptions
    /// owned (as the title's own builds that are not updates do,
    /// [`structures_built_hw`]); one refused for anything else is never
    /// built. Nothing with the
    /// hardware's structures off.
    pub fn structures_static_hw(list: *const c_void, builds: Vec<BottomBuild>) {
        if !on() {
            return;
        }
        #[cfg(feature = "vulkan")]
        if crate::vulkan_bridge::bypass_d3d12() {
            crate::vk_rt::structures_static_hw(list, builds);
            return;
        }
        slots_now();
        let mut tally = Tally::default();
        let mut jobs = Vec::with_capacity(builds.len());
        let mut noted = Vec::with_capacity(builds.len());
        let mut later = Vec::new();
        // What a static is built of, owned, for the queue.
        let owned = |b: BottomBuild| {
            b.geometries.ok().map(|geometries| StaticBuild { dest: b.dest, title_len: b.title_len, flags: b.flags & !PERFORM_UPDATE, geometries })
        };
        for build in builds {
            let want = Want {
                dest: build.dest,
                source: 0,
                title_len: build.title_len,
                flags: build.flags & !PERFORM_UPDATE,
                geometries: build.geometries.as_deref().map_err(|why| *why),
                static_: true,
                retried: false,
            };
            let made = bottom_job(&want);
            missing_trace::note(Kind::Unpack, missing_trace::ours_detail(made.as_ref().err().copied()), build.dest, build.title_len, 0, 0);
            match made {
                Ok((job, over)) => {
                    tally.made(over, true);
                    jobs.push(job);
                    noted.push((build.dest, owned(build)));
                }
                Err(Refused::NoRoom) => {
                    tally.refused(Refused::NoRoom);
                    later.extend(owned(build));
                }
                Err(why) => tally.refused(why),
            }
        }
        wait(&mut tally, later);
        record(list, jobs, noted, tally, Vec::new(), TopTally::default());
    }

    /// The title copies its structure at `source` to `dest` with `mode`,
    /// `dest_len` bytes there when known (a compaction's from the size its
    /// build stored, a clone's its source's), recorded on title list `list`.
    /// A compaction moves ours to `dest` (ours are not compacted); a clone
    /// clones ours into new memory of ours; any other mode, or a copy of
    /// nothing of ours, leaves nothing of ours at `dest`. Nothing with the
    /// hardware's structures off.
    pub fn structure_copied_hw(list: *const c_void, dest: u64, dest_len: Option<u64>, source: u64, mode: i32) {
        if !on() {
            return;
        }
        #[cfg(feature = "vulkan")]
        if crate::vulkan_bridge::bypass_d3d12() {
            crate::vk_rt::structure_copied_hw(list, dest, dest_len, source, mode);
            return;
        }
        let dest_len = dest_len.filter(|&len| len != 0);
        // (A slot whose address the copy writes over holds what is no longer
        // there: not traced from now on.)
        {
            let frame = crate::frame::current();
            let mut m = mirror();
            // What the copy writes over: a compaction's length is only an
            // upper bound, so it is bounded as ours will be keyed
            // (`StructureMap::compacted_len`, the length `alias` settles
            // on; an unsized one by ours at its source), and a waiting static
            // or a slot that begins past the cut is the title's next
            // structure, not one the copy took. Other modes by their length.
            let written = if mode == COPY_COMPACT {
                let keyed = dest_len.or_else(|| m.map.get(source).map(|e| e.title_len).filter(|&len| len != 0));
                keyed.map(|len| m.map.compacted_len(dest, len, source).map_or(len, |(len, _, _)| len))
            } else {
                dest_len
            };
            m.slots.spoil(dest, written.unwrap_or(1));
            // (A copy writes over a build still waiting there: it is gone.)
            m.retry.forget_overlapping(dest, written.unwrap_or(1));
            // (Slots whose top level named ours at `dest` name what the copy
            // writes over; a compaction's at `source` as well, the title's
            // memory there being free for its next structure: not traced
            // until a build into them is recorded.)
            let mut named_by = m.map.get(dest).map_or(0, |e| e.named_by);
            if mode == COPY_COMPACT {
                named_by |= m.map.get(source).map_or(0, |e| e.named_by);
            }
            m.slots.stale(named_by);
            publish(&mut m, frame);
        }
        // (With the trace on: the copy, and what became of ours.)
        let noted = |outcome: u32| {
            missing_trace::note(Kind::Copy, missing_trace::copy_detail(mode, outcome), dest, dest_len.unwrap_or(0), source, 0);
        };
        match (mode, dest_len) {
            (COPY_COMPACT, Some(len)) => {
                let moved = mirror().map.alias(dest, len, source);
                match moved {
                    Some(dropped) => {
                        noted(missing_trace::COPY_ALIASED);
                        let_go(dropped);
                        MIRRORED.aliased.fetch_add(1, Relaxed);
                        // (The title's compacted copy may lay its nodes out
                        // apart from where they were: read again.)
                        refill(list, dest);
                        sealed_moved(list, dest);
                    }
                    // (Nothing of ours to move: what stood at `dest` is stale.
                    // A build still waiting at `source` moves with the
                    // compaction, and a refusal noted there is carried over:
                    // so the veto says why `dest` has none.)
                    None => {
                        let (from, outcome) = {
                            let mut m = mirror();
                            if m.retry.moved(source, dest, len) {
                                m.map.refused(dest, Refused::NoRoom);
                                (&MIRRORED.from_waiting, missing_trace::COPY_FROM_WAITING)
                            } else if let Some(why) = m.map.refused_cause(source) {
                                m.map.refused(dest, why);
                                (&MIRRORED.from_refused, missing_trace::COPY_FROM_REFUSED)
                            } else {
                                (&MIRRORED.from_none, missing_trace::COPY_FROM_NONE)
                            }
                        };
                        noted(outcome);
                        from.fetch_add(1, Relaxed);
                        dropped([dest]);
                    }
                }
            }
            (COPY_CLONE, _) => {
                noted(missing_trace::COPY_CLONED);
                clone(list, dest, dest_len, source);
            }
            // A compaction of an unknown length: ours at the source moves by
            // its own length. A compaction is never longer than what it
            // compacts, so that is an upper bound as a slot's size is, and
            // `alias` cuts it at ours above `dest` the same way. With
            // nothing of ours at the source, ours at both ends is let go.
            (COPY_COMPACT, None) => {
                let moved = {
                    let mut m = mirror();
                    let len = m.map.get(source).map(|e| e.title_len);
                    len.and_then(|len| m.map.alias(dest, len, source))
                };
                match moved {
                    Some(dropped) => {
                        noted(missing_trace::COPY_UNSIZED_MOVED);
                        let_go(dropped);
                        MIRRORED.aliased.fetch_add(1, Relaxed);
                        MIRRORED.unsized_moved.fetch_add(1, Relaxed);
                        // (Read again, as a sized compaction's is.)
                        refill(list, dest);
                        sealed_moved(list, dest);
                    }
                    None => {
                        noted(missing_trace::COPY_UNSIZED);
                        MIRRORED.unsized_.fetch_add(1, Relaxed);
                        dropped([dest, source]);
                    }
                }
            }
            // A mode that writes another layout: ours at `dest` is let go.
            _ => {
                noted(missing_trace::COPY_OTHER);
                dropped([dest]);
            }
        }
    }

    /// A compaction moved ours to the title's `dest` (native modes): the
    /// slots whose top levels named it by its old address name what is no
    /// longer there, so its word is written again at this place of `list`,
    /// which takes every slot that named it back. The item is a copy of
    /// itself (its own id and generation both the target and the source),
    /// not a bottom item with no cell: the pass seals it only if it is
    /// sealed now, so a build whose decode cell said wrong stays unsealed
    /// (it is let go when the CPU reads that verdict) instead of being sealed
    /// clean by a move.
    fn sealed_moved(list: *const c_void, dest: u64) {
        if !native(mode()) {
            return;
        }
        let item = mirror().map.get(dest).and_then(moved_item);
        if let Some(item) = item {
            seal_hw(list, vec![item]);
        }
    }

    /// Ours at each of `starts` let go, counted as dropped if one was.
    fn dropped<const N: usize>(starts: [u64; N]) {
        let any = starts.into_iter().fold(false, |any, start| drop_at(start) | any);
        if any {
            MIRRORED.dropped.fetch_add(1, Relaxed);
        }
    }

    /// [`structure_copied_hw`]'s clone: ours at `source` cloned into new
    /// pool memory, noted for `dest` as long as `dest_len` (else as ours at
    /// `source` is), recorded into `list`.
    fn clone(list: *const c_void, dest: u64, dest_len: Option<u64>, source: u64) {
        let frame = crate::frame::current();
        // (Not ours whose build may not have run yet, before its
        // `Entry::named_from`: a clone takes its size from the source's
        // header, and would copy what is not a built structure yet past the
        // memory it is given. The title's clone stays the title's alone.)
        let from = mirror().map.get(source).filter(|f| frame >= f.named_from).cloned();

        let Some((from, from_pool)) = from.and_then(|f| pool_buffer(f.alloc.pool).map(|pool| (f, pool))) else {
            dropped([dest]);
            return;
        };
        // (As large as ours at the source: a clone is its source's size.)
        let (alloc, pool) = match structure_memory(from.alloc.size) {
            Ok(got) => got,
            Err(why) => {
                if !growing() {
                    make_room(frame, from.alloc.size);
                }
                MIRRORED.refused[why.index()].fetch_add(1, Relaxed);
                dropped([dest]);
                return;
            }
        };
        let mut entry = Entry::new(dest_len.unwrap_or(from.title_len), alloc, from.signature.clone(), from.flags, frame, from.static_);
        // (A copy of its source's geometry: let go with it if the decode
        // pass's verdict on the source's build says anything.)
        entry.decoded_in = from.decoded_in;
        let (kept, sealed_as) = {
            let mut m = mirror();
            // (Named by every slot built on the card until a verdict says which.)
            entry.named_by = m.slots.card_mask();
            // (Native modes: its own id and generation; sealed below, after
            // the clone, only if its source is sealed then.)
            if native(mode()) {
                (entry.seal, entry.generation) = m.seal_built(None, false, frame);
            }
            let sealed_as = (entry.seal, entry.generation);
            (m.map.insert(dest, entry), sealed_as)
        };
        match kept {
            Ok(gone) => let_go(gone),
            Err(entry) => {
                let_go([entry]);
                MIRRORED.refused[Refused::NoRoom.index()].fetch_add(1, Relaxed);
                return;
            }
        }
        if clone_hw(list, alloc.va, from.alloc.va, vec![pool, from_pool]) {
            MIRRORED.cloned.fetch_add(1, Relaxed);
            // Its own table, read from the title's clone.
            refill(list, dest);
            // Its word in the seal, after the clone: sealed only if its
            // source's word is, as the pass reads it then.
            if sealed_as.0 != 0 {
                seal_hw(list, vec![seal::Item::Copy { id: sealed_as.0, generation: sealed_as.1, from: from.seal, from_generation: from.generation }]);
            }
        } else {
            drop_at(dest);
            MIRRORED.refused[Refused::NoRoom.index()].fetch_add(1, Relaxed);
        }
    }

    /// The hardware's clause of the builder's stats line over `frames`
    /// (bottom levels, statics, refusals by reason, copies, what is held),
    /// and its counts back to zero.
    pub fn rt_bottom_said(frames: f64) -> String {
        let (held, bytes, waiting, cuts) = {
            let mut m = mirror();
            (m.map.len(), m.map.bytes(), m.retry.len(), m.map.take_cuts())
        };
        format!("{}; {}; {}", mirrored_said(frames, held, bytes, waiting, cuts), leaves::said(frames), decode::said(frames))
    }

    /// The top levels' part of the builder's stats line over `frames`
    /// (built whole or as the veto, by reason, the slots tied, those not
    /// built), and its counts back to zero.
    pub fn rt_top_said(frames: f64) -> String {
        let tied = mirror().slots.tied();
        topped_said(frames, tied)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A triangle geometry as run F's builds named them: three floats a
    /// vertex, 16-bit typeless indices, opaque.
    fn triangles() -> GeometryDesc {
        GeometryDesc {
            kind: 0,
            flags: 1,
            transform: 0,
            index_format: 57,
            vertex_format: 6,
            index_count: 300,
            vertex_count: 120,
            indices: 0x2_0000_1000,
            vertices: 0x2_0010_0000,
            vertex_stride: 12,
        }
    }

    /// A reader of title memory that holds zeros everywhere: plain indices
    /// all name vertex 0 (and check), a cluster stream's header has no
    /// groups (and is refused).
    fn zeros(_: u64, into: &mut [u8]) -> bool {
        into.fill(0);
        true
    }

    /// Pool memory at `va`, `size` bytes, for map entries.
    fn alloc(va: u64, size: u64) -> Alloc {
        Alloc { pool: 0, offset: va - 0x1_0000_0000, size, va }
    }

    /// A built structure of `len` title bytes, built and named in `frame`.
    fn entry(len: u64, frame: u64, static_: bool) -> Entry {
        Entry::new(len, alloc(0x1_0000_0000 + len, 0x1000), Signature::of(&[triangles()]), ALLOW_UPDATE, frame, static_)
    }

    /// The switch is off without the title's ray tracing, whatever it says,
    /// and reads 1, on, check, bound and check-guided otherwise.
    #[test]
    fn the_switch_needs_native_ray_tracing() {
        assert_eq!(parse_mode(Some("1"), true), Mode::On);
        assert_eq!(parse_mode(Some("on"), true), Mode::On);
        assert_eq!(parse_mode(Some("ON"), true), Mode::On);
        assert_eq!(parse_mode(Some("check"), true), Mode::Check);
        assert_eq!(parse_mode(Some("bound"), true), Mode::Bound);
        assert_eq!(parse_mode(Some(" BOUND "), true), Mode::Bound);
        assert_eq!(parse_mode(Some("check-guided"), true), Mode::CheckGuided);
        assert_eq!(parse_mode(Some("Check-Guided"), true), Mode::CheckGuided);
        // The native modes, case ignored, with the dash as the menu writes it.
        assert_eq!(parse_mode(Some("native"), true), Mode::Native);
        assert_eq!(parse_mode(Some(" Native "), true), Mode::Native);
        assert_eq!(parse_mode(Some("native-card"), true), Mode::NativeCard);
        assert_eq!(parse_mode(Some("NATIVE-CARD"), true), Mode::NativeCard);
        assert_eq!(parse_mode(Some("check-native"), true), Mode::CheckNative);
        assert_eq!(parse_mode(Some("Check-Native"), true), Mode::CheckNative);
        assert_eq!(parse_mode(Some("native card"), true), Mode::Off);
        assert_eq!(parse_mode(Some("native_card"), true), Mode::Off);
        assert_eq!(parse_mode(Some("check native"), true), Mode::Off);
        assert_eq!(parse_mode(Some("native-"), true), Mode::Off);
        assert_eq!(parse_mode(Some("native"), false), Mode::Off);
        assert_eq!(parse_mode(Some("native-card"), false), Mode::Off);
        assert_eq!(parse_mode(Some("check-native"), false), Mode::Off);
        // (only with the dash: the menu writes it so)
        assert_eq!(parse_mode(Some("check guided"), true), Mode::Off);
        assert_eq!(parse_mode(Some("check_guided"), true), Mode::Off);
        assert_eq!(parse_mode(Some("0"), true), Mode::Off);
        assert_eq!(parse_mode(Some("yes"), true), Mode::Off);
        assert_eq!(parse_mode(None, true), Mode::Off);
        assert_eq!(parse_mode(Some("1"), false), Mode::Off);
        assert_eq!(parse_mode(Some("check"), false), Mode::Off);
        assert_eq!(parse_mode(Some("bound"), false), Mode::Off);
        assert_eq!(parse_mode(Some("check-guided"), false), Mode::Off);
        // (The test process sets neither variable.)
        assert_eq!(mode(), Mode::Off);
    }

    /// The translator is told the switch's mode only with the switch, the
    /// tier and the table of no slots made; anything less lowers as before.
    #[test]
    fn the_walks_ask_the_hardware_only_with_the_tier_and_a_table_of_no_slots() {
        use victory_shader::emit::{
            RAY_QUERY_BOUND, RAY_QUERY_CHECK, RAY_QUERY_CHECK_GUIDED, RAY_QUERY_CHECK_NATIVE, RAY_QUERY_MASKED, RAY_QUERY_NATIVE, RAY_QUERY_NATIVE_CARD, RAY_QUERY_OFF,
            RAY_QUERY_ON, RAY_QUERY_PLACES,
        };
        assert_eq!(walks_asked(Mode::On, true, true, false, false), RAY_QUERY_ON);
        assert_eq!(walks_asked(Mode::Check, true, true, false, false), RAY_QUERY_CHECK);
        assert_eq!(walks_asked(Mode::Bound, true, true, false, false), RAY_QUERY_BOUND);
        assert_eq!(walks_asked(Mode::CheckGuided, true, true, false, false), RAY_QUERY_CHECK_GUIDED);
        assert_eq!(walks_asked(Mode::Native, true, true, false, false), RAY_QUERY_NATIVE);
        assert_eq!(walks_asked(Mode::NativeCard, true, true, false, false), RAY_QUERY_NATIVE_CARD);
        assert_eq!(walks_asked(Mode::CheckNative, true, true, false, false), RAY_QUERY_CHECK_NATIVE);
        assert_eq!(walks_asked(Mode::Off, true, true, false, false), RAY_QUERY_OFF);
        assert_eq!((RAY_QUERY_NATIVE, RAY_QUERY_NATIVE_CARD, RAY_QUERY_CHECK_NATIVE), (5, 6, 7));
        // The mask bit rides on a native mode alone.
        assert_eq!(walks_asked(Mode::Native, true, true, true, false), RAY_QUERY_NATIVE | RAY_QUERY_MASKED);
        assert_eq!(walks_asked(Mode::NativeCard, true, true, true, false), RAY_QUERY_NATIVE_CARD | RAY_QUERY_MASKED);
        assert_eq!(walks_asked(Mode::CheckNative, true, true, true, false), RAY_QUERY_CHECK_NATIVE | RAY_QUERY_MASKED);
        // So does the places bit, alone or with the mask's.
        assert_eq!(walks_asked(Mode::Native, true, true, false, true), RAY_QUERY_NATIVE | RAY_QUERY_PLACES);
        assert_eq!(walks_asked(Mode::NativeCard, true, true, false, true), RAY_QUERY_NATIVE_CARD | RAY_QUERY_PLACES);
        assert_eq!(walks_asked(Mode::CheckNative, true, true, true, true), RAY_QUERY_CHECK_NATIVE | RAY_QUERY_MASKED | RAY_QUERY_PLACES);
        for mode in [Mode::Off, Mode::On, Mode::Check, Mode::Bound, Mode::CheckGuided] {
            assert_eq!(walks_asked(mode, true, true, true, true), walks_asked(mode, true, true, false, false), "{mode:?}");
        }
        for mode in [Mode::Off, Mode::On, Mode::Check, Mode::Bound, Mode::CheckGuided, Mode::Native, Mode::NativeCard, Mode::CheckNative] {
            for masked in [false, true] {
                for places in [false, true] {
                    assert_eq!(walks_asked(mode, false, true, masked, places), RAY_QUERY_OFF);
                    assert_eq!(walks_asked(mode, true, false, masked, places), RAY_QUERY_OFF);
                    assert_eq!(walks_asked(mode, false, false, masked, places), RAY_QUERY_OFF);
                }
            }
        }
    }

    /// The three native modes, and only they, are native; those and the two
    /// older ones that hand the title's walk its leaf read the leaf tables.
    #[test]
    fn the_native_modes_read_the_tables_and_the_seal() {
        for mode in [Mode::Native, Mode::NativeCard, Mode::CheckNative] {
            assert!(native(mode), "{mode:?}");
            assert!(guides(mode), "{mode:?}");
        }
        for mode in [Mode::Off, Mode::On, Mode::Check, Mode::Bound, Mode::CheckGuided] {
            assert!(!native(mode), "{mode:?}");
        }
        assert!(guides(Mode::On) && guides(Mode::CheckGuided));
        assert!(!guides(Mode::Off) && !guides(Mode::Check) && !guides(Mode::Bound));
        // (The test process sets neither variable.)
        assert!(!native_on());
        assert!(seal_said(1.0).is_empty());
    }

    /// The title's build flags as DXR takes them: compaction and unknown
    /// bits dropped, update only when ours can take one.
    #[test]
    fn build_flags_keep_what_dxr_takes() {
        assert_eq!(dxr_flags(0x0a, false), 0x08);
        assert_eq!(dxr_flags(0x0b, false), 0x09);
        assert_eq!(dxr_flags(0x06, false), 0x04);
        assert_eq!(dxr_flags(0x07, false), 0x05);
        assert_eq!(dxr_flags(0x2b, true), 0x29);
        assert_eq!(dxr_flags(0x2b, false), 0x09);
        assert_eq!(dxr_flags(0x14, false), 0x14);
        assert_eq!(dxr_flags(0x4, false), 0x4);
        assert_eq!(dxr_flags(0, false), 0);
        assert_eq!(dxr_flags(0, true), 0);
        // Both preferences: fast trace kept; bits past Direct3D's dropped.
        assert_eq!(dxr_flags(0x0c, false), 0x04);
        assert_eq!(dxr_flags(0xffff_ff40, true), 0);
    }

    /// Index formats: every indexed one as the decode pass's 32 bits, none
    /// as none; vertex formats and strides built from, a stride its low 15
    /// bits.
    #[test]
    fn formats_and_strides_built_from() {
        assert_eq!(index_format(0), Some(0));
        for format in [42, 53, 57] {
            assert_eq!(index_format(format), Some(42), "{format}");
        }
        for bad in [1, 41, 54, 56, 58, 0xFFFF] {
            assert_eq!(index_format(bad), None);
        }
        // (Bit 15 is the flip and nothing above it is read.)
        for (format, stride) in [(6, 12), (6, 16), (16, 8), (10, 8), (34, 4), (13, 10), (37, 6), (6, 4096), (16, 0x8008), (6, 0x800C), (6, 0x1_000C)] {
            assert!(vertex_ok(format, stride), "{format} {stride:#x}");
        }
        // No stride; part of a component; nothing but the flip or high
        // bits; quantized positions off a dword; unknown formats.
        for (format, stride) in [(6, 0), (6, 14), (34, 3), (6, 1 << 32), (6, 0x8000), (16, 0x8006), (11, 8), (24, 4), (99, 12)] {
            assert!(!vertex_ok(format, stride), "{format} {stride:#x}");
        }
    }

    /// Quantized positions plan from their header on, 32 bytes before
    /// vertex 0, at the stride's low 15 bits, and DXR is given the decode
    /// pass's three floats 12 bytes apart.
    #[test]
    fn quantized_positions_plan_their_header() {
        let g = GeometryDesc { vertex_format: 16, vertex_stride: 0x8008, index_format: 0, indices: 0, index_count: 0, vertex_count: 9, ..triangles() };
        let plan = geometry_plan(&g, zeros).unwrap();
        assert_eq!(plan.vertices, (0x2_0010_0000 - 32, 32 + 8 * 8 + 8));
        assert_eq!((plan.vertex_format, plan.vertex_stride, plan.vertex_count), (6, 12, 9));
        assert_eq!(plan.decode_positions, Some((0x2_0010_0000 - 32, decode::Part::Positions { vertices: 9, stride: 8 })));
        assert_eq!((plan.indices, plan.decode_indices), (None, None));
        // With plain indices: those decoded too.
        let indexed = geometry_plan(&GeometryDesc { vertex_format: 16, vertex_stride: 8, ..triangles() }, zeros).unwrap();
        assert_eq!(indexed.decode_indices, Some((0x2_0000_1000, decode::Part::Plain { bytes: 2, triangles: 100, vertex_count: 120 })));
        // A header below address 0, and vertices off a dword.
        assert_eq!(geometry_plan(&GeometryDesc { vertices: 16, ..g }, zeros), Err(Refused::Unread));
        assert_eq!(geometry_plan(&GeometryDesc { vertices: 0x2_0010_0002, ..g }, zeros), Err(Refused::Align));
    }

    /// A cluster stream plans as long as its header says, with the
    /// stride's flip, read whole and every triangle checked; one that does
    /// not read, is off a dword or has a triangle the pass would write as
    /// vertex 0 alone is refused, and so are plain indices past the vertex
    /// count.
    #[test]
    fn a_cluster_stream_plans_as_its_header_says() {
        let entries: Vec<u16> = (0..120).collect();
        let tris: Vec<(u32, [u32; 3])> = (0..100).map(|t| (0, [t, t + 1, t + 2])).collect();
        let bytes = decode::tests::stream(&[0], &tris, &entries);
        let g = GeometryDesc { index_format: 53, vertex_stride: 0x800C, ..triangles() };
        let plan = geometry_plan(&g, decode::tests::memory(0x2_0000_1000, &bytes)).unwrap();
        assert_eq!(plan.indices, Some((0x2_0000_1000, bytes.len() as u64)));
        let stream = decode::Stream { groups: 1, triangles: 100, entries: 120 };
        assert_eq!(plan.decode_indices, Some((0x2_0000_1000, decode::Part::Clusters { stream, flip: true, vertex_count: 120 })));
        assert_eq!((plan.index_format, plan.index_count, plan.vertex_format, plan.vertex_stride), (42, 300, 6, 12));
        assert_eq!(plan.vertices, (0x2_0010_0000, 119 * 12 + 12));
        // Not readable, not this geometry's (another index count), off a dword.
        assert_eq!(geometry_plan(&g, zeros), Err(Refused::Stream));
        assert_eq!(geometry_plan(&GeometryDesc { index_count: 297, ..g }, decode::tests::memory(0x2_0000_1000, &bytes)), Err(Refused::Stream));
        assert_eq!(geometry_plan(&GeometryDesc { indices: 0x2_0000_1002, ..g }, zeros), Err(Refused::Align));
        // (A geometry refused for anything else reads nothing.)
        let mut read = 0;
        let counted = |_: u64, _: &mut [u8]| {
            read += 1;
            false
        };
        assert_eq!(geometry_plan(&GeometryDesc { vertex_format: 11, ..g }, counted), Err(Refused::VertexFormat));
        assert_eq!(read, 0);
        // A triangle the pass would write as vertex 0 alone, each way: a
        // vertex past the count (entry 101, the last triangle's third,
        // names vertex 120), an entry past the table, a group the stream has
        // not. Refused at the call, so ours never holds the hole.
        let mut past = entries.clone();
        past[101] = 120;
        let bad_vertex = decode::tests::stream(&[0], &tris, &past);
        let mut bad_entry = tris.clone();
        bad_entry[50] = (0, [0, 1, 127]);
        let bad_entry = decode::tests::stream(&[0], &bad_entry, &entries);
        let mut bad_group = tris.clone();
        bad_group[99] = (1, [0, 1, 2]);
        let bad_group = decode::tests::stream(&[0], &bad_group, &entries);
        for bad in [&bad_vertex, &bad_entry, &bad_group] {
            assert_eq!(geometry_plan(&g, decode::tests::memory(0x2_0000_1000, bad)), Err(Refused::Stream));
        }
        // (The same stream over one vertex more is whole again.)
        assert!(geometry_plan(&GeometryDesc { vertex_count: 121, ..g }, decode::tests::memory(0x2_0000_1000, &bad_vertex)).is_ok());
        // Plain indices: each below the vertex count, or refused; and ones
        // that do not read.
        let plain = triangles();
        let indices = |last: u16| -> Vec<u8> { (0..300u16).map(|i| if i == 299 { last } else { i % 120 }).flat_map(u16::to_le_bytes).collect() };
        let good = indices(119);
        assert!(geometry_plan(&plain, decode::tests::memory(0x2_0000_1000, &good)).is_ok());
        let past = indices(120);
        assert_eq!(geometry_plan(&plain, decode::tests::memory(0x2_0000_1000, &past)), Err(Refused::Stream));
        assert_eq!(geometry_plan(&plain, decode::tests::memory(0x2_0000_1000, &good[..598])), Err(Refused::Stream));
    }

    /// A plan's ranges are what the geometry reads; boxes and descriptions
    /// that do not read are refused, each for its reason.
    #[test]
    fn a_geometrys_plan_is_what_it_reads() {
        let g = triangles();
        let plan = geometry_plan(&g, zeros).unwrap();
        assert_eq!(plan.indices, Some((0x2_0000_1000, 600)));
        assert_eq!(plan.vertices, (0x2_0010_0000, 119 * 12 + 12));
        assert_eq!(plan.transform, None);
        assert_eq!((plan.index_format, plan.index_count, plan.vertex_count, plan.flags), (42, 300, 120, 1));
        assert_eq!(plan.decode_indices, Some((0x2_0000_1000, decode::Part::Plain { bytes: 2, triangles: 100, vertex_count: 120 })));
        assert_eq!(plan.decode_positions, None);
        // Run F's v16 with a stride of 0x8008 plans as it reads: 8 apart
        // from the header on.
        let wide = geometry_plan(&GeometryDesc { vertex_format: 16, vertex_stride: 0x8008, ..g }, zeros).unwrap();
        assert_eq!(wide.vertices, (0x2_0010_0000 - 32, 32 + 119 * 8 + 8));
        // With a transform, without indices, three floats with a longer stride.
        let plain = GeometryDesc { transform: 0x3_0000_0040, index_format: 0, index_count: 7, indices: 0, vertex_count: 9, vertex_stride: 24, ..g };
        let plan = geometry_plan(&plain, zeros).unwrap();
        assert_eq!(plan.indices, None);
        assert_eq!((plan.index_format, plan.index_count, plan.decode_indices), (0, 0, None));
        assert_eq!((plan.vertices, plan.vertex_stride), ((0x2_0010_0000, 8 * 24 + 12), 24));
        assert_eq!(plan.transform, Some((0x3_0000_0040, 48)));
        // 16-bit indices from half a dword in: the dwords around them read.
        let half = geometry_plan(&GeometryDesc { indices: 0x2_0000_1002, index_count: 3, ..g }, zeros).unwrap();
        assert_eq!(half.indices, Some((0x2_0000_1000, 8)));
        // Each refusal for its own reason.
        let refused = [
            (GeometryDesc { kind: 1, ..g }, Refused::Boxes),
            (GeometryDesc { kind: 2, ..g }, Refused::Unread),
            (GeometryDesc { flags: 4, ..g }, Refused::Unread),
            (GeometryDesc { vertices: 0, ..g }, Refused::Unread),
            (GeometryDesc { vertex_count: 0, ..g }, Refused::Unread),
            (GeometryDesc { indices: 0, ..g }, Refused::Unread),
            (GeometryDesc { index_count: 0, ..g }, Refused::Unread),
            (GeometryDesc { index_count: (1 << 26) + 3, ..g }, Refused::Unread),
            (GeometryDesc { index_format: 54, ..g }, Refused::IndexFormat),
            (GeometryDesc { vertex_format: 11, ..g }, Refused::VertexFormat),
            (GeometryDesc { vertex_format: 16, vertex_stride: 0x8006, ..g }, Refused::Stride),
            (GeometryDesc { vertex_stride: 0x8000, ..g }, Refused::Stride),
            (GeometryDesc { vertices: u64::MAX - 3, ..g }, Refused::Unread),
        ];
        for (desc, why) in refused {
            assert_eq!(geometry_plan(&desc, zeros), Err(why), "{desc:?}");
        }
    }

    /// Addresses DXR wants aligned, and counts of whole triangles.
    #[test]
    fn misaligned_geometry_is_refused() {
        let g = triangles();
        let refused = [
            // Vertices: four bytes for floats, two for halves.
            GeometryDesc { vertices: 0x2_0010_0002, ..g },
            GeometryDesc { vertex_format: 34, vertex_stride: 4, vertices: 0x2_0010_0001, ..g },
            // Indices: an index's bytes.
            GeometryDesc { indices: 0x2_0000_1001, ..g },
            GeometryDesc { index_format: 42, indices: 0x2_0000_1002, ..g },
            // The transform: 16 bytes.
            GeometryDesc { transform: 0x3_0000_0008, ..g },
            // Whole triangles: indices, or vertices without.
            GeometryDesc { index_count: 301, ..g },
            GeometryDesc { index_format: 0, indices: 0, vertex_count: 121, ..g },
        ];
        for desc in refused {
            assert_eq!(geometry_plan(&desc, zeros), Err(Refused::Align), "{desc:?}");
        }
        // Halves at two bytes and 32-bit indices at four are aligned.
        assert!(geometry_plan(&GeometryDesc { vertex_format: 34, vertex_stride: 4, vertices: 0x2_0010_0002, ..g }, zeros).is_ok());
        assert!(geometry_plan(&GeometryDesc { index_format: 42, indices: 0x2_0000_1004, ..g }, zeros).is_ok());
    }

    /// Every reason has a name of its own and its place in `ALL`.
    #[test]
    fn refusals_are_named_in_order() {
        for (n, why) in Refused::ALL.iter().enumerate() {
            assert_eq!(why.index(), n);
            assert!(!why.name().is_empty());
        }
        let mut names: Vec<&str> = Refused::ALL.iter().map(|r| r.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), Refused::ALL.len());
    }

    /// An update keeps the shape: positions and addresses may change,
    /// counts, formats, flags and the transform's presence may not; a
    /// cluster stream, 16-bit and 32-bit indices are each another shape,
    /// though all are built from 32-bit ones.
    #[test]
    fn a_signature_says_when_an_update_may_be_done() {
        let g = triangles();
        let base = Signature::of(&[g, g]);
        let moved = Signature::of(&[GeometryDesc { vertices: 0x5_0000_0000, indices: 0x5_1000_0000, vertex_stride: 16, ..g }, g]);
        assert!(base.same(&moved));
        for changed in [
            Signature::of(&[GeometryDesc { index_format: 53, ..g }, g]),
            Signature::of(&[GeometryDesc { index_format: 42, ..g }, g]),
            Signature::of(&[g]),
            Signature::of(&[g, g, g]),
            Signature::of(&[GeometryDesc { vertex_count: 121, ..g }, g]),
            Signature::of(&[g, GeometryDesc { index_count: 303, ..g }]),
            Signature::of(&[g, GeometryDesc { flags: 0, ..g }]),
            Signature::of(&[g, GeometryDesc { vertex_format: 16, ..g }]),
            Signature::of(&[g, GeometryDesc { transform: 0x3_0000_0040, ..g }]),
        ] {
            assert!(!base.same(&changed), "{changed:?}");
        }
        // A cluster stream's flip is part of its shape (its decoded indices
        // change with it); a stride's low bits are not, and plain indices
        // are not touched by the flip.
        let stream = GeometryDesc { index_format: 53, vertex_stride: 0x0008, ..g };
        let flipped = GeometryDesc { vertex_stride: 0x8008, ..stream };
        assert!(!Signature::of(&[stream]).same(&Signature::of(&[flipped])));
        assert!(Signature::of(&[flipped]).same(&Signature::of(&[GeometryDesc { vertex_stride: 0x800C, ..flipped }])));
        assert!(Signature::of(&[g]).same(&Signature::of(&[GeometryDesc { vertex_stride: g.vertex_stride | 0x8000, ..g }])));
        // (No geometry: nothing to update.)
        assert!(!Signature::of(&[]).same(&Signature::of(&[])));
    }

    /// A structure put in drops those its extent overlaps from inside, and
    /// a static that reaches into it from below; a build below (its length
    /// only an upper bound) is cut short to end where it begins; none it
    /// only touches.
    #[test]
    fn the_map_drops_what_a_structure_overlaps() {
        let mut map = StructureMap::default();
        assert_eq!(map.insert(0x1000, entry(0x100, 1, false)), Ok(vec![]));
        assert_eq!(map.insert(0x1100, entry(0x100, 1, true)), Ok(vec![]));
        assert_eq!(map.insert(0x1200, entry(0x200, 1, false)), Ok(vec![]));
        assert_eq!(map.insert(0x2000, entry(0x100, 1, false)), Ok(vec![]));
        // Over the third (from inside) and the second (a static reaching into it from below).
        let dropped = map.insert(0x1180, entry(0x100, 2, false)).unwrap();
        assert_eq!(dropped.iter().map(|e| e.title_len).collect::<Vec<_>>(), vec![0x200, 0x100]);
        assert!(map.get(0x1000).is_some() && map.get(0x2000).is_some() && map.get(0x1180).is_some());
        assert_eq!(map.len(), 3);
        assert_eq!(map.take_cuts(), (0, 0));
        // A build below reaching in: kept, cut to end where the new one begins.
        assert!(map.insert(0x1240, entry(0x40, 3, false)).unwrap().is_empty());
        assert_eq!(map.get(0x1180).map(|e| e.title_len), Some(0xC0));
        assert_eq!(map.take_cuts(), (1, 0));
        assert_eq!(map.len(), 4);
        map.remove(0x1240);
        // The same start again replaces it.
        assert_eq!(map.insert(0x2000, entry(0x80, 3, false)).unwrap().len(), 1);
        assert_eq!(map.get(0x2000).unwrap().title_len, 0x80);
        // No start or no length: not taken, given back.
        assert!(map.insert(0, entry(0x100, 3, false)).is_err());
        assert!(map.insert(0x9000, entry(0, 3, false)).is_err());
        assert!(map.insert(u64::MAX - 8, entry(0x100, 3, false)).is_err());
        assert_eq!(map.len(), 3);
        // Taken out: gone, and once only.
        assert_eq!(map.remove(0x1000).map(|e| e.title_len), Some(0x100));
        assert!(map.remove(0x1000).is_none() && map.get(0x1000).is_none());
    }

    /// A compaction moves ours to the copy with the copy's extent; the source
    /// has none after it, and what the copy lands on is dropped.
    #[test]
    fn a_compaction_moves_ours_to_the_copy() {
        let mut map = StructureMap::default();
        map.insert(0x1000, entry(0x400, 1, false)).unwrap();
        map.insert(0x8000, entry(0x100, 1, false)).unwrap();
        let va = map.get(0x1000).unwrap().alloc.va;
        let dropped = map.alias(0x8000, 0x200, 0x1000).unwrap();
        assert_eq!(dropped.len(), 1);
        assert!(map.get(0x1000).is_none());
        let moved = map.get(0x8000).unwrap();
        assert_eq!((moved.title_len, moved.alloc.va), (0x200, va));
        // Nothing of ours at the source, or a copy that does not read.
        assert_eq!(map.alias(0x9000, 0x100, 0x1000), None);
        assert_eq!(map.alias(0, 0x100, 0x8000), None);
        assert_eq!(map.alias(0x9000, 0, 0x8000), None);
        // In place (a compaction into its own start): just shorter.
        assert_eq!(map.alias(0x8000, 0x180, 0x8000), Some(vec![]));
        assert_eq!(map.get(0x8000).unwrap().title_len, 0x180);
    }

    /// The decode pass's verdict on a build lets go of every structure that
    /// build went into and of every later build at its address: the title
    /// builds most bottom levels again every frame, so what is there when
    /// the verdict is read (`HOLD` frames on) is always newer than the build
    /// it is of. Builds older than it, and those at other addresses, stay.
    #[test]
    fn a_verdict_lets_go_of_its_build_wherever_it_went() {
        let dest = 0x1000;
        let decoded = |frame: u64, at: u64| {
            let mut e = entry(0x400, frame, false);
            e.decoded_in = Some((at, frame));
            e
        };
        // Built in frame 10, then again in each of the next HOLD frames
        // (the last is what stands there when frame 10's verdict is read).
        let mut map = StructureMap::default();
        map.insert(dest, decoded(10, dest)).unwrap();
        for frame in 11..=10 + HOLD {
            let dropped = map.insert(dest, decoded(frame, dest)).unwrap();
            assert_eq!(dropped.len(), 1, "frame {frame}");
        }
        assert_eq!(map.get(dest).unwrap().built_frame, 10 + HOLD);
        let gone = map.take_decoded(dest, 10);
        assert_eq!(gone.iter().map(|(at, e)| (*at, e.built_frame)).collect::<Vec<_>>(), vec![(dest, 10 + HOLD)]);
        assert!(map.get(dest).is_none());
        // Moved by a compaction, copied by a clone (which keeps its source's
        // build), and built again at the address after either: all go.
        let mut map = StructureMap::default();
        map.insert(dest, decoded(12, dest)).unwrap();
        map.alias(0x8000, 0x200, dest).unwrap();
        let mut cloned = entry(0x100, 14, false);
        cloned.decoded_in = Some((dest, 10));
        map.insert(0x9000, cloned).unwrap();
        map.insert(dest, decoded(15, dest)).unwrap();
        // Not: an older build's compacted copy, a build at another address
        // in the same frame, one the pass wrote nothing for.
        map.insert(0xA000, decoded(9, dest)).unwrap();
        map.insert(0xB000, decoded(10, 0x2000)).unwrap();
        map.insert(0xC000, entry(0x100, 11, false)).unwrap();
        let mut gone: Vec<u64> = map.take_decoded(dest, 10).into_iter().map(|(at, _)| at).collect();
        gone.sort_unstable();
        assert_eq!(gone, vec![dest, 0x8000, 0x9000]);
        assert!(map.get(0xA000).is_some() && map.get(0xB000).is_some() && map.get(0xC000).is_some());
        // Nothing for a verdict at no address, or one nothing holds.
        assert!(map.take_decoded(0, 10).is_empty());
        assert!(map.take_decoded(0x5000, 10).is_empty());
    }

    /// Only what no top level named for `HOLD` frames goes, built ones before
    /// statics and the least recently named first, until there is room; a
    /// static named lately never goes.
    #[test]
    fn the_map_lets_go_by_use_and_keeps_named_statics() {
        let mut map = StructureMap::default();
        map.insert(0x1000, entry(0x100, 0, true)).unwrap();
        map.insert(0x2000, entry(0x100, 0, true)).unwrap();
        map.insert(0x3000, entry(0x100, 0, false)).unwrap();
        map.insert(0x4000, entry(0x100, 0, false)).unwrap();
        // Named lately: the first static, and the second built one.
        assert!(map.lookup(0x1000, 95, 0).is_ok());
        assert!(map.lookup(0x4000, 96, 0).is_ok());
        // (An older frame from another thread does not move it back.)
        assert!(map.lookup(0x1000, 50, 0).is_ok());
        assert_eq!(map.get(0x1000).unwrap().named_frame, 95);
        assert_eq!(map.lookup(0x5000, 96, 0), Err(Missing::Never));
        // One structure's room: the idle built one goes, not the idle static.
        let gone = map.evict(100, 1);
        assert_eq!(gone.len(), 1);
        assert!(!gone[0].static_);
        assert!(map.get(0x3000).is_none() && map.get(0x2000).is_some());
        // All the room there is: the idle static goes too; the named ones stay.
        let gone = map.evict(100, u64::MAX);
        assert_eq!(gone.len(), 1);
        assert!(gone[0].static_);
        assert!(map.get(0x1000).is_some() && map.get(0x4000).is_some());
        assert!(map.evict(102, u64::MAX).is_empty());
        // `HOLD` frames after its last naming the static may go.
        assert_eq!(map.evict(95 + HOLD, u64::MAX).len(), 1);
        assert!(map.get(0x1000).is_none());
    }

    /// A structure whose build no title build orders is named only from its
    /// `named_from` frame on (noted as in use before, so it is not let go
    /// for room); every other is named at once.
    #[test]
    fn a_structure_is_named_only_from_its_first_frame() {
        let mut map = StructureMap::default();
        let mut retried = entry(0x1000, 100, true);
        retried.named_from = 100 + HOLD;
        assert!(map.insert(0x1000, retried).is_ok());
        // Before its frame: none, though noted as named.
        assert_eq!(map.lookup(0x1000, 100 + HOLD - 1, 0), Err(Missing::NotYet { retried: false }));
        assert_eq!(map.get(0x1000).map(|e| e.named_frame), Some(100 + HOLD - 1));
        assert!(map.evict(100 + HOLD, u64::MAX).is_empty());
        // From it on: its card address.
        assert_eq!(map.lookup(0x1000, 100 + HOLD, 0).map(|(va, _)| va), Ok(0x1_0000_1000));
        // One built where the title builds is named in its own frame.
        assert!(map.insert(0x4000, entry(0x1000, 100, false)).is_ok());
        assert_eq!(map.lookup(0x4000, 100, 0).map(|(va, _)| va), Ok(0x1_0000_1000));
    }

    /// A top level that names ours notes its slot on it: only once ours may
    /// be named, and only a slot of the table's.
    #[test]
    fn a_structure_notes_the_slots_that_name_it() {
        let mut map = StructureMap::default();
        let mut retried = entry(0x1000, 100, true);
        retried.named_from = 100 + HOLD;
        map.insert(0x1000, retried).unwrap();
        // Not to be named yet: no slot noted.
        assert!(map.lookup(0x1000, 100, 3).is_err());
        assert_eq!(map.get(0x1000).unwrap().named_by, 0);
        // Named by slots 3 and 0; one past the table's notes nothing.
        assert!(map.lookup(0x1000, 100 + HOLD, 3).is_ok());
        assert!(map.lookup(0x1000, 100 + HOLD, 0).is_ok());
        assert!(map.lookup(0x1000, 100 + HOLD, TOP_SLOTS).is_ok());
        assert_eq!(map.get(0x1000).unwrap().named_by, 0b1001);
    }

    /// Run F's records: only the bottom level's qword and, for one of ours,
    /// the contribution change (the id, mask and flags stay the title's);
    /// an unknown one becomes 0 and counts as missing only with a mask.
    #[test]
    fn instances_get_our_bottom_levels_and_nothing_else_changes() {
        let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let records = [
            InstanceRecord { transform: identity, id_mask: 0x0800_0000, contribution_flags: 0x0900_0000, structure: 0xd_5d19_b300 },
            InstanceRecord { transform: [0.0; 12], id_mask: 0x1000_001d, contribution_flags: 0x0800_0002, structure: 0xd_5d19_b300 },
            InstanceRecord { transform: identity, id_mask: 0x4000_0000, contribution_flags: 0x0900_0000, structure: 0xd_0000_0100 },
            InstanceRecord { transform: identity, id_mask: 0x0000_0007, contribution_flags: 0x0800_0002, structure: 0xd_0000_0200 },
            InstanceRecord { transform: identity, id_mask: 0x1000_0000, contribution_flags: 0, structure: 0 },
            InstanceRecord { transform: identity, id_mask: 0x0000_0001, contribution_flags: 0, structure: 0xd_5d19_b300 },
        ];
        // The title's bytes, one byte off alignment, as upload memory may be.
        let mut bytes = vec![0u8; 1 + records.len() * INSTANCE_BYTES];
        for (i, r) in records.iter().enumerate() {
            // SAFETY: record i lies inside `bytes` after its first byte.
            unsafe { bytes.as_mut_ptr().add(1 + i * INSTANCE_BYTES).cast::<InstanceRecord>().write_unaligned(*r) };
        }
        let ours = |title: u64| if title == 0xd_5d19_b300 { Ok((0x7_0000_0400u64, 0x12)) } else { Err(Missing::Never) };
        let mut dst = [InstanceRecord { transform: [9.0; 12], id_mask: 9, contribution_flags: 9, structure: 9 }; 8];
        let patched = patch_instances(&bytes[1..], &mut dst, ours);
        let mut never = [0; MISSING_CAUSES];
        never[Missing::Never.index()] = 1;
        assert_eq!(patched, Patched { records: 6, missing_active: 1, missing: never, inactive: 3 });
        for (got, title) in dst.iter().zip(&records) {
            assert_eq!(got.transform, title.transform);
            assert_eq!((got.id_mask, got.contribution_flags >> 24), (title.id_mask, title.contribution_flags >> 24));
        }
        assert_eq!(dst.iter().take(6).map(|r| r.structure).collect::<Vec<_>>(), vec![0x7_0000_0400, 0x7_0000_0400, 0, 0, 0, 0x7_0000_0400]);
        // (Ours name their table; the rest keep the title's contribution.)
        assert_eq!(dst.iter().take(6).map(|r| r.contribution_flags & 0xFF_FFFF).collect::<Vec<_>>(), vec![0x12, 0x12, 0, 2, 0, 0x12]);
        // (Past the records: untouched.)
        assert_eq!(dst[6].structure, 9);
        // Fewer places than records, and a part record: whole ones only.
        let mut two = [dst[7]; 2];
        assert_eq!(patch_instances(&bytes[1..], &mut two, ours).records, 2);
        assert_eq!(patch_instances(&bytes[1..1 + INSTANCE_BYTES + 10], &mut dst, ours).records, 1);
        // (A whole top level's records fit a 2 MiB region of the ring.)
        assert_eq!(TOP_CAPACITY as usize * INSTANCE_BYTES, 2 << 20);
    }

    /// A slot is tied on its address's first build, kept while it is built,
    /// tied again only after `HOLD` frames without a build, and the 17th
    /// address finds none while all are held.
    #[test]
    fn top_levels_tie_to_slots_and_hold_them() {
        let mut slots = TopSlots::default();
        for n in 0..TOP_SLOTS as u64 {
            assert_eq!(slots.tie(0x10_0000 + n * 0x1_0000, 0x4000, 10), Some(Tie { slot: n as usize, changed: true }));
        }
        // Built again: the same slot, nothing to write; another length: written.
        assert_eq!(slots.tie(0x10_0000, 0x4000, 11), Some(Tie { slot: 0, changed: false }));
        assert_eq!(slots.tie(0x10_0000, 0x5000, 12), Some(Tie { slot: 0, changed: true }));
        // The 17th address, while all are held: none.
        assert_eq!(slots.tie(0x90_0000, 0x4000, 12), None);
        assert_eq!(slots.tie(0x90_0000, 0x4000, 10 + HOLD - 1), None);
        // `HOLD` frames on, the slot built longest ago (slot 1) is tied anew.
        assert_eq!(slots.tie(0x90_0000, 0x4000, 10 + HOLD), Some(Tie { slot: 1, changed: true }));
        assert_eq!(slots.slot_of(0x90_0000), Some(1));
        assert_eq!(slots.slot_of(0x11_0000), None);
        assert_eq!(slots.tied(), TOP_SLOTS);
        // The table: nothing traced before a build into a slot is recorded
        // and `HOLD` frames have passed.
        let at = 10 + HOLD;
        assert_eq!(slots.table(at), [[0; 4]; TOP_SLOTS]);
        slots.recorded(1, at, true, false);
        assert_eq!(slots.tie(0x90_0000, 0x4000, at + HOLD), Some(Tie { slot: 1, changed: false }));
        // Then its row: start low and high, length, traced; the others zeros.
        let table = slots.table(at + HOLD);
        assert_eq!(table[1], [0x90_0000, 0, 0x4000, 1]);
        assert_eq!(table[0], [0; 4]);
        // Addresses and lengths that do not read.
        assert_eq!(slots.tie(0, 0x4000, 30), None);
        assert_eq!(slots.tie(0x20_0000, 0, 30), None);
        assert_eq!(slots.tie(0x20_0000, 1 << 32, 30), None);
        // A high address keeps its high dword.
        let mut fresh = TopSlots::default();
        fresh.tie(0xd_5d19_b300, 0x100, 0).unwrap();
        fresh.recorded(0, 0, true, false);
        fresh.tie(0xd_5d19_b300, 0x100, HOLD).unwrap();
        assert_eq!(fresh.table(HOLD)[0], [0x5d19_b300, 0xd, 0x100, 1]);
        assert_eq!(fresh.table(HOLD)[1], [0; 4]);
    }

    /// A slot's row says it is traced only from `HOLD` frames after the
    /// first build into it was recorded, while it was built less than
    /// `HOLD - 1` frames ago; a build not recorded, or something else built
    /// over its address, stops that until a build is recorded again and
    /// `HOLD` frames have passed.
    #[test]
    fn a_slots_row_is_traced_only_once_held_and_while_built() {
        let mut slots = TopSlots::default();
        let (start, len) = (0x10_0000, 0x4000);
        let row = [0x10_0000, 0, 0x4000, 1];
        let tie = slots.tie(start, len, 100).unwrap();
        assert_eq!((tie.slot, tie.changed), (0, true));
        assert_eq!(slots.table(100)[0], [0; 4]);
        // Recorded in frame 100: the hold counts from there, not from later builds.
        slots.recorded(0, 100, true, false);
        for frame in 101..100 + HOLD {
            slots.tie(start, len, frame).unwrap();
            slots.recorded(0, frame, true, false);
            assert_eq!(slots.table(frame)[0], [0; 4], "{frame}");
        }
        slots.tie(start, len, 100 + HOLD).unwrap();
        assert_eq!(slots.table(100 + HOLD)[0], row);
        // Not built again: traced up to `HOLD - 2` frames on, not after (the
        // bottom levels its build named may be let go at `HOLD`).
        assert_eq!(slots.table(100 + 2 * HOLD - 2)[0], row);
        assert_eq!(slots.table(100 + 2 * HOLD - 1)[0], [0; 4]);
        // A build into it not recorded: not traced until one is, then the hold.
        let frame = 100 + 2 * HOLD;
        slots.tie(start, len, frame).unwrap();
        slots.unrecorded(0);
        assert_eq!(slots.table(frame)[0], [0; 4]);
        slots.tie(start, len, frame + 1).unwrap();
        slots.recorded(0, frame + 1, true, false);
        assert_eq!(slots.table(frame + HOLD)[0], [0; 4]);
        slots.tie(start, len, frame + 1 + HOLD).unwrap();
        assert_eq!(slots.table(frame + 1 + HOLD)[0], row);
        // Something else built over its address spoils it; beside it, not.
        assert_eq!(slots.spoil(0x10_4000, 0x100), 0);
        assert_eq!(slots.spoil(0xF_F000, 0x1000), 0);
        assert_eq!(slots.table(frame + 1 + HOLD)[0], row);
        assert_eq!(slots.spoil(0x10_3000, 0x2000), 1);
        assert_eq!(slots.table(frame + 1 + HOLD)[0], [0; 4]);
        // (Still tied to its address: built there again, it is the same slot.)
        assert_eq!(slots.tie(start, len, frame + 2 + HOLD), Some(Tie { slot: 0, changed: false }));
        assert_eq!(slots.tied(), 1);
        // (Out of range: nothing.)
        slots.recorded(TOP_SLOTS, 0, true, false);
        slots.unrecorded(TOP_SLOTS);
    }

    /// The native table has a row for a slot that is tied, built on the
    /// card, trusted and built less than `HOLD - 1` frames ago, and for no
    /// other; it does not wait for the hold, nor read `stale`, nor the late
    /// verdict.
    #[test]
    fn the_native_table_has_a_row_for_a_slot_built_on_the_card_and_trusted() {
        let mut slots = TopSlots::default();
        let (start, len) = (0x10_0000, 0x4000);
        let row = [0x10_0000, 0, 0x4000, 1];
        // Untied, then tied and never recorded: nothing.
        assert_eq!(slots.table_native(100), [[0; 4]; TOP_SLOTS]);
        assert!(!slots.assisting_native(100));
        slots.tie(start, len, 100).unwrap();
        assert_eq!(slots.table_native(100)[0], [0; 4]);
        assert!(!slots.assisting_native(100));
        // Recorded on the CPU's path (a top level from upload memory, or the
        // veto): never traced natively, however whole the older table says.
        slots.recorded(0, 100, true, false);
        assert_eq!(slots.table_native(100 + HOLD)[0], [0; 4]);
        slots.tie(start, len, 100 + HOLD).unwrap();
        assert_eq!(slots.table(100 + HOLD)[0], row, "the older table traces it");
        assert_eq!(slots.table_native(100 + HOLD)[0], [0; 4]);
        // Recorded on the card: a row at once, with no hold and no verdict.
        let frame = 200;
        slots.tie(start, len, frame).unwrap();
        slots.recorded(0, frame, false, true);
        assert_eq!(slots.table(frame)[0], [0; 4], "the older table waits");
        assert_eq!(slots.table_native(frame)[0], row);
        assert!(slots.assisting_native(frame));
        assert_eq!(slots.table_native(frame)[1], [0; 4]);
        // A bottom level it named built again: the older table drops it, the
        // native one keeps the row (the seal takes the slot back on the card).
        assert_eq!(slots.stale(1), 1);
        assert_eq!(slots.table_native(frame)[0], row);
        assert!(slots.assisting_native(frame));
        // Built again (as the seal's row item says), then not built for
        // `HOLD - 1` frames: the row goes, as the older one does.
        slots.tie(start, len, frame + 1).unwrap();
        slots.recorded(0, frame + 1, false, true);
        assert_eq!(slots.table_native(frame + HOLD - 1)[0], row);
        assert_eq!(slots.table_native(frame + HOLD)[0], [0; 4]);
        assert!(!slots.assisting_native(frame + HOLD));
        // A build not recorded loses its trust; recorded again, it is back
        // at once.
        slots.tie(start, len, frame + HOLD).unwrap();
        slots.unrecorded(0);
        assert_eq!(slots.table_native(frame + HOLD)[0], [0; 4]);
        slots.recorded(0, frame + HOLD, false, true);
        assert_eq!(slots.table_native(frame + HOLD)[0], row);
        // Something else built over its address spoils it.
        assert_eq!(slots.spoil(0x10_3000, 0x2000), 1);
        assert_eq!(slots.table_native(frame + HOLD)[0], [0; 4]);
        // A veto's build on the CPU's path takes the card mark away.
        slots.tie(start, len, frame + HOLD + 1).unwrap();
        slots.recorded(0, frame + HOLD + 1, false, true);
        slots.recorded(0, frame + HOLD + 2, false, false);
        assert_eq!(slots.table_native(frame + HOLD + 2)[0], [0; 4]);
    }

    /// The seal's ids: a build over the same title start keeps the id and
    /// steps the generation, an update in place keeps both, a new start takes
    /// a new id, and none is left when all are out; let go gives the id back
    /// a hold later and queues one bottom item of generation 0.
    #[test]
    fn a_build_keeps_its_id_and_an_update_keeps_its_generation() {
        let mut m = Mirror::default();
        // A new start: a new id and its first generation.
        let (a, ga) = m.seal_built(None, false, 100);
        assert_eq!((a, ga), (1, 1));
        let (b, gb) = m.seal_built(None, false, 100);
        assert_eq!((b, gb), (2, 1));
        // The same start built again: the id stays, the generation steps.
        assert_eq!(m.seal_built(Some((a, ga)), false, 101), (a, 2));
        assert_eq!(m.seal_built(Some((a, 2)), false, 102), (a, 3));
        // An update in place keeps both.
        assert_eq!(m.seal_built(Some((a, 3)), true, 103), (a, 3));
        // (An update of what has no id takes one; an id of 0 is none.)
        assert_eq!(m.seal_built(Some((0, 0)), true, 103), (3, 1));
        assert_eq!(m.seal_built(None, true, 103), (4, 1));
        // The generation is never 0.
        let mut g = 3u16;
        for _ in 0..70_000 {
            g = m.seal_built(Some((a, g)), false, 104).1;
            assert_ne!(g, 0);
        }
        // Let go: one bottom item of generation 0, and the id comes back
        // only a hold later; an entry with no id queues nothing.
        assert!(m.sealing.is_empty());
        m.seal_gone(b, 110);
        m.seal_gone(0, 110);
        assert_eq!(m.sealing, [seal::Item::Bottom { id: b, generation: 0, cell: seal::NO_CELL }]);
        // (Ids never handed out go first; every id past the fresh ones comes
        // from those let go.)
        let mut full = Mirror::default();
        let taken: Vec<u16> = (0..65_535).map(|_| full.seal_built(None, false, 100).0).collect();
        assert_eq!(taken.first(), Some(&1));
        assert_eq!(taken.last(), Some(&65_535));
        assert_eq!(full.seal_built(None, false, 100), (0, 0), "none left");
        full.seal_gone(9, 100);
        assert_eq!(full.seal_built(None, false, 100 + HOLD - 1), (0, 0), "not before a hold");
        let (again, generation) = full.seal_built(None, false, 100 + HOLD);
        assert_eq!(again, 9);
        assert_eq!(generation, 2, "the generation is kept across a let go");
    }

    /// The native wiring around the ids: the replaced entry's id is taken
    /// out of it (so its own let go releases none), a refusal gives the id
    /// back as one generation 0 item and frees it a hold later, and an entry
    /// with no id queues nothing.
    #[test]
    fn the_id_carry_releases_an_id_once() {
        let mut m = Mirror::default();
        let mut held = Some(entry(0x1000, 10, false));
        held.as_mut().unwrap().seal = 7;
        held.as_mut().unwrap().generation = 3;
        // Not the native modes: nothing taken.
        assert_eq!(carried_seal(&mut held, false), None);
        assert_eq!(held.as_ref().unwrap().seal, 7);
        // The native modes: taken out, and the entry has none left.
        assert_eq!(carried_seal(&mut held, true), Some((7, 3)));
        assert_eq!(held.as_ref().unwrap().seal, 0);
        // Letting go of the replaced entry now queues nothing.
        let gone = [held.take().unwrap()];
        m.gone_items(&gone, true, 11);
        assert!(m.sealing.is_empty());
        // A refusal gives the carried id back: one item of generation 0.
        m.seal_gone(7, 11);
        assert_eq!(m.sealing, [seal::Item::Bottom { id: 7, generation: 0, cell: seal::NO_CELL }]);
        // (Every id out but that one: it comes back only a hold later.)
        let mut full = Mirror::default();
        for _ in 0..65_535 {
            full.seal_built(None, false, 20);
        }
        full.seal_gone(7, 20);
        assert_eq!(full.seals.take(20 + HOLD - 1), None);
        assert_eq!(full.seals.take(20 + HOLD), Some(7));
    }

    /// Let go queues one generation 0 item for each entry that has an id,
    /// in the native modes alone.
    #[test]
    fn let_go_queues_only_entries_with_an_id() {
        let (mut with, without) = (entry(0x1000, 10, false), entry(0x2000, 10, false));
        with.seal = 5;
        with.generation = 2;
        let gone = [with, without];
        let mut off = Mirror::default();
        off.gone_items(&gone, false, 30);
        assert!(off.sealing.is_empty());
        let mut m = Mirror::default();
        m.gone_items(&gone, true, 30);
        assert_eq!(m.sealing, [seal::Item::Bottom { id: 5, generation: 0, cell: seal::NO_CELL }]);
    }

    /// The build's bottom item names its decode cell's byte (a dword each)
    /// or none, and no id means no item.
    #[test]
    fn the_bottom_item_names_the_cell_byte() {
        let cell = Some(decode::Cell { index: 5, held: false });
        assert_eq!(bottom_item(3, 2, cell), Some(seal::Item::Bottom { id: 3, generation: 2, cell: 20 }));
        assert_eq!(bottom_item(3, 2, None), Some(seal::Item::Bottom { id: 3, generation: 2, cell: seal::NO_CELL }));
        assert_eq!(bottom_item(0, 0, cell), None);
    }

    /// A bottom level moved is sealed by a copy onto itself, only when it
    /// has an id and a generation.
    #[test]
    fn a_move_copies_the_word_onto_itself() {
        let mut moved = entry(0x1000, 10, false);
        assert_eq!(moved_item(&moved), None);
        moved.seal = 4;
        assert_eq!(moved_item(&moved), None);
        moved.generation = 6;
        assert_eq!(moved_item(&moved), Some(seal::Item::Copy { id: 4, generation: 6, from: 4, from_generation: 6 }));
    }

    /// A top level built where another slot's stood spoils that slot (its
    /// row reads zeros at once); a top level built again at its own start
    /// keeps its trust, and one beside it touches nothing.
    #[test]
    fn a_top_level_over_another_slots_memory_spoils_that_slot() {
        let mut slots = TopSlots::default();
        let (a, b, len) = (0x10_0000u64, 0x10_2000u64, 0x4000u64);
        let row_a = [0x10_0000, 0, 0x4000, 1];
        assert_eq!(slots.tie(a, len, 100).unwrap().slot, 0);
        slots.recorded(0, 100, true, false);
        let at = 100 + HOLD;
        slots.tie(a, len, at).unwrap();
        assert_eq!(slots.table(at)[0], row_a);
        // Built again at its own start, or something beside it: kept.
        assert_eq!(slots.spoil_others(a, len), 0);
        assert_eq!(slots.spoil_others(0x10_4000, 0x1000), 0);
        assert_eq!(slots.table(at)[0], row_a);
        // A top level at b, inside a's extent: a's row is zeros from now on.
        assert_eq!(slots.spoil_others(b, len), 1);
        assert_eq!(slots.tie(b, len, at).unwrap().slot, 1);
        assert_eq!(slots.table(at)[0], [0; 4]);
        assert_eq!(slots.table(at)[1], [0; 4]);
        // b is traced once held; a is not, though built again in the hold.
        slots.recorded(1, at, true, false);
        slots.tie(a, len, at + 1).unwrap();
        slots.tie(b, len, at + HOLD).unwrap();
        assert_eq!(slots.table(at + 1)[0], [0; 4]);
        assert_eq!(slots.table(at + HOLD)[1], [0x10_2000, 0, 0x4000, 1]);
    }

    /// A slot whose top level named a bottom level of ours built again,
    /// moved or written over since is not traced until its next recorded
    /// build, which keeps its trust (traced again at once, with no hold).
    #[test]
    fn a_slot_naming_a_rebuilt_bottom_level_waits_for_its_next_build() {
        let mut slots = TopSlots::default();
        let (start, len) = (0x10_0000, 0x4000);
        let row = [0x10_0000, 0, 0x4000, 1];
        slots.tie(start, len, 100).unwrap();
        slots.recorded(0, 100, true, false);
        let at = 100 + HOLD;
        slots.tie(start, len, at).unwrap();
        assert_eq!(slots.table(at)[0], row);
        assert!(slots.assisting(at));
        // Another slot's bit, one not tied: nothing.
        assert_eq!(slots.stale(0b10), 0);
        assert_eq!(slots.table(at)[0], row);
        // Its own: untraced at once, and no longer assisting.
        assert_eq!(slots.stale(0b11), 1);
        assert_eq!(slots.table(at)[0], [0; 4]);
        assert!(!slots.assisting(at));
        // Its next recorded build: traced again in the same frame.
        slots.tie(start, len, at).unwrap();
        slots.recorded(0, at, true, false);
        assert_eq!(slots.table(at)[0], row);
        assert!(slots.assisting(at));
    }

    /// The table assists the walks only while a traced row's slot holds a
    /// whole build: held, stale, not recorded or the veto's, it bounds
    /// nothing, and the veto's row is left out of the table.
    #[test]
    fn the_slots_assist_only_with_a_whole_build_traced() {
        let mut slots = TopSlots::default();
        let (start, len) = (0x10_0000, 0x4000);
        slots.tie(start, len, 100).unwrap();
        slots.recorded(0, 100, true, false);
        // Held: not yet.
        assert!(!slots.assisting(100 + HOLD - 1));
        slots.tie(start, len, 100 + HOLD).unwrap();
        assert!(slots.assisting(100 + HOLD));
        assert_eq!(slots.rows_left_out(100 + HOLD), 0);
        // The veto built into it: its row is left out (a trace of it could
        // only end on the veto's box), so it bounds nothing and no walk
        // into it traces.
        slots.recorded(0, 100 + HOLD, false, false);
        assert!(!slots.assisting(100 + HOLD));
        assert_eq!(slots.table(100 + HOLD)[0], [0; 4]);
        assert_eq!(slots.rows_left_out(100 + HOLD), 1);
        // Whole again: its row is back and it assists; built too long ago: not.
        slots.recorded(0, 100 + HOLD, true, false);
        assert_eq!(slots.table(100 + HOLD)[0], [0x10_0000, 0, 0x4000, 1]);
        assert_eq!(slots.rows_left_out(100 + HOLD), 0);
        assert!(slots.assisting(100 + HOLD));
        assert!(!slots.assisting(100 + 2 * HOLD - 1));
        // A build not recorded: not.
        slots.unrecorded(0);
        assert!(!slots.assisting(100 + HOLD));
        // (Nothing tied: never.)
        assert!(!TopSlots::default().assisting(0));
    }

    /// A top level is built whole only when its records are an array the
    /// size of a top level of ours, read whole, and every one that can be
    /// hit names a bottom level of ours; else as the veto alone, by reason.
    #[test]
    fn top_levels_are_built_whole_or_as_the_veto() {
        let top = TopBuild { dest: 0xd_5d19_b300, title_len: 0x5_0000, flags: 0x04, instances: Ok((0x2_4000_0040, 3)) };
        assert_eq!(top_asked(&top), Ok((0x2_4000_0040, 3)));
        assert_eq!(top_asked(&TopBuild { instances: Ok((0x2_4000_0040, TOP_CAPACITY)), ..top }), Ok((0x2_4000_0040, TOP_CAPACITY)));
        // Refused before anything is read, each for its reason.
        assert_eq!(top_asked(&TopBuild { instances: Err(Refused::Layout), ..top }), Err(Refused::Layout));
        for count in [0, TOP_CAPACITY + 1] {
            assert_eq!(top_asked(&TopBuild { instances: Ok((0x2_4000_0040, count)), ..top }), Err(Refused::Instances));
        }
        for at in [0, u64::MAX - 100] {
            assert_eq!(top_asked(&TopBuild { instances: Ok((at, 3)), ..top }), Err(Refused::Unread));
        }
        // The title's three records: two name bottom levels of ours.
        let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let records = [
            InstanceRecord { transform: identity, id_mask: 0x0800_0000, contribution_flags: 0x0900_0000, structure: 0xd_0000_0100 },
            InstanceRecord { transform: identity, id_mask: 0x1000_001d, contribution_flags: 0x0800_0002, structure: 0xd_0000_0200 },
            InstanceRecord { transform: identity, id_mask: 0x4000_0000, contribution_flags: 0x0900_0000, structure: 0xd_0000_0300 },
        ];
        let mut bytes = vec![0u8; records.len() * INSTANCE_BYTES];
        for (i, r) in records.iter().enumerate() {
            // SAFETY: record i lies inside `bytes`.
            unsafe { bytes.as_mut_ptr().add(i * INSTANCE_BYTES).cast::<InstanceRecord>().write_unaligned(*r) };
        }
        let mut ring = [InstanceRecord { transform: [0.0; 12], id_mask: 0, contribution_flags: 0, structure: 0 }; 3];
        // Every one ours: the whole of it, three instances.
        let all = |title: u64| Ok((title + 0x7_0000_0000, leaves::NO_LEAVES));
        let patched = patch_instances(&bytes, &mut ring, all);
        assert_eq!(top_as(top_asked(&top).map(|(_, count)| count), Some(patched)), TopAs::Whole(3));
        assert_eq!(ring[2].structure, 0xd_0000_0300 + 0x7_0000_0000);
        // One that can be hit is not ours: the veto, for what is missing.
        let two = |title: u64| if title != 0xd_0000_0200 { Ok((title + 0x7_0000_0000, leaves::NO_LEAVES)) } else { Err(Missing::Inside) };
        let patched = patch_instances(&bytes, &mut ring, two);
        let mut inside = [0; MISSING_CAUSES];
        inside[Missing::Inside.index()] = 1;
        assert_eq!(top_as(Ok(3), Some(patched)), TopAs::Missing(inside));
        // One that cannot be hit missing is no matter.
        let masked = InstanceRecord { id_mask: 0x0000_001d, ..records[1] };
        // SAFETY: record 1 lies inside `bytes`.
        unsafe { bytes.as_mut_ptr().add(INSTANCE_BYTES).cast::<InstanceRecord>().write_unaligned(masked) };
        let patched = patch_instances(&bytes, &mut ring, two);
        assert_eq!(top_as(Ok(3), Some(patched)), TopAs::Whole(3));
        // A record short, none read, or a refusal on the way: the veto.
        let short = patch_instances(&bytes[..2 * INSTANCE_BYTES], &mut ring, all);
        assert_eq!(top_as(Ok(3), Some(short)), TopAs::Veto(Refused::ShortRecords));
        assert_eq!(top_as(Ok(3), None), TopAs::Veto(Refused::ShortRecords));
        for why in Refused::ALL {
            assert_eq!(top_as(Err(why), Some(patched)), TopAs::Veto(why));
        }
    }

    /// A top level's records are read only when one upload allocation holds
    /// them whole; anywhere else they are refused as not in upload memory,
    /// apart from the count's own refusal.
    #[test]
    fn records_are_read_only_from_upload_memory() {
        let bytes = 3 * INSTANCE_BYTES as u64;
        let block = Some((0x2_4000_0000usize, 0x1_0000usize));
        // Whole inside, to the allocation's last byte.
        assert_eq!(records_in_upload(0x2_4000_0040, bytes, block), Ok(()));
        assert_eq!(records_in_upload(0x2_4001_0000 - bytes, bytes, block), Ok(()));
        // In no allocation, running past its end, or before it begins.
        assert_eq!(records_in_upload(0x2_4000_0040, bytes, None), Err(Refused::NotInUpload));
        assert_eq!(records_in_upload(0x2_4001_0000 - bytes + 8, bytes, block), Err(Refused::NotInUpload));
        assert_eq!(records_in_upload(0x2_3fff_fff0, bytes, block), Err(Refused::NotInUpload));
        assert_eq!(records_in_upload(u64::MAX - 8, bytes, block), Err(Refused::NotInUpload));
        // Each refusal has its own name on the stats line.
        let names: std::collections::HashSet<&str> = Refused::ALL.iter().map(|r| r.name()).collect();
        assert_eq!(names.len(), Refused::ALL.len());
        assert_eq!(Refused::ALL.iter().enumerate().find(|(i, r)| r.index() != *i), None);
    }

    /// A call's top levels are counted as built (whole, or the veto by
    /// reason) only when recorded, said a frame, and taken back.
    #[test]
    fn top_counts_are_said_and_taken_back() {
        let mut tally = TopTally::default();
        tally.made(TopAs::Whole(1000));
        tally.made(TopAs::Whole(3000));
        tally.made(TopAs::Veto(Refused::NoRoom));
        // One whose bottom levels are missing, 340 instances, by cause.
        let mut by = [0; MISSING_CAUSES];
        by[Missing::NotYet { retried: false }.index()] = 300;
        by[Missing::NotYet { retried: true }.index()] = 20;
        by[Missing::Inside.index()] = 10;
        by[Missing::Never.index()] = 2;
        by[Missing::Refused(Refused::NoCopy).index()] = 6;
        by[Missing::Refused(Refused::NoRoom).index()] = 2;
        tally.made(TopAs::Missing(by));
        assert_eq!((tally.missing, tally.missing_instances), (1, 340));
        tally.unslotted = 1;
        assert_eq!(tally.jobs(), 4);
        tally.add(true);
        // Not recorded: counted as that alone.
        TopTally { whole: 1, instances: 5, ..TopTally::default() }.add(false);
        // Three walk dispatches bound to the slots, one to none; one of
        // those to the slots with a vetoed slot's row left out.
        for (slotted, left_out) in [(true, false), (false, false), (true, true), (true, false)] {
            walk_bound(slotted, left_out);
        }
        let said = topped_said(2.0, 3);
        assert!(
            said.contains(
                "top built 2.0 a frame, whole 1.0 (2000 instances each), vetoed 1.0 (bottom levels missing 0.5 (340 instances each: not yet named 320 \
                 (retried 20), inside another 10, refused 8 (no copy 6, no room 2), never built 2), no room 0.5)"
            ),
            "{said}"
        );
        assert!(said.contains("slots tied 3 of 16, none free 0.5 a frame, not recorded 1"), "{said}");
        assert!(said.contains("walk dispatches bound to the slots 1.5, to none 0.5 a frame (with a slot's row left out for its veto or a pending verdict 0.5)"), "{said}");
        let again = topped_said(1.0, 0);
        assert!(again.contains("top built 0.0 a frame, whole 0.0 (0 instances each), vetoed 0.0 (none)"), "{again}");
        assert!(again.contains("none free 0.0 a frame, not recorded 0"), "{again}");
        assert!(again.contains("walk dispatches bound to the slots 0.0, to none 0.0 a frame (with a slot's row left out for its veto or a pending verdict 0.0)"), "{again}");
        assert!(
            again.contains(
                "on the card 0.0 a frame (0 instances each; verdicts up to 8 frames late; not run 0.0 (0 since the last line), \
                 no copy at the build 0.0 (0 since the last line))"
            ),
            "{again}"
        );

        // Top levels built on the card: counted as built when made (800
        // instances in two), and as what they were when their verdicts come
        // in. (Here, and not in a test of its own: the counts are global,
        // and the asserts above and below read exact text.)
        let mut cards = TopTally::default();
        cards.made(TopAs::Card(500));
        cards.made(TopAs::Card(300));
        assert_eq!((cards.card, cards.card_instances, cards.jobs()), (2, 800, 2));
        // (Not recorded: counted as that alone.)
        TopTally { card: 1, card_instances: 9, ..TopTally::default() }.add(false);
        cards.add(true);
        // A whole one, one missing 7 never built, one that was short, a pass
        // that never ran, one with no copy, and a list not recorded.
        let mut never = [0; MISSING_CAUSES];
        never[Missing::Never.index()] = 7;
        card_verdict(records::Verdict::As(TopAs::Whole(500)), 500);
        card_verdict(records::Verdict::As(TopAs::Missing(never)), 300);
        card_verdict(records::Verdict::As(TopAs::Veto(Refused::ShortRecords)), 300);
        card_verdict(records::Verdict::NotRun, 300);
        card_verdict(records::Verdict::Unread, 300);
        card_verdict(records::Verdict::Unrecorded, 300);
        let said = topped_said(2.0, 0);
        assert!(
            said.contains(
                "top built 1.0 a frame, whole 0.5 (500 instances each), vetoed 1.5 (bottom levels missing 0.5 (7 instances each: not yet named 0 \
                 (retried 0), inside another 0, refused 0, never built 7), no copy 0.5, short records 0.5); on the card 1.0 a frame (400 instances \
                 each; verdicts up to 8 frames late; not run 0.5 (1 since the last line), no copy at the build 0.5 (1 since the last line))"
            ),
            "{said}"
        );
        assert!(said.contains("not recorded 1;"), "{said}");
    }

    /// Every instance that names no bottom level of ours has one cause: ours
    /// there but not to be named yet (moved, or a retried static's), inside
    /// ours for a structure below, our last build there refused (by reason,
    /// until ours is put in), or never; the refusals noted are bounded.
    #[test]
    fn each_missing_bottom_level_has_its_cause() {
        let mut map = StructureMap::default();
        // Ours moved to new memory, and a retried static's: not yet.
        let mut moved = entry(0x100, 100, false);
        moved.named_from = 100 + HOLD;
        map.insert(0x1000, moved).unwrap();
        let mut retried = entry(0x100, 100, true);
        retried.named_from = 100 + HOLD;
        retried.retried = true;
        map.insert(0x2000, retried).unwrap();
        assert_eq!(map.lookup(0x1000, 101, 0), Err(Missing::NotYet { retried: false }));
        assert_eq!(map.lookup(0x2000, 101, 0), Err(Missing::NotYet { retried: true }));
        // Into ours for the structure at 0x1000; just past its end, never.
        assert_eq!(map.lookup(0x1080, 101, 0), Err(Missing::Inside));
        assert_eq!(map.lookup(0x1100, 101, 0), Err(Missing::Never));
        assert_eq!(map.lookup(0x800, 101, 0), Err(Missing::Never));
        // Refused: the last reason, until ours is put in there.
        map.refused(0x3000, Refused::NoCopy);
        assert_eq!(map.lookup(0x3000, 101, 0), Err(Missing::Refused(Refused::NoCopy)));
        map.refused(0x3000, Refused::NoRoom);
        assert_eq!(map.lookup(0x3000, 101, 0), Err(Missing::Refused(Refused::NoRoom)));
        map.insert(0x3000, entry(0x100, 101, false)).unwrap();
        assert_eq!(map.lookup(0x3000, 101, 0).map(|(va, _)| va), Ok(0x1_0000_0100));
        // (Let go since, not refused: never.)
        assert!(map.remove(0x3000).is_some());
        assert_eq!(map.lookup(0x3000, 101, 0), Err(Missing::Never));
        // (No address: nothing noted.)
        map.refused(0, Refused::Unread);
        assert_eq!(map.lookup(0, 101, 0), Err(Missing::Never));
        // Bounded: the most kept, one noted again is no new one, and one
        // more forgets one before it.
        for i in 0..REFUSED_MOST as u64 {
            map.refused(0x10_0000 + i * 0x100, Refused::Align);
        }
        map.refused(0x10_0000, Refused::Stride);
        assert_eq!(map.lookup(0x10_0000, 101, 0), Err(Missing::Refused(Refused::Stride)));
        assert_eq!(map.lookup(0x10_0100, 101, 0), Err(Missing::Refused(Refused::Align)));
        map.refused(0x9_0000_0000, Refused::Layout);
        // (One older cause is forgotten, not the rest.)
        // (Which one is not said: at most one of these is gone.)
        let kept = (0..REFUSED_MOST as u64).filter(|i| map.refused_cause(0x10_0000 + i * 0x100).is_some()).count();
        assert!(kept >= REFUSED_MOST - 1, "{kept}");
        assert_eq!(map.lookup(0x9_0000_0000, 101, 0), Err(Missing::Refused(Refused::Layout)));
        // Every cause has its own place among the counts.
        let mut places: Vec<usize> = [Missing::NotYet { retried: false }, Missing::NotYet { retried: true }, Missing::Inside, Missing::Never]
            .into_iter()
            .chain(Refused::ALL.map(Missing::Refused))
            .map(Missing::index)
            .collect();
        places.sort_unstable();
        assert_eq!(places, (0..MISSING_CAUSES).collect::<Vec<_>>());
    }

    /// Record i goes to place i whatever becomes of it: ours swapped in,
    /// missing (counted by cause, only with a mask) and inactive records
    /// stay where they were, everything but the bottom level as it was.
    #[test]
    fn instances_keep_their_order_with_the_missing_in_place() {
        let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        // (Each record's id is its index, to see where it lands.)
        let record = |i: u32, mask: u32, structure: u64| InstanceRecord { transform: identity, id_mask: mask << 24 | i, contribution_flags: i, structure };
        let records = [
            record(0, 0xff, 0xd_0000_0100),
            record(1, 0x01, 0xd_0000_0200),
            record(2, 0x00, 0xd_0000_0300),
            record(3, 0x10, 0),
            record(4, 0x08, 0xd_0000_0400),
            record(5, 0x02, 0xd_0000_0500),
            record(6, 0x04, 0xd_0000_0100),
        ];
        let mut bytes = vec![0u8; records.len() * INSTANCE_BYTES];
        for (i, r) in records.iter().enumerate() {
            // SAFETY: record i lies inside `bytes`.
            unsafe { bytes.as_mut_ptr().add(i * INSTANCE_BYTES).cast::<InstanceRecord>().write_unaligned(*r) };
        }
        let lookup = |title: u64| match title {
            0xd_0000_0100 => Ok((0x7_0000_0100, 0x77)),
            0xd_0000_0200 => Err(Missing::NotYet { retried: false }),
            0xd_0000_0300 => Err(Missing::Never),
            0xd_0000_0400 => Err(Missing::Refused(Refused::NoCopy)),
            _ => Err(Missing::Inside),
        };
        let mut dst = [record(9, 9, 9); 7];
        let patched = patch_instances(&bytes, &mut dst, lookup);
        let mut by = [0; MISSING_CAUSES];
        by[Missing::NotYet { retried: false }.index()] = 1;
        by[Missing::Refused(Refused::NoCopy).index()] = 1;
        by[Missing::Inside.index()] = 1;
        assert_eq!(patched, Patched { records: 7, missing_active: 3, missing: by, inactive: 2 });
        assert_eq!(patched.missing.iter().sum::<u32>(), patched.missing_active);
        for (got, title) in dst.iter().zip(&records) {
            assert_eq!((got.transform, got.id_mask, got.contribution_flags >> 24), (title.transform, title.id_mask, title.contribution_flags >> 24));
        }
        assert_eq!(dst.map(|r| r.structure), [0x7_0000_0100, 0, 0, 0, 0, 0, 0x7_0000_0100]);
        // (Ours carry the table's contribution; the missing keep the title's.)
        assert_eq!(dst.map(|r| r.contribution_flags & 0xFF_FFFF), [0x77, 1, 2, 3, 4, 5, 0x77]);
    }

    /// The map names ours with the contribution of its table of leaves, its
    /// 256-byte step, or NO_LEAVES for ours without one; and the records a
    /// top level is built from carry it, in order, the title's id, mask and
    /// flags kept.
    #[test]
    fn ours_is_named_with_its_table_of_leaves() {
        let mut map = StructureMap::default();
        let mut with = entry(0x100, 100, false);
        with.leaves = Some(Alloc { pool: 0, offset: 0x2_0300, size: 0x400, va: 0x9_0002_0300 });
        map.insert(0x1000, with).unwrap();
        map.insert(0x2000, entry(0x100, 100, false)).unwrap();
        assert_eq!(map.named(0x1000, 100, 0), Ok((0x1_0000_0100, 0x203)));
        assert_eq!(map.named(0x2000, 100, 0), Ok((0x1_0000_0100, leaves::NO_LEAVES)));
        assert_eq!(map.named(0x3000, 100, 0), Err(Missing::Never));
        // A table moved into ours of the same address goes on naming it.
        map.get_mut(0x2000).unwrap().leaves = Some(Alloc { pool: 0, offset: 0, size: 0x100, va: 0x9_0000_0000 });
        assert_eq!(map.named(0x2000, 101, 0).map(|(_, c)| c), Ok(0));
        // Through the records: id 5 mask 0x40 flags 0x09, its contribution ours.
        let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let records = [
            InstanceRecord { transform: identity, id_mask: 0x4000_0005, contribution_flags: 0x0900_0002, structure: 0x1000 },
            InstanceRecord { transform: identity, id_mask: 0x0800_0006, contribution_flags: 0x0800_0000, structure: 0x2000 },
        ];
        let mut bytes = vec![0u8; records.len() * INSTANCE_BYTES];
        for (i, r) in records.iter().enumerate() {
            // SAFETY: record i lies inside `bytes`.
            unsafe { bytes.as_mut_ptr().add(i * INSTANCE_BYTES).cast::<InstanceRecord>().write_unaligned(*r) };
        }
        let mut dst = [records[0]; 2];
        let patched = patch_instances(&bytes, &mut dst, |at| map.named(at, 102, 0));
        assert_eq!((patched.records, patched.missing_active), (2, 0));
        assert_eq!(dst.map(|r| (r.id_mask, r.contribution_flags)), [(0x4000_0005, 0x0900_0203), (0x0800_0006, 0x0800_0000)]);
    }

    /// The cycle that kept a moved bottom level from ever being named: ours
    /// moved to new memory, built again by the title every frame, reuses its
    /// memory (an update stays one), is named the whole hold after the move
    /// and not later; a retried static's memory, and a retried build, wait
    /// for the frame of what stands there.
    #[test]
    fn a_moved_structure_is_reused_and_named_a_hold_after_its_move() {
        // Frame 100: ours outgrew its memory (0x1000 bytes), so it moved.
        let grown = entry(0x100, 99, false);
        assert_eq!(reusable(Some(&grown), false, 100, 0x2000), None);
        let named = named_from_after(false, true, None, 100);
        assert_eq!(named, 100 + HOLD);
        let mut map = StructureMap::default();
        let mut moved = entry(0x100, 100, false);
        moved.named_from = named;
        map.insert(0x1000, moved).unwrap();
        // Every frame on, the title updates it: ours reuses its memory, the
        // update is kept, and it is named from the hold after the move on.
        let shape = Signature::of(&[triangles()]);
        for frame in 101..100 + 3 * HOLD {
            let held = map.remove(0x1000).unwrap();
            let reused = reusable(Some(&held), false, frame, 0x800);
            assert_eq!(reused, Some(held.alloc), "frame {frame}");
            assert_eq!(bottom_how(Some(&held), &shape, ALLOW_UPDATE | PERFORM_UPDATE, 0x1000, 0x1000).0, Over::Update);
            let named_from = named_from_after(false, reused.is_none(), reused.and(Some(held.named_from)), frame);
            assert_eq!(named_from, 100 + HOLD, "frame {frame}");
            let mut again = Entry::new(0x100, held.alloc, shape.clone(), ALLOW_UPDATE, frame, false);
            again.named_from = named_from;
            map.insert(0x1000, again).unwrap();
            let named = map.lookup(0x1000, frame, 0);
            assert_eq!(named.is_ok(), frame >= 100 + HOLD, "frame {frame}");
        }
        // Built where the title builds and never moved: named at once.
        assert_eq!(named_from_after(false, false, None, 101), 0);
        assert_eq!(named_from_after(false, false, Some(0), 101), 0);
        // A retried static's memory: not before its frame, by any build.
        let mut retried = entry(0x100, 100, true);
        retried.retried = true;
        retried.named_from = 100 + HOLD;
        assert_eq!(reusable(Some(&retried), false, 100 + HOLD - 1, 0x800), None);
        assert_eq!(reusable(Some(&retried), false, 100 + HOLD, 0x800), Some(retried.alloc));
        // A retried build: only into memory whose build has surely run.
        let mut waiting = entry(0x100, 100, false);
        waiting.named_from = 100 + HOLD;
        assert_eq!(reusable(Some(&waiting), true, 101, 0x800), None);
        assert_eq!(reusable(Some(&waiting), true, 100 + HOLD, 0x800), Some(waiting.alloc));
        assert_eq!(named_from_after(true, false, Some(0), 100), 100 + HOLD);
        // Too small, or nothing there: new memory.
        assert_eq!(reusable(Some(&waiting), false, 101, 0x1001), None);
        assert_eq!(reusable(None, false, 101, 1), None);
    }

    /// A structure of ours under a top level the title builds is taken out
    /// with every other its extent overlaps; nothing for an empty range.
    #[test]
    fn what_a_top_level_is_built_over_is_taken_out() {
        let mut map = StructureMap::default();
        for (start, len) in [(0x1000, 0x800), (0x2000, 0x1000), (0x4000, 0x100)] {
            assert!(map.insert(start, entry(len, 0, false)).unwrap().is_empty());
        }
        assert!(map.take_overlapping(0x3000, 0x3000).is_empty());
        assert!(map.take_overlapping(0x3000, 0x2000).is_empty());
        let gone = map.take_overlapping(0x1400, 0x2800);
        // (The one inside goes; the build below it is cut short, kept.)
        assert_eq!(gone.iter().map(|e| e.title_len).collect::<Vec<_>>(), vec![0x1000]);
        assert_eq!((map.len(), map.get(0x1000).map(|e| e.title_len), map.get(0x4000).map(|e| e.title_len)), (2, Some(0x400), Some(0x100)));
        // Over its start: gone.
        let gone = map.take_overlapping(0x0800, 0x1100);
        assert_eq!(gone.iter().map(|e| e.title_len).collect::<Vec<_>>(), vec![0x400]);
        assert_eq!(map.len(), 1);
    }

    /// The run's trace, frame 10828: the title compacts its dynamic bottom
    /// levels back to back at their real sizes, and each copy's length was
    /// the size its slot held then, longer than the title's spacing (0x30ac0
    /// where the next copy came 0xc200 on). Every address the title's records
    /// named after it is ours now: the compactions are cut where the next one
    /// begins and at ours that begins inside them, the build below is cut
    /// where the first compaction begins, and nothing the title still names
    /// is dropped.
    #[test]
    fn compactions_packed_back_to_back_keep_every_structure() {
        let mut map = StructureMap::default();
        // Frame 10825's builds, the second still named in 10828.
        map.insert(0xd_6ca4_9c00, entry(0x5_6800, 10825, false)).unwrap();
        map.insert(0xd_6caa_0400, entry(0x6_9c00, 10825, false)).unwrap();
        // Ours at the compactions' sources (built at the builder's size of a fresh build).
        for (source, len) in [(0xd_72b5_3400, 0x4_0000), (0xd_72bc_e400, 0x8000), (0xd_72c1_e000, 0x1000), (0xd_72f7_1000, 0x4000), (0xd_7300_0000, 0x1000)] {
            map.insert(source, entry(len, 10827, false)).unwrap();
        }
        // The copies of frame 10828, in the trace's order, with its lengths.
        for (dest, len, source) in [
            (0xd_6ca7_cc00, 0x3_0ac0, 0xd_72b5_3400),
            (0xd_6ca8_8e00, 0x7040, 0xd_72bc_e400),
            (0xd_6ca8_ba00, 0xc40, 0xd_7300_0000),
            (0xd_6ca9_f800, 0x8c0, 0xd_72c1_e000),
            (0xd_6ca9_fc00, 0x3680, 0xd_72f7_1000),
        ] {
            assert!(map.alias(dest, len, source).unwrap().is_empty(), "{dest:#x}");
        }
        // The lengths the trace's extents read afterwards, and the build below cut.
        for (start, len) in [
            (0xd_6ca4_9c00, 0x3_3000),
            (0xd_6ca7_cc00, 0xc200),
            (0xd_6ca8_8e00, 0x2c00),
            (0xd_6ca8_ba00, 0xc40),
            (0xd_6ca9_f800, 0x400),
            (0xd_6ca9_fc00, 0x800),
            (0xd_6caa_0400, 0x6_9c00),
        ] {
            assert_eq!(map.get(start).map(|e| e.title_len), Some(len), "{start:#x}");
        }
        // What the records named: never built #1, #2 and #4, inside another #1.
        for named in [0xd_6ca7_cc00, 0xd_6ca8_8e00, 0xd_6ca9_f800, 0xd_6caa_0400] {
            assert!(map.lookup(named, 10828, 0).is_ok(), "{named:#x}");
        }
        // Cut: the build below, the first copy at 0xd6caa0400 and again by the
        // second, the second by the third, the fourth by the fifth and the
        // fifth at 0xd6caa0400 (none of them clamped: each fits its source).
        assert_eq!(map.take_cuts(), (6, 0));
    }

    /// The run's trace, frame 10830: a compaction into 0xd6d5ce000 took the
    /// slot's 0x6fd00 bytes, over the start of the title's structure at
    /// +0x15400 that the records named after it, and the update in place
    /// that followed kept that length. The copy is cut at ours there, the
    /// update keeps the cut length, and the structure above stays ours.
    #[test]
    fn a_compaction_longer_than_its_room_is_cut_at_ours_above() {
        let (dest, above, source) = (0xd_6d5c_e000u64, 0xd_6d5e_3400u64, 0xd_75e3_1000u64);
        let mut map = StructureMap::default();
        // Frame 10825: the structure that stood at `dest`, and the one above it.
        map.insert(dest, entry(0x1_5400, 10825, false)).unwrap();
        map.insert(above, entry(0x8_4c00, 10825, false)).unwrap();
        map.insert(source, entry(0x8_0000, 10829, false)).unwrap();
        // The copy replaces what stood at `dest` and nothing else.
        let dropped = map.alias(dest, 0x6_fd00, source).unwrap();
        assert_eq!(dropped.iter().map(|e| e.title_len).collect::<Vec<_>>(), vec![0x1_5400]);
        assert_eq!(map.get(dest).map(|e| (e.title_len, e.len_bound)), Some((0x1_5400, true)));
        // The update in place: keyed by the shorter, the cut length.
        let up = PERFORM_UPDATE | ALLOW_UPDATE;
        let held = map.remove(dest);
        let len = kept_title_len(held.as_ref(), up, dest, dest, 0x6_fd00);
        assert_eq!(len, 0x1_5400);
        assert!(map.insert(dest, entry(len, 10830, false)).unwrap().is_empty());
        // What the records named: inside another #2, ours now.
        assert!(map.lookup(above, 10830, 0).is_ok());
        assert_eq!(map.get(above).map(|e| e.title_len), Some(0x8_4c00));
        assert_eq!(map.take_cuts(), (1, 0));
        // A compaction longer than its source: cut to the source's length.
        map.insert(0x10_0000, entry(0x2000, 10830, false)).unwrap();
        assert!(map.alias(0x20_0000, 0x9000, 0x10_0000).unwrap().is_empty());
        assert_eq!(map.get(0x20_0000).map(|e| e.title_len), Some(0x2000));
        assert_eq!(map.take_cuts(), (0, 1));
        // A static moved by a compaction takes the copy's length: an upper bound.
        map.insert(0x30_0000, entry(0x800, 10830, true)).unwrap();
        assert!(!map.get(0x30_0000).unwrap().len_bound);
        assert!(map.alias(0x40_0000, 0x400, 0x30_0000).unwrap().is_empty());
        assert!(map.get(0x40_0000).unwrap().len_bound);
    }

    /// The run's trace, frame 10919: compactions whose slot did not read
    /// dropped ours at both ends, and the title named the copies after. Ours
    /// at the source now moves by its own length, bounded as a slot's size
    /// is: cut at ours above the copy, never by ours at the source itself.
    #[test]
    fn an_unsized_compaction_moves_ours_by_its_own_length() {
        let (dest, above, source) = (0x10_0000u64, 0x10_3000u64, 0x20_0000u64);
        let mut map = StructureMap::default();
        map.insert(above, entry(0x1000, 1, false)).unwrap();
        map.insert(source, entry(0x8000, 1, false)).unwrap();
        // The bound, worked out before anything changes: cut at ours above.
        assert_eq!(map.compacted_len(dest, 0x8000, source), Some((0x3000, false, Some((above, 0x1000)))));
        assert_eq!(map.compacted_len(dest, 0x1_0000, source), Some((0x3000, true, Some((above, 0x1000)))));
        // Ours at the source is what moves, not what cuts it.
        assert_eq!(map.compacted_len(source - 0x1000, 0x4000, source), Some((0x4000, false, None)));
        // Lengths that do not read.
        assert_eq!(map.compacted_len(0, 0x100, source), None);
        assert_eq!(map.compacted_len(dest, 0, source), None);
        assert_eq!(map.compacted_len(u64::MAX - 0x10, 0x100, source), None);
        // Nothing counted until a move happens.
        assert_eq!(map.take_cuts(), (0, 0));
        // The move, by ours' own length: cut where ours above begins, kept.
        let len = map.get(source).map(|e| e.title_len).unwrap();
        assert!(map.alias(dest, len, source).unwrap().is_empty());
        assert_eq!(map.get(dest).map(|e| (e.title_len, e.len_bound)), Some((0x3000, true)));
        assert!(map.get(source).is_none());
        assert_eq!(map.get(above).map(|e| e.title_len), Some(0x1000));
        assert_eq!(map.take_cuts(), (1, 0));
        // Nothing of ours at the source: nothing moves.
        assert!(map.alias(0x30_0000, 0x1000, source).is_none());
    }

    /// First fit in aligned steps; memory let go is taken again only `HOLD`
    /// frames later, joined to its neighbours; one longer than a pool asks
    /// for a pool of its own.
    #[test]
    fn pool_memory_is_reused_only_after_the_hold() {
        let mut pools = Suballocator::default();
        assert_eq!(pools.alloc(100, 0), Err(Short::Pool));
        assert_eq!(pools.add_pool(0, POOL_BYTES), None);
        assert_eq!(pools.add_pool(0x1_0000_0080, POOL_BYTES), None);
        assert_eq!(pools.add_pool(0x1_0000_0000, POOL_BYTES), Some(0));
        let a = pools.alloc(100, 0).unwrap();
        let b = pools.alloc(256, 0).unwrap();
        let c = pools.alloc(257, 0).unwrap();
        assert_eq!((a.offset, a.size, a.va), (0, 256, 0x1_0000_0000));
        assert_eq!((b.offset, b.size), (256, 256));
        assert_eq!((c.offset, c.size), (512, 512));
        // Let go in frame 3: still held until frame 3 + HOLD.
        assert!(pools.free(a, 3));
        assert!(pools.free(b, 3));
        assert_eq!(pools.held_bytes(), 512);
        assert_eq!(pools.alloc(512, 3 + HOLD - 1).unwrap().offset, 1024);
        // Then free again, the two joined into one run at the front.
        assert_eq!(pools.alloc(512, 3 + HOLD).unwrap().offset, 0);
        assert_eq!(pools.held_bytes(), 0);
        // Memory that is not ours is not taken.
        assert!(!pools.free(Alloc { pool: 5, offset: 0, size: 256, va: 0 }, 20));
        assert!(!pools.free(Alloc { pool: 0, offset: POOL_BYTES, size: 256, va: 0 }, 20));
        // A pool's worth and more: a pool of its own; once made, taken from it.
        assert_eq!(pools.alloc(POOL_BYTES + 1, 20), Err(Short::Dedicated(POOL_BYTES + 256)));
        assert_eq!(pools.add_pool(0x2_0000_0000, POOL_BYTES + 256), Some(1));
        let big = pools.alloc(POOL_BYTES + 1, 20).unwrap();
        assert_eq!((big.pool, big.va), (1, 0x2_0000_0000));
        // The first pool full: another is asked for.
        let rest = pools.free_bytes();
        assert!(pools.alloc(rest, 20).is_ok());
        assert_eq!(pools.alloc(256, 20), Err(Short::Pool));
        assert_eq!(pools.pools(), 2);
    }

    /// Runs given back join where they touch and are refused where they
    /// overlap what is free already.
    #[test]
    fn free_runs_join_and_refuse_overlaps() {
        let mut pool = Pool { va: 0x1000_0000, bytes: 0x1000, free: vec![] };
        assert!(pool.give_back(0x200, 0x100));
        assert!(pool.give_back(0x400, 0x100));
        assert!(pool.give_back(0x300, 0x100));
        assert_eq!(pool.free, vec![(0x200, 0x300)]);
        assert!(!pool.give_back(0x250, 0x10));
        assert!(!pool.give_back(0x100, 0x101));
        assert!(!pool.give_back(0xF00, 0x200));
        assert!(!pool.give_back(0x600, 0));
        assert!(pool.give_back(0x100, 0x100));
        assert_eq!(pool.free, vec![(0x100, 0x400)]);
        assert_eq!(pool.take(0x400), Some(0x100));
        assert!(pool.free.is_empty());
    }

    /// Statics wait the oldest first, are replaced where they wait, are
    /// counted lost past the most kept, and are forgotten where the title
    /// built over them.
    #[test]
    fn refused_statics_wait_their_turn() {
        let build = |dest: u64| StaticBuild { dest, title_len: 0x100, flags: 0x14, geometries: vec![triangles()] };
        let mut retry = StaticRetry::default();
        for n in 0..STATIC_RETRY_MOST as u64 {
            assert!(retry.push(build(0x1000 + n * 0x100)));
        }
        assert!(!retry.push(build(0x90_0000)));
        assert_eq!((retry.len(), retry.lost()), (STATIC_RETRY_MOST, 1));
        // The same structure again: replaced where it waits, nothing lost.
        assert!(retry.push(StaticBuild { flags: 0x04, ..build(0x1100) }));
        assert_eq!(retry.len(), STATIC_RETRY_MOST);
        // The oldest first.
        let taken = retry.take(2);
        assert_eq!(taken.iter().map(|b| (b.dest, b.flags)).collect::<Vec<_>>(), vec![(0x1000, 0x14), (0x1100, 0x04)]);
        // Still no room: back at the front, in order.
        retry.give_back(taken);
        assert_eq!(retry.take(1)[0].dest, 0x1000);
        // The title built over two of them (one from below): forgotten.
        assert_eq!(retry.forget_overlapping(0x1180, 0x100), 2);
        assert_eq!(retry.take(1)[0].dest, 0x1300);
        assert_eq!(retry.forget_overlapping(0x1400, 0), 0);
        assert!(retry.take(usize::MAX).len() < STATIC_RETRY_MOST);
        assert_eq!(retry.len(), 0);
    }

    /// Direct3D's description of a plan at the card's addresses, refused
    /// where a copy is not placed aligned.
    #[cfg(windows)]
    #[test]
    fn a_plan_fills_dxrs_description() {
        let plan = geometry_plan(&GeometryDesc { transform: 0x3_0000_0040, ..triangles() }, zeros).unwrap();
        let at = Placed { indices: 0x9_0000_0004, vertices: 0x9_1000_0004, transform: 0x9_2000_0010 };
        let desc = geometry_fill(&plan, at).unwrap();
        // SAFETY: a triangle description fills the union's triangles.
        let t = unsafe { desc.Anonymous.Triangles };
        assert_eq!((desc.Type.0, desc.Flags.0), (0, 1));
        // (The indices are the decode pass's 32 bits.)
        assert_eq!((t.IndexFormat.0, t.VertexFormat.0, t.IndexCount, t.VertexCount), (42, 6, 300, 120));
        assert_eq!((t.IndexBuffer, t.VertexBuffer.StartAddress, t.VertexBuffer.StrideInBytes, t.Transform3x4), (0x9_0000_0004, 0x9_1000_0004, 12, 0x9_2000_0010));
        for bad in [Placed { indices: 0x9_0000_0002, ..at }, Placed { vertices: 0x9_1000_0002, ..at }, Placed { transform: 0x9_2000_0008, ..at }, Placed { vertices: 0, ..at }] {
            assert!(matches!(geometry_fill(&plan, bad), Err(Refused::Align)));
        }
        let veto = veto_box();
        assert!(veto.MinX < -1e29 && veto.MaxZ > 1e29);
    }

    /// DXR sizes a bottom level of run F's v16 geometry (a stride of 0x8008)
    /// as the decode pass hands it over: 32-bit indices and three floats 12
    /// bytes apart, on a card with ray tracing; nothing is built.
    #[cfg(windows)]
    #[test]
    fn dxr_sizes_a_decoded_geometry() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::core::Interface;
        let g = GeometryDesc { vertex_format: 16, vertex_stride: 0x8008, ..triangles() };
        let plan = geometry_plan(&g, zeros).unwrap();
        let at = Placed { indices: 0x9_0000_1000, vertices: 0x9_1000_0000, transform: 0 };
        let desc = geometry_fill(&plan, at).unwrap();
        // SAFETY: a triangle description fills the union's triangles.
        let t = unsafe { desc.Anonymous.Triangles };
        assert_eq!((t.IndexFormat.0, t.VertexFormat.0, t.VertexBuffer.StrideInBytes), (42, 6, 12));
        // SAFETY: a device of our own, asked for its features and sizes; the
        // description lives for the call.
        unsafe {
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                return;
            }
            let Some(device5) = device.and_then(|d| d.cast::<ID3D12Device5>().ok()) else { return };
            let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
            let asked = device5.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, (&raw mut o5).cast(), size_of_val(&o5) as u32).is_ok();
            if !asked || o5.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_0.0 {
                return;
            }
            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(0),
                NumDescs: 1,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: &desc },
            };
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
            assert!(info.ResultDataMaxSizeInBytes > 0);
        }
    }

    /// The tier is said as Direct3D numbers it, and nothing is on before a
    /// device noted one (the test process makes none and sets no switch).
    #[test]
    fn the_tier_is_said_and_nothing_is_on_without_a_device() {
        assert_eq!(tier_name(0), "none");
        assert_eq!(tier_name(-3), "none");
        assert_eq!(tier_name(10), "1.0");
        assert_eq!(tier_name(11), "1.1");
        assert!(!on());
    }

    /// A ring region hands out in order within its frame, aligned, starts
    /// from the front in another frame, and says when it is used up.
    #[test]
    fn a_ring_region_hands_out_in_order_and_starts_again_each_frame() {
        let mut bump = Bump { frame: 0, used: 0, bytes: 1024 };
        assert_eq!(bump.take(5, 100, 256), Some(0));
        assert_eq!(bump.take(5, 100, 256), Some(256));
        assert_eq!(bump.take(5, 0, 16), Some(368));
        // (369 used: the next 256-aligned is 512, and 600 more do not fit.)
        assert_eq!(bump.take(5, 600, 256), None);
        assert_eq!(bump.take(5, 512, 256), Some(512));
        assert_eq!(bump.take(5, 1, 1), None);
        // The region's frame comes round again: from the front.
        assert_eq!(bump.take(13, 1024, 256), Some(0));
        assert_eq!(bump.take(13, 1, 1), None);
        assert_eq!(bump.take(21, 1025, 256), None);
        // (Nothing past the address space; an align of 0 is one of 1.)
        let mut huge = Bump { frame: 1, used: u64::MAX - 4, bytes: u64::MAX };
        assert_eq!(huge.take(1, 16, 256), None);
        assert_eq!(Bump { frame: 1, used: 3, bytes: 8 }.take(1, 2, 0), Some(3));
    }

    /// A scratch region that ran short is made twice as large, or as large
    /// as the build wanted, never below the first size and never past the
    /// most.
    #[test]
    fn a_short_scratch_region_grows_to_twice_or_to_what_was_wanted() {
        assert_eq!(grown(SCRATCH_FIRST, 1), Some(2 * SCRATCH_FIRST));
        assert_eq!(grown(SCRATCH_FIRST, 3 * SCRATCH_FIRST + 1), Some(3 * SCRATCH_FIRST + STRUCTURE_ALIGN));
        assert_eq!(grown(0, 1), Some(SCRATCH_FIRST));
        assert_eq!(grown(SCRATCH_MOST / 2, 1), Some(SCRATCH_MOST));
        assert_eq!(grown(SCRATCH_MOST, 1), None);
        assert_eq!(grown(SCRATCH_FIRST, SCRATCH_MOST + 1), None);
        assert_eq!(grown(SCRATCH_FIRST, u64::MAX), None);
    }

    /// Pools are asked for when one runs short and ahead of that when free
    /// memory runs low, one at a time and never past the most made.
    #[test]
    fn pools_are_asked_for_short_or_low_one_at_a_time_up_to_the_most() {
        let plenty = POOL_LOW;
        assert_eq!(pool_ask(plenty, 0, false, None), None);
        assert_eq!(pool_ask(POOL_LOW - 1, 0, false, None), Some(POOL_BYTES));
        assert_eq!(pool_ask(plenty, 0, false, Some(Short::Pool)), Some(POOL_BYTES));
        assert_eq!(pool_ask(plenty, 0, false, Some(Short::Dedicated(3 * POOL_BYTES))), Some(3 * POOL_BYTES));
        // One asked for already: no second.
        assert_eq!(pool_ask(0, 0, true, Some(Short::Pool)), None);
        // At the most: none, low or short, and no dedicated one past it.
        assert_eq!(pool_ask(0, POOLS_MOST, false, None), None);
        assert_eq!(pool_ask(0, POOLS_MOST - POOL_BYTES, false, Some(Short::Pool)), Some(POOL_BYTES));
        assert_eq!(pool_ask(0, POOLS_MOST - POOL_BYTES, false, Some(Short::Dedicated(POOL_BYTES + 256))), None);
        assert_eq!(pool_ask(0, u64::MAX, false, Some(Short::Dedicated(1))), None);
    }

    /// A bottom level's geometries are planned with the copy of each range,
    /// whole or not at all: a range no copy holds, a geometry refused, or
    /// no geometry says why.
    #[test]
    fn a_bottom_levels_geometry_is_planned_with_its_copies() {
        let moved = GeometryDesc { transform: 0x3_0000_0040, index_format: 0, index_count: 0, vertex_count: 6, ..triangles() };
        let geometries = [triangles(), moved];
        // Every range has a copy: the copies are what `find` was asked, in order.
        let mut asked = Vec::new();
        let got = planned(
            &geometries,
            |at, len| {
                asked.push((at, len));
                Some(at)
            },
            zeros,
            None,
        )
        .unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!((got[0].indices, got[0].vertices, got[0].transform), (Some(0x2_0000_1000), 0x2_0010_0000, None));
        assert_eq!((got[1].indices, got[1].transform), (None, Some(0x3_0000_0040)));
        assert_eq!(asked, vec![(0x2_0000_1000, 600), (0x2_0010_0000, 119 * 12 + 12), (0x2_0010_0000, 5 * 12 + 12), (0x3_0000_0040, 48)]);
        // A range no copy holds: none of the level is built.
        assert_eq!(planned(&geometries, |at, _| (at != 0x3_0000_0040).then_some(at), zeros, None).err(), Some(Refused::NoCopy));
        assert_eq!(planned(&geometries, |at, _| (at != 0x2_0010_0000).then_some(at), zeros, None).err(), Some(Refused::NoCopy));
        // A geometry refused says its own reason; no geometry is the layout's.
        let boxes = GeometryDesc { kind: 1, ..triangles() };
        assert_eq!(planned(&[triangles(), boxes], |at, _| Some(at), zeros, None).err(), Some(Refused::Boxes));
        assert_eq!(planned(&[], |at, _| Some(at), zeros, None).err(), Some(Refused::Layout));
    }

    /// The title's update is ours only over ours of the same flags and
    /// shape, built allowing it, in place; otherwise it is built anew,
    /// keeping allow update.
    #[test]
    fn an_update_is_done_only_over_ours_of_the_same_shape() {
        let shape = Signature::of(&[triangles()]);
        let held = |flags: u32| Entry::new(0x100, alloc(0x1_0000_1000, 0x1000), shape.clone(), flags, 0, false);
        // (Perform update is not kept as what ours is.)
        assert_eq!(held(0x21).flags, 0x01);
        assert!(held(0x21).allows_update);
        assert!(!held(0x04).allows_update);
        let at = 0x5000;
        // Nothing of ours there, or the title builds anew: built, allowing update as the title asks.
        assert_eq!(bottom_how(None, &shape, 0x21, at, at), (Over::Fresh, 0x01));
        assert_eq!(bottom_how(Some(&held(0x01)), &shape, 0x01, at, at), (Over::Fresh, 0x01));
        // Ours takes it: updated over itself.
        assert_eq!(bottom_how(Some(&held(0x01)), &shape, 0x21, at, at), (Over::Update, 0x21));
        assert_eq!(bottom_how(Some(&held(0x05)), &shape, 0x25, at, at), (Over::Update, 0x25));
        // Another shape, other flags, not allowing it, into another place: built anew.
        let other = Signature::of(&[GeometryDesc { vertex_count: 121, ..triangles() }]);
        assert_eq!(bottom_how(Some(&held(0x01)), &other, 0x21, at, at), (Over::Rebuild, 0x01));
        assert_eq!(bottom_how(Some(&held(0x05)), &shape, 0x21, at, at), (Over::Rebuild, 0x01));
        assert_eq!(bottom_how(Some(&held(0x04)), &shape, 0x24, at, at), (Over::Rebuild, 0x04));
        assert_eq!(bottom_how(Some(&held(0x01)), &shape, 0x21, at, at + 0x100), (Over::Rebuild, 0x01));
        // (The title's build allowed compaction, which ours never keeps: its
        // update is still ours.)
        assert_eq!(bottom_how(Some(&held(dxr_flags(0x03, false))), &shape, 0x23, at, at), (Over::Update, 0x21));
    }

    /// Statics refused for room are taken oldest first, a call's worth at a
    /// time, and planned again: one whose copy is gone is refused for good,
    /// the rest are built from what they owned.
    #[test]
    fn the_retry_queue_is_taken_oldest_first_and_replanned() {
        let mut retry = StaticRetry::default();
        for n in 0..RETRIES_A_CALL as u64 + 3 {
            let geometry = GeometryDesc { vertices: 0x2_0010_0000 + n * 0x1_0000, ..triangles() };
            assert!(retry.push(StaticBuild { dest: 0x10_0000 + n * 0x1000, title_len: 0x800, flags: 0x14, geometries: vec![geometry] }));
        }
        let taken = retry.take(RETRIES_A_CALL);
        assert_eq!(taken.len(), RETRIES_A_CALL);
        assert_eq!((taken[0].dest, taken[RETRIES_A_CALL - 1].dest), (0x10_0000, 0x10_0000 + (RETRIES_A_CALL as u64 - 1) * 0x1000));
        assert_eq!(retry.len(), 3);
        // The second's vertices have no copy any more: refused for good.
        let gone = 0x2_0011_0000;
        let replanned: Vec<Result<usize, Refused>> =
            taken.iter().map(|b| planned(&b.geometries, |at, _| (at != gone).then_some(at), zeros, None).map(|g| g.len())).collect();
        assert_eq!(replanned[0], Ok(1));
        assert_eq!(replanned[1], Err(Refused::NoCopy));
        assert!(replanned[2..].iter().all(|r| *r == Ok(1)));
        // Those still without room go back in front of the three left.
        retry.give_back(taken.into_iter().skip(2).collect());
        assert_eq!(retry.take(1)[0].dest, 0x10_2000);
        assert_eq!(retry.len(), RETRIES_A_CALL - 3 + 3);
    }

    /// Check mode's places: each program its own on its first bind and the
    /// same after, key 0 and the programs past the most kept at place 0;
    /// the counts read whole only when the high dword held still, and taken
    /// as what they rose by (a count that reads lower is read again later).
    #[test]
    fn check_counts_have_a_place_a_program_and_are_taken_as_they_rise() {
        let mut places = CheckPlaces::default();
        assert_eq!(places.place(0), 0);
        assert_eq!(places.place(0xabc), 1);
        assert_eq!(places.place(0xdef), 2);
        assert_eq!(places.place(0xabc), 1);
        for key in 3..CHECK_PROGRAMS as u64 {
            assert_eq!(places.place(0x1000 + key), key as u32);
        }
        // Full: a new key counts at 0, a kept one still at its own.
        assert_eq!(places.place(0x9999), 0);
        assert_eq!(places.place(0xdef), 2);
        assert_eq!(places.keys.len(), CHECK_PROGRAMS);
        // The whole buffer is every place's counts.
        assert_eq!(CHECK_BYTES, (CHECK_PROGRAMS * COUNTS * 8) as u64);
        assert_eq!(joined(1, 5, 1), Some((1 << 32) + 5));
        assert_eq!(joined(1, 5, 2), None);
        let mut last = 0;
        assert_eq!(risen(10, &mut last), 10);
        assert_eq!(risen(25, &mut last), 15);
        // (a carry not yet in the high dword: nothing, and 25 stays the last)
        assert_eq!(risen(3, &mut last), 0);
        assert_eq!(last, 25);
        assert_eq!(risen((1 << 32) + 3, &mut last), (1 << 32) + 3 - 25);
        // The card's order of counts, every one of them mapped once.
        assert_eq!(COUNTS, 46);
        assert_eq!(CHECK_BYTES, (CHECK_PROGRAMS * 46 * 8) as u64);
        let counts: [u64; COUNTS] = std::array::from_fn(|n| n as u64 + 1);
        let c = RtCheck::of(7, &counts);
        let got = [
            c.traced,
            c.missed,
            c.vetoed,
            c.candidates,
            c.before_bound,
            c.on_miss,
            c.unassisted,
            c.slot_changes,
            c.guided,
            c.instance_bad,
            c.leaf_refused,
            c.entered,
            c.leaf_given,
            c.revisit_done,
            c.declined_instance,
            c.declined_triangle,
            c.late_commit,
            c.late_candidate,
            c.leaf_tested,
            c.t_off,
            c.uv_off,
            c.facing_off,
            c.visits,
            c.long,
            c.native,
            c.commits,
            c.nat_own,
            c.mask_wrong,
            c.rounds,
            c.not_whole,
            c.native_lost,
            c.own_stray,
            c.own_later,
            c.own_procedural,
            c.own_unmapped,
            c.own_root,
            c.own_no_table,
            c.own_entry_out,
            c.own_no_entry,
            c.own_not_element,
            c.own_other_leaf,
            c.lost_on_miss,
            c.own_named_low,
            c.own_named_other,
            c.own_named_none,
            c.place_moved,
        ];
        assert_eq!(got, std::array::from_fn::<u64, COUNTS, _>(|n| n as u64 + 1));
        assert_eq!(c.key, 7);
    }

    /// A call's counts: what was built counts by how, a call recorded
    /// nowhere counts its builds refused for room, and the clause says it
    /// all a frame and takes it back.
    #[test]
    fn a_calls_counts_are_said_and_taken_back() {
        let mut tally = Tally::default();
        tally.made(Over::Fresh, false);
        tally.made(Over::Update, false);
        tally.made(Over::Update, false);
        tally.made(Over::Rebuild, false);
        tally.made(Over::Fresh, true);
        tally.refused(Refused::NoCopy);
        assert_eq!((tally.built, tally.updated, tally.rebuilt, tally.statics), (1, 2, 1, 1));
        let mut nowhere = Tally { lost: 2, ..Tally::default() };
        nowhere.made(Over::Fresh, false);
        nowhere.unrecorded(1);
        assert_eq!((nowhere.built, nowhere.lost, nowhere.refused[Refused::NoRoom.index()]), (0, 2, 1));
        tally.add();
        nowhere.add();
        let said = mirrored_said(2.0, 3, 5 << 20, 4, (3, 1));
        assert!(said.starts_with("bottom built 0.5, updated 1.0, rebuilt 0.5 a frame; updates over nothing 0.0 a frame; statics built 1, retried 0, lost 2, waiting 4"), "{said}");
        assert!(said.contains("refused a frame: no copy 0.5, no room 0.5;"), "{said}");
        assert!(said.contains("; room short a frame: scratch 0.0, pool 0.0; copies aliased"), "{said}");
        assert!(said.contains(" (unsized 0), cloned "), "{said}");
        assert!(said.contains("waiting 4 (of the title's builds 0);"), "{said}");
        assert!(
            said.contains("(unsized 0); trimmed 1.5 a frame (compactions cut to their source 0.5); compacted from nothing 0.0 (waiting 0.0, refused 0.0, none 0.0) a frame;"),
            "{said}"
        );
        assert!(said.ends_with("held 3 structures, 5 MiB"), "{said}");
        // Taken: the next says nothing happened.
        assert!(mirrored_said(1.0, 0, 0, 0, (0, 0)).contains("bottom built 0.0, updated 0.0, rebuilt 0.0 a frame; updates over nothing 0.0 a frame; statics built 0, retried 0, lost 0"));
    }

    /// A build waiting for room moves with its structure's compaction, and
    /// is forgotten by what is written over it.
    #[test]
    fn a_waiting_build_moves_with_its_compaction() {
        let mut retry = StaticRetry::default();
        assert!(retry.push(StaticBuild { dest: 0x1000, title_len: 0x400, flags: 0x14, geometries: vec![triangles()] }));
        // A zero length, a null address or no build there: nothing moves.
        assert!(!retry.moved(0x1000, 0x9000, 0));
        assert!(!retry.moved(0x1000, 0, 0x100));
        assert!(!retry.moved(0x5000, 0x9000, 0x100));
        assert!(retry.moved(0x1000, 0x9000, 0x100));
        // It waits for its new place, and no longer for the old.
        assert!(!retry.moved(0x1000, 0xa000, 0x100));
        assert_eq!(retry.forget_overlapping(0x1000, 0x400), 0);
        assert_eq!(retry.forget_overlapping(0x9080, 0x10), 1);
        assert_eq!(retry.len(), 0);
    }

    /// Past the most, a refusal forgets one older cause, not all of them.
    #[test]
    fn refusals_past_the_most_forget_one() {
        let mut map = StructureMap::default();
        for n in 0..=REFUSED_MOST as u64 {
            map.refused(0x1000 + n * 0x100, Refused::NoRoom);
        }
        let kept = (0..=REFUSED_MOST as u64).filter(|n| map.refused_cause(0x1000 + n * 0x100).is_some()).count();
        assert_eq!(kept, REFUSED_MOST);
        assert_eq!(map.refused_cause(0x1000 + REFUSED_MOST as u64 * 0x100), Some(Refused::NoRoom));
    }

    /// A refusal is said where it was, until ours is built there.
    #[test]
    fn a_refusal_is_said_where_it_was() {
        let mut map = StructureMap::default();
        assert_eq!(map.refused_cause(0x4000), None);
        map.refused(0x4000, Refused::NoRoom);
        assert_eq!(map.refused_cause(0x4000), Some(Refused::NoRoom));
        map.insert(0x4000, entry(0x100, 100, false)).unwrap();
        assert_eq!(map.refused_cause(0x4000), None);
    }

    /// An update over itself keeps the compacted extent ours has, so the
    /// compacted structure packed behind it is not dropped.
    #[test]
    fn an_update_in_place_keeps_the_compacted_extent() {
        let (d, c, p) = (0xd_6c29_0000u64, 3584u64, 9216u64);
        let n = d + 4608;
        let up = PERFORM_UPDATE | ALLOW_UPDATE;
        let build = || {
            let mut map = StructureMap::default();
            map.insert(0x10_0000, entry(p, 100, false)).unwrap();
            map.insert(0x20_0000, entry(p, 100, false)).unwrap();
            assert!(map.alias(d, c, 0x10_0000).is_some());
            assert!(map.alias(n, c, 0x20_0000).is_some());
            map
        };
        let mut map = build();
        let held = map.remove(d);
        assert_eq!(kept_title_len(held.as_ref(), up, d, d, p), c);
        assert!(map.insert(d, entry(c, 101, false)).unwrap().is_empty());
        assert!(map.lookup(n, 101, 0).is_ok());
        // Control: keyed by the fresh size, the neighbour is dropped.
        let mut map = build();
        map.remove(d);
        map.insert(d, entry(p, 101, false)).unwrap();
        assert!(matches!(map.lookup(n, 101, 0), Err(Missing::Inside)));
        // Anything but an update over itself is keyed by the length asked.
        let mut map = build();
        let held = map.remove(d);
        assert_eq!(kept_title_len(held.as_ref(), up, d, d + 64, p), p);
        assert_eq!(kept_title_len(held.as_ref(), ALLOW_UPDATE, d, d, p), p);
        assert_eq!(kept_title_len(None, up, d, d, p), p);
    }

    /// A structure of ours at `start`, `len` title bytes, in memory at `va`.
    fn ours_at(map: &mut StructureMap, start: u64, len: u64, va: u64) {
        let mut e = entry(len, 100, false);
        e.alloc = alloc(va, 0x1000);
        map.insert(start, e).unwrap();
    }

    /// A map of every kind of answer: ours (one with a table of leaves),
    /// two not yet to be named, refusals (one over ours), high addresses.
    fn a_map_of_every_answer() -> StructureMap {
        let mut map = StructureMap::default();
        ours_at(&mut map, 0x1000, 0x100, 0x1_0000_1000);
        map.get_mut(0x1000).unwrap().leaves = Some(Alloc { pool: 0, offset: 0x2_0300, size: 0x400, va: 0x9_0002_0300 });
        ours_at(&mut map, 0x2000, 0x40, 0x1_0000_2000);
        ours_at(&mut map, 0xd_5d19_b300, 0x5_0000, 0x1_0000_3000);
        let mut moved = entry(0x100, 100, false);
        moved.alloc = alloc(0x1_0000_4000, 0x1000);
        moved.named_from = 100 + HOLD;
        map.insert(0x3000, moved).unwrap();
        let mut retried = entry(0x100, 100, true);
        retried.alloc = alloc(0x1_0000_5000, 0x1000);
        retried.named_from = 100 + HOLD;
        retried.retried = true;
        map.insert(0x4000, retried).unwrap();
        map.refused(0x5000, Refused::NoCopy);
        map.refused(0x1010, Refused::Boxes);
        map.refused(0xe_0000_0000, Refused::NoRoom);
        map
    }

    /// The card's table says of every address what the map says of it, in
    /// the same order: an exact entry (ours, or not yet), a refusal, inside
    /// ours, never; before and after its entries may be named. A cause
    /// round-trips its index.
    #[test]
    fn the_lookup_answers_as_the_map_does() {
        for index in 0..MISSING_CAUSES {
            assert_eq!(Missing::from_index(index as u32).index(), index);
        }
        assert_eq!(Missing::from_index(MISSING_CAUSES as u32), Missing::Never);
        assert_eq!(Missing::from_index(u32::MAX), Missing::Never);
        for frame in [101, 100 + HOLD] {
            let mut map = a_map_of_every_answer();
            let table = map.card_table(frame, false);
            // Sorted, one row an entry and one a refusal.
            assert_eq!((table.rows.len(), table.refused.len()), (5, 3));
            assert!(table.rows.windows(2).all(|w| (w[0][1], w[0][0]) < (w[1][1], w[1][0])));
            assert!(table.refused.windows(2).all(|w| (w[0][1], w[0][0]) < (w[1][1], w[1][0])));
            // Every start, and each side of it and of its end.
            let mut addrs = vec![0, 1, u64::MAX, 0xe_0000_0000, 0xe_0000_0001, 0x1010, 0x5000, 0x5001];
            for (start, len) in [(0x1000u64, 0x100u64), (0x2000, 0x40), (0x3000, 0x100), (0x4000, 0x100), (0xd_5d19_b300, 0x5_0000)] {
                addrs.extend([start - 1, start, start + 1, start + len / 2, start + len - 1, start + len, start + len + 1]);
            }
            for addr in addrs {
                assert_eq!(records::looked_up(&table, addr), map.named(addr, frame, 0), "{addr:#x} in frame {frame}");
            }
        }
        // The one with a table of leaves says its contribution.
        let map = a_map_of_every_answer();
        assert_eq!(records::looked_up(&map.card_table(101, false), 0x1000), Ok((0x1_0000_1000, 0x203)));
        // A length past 32 bits is clamped, not wrapped.
        let mut big = StructureMap::default();
        ours_at(&mut big, 0x10_0000, 0x2_0000_0000, 0x1_0000_1000);
        assert_eq!(big.card_table(100, false).rows[0][2], u32::MAX);
    }

    /// The native table says every row of ours is ours whatever `named_from`
    /// says, and carries the id and the generation in word 7; the older
    /// table is as it was (word 7 zero, a structure not yet named says why).
    #[test]
    fn the_native_table_gives_the_tag_before_named_from() {
        let mut map = a_map_of_every_answer();
        map.get_mut(0x1000).unwrap().seal = 7;
        map.get_mut(0x1000).unwrap().generation = 0x0102;
        // (Held back from the top levels until 100 + HOLD: a row not yet.)
        map.get_mut(0x3000).unwrap().seal = 65_535;
        map.get_mut(0x3000).unwrap().generation = 3;
        let old = map.card_table(101, false);
        let native = map.card_table(101, true);
        assert_eq!(old.rows.len(), native.rows.len());
        assert!(old.rows.iter().all(|r| r[7] == 0), "no tag in the older table");
        let row = |t: &records::LookupTable, start: u32| *t.rows.iter().find(|r| r[0] == start && r[1] == 0).unwrap();
        // Not yet in the older table, ours in the native one, with its address.
        assert_eq!(row(&old, 0x3000)[3], Missing::NotYet { retried: false }.index() as u32);
        assert_eq!(row(&old, 0x3000)[4], 0);
        assert_eq!(row(&native, 0x3000)[3], records::OURS);
        assert_eq!((row(&native, 0x3000)[4], row(&native, 0x3000)[5]), (0x4000, 1));
        assert_eq!(row(&native, 0x3000)[7], 65_535 | 3 << 16);
        assert_eq!(row(&native, 0x4000)[3], records::OURS);
        // The tag: the id low, the generation high; none for one with no id.
        assert_eq!(row(&native, 0x1000)[7], 7 | 0x0102 << 16);
        assert_eq!(row(&native, 0x2000)[7], 0);
        // Everything else of a row, and the refusals, are the older table's.
        for (a, b) in old.rows.iter().zip(&native.rows) {
            if a[3] == records::OURS {
                assert_eq!(a[..7], b[..7]);
            }
        }
        assert_eq!(old.refused, native.refused);
        // From 100 + HOLD the older table agrees on the status as well.
        assert_eq!(row(&map.card_table(100 + HOLD, false), 0x3000)[3], records::OURS);
    }

    /// Tables built on the card name nothing until their verdicts come in:
    /// idle frames count only up to the oldest table still waiting, so
    /// nothing is let go on their account; a verdict sets the use and the
    /// slot's bit of the structures its pass named, and clears the slot's
    /// bit of the others that table held.
    #[test]
    fn the_table_names_what_its_verdict_says() {
        let mut map = a_map_of_every_answer();
        // Tables built in frames 105 and 106 are waiting: every structure,
        // named last in 100, is idle only up to 105 (5 frames, short of HOLD).
        map.card_marks(105);
        map.card_marks(106);
        assert!(map.card_waiting());
        assert!(map.evict(120, 1 << 40).is_empty());
        // The verdict of the table of 105 into slot 3: its rows are the
        // map's, and its pass named the first row (0x1000) and the last.
        let rows: Vec<u64> = map.card_table(105, false).rows.iter().map(|r| u64::from(r[0]) | u64::from(r[1]) << 32).collect();
        assert_eq!(rows, [0x1000, 0x2000, 0x3000, 0x4000, 0xd_5d19_b300]);
        map.get_mut(0x2000).unwrap().named_by = 1 << 3;
        map.card_named(105, 3, &rows, &[0b1_0001]);
        map.card_resolved(105);
        let a = map.get(0x1000).unwrap();
        assert_eq!((a.named_frame, a.named_by), (105, 1 << 3));
        // Named by no row: the slot's bit is gone, its use is as it was.
        let b = map.get(0x2000).unwrap();
        assert_eq!((b.named_frame, b.named_by), (100, 0));
        assert_eq!(map.get(0xd_5d19_b300).unwrap().named_frame, 105);
        // The table of 106 is still waiting: idle counts up to it (and to
        // no more than twice HOLD frames back), so nothing named last in
        // 100 is let go before it, and is after.
        assert!(map.card_waiting());
        assert!(map.evict(123, 1 << 40).is_empty());
        // An older frame never lowers the use; a slot past the table's names
        // nothing; a table without the row leaves the entry as it is.
        map.card_named(90, 4, &rows, &[0b1_1111]);
        map.card_named(105, TOP_SLOTS, &rows, &[0]);
        map.card_named(105, 5, &[], &[]);
        assert_eq!(map.get(0x1000).unwrap().named_frame, 105);
        assert_eq!(map.get(0x1000).unwrap().named_by & (1 << 5), 0);
        // Once every verdict is in, idle counts up to the frame itself: the
        // three named last in 100 go, those named in 105 stay.
        map.card_resolved(106);
        assert!(!map.card_waiting());
        assert_eq!(map.evict(105 + HOLD - 1, 1 << 40).len(), 3);
        assert_eq!(map.len(), 2);
    }

    /// A table whose verdict never comes in stops holding structures back
    /// after a while (three times `HOLD` frames).
    #[test]
    fn a_table_without_a_verdict_stops_holding_after_a_while() {
        let mut map = a_map_of_every_answer();
        map.card_marks(100);
        assert!(map.evict(100 + 2 * HOLD, 1 << 40).is_empty());
        assert_eq!(map.evict(100 + 3 * HOLD, 1 << 40).len(), 5);
    }

    /// The table's generation moves with everything that changes what the
    /// table would say, and with nothing else.
    #[test]
    fn the_tables_generation_moves_with_the_map() {
        let mut map = StructureMap::default();
        // Whether `change` moved it.
        fn moved(map: &mut StructureMap, change: impl FnOnce(&mut StructureMap)) -> bool {
            let was = map.generation();
            change(map);
            map.generation() != was
        }
        assert!(moved(&mut map, |m| ours_at(m, 0x1000, 0x100, 0x1_0000_1000)));
        assert!(moved(&mut map, |m| ours_at(m, 0x2000, 0x100, 0x1_0000_2000)));
        // What changes an entry (its address, its table of leaves).
        assert!(moved(&mut map, |m| {
            m.get_mut(0x1000).unwrap().leaves = None;
        }));
        assert!(moved(&mut map, |m| m.refused(0x3000, Refused::NoCopy)));
        // One put in over what overlaps it drops that.
        assert!(moved(&mut map, |m| ours_at(m, 0x1080, 0x100, 0x1_0000_3000)));
        // A removal of nothing, a take of nothing, an eviction of nothing,
        // naming and marking and the table itself change nothing.
        assert!(!moved(&mut map, |m| assert!(m.remove(0x9000).is_none())));
        assert!(!moved(&mut map, |m| assert!(m.take_overlapping(0x9000, 0x9100).is_empty())));
        assert!(!moved(&mut map, |m| assert!(m.take_overlapping(0x9100, 0x9000).is_empty())));
        assert!(!moved(&mut map, |m| assert!(m.evict(101, 1 << 40).is_empty())));
        assert!(!moved(&mut map, |m| assert!(m.alias(0x8000, 0x100, 0x9000).is_none())));
        assert!(!moved(&mut map, |m| {
            let _ = m.named(0x1080, 101, 0);
        }));
        assert!(!moved(&mut map, |m| {
            m.card_marks(101);
            m.card_resolved(101);
        }));
        assert!(!moved(&mut map, |m| drop(m.card_table(101, false))));
        // What takes one out or moves it.
        assert!(moved(&mut map, |m| assert!(m.take_overlapping(0x2000, 0x2100).len() == 1)));
        assert!(moved(&mut map, |m| assert!(m.alias(0x8000, 0x100, 0x1080).is_some())));
        assert!(moved(&mut map, |m| assert!(m.remove(0x8000).is_some())));
        ours_at(&mut map, 0x1000, 0x100, 0x1_0000_1000);
        assert!(moved(&mut map, |m| assert_eq!(m.evict(100 + HOLD, 1).len(), 1)));
    }

    /// A slot built on the card assists only once its pass said the top
    /// level whole, and says so no more after a build that is not on the
    /// card, another verdict, or a slot tied to another top level.
    #[test]
    fn a_card_slot_assists_only_after_a_whole_verdict() {
        let mut slots = TopSlots::default();
        let (start, len) = (0x10_0000, 0x4000);
        slots.tie(start, len, 100).unwrap();
        slots.recorded(0, 100, false, true);
        let at = 100 + HOLD;
        slots.tie(start, len, at).unwrap();
        // Held long enough, but nothing said yet: no row (its trace could
        // only end on the veto), so not.
        assert_eq!(slots.table(at)[0], [0; 4]);
        assert_eq!(slots.rows_left_out(at), 1);
        assert!(!slots.assisting(at));
        // A verdict of another top level at the slot: ignored.
        assert!(!slots.card_verdict(0, start + 1, true));
        assert!(!slots.card_verdict(TOP_SLOTS, start, true));
        assert!(!slots.assisting(at));
        // Whole: its row is traced and it assists, and says nothing new
        // said again.
        assert!(slots.card_verdict(0, start, true));
        assert_eq!(slots.table(at)[0], [0x10_0000, 0, 0x4000, 1]);
        assert_eq!(slots.rows_left_out(at), 0);
        assert!(slots.assisting(at));
        assert!(!slots.card_verdict(0, start, true));
        // Missing: it does not, and its row is left out again.
        assert!(slots.card_verdict(0, start, false));
        assert!(!slots.assisting(at));
        assert_eq!(slots.table(at)[0], [0; 4]);
        assert!(slots.card_verdict(0, start, true));
        // A build that is not on the card (the veto, or whole by the CPU's
        // path) forgets it: the verdict was of another build.
        slots.recorded(0, at, false, false);
        assert!(!slots.assisting(at));
        slots.recorded(0, at, false, true);
        assert!(!slots.assisting(at));
        slots.card_verdict(0, start, true);
        assert!(slots.assisting(at));
        // Built too long ago: not traced, so not.
        assert!(!slots.assisting(at + HOLD));
        // A build not recorded forgets it as well.
        slots.unrecorded(0);
        assert!(!slots.assisting(at));
        slots.recorded(0, at, false, true);
        slots.card_verdict(0, start, true);
        assert!(!slots.assisting(at), "untrusted until a build is recorded and held");
        // Tied to another top level (the oldest slot, all held): the old
        // address's late verdict is ignored.
        let mut slots = TopSlots::default();
        slots.tie(start, len, 100).unwrap();
        slots.recorded(0, 100, false, true);
        for n in 1..TOP_SLOTS as u64 {
            slots.tie(0x20_0000 + n * 0x10_0000, len, 200).unwrap();
        }
        let tie = slots.tie(0x90_0000_0000, len, 300).unwrap();
        assert_eq!(tie.slot, 0);
        assert!(!slots.card_verdict(0, start, true));
        assert!(slots.card_verdict(0, 0x90_0000_0000, true));
    }

    /// A cluster stream of 100 triangles over 120 vertices at the address
    /// of `triangles()`'s indices, and its geometry (the stride's flip set).
    fn stream_geometry() -> (GeometryDesc, Vec<u8>) {
        let entries: Vec<u16> = (0..120).collect();
        let tris: Vec<(u32, [u32; 3])> = (0..100).map(|t| (0, [t, t + 1, t + 2])).collect();
        (GeometryDesc { index_format: 53, vertex_stride: 0x800C, ..triangles() }, decode::tests::stream(&[0], &tris, &entries))
    }

    /// Plain 16-bit indices for `triangles()`: 300 of them, all inside the
    /// vertex count.
    fn plain_indices() -> Vec<u8> {
        (0..300u16).flat_map(|i| (i % 120).to_le_bytes()).collect()
    }

    /// The kept checks of `g` as a first build leaves them (an asking of 7,
    /// taken in frame 3), planned with `bytes` at its indices.
    fn kept_of(g: &GeometryDesc, bytes: &[u8]) -> Kept {
        let first = planned(std::slice::from_ref(g), |at, _| Some(at), decode::tests::memory(g.indices, bytes), None).unwrap();
        assert!(!first[0].reused);
        kept_after(&first, None, 3, &[7])
    }

    /// An update whose indices are unwritten reads none of them, for a
    /// cluster stream and for plain indices, and plans exactly what the
    /// full check plans; written, or with nothing kept, they are read.
    #[test]
    fn an_unchanged_update_reads_no_indices() {
        let (stream, stream_bytes) = stream_geometry();
        for (g, bytes) in [(stream, stream_bytes), (triangles(), plain_indices())] {
            let kept = kept_of(&g, &bytes);
            assert_eq!(kept.geometries.len(), 1);
            let held = kept.geometries[0].unwrap();
            assert_eq!((held.at, held.asked, held.frame), (g.indices, 7, 3));
            let full = planned(std::slice::from_ref(&g), |at, _| Some(at), decode::tests::memory(g.indices, &bytes), None).unwrap();
            assert_eq!(held.range, full[0].plan.indices.unwrap());
            // Unwritten: no read at all, the same plan.
            let mut reads = 0;
            let mut asked = Vec::new();
            let mut unwritten = |k: &KeptIndices, copy: &u64| {
                asked.push((k.range, *copy));
                true
            };
            let again = planned(
                std::slice::from_ref(&g),
                |at, _| Some(at),
                |_, _| {
                    reads += 1;
                    false
                },
                Some(Reuse { kept: &kept, unwritten: &mut unwritten }),
            )
            .unwrap();
            assert_eq!(reads, 0);
            assert!(again[0].reused);
            assert_eq!(again[0].plan, full[0].plan);
            assert_eq!(again[0].indices, Some(g.indices));
            // (The test was asked of the copy of the kept range.)
            assert_eq!(asked, vec![(held.range, held.range.0)]);
            // Written: read in full, and not reused.
            let mut reads = 0;
            let mut written = |_: &KeptIndices, _: &u64| false;
            let checked = planned(
                std::slice::from_ref(&g),
                |at, _| Some(at),
                |at, into| {
                    reads += 1;
                    decode::tests::memory(g.indices, &bytes)(at, into)
                },
                Some(Reuse { kept: &kept, unwritten: &mut written }),
            )
            .unwrap();
            assert!(reads > 0 && !checked[0].reused);
            assert_eq!(checked[0].plan, full[0].plan);
            // Nothing kept: read as before.
            let mut reads = 0;
            let none = Kept::default();
            let mut yes = |_: &KeptIndices, _: &u64| true;
            let fresh = planned(
                std::slice::from_ref(&g),
                |at, _| Some(at),
                |at, into| {
                    reads += 1;
                    decode::tests::memory(g.indices, &bytes)(at, into)
                },
                Some(Reuse { kept: &none, unwritten: &mut yes }),
            )
            .unwrap();
            assert!(reads > 0 && !fresh[0].reused);
        }
    }

    /// A changed address, count, format, flip or vertex count each force the
    /// full check: the kept finding is held against the description.
    #[test]
    fn a_kept_check_is_held_against_the_description() {
        let (stream, stream_bytes) = stream_geometry();
        let plain = triangles();
        let plain_bytes = plain_indices();
        let kept_stream = kept_of(&stream, &stream_bytes).geometries[0].unwrap();
        let kept_plain = kept_of(&plain, &plain_bytes).geometries[0].unwrap();
        // The description's own: nothing is read.
        let mut reads = 0;
        let mut count = |_: u64, _: &mut [u8]| {
            reads += 1;
            false
        };
        assert!(geometry_plan_kept(&stream, &mut count, Some(&kept_stream)).is_ok());
        assert!(geometry_plan_kept(&plain, &mut count, Some(&kept_plain)).is_ok());
        assert_eq!(reads, 0);
        // Each change reads (what is read here is zeros, so some are refused
        // as the full check refuses them; reading at all is what is asked).
        let changed = [
            (GeometryDesc { indices: stream.indices + 0x100, ..stream }, kept_stream),
            (GeometryDesc { index_count: 297, ..stream }, kept_stream),
            (GeometryDesc { vertex_stride: 0x000C, ..stream }, kept_stream),
            (GeometryDesc { vertex_count: 121, ..stream }, kept_stream),
            (GeometryDesc { indices: plain.indices + 0x100, ..plain }, kept_plain),
            (GeometryDesc { index_count: 297, ..plain }, kept_plain),
            (GeometryDesc { index_format: 42, ..plain }, kept_plain),
            (GeometryDesc { vertex_count: 121, ..plain }, kept_plain),
            // A stream's finding is not plain indices', nor the other way.
            (GeometryDesc { index_format: 57, ..stream }, kept_stream),
            (GeometryDesc { index_format: 53, ..plain }, kept_plain),
        ];
        for (n, (g, kept)) in changed.into_iter().enumerate() {
            let mut reads = 0;
            let _ = geometry_plan_kept(
                &g,
                |_, into| {
                    reads += 1;
                    into.fill(0);
                    true
                },
                Some(&kept),
            );
            assert!(reads > 0, "change {n} was not checked");
        }
    }

    /// Geometry that decodes its positions, or has no indices, keeps no
    /// check, and a kept one for it is not used.
    #[test]
    fn positions_decoded_are_always_checked() {
        let quantized = GeometryDesc { vertex_format: 16, vertex_stride: 8, ..triangles() };
        let bytes = plain_indices();
        let first = planned(std::slice::from_ref(&quantized), |at, _| Some(at), decode::tests::memory(quantized.indices, &bytes), None).unwrap();
        assert!(first[0].plan.decode_positions.is_some());
        let kept = kept_after(&first, None, 3, &[7]);
        assert_eq!(kept.geometries, vec![None]);
        // (A kept check somebody made up for it is not trusted either.)
        let made_up = Kept {
            geometries: vec![Some(KeptIndices { at: quantized.indices, range: first[0].plan.indices.unwrap(), decode: first[0].plan.decode_indices.unwrap().1, asked: 7, frame: 3 })],
        };
        let mut reads = 0;
        let mut yes = |_: &KeptIndices, _: &u64| true;
        let again = planned(
            std::slice::from_ref(&quantized),
            |at, _| Some(at),
            |at, into| {
                reads += 1;
                decode::tests::memory(quantized.indices, &bytes)(at, into)
            },
            Some(Reuse { kept: &made_up, unwritten: &mut yes }),
        )
        .unwrap();
        assert!(reads > 0 && !again[0].reused);
        // No indices: nothing to keep.
        let bare = GeometryDesc { index_format: 0, indices: 0, index_count: 0, ..triangles() };
        let no_indices = planned(std::slice::from_ref(&bare), |at, _| Some(at), zeros, None).unwrap();
        assert_eq!(kept_after(&no_indices, None, 3, &[7]).geometries, vec![None]);
    }

    /// A reused geometry keeps the check it took, with its own asking and
    /// frame; one read now takes the asking taken for it before the read.
    #[test]
    fn kept_checks_carry_over_and_ask_once_for_what_was_read() {
        let (stream, stream_bytes) = stream_geometry();
        let plain = GeometryDesc { indices: 0x2_0004_0000, ..triangles() };
        let plain_bytes = plain_indices();
        let both = [stream, plain];
        let read = |at: u64, into: &mut [u8]| {
            if at >= plain.indices {
                decode::tests::memory(plain.indices, &plain_bytes)(at, into)
            } else {
                decode::tests::memory(stream.indices, &stream_bytes)(at, into)
            }
        };
        let first = planned(&both, |at, _| Some(at), read, None).unwrap();
        let kept = kept_after(&first, None, 3, &[7, 7]);
        // Only the stream is still unwritten.
        let mut only_stream = |k: &KeptIndices, _: &u64| k.at == stream.indices;
        let again = planned(&both, |at, _| Some(at), read, Some(Reuse { kept: &kept, unwritten: &mut only_stream })).unwrap();
        assert_eq!((again[0].reused, again[1].reused), (true, false));
        let next = kept_after(&again, Some(&kept), 9, &[11, 11]);
        let (a, b) = (next.geometries[0].unwrap(), next.geometries[1].unwrap());
        assert_eq!((a.asked, a.frame), (7, 3));
        assert_eq!((b.asked, b.frame), (11, 9));
    }

    /// A page found written by an asking after the one taken before the
    /// read, or an answer that is not of a later asking, or memory that
    /// cannot say, is not unwritten.
    #[test]
    fn a_range_is_unwritten_only_when_the_journal_can_say_so() {
        // Nothing ever written, answered by a later asking.
        assert!(untouched_since(7, 8, &[]));
        // Pages written before the read's asking stay as they were.
        assert!(untouched_since(7, 9, &[(3, 5), (4, 6)]));
        // Found by the asking taken before the read: written before the read.
        assert!(untouched_since(7, 9, &[(3, 7)]));
        // A write after the read is noted above that asking, whoever notes
        // it (the kernel's answer to another thread, or the memory's owner).
        assert!(!untouched_since(7, 9, &[(3, 8)]));
        assert!(!untouched_since(7, 9, &[(3, 5), (4, 8)]));
        // The same asking's answer says nothing of what came after it.
        assert!(!untouched_since(7, 7, &[]));
        assert!(!untouched_since(7, 6, &[]));
        // No asking was taken: the memory could not say.
        assert!(!untouched_since(0, 9, &[]));
    }

    /// The decision over the journal's answers: a shader pending or landed
    /// forbids it without asking; a page noted between the asking taken
    /// before the read and the keep (any later number) is written; only an
    /// answer that is later and finds nothing newer allows it.
    #[test]
    fn the_unwritten_decision_follows_its_answers() {
        let never = || -> Option<(u64, Vec<(usize, u64)>)> { panic!("the journal was asked") };
        assert!(!range_unwritten(7, true, false, never));
        assert!(!range_unwritten(7, false, true, never));
        assert!(range_unwritten(7, false, false, || Some((9, vec![(3, 5)]))));
        assert!(!range_unwritten(7, false, false, || Some((9, vec![(3, 8)]))));
        assert!(!range_unwritten(7, false, false, || Some((7, vec![]))));
        assert!(!range_unwritten(7, false, false, || None));
        assert!(!range_unwritten(0, false, false, || Some((9, vec![]))));
    }

    /// The sizes DXR gave a structure are taken by an update of it and by
    /// nothing else.
    #[test]
    fn only_an_update_takes_the_kept_sizes() {
        let (stream, _) = stream_geometry();
        let mut held = Entry::new(0x100, alloc(0x1_0000_1000, 0x1000), Signature::of(&[stream]), ALLOW_UPDATE, 0, false);
        let sizes = Sizes { result: 0x800, scratch: 0x100, update_scratch: 0x80 };
        held.sizes = Some(sizes);
        assert_eq!(sizes_kept(Over::Update, Some(&held), true), Some(sizes));
        assert_eq!(sizes_kept(Over::Rebuild, Some(&held), true), None);
        assert_eq!(sizes_kept(Over::Fresh, Some(&held), true), None);
        assert_eq!(sizes_kept(Over::Update, Some(&held), false), None);
        assert_eq!(sizes_kept(Over::Update, None, true), None);
        held.sizes = None;
        assert_eq!(sizes_kept(Over::Update, Some(&held), true), None);
    }

    /// Kept checks are offered to an update of ours only: not to a build,
    /// not to a rebuild, not with the switch off, and not at an address the
    /// card's verdict marked.
    #[test]
    fn kept_checks_go_to_an_update_that_nothing_forbids() {
        let (stream, bytes) = stream_geometry();
        let mut held = Entry::new(0x100, alloc(0x1_0000_1000, 0x1000), Signature::of(&[stream]), ALLOW_UPDATE, 0, false);
        // Nothing kept yet.
        assert!(kept_checks(Over::Update, Some(&held), false, true).is_none());
        held.checked = kept_of(&stream, &bytes);
        assert_eq!(kept_checks(Over::Update, Some(&held), false, true), Some(&held.checked));
        assert!(kept_checks(Over::Fresh, Some(&held), false, true).is_none());
        assert!(kept_checks(Over::Rebuild, Some(&held), false, true).is_none());
        assert!(kept_checks(Over::Update, Some(&held), true, true).is_none());
        assert!(kept_checks(Over::Update, Some(&held), false, false).is_none());
        assert!(kept_checks(Over::Update, None, false, true).is_none());
    }

    /// What an update of ours may keep is of the shape the signature says: a
    /// changed count, format or flip is another signature, so the title's
    /// update of it is a rebuild, which keeps nothing; the same geometry is
    /// an update, with the sizes DXR gave the structure.
    #[test]
    fn a_changed_shape_is_a_rebuild_and_keeps_nothing() {
        let (stream, bytes) = stream_geometry();
        let mut held = Entry::new(0x100, alloc(0x1_0000_1000, 0x1000), Signature::of(&[stream]), ALLOW_UPDATE, 0, false);
        held.checked = kept_of(&stream, &bytes);
        held.sizes = Some(Sizes { result: 0x800, scratch: 0x100, update_scratch: 0x80 });
        let at = 0x5000;
        for g in [
            GeometryDesc { index_count: 297, ..stream },
            GeometryDesc { index_format: 57, ..stream },
            GeometryDesc { vertex_stride: 0x000C, ..stream },
            GeometryDesc { vertex_count: 121, ..stream },
        ] {
            let (over, _) = bottom_how(Some(&held), &Signature::of(&[g]), 0x21, at, at);
            assert_eq!(over, Over::Rebuild);
            assert!(kept_checks(over, Some(&held), false, true).is_none());
        }
        let (over, _) = bottom_how(Some(&held), &Signature::of(&[stream]), 0x21, at, at);
        assert_eq!(over, Over::Update);
        assert!(kept_checks(over, Some(&held), false, true).is_some());
        assert_eq!(sizes_kept(over, Some(&held), true).map(|s| s.result), Some(0x800));
    }
}
