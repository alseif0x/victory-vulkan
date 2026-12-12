//! `XboxBvhBuilder.dll`: the console's ray-tracing structure builder, as the
//! title calls it. Not the 52 compute programs it records (those the layer
//! sees as dispatches, `victory_gpu::pipeline`), but the class in front of
//! them: one object the title makes at start, and seven of its functions,
//! which take Direct3D's own descriptions of what to build (geometry and
//! instances by address, where the structure goes, where its scratch memory
//! is, where a size is to be stored afterwards).
//!
//! With `VICTORY_RT_NATIVE=1` the title's imports of those seven are bound to
//! the functions here ([`Interpose`]), which call the title's own DLL and
//! keep count: how many structures the title asks to be built, unpacked and
//! copied, and how long the DLL takes to record that on the title's thread.
//! Before a call is recorded, what the GPU side cannot know from the
//! dispatches is handed on: the length of every structure and scratch
//! memory (the builder's own size calculation), the slot each build stores
//! its compacted size at, and from it the length of a compacted copy (a
//! clone's is its source's). The structures themselves are still built by
//! the title's own programs, translated: the same switch lets them run (as
//! `VICTORY_BVH_BUILDER=1` does, `victory_gpu::pipeline`), so they are built
//! on the card, in the layer's copies of title memory, and nothing of them is
//! staged in between. Without the switch the imports are bound as before and
//! none of this is reached.
//!
//! With the hardware's structures on as well (`VICTORY_RT_HW`,
//! `victory_gpu::rt_on`), every bottom level the title builds, updates or
//! unpacks is handed on whole (its geometry descriptions as read here, the
//! builder's size as its extent) and built a second time through DXR right
//! after the title's call, in the same list; the title's copies move or
//! clone ours. The title's own structures and walks are untouched by that.
//!
//! The size written early (`VICTORY_BVH_SIZE_EARLY=1`, the prebuild size
//! stored into the slot at the build call) stays off. Tried in the baseline
//! runs of the current tree (victory-nvidia-play-20261128-020646-26992 without
//! it, -021116-39408 with it, same start and save), it did not do what it is
//! for: 1,065 of 1,763 copies (60 %) found it still in the slot, against the
//! 95 % it needs, and the accesses lost below 4 GiB (an offset on a base that
//! read 0) went from 12.0 a frame to 35.3 instead of falling; the card's
//! tracing time rose with them, 11.3 to 20.6 ms a frame. The library's call
//! never changed a size written early (0 in that run), so what takes it out
//! of the slot before the copy is not known yet. Both runs were short (65
//! and 75 s in the world).
//!
//! `VICTORY_RT_TRACE=1` (with the switch) also logs the first calls of each
//! kind with the descriptions they were given, as dwords: the batched build's
//! description is the console's own and its layout is not public, so it is
//! read off a run before anything here relies on it.
//!
//! This is the place where the title says what it wants in terms the host
//! understands. A dispatch of the builder names its memory in a spilled table
//! of addresses and constants (`victory_shader::spill`); a call here names a
//! destination, a source and a size.
// The exported names are the title's.
#![allow(non_snake_case)]
// Title code calls these through its import table.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use victory_gpu::{BottomBuild, GeometryDesc, RtRefused, TopBuild};
use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

/// The DLL the title imports the builder from (it ships beside the
/// executable and is mapped like it).
pub const BUILDER_DLL: &str = "XboxBvhBuilder.dll";

// The seven functions, by their place in [`NAMES`].
const CONSTRUCT: usize = 0;
const DESTROY: usize = 1;
const BUILD: usize = 2;
const COPY: usize = 3;
const PREBUILD: usize = 4;
const REHYDRATE: usize = 5;
const MORTON: usize = 6;

/// What the title imports, as its import table spells them (retail build
/// 1.0.2.1; the DLL exports five more that the title does not use).
const NAMES: [&str; 7] = [
    "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z",
    "??1XboxBvhBuilder@@QEAA@XZ",
    "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
    "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
    "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
    "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
    "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z",
];

/// Short names for the log, in the same order.
const KINDS: [&str; 7] = ["construct", "destroy", "build", "copy", "prebuild", "rehydrate", "morton"];

/// The title's own functions, by [`NAMES`].
static ORIGINALS: [AtomicUsize; 7] = [const { AtomicUsize::new(0) }; 7];

// Member functions of a class: the object first, then the arguments, in the
// host's one calling convention.
type Construct = unsafe extern "system" fn(*mut c_void, *mut c_void, u8) -> *mut c_void;
type Destroy = unsafe extern "system" fn(*mut c_void);
type Build = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const c_void);
type Copy = unsafe extern "system" fn(*mut c_void, *mut c_void, u64, u64, i32);
type Prebuild = unsafe extern "system" fn(*mut c_void, *const Inputs, *const c_void, *mut PrebuildInfo);
type Rehydrate = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const BuildDesc, *const u64) -> i32;
type Morton = unsafe extern "system" fn(*mut c_void, u8);

/// What is to be built, as Direct3D 12 describes it on every platform
/// (`D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`): top or bottom
/// level, build flags, how many instances or geometries, how they are laid
/// out, and where they are (instances: a title address; geometries: an array
/// of descriptions, or of pointers to them).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Inputs {
    kind: u32,
    flags: u32,
    count: u32,
    layout: u32,
    descs: u64,
}

/// One build or one unpacking (`D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`):
/// where the structure goes, what it is made of, the structure it updates or
/// is unpacked from, and its scratch memory. All title addresses.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BuildDesc {
    dest: u64,
    inputs: Inputs,
    source: u64,
    scratch: u64,
}

/// What a build needs at most (`D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO`):
/// bytes of the result, of scratch memory, and of scratch memory for an update.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct PrebuildInfo {
    result: u64,
    scratch: u64,
    update_scratch: u64,
}

/// One build of a batch (`D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2`,
/// not public). Read off traced calls: every batch seen was an array of
/// 80-byte entries, each a [`BuildDesc`] followed by the facts the title
/// wants back about the structure once it is built.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct BatchedDesc {
    build: BuildDesc,
    /// How many [`PostbuildDesc`] `postbuild` points at (1 in every call
    /// seen, of builds that allow compaction).
    postbuild_count: u32,
    /// Zero in every call seen (padding before the pointer).
    unused: u32,
    /// Memory of the title's (its stack, in the calls seen).
    postbuild: u64,
    /// Zero in every call seen.
    rest: [u64; 2],
}

/// A fact asked for about a built structure
/// (`D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC`): the
/// title address the builder's programs store it at, and which fact (0:
/// the size the structure compacts to). The title reads that address a
/// frame or two later and allocates the compacted copy by it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct PostbuildDesc {
    dest: u64,
    kind: u32,
    unused: u32,
}

const _: () = assert!(size_of::<Inputs>() == 24);
const _: () = assert!(size_of::<BuildDesc>() == 48);
const _: () = assert!(size_of::<BatchedDesc>() == 80);
const _: () = assert!(size_of::<PostbuildDesc>() == 16);
const _: () = assert!(size_of::<PrebuildInfo>() == 24);

// Direct3D 12's public values for what a build's inputs say.
const TOP_LEVEL: u32 = 0;
const BOTTOM_LEVEL: u32 = 1;
const LAYOUT_ARRAY: u32 = 0;
const LAYOUT_POINTERS: u32 = 1;
/// The build flag that asks for an update of an existing structure.
const PERFORM_UPDATE: u32 = 0x20;
// Direct3D 12's copy modes that say how long a copy is: a clone is as long
// as its source, a compaction as long as the size its build stored.
const COPY_CLONE: i32 = 0;
const COPY_COMPACT: i32 = 1;
/// Geometry descriptions read per build at most (1 to 33 were seen).
const GEOMETRIES_MOST: u32 = 256;
/// Kinds of description counted and said, at most.
const FORMATS_MOST: usize = 16;
/// The key of a description that does not read as Direct3D's.
const UNREAD_KEY: u32 = 0xFF00_0000;

// What a stamped call recorded, by place in the card's sums.
const STAMP_BOTTOM: usize = 0;
const STAMP_TOP: usize = 1;
const STAMP_UPDATE: usize = 2;
const STAMP_MIXED: usize = 3;
const STAMP_COMPACT: usize = 4;
const STAMP_COPY: usize = 5;
const STAMP_REHYDRATE: usize = 6;
// (The eighth is not a call of the builder: the dispatches that walk the
// structures, which the GPU side stamps where it records them. The last two
// are the GPU side's own builds of the hardware's structures.)
const STAMP_NAMES: [&str; 10] = ["bottom", "top", "update", "mixed", "compact", "copy", "rehydrate", "trace", "hw bottom", "hw top"];
const _: () = assert!(STAMP_NAMES.len() == victory_gpu::CALL_STAMP_KINDS);
/// Programs whose card time the stats line names, at most.
const PROGRAMS_SAID: usize = 8;

// One geometry of a bottom level is Direct3D's 56 bytes on the PC,
// `victory_gpu::GeometryDesc`, described once there (with what of it is a
// guess). What is read off it here, for counting and for the hardware's
// structures, follows.
//
// The formats `plausible` takes are read off traced calls (20 runs, 766
// traced builds): every geometry of those named index format 53 with vertex
// format 6 and a stride of 12 or vertex format 16 and a stride of 8 (or
// 0x8008). That is the first builds of each run only, so it stays a guess
// until the stats line of a run shows `unread` at zero. Two of those
// numbers are Direct3D's but not what the title's builder library reads
// them as: index format 53 is a cluster stream of its own, vertex format 16
// a quantized position with a 32-byte header before vertex 0, and bit 15 of
// the stride a winding flip (only the low 15 bits are stride). The GPU side
// decodes them (`victory_gpu`'s `rt` decode); the ranges counted here are
// what that reads.

/// Whether the fields of `d` read as Direct3D's (formats it knows, counts
/// that are possible): a description of the console's own layout fails this.
fn plausible(d: &GeometryDesc) -> bool {
    match d.kind {
        0 => {
            let indexed = d.index_format != 0;
            // (Index formats: none, 32 bits, 16 bits typeless, which is
            // what the title names, and 16 bits unsigned.)
            d.flags <= 3
                && matches!(d.index_format, 0 | 42 | 53 | 57)
                && matches!(d.vertex_format, 6 | 10 | 11 | 13 | 16 | 24 | 28 | 31 | 34 | 35 | 37 | 49 | 51)
                && d.vertices != 0
                && (4..=u64::from(u32::MAX)).contains(&d.vertex_stride)
                && (1..=1 << 26).contains(&d.vertex_count)
                && (!indexed || (d.indices != 0 && (3..=1 << 26).contains(&d.index_count) && d.index_count.is_multiple_of(3)))
        }
        // (The box address is the qword where the two formats are.)
        1 => {
            let boxes = u64::from(d.index_format) | u64::from(d.vertex_format) << 32;
            d.flags <= 3 && (1..=1 << 26).contains(&d.transform) && boxes != 0
        }
        _ => false,
    }
}

/// Triangles of `d`, if it reads as a triangle geometry; else 0.
fn triangle_count(d: &GeometryDesc) -> u64 {
    if d.kind != 0 || !plausible(d) {
        return 0;
    }
    u64::from(if d.index_format != 0 { d.index_count } else { d.vertex_count } / 3)
}

/// Procedural boxes of `d`, if it reads as a box geometry; else 0.
fn box_count(d: &GeometryDesc) -> u64 {
    if d.kind == 1 && plausible(d) { d.transform } else { 0 }
}

/// The title memory a triangle geometry `d` reads, as (address, bytes): its
/// indices (None without: a cluster stream whole, its header read through
/// `read`, None too for one that does not read) and its vertices, up to the
/// last byte of the last vertex (quantized ones from their header on). None
/// for one that does not read as triangles.
fn ranges_read(d: &GeometryDesc, read: impl FnMut(u64, &mut [u8]) -> bool) -> Option<[Option<(u64, u64)>; 2]> {
    if d.kind != 0 || !plausible(d) {
        return None;
    }
    // Bytes an index takes, by Direct3D's format (none, 32 bits, 16), and
    // the title's cluster stream as long as its header says.
    let index = match d.index_format {
        0 => None,
        42 => Some((d.indices, 4 * u64::from(d.index_count))),
        57 => Some((d.indices, 2 * u64::from(d.index_count))),
        53 => victory_gpu::rt_cluster_stream_len(d.indices, d.index_count, read).map(|len| (d.indices, len)),
        _ => return None,
    };
    // Bytes a vertex's position takes, by the formats `plausible` takes:
    // three floats; four halves; two floats; one dword; two bytes.
    let element = match d.vertex_format {
        6 => 12,
        10 | 11 | 13 | 16 => 8,
        24 | 28 | 31 | 34 | 35 | 37 => 4,
        49 | 51 => 2,
        _ => return None,
    };
    // (`plausible` holds the count at 1 or more; the stride is its low 15
    // bits, the flip above them.)
    let last = u64::from(d.vertex_count.saturating_sub(1)) * (d.vertex_stride & victory_gpu::RT_STRIDE_BITS);
    // Quantized positions are read from their header on.
    if d.vertex_format == 16 {
        let header = d.vertices.checked_sub(victory_gpu::RT_QUANTIZED_HEADER)?;
        return Some([index, Some((header, victory_gpu::RT_QUANTIZED_HEADER + last + element))]);
    }
    Some([index, Some((d.vertices, last + element))])
}

/// What kind of description `d` is, for counting: the formats it names.
fn format_key(d: &GeometryDesc) -> u32 {
    if !plausible(d) {
        UNREAD_KEY
    } else if d.kind == 1 {
        1 << 24
    } else {
        d.vertex_format << 8 | d.index_format & 0xFF
    }
}

/// Geometry `n` of a bottom level's `inputs`, read where the title's library
/// has just read it for the sizes. None for a top level, a count or layout
/// that is not one, or an address that cannot be the title's.
fn geometry(inputs: &Inputs, n: u32) -> Option<GeometryDesc> {
    let title = 1u64 << 16..1u64 << 47;
    if inputs.kind != BOTTOM_LEVEL || n >= inputs.count.min(GEOMETRIES_MOST) || !title.contains(&inputs.descs) {
        return None;
    }
    // every read is through the kernel, bounded by the 56 bytes of one description: whether the
    // console's layout is the one described is what this step checks, so an entry that is not a
    // pointer, or a description that is shorter, must fail here and not fault the recording thread.
    let at = match inputs.layout {
        LAYOUT_ARRAY => inputs.descs + size_of::<GeometryDesc>() as u64 * u64::from(n),
        LAYOUT_POINTERS => {
            let mut entry = [0u8; 8];
            if !victory_gpu::read_title_memory(inputs.descs + 8 * u64::from(n), &mut entry) {
                return None;
            }
            u64::from_le_bytes(entry)
        }
        _ => return None,
    };
    if !title.contains(&at) {
        return None;
    }
    let mut bytes = [0u8; size_of::<GeometryDesc>()];
    if !victory_gpu::read_title_memory(at, &mut bytes) {
        return None;
    }
    // SAFETY: `bytes` is a whole description of 56 bytes, and the fields are plain integers.
    Some(unsafe { bytes.as_ptr().cast::<GeometryDesc>().read_unaligned() })
}

/// The geometry descriptions of a bottom level's `inputs`, one for each of
/// the first [`GEOMETRIES_MOST`], read through the kernel ([`geometry`]):
/// None for one that cannot be read. Read once a build, for the counts and
/// for the hardware's structures alike.
fn read_geometries(inputs: &Inputs) -> Vec<Option<GeometryDesc>> {
    (0..inputs.count.min(GEOMETRIES_MOST)).map(|g| geometry(inputs, g)).collect()
}

/// Every geometry description of a bottom level's `inputs`, as the
/// hardware's structures are built from them, from those `read` of it
/// ([`read_geometries`]); or why not: a layout that is neither of
/// Direct3D's, no geometries or more than are read is
/// [`RtRefused::Layout`], a description that could not be read is
/// [`RtRefused::Unread`] (a bottom level is built whole or not at all).
fn geometries_whole(inputs: &Inputs, read: &[Option<GeometryDesc>]) -> Result<Vec<GeometryDesc>, RtRefused> {
    let laid_out = matches!(inputs.layout, LAYOUT_ARRAY | LAYOUT_POINTERS);
    if !laid_out || inputs.count == 0 || inputs.count > GEOMETRIES_MOST || read.len() != inputs.count as usize {
        return Err(RtRefused::Layout);
    }
    read.iter().map(|d| d.ok_or(RtRefused::Unread)).collect()
}

/// The bytes the title's bottom level at `dest` is keyed by: an update over
/// itself keeps the extent it already has (`held`), at most the fresh
/// build's size: DXR writes an update no larger than its source, and a
/// compacted structure updated in place still takes its compacted bytes.
/// Keyed by the fresh size, its extent would reach over the next compacted
/// structure packed behind it. Anything else is the builder's size.
fn kept_extent(kind: u32, flags: u32, dest: u64, source: u64, fresh: u64, held: Option<u64>) -> u64 {
    let in_place = kind == BOTTOM_LEVEL && flags & PERFORM_UPDATE != 0 && dest != 0 && source == dest;
    match held {
        Some(had) if in_place && had != 0 && fresh != 0 => had.min(fresh),
        _ => fresh,
    }
}

/// A top level of `build` as the hardware's structures are built from it,
/// `title_len` bytes long (the builder's size): its instance records where
/// the description says and as many, when they are an array of them;
/// records laid out as pointers to them are not read
/// ([`RtRefused::Layout`]), and ours is then the veto alone.
fn top_build(build: &BuildDesc, title_len: u64) -> TopBuild {
    let instances = if build.inputs.layout == LAYOUT_ARRAY { Ok((build.inputs.descs, build.inputs.count)) } else { Err(RtRefused::Layout) };
    TopBuild { dest: build.dest, title_len, flags: build.inputs.flags, instances }
}

/// What a batch was made of, as far as the call's own descriptions say.
#[derive(Default)]
struct Seen {
    bottom: u32,
    top: u32,
    updates: u32,
    /// The first size slot written early (`VICTORY_BVH_SIZE_EARLY`) and the
    /// size put there, to be looked at once the title's call is through.
    early: Option<(u64, u64)>,
    /// With the hardware's structures on (`victory_gpu::rt_on`): the batch's
    /// bottom levels, built and updated, to be built for the hardware once
    /// the title's call is recorded.
    hw: Vec<BottomBuild>,
    /// And its top levels, built and updated, each to be built into its
    /// slot then, after the bottom levels.
    tops: Vec<TopBuild>,
}

impl Seen {
    /// What the card's time for this batch is filed under.
    fn stamp(&self) -> usize {
        if self.updates > 0 && self.updates == self.bottom + self.top {
            STAMP_UPDATE
        } else if self.updates == 0 && self.top == 0 && self.bottom > 0 {
            STAMP_BOTTOM
        } else if self.updates == 0 && self.bottom == 0 && self.top > 0 {
            STAMP_TOP
        } else {
            STAMP_MIXED
        }
    }
}

/// Since the last line: what the builds were made of, what became of the
/// sizes written early, and the copies by mode. The builds by level, the
/// updates, the instances and the copies are counted in every run with
/// `VICTORY_RT_NATIVE=1` (they come from what the call was handed and is read
/// anyway) and said by the standing line; the rest only with
/// `VICTORY_BVH_STATS` or `VICTORY_BVH_SIZE_EARLY`.
struct Made {
    bottom: AtomicU64,
    top: AtomicU64,
    updates: AtomicU64,
    geometries: AtomicU64,
    triangles: AtomicU64,
    boxes: AtomicU64,
    instances: AtomicU64,
    /// Result bytes and triangles of the bottom levels whose every geometry
    /// read as triangles: what the console's size is per triangle.
    prebuilt: AtomicU64,
    prebuilt_triangles: AtomicU64,
    /// By copy mode 0 to 4 (clone, compact, decode, serialise, deserialise),
    /// then any other.
    copies: [AtomicU64; 6],
    early: AtomicU64,
    early_refused: AtomicU64,
    early_undone: AtomicU64,
    /// Copies whose slot still held the early size, and those whose did not.
    early_copies: [AtomicU64; 2],
    /// The index and vertex ranges of the built geometries, by where they
    /// lie: in one title buffer, split over buffers, in none ([`Lie`]).
    ranges: [AtomicU64; 3],
    /// The unpacked structures (statics, unpacked once as the world comes):
    /// descriptions, those of bottom levels, their geometries that read as
    /// Direct3D's and those that do not, and their ranges as [`Made::ranges`].
    statics: AtomicU64,
    static_bottom: AtomicU64,
    static_geometries: [AtomicU64; 2],
    static_ranges: [AtomicU64; 3],
}

static MADE: Made = Made {
    bottom: AtomicU64::new(0),
    top: AtomicU64::new(0),
    updates: AtomicU64::new(0),
    geometries: AtomicU64::new(0),
    triangles: AtomicU64::new(0),
    boxes: AtomicU64::new(0),
    instances: AtomicU64::new(0),
    prebuilt: AtomicU64::new(0),
    prebuilt_triangles: AtomicU64::new(0),
    copies: [const { AtomicU64::new(0) }; 6],
    early: AtomicU64::new(0),
    early_refused: AtomicU64::new(0),
    early_undone: AtomicU64::new(0),
    early_copies: [const { AtomicU64::new(0) }; 2],
    ranges: [const { AtomicU64::new(0) }; 3],
    statics: AtomicU64::new(0),
    static_bottom: AtomicU64::new(0),
    static_geometries: [const { AtomicU64::new(0) }; 2],
    static_ranges: [const { AtomicU64::new(0) }; 3],
};

/// Where a geometry's ranges lie, by place in [`Made::ranges`].
struct Lie;

impl Lie {
    /// Adds where each range of `d` lies to `into` (one title buffer, split,
    /// none): what a copy of title memory could hand the card for it. Reads
    /// the GPU side's map of buffers and makes nothing.
    fn count(d: &GeometryDesc, into: &mut [u64; 3]) {
        let Some(ranges) = ranges_read(d, victory_gpu::read_title_memory) else { return };
        for (at, len) in ranges.into_iter().flatten() {
            let place = match victory_gpu::title_range_in_buffers(at, len) {
                victory_gpu::TitleRange::OneBuffer => 0,
                victory_gpu::TitleRange::Split => 1,
                victory_gpu::TitleRange::NoBuffer => 2,
            };
            into[place] += 1;
        }
    }

    /// The three counts as the line says them, over `frames`, and back to zero.
    fn take(of: &[AtomicU64; 3], frames: f64) -> String {
        let [one, split, none] = [0, 1, 2].map(|i| of[i].swap(0, Relaxed) as f64 / frames);
        format!("in one buffer {one:.1}, split {split:.1}, in none {none:.1}")
    }
}

/// The standing counts of [`MADE`] as one report took them: both of its
/// lines say them, and a count that is taken is zero for whoever takes it
/// next.
struct Taken {
    bottom: u64,
    top: u64,
    updates: u64,
    instances: u64,
    /// By copy mode, as [`Made::copies`].
    copies: [u64; 6],
}

/// Since the last line: our own time on the title's threads around its
/// builder calls (ns), beside the library's ([`Counts::nanos`]), by hook
/// ([`OURS`]): the lengths asked again and the size slots kept for each
/// batch ([`extents`], and with `VICTORY_BVH_STATS` the geometry read
/// there), our hardware builds after a batch, each copy's length looked up
/// and told to the GPU side, our copy after it, the unpacked structures'
/// geometry read (`VICTORY_BVH_STATS`), and our builds of them.
static OURS_NANOS: [AtomicU64; OURS.len()] = [const { AtomicU64::new(0) }; OURS.len()];
/// Our hooks as the line names them, in the order of [`OURS_NANOS`].
const OURS: [&str; 6] = ["build extents", "build hardware", "copy lengths", "copy hardware", "rehydrate statics", "rehydrate hardware"];
const OURS_BUILD_SIZES: usize = 0;
const OURS_BUILD_HW: usize = 1;
const OURS_COPY_LENGTHS: usize = 2;
const OURS_COPY_HW: usize = 3;
const OURS_REHYDRATE_STATICS: usize = 4;
const OURS_REHYDRATE_HW: usize = 5;

/// Our time by hook ([`OURS`]), `nanos` over `seconds`, in ms/s: only the
/// hooks that took any, the order kept; "none" if none did.
fn ours_said(nanos: &[u64; OURS.len()], seconds: f64) -> String {
    let seconds = if seconds > 0.0 { seconds } else { 1.0 };
    let said: Vec<String> =
        OURS.iter().zip(nanos).filter(|&(_, &n)| n != 0).map(|(name, &n)| format!("{name} {:.3}", n as f64 / 1e6 / seconds)).collect();
    if said.is_empty() { "none".to_string() } else { said.join(", ") }
}

/// `took` as nanoseconds for the sums.
fn nanos(took: Duration) -> u64 {
    u64::try_from(took.as_nanos()).unwrap_or(u64::MAX)
}

/// The frame the lines were last written in.
static REPORTED_FRAME: AtomicU64 = AtomicU64::new(0);

/// How many geometries of each kind of description were seen since the last
/// line, in the order they first came. The keys stay, so the first
/// description of each is said once in a run.
struct Formats {
    seen: Vec<(u32, u64)>,
    /// Those of kinds past [`FORMATS_MOST`].
    other: u64,
}

impl Formats {
    const fn new() -> Self {
        Self { seen: Vec::new(), other: 0 }
    }

    /// `n` geometries of kind `key`. True if it is the first of its kind.
    fn add(&mut self, key: u32, n: u64) -> bool {
        if let Some(entry) = self.seen.iter_mut().find(|e| e.0 == key) {
            entry.1 += n;
            return false;
        }
        if self.seen.len() < FORMATS_MOST {
            self.seen.push((key, n));
            return true;
        }
        self.other += n;
        false
    }

    /// The counts per frame as text, and back to zero.
    fn take(&mut self, frames: f64) -> String {
        let mut parts = Vec::new();
        for (key, n) in &mut self.seen {
            let name = match *key {
                UNREAD_KEY => "unread".to_string(),
                0x0100_0000 => "boxes".to_string(),
                k => format!("v{}/i{}", k >> 8, k & 0xFF),
            };
            if *n > 0 {
                parts.push(format!("{name} x{:.1}", *n as f64 / frames));
            }
            *n = 0;
        }
        if self.other > 0 {
            parts.push(format!("other x{:.1}", self.other as f64 / frames));
        }
        self.other = 0;
        if parts.is_empty() { "none".to_string() } else { parts.join(", ") }
    }
}

static FORMATS: Mutex<Formats> = Mutex::new(Formats::new());

/// `n` geometries of kind `key` were read; the first of a kind is said once,
/// whole, since the layout is a guess until a run shows it.
fn count_format(key: u32, n: u64, first: Option<&GeometryDesc>, inputs: &Inputs) {
    let new = FORMATS.lock().unwrap_or_else(|e| e.into_inner()).add(key, n);
    if !new {
        return;
    }
    let Some(d) = first else { return };
    tracing::info!(
        kind = d.kind,
        flags = d.flags,
        transform = format_args!("{:#x}", d.transform),
        index_format = d.index_format,
        vertex_format = d.vertex_format,
        index_count = d.index_count,
        vertex_count = d.vertex_count,
        indices = format_args!("{:#x}", d.indices),
        vertices = format_args!("{:#x}", d.vertices),
        vertex_stride = d.vertex_stride,
        plausible = plausible(d),
        build_flags = format_args!("{:#x}", inputs.flags),
        geometries = inputs.count,
        layout = inputs.layout,
        "ray tracing: a geometry description of a new kind, read as Direct3D's 56 bytes (VICTORY_BVH_STATS)"
    );
}

/// `VICTORY_RT_NATIVE=1`: the title's ray tracing with the builder's calls
/// through here. Read once; the imports are bound before the title runs.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RT_NATIVE").is_some_and(|v| v == "1"))
}

/// `VICTORY_RT_TRACE=1`: the first calls of each kind are logged in full.
fn traced() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RT_TRACE").is_some_and(|v| v == "1"))
}

/// `VICTORY_BVH_STATS=1` (with `VICTORY_RT_NATIVE=1`; off; read once): the
/// card's time for what each kind of builder call records (timestamps around
/// the call in the title's list), what the builds and the unpackings are made
/// of (one line every ten seconds, with where their geometries' ranges lie
/// and the trace time by program), and one line for the first geometry
/// description of each kind. Unset: no geometry is read, nothing is recorded, and only the
/// standing line is written.
fn stats_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_STATS").is_some_and(|v| v == "1"))
}

/// Whether the card's time is stamped around the builder's calls and the
/// stats line says it: with `VICTORY_BVH_STATS`, or with the hardware's
/// structures on (`VICTORY_RT_HW`, `victory_gpu::rt_on`), whose build and
/// trace times are said there. Geometry is read with the first alone. Asked
/// each time: the hardware's switch is known once the host's device is made.
fn stamps_on() -> bool {
    stats_on() || victory_gpu::rt_on()
}

/// Calls of each kind logged in full, at most.
const TRACED: u64 = 12;
/// Bytes of a description of unknown length that are logged, at most.
const PEEK: usize = 256;

/// Binds the title's imports of [`BUILDER_DLL`] to the functions here when
/// `VICTORY_RT_NATIVE=1`, keeping what `inner` binds them to (the title's own
/// DLL) for them to call; otherwise binds as `inner` does.
pub struct Interpose<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for Interpose<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        if !dll.eq_ignore_ascii_case(BUILDER_DLL) || !on() {
            return found;
        }
        // Only what the title's DLL itself provides is wrapped: a stub for a
        // missing function has nothing behind it to call.
        match (&found, symbol) {
            (&Resolution::Found { address, provenance: Provenance::Title }, ImportSymbol::Name { name, .. }) => {
                match interpose(name, address) {
                    Some(ours) => Resolution::Found { address: ours, provenance: Provenance::Hle },
                    None => found,
                }
            }
            _ => found,
        }
    }
}

/// Keeps `original` as the title's `name` and gives ours, if we have one.
fn interpose(name: &str, original: usize) -> Option<usize> {
    let i = NAMES.iter().position(|n| *n == name)?;
    if original == 0 {
        return None;
    }
    ORIGINALS[i].store(original, Relaxed);
    let ours = [
        construct as *const () as usize,
        destroy as *const () as usize,
        build_batched as *const () as usize,
        copy_structure as *const () as usize,
        prebuild_info as *const () as usize,
        rehydrate_batched as *const () as usize,
        set_morton as *const () as usize,
    ][i];
    tracing::info!(
        kind = KINDS[i],
        original = format_args!("{original:#x}"),
        "ray tracing: the title's call of its structure builder goes through ours (VICTORY_RT_NATIVE)"
    );
    Some(ours)
}

fn original(i: usize) -> Option<*const ()> {
    let address = ORIGINALS.get(i)?.load(Relaxed);
    (address != 0).then_some(address as *const ())
}

/// Says once, when the title's imports are bound, how many of its seven
/// builder calls go through ours (with `VICTORY_RT_NATIVE=1`; nothing
/// without). The lengths of structures and scratch memory come from the
/// build call and the prebuild function, the size slots from the build and
/// the copy: a build of the title that imports fewer leaves those incomplete,
/// and the log should say so at the start and not by what goes wrong later.
pub fn bound() {
    if !on() {
        return;
    }
    let missing: Vec<&str> = KINDS.iter().enumerate().filter(|(i, _)| original(*i).is_none()).map(|(_, kind)| *kind).collect();
    if missing.is_empty() {
        tracing::info!("ray tracing: all seven of the title's builder calls go through ours (VICTORY_RT_NATIVE)");
    } else {
        tracing::warn!(
            bound = KINDS.len() - missing.len(),
            missing = ?missing,
            "ray tracing: not all seven of the title's builder calls go through ours (another build of the title, or one that \
             does not import them from its own library): the lengths and the size slots the layer takes from the missing calls \
             are then incomplete (VICTORY_RT_NATIVE)"
        );
    }
}

/// One of ours was called and the title's own function `i` is not there to
/// call (it should not happen: an import is bound to ours only with the
/// title's kept). Said once a kind; the caller then returns without it.
fn unbound(i: usize) {
    static SAID: [std::sync::atomic::AtomicBool; 7] = [const { std::sync::atomic::AtomicBool::new(false) }; 7];
    let Some(said) = SAID.get(i) else { return };
    if !said.swap(true, Relaxed) {
        tracing::error!(kind = KINDS[i], "ray tracing: the title's own builder function is not bound; its call is left out");
    }
}

/// Since the last report: calls of each kind, the structures they named, and
/// the time the title's DLL took for them on the calling thread (ns).
struct Counts {
    calls: [AtomicU64; 7],
    structures: [AtomicU64; 7],
    nanos: [AtomicU64; 7],
    /// Calls of each kind since the start (for [`TRACED`]).
    ever: [AtomicU64; 7],
}

static COUNTS: Counts = Counts {
    calls: [const { AtomicU64::new(0) }; 7],
    structures: [const { AtomicU64::new(0) }; 7],
    nanos: [const { AtomicU64::new(0) }; 7],
    ever: [const { AtomicU64::new(0) }; 7],
};

/// When the counts were last reported.
static REPORTED: Mutex<Option<Instant>> = Mutex::new(None);
/// How often they are.
const REPORT: Duration = Duration::from_secs(10);

/// Notes a call of kind `i` that named `structures` and took `took`; whether
/// it is one of the first, to be logged in full.
fn note(i: usize, structures: u64, took: Duration) {
    if i >= KINDS.len() {
        return;
    }
    COUNTS.calls[i].fetch_add(1, Relaxed);
    COUNTS.structures[i].fetch_add(structures, Relaxed);
    COUNTS.nanos[i].fetch_add(nanos(took), Relaxed);
    report();
}

/// Whether this call of kind `i` is logged in full (the first of them, with
/// `VICTORY_RT_TRACE=1`).
fn first(i: usize) -> bool {
    let Some(ever) = COUNTS.ever.get(i) else { return false };
    let n = ever.fetch_add(1, Relaxed);
    traced() && n < TRACED
}

/// Every ten seconds, the standing line: what the title asked of the builder
/// since the last one and what was traced with it, a second and a frame, and
/// what recording it cost the calling threads, in the title's library and in
/// our own code around it.
fn report() {
    // (Not waited for: another thread's call reports as well.)
    let Ok(mut last) = REPORTED.try_lock() else { return };
    let now = Instant::now();
    let since = match *last {
        Some(at) => now.duration_since(at),
        None => {
            *last = Some(now);
            // (The frames are counted from the same moment as the seconds.)
            REPORTED_FRAME.store(victory_gpu::frames_begun(), Relaxed);
            return;
        }
    };
    if since < REPORT {
        return;
    }
    *last = Some(now);
    drop(last);
    let seconds = since.as_secs_f64().max(1e-3);
    let frame = victory_gpu::frames_begun();
    let frames = frame.saturating_sub(REPORTED_FRAME.swap(frame, Relaxed)).max(1) as f64;
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    // What the calls named, as the title counted them.
    let (built, unpacked) = (take(&COUNTS.structures[BUILD]), take(&COUNTS.structures[REHYDRATE]));
    // What the builds and copies were, from their descriptions: taken here,
    // once, for this line and the stats line.
    let made = Taken {
        bottom: take(&MADE.bottom),
        top: take(&MADE.top),
        updates: take(&MADE.updates),
        instances: take(&MADE.instances),
        copies: [0, 1, 2, 3, 4, 5].map(|mode| take(&MADE.copies[mode])),
    };
    // Tracing itself: the dispatches and draws whose programs read the
    // structures by address (counted by the GPU side, quiet calls too).
    let [walks, draws] = victory_gpu::structures_walked();
    // The four kinds that come every frame, then the time of all seven in the
    // title's library, and ours beside it.
    let calls: u64 = [BUILD, REHYDRATE, PREBUILD, COPY].iter().map(|&i| take(&COUNTS.calls[i])).sum();
    let library: u64 = COUNTS.nanos.iter().map(take).sum();
    let ours_by: [u64; OURS.len()] = std::array::from_fn(|i| take(&OURS_NANOS[i]));
    let ours = ours_by.iter().fold(0u64, |all, &n| all.saturating_add(n));
    let a_frame = |n: u64| n as f64 / frames;
    tracing::info!(
        "ray tracing (VICTORY_RT_NATIVE), over {frames:.0} frames in {seconds:.1} s: structures built {:.1}/s ({:.2} a frame: \
         {:.2} bottom, {:.2} top, {:.2} of them updates), {:.0} instances a top level; unpacked {:.1}/s; copies a frame: \
         compact {:.2}, clone {:.2}, other {:.2}; traced: {:.1} dispatches and {:.1} draws a frame walk the structures; \
         {:.1} calls/s of the builder, {:.3} ms/s in the title's library and {:.3} ms/s in ours ({}), on the title's threads",
        built as f64 / seconds,
        a_frame(built),
        a_frame(made.bottom),
        a_frame(made.top),
        a_frame(made.updates),
        made.instances as f64 / made.top.max(1) as f64,
        unpacked as f64 / seconds,
        a_frame(made.copies[1]),
        a_frame(made.copies[0]),
        a_frame(made.copies[2..].iter().sum()),
        a_frame(walks),
        a_frame(draws),
        calls as f64 / seconds,
        library as f64 / 1e6 / seconds,
        ours as f64 / 1e6 / seconds,
        ours_said(&ours_by, seconds),
    );
    if stamps_on() || victory_gpu::structure_sizes_early() {
        stats_line(frames, &made);
    }
    // Check mode (`VICTORY_RT_HW=check`): a line a program of what its walks
    // counted since the last one (nothing is counted otherwise).
    if victory_gpu::rt_on() {
        for check in victory_gpu::rt_check_taken() {
            tracing::info!("{}", check_said(&check));
            if check.native != 0 {
                tracing::info!("{}", native_said(&check));
            }
        }
    }
}

/// A walking program as the stats lines name it: the last 15 digits of its
/// logged hash (the key's top bits are not the program's: they say how its
/// walks ran), `#other` for key 0, the programs past those kept apart.
fn program_name(key: u64) -> String {
    if key == 0 { "#other".to_string() } else { format!("#{:015x}", key & 0x0FFF_FFFF_FFFF_FFFF) }
}

/// A walking program's direct dispatches on the trace line, per frame over
/// `frames`, and their threads (groups times the program's group size): one
/// count when every one had the same, else the fewest, the most and the
/// mean. "indirect" when none was direct (the card's groups, not known
/// here).
fn threads_said(k: &victory_gpu::CallStampKey, frames: f64) -> String {
    if k.direct == 0 {
        return "indirect".to_string();
    }
    let direct = k.direct as f64 / frames.max(1e-9);
    if k.least == k.most {
        format!("{direct:.1} direct of {} threads", k.least)
    } else {
        format!("{direct:.1} direct of {} to {} threads ({:.0} mean)", k.least, k.most, k.threads as f64 / k.direct as f64)
    }
}

/// How a walking program's walks ran, as its stamp key says: all of them
/// guided by the card (`CALL_STAMP_WHOLE`, the trace ends the walk on its
/// miss or hands it its leaf), some guided and the rest bound
/// (`CALL_STAMP_MIXED`), all bound (`CALL_STAMP_ASSISTED` alone, the trace
/// only says where their boxes begin), or emulated (none). The guided bits
/// are only ever set with the assisted one; alone they are not believed.
///
/// With the native modes on (`native`), the guided names are the native ones:
/// the walks the card drives are said "hardware (native)", with the bound ones
/// among them "hardware (native and bound)".
fn stamp_how(key: u64, native: bool) -> &'static str {
    let assisted = key & victory_gpu::CALL_STAMP_ASSISTED != 0;
    let whole = key & victory_gpu::CALL_STAMP_WHOLE != 0;
    let mixed = key & victory_gpu::CALL_STAMP_MIXED != 0;
    match (assisted, whole, mixed) {
        (true, true, _) if native => "hardware (native)",
        (true, false, true) if native => "hardware (native and bound)",
        (true, true, _) => "hardware (guided)",
        (true, false, true) => "hardware (guided and bound)",
        (true, false, false) => "hardware (bound)",
        // (no hardware slot was bound: whatever the program could do, its
        // walks ran as the console's)
        (false, _, _) => "emulated",
    }
}

/// Check mode's line of one program: the hardware's traces of the slots and
/// how they ended, the walks that found no slot, the title's own triangle
/// hits in the walks with those nearer than the bound the walk would have
/// been given and those in a walk whose trace missed (each also as a part
/// of the hits), and traces of another slot within one walk. Before the
/// bound must be 0; on a miss is the card's border misses; slot changes
/// must be 0 for the walks' resets to hold. Then the guided lane walks
/// (check guided; all 0 in check mode): the walks guided, the first traces
/// the title's top level did not agree with (must be 0) and those with no
/// leaf; the steps the walks took, the declines also as a part of the walks
/// guided; after done, the nearer commits (must be 0) and the title's hits
/// an ended walk skips; the title's tests of the card's triangle with those
/// whose distance, barycentrics or face are off the card's; and the node
/// tests of the guided part, a walk, with the walks past the long mark.
/// Totals since the last line.
fn check_said(c: &victory_gpu::RtCheck) -> String {
    let part = |n: u64| n as f64 / c.candidates.max(1) as f64;
    // (the guided walks' parts are of the walks guided, 1 for none)
    let walks = c.guided.max(1) as f64;
    format!(
        "ray tracing hardware check {}: traced {} (missed {}, vetoed {}), walks with no slot {}; the title's hits {}, \
         before the bound {} ({:.1e} of them), on a miss {} ({:.1e} of them); slot changes in a walk {}; \
         guided {} (instance bad {}, no leaf {}), entered {} (leaf given {}), done {}, declined {} instance and {} triangle \
         ({:.3} of the guided); after done nearer commits {}, hits {}; the card's triangle tested {} (t off {}, uv off {}, \
         facing off {}); visits {} ({:.1} a walk), long {}",
        program_name(c.key),
        c.traced,
        c.missed,
        c.vetoed,
        c.unassisted,
        c.candidates,
        c.before_bound,
        part(c.before_bound),
        c.on_miss,
        part(c.on_miss),
        c.slot_changes,
        c.guided,
        c.instance_bad,
        c.leaf_refused,
        c.entered,
        c.leaf_given,
        c.revisit_done,
        c.declined_instance,
        c.declined_triangle,
        (c.declined_instance + c.declined_triangle) as f64 / walks,
        c.late_commit,
        c.late_candidate,
        c.leaf_tested,
        c.t_off,
        c.uv_off,
        c.facing_off,
        c.visits,
        c.visits as f64 / walks,
        c.long,
    )
}

/// The native modes' line of one program, after [`check_said`]'s (printed in
/// `check-native` only, the one mode whose walks are counted): the walks the
/// card drove; beside them, not part of that count, the walks not driven
/// (`no slot`: no row held the node, the seal said not whole, or the ray was
/// not finite), of which those whose seal said not whole; the instances
/// entered and declined; the leaves handed, a walk, with the commits; the
/// rounds, a walk (every node test of a driven walk: its first, the ones
/// counted in the round, enter, leaf and done steps, and one instance node
/// for each instance entered or declined); the lanes left to the title's own
/// walk; the title's hits short of the driven walk's extent, as most lost,
/// with its part of the leaves handed; and the instances a recognised mask
/// would have hidden (must be 0 for the mask to be asked for); last, the lanes left
/// to the title's own walk told apart by cause (they add up to that count): sent
/// astray, at a later step, and at the first step a procedural candidate, a page of
/// the title's structure with no copy (or an instance past a 32-bit pointer), an
/// instance node that does not hold the index (its dword 28 holding the index in
/// its low 16 bits only, another instance's number, or neither), a walk not at the
/// root, an instance with no table, a (geometry, primitive) outside its table, no
/// entry, an entry that is not an element of the bottom level, and a node holding
/// another leaf; then, with the places asked for, the resolved lanes whose instance
/// node is not at the place of their own index. The lost part
/// says how many of the title's hits were in walks whose card found no candidate.
/// The parts a walk are over the walks driven (1 for none), the lost part over the
/// walks that were not left to the title's own (1 for none).
/// Totals since the last line.
fn native_said(c: &victory_gpu::RtCheck) -> String {
    let walks = c.native.max(1) as f64;
    // (a walk takes one round to begin, and one for every instance entered or declined)
    let rounds = 1.0 + (c.rounds + c.entered + c.declined_instance) as f64 / walks;
    format!(
        "ray tracing native check {}: native {} (not whole {}, no slot {}); instances entered {}, declined {}; \
         leaves handed {} ({:.1} a walk), commits {}; rounds {} ({:.1} a walk); left to the title's own walk {}; \
         lost at most {} ({} on a miss; {:.1e} of the walks that ended); mask wrong {}; \
         own walk by cause: stray {}, later {}, procedural {}, no copy {}, names itself in 16 bits {}, names another {}, \
         names none {}, not at root {}, no table {}, outside table {}, no entry {}, not an element {}, other leaf {}; \
         places moved {}",
        program_name(c.key),
        c.native,
        c.not_whole,
        c.unassisted,
        c.entered,
        c.declined_instance,
        c.leaf_given,
        c.leaf_given as f64 / walks,
        c.commits,
        c.rounds,
        rounds,
        c.nat_own,
        c.native_lost,
        c.lost_on_miss,
        c.native_lost as f64 / c.native.saturating_sub(c.nat_own).max(1) as f64,
        c.mask_wrong,
        c.own_stray,
        c.own_later,
        c.own_procedural,
        c.own_unmapped,
        c.own_named_low,
        c.own_named_other,
        c.own_named_none,
        c.own_root,
        c.own_no_table,
        c.own_entry_out,
        c.own_no_entry,
        c.own_not_element,
        c.own_other_leaf,
        c.place_moved,
    )
}

/// The seal's part of the stats line (`victory_gpu::rt_seal_said`) as a clause
/// to append to it; nothing when the seal said nothing (outside the native modes).
fn seal_part(said: String) -> String {
    if said.is_empty() { said } else { format!("; {said}") }
}

/// The line of `VICTORY_BVH_STATS` and `VICTORY_BVH_SIZE_EARLY`, per frame
/// over the `frames` since the last one, with the standing counts the report
/// took (`made`). The card's milliseconds are of calls recorded at least
/// eight frames before (their lists have run by then), so they lag the counts
/// beside them, and each kind's time is an upper bound: card work that is
/// still running when a call's first stamp is written counts in that call.
/// That holds for `trace` as well, which is not a call of the builder but
/// every dispatch that walks the structures, stamped by the GPU side; its
/// time is also said by program (the walking dispatches' keys), and the
/// programs' times add up to about the kind's.
fn stats_line(frames: f64, made: &Taken) {
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let per = |a: &AtomicU64| take(a) as f64 / frames;
    let held = victory_gpu::structure_sizes_held();
    // What became of the sizes written early (only with the switch).
    let early = if victory_gpu::structure_sizes_early() {
        format!(
            "; sizes written early {:.1}, not written {:.1}, changed by the library's call {}, copies that found them {} and not {}, \
             writes held back {}, other builder writers {}",
            per(&MADE.early),
            per(&MADE.early_refused),
            take(&MADE.early_undone),
            take(&MADE.early_copies[0]),
            take(&MADE.early_copies[1]),
            held[0],
            held[1]
        )
    } else {
        String::new()
    };
    if !stamps_on() {
        tracing::info!("ray tracing (VICTORY_BVH_SIZE_EARLY): {}", early.trim_start_matches("; "));
        return;
    }
    let card = victory_gpu::call_stamps_taken();
    let kinds: Vec<String> = STAMP_NAMES
        .iter()
        .enumerate()
        .map(|(k, name)| format!("{name} {:.2} ({:.1})", card.ms[k] / frames, card.read[k] as f64 / frames))
        .collect();
    // The programs the trace time is spent in, the most first: the key is
    // the last 15 digits of the program's logged hash, and its top three
    // bits say whether the walk was helped by the hardware's structures, and
    // whether all or some of its walks were guided by the card; then its
    // direct dispatches and their threads.
    let native = victory_gpu::rt_native();
    let programs: Vec<String> = card
        .by_key
        .iter()
        .take(PROGRAMS_SAID)
        .map(|k| {
            let name = program_name(k.key);
            let how = stamp_how(k.key, native);
            format!("{name} {:.2} ({:.1}) {how} [{}]", k.ms / frames, k.read as f64 / frames, threads_said(k, frames))
        })
        .collect();
    let programs = if programs.is_empty() { "none".to_string() } else { format!("{} of {}", programs.join(", "), card.by_key.len()) };
    // Our own bottom and top levels, with the hardware's structures on: what
    // was built, updated, unpacked, vetoed and refused, and their card time.
    let hardware = if victory_gpu::rt_on() {
        format!(
            "; hardware: {}; {} (hw bottom {:.2} ms, hw top {:.2} ms)",
            victory_gpu::rt_bottom_said(frames),
            victory_gpu::rt_top_said(frames),
            card.ms[victory_gpu::CALL_STAMP_HW_BOTTOM] / frames,
            card.ms[victory_gpu::CALL_STAMP_HW_TOP] / frames
        ) + &seal_part(victory_gpu::rt_seal_said(frames))
    } else {
        String::new()
    };
    // With the hardware's structures alone no geometry was read: the card's
    // times, our own builds' among them, and nothing that would read as zeros.
    if !stats_on() {
        tracing::info!(
            "ray tracing (VICTORY_RT_HW), per frame over {frames:.0}: card ms {}, {} stamps not read; trace by program: {programs}{hardware}{early}",
            kinds.join(", "),
            card.lost
        );
        return;
    }
    // The unpacked structures, as totals since the last line (they come as
    // the world does, not every frame).
    let statics = format!(
        "statics {} unpacked, {} bottom levels: plausible {}, unread {}; ranges {}",
        take(&MADE.statics),
        take(&MADE.static_bottom),
        take(&MADE.static_geometries[0]),
        take(&MADE.static_geometries[1]),
        Lie::take(&MADE.static_ranges, 1.0)
    );
    let ranges = Lie::take(&MADE.ranges, frames);
    let prebuilt = take(&MADE.prebuilt) as f64 / take(&MADE.prebuilt_triangles).max(1) as f64;
    let copies = made.copies.map(|n| n as f64 / frames);
    let formats = FORMATS.lock().unwrap_or_else(|e| e.into_inner()).take(frames);
    tracing::info!(
        "ray tracing (VICTORY_BVH_STATS), per frame over {frames:.0}: card ms {}, {} stamps not read; \
         trace by program: {programs}; \
         builds {:.1} bottom, {:.1} top, {:.1} updates; {:.1} geometries, {:.0} triangles, {:.0} boxes, {:.0} instances; \
         ranges {ranges}; {statics} (since the last line); \
         prebuild {prebuilt:.0} B a triangle; \
         copies clone {:.1}, compact {:.1}, decode {:.1}, serialise {:.1}, deserialise {:.1}, other {:.1}; descriptions {formats}{hardware}{early}",
        kinds.join(", "),
        card.lost,
        made.bottom as f64 / frames,
        made.top as f64 / frames,
        made.updates as f64 / frames,
        per(&MADE.geometries),
        per(&MADE.triangles),
        per(&MADE.boxes),
        made.instances as f64 / frames,
        copies[0],
        copies[1],
        copies[2],
        copies[3],
        copies[4],
        copies[5],
    );
}

/// The bytes at `at` up to the end of its 4 KiB page, `most` of them at most:
/// what of a description can be read without knowing how long it is.
fn peek<'a>(at: *const u8, most: usize) -> &'a [u8] {
    if at.is_null() {
        return &[];
    }
    let left = 4096 - (at as usize & 4095);
    // SAFETY: a description the title passes is readable at `at`, and a page
    // that is readable at one byte is readable to its end.
    unsafe { std::slice::from_raw_parts(at, left.min(most)) }
}

/// `bytes` as dwords, eight to a line, each line with its byte offset.
fn dwords(bytes: &[u8]) -> String {
    let mut text = String::new();
    for (line, row) in bytes.chunks(32).enumerate() {
        text.push_str(&format!("\n    +{:#05x}:", line * 32));
        for word in row.chunks_exact(4) {
            let word = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            text.push_str(&format!(" {word:08x}"));
        }
    }
    text
}

/// The title's builder object is made: `flag` is the constructor's second
/// argument (not named publicly).
extern "system" fn construct(this: *mut c_void, device: *mut c_void, flag: u8) -> *mut c_void {
    let Some(f) = original(CONSTRUCT) else {
        tracing::error!("ray tracing: the structure builder's constructor is not bound; the title's object is left as it is");
        return this;
    };
    let started = Instant::now();
    // SAFETY: the title's own constructor, with the title's arguments.
    let made = unsafe { std::mem::transmute::<*const (), Construct>(f)(this, device, flag) };
    note(CONSTRUCT, 0, started.elapsed());
    tracing::info!(
        object = format_args!("{:#x}", this as usize),
        device = format_args!("{:#x}", device as usize),
        flag,
        "ray tracing: the title made its structure builder"
    );
    made
}

extern "system" fn destroy(this: *mut c_void) {
    let Some(f) = original(DESTROY) else {
        unbound(DESTROY);
        return;
    };
    let started = Instant::now();
    // SAFETY: the title's own destructor, on the title's object.
    unsafe { std::mem::transmute::<*const (), Destroy>(f)(this) };
    note(DESTROY, 0, started.elapsed());
}

/// `count` builds recorded on `list`, described by the console's batched
/// descriptions at `descs` ([`BatchedDesc`]; when traced, the first of
/// them are logged as read and as dwords, with the facts each asks back).
extern "system" fn build_batched(this: *mut c_void, list: *mut c_void, count: u32, descs: *const c_void) {
    let Some(f) = original(BUILD) else {
        unbound(BUILD);
        return;
    };
    if first(BUILD) {
        let shown = (count as usize).min(4);
        let batch = descs.cast::<BatchedDesc>();
        // SAFETY: `count` descriptions at `descs`, as the title says; null is skipped.
        let some: Vec<BatchedDesc> = if batch.is_null() {
            Vec::new()
        } else {
            (0..shown).map(|n| unsafe { batch.add(n).read_unaligned() }).collect()
        };
        // What each asks back: read through `peek`, which stops at the end
        // of the page (the count is the title's and is not trusted).
        let asked: Vec<Vec<PostbuildDesc>> = some
            .iter()
            .map(|d| {
                let bytes = peek(d.postbuild as *const u8, (d.postbuild_count as usize).min(4) * size_of::<PostbuildDesc>());
                bytes
                    .chunks_exact(size_of::<PostbuildDesc>())
                    // SAFETY: sixteen readable bytes, read unaligned as plain integers.
                    .map(|c| unsafe { c.as_ptr().cast::<PostbuildDesc>().read_unaligned() })
                    .collect()
            })
            .collect();
        tracing::info!(
            list = format_args!("{:#x}", list as usize),
            count,
            descs = format_args!("{:#x}", descs as usize),
            some = format_args!("{some:x?}"),
            asked = format_args!("{asked:x?}"),
            "ray tracing trace: build batched{}",
            dwords(peek(descs.cast(), PEEK))
        );
        // What the first build is made of: its geometry descriptions (a
        // bottom level's; the console's layout of them is not known to be
        // the PC's) or the start of its instances (a top level's), as
        // dwords. The title's memory, which its builder reads on the CPU
        // for the sizes.
        if let Some(first) = some.first() {
            tracing::info!(
                kind = first.build.inputs.kind,
                count = first.build.inputs.count,
                layout = first.build.inputs.layout,
                "ray tracing trace: the first build's inputs{}",
                dwords(peek(first.build.inputs.descs as *const u8, PEEK))
            );
        }
    }
    // (Timed as ours: the library's size calculation is asked a second time
    // in there, per build, and that call is in no other number.)
    let ours = Instant::now();
    let mut seen = extents(this, descs.cast(), count);
    OURS_NANOS[OURS_BUILD_SIZES].fetch_add(nanos(ours.elapsed()), Relaxed);
    // (`VICTORY_VK_RT_CARD_PAGES`.) The bottom levels this batch updates in place and the
    // extents it builds otherwise, before the builder records the call: under the Vulkan
    // bridge the pages of the first are kept in card memory.
    if rt_card_pages_enabled() {
        if seen.hw.is_empty() && seen.tops.is_empty() {
            victory_gpu::rt_card_pages(&[], &[]);
        } else {
            let in_place = |b: &&BottomBuild| b.flags & PERFORM_UPDATE != 0 && b.dest != 0 && b.source == b.dest;
            let updated: Vec<(u64, u64)> = seen.hw.iter().filter(in_place).map(|b| (b.dest, b.title_len)).collect();
            let others: Vec<(u64, u64)> = seen
                .hw
                .iter()
                .filter(|b| !in_place(b))
                .map(|b| (b.dest, b.title_len))
                .chain(seen.tops.iter().map(|t| (t.dest, t.title_len)))
                .collect();
            victory_gpu::rt_card_pages(&updated, &others);
        }
    }
    // The card's time for the calls the library records here, by what the
    // batch builds (stamps in the title's list, around the call).
    let stamp = stamps_on().then(|| victory_gpu::call_stamp_begin(list.cast_const(), seen.stamp())).flatten();
    let started = Instant::now();
    // The title's own function, with the title's arguments; or, with the hardware's
    // structures and `VICTORY_RT_SW_UPDATES=0`, without the batch's updates in place of
    // bottom levels ([`without_updates`]).
    match without_updates(descs.cast(), count) {
        Some(kept) if kept.is_empty() => {}
        // SAFETY: the title's own function; `kept` are the title's descriptions, fewer.
        Some(kept) => unsafe {
            std::mem::transmute::<*const (), Build>(f)(this, list, kept.len() as u32, kept.as_ptr().cast())
        },
        // SAFETY: the title's own function, with the title's arguments.
        None => unsafe { std::mem::transmute::<*const (), Build>(f)(this, list, count, descs) },
    }
    let took = started.elapsed();
    if let Some(stamp) = stamp {
        victory_gpu::call_stamp_end(list.cast_const(), stamp);
    }
    // With the hardware's structures: ours of the batch's bottom levels,
    // recorded right after the title's, and statics still waiting for room
    // before them, so a batch of top levels alone tries those too; then ours
    // of its top levels, into their slots (timed as ours).
    if victory_gpu::rt_on() {
        let ours = Instant::now();
        victory_gpu::structures_built_hw(list.cast_const(), std::mem::take(&mut seen.hw), std::mem::take(&mut seen.tops));
        OURS_NANOS[OURS_BUILD_HW].fetch_add(nanos(ours.elapsed()), Relaxed);
    }
    // The size written early must still be there: the call records for the
    // card and should not touch the title's memory.
    if let Some((slot, size)) = seen.early {
        // SAFETY: the buffer `structure_size_early` found and wrote a moment ago, 8-aligned.
        let now = unsafe { (slot as *const u64).read_volatile() };
        if now != size {
            MADE.early_undone.fetch_add(1, Relaxed);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("ray tracing: the library's build call changed a size written early (VICTORY_BVH_SIZE_EARLY)"));
        }
    }
    note(BUILD, u64::from(count), took);
}

/// Whether the Vulkan bridge's card-page pool (`VICTORY_VK_RT_CARD_PAGES`) may be active
/// for this run: false on D3D12 or when explicitly disabled (`0`), avoiding per-batch
/// allocations in [`build_batched`].
fn rt_card_pages_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let vk = std::env::var("VICTORY_BACKEND")
            .is_ok_and(|v| v.eq_ignore_ascii_case("vulkan") || v.eq_ignore_ascii_case("shadow"));
        let not_off = std::env::var("VICTORY_VK_RT_CARD_PAGES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .is_none_or(|mb| mb > 0);
        vk && not_off
    })
}

/// With the hardware's structures and `VICTORY_RT_SW_UPDATES=0`: the batch as the console's
/// builder is to record it, without its updates in place of bottom levels (a build that
/// updates the structure it is given, wants nothing told back and is no top level). `None`:
/// the batch as it is.
///
/// Such an update is a skinned mesh in this frame's pose. The hardware's copy of it is
/// updated all the same, right after the call, and a ray's hit is found in that one; of the
/// console's structure the hardware's side reads the leaves (which triangle of which
/// geometry: no update changes them) and the top level's instances, which are built as
/// before. What is left with the pose of the last build is the boxes of the console's own
/// bottom level, which only a walk by the console's own programs reads.
///
/// A build is left out whole, never a stage of it: the builder's programs feed each other
/// through memory (`victory_gpu::pipeline`), and they are recorded by the library for the
/// builds it is given. The card's time for them was most of a frame (the program
/// `c42a31951201f9a0`, 7 to 25 times a frame at 4 to 10 ms, of 9 to 20 ms for all the
/// drawing).
fn without_updates(batch: *const BatchedDesc, count: u32) -> Option<Vec<BatchedDesc>> {
    static OFF: OnceLock<bool> = OnceLock::new();
    if !*OFF.get_or_init(|| std::env::var_os("VICTORY_RT_SW_UPDATES").is_some_and(|v| v == "0")) {
        return None;
    }
    if batch.is_null() || count == 0 || count > BATCH_MOST || !victory_gpu::rt_on() {
        return None;
    }
    // SAFETY: `count` descriptions at `batch`, as the title says (read as the library reads them).
    let all: Vec<BatchedDesc> = (0..count as usize).map(|n| unsafe { batch.add(n).read_unaligned() }).collect();
    let update = |d: &BatchedDesc| {
        d.build.inputs.kind == BOTTOM_LEVEL
            && d.build.inputs.flags & PERFORM_UPDATE != 0
            && d.build.dest != 0
            && d.build.source == d.build.dest
            && d.postbuild_count == 0
    };
    let kept: Vec<BatchedDesc> = all.iter().copied().filter(|d| !update(d)).collect();
    let left = (all.len() - kept.len()) as u64;
    if left == 0 {
        return None;
    }
    SW_UPDATES_LEFT.fetch_add(left, Relaxed);
    Some(kept)
}

/// Updates in place the console's builder was not given ([`without_updates`]), since the start.
static SW_UPDATES_LEFT: AtomicU64 = AtomicU64::new(0);

/// Builds of one batch looked at for their extents, at most (the title's
/// batches are of 16).
const BATCH_MOST: u32 = 4096;

/// By a built structure's address: the title address its build was told to
/// store the compacted size at (the first fact of its `PostbuildDesc`s that
/// is of kind 0). Read again when the structure is copied.
static SIZE_SLOTS: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());
/// Slots kept at most; past it all are let go (a copy whose slot is not
/// known is sized by the GPU side's guess, as without this).
const SLOTS_MOST: usize = 1 << 16;

/// Top-level builds and updates logged in full, at most, each.
const TRACED_LATE: u64 = 4;
/// Top-level builds and updates seen since the start (for [`TRACED_LATE`]).
static LATE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// With `VICTORY_RT_TRACE=1`: the first top-level builds and the first
/// updates of a run are logged whenever they come, as the first build calls
/// are: the description as dwords and the start of what it is made of (a top
/// level's instances, a bottom level's geometry descriptions). The first
/// [`TRACED`] build calls of every traced run were bottom levels built anew,
/// so neither a top level nor an update was ever seen whole.
///
/// `desc` is our copy of the title's description. What it points at is title
/// memory that nothing here has read yet, so it is read through the kernel
/// (an address that is not mapped fails and is said), up to the end of its
/// page: [`PEEK`] bytes at most, into the stack, only for the log.
fn trace_late(desc: &BatchedDesc) {
    let build = desc.build;
    let top = build.inputs.kind == TOP_LEVEL;
    let update = build.inputs.flags & PERFORM_UPDATE != 0 && build.source != 0;
    // (Both counted before either is asked: a top level that is an update is
    // one of the first of each.)
    let first_top = top && LATE[0].fetch_add(1, Relaxed) < TRACED_LATE;
    let first_update = update && LATE[1].fetch_add(1, Relaxed) < TRACED_LATE;
    if !first_top && !first_update {
        return;
    }
    // SAFETY: a description is 80 bytes of plain integers without padding (the sizes are asserted), read where our copy lies.
    let whole = unsafe { std::slice::from_raw_parts(std::ptr::from_ref(desc).cast::<u8>(), size_of::<BatchedDesc>()) };
    let at = build.inputs.descs;
    let mut made_of = [0u8; PEEK];
    let len = PEEK.min(4096 - (at & 4095) as usize);
    let inputs = if victory_gpu::read_title_memory(at, &mut made_of[..len]) {
        dwords(&made_of[..len])
    } else {
        " (not readable)".to_string()
    };
    tracing::info!(
        level = if top { "top" } else { "bottom" },
        update,
        dest = format_args!("{:#x}", build.dest),
        source = format_args!("{:#x}", build.source),
        scratch = format_args!("{:#x}", build.scratch),
        flags = format_args!("{:#x}", build.inputs.flags),
        count = build.inputs.count,
        layout = build.inputs.layout,
        descs = format_args!("{at:#x}"),
        "ray tracing trace: one of the first top-level builds or updates, its description{}\n  then what it is made of (a top level's instances, a bottom level's geometries){inputs}",
        dwords(whole)
    );
}

/// Files the size slot a build names under the structure's address.
///
/// A build that names no slot lets go of the one an earlier build at the same
/// address named: structure memory is reused, and a copy of this structure
/// would otherwise be sized by what the other one's slot holds, another
/// structure's size. An update in place (`PERFORM_UPDATE`, its source its
/// own address) is not another structure: it is the one the slot was named
/// for, nothing in the update writes the slot, and the title's compaction of
/// it can come a frame or two after it, so its slot is kept.
fn note_slot(slots: &mut std::collections::BTreeMap<u64, u64>, build: &BuildDesc, slot: Option<u64>) {
    if let Some(at) = slot {
        // (Past the most kept, all are let go, as `SLOTS_MOST` says.)
        if slots.len() >= SLOTS_MOST {
            slots.clear();
        }
        slots.insert(build.dest, at);
        return;
    }
    let in_place = build.inputs.flags & PERFORM_UPDATE != 0 && build.source == build.dest;
    if !in_place {
        slots.remove(&build.dest);
    }
}

/// Tells the GPU side how long each structure and each scratch memory of a
/// batch is, before the builder's dispatches for it are recorded
/// (`victory_gpu::structure_extent`): the dispatches name both by their
/// start alone. The lengths are the builder's own, from the calculation the
/// title used to allocate them (asked again here: it runs on the CPU and
/// records nothing).
///
/// What the batch is made of comes back (`Seen`) and is counted for the
/// standing line (levels, updates, a top level's instances: all from the
/// inputs read here anyway). With
/// `VICTORY_BVH_SIZE_EARLY` the prebuild size is also stored into each size
/// slot here, on the title's thread, before the library's call is recorded;
/// with `VICTORY_BVH_STATS` the geometry descriptions are read (the library
/// has just read them itself) and counted. With the hardware's structures
/// on, each bottom level's descriptions are read the same way, once for
/// both, and handed back whole for ours ([`Seen::hw`]).
fn extents(this: *mut c_void, batch: *const BatchedDesc, count: u32) -> Seen {
    let mut seen = Seen::default();
    let Some(sizes) = original(PREBUILD) else {
        // (No lengths and no slots for this batch: said, since every copy
        // and every root view of it is then sized by a guess.)
        unbound(PREBUILD);
        return seen;
    };
    if batch.is_null() {
        return seen;
    }
    // Both switches are read once; the batch's sums are added to the
    // statics once, after the loop.
    let early = victory_gpu::structure_sizes_early();
    let stats = stats_on();
    let hw = victory_gpu::rt_on();
    let (mut early_written, mut early_refused) = (0u64, 0u64);
    let (mut geometries, mut triangles, mut boxes, mut instances) = (0u64, 0u64, 0u64, 0u64);
    let (mut prebuilt, mut prebuilt_triangles) = (0u64, 0u64);
    let mut ranges = [0u64; 3];
    for n in 0..count.min(BATCH_MOST) as usize {
        // SAFETY: `count` descriptions at `batch`, as the title says.
        let desc = unsafe { batch.add(n).read_unaligned() };
        let build = desc.build;
        if build.dest == 0 {
            continue;
        }
        // Where the compacted size is to be stored, for the copy to come.
        let asked = peek(desc.postbuild as *const u8, (desc.postbuild_count as usize).min(4) * size_of::<PostbuildDesc>());
        let slot = asked
            .chunks_exact(size_of::<PostbuildDesc>())
            // SAFETY: sixteen readable bytes, read unaligned as plain integers.
            .map(|c| unsafe { c.as_ptr().cast::<PostbuildDesc>().read_unaligned() })
            .find(|fact| fact.kind == 0 && fact.dest != 0);
        // The slot is filed by the structure's address (one lock either way).
        note_slot(&mut SIZE_SLOTS.lock().unwrap_or_else(|e| e.into_inner()), &build, slot.map(|fact| fact.dest));
        let mut needs = PrebuildInfo::default();
        // SAFETY: the title's own function, as the title calls it (no stream
        // description in any call seen), on a copy of the title's inputs.
        unsafe { std::mem::transmute::<*const (), Prebuild>(sizes)(this, &raw const build.inputs, std::ptr::null(), &raw mut needs) };
        // (An update over itself keeps the extent it already has.)
        let len = kept_extent(build.inputs.kind, build.inputs.flags, build.dest, build.source, needs.result, victory_gpu::structure_extent_at(build.dest));
        victory_gpu::structure_extent(build.dest, len);
        if build.scratch != 0 {
            // (An update has a scratch size of its own; the larger covers both.)
            victory_gpu::structure_extent(build.scratch, needs.scratch.max(needs.update_scratch));
        }
        // What it is: top or bottom level (a top level's count is of its
        // instances), a build or an update of one.
        if build.inputs.kind == TOP_LEVEL {
            seen.top += 1;
            instances += u64::from(build.inputs.count);
            // The records of a top level laid out as an array are read by
            // address on the card when they are not in upload memory (the
            // hardware's structures, `victory_gpu::rt`): named as an extent so
            // their pages get a place however long the top level is.
            if hw && build.inputs.layout == LAYOUT_ARRAY && build.inputs.count > 0 && build.inputs.descs != 0 {
                victory_gpu::structure_extent(build.inputs.descs, u64::from(build.inputs.count) * 64);
            }
        } else if build.inputs.kind == BOTTOM_LEVEL {
            seen.bottom += 1;
        }
        if build.inputs.flags & PERFORM_UPDATE != 0 && build.source != 0 {
            seen.updates += 1;
        }
        // (With `VICTORY_RT_TRACE`: the first top levels and updates, whole.)
        if traced() {
            trace_late(&desc);
        }
        // A top level is built of ours into its slot once the title's call
        // is recorded (its records are read then, where they lie).
        if hw && build.inputs.kind == TOP_LEVEL {
            seen.tops.push(top_build(&build, needs.result));
        }
        // The prebuild size is never smaller than the compacted size: put
        // it where the title will read the compacted size, now, so that a
        // read before our submission lands finds room to spare.
        if early && let Some(fact) = slot {
            if victory_gpu::structure_size_early(fact.dest, needs.result) {
                early_written += 1;
                seen.early.get_or_insert((fact.dest, needs.result));
            } else {
                early_refused += 1;
            }
        }
        // (Only a bottom level's geometry is read, and only for these two.)
        if (!stats && !hw) || build.inputs.kind != BOTTOM_LEVEL {
            continue;
        }
        // The geometries, one description of each, read once.
        let descs = read_geometries(&build.inputs);
        // Ours is built of the same descriptions, the builder's size its
        // extent, once the title's call is recorded.
        if hw {
            seen.hw.push(BottomBuild {
                dest: build.dest,
                source: build.source,
                title_len: len,
                flags: build.inputs.flags,
                geometries: geometries_whole(&build.inputs, &descs),
            });
        }
        if !stats {
            continue;
        }
        // A run of the same kind is counted with one lock.
        let read = descs.len() as u64;
        let (mut sum, mut every) = (0u64, read > 0);
        let mut run: Option<(u32, u64, Option<GeometryDesc>)> = None;
        for desc in descs {
            let (key, tris) = match &desc {
                Some(d) => (format_key(d), triangle_count(d)),
                None => (UNREAD_KEY, 0),
            };
            sum += tris;
            boxes += desc.as_ref().map_or(0, box_count);
            // Where its indices and vertices lie, for a copy to serve.
            if let Some(d) = &desc {
                Lie::count(d, &mut ranges);
            }
            every &= tris > 0;
            if run.as_ref().is_some_and(|r| r.0 == key)
                && let Some(r) = run.as_mut()
            {
                r.1 += 1;
            } else {
                if let Some((k, len, first)) = run.take() {
                    count_format(k, len, first.as_ref(), &build.inputs);
                }
                run = Some((key, 1, desc));
            }
        }
        if let Some((k, len, first)) = run {
            count_format(k, len, first.as_ref(), &build.inputs);
        }
        geometries += read;
        triangles += sum;
        if every && sum > 0 {
            prebuilt += needs.result;
            prebuilt_triangles += sum;
        }
    }
    // The standing counts, of every run: four sums a batch, from inputs that
    // were read for the lengths.
    MADE.bottom.fetch_add(u64::from(seen.bottom), Relaxed);
    MADE.top.fetch_add(u64::from(seen.top), Relaxed);
    MADE.updates.fetch_add(u64::from(seen.updates), Relaxed);
    MADE.instances.fetch_add(instances, Relaxed);
    if stats {
        MADE.geometries.fetch_add(geometries, Relaxed);
        MADE.triangles.fetch_add(triangles, Relaxed);
        MADE.boxes.fetch_add(boxes, Relaxed);
        MADE.prebuilt.fetch_add(prebuilt, Relaxed);
        MADE.prebuilt_triangles.fetch_add(prebuilt_triangles, Relaxed);
        for (sum, n) in MADE.ranges.iter().zip(ranges) {
            sum.fetch_add(n, Relaxed);
        }
    }
    if early {
        MADE.early.fetch_add(early_written, Relaxed);
        MADE.early_refused.fetch_add(early_refused, Relaxed);
    }
    seen
}

/// A structure copied (or compacted, by `mode`) from `source` to `dest`, both
/// title addresses, recorded on `list`.
extern "system" fn copy_structure(this: *mut c_void, list: *mut c_void, dest: u64, source: u64, mode: i32) {
    let Some(f) = original(COPY) else {
        unbound(COPY);
        return;
    };
    if first(COPY) {
        tracing::info!(
            list = format_args!("{:#x}", list as usize),
            dest = format_args!("{dest:#x}"),
            source = format_args!("{source:#x}"),
            mode,
            "ray tracing trace: copy"
        );
    }
    // The copy's length, by its mode. A compaction is as long as the
    // compacted size the title read back from the slot its build named
    // (`SIZE_SLOTS`); the GPU side reads it there. A clone is as long as its
    // source, by Direct3D's contract: the source's whole extent is noted for
    // `dest` (a clone of a compacted copy is as long as that copy's noted
    // size). The other modes (decode, serialise, deserialise) write layouts
    // whose length the title's own size calls give, which nothing here
    // asks: nothing is noted and their dispatches are sized by the guess.
    // Only compactions were ever seen (204 traced copies, all mode 1).
    // (Timed as ours, with the batches' lengths: once a copy.)
    let ours = Instant::now();
    let (slot, sized) = match mode {
        COPY_COMPACT => {
            let slot = SIZE_SLOTS.lock().unwrap_or_else(|e| e.into_inner()).get(&source).copied().unwrap_or(0);
            (slot, victory_gpu::structure_copied(dest, source, slot))
        }
        COPY_CLONE => {
            let whole = victory_gpu::structure_extent_from(source);
            if let Some(whole) = whole {
                victory_gpu::structure_extent(dest, whole);
            }
            (0, whole)
        }
        _ => (0, None),
    };
    OURS_NANOS[OURS_COPY_LENGTHS].fetch_add(nanos(ours.elapsed()), Relaxed);
    if traced() && COUNTS.ever[COPY].load(Relaxed) <= 64 {
        tracing::info!(
            dest = format_args!("{dest:#x}"),
            source = format_args!("{source:#x}"),
            slot = format_args!("{slot:#x}"),
            whole = ?victory_gpu::structure_extent_from(source),
            mode,
            sized = ?sized,
            "ray tracing trace: a copy's length, a compaction's from the size the title read, a clone's its source's (none: what the slot held was not a size of this structure, the source's length is not known, or the mode is not sized)"
        );
    }
    // (Counted in every run: the standing line says the copies by mode.)
    let by_mode = usize::try_from(mode).ok().filter(|m| *m <= 4).unwrap_or(5);
    MADE.copies[by_mode].fetch_add(1, Relaxed);
    // Whether the size written early was still in the slot when the copy was
    // recorded: the size the copy is made by is the whole structure's then.
    if slot != 0 && victory_gpu::structure_sizes_early() {
        let found = sized.is_some() && sized == victory_gpu::structure_extent_from(source);
        MADE.early_copies[usize::from(!found)].fetch_add(1, Relaxed);
    }
    let stamp = stamps_on()
        .then(|| victory_gpu::call_stamp_begin(list.cast_const(), if mode == COPY_COMPACT { STAMP_COMPACT } else { STAMP_COPY }))
        .flatten();
    let started = Instant::now();
    // SAFETY: the title's own function, with the title's arguments.
    unsafe { std::mem::transmute::<*const (), Copy>(f)(this, list, dest, source, mode) };
    let took = started.elapsed();
    if let Some(stamp) = stamp {
        victory_gpu::call_stamp_end(list.cast_const(), stamp);
    }
    // With the hardware's structures: ours follows the title's copy, moved
    // by a compaction, cloned by a clone (recorded after the title's), by
    // the copy's length as looked up above (timed as ours).
    if victory_gpu::rt_on() {
        let ours = Instant::now();
        victory_gpu::structure_copied_hw(list.cast_const(), dest, sized, source, mode);
        OURS_NANOS[OURS_COPY_HW].fetch_add(nanos(ours.elapsed()), Relaxed);
    }
    note(COPY, 1, took);
}

/// The sizes a build of `inputs` needs at most, stored at `info` (computed
/// on the CPU by the title's DLL; nothing is recorded).
extern "system" fn prebuild_info(this: *mut c_void, inputs: *const Inputs, stream: *const c_void, info: *mut PrebuildInfo) {
    let Some(f) = original(PREBUILD) else {
        // (Nothing is stored at `info`: the title is not told sizes we do not know.)
        unbound(PREBUILD);
        return;
    };
    let started = Instant::now();
    // SAFETY: the title's own function, with the title's arguments.
    unsafe { std::mem::transmute::<*const (), Prebuild>(f)(this, inputs, stream, info) };
    note(PREBUILD, 1, started.elapsed());
    if first(PREBUILD) {
        // SAFETY: the title's description, read where it is; null is skipped.
        let asked = (!inputs.is_null()).then(|| unsafe { inputs.read_unaligned() });
        // SAFETY: what the title's function has just stored; null is skipped.
        let needs = (!info.is_null()).then(|| unsafe { info.read_unaligned() });
        tracing::info!(
            ?asked,
            ?needs,
            stream = format_args!("{:#x}", stream as usize),
            "ray tracing trace: prebuild info{}",
            dwords(peek(stream.cast(), 64))
        );
    }
}

/// `count` packed structures unpacked, recorded on `list`: each of `descs`
/// names where the packed bytes are and where the structure goes; `more` is
/// an array of one value a structure (not named publicly).
extern "system" fn rehydrate_batched(
    this: *mut c_void,
    list: *mut c_void,
    count: u32,
    descs: *const BuildDesc,
    more: *const u64,
) -> i32 {
    // (E_NOTIMPL: the title is told the structures were not unpacked.)
    let Some(f) = original(REHYDRATE) else {
        unbound(REHYDRATE);
        return 0x8000_4001_u32 as i32;
    };
    if first(REHYDRATE) {
        let shown = (count as usize).min(4);
        // SAFETY: `count` descriptions at `descs`, as the title says; null is skipped.
        let some: Vec<BuildDesc> = if descs.is_null() {
            Vec::new()
        } else {
            (0..shown).map(|n| unsafe { descs.add(n).read_unaligned() }).collect()
        };
        tracing::info!(
            list = format_args!("{:#x}", list as usize),
            count,
            ?some,
            "ray tracing trace: rehydrate batched, descriptions then the second array{}{}",
            dwords(peek(descs.cast(), shown * size_of::<BuildDesc>())),
            dwords(peek(more.cast(), shown * 8))
        );
    }
    // With `VICTORY_BVH_STATS`: what the unpacked structures are made of, as
    // far as their descriptions say (timed as ours).
    if stats_on() {
        let ours = Instant::now();
        statics(descs, count);
        OURS_NANOS[OURS_REHYDRATE_STATICS].fetch_add(nanos(ours.elapsed()), Relaxed);
    }
    let stamp = stamps_on().then(|| victory_gpu::call_stamp_begin(list.cast_const(), STAMP_REHYDRATE)).flatten();
    let started = Instant::now();
    // SAFETY: the title's own function, with the title's arguments.
    let result = unsafe { std::mem::transmute::<*const (), Rehydrate>(f)(this, list, count, descs, more) };
    let took = started.elapsed();
    if let Some(stamp) = stamp {
        victory_gpu::call_stamp_end(list.cast_const(), stamp);
    }
    note(REHYDRATE, u64::from(count), took);
    // With the trace of what the veto's causes count
    // (`VICTORY_RT_MISSING_TRACE=1`): every description of the call as the
    // title gave it (where the structure goes, where its packed bytes are,
    // the length its header says), and whether the call succeeded.
    if victory_gpu::rt_missing_trace_on() && !descs.is_null() {
        for n in 0..count.min(BATCH_MOST) as usize {
            // SAFETY: `count` descriptions at `descs`, as the title says.
            let desc = unsafe { descs.add(n).read_unaligned() };
            let len = victory_gpu::packed_structure_len(desc.dest).unwrap_or(0);
            let detail = victory_gpu::rt_missing_rehydrate_detail(desc.inputs.kind, result >= 0);
            victory_gpu::rt_missing_rehydrated(desc.dest, desc.source, len, detail);
        }
    }
    if result < 0 {
        tracing::warn!(result = format_args!("{result:#x}"), count, "ray tracing: the title's builder refused to unpack structures");
    } else {
        // With the hardware's structures: ours of the unpacked bottom levels,
        // built from their geometry right after (timed as ours).
        let ours = Instant::now();
        let builds = hw_statics(this, descs, count);
        if !builds.is_empty() {
            victory_gpu::structures_static_hw(list.cast_const(), builds);
        }
        OURS_NANOS[OURS_REHYDRATE_HW].fetch_add(nanos(ours.elapsed()), Relaxed);
    }
    result
}

/// The extent a static is keyed by when its packed header does not read
/// (not streamed in yet when the unpacking is recorded): the alignment of a
/// structure, so it never reaches over a neighbour, and only a structure
/// that begins at it or inside it takes its place.
const STATIC_EXTENT_LEAST: u64 = 256;

/// With the hardware's structures on (`victory_gpu::rt_on`; none without):
/// the bottom levels of the `count` unpackings at `descs` whose every
/// geometry reads as Direct3D's ([`plausible`]), each with its extent: the
/// bytes its packed header says it takes unpacked in place (statics ship
/// compacted, so they lie closer together than the title's size calculation
/// for their inputs, a fresh build's, would have them), at most that size,
/// and [`STATIC_EXTENT_LEAST`] when the header does not read. One that does
/// not read is handed on with why, so it is counted refused. The title's
/// size function is only asked of descriptions that read, since it reads
/// them itself.
fn hw_statics(this: *mut c_void, descs: *const BuildDesc, count: u32) -> Vec<BottomBuild> {
    if !victory_gpu::rt_on() || descs.is_null() {
        return Vec::new();
    }
    let Some(sizes) = original(PREBUILD) else {
        unbound(PREBUILD);
        return Vec::new();
    };
    let mut builds = Vec::new();
    for n in 0..count.min(BATCH_MOST) as usize {
        // SAFETY: `count` descriptions at `descs`, as the title says.
        let desc = unsafe { descs.add(n).read_unaligned() };
        if desc.inputs.kind != BOTTOM_LEVEL || desc.dest == 0 {
            continue;
        }
        let geometries = geometries_whole(&desc.inputs, &read_geometries(&desc.inputs));
        // Its extent, of geometry that reads only: what its header says it
        // takes, never past the builder's size of a fresh build.
        let title_len = match &geometries {
            Ok(g) if g.iter().all(plausible) => {
                let mut needs = PrebuildInfo::default();
                // SAFETY: the title's own function, as `extents` calls it, on
                // a copy of the title's inputs whose descriptions all read.
                unsafe { std::mem::transmute::<*const (), Prebuild>(sizes)(this, &raw const desc.inputs, std::ptr::null(), &raw mut needs) };
                let packed = victory_gpu::packed_structure_len(desc.dest);
                // (A builder's size of 0 says nothing: the header alone.)
                let most = if needs.result == 0 { u64::MAX } else { needs.result };
                packed.map_or(STATIC_EXTENT_LEAST, |len| len.min(most))
            }
            // (Not sized: refused by its geometry when it is planned.)
            _ => 0,
        };
        builds.push(BottomBuild { dest: desc.dest, source: 0, title_len, flags: desc.inputs.flags, geometries });
    }
    builds
}

/// Counts what the `count` unpackings at `descs` say their structures are
/// made of: the bottom levels' geometry descriptions, read as a build's are
/// ([`geometry`], through the kernel), as Direct3D's or not, and where each
/// one's index and vertex ranges lie ([`Lie`]). Whether the statics can be
/// built again from their geometry rests on these: their packed bytes are
/// all the title hands the builder otherwise.
fn statics(descs: *const BuildDesc, count: u32) {
    if descs.is_null() {
        return;
    }
    let (mut bottom, mut read_as_ours, mut unread) = (0u64, 0u64, 0u64);
    let mut ranges = [0u64; 3];
    let count = count.min(BATCH_MOST);
    for n in 0..count as usize {
        // SAFETY: `count` descriptions at `descs`, as the title says.
        let desc = unsafe { descs.add(n).read_unaligned() };
        if desc.inputs.kind != BOTTOM_LEVEL {
            continue;
        }
        bottom += 1;
        // Each geometry as a build's is read: through the kernel, bounded.
        for g in 0..desc.inputs.count.min(GEOMETRIES_MOST) {
            match geometry(&desc.inputs, g).filter(plausible) {
                Some(d) => {
                    read_as_ours += 1;
                    Lie::count(&d, &mut ranges);
                }
                None => unread += 1,
            }
        }
    }
    // The batch's sums, added once.
    MADE.statics.fetch_add(u64::from(count), Relaxed);
    MADE.static_bottom.fetch_add(bottom, Relaxed);
    MADE.static_geometries[0].fetch_add(read_as_ours, Relaxed);
    MADE.static_geometries[1].fetch_add(unread, Relaxed);
    for (sum, n) in MADE.static_ranges.iter().zip(ranges) {
        sum.fetch_add(n, Relaxed);
    }
}

extern "system" fn set_morton(this: *mut c_void, wide: u8) {
    let Some(f) = original(MORTON) else {
        unbound(MORTON);
        return;
    };
    // (The title sets it around every batch: only the first few are logged.)
    if first(MORTON) {
        tracing::info!(wide, "ray tracing trace: the title sets the builder's Morton codes to 64 bits (1) or 32 (0)");
    }
    let started = Instant::now();
    // SAFETY: the title's own function, with the title's arguments.
    unsafe { std::mem::transmute::<*const (), Morton>(f)(this, wide) };
    note(MORTON, 0, started.elapsed());
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixed;
    impl ImportResolver for Fixed {
        fn resolve(&self, dll: &str, _: &ImportSymbol) -> Resolution {
            if dll.eq_ignore_ascii_case(BUILDER_DLL) {
                Resolution::Found { address: 0x1234, provenance: Provenance::Title }
            } else {
                Resolution::Missing
            }
        }
    }

    /// Without the switch the title's imports bind as before, whatever their
    /// name; the names we serve are the seven the title imports.
    #[test]
    fn without_the_switch_the_titles_own_binds() {
        let name = |n: &str| ImportSymbol::Name { hint: 0, name: n.into() };
        let interposed = Interpose { inner: &Fixed };
        // (The test process has no VICTORY_RT_NATIVE.)
        assert!(!on());
        assert!(!stats_on());
        // (Nor a device that noted the hardware's tier: nothing is stamped.)
        assert!(!stamps_on());
        assert!(!victory_gpu::structure_sizes_early());
        for n in NAMES {
            assert_eq!(
                interposed.resolve("XBOXBVHBUILDER.DLL", &name(n)),
                Resolution::Found { address: 0x1234, provenance: Provenance::Title }
            );
        }
        assert_eq!(interposed.resolve("other.dll", &name(NAMES[BUILD])), Resolution::Missing);
        assert_eq!(interpose("?CpuValidateResultX@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@PEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z", 1), None);
        assert_eq!(interpose(NAMES[COPY], 0), None);
        assert!(interpose(NAMES[COPY], 0x5678).is_some());
        assert_eq!(original(COPY), Some(0x5678 as *const ()));
        ORIGINALS[COPY].store(0, Relaxed);
    }

    /// A description of unknown length is read to the end of its page and no
    /// further, and shown as dwords with their offsets.
    #[test]
    fn a_description_is_read_to_the_end_of_its_page() {
        let page = vec![0u8; 8192];
        let start = page.as_ptr() as usize;
        // The last 8 bytes of a 4 KiB page inside the allocation.
        let edge = ((start + 4095) & !4095) + 4096 - 8;
        assert!(edge + 8 <= start + page.len());
        assert_eq!(peek(edge as *const u8, PEEK).len(), 8);
        assert_eq!(peek(std::ptr::null(), PEEK).len(), 0);
        assert_eq!(dwords(&[1, 0, 0, 0, 0xff, 0xff, 0, 0x80]), "\n    +0x000: 00000001 8000ffff");
    }

    /// A triangle description the way Direct3D lays it out, made here.
    fn triangles_of(index_format: u32, index_count: u32, vertex_count: u32) -> GeometryDesc {
        GeometryDesc {
            kind: 0,
            flags: 1,
            transform: 0,
            index_format,
            vertex_format: 6,
            index_count,
            vertex_count,
            indices: 0x1_0000_0000,
            vertices: 0x2_0000_0000,
            vertex_stride: 12,
        }
    }

    /// An update over itself keeps the extent it has (at most the fresh
    /// build's size); anything else is the builder's size.
    #[test]
    fn an_update_in_place_keeps_its_extent() {
        let up = PERFORM_UPDATE | 0x2;
        let d = 0xd_6c29_0000u64;
        assert_eq!(kept_extent(BOTTOM_LEVEL, up, d, d, 9216, Some(3584)), 3584);
        assert_eq!(kept_extent(BOTTOM_LEVEL, up, d, d, 9216, Some(12288)), 9216);
        assert_eq!(kept_extent(BOTTOM_LEVEL, up, d, d, 9216, None), 9216);
        assert_eq!(kept_extent(BOTTOM_LEVEL, 0x2, d, d, 9216, Some(3584)), 9216);
        assert_eq!(kept_extent(BOTTOM_LEVEL, up, d, d + 64, 9216, Some(3584)), 9216);
        assert_eq!(kept_extent(TOP_LEVEL, up, d, d, 9216, Some(3584)), 9216);
        assert_eq!(kept_extent(BOTTOM_LEVEL, up, d, d, 0, Some(3584)), 0);
    }

    /// The descriptions are read as Direct3D's 56 bytes, in either layout,
    /// bounded; what does not read as Direct3D's counts nothing.
    #[test]
    fn a_geometry_description_is_read_as_direct3ds() {
        let descs = [triangles_of(57, 36, 20), triangles_of(0, 0, 9)];
        assert_eq!(triangle_count(&descs[0]), 12);
        assert_eq!(triangle_count(&descs[1]), 3);
        assert_eq!(format_key(&descs[0]), 6 << 8 | 57);
        let array = Inputs { kind: BOTTOM_LEVEL, flags: 0, count: 2, layout: LAYOUT_ARRAY, descs: descs.as_ptr() as u64 };
        assert_eq!(geometry(&array, 0).map(|d| triangle_count(&d)), Some(12));
        assert_eq!(geometry(&array, 1).map(|d| triangle_count(&d)), Some(3));
        assert!(geometry(&array, 2).is_none());
        // The same through an array of pointers.
        let pointers = [&raw const descs[0] as u64, &raw const descs[1] as u64];
        let by_pointer = Inputs { layout: LAYOUT_POINTERS, descs: pointers.as_ptr() as u64, ..array };
        assert_eq!(geometry(&by_pointer, 1).map(|d| triangle_count(&d)), Some(3));
        assert!(geometry(&by_pointer, 2).is_none());
        // Another layout, a top level and a null address read nothing.
        assert!(geometry(&Inputs { layout: 2, ..array }, 0).is_none());
        assert!(geometry(&Inputs { kind: TOP_LEVEL, ..array }, 0).is_none());
        assert!(geometry(&Inputs { descs: 0, ..array }, 0).is_none());
        // A stride of 0 or a format Direct3D has no number for: not plausible.
        for bad in [GeometryDesc { vertex_stride: 0, ..descs[0] }, GeometryDesc { vertex_format: 99, ..descs[0] }] {
            assert!(!plausible(&bad));
            assert_eq!(triangle_count(&bad), 0);
            assert_eq!(format_key(&bad), UNREAD_KEY);
        }
        // An index count that is no whole number of triangles is not either.
        assert!(!plausible(&triangles_of(57, 35, 20)));
        // 16-bit indices named typeless (53), as the title's builds name
        // theirs, with either of the vertex layouts seen beside them; an
        // index format between the known ones is still not read.
        let typeless = triangles_of(53, 36, 20);
        assert!(plausible(&typeless));
        // Run F's v16 stride of 0x8008 reads; a stride of 0 does not.
        assert!(plausible(&GeometryDesc { vertex_format: 16, vertex_stride: 0x8008, ..typeless }));
        assert_eq!((triangle_count(&typeless), format_key(&typeless)), (12, 6 << 8 | 53));
        let packed = GeometryDesc { vertex_format: 16, vertex_stride: 8, ..typeless };
        assert_eq!((triangle_count(&packed), format_key(&packed)), (12, 16 << 8 | 53));
        assert_eq!(format_key(&triangles_of(54, 36, 20)), UNREAD_KEY);
        // Boxes: the count is where the transform is.
        let boxes = GeometryDesc { kind: 1, transform: 5, index_format: 0x1000, ..descs[0] };
        assert!(plausible(&boxes));
        assert_eq!((box_count(&boxes), triangle_count(&boxes), format_key(&boxes)), (5, 0, 1 << 24));
    }

    /// Check mode's line names the program as the trace line does and says
    /// every count, the bound's and the misses' as parts of the hits.
    #[test]
    fn a_programs_check_counts_are_said_whole() {
        let c = victory_gpu::RtCheck {
            key: 0x7123_4567_89ab_cdef,
            traced: 1000,
            missed: 40,
            vetoed: 2,
            unassisted: 7,
            candidates: 50_000,
            before_bound: 0,
            on_miss: 5,
            slot_changes: 0,
            guided: 800,
            instance_bad: 0,
            leaf_refused: 12,
            entered: 790,
            leaf_given: 778,
            revisit_done: 700,
            declined_instance: 10,
            declined_triangle: 90,
            late_commit: 0,
            late_candidate: 3,
            leaf_tested: 788,
            t_off: 1,
            uv_off: 2,
            facing_off: 0,
            visits: 3300,
            long: 0,
            // (the native counts: said by the line once it carries them)
            ..Default::default()
        };
        let said = check_said(&c);
        assert_eq!(
            said,
            "ray tracing hardware check #123456789abcdef: traced 1000 (missed 40, vetoed 2), walks with no slot 7; \
             the title's hits 50000, before the bound 0 (0.0e0 of them), on a miss 5 (1.0e-4 of them); slot changes in a walk 0; \
             guided 800 (instance bad 0, no leaf 12), entered 790 (leaf given 778), done 700, declined 10 instance and 90 triangle \
             (0.125 of the guided); after done nearer commits 0, hits 3; the card's triangle tested 788 (t off 1, uv off 2, \
             facing off 0); visits 3300 (4.1 a walk), long 0"
        );
        // (no walk guided: the parts are of none, not a division by 0)
        assert!(check_said(&victory_gpu::RtCheck::default()).ends_with(
            "(0.000 of the guided); after done nearer commits 0, hits 0; \
             the card's triangle tested 0 (t off 0, uv off 0, facing off 0); visits 0 (0.0 a walk), long 0"
        ));
        assert!(check_said(&victory_gpu::RtCheck::default()).starts_with("ray tracing hardware check #other: traced 0"));
        assert_eq!(program_name(0), "#other");
    }

    /// The native line says every count, the parts a walk over the walks
    /// driven and the lost part over the leaves handed, with no division by 0.
    #[test]
    fn a_programs_native_counts_are_said_whole() {
        let c = victory_gpu::RtCheck {
            key: 0x7123_4567_89ab_cdef,
            native: 100,
            not_whole: 4,
            unassisted: 3,
            entered: 150,
            declined_instance: 50,
            leaf_given: 200,
            commits: 90,
            rounds: 250,
            nat_own: 6,
            native_lost: 2,
            lost_on_miss: 1,
            mask_wrong: 0,
            own_stray: 1,
            own_later: 2,
            own_procedural: 0,
            own_unmapped: 1,
            own_named_low: 3,
            own_named_other: 5,
            own_named_none: 0,
            place_moved: 7,
            own_root: 0,
            own_no_table: 0,
            own_entry_out: 0,
            own_no_entry: 1,
            own_not_element: 1,
            own_other_leaf: 0,
            ..Default::default()
        };
        assert_eq!(
            native_said(&c),
            "ray tracing native check #123456789abcdef: native 100 (not whole 4, no slot 3); instances entered 150, declined 50; \
             leaves handed 200 (2.0 a walk), commits 90; rounds 250 (5.5 a walk); left to the title's own walk 6; \
             lost at most 2 (1 on a miss; 2.1e-2 of the walks that ended); mask wrong 0; \
             own walk by cause: stray 1, later 2, procedural 0, no copy 1, names itself in 16 bits 3, names another 5, \
             names none 0, not at root 0, no table 0, outside table 0, no entry 1, not an element 1, other leaf 0; \
             places moved 7"
        );
        let none = native_said(&victory_gpu::RtCheck::default());
        assert!(none.starts_with("ray tracing native check #other: native 0 (not whole 0, no slot 0)"), "{none}");
        assert!(none.contains("rounds 0 (1.0 a walk)") && none.ends_with("other leaf 0; places moved 0"), "{none}");
        assert!(!none.contains("NaN") && !none.contains("inf"), "{none}");
        // The seal's clause is appended with its separator, or not at all.
        assert_eq!(seal_part(String::new()), "");
        assert_eq!(seal_part("seal a frame: sealed 1.0".to_string()), "; seal a frame: sealed 1.0");
    }

    /// The trace line labels a program's direct dispatches by their threads:
    /// one size, a range with its mean, or indirect.
    #[test]
    fn a_programs_dispatches_are_said_by_their_threads() {
        let key = |direct, threads, least, most| victory_gpu::CallStampKey { key: 7, ms: 1.0, read: 2, direct, threads, least, most };
        assert_eq!(threads_said(&key(0, 0, 0, 0), 10.0), "indirect");
        assert_eq!(threads_said(&key(10, 36_864_000, 3_686_400, 3_686_400), 10.0), "1.0 direct of 3686400 threads");
        assert_eq!(threads_said(&key(4, 10_000, 1000, 5000), 2.0), "2.0 direct of 1000 to 5000 threads (2500 mean)");
        // (No frames: no division by zero.)
        assert!(!threads_said(&key(1, 64, 64, 64), 0.0).contains("NaN"));
    }

    /// Our time is split by hook, the hooks that took none left out.
    #[test]
    fn our_time_is_said_by_hook() {
        let mut nanos = [0u64; OURS.len()];
        assert_eq!(ours_said(&nanos, 10.0), "none");
        nanos[OURS_BUILD_SIZES] = 25_000_000;
        nanos[OURS_COPY_HW] = 1_000_000;
        nanos[OURS_REHYDRATE_HW] = 6_000;
        assert_eq!(ours_said(&nanos, 10.0), "build extents 2.500, copy hardware 0.100, rehydrate hardware 0.001");
        nanos = [1_000_000; OURS.len()];
        let all = ours_said(&nanos, 0.0);
        assert_eq!(all.matches(" 1.000").count(), OURS.len(), "{all}");
        assert_eq!([OURS_BUILD_HW, OURS_COPY_LENGTHS, OURS_REHYDRATE_STATICS].map(|i| OURS[i]), ["build hardware", "copy lengths", "rehydrate statics"]);
    }

    /// The trace line says per program whether its walks were all guided
    /// by the card, some guided and some bound, all bound, or emulated, and
    /// names it the same whichever bits its key carries.
    #[test]
    fn a_programs_walks_are_said_guided_bound_or_emulated() {
        let (assisted, whole, mixed) = (victory_gpu::CALL_STAMP_ASSISTED, victory_gpu::CALL_STAMP_WHOLE, victory_gpu::CALL_STAMP_MIXED);
        assert_eq!(whole, 1 << 62, "the bit below the assisted one");
        assert_eq!(mixed, 1 << 61, "the bit below that");
        let key = 0x0123_4567_89ab_cdef;
        assert_eq!(stamp_how(key, false), "emulated");
        assert_eq!(stamp_how(key | assisted, false), "hardware (bound)");
        assert_eq!(stamp_how(key | assisted | whole, false), "hardware (guided)");
        assert_eq!(stamp_how(key | assisted | mixed, false), "hardware (guided and bound)");
        // (guided bits without assisted are never stamped: not believed)
        assert_eq!(stamp_how(key | whole, false), "emulated");
        assert_eq!(stamp_how(key | mixed, false), "emulated");
        assert_eq!(stamp_how(0, false), "emulated");
        // The native modes name the same walks natively; bound and emulated stay as they are.
        assert_eq!(stamp_how(key | assisted | whole, true), "hardware (native)");
        assert_eq!(stamp_how(key | assisted | mixed, true), "hardware (native and bound)");
        assert_eq!(stamp_how(key | assisted, true), "hardware (bound)");
        assert_eq!(stamp_how(key | whole, true), "emulated");
        assert_eq!(stamp_how(0, true), "emulated");
        // The name is the program's alone, bits 61 and 62 set or not.
        for bits in [0, assisted, whole, mixed, assisted | whole, assisted | mixed] {
            assert_eq!(program_name(key | bits), "#123456789abcdef", "{bits:#x}");
        }
    }

    /// The card's kinds are named in the GPU side's order: tracing where it
    /// stamps it, our own builds after it.
    #[test]
    fn the_card_kinds_are_named_in_order() {
        assert_eq!(STAMP_NAMES[victory_gpu::CALL_STAMP_TRACE], "trace");
        assert_eq!(STAMP_NAMES[victory_gpu::CALL_STAMP_HW_BOTTOM], "hw bottom");
        assert_eq!(STAMP_NAMES[victory_gpu::CALL_STAMP_HW_TOP], "hw top");
        assert_eq!(STAMP_NAMES[STAMP_REHYDRATE], "rehydrate");
    }

    /// A triangle geometry reads its indices by their format and its
    /// vertices up to the last byte of the last one; anything else reads
    /// nothing.
    #[test]
    fn a_geometrys_ranges_are_what_it_reads() {
        // (Nothing to read: no geometry here names a cluster stream that is.)
        let none = |_: u64, _: &mut [u8]| false;
        let plain = triangles_of(57, 36, 20);
        assert_eq!(ranges_read(&plain, none), Some([Some((0x1_0000_0000, 72)), Some((0x2_0000_0000, 19 * 12 + 12))]));
        let wide = triangles_of(42, 36, 20);
        assert_eq!(ranges_read(&wide, none).map(|r| r[0]), Some(Some((0x1_0000_0000, 144))));
        // Quantized positions from their 32-byte header on, at the stride's
        // low 15 bits.
        let packed = GeometryDesc { vertex_format: 16, vertex_stride: 0x8008, ..triangles_of(0, 0, 9) };
        assert_eq!(ranges_read(&packed, none), Some([None, Some((0x2_0000_0000 - 32, 32 + 8 * 8 + 8))]));
        // A stride wider than the position: the last vertex ends at its position.
        let strided = GeometryDesc { vertex_stride: 32, ..triangles_of(57, 3, 3) };
        assert_eq!(ranges_read(&strided, none).map(|r| r[1]), Some(Some((0x2_0000_0000, 2 * 32 + 12))));
        // A cluster stream as long as its header says: one group whose
        // first entry is 0, 12 triangles, 20 entries.
        let mut stream = [0u8; 12 + 16];
        for (n, w) in [0x8000_0001u32, 12, 20].into_iter().enumerate() {
            stream[4 * n..4 * n + 4].copy_from_slice(&w.to_le_bytes());
        }
        let read = |at: u64, into: &mut [u8]| {
            let off = at.wrapping_sub(0x1_0000_0000) as usize;
            stream.get(off..off + into.len()).map(|b| into.copy_from_slice(b)).is_some()
        };
        let clusters = triangles_of(53, 36, 20);
        assert_eq!(ranges_read(&clusters, read).map(|r| r[0]), Some(Some((0x1_0000_0000, 12 + 16 + 4 * 12 + 2 * 20))));
        assert_eq!(ranges_read(&clusters, none).map(|r| r[0]), Some(None));
        // Boxes and what does not read as Direct3D's read nothing.
        let boxes = GeometryDesc { kind: 1, transform: 5, index_format: 0x1000, ..plain };
        assert_eq!(ranges_read(&boxes, none), None);
        assert_eq!(ranges_read(&GeometryDesc { vertex_stride: 0, ..plain }, none), None);
    }

    /// Unpackings are counted by what their descriptions read as: a bottom
    /// level's geometries as Direct3D's or not, a top level not at all.
    #[test]
    fn unpacked_structures_are_counted_by_their_geometry() {
        let descs = [triangles_of(57, 36, 20), GeometryDesc { vertex_format: 99, ..triangles_of(57, 36, 20) }];
        let inputs = Inputs { kind: BOTTOM_LEVEL, flags: 0, count: 2, layout: LAYOUT_ARRAY, descs: descs.as_ptr() as u64 };
        let unpacked = [
            BuildDesc { dest: 0x10_0000, inputs, source: 0x20_0000, scratch: 0 },
            BuildDesc { dest: 0x30_0000, inputs: Inputs { kind: TOP_LEVEL, ..inputs }, source: 0, scratch: 0 },
        ];
        let counts = || [&MADE.statics, &MADE.static_bottom, &MADE.static_geometries[0], &MADE.static_geometries[1]].map(|a| a.load(Relaxed));
        let ranges = || MADE.static_ranges.iter().map(|a| a.load(Relaxed)).sum::<u64>();
        let (before, ranges_before) = (counts(), ranges());
        statics(unpacked.as_ptr(), 2);
        // A null array counts nothing.
        statics(std::ptr::null(), 2);
        let after = counts();
        assert_eq!([0, 1, 2, 3].map(|i| after[i] - before[i]), [2, 1, 1, 1]);
        // The one plausible geometry has two ranges (indices and vertices).
        assert_eq!(ranges() - ranges_before, 2);
    }

    /// A bottom level is handed on for ours whole or not at all: every
    /// description read, a layout and count that read, or why not.
    #[test]
    fn a_bottom_level_is_read_whole_for_the_hardware() {
        let descs = [triangles_of(53, 36, 20), triangles_of(57, 3, 3)];
        let inputs = Inputs { kind: BOTTOM_LEVEL, flags: 0x01, count: 2, layout: LAYOUT_ARRAY, descs: descs.as_ptr() as u64 };
        assert_eq!(geometries_whole(&inputs, &read_geometries(&inputs)), Ok(descs.to_vec()));
        // One that cannot be read: the bottom level is not built.
        assert_eq!(geometries_whole(&inputs, &[Some(descs[0]), None]), Err(RtRefused::Unread));
        // No geometry, more than are read, or a layout that is neither of Direct3D's.
        for bad in [Inputs { count: 0, ..inputs }, Inputs { count: GEOMETRIES_MOST + 1, ..inputs }, Inputs { layout: 2, ..inputs }] {
            assert_eq!(geometries_whole(&bad, &read_geometries(&bad)), Err(RtRefused::Layout));
        }
        // (What was read has to be all of it.)
        assert_eq!(geometries_whole(&inputs, &[Some(descs[0])]), Err(RtRefused::Layout));
    }

    /// A top level is handed over with its records' address and count, as
    /// the description says, when they are an array; as pointers to records
    /// they are not read, and ours is the veto alone.
    #[test]
    fn a_top_level_is_handed_over_with_its_records() {
        let inputs = Inputs { kind: TOP_LEVEL, flags: 0x04, count: 1234, layout: LAYOUT_ARRAY, descs: 0x2_4000_0040 };
        let build = BuildDesc { dest: 0xd_5d19_b300, inputs, source: 0, scratch: 0x9_0000_0000 };
        let top = top_build(&build, 0x5_0000);
        assert_eq!(top, TopBuild { dest: 0xd_5d19_b300, title_len: 0x5_0000, flags: 0x04, instances: Ok((0x2_4000_0040, 1234)) });
        // An update hands the same over (ours is built anew every time).
        let update = BuildDesc { inputs: Inputs { flags: 0x24, ..inputs }, source: 0xd_5d19_b300, ..build };
        assert_eq!(top_build(&update, 0x5_0000).instances, Ok((0x2_4000_0040, 1234)));
        // Pointers to records, or a layout that is neither of Direct3D's.
        for layout in [LAYOUT_POINTERS, 2] {
            let other = BuildDesc { inputs: Inputs { layout, ..inputs }, ..build };
            assert_eq!(top_build(&other, 0x5_0000).instances, Err(RtRefused::Layout));
        }
    }

    /// The title's size calculation, as the tests stand it in: a fixed size
    /// for whatever it is asked.
    extern "system" fn sizes_in_test(_: *mut c_void, _: *const Inputs, _: *const c_void, info: *mut PrebuildInfo) {
        if !info.is_null() {
            // SAFETY: the caller's sizes, on its stack.
            unsafe { info.write(PrebuildInfo { result: 0x1_0000, scratch: 0x2000, update_scratch: 0x800 }) };
        }
    }

    /// With the hardware's structures off (the test process has no device),
    /// a batch of plausible bottom levels is counted as before and nothing
    /// is handed on for ours, nor are unpacked statics sized for them.
    #[test]
    fn the_switch_off_path_calls_no_hardware_hook() {
        assert!(!victory_gpu::rt_on());
        let descs = [triangles_of(53, 36, 20)];
        let inputs = Inputs { kind: BOTTOM_LEVEL, flags: 0x01, count: 1, layout: LAYOUT_ARRAY, descs: descs.as_ptr() as u64 };
        let build = BuildDesc { dest: 0x7_0000_0000, inputs, source: 0, scratch: 0 };
        let batch = [BatchedDesc { build, postbuild_count: 0, unused: 0, postbuild: 0, rest: [0; 2] }];
        ORIGINALS[PREBUILD].store(sizes_in_test as *const () as usize, Relaxed);
        let seen = extents(std::ptr::null_mut(), batch.as_ptr(), 1);
        let statics = hw_statics(std::ptr::null_mut(), &raw const build, 1);
        ORIGINALS[PREBUILD].store(0, Relaxed);
        assert_eq!((seen.bottom, seen.top, seen.updates), (1, 0, 0));
        assert!(seen.hw.is_empty() && seen.tops.is_empty());
        assert!(statics.is_empty());
    }

    /// A slot named by a build stays through an update of the same structure
    /// in place; a fresh build, or an update into another address, that
    /// names none lets the address's slot go.
    #[test]
    fn an_update_in_place_keeps_its_structures_slot() {
        let inputs = Inputs { kind: BOTTOM_LEVEL, flags: 0x0b, count: 1, layout: LAYOUT_ARRAY, descs: 0 };
        let built = BuildDesc { dest: 0x1000, inputs, source: 0, scratch: 0x9000 };
        let mut slots = std::collections::BTreeMap::new();
        note_slot(&mut slots, &built, Some(0x7000));
        assert_eq!(slots.get(&0x1000), Some(&0x7000));
        // The title's in-place update (0x2b: allow update and compaction, fast
        // build, perform update), naming no slot: the slot is kept.
        let update = BuildDesc { inputs: Inputs { flags: 0x2b, ..inputs }, source: 0x1000, ..built };
        note_slot(&mut slots, &update, None);
        assert_eq!(slots.get(&0x1000), Some(&0x7000));
        // An update from another structure into this address: let go.
        note_slot(&mut slots, &BuildDesc { source: 0x2000, ..update }, None);
        assert_eq!(slots.get(&0x1000), None);
        // A fresh build at the address, naming none: let go too.
        note_slot(&mut slots, &built, Some(0x7000));
        note_slot(&mut slots, &built, None);
        assert_eq!(slots.get(&0x1000), None);
    }

    /// A batch is filed by what its builds are.
    #[test]
    fn a_batch_is_stamped_by_what_it_builds() {
        let seen = |bottom, top, updates| Seen { bottom, top, updates, early: None, hw: Vec::new(), tops: Vec::new() };
        assert_eq!(seen(3, 0, 0).stamp(), STAMP_BOTTOM);
        assert_eq!(seen(0, 2, 0).stamp(), STAMP_TOP);
        assert_eq!(seen(2, 1, 3).stamp(), STAMP_UPDATE);
        assert_eq!(seen(2, 1, 1).stamp(), STAMP_MIXED);
        assert_eq!(seen(2, 1, 0).stamp(), STAMP_MIXED);
        assert_eq!(seen(0, 0, 0).stamp(), STAMP_MIXED);
    }

    /// The first geometry of each kind says so once; past the most kinds the
    /// rest are counted together; taking the counts keeps the kinds.
    #[test]
    fn description_kinds_are_counted_and_each_first_one_said_once() {
        let mut formats = Formats::new();
        assert!(formats.add(6 << 8 | 57, 10));
        assert!(!formats.add(6 << 8 | 57, 10));
        assert!(formats.add(1 << 24, 4));
        assert!(formats.add(UNREAD_KEY, 2));
        assert_eq!(formats.take(2.0), "v6/i57 x10.0, boxes x2.0, unread x1.0");
        // Zeroed, the keys kept: nothing is said as new again.
        assert_eq!(formats.take(2.0), "none");
        assert!(!formats.add(6 << 8 | 57, 1));
        for k in 0..FORMATS_MOST as u32 - 3 {
            formats.add(100 + k, 1);
        }
        assert_eq!(formats.seen.len(), FORMATS_MOST);
        assert!(!formats.add(999, 7));
        assert_eq!(formats.other, 7);
        assert!(formats.take(1.0).ends_with("other x7.0"));
        assert_eq!(formats.other, 0);
    }
}
