//! The title's walks lowered to ask the card's ray tracing cores where they begin
//! (`intersect.rs`, the hardware walks): the two shapes the recogniser finds
//! ([`super::walks`]), written as instruction dwords in small (`walks_tests.rs`), lowered with
//! the host's walks on, off and in check mode, and validated by `dxil.dll` when it is there.
//!
//! What is pinned here: a recognised walk traces inline (the module declares raytracing tier
//! 1.1) and binds the slot table and the slots' views; with the walks off, or a walk not
//! recognised, the program is the one the lowering made before the walks could ask, byte for
//! byte; and each lowering says where its walks run. A walk lowered on or check guided ends
//! where the card's trace missed (`guide.rs`): its program declares the guide, and on the
//! card a lane beside the card's structure gets no child from its root.

use super::walks_tests::{Asm, LANE, Lane, WAVE, lane_walk, wave_walk};
use super::{
    HostShader, RAY_QUERY_BOUND, RAY_QUERY_CHECK, RAY_QUERY_CHECK_GUIDED, RAY_QUERY_OFF, RAY_QUERY_ON, RayTracing, SLOT_RT_COUNTS, SLOT_RT_TABLE, USER_RT_COUNTS, lower,
    validator, walks,
};
use crate::native::RootType;
use crate::dxbc::{Container, FourCC};
use crate::native::{ComputeIo, HwStage, NativeProgram, StageIo};
use crate::{io, ir, resource, structure};

/// Threads of the test programs' group: one wave of 32.
pub(super) const THREADS: u32 = 32;
/// `SFI0`'s raytracing tier 1.1 bit: the module traces inline.
const TIER_1_1: u64 = 0x10_0000;

/// A compute program of `code` with no resources and 512 bytes of LDS (the walks' stacks).
pub(super) fn native(code: Vec<u8>) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 40,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15,
            threads: [THREADS, 1, 1],
        }),
        code,
    }
}

/// `native` lowered with the host's walks in `mode`; `plain`: without the walks asking
/// (the lowering as it was before them), whatever the mode.
pub(super) fn lowered(native: &NativeProgram, mode: u32, plain: bool) -> lower::Lowered {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let parts = lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    };
    lower::TEST_RAY_QUERY.set(Some(mode));
    let l = if plain { lower::lower_walks(&parts, false, None) } else { lower::lower(&parts) };
    lower::TEST_RAY_QUERY.set(None);
    l.expect("the walk program lowers")
}

/// The validator, where `dxil.dll` is.
fn validator() -> Option<validator::Validator> {
    validator::Validator::load(validator::Validator::default_path().as_deref()).ok()
}

/// Validates `dxil` when the validator is there.
pub(super) fn validate(dxil: &[u8], what: &str) {
    match validator() {
        Some(mut v) => v.validate(&mut dxil.to_vec()).unwrap_or_else(|e| panic!("{what}: {e:?}")),
        None => eprintln!("no dxil.dll; {what} is not validated"),
    }
}

/// The shader feature bits of a container (`SFI0`).
fn features(dxil: &[u8]) -> u64 {
    let c = Container::parse(dxil).expect("a container");
    let part = c.part(FourCC::SFI0).expect("SFI0");
    u64::from_le_bytes(part.data[..8].try_into().expect("8 bytes"))
}

/// The host's view of a lowering: whether it binds the slots' views (`USER_RT_VIEWS`).
fn binds_views(l: &lower::Lowered) -> bool {
    HostShader {
        stage: HwStage::Cs,
        dxil: Vec::new(),
        user_data: l.user_data.clone(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        code_table: Vec::new(),
        ray_tracing: l.ray_tracing,
    }
    .rt_views()
}

/// Asks the hardware: traces inline, reads the slot table and the slots' views.
pub(super) fn asks(l: &lower::Lowered, what: &str) {
    assert_ne!(features(&l.dxil) & TIER_1_1, 0, "{what}: SFI0 says raytracing tier 1.1");
    assert!(l.root_srvs.contains(&SLOT_RT_TABLE), "{what}: the slot table t251, {:?}", l.root_srvs);
    assert!(binds_views(l), "{what}: the host word of the slots' views");
}

/// Asks nothing of the hardware.
fn asks_nothing(l: &lower::Lowered, what: &str) {
    assert_eq!(features(&l.dxil) & TIER_1_1, 0, "{what}: no inline ray tracing");
    assert!(!l.root_srvs.contains(&SLOT_RT_TABLE), "{what}: no slot table");
    assert!(!binds_views(l), "{what}: no slots' views");
}

pub(super) fn lane_program(l: Lane) -> NativeProgram {
    let mut a = Asm::default();
    lane_walk(&mut a, l, "head");
    native(a.code())
}

pub(super) fn wave_program() -> NativeProgram {
    let mut a = Asm::default();
    wave_walk(&mut a, WAVE);
    native(a.code())
}

#[test]
fn a_lane_walk_asks_the_hardware_and_validates() {
    let program = lane_program(LANE);
    let l = lowered(&program, RAY_QUERY_ON, false);
    // (on, a lane walk is guided to the title's leaf: whole)
    assert_eq!(l.ray_tracing, RayTracing::Hardware { walks: 1, whole: 1 });
    asks(&l, "a lane walk");
    validate(&l.dxil, "a lane walk asking the hardware");
    assert_eq!(l.ray_tracing.to_string(), "hardware (guided), 1 walk");
}

#[test]
fn a_wave_walk_asks_the_hardware_and_validates() {
    let program = wave_program();
    let l = lowered(&program, RAY_QUERY_ON, false);
    assert_eq!(l.ray_tracing, RayTracing::Hardware { walks: 1, whole: 0 });
    asks(&l, "a wave walk");
    validate(&l.dxil, "a wave walk asking the hardware");
}

#[test]
fn check_mode_traces_too() {
    for (what, program) in [("lane", lane_program(LANE)), ("wave", wave_program())] {
        let l = lowered(&program, RAY_QUERY_CHECK, false);
        assert_eq!(l.ray_tracing, RayTracing::Hardware { walks: 1, whole: 0 }, "{what}");
        asks(&l, what);
        validate(&l.dxil, what);
        // (it never begins past the origin: not the program the bound makes)
        assert_ne!(l.dxil, lowered(&program, RAY_QUERY_ON, false).dxil, "{what}");
    }
}

/// Whether a lowering reads the host word of where its check counts begin (`USER_RT_COUNTS`).
fn counts_at(l: &lower::Lowered) -> bool {
    l.user_data.iter().any(|u| u.root == RootType::Other(USER_RT_COUNTS))
}

/// Check mode counts into u251, once a wave: the counts buffer and the word of where the
/// program's counts begin are bound, the adds are wave operations and atomics, and it
/// validates; with the walks on and not checking none of that is there.
#[test]
fn check_mode_counts_and_on_counts_nothing() {
    // Atomic adds a site makes: a world test (the walk without a slot, 1 count), its trace
    // (4), and the title's triangle hits (3), each count a low dword's add and its carry.
    let (world, trace, hits) = (2, 8, 6);
    for (what, program, adds) in [
        // one site: the world test, its trace and its triangles
        ("lane", lane_program(LANE), world + trace + hits),
        // the top-level site as the lane's; the bottom-level one has only triangles
        ("wave", wave_program(), world + trace + hits + hits),
    ] {
        let check = lowered(&program, RAY_QUERY_CHECK, false);
        assert_eq!(check.ray_tracing, RayTracing::Hardware { walks: 1, whole: 0 }, "{what}");
        assert!(check.root_uavs.contains(&SLOT_RT_COUNTS), "{what}: the counts u251, {:?}", check.root_uavs);
        assert!(counts_at(&check), "{what}: the host word of where the counts begin");
        assert!(check.wave_ops, "{what}: the counts are added up over the wave");
        assert_eq!(check.atomics, adds, "{what}: one add a count and its carry, at every place counted");
        validate(&check.dxil, what);
        let on = lowered(&program, RAY_QUERY_ON, false);
        assert!(!on.root_uavs.contains(&SLOT_RT_COUNTS), "{what}: no counts when on");
        assert!(!counts_at(&on), "{what}: no word of the counts when on");
        assert_eq!(on.atomics, 0, "{what}: no atomics when on");
    }
}

#[test]
fn with_the_walks_off_the_program_is_the_one_before_them() {
    for (what, program) in [("lane", lane_program(LANE)), ("wave", wave_program())] {
        let off = lowered(&program, RAY_QUERY_OFF, false);
        assert_eq!(off.ray_tracing, RayTracing::Emulated(RayTracing::OFF), "{what}");
        asks_nothing(&off, what);
        validate(&off.dxil, what);
        // The same bytes as a lowering that never runs the walks pass, with the host's walks
        // on or off: nothing of them is left in the program when they do not ask.
        for mode in [RAY_QUERY_OFF, RAY_QUERY_ON] {
            assert_eq!(off.dxil, lowered(&program, mode, true).dxil, "{what}, mode {mode}");
        }
        assert_ne!(off.dxil, lowered(&program, RAY_QUERY_ON, false).dxil, "{what}: the walks ask when on");
    }
}

#[test]
fn a_walk_not_recognised_stays_emulated_byte_for_byte() {
    let program = lane_program(Lane { pop: false, ..LANE });
    let on = lowered(&program, RAY_QUERY_ON, false);
    assert_eq!(on.ray_tracing, RayTracing::Emulated(walks::NEITHER));
    asks_nothing(&on, "a walk of neither shape");
    assert_eq!(on.dxil, lowered(&program, RAY_QUERY_OFF, false).dxil);
    assert_eq!(on.ray_tracing.to_string(), format!("emulated: {}", walks::NEITHER));
}

#[test]
fn a_program_without_node_tests_has_no_walks() {
    // s_mov_b32 s0, 0
    let mut a = Asm::default();
    a.put(&[0xBE80_0380]);
    let program = native(a.code());
    for mode in [RAY_QUERY_OFF, RAY_QUERY_ON, RAY_QUERY_CHECK] {
        let l = lowered(&program, mode, false);
        assert_eq!(l.ray_tracing, RayTracing::NoWalks, "mode {mode}");
        asks_nothing(&l, "no node test");
    }
    assert_eq!(RayTracing::NoWalks.to_string(), "none");
    assert_eq!(RayTracing::Hardware { walks: 3, whole: 0 }.to_string(), "hardware (bound), 3 walks");
}

#[test]
fn the_reason_a_walk_does_not_lower_comes_back_from_the_cache() {
    let r = RayTracing::Emulated(RayTracing::NOT_LOWERED);
    assert_eq!(RayTracing::from_words(r.words()), Some(r));
    assert_eq!(*RayTracing::WHY.last().unwrap(), RayTracing::NOT_LOWERED, "a new reason goes at the end");
}

/// FNV-1a over 64 bits: a program's bytes, pinned in a test as one number.
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// The bound alone (`VICTORY_RT_HW=bound`) is the program the hardware walks made when they
/// first shipped: the lane and wave test programs lowered in [`RAY_QUERY_BOUND`] are, byte for
/// byte, what [`RAY_QUERY_ON`] made at the merge of the bound (8c1286e), its length and FNV-1a
/// pinned here. So a run in it is the build the owner played, the baseline the walks the card
/// ends or guides are measured against. (A change to the lowering of everything, not of the
/// walks, moves these numbers too: pin them again from a build where the bound is untouched.)
#[test]
fn bound_alone_is_the_walk_first_shipped_byte_for_byte() {
    // (length, FNV-1a) of the ON lowering at 8c1286e, pinned again at the
    // upstream merge of 2026-11-29: upstream's lowering of everything
    // (barriers, exits, folds) moved every program's bytes, not the walk's
    // (was (8664, 0x8dfb_4bc2_27ed_8102) and (12176, 0xb62c_0b96_86dd_7971)).
    const LANE_ON: (usize, u64) = (9008, 0x8ed5_012b_d901_c650);
    const WAVE_ON: (usize, u64) = (12928, 0x4062_f6f5_7993_30a8);
    for (what, program, pinned) in [("lane", lane_program(LANE), LANE_ON), ("wave", wave_program(), WAVE_ON)] {
        let bound = lowered(&program, RAY_QUERY_BOUND, false);
        assert_eq!(bound.ray_tracing, RayTracing::Hardware { walks: 1, whole: 0 }, "{what}");
        assert_eq!(bound.ray_tracing.to_string(), "hardware (bound), 1 walk", "{what}");
        asks(&bound, what);
        // (no counts: the bound alone is not a check mode)
        assert!(!bound.root_uavs.contains(&SLOT_RT_COUNTS), "{what}: no counts");
        assert_eq!((bound.dxil.len(), fnv(&bound.dxil)), pinned, "{what}: the bound's bytes");
        validate(&bound.dxil, what);
    }
}

/// Check guided (`VICTORY_RT_HW=check-guided`) counts as check mode does: the counts buffer,
/// the word of where the program's counts begin, and the walks still asking the hardware.
#[test]
fn check_guided_counts_the_bound() {
    for (what, program) in [("lane", lane_program(LANE)), ("wave", wave_program())] {
        let l = lowered(&program, RAY_QUERY_CHECK_GUIDED, false);
        // (its lane walks guided, as on's are)
        let whole = u32::from(what == "lane");
        assert_eq!(l.ray_tracing, RayTracing::Hardware { walks: 1, whole }, "{what}");
        asks(&l, what);
        assert!(l.root_uavs.contains(&SLOT_RT_COUNTS), "{what}: the counts u251, {:?}", l.root_uavs);
        assert!(counts_at(&l), "{what}: the host word of where the counts begin");
        validate(&l.dxil, what);
    }
}

// ---------------------------------------------------------------------------
// A walk the card said misses ends (`guide.rs`)
// ---------------------------------------------------------------------------

/// Whether the module of `dxil` declares a value named `name`: the name as the module writer
/// spells it in the value symbol table (each byte one 6-bit VBR operand, `bitcode.rs`), looked
/// for bit by bit (a record starts at any bit, and the bitcode part on 4 bytes in the
/// container keeps the bits' order).
pub(super) fn declares(dxil: &[u8], name: &str) -> bool {
    // (the operands' bits, low first, each 6 bits: 5 of value and a continue bit)
    let mut want = Vec::new();
    for byte in name.bytes() {
        let mut v = u64::from(byte);
        loop {
            let chunk = if v >= 32 { (v & 31) | 32 } else { v };
            want.extend((0..6).map(|k| chunk >> k & 1 == 1));
            if v < 32 {
                break;
            }
            v >>= 5;
        }
    }
    let bits: Vec<bool> = dxil.iter().flat_map(|&b| (0..8).map(move |k| b >> k & 1 == 1)).collect();
    bits.windows(want.len()).any(|w| w == want.as_slice())
}

/// The modes whose walks end on the card's miss: on and check guided, not the bound alone
/// (the build first shipped) nor check mode (whose `ON_MISS` counts what the end loses), and
/// nothing past the eight modes (the native ones end their wave walks on it, the lane walks they
/// drive have no use for it).
#[test]
fn on_and_check_guided_end_a_walk_on_the_cards_miss() {
    use super::lower::intersect::ends_on_miss;
    assert!(ends_on_miss(RAY_QUERY_ON));
    assert!(ends_on_miss(RAY_QUERY_CHECK_GUIDED));
    for mode in [RAY_QUERY_OFF, RAY_QUERY_CHECK, RAY_QUERY_BOUND, 8, u32::MAX] {
        assert!(!ends_on_miss(mode), "mode {mode}");
    }
    // (the wave walks of the three native modes keep it, with the mask flag or without)
    for mode in [5, 6, 7, 0x105] {
        assert!(ends_on_miss(mode), "mode {mode}");
    }
}

/// On and check guided declare what the trace told the walk (`walk_guide`) and validate, in
/// both shapes; the bound alone and check mode declare none, check mode's bytes those it
/// made before the walks could end on a miss (pinned, as the bound's are), and on is no
/// longer the bound's program.
#[test]
fn a_walk_that_ends_on_a_miss_declares_its_guide_and_validates() {
    // (length, FNV-1a) of the CHECK lowering at c0f19a1, before the miss end,
    // pinned again at the upstream merge as above (was (9464,
    // 0xb54b_ad5b_4cfc_a4cc) and (13480, 0xa589_044c_6086_2784)).
    const LANE_CHECK: (usize, u64) = (9876, 0x9307_93ae_ee39_6f7b);
    const WAVE_CHECK: (usize, u64) = (14236, 0x3051_1916_df3c_70bf);
    for (what, program, check_pin) in [("lane", lane_program(LANE), LANE_CHECK), ("wave", wave_program(), WAVE_CHECK)] {
        for mode in [RAY_QUERY_ON, RAY_QUERY_CHECK_GUIDED] {
            let l = lowered(&program, mode, false);
            asks(&l, what);
            // (the search finds what every walk asking the hardware declares)
            assert!(declares(&l.dxil, "walk_slot"), "{what}, mode {mode}: walk_slot");
            assert!(declares(&l.dxil, "walk_guide"), "{what}, mode {mode}: walk_guide");
            validate(&l.dxil, what);
        }
        for mode in [RAY_QUERY_BOUND, RAY_QUERY_CHECK] {
            let l = lowered(&program, mode, false);
            assert!(declares(&l.dxil, "walk_slot"), "{what}, mode {mode}: walk_slot");
            assert!(!declares(&l.dxil, "walk_guide"), "{what}, mode {mode}: no guide");
        }
        let check = lowered(&program, RAY_QUERY_CHECK, false);
        assert_eq!((check.dxil.len(), fnv(&check.dxil)), check_pin, "{what}: check mode's bytes");
        let on = lowered(&program, RAY_QUERY_ON, false);
        assert_ne!(on.dxil, lowered(&program, RAY_QUERY_BOUND, false).dxil, "{what}: on ends on a miss, the bound does not");
        // (a lane walk is guided to its leaf, whole; a wave walk keeps the bound)
        let whole = u32::from(what == "lane");
        assert_eq!(on.ray_tracing, RayTracing::Hardware { walks: 1, whole }, "{what}");
        // With the walks off nothing of the guide is there.
        assert!(!declares(&lowered(&program, RAY_QUERY_OFF, false).dxil, "walk_guide"), "{what}: off");
    }
    // A walk not recognised stays emulated: no guide either.
    let unrecognised = lane_program(Lane { pop: false, ..LANE });
    assert!(!declares(&lowered(&unrecognised, RAY_QUERY_ON, false).dxil, "walk_guide"));
}

/// Where the card test's title memory puts its buffer: past 4 GiB, on 256 bytes.
pub(super) const CARD_BASE: u64 = 0x12_3456_7800;
/// Bytes of a lane's record in the card test's buffer: the node pointer (two dwords), the
/// ray's extent, origin, direction and inverse direction, padded.
pub(super) const CARD_RECORD: u32 = 64;
/// Where the card test's root node starts in its buffer: past the records.
const CARD_NODES: u32 = THREADS * CARD_RECORD;

/// The card test's program: per lane, its record's twelve operand dwords in v1-v12, then a
/// lane walk of one round: the 64-bit node test of title memory into v13-v16, its four
/// dwords stored to the UAV at 16 bytes a lane, a push, the pop, and no node left.
fn card_walk_program() -> NativeProgram {
    use crate::native::{ComputeIo, ResourceType, RootParam, UsedResource};
    let mut a = Asm::default();
    a.put(&[
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0x3428_0086, // v_lshlrev_b32 v20, 6, v0
        0xE038_1000,
        0x8002_0114, // buffer_load_dwordx4 v[1:4], v20, s[8:11], 0 offen
        0xE038_1010,
        0x8002_0514, // buffer_load_dwordx4 v[5:8], v20, s[8:11], 0 offen offset:16
        0xE038_1020,
        0x8002_0914, // buffer_load_dwordx4 v[9:12], v20, s[8:11], 0 offen offset:32
        // The title's descriptor of memory: the whole address space, boxes sorted,
        // barycentrics returned.
        0xBE98_0380, // s_mov_b32 s24, 0
        0xBE99_0B81, // s_brev_b32 s25, 1
        0xBE9A_03C1, // s_mov_b32 s26, -1
        0xBE9B_03FF,
        0x8900_03FF, // s_mov_b32 s27, 0x890003ff
        0x342A_0084, // v_lshlrev_b32 v21, 4, v0 (the lane's answer)
        0x342C_0082, // v_lshlrev_b32 v22, 2, v0 (the lane's stack)
        0xBE82_0380, // s_mov_b32 s2, 0
    ]);
    a.label("head");
    a.put(&[
        // image_bvh64_intersect_ray v[13:16], [v1 .. v12], s[24:27]
        0xF19C_9F07,
        0x0006_0D01,
        0x0504_0302,
        0x0908_0706,
        0x000C_0B0A,
        0xE078_1000,
        0x8003_0D15, // buffer_store_dwordx4 v[13:16], v21, s[12:15], 0 offen
        0xD834_0000,
        0x0000_0D16, // ds_write_b32 v22, v13
        0xD8B4_0000,
        0x0100_0F16, // ds_wrxchg_rtn_b32 v1, v22, v15
        0x7E02_02C1, // v_mov_b32 v1, -1 (one round: no node left)
        0x7D84_02C1, // v_cmp_eq_u32 vcc_lo, -1, v1
        0x8802_026A, // s_or_b32 s2, vcc_lo, s2
        0x8A7E_027E, // s_andn2_b32 exec_lo, exec_lo, s2
    ]);
    a.branch(0x9, "head"); // s_cbranch_execnz head
    a.put(&[0x887E_027E]); // s_or_b32 exec_lo, exec_lo, s2
    let table = |kind, at| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 24,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![table(ResourceType::Srv, 0), table(ResourceType::Uav, 8)],
        // five user SGPRs, 512 bytes of LDS (the lanes' stacks)
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1 | 1 << 15, threads: [THREADS, 1, 1] }),
        code: a.code(),
    }
}

/// The card test's walk program lowered in `mode` over its title memory (heap slot 0 holds
/// the buffer from [`CARD_BASE`] on: `TEST_MEMORY`), as the host binds it.
fn card_walk_shader(mode: u32) -> HostShader {
    card_shader(&card_walk_program(), mode)
}

/// A card test's walk `program` lowered in `mode` over its title memory, as the host binds
/// it ([`card_walk_shader`]).
pub(super) fn card_shader(program: &NativeProgram, mode: u32) -> HostShader {
    use super::lower::intersect::TEST_MEMORY;
    TEST_MEMORY.set(Some((0, CARD_BASE)));
    let l = lowered(program, mode, false);
    TEST_MEMORY.set(None);
    assert!(matches!(l.ray_tracing, RayTracing::Hardware { walks: 1, .. }), "mode {mode}: the walk is recognised");
    validate(&l.dxil, "the card test's walk");
    HostShader {
        stage: HwStage::Cs,
        dxil: l.dxil,
        user_data: l.user_data,
        samplers: l.samplers,
        static_samplers: Vec::new(),
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: Vec::new(),
        code_table: l.code_table,
        ray_tracing: l.ray_tracing,
    }
}

/// A walk whose trace misses ends at its root, on the card: a lane walk over title memory
/// (`TEST_MEMORY`), its root a box node of the title's whose boxes every ray here enters, the
/// slot table's row 0 holding that root, and slot 0's DXR structure a square across the
/// rays' way at x = 5 that half the lanes pass beside. Lowered on, a lane whose trace missed
/// gets four `NONE` from the root (its walk over), a lane whose trace hit gets the title's own
/// box test; lowered as the bound alone, every lane gets the title's box test. The rays and
/// boxes are the reference's ([`bvh::intersect`]), so the answers are compared dword for
/// dword. Skipped without a card that traces inline.
#[test]
fn a_walk_whose_trace_misses_ends_at_its_root_on_the_card() {
    use super::host::{Dispatch, Geometry, Host, Instance, Root, Stride, View};
    use super::{RT_ROW_BYTES, RT_SLOTS, USER_RT_VIEWS};
    use crate::bvh::{self, Ray, tests as nodes};
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 card; skipped");
        return;
    };
    if !host.inline_ray_tracing() {
        eprintln!("the card has no raytracing tier 1.1; skipped");
        return;
    }
    // The title's root: four unit boxes lined up along +x, one of them raised to y = 5.
    let unit = [-1.0f32, -1.0, -1.0, 1.0, 1.0, 1.0];
    let moved = |by: [f32; 3]| -> [f32; 6] { std::array::from_fn(|k| unit[k] + by[k % 3]) };
    let boxes = [moved([30.0, 0.0, 0.0]), moved([10.0, 0.0, 0.0]), moved([10.0, 5.0, 0.0]), moved([20.0, 0.0, 0.0])];
    let root = nodes::box32([0x105, 0x20c, 0x304, 0x400], boxes);
    let root_at = CARD_BASE + u64::from(CARD_NODES);
    // The card's structure: a square in the plane x = 5 over y, z in [-2, 2], which the rays
    // at y = 0 cross and the rays at y = 5 pass above.
    let square = [
        [5.0f32, -2.0, -2.0],
        [5.0, 2.0, -2.0],
        [5.0, 2.0, 2.0],
        [5.0, -2.0, -2.0],
        [5.0, 2.0, 2.0],
        [5.0, -2.0, 2.0],
    ];
    let instances = [Instance {
        transform: Instance::IDENTITY,
        id: 0,
        mask: 0xFF,
        flags: 0,
        geometry: Geometry::Triangles { vertices: &square, opaque: true },
    }];
    // Lanes in pairs: even ones through the square, odd ones beside it; both enter boxes.
    let rays: Vec<(Ray, bool)> = (0..THREADS)
        .map(|t| {
            let z = (t / 2) as f32 / 16.0 - 0.5;
            let beside = t % 2 == 1;
            let y = if beside { 5.0 } else { 0.0 };
            (Ray::new([0.0, y, z], [1.0, 0.0, 0.0], 1000.0), beside)
        })
        .collect();
    // The buffer: the lanes' records, then the root node and its unread last 16 bytes.
    let mut data = vec![0u32; (CARD_NODES / 4) as usize];
    for (t, (ray, _)) in rays.iter().enumerate() {
        let r = &mut data[t * (CARD_RECORD / 4) as usize..][..12];
        // (a box node of 32-bit floats: kind 5)
        let pointer = (root_at >> 3) | 5;
        (r[0], r[1]) = (pointer as u32, (pointer >> 32) as u32);
        r[2] = ray.extent.to_bits();
        for a in 0..3 {
            r[3 + a] = ray.origin[a].to_bits();
            r[6 + a] = ray.direction[a].to_bits();
            r[9 + a] = ray.inverse[a].to_bits();
        }
    }
    data.extend(root);
    data.extend([0x7fc0_dead; 4]);
    // The slot table: row 0 holds the root's 128 bytes and may be traced.
    let mut table = vec![0u32; (RT_SLOTS * RT_ROW_BYTES / 4) as usize];
    table[..4].copy_from_slice(&[root_at as u32, (root_at >> 32) as u32, 128, 1]);
    // What the title's own box test answers, and that the rays test something.
    let title: Vec<[u32; 4]> = rays.iter().map(|(ray, _)| bvh::intersect(&root, 5, ray, true)).collect();
    assert!(title.iter().all(|r| *r != [bvh::NONE; 4]), "every ray enters a box of the title's");
    for (mode, ends) in [(RAY_QUERY_ON, true), (RAY_QUERY_BOUND, false)] {
        let shader = card_walk_shader(mode);
        // Heap: the buffer, the answers, slot 0's structure (where the slots' views begin).
        const STRUCTURE: u32 = 2;
        assert!(shader.root_cbvs.is_empty() && shader.root_uavs.is_empty(), "mode {mode}: only the slot table is a root view");
        assert_eq!(shader.root_srvs, vec![SLOT_RT_TABLE], "mode {mode}");
        let mut constants = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if u.root == RootType::Other(USER_RT_VIEWS) {
                constants[u.index as usize] = STRUCTURE;
            }
        }
        let (root_signature, pso) = host.compute_pipeline(&shader).unwrap_or_else(|e| panic!("mode {mode}: {e}"));
        let out = host
            .dispatch(
                &root_signature,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(constants)), (1, Root::View { srv: true, data: table.clone() })],
                    views: &[
                        View::Buffer { data: &data, stride: Stride::Raw },
                        View::RawUav(4 * THREADS),
                        View::Structure(&instances),
                    ],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("mode {mode}: dispatch failed: {e}"));
        for (t, ((ray, beside), title)) in rays.iter().zip(&title).enumerate() {
            let got = &out[0][4 * t..4 * t + 4];
            let want = if ends && *beside { [bvh::NONE; 4] } else { *title };
            assert_eq!(got, want, "mode {mode}, lane {t}: {ray:?}, beside the square {beside}");
        }
    }
}

// ---------------------------------------------------------------------------
// A lane walk the card guides to the title's instance and leaf (`guide.rs`)
// ---------------------------------------------------------------------------

/// The states of the ray query a lowering of `program` in `mode` reads (`shader.rs`
/// `TEST_QUERIES`), with the lowering.
pub(super) fn lowered_reading(program: &NativeProgram, mode: u32) -> (lower::Lowered, Vec<super::shader::Query>) {
    super::shader::TEST_QUERIES.with_borrow_mut(Vec::clear);
    let l = lowered(program, mode, false);
    let read = super::shader::TEST_QUERIES.with_borrow_mut(std::mem::take);
    (l, read)
}

/// The modes whose lane walks are guided: on and check guided, those that end a walk on the
/// card's miss, and no other.
#[test]
fn on_and_check_guided_guide_a_lane_walk_to_its_leaf() {
    use super::lower::intersect::guides_to_leaves;
    assert!(guides_to_leaves(RAY_QUERY_ON));
    assert!(guides_to_leaves(RAY_QUERY_CHECK_GUIDED));
    for mode in [RAY_QUERY_OFF, RAY_QUERY_CHECK, RAY_QUERY_BOUND, 8, u32::MAX] {
        assert!(!guides_to_leaves(mode), "mode {mode}");
    }
    // (the native modes make the guide's variables and the leaves' view, the driven walk is built of them)
    for mode in [5, 6, 7] {
        assert!(guides_to_leaves(mode), "mode {mode}");
    }
}

/// On, a lane walk is guided: it reads the hit's instance index and contribution (and its
/// geometry and primitive), keeps the guided walk's state, says it runs whole, and
/// validates; check guided too. The bound alone, check mode and every wave walk read
/// neither and keep none of it; with the walks off nothing of it is there.
#[test]
fn a_lane_walk_on_is_guided_whole_and_validates() {
    use super::shader::Query;
    let guided_reads = [Query::CommittedInstanceIndex, Query::CommittedInstanceContribution, Query::CommittedGeometryIndex, Query::CommittedPrimitiveIndex];
    let kept = ["walk_t", "walk_extent", "walk_inst", "walk_rootptr", "walk_leaf", "walk_root_lo", "walk_blas_hi"];
    let lane = lane_program(LANE);
    for mode in [RAY_QUERY_ON, RAY_QUERY_CHECK_GUIDED] {
        let (l, read) = lowered_reading(&lane, mode);
        assert_eq!(l.ray_tracing, RayTracing::Hardware { walks: 1, whole: 1 }, "mode {mode}");
        assert_eq!(l.ray_tracing.to_string(), "hardware (guided), 1 walk", "mode {mode}");
        asks(&l, "a guided lane walk");
        for q in guided_reads {
            assert!(read.contains(&q), "mode {mode}: reads {q:?}, {read:?}");
        }
        for name in kept {
            assert!(declares(&l.dxil, name), "mode {mode}: {name}");
        }
        validate(&l.dxil, "a guided lane walk");
    }
    for (what, program, modes) in [
        ("lane", lane_program(LANE), &[RAY_QUERY_BOUND, RAY_QUERY_CHECK][..]),
        ("wave", wave_program(), &[RAY_QUERY_ON, RAY_QUERY_CHECK_GUIDED, RAY_QUERY_BOUND, RAY_QUERY_CHECK][..]),
    ] {
        for &mode in modes {
            let (l, read) = lowered_reading(&program, mode);
            assert_eq!(l.ray_tracing, RayTracing::Hardware { walks: 1, whole: 0 }, "{what}, mode {mode}");
            for q in guided_reads {
                assert!(!read.contains(&q), "{what}, mode {mode}: reads no {q:?}");
            }
            for name in kept {
                assert!(!declares(&l.dxil, name), "{what}, mode {mode}: no {name}");
            }
        }
    }
    let (off, read) = lowered_reading(&lane, RAY_QUERY_OFF);
    assert!(read.is_empty(), "off reads no query: {read:?}");
    assert!(!declares(&off.dxil, "walk_inst"));
}

/// Rounds of the guided card test's walk: the root, the bottom level's root, the root again.
const GUIDED_ROUNDS: u32 = 3;

/// The guided card tests' program: [`card_walk_program`] in a loop of `rounds` (`s16`; at
/// most 64, an inline constant), each round's twelve operand dwords from its own records
/// (`s6`, a round's records after the last's), its answers after the last round's (`s7`).
/// The rounds stand for the steps of a walk the title's code would take; the walk is one
/// nest, reset once.
pub(super) fn guided_walk_program(rounds: u32) -> NativeProgram {
    assert!((1..=64).contains(&rounds), "an inline constant");
    let mut program = card_walk_program();
    let mut a = Asm::default();
    a.put(&[
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0x3428_0086, // v_lshlrev_b32 v20, 6, v0 (the lane's record)
        // The title's descriptor of memory: the whole address space, boxes sorted,
        // barycentrics returned.
        0xBE98_0380, // s_mov_b32 s24, 0
        0xBE99_0B81, // s_brev_b32 s25, 1
        0xBE9A_03C1, // s_mov_b32 s26, -1
        0xBE9B_03FF,
        0x8900_03FF, // s_mov_b32 s27, 0x890003ff
        0x342A_0084, // v_lshlrev_b32 v21, 4, v0 (the lane's answer)
        0x342C_0082, // v_lshlrev_b32 v22, 2, v0 (the lane's stack)
        0xBE86_0380, // s_mov_b32 s6, 0 (the round's records)
        0xBE87_0380, // s_mov_b32 s7, 0 (the round's answers)
        0xBE90_0380, // s_mov_b32 s16, 0 (the round)
    ]);
    a.label("head");
    a.put(&[
        0xE038_1000,
        0x0602_0114, // buffer_load_dwordx4 v[1:4], v20, s[8:11], s6 offen
        0xE038_1010,
        0x0602_0514, // buffer_load_dwordx4 v[5:8], v20, s[8:11], s6 offen offset:16
        0xE038_1020,
        0x0602_0914, // buffer_load_dwordx4 v[9:12], v20, s[8:11], s6 offen offset:32
        // image_bvh64_intersect_ray v[13:16], [v1 .. v12], s[24:27]
        0xF19C_9F07,
        0x0006_0D01,
        0x0504_0302,
        0x0908_0706,
        0x000C_0B0A,
        0xE078_1000,
        0x0703_0D15, // buffer_store_dwordx4 v[13:16], v21, s[12:15], s7 offen
        0xD834_0000,
        0x0000_0D16, // ds_write_b32 v22, v13
        0xD8B4_0000,
        0x0100_0F16, // ds_wrxchg_rtn_b32 v1, v22, v15
        0x8006_FF06,
        THREADS * CARD_RECORD, // s_add_u32 s6, s6, a round's records
        0x8007_FF07,
        THREADS * 16, // s_add_u32 s7, s7, a round's answers
        0x8010_8110, // s_add_u32 s16, s16, 1
        0xBF0A_0010 | (0x80 + rounds) << 8, // s_cmp_lt_u32 s16, rounds
    ]);
    a.branch(0x5, "head"); // s_cbranch_scc1 head
    program.code = a.code();
    program
}

/// A guided walk on the card: a hand-built top level of the title's (a header, a root box
/// node, one instance node) and bottom level (a header, a root box node, a triangle node
/// holding a pair), in title memory (`TEST_MEMORY`); the slot table's row 0 holding the top
/// level; slot 0's DXR structure a square across the rays' way at x = 5, its one instance
/// the title's instance 0, its contribution 0 naming the table at the start of view
/// `RT_LEAF_VIEW`, whose entries name the triangle node. Each lane's three rounds are what
/// the title's walk would test: the root, the bottom level's root, then the root again with
/// the extent the title's commit left (the hit's distance, or still the whole ray for a
/// lane whose title code declined the hit).
///
/// Lowered on, a lane through the square is guided (the instance and the root, no node
/// read), handed the leaf (no node read: the bottom level's root's own box lies behind the
/// rays, so the title's box test enters nothing), and done at the root (four `NONE`) once
/// its hit is in, or given the title's bounded box test there when it declined; a lane
/// beside the square ends at once (the miss end). Lowered as the bound alone, every round
/// is the title's own box test. Skipped without a card that traces inline.
#[test]
fn a_guided_walk_is_handed_its_instance_and_leaf_and_ends_on_the_card() {
    use super::host::{Dispatch, Geometry, Host, Instance, Root, Stride, View};
    use super::{RT_LEAF_VIEW, RT_ROW_BYTES, RT_SLOTS, USER_RT_VIEWS};
    use crate::bvh::{self, NONE, Ray, tests as nodes};
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 card; skipped");
        return;
    };
    if !host.inline_ray_tracing() {
        eprintln!("the card has no raytracing tier 1.1; skipped");
        return;
    }
    // Title memory: the rounds' records, then the top level at `top` and the bottom level
    // at `bottom`, each on 256 bytes.
    let records = GUIDED_ROUNDS * THREADS * CARD_RECORD;
    let top = CARD_BASE + u64::from(records);
    let bottom = top + 512;
    let mut memory = vec![0u32; (records as usize + 1024) / 4];
    let mut put = |at: u64, words: &[u32]| {
        let w = ((at - CARD_BASE) / 4) as usize;
        memory[w..w + words.len()].copy_from_slice(words);
    };
    // The top level: the header (dword 12 the root pointer, kind 5 at byte 64; dword 13 the
    // instances' offset, 192), the root (its one child the instance), instance 0.
    const ROOT_POINTER: u32 = (64 >> 6 << 3) | 5;
    const ELEMENTS: u32 = 192;
    let instance = bvh::instance_child(ELEMENTS, 0).expect("a pointer");
    put(top + 48, &[ROOT_POINTER, ELEMENTS]);
    let scene = [-1.0f32, -1.0, -1.0, 10.0, 6.0, 1.0];
    let root = nodes::box32([instance, NONE, NONE, NONE], [scene, [f32::NAN; 6], [f32::NAN; 6], [f32::NAN; 6]]);
    put(top + 64, &root);
    // The instance: its bottom level's root pointer (kind 5 at byte 64) and base (in 256
    // bytes), and its own index in dword 28.
    put(top + u64::from(ELEMENTS) + 56, &[ROOT_POINTER, (bottom >> 8) as u32]);
    put(top + u64::from(ELEMENTS) + 112, &[0]);
    // The bottom level: its root's one child the leaf, in a box behind the rays (the title's
    // own test of it enters nothing), and the leaf, a pair of geometry 0, primitives 0 and 1.
    // Its header names the one element and where the elements begin (dwords 3 and 13), as
    // the walk's leaf check reads them.
    put(bottom + 12, &[1]);
    put(bottom + 52, &[192]);
    let leaf: u32 = 192 >> 6 << 3;
    let behind = [-20.0f32, -1.0, -1.0, -10.0, 1.0, 1.0];
    let bottom_root = nodes::box32([leaf, NONE, NONE, NONE], [behind, [f32::NAN; 6], [f32::NAN; 6], [f32::NAN; 6]]);
    put(bottom + 64, &bottom_root);
    put(bottom + 192 + 48, &[bvh::TRIANGLE_PAIR | 1, 0, 1]);
    // The card's structure: the square in the plane x = 5 over y, z in [-2, 2], geometry 0
    // and its two primitives, the title's instance 0.
    let square = [
        [5.0f32, -2.0, -2.0],
        [5.0, 2.0, -2.0],
        [5.0, 2.0, 2.0],
        [5.0, -2.0, -2.0],
        [5.0, 2.0, 2.0],
        [5.0, -2.0, 2.0],
    ];
    let instances = [Instance {
        transform: Instance::IDENTITY,
        id: 0,
        mask: 0xFF,
        flags: 0,
        geometry: Geometry::Triangles { vertices: &square, opaque: true },
    }];
    // Its table of leaves at view RT_LEAF_VIEW's byte 0 (contribution 0): one geometry, its
    // prefix [0, 2], both primitives' entry the pair's node.
    let leaves = [1u32, 0, 2, leaf, leaf];
    // How each lane's title code goes on: its hit committed (the extent the hit's distance
    // at the root again), declined (the whole ray still), or a ray beside the square.
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Lane {
        Commits,
        Declines,
        Beside,
    }
    let lanes: Vec<(Ray, Lane)> = (0..THREADS)
        .map(|t| {
            let z = (t / 4) as f32 / 8.0 - 0.5;
            let lane = match t % 4 {
                1 => Lane::Declines,
                2 => Lane::Beside,
                _ => Lane::Commits,
            };
            let y = if lane == Lane::Beside { 5.0 } else { (t % 4) as f32 / 4.0 - 0.5 };
            (Ray::new([0.0, y, z], [1.0, 0.0, 0.0], 1000.0), lane)
        })
        .collect();
    // Each round's records: the node (a 64-bit pointer: the address over 8, the kind) and the
    // ray with the round's extent.
    let pointer = |at: u64, kind: u64| (at >> 3) | kind;
    for (t, (ray, lane)) in lanes.iter().enumerate() {
        for r in 0..GUIDED_ROUNDS {
            let node = if r == 1 { pointer(bottom + 64, 5) } else { pointer(top + 64, 5) };
            let extent = if r == 2 && *lane == Lane::Commits { 5.0 } else { ray.extent };
            let at = ((r * THREADS + t as u32) * CARD_RECORD / 4) as usize;
            let w = &mut memory[at..at + 12];
            (w[0], w[1]) = (node as u32, (node >> 32) as u32);
            w[2] = f32::to_bits(extent);
            for a in 0..3 {
                w[3 + a] = ray.origin[a].to_bits();
                w[6 + a] = ray.direction[a].to_bits();
                w[9 + a] = ray.inverse[a].to_bits();
            }
        }
    }
    // The slot table: row 0 holds the top level (its header, root and instance) and may be
    // traced.
    let mut table = vec![0u32; (RT_SLOTS * RT_ROW_BYTES / 4) as usize];
    table[..4].copy_from_slice(&[top as u32, (top >> 32) as u32, 320, 1]);
    // The title's own box tests, the reference's: the root (its one child), the bottom
    // level's root (nothing: its box is behind the rays).
    let title_root: Vec<[u32; 4]> = lanes.iter().map(|(ray, _)| bvh::intersect(&root, 5, ray, true)).collect();
    assert!(title_root.iter().all(|r| *r == [instance, NONE, NONE, NONE]), "every ray enters the root's box");
    for (ray, _) in &lanes {
        assert_eq!(bvh::intersect(&bottom_root, 5, ray, true), [NONE; 4], "the bottom level's box is behind the rays");
    }
    let program = guided_walk_program(GUIDED_ROUNDS);
    for (mode, guided) in [(RAY_QUERY_ON, true), (RAY_QUERY_BOUND, false)] {
        let shader = card_shader(&program, mode);
        assert_eq!(shader.ray_tracing.whole(), u32::from(guided), "mode {mode}: whole when guided");
        // Heap: title memory, the answers, slot 0's structure (where the slots' views begin),
        // the other slots' views (never traced: their rows are zeros), the table of leaves.
        const STRUCTURE: u32 = 2;
        let filler = [0u32; 4];
        let mut views = vec![
            View::Buffer { data: &memory, stride: Stride::Raw },
            View::RawUav(4 * THREADS * GUIDED_ROUNDS),
            View::Structure(&instances),
        ];
        views.extend((1..RT_LEAF_VIEW).map(|_| View::Buffer { data: &filler, stride: Stride::Raw }));
        views.push(View::TypedUav { data: &leaves, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS, elem_bytes: 4 });
        assert_eq!(views.len() as u32, STRUCTURE + RT_LEAF_VIEW + 1);
        let mut constants = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if u.root == RootType::Other(USER_RT_VIEWS) {
                constants[u.index as usize] = STRUCTURE;
            }
        }
        let (root_signature, pso) = host.compute_pipeline(&shader).unwrap_or_else(|e| panic!("mode {mode}: {e}"));
        let out = host
            .dispatch(
                &root_signature,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(constants)), (1, Root::View { srv: true, data: table.clone() })],
                    views: &views,
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("mode {mode}: dispatch failed: {e}"));
        for (t, (ray, lane)) in lanes.iter().enumerate() {
            let want: [[u32; 4]; 3] = match (guided, lane) {
                // The bound alone: the title's own box test every round.
                (false, _) => [title_root[t], [NONE; 4], title_root[t]],
                // Guided: the instance and the root, the leaf, then done.
                (true, Lane::Commits) => [[instance, ROOT_POINTER, NONE, NONE], [leaf, NONE, NONE, NONE], [NONE; 4]],
                // Guided, declined: the title's (bounded) box test at the root again.
                (true, Lane::Declines) => [[instance, ROOT_POINTER, NONE, NONE], [leaf, NONE, NONE, NONE], title_root[t]],
                // The card's trace missed: the walk ends at once.
                (true, Lane::Beside) => [[NONE; 4]; 3],
            };
            for (r, want) in want.iter().enumerate() {
                let at = (r * THREADS as usize + t) * 4;
                assert_eq!(&out[0][at..at + 4], want, "mode {mode}, lane {t} ({lane:?}), round {r}: {ray:?}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Check guided: the guided walk counted against the title's whole walk (`guide.rs`)
// ---------------------------------------------------------------------------

/// Check guided keeps what its counts of a guided walk need (the guided part's node tests,
/// the extent a walk was done with, the triangle the card hit and its barycentrics and face)
/// and reads the card's face, in a lane walk, and validates; it counts the guided walk at its
/// first trace (3 counts), each box test (5), each node test (3) and each triangle test (5)
/// besides check mode's, a low dword's add and its carry each. On, the bound alone, check
/// mode and every wave walk keep none of it.
#[test]
fn check_guided_counts_a_guided_walk_and_validates() {
    use super::shader::Query;
    let kept = ["walk_visits", "walk_done_extent", "walk_tri_lo", "walk_tri_hi", "walk_u", "walk_v", "walk_front"];
    let lane = lane_program(LANE);
    let (l, read) = lowered_reading(&lane, RAY_QUERY_CHECK_GUIDED);
    assert_eq!(l.ray_tracing, RayTracing::Hardware { walks: 1, whole: 1 });
    asks(&l, "check guided");
    for name in kept {
        assert!(declares(&l.dxil, name), "check guided: {name}");
    }
    assert!(read.contains(&Query::CommittedTriangleFrontFace), "the card's face: {read:?}");
    // (check mode's adds: the world test 2, its trace 8, the title's hits 6)
    let check_adds = 2 + 8 + 6;
    let guided_adds = 2 * (3 + 5 + 3 + 5);
    assert_eq!(l.atomics, check_adds + guided_adds, "one add a count and its carry, at every place counted");
    assert_eq!(lowered(&lane, RAY_QUERY_CHECK, false).atomics, check_adds, "check mode counts as before");
    validate(&l.dxil, "check guided");
    for (what, program, modes) in [
        ("lane", lane_program(LANE), &[RAY_QUERY_ON, RAY_QUERY_BOUND, RAY_QUERY_CHECK][..]),
        ("wave", wave_program(), &[RAY_QUERY_ON, RAY_QUERY_CHECK_GUIDED, RAY_QUERY_BOUND, RAY_QUERY_CHECK][..]),
    ] {
        for &mode in modes {
            let (l, read) = lowered_reading(&program, mode);
            for name in kept {
                assert!(!declares(&l.dxil, name), "{what}, mode {mode}: no {name}");
            }
            assert!(!read.contains(&Query::CommittedTriangleFrontFace), "{what}, mode {mode}: no face read");
        }
    }
}

/// Check guided on the card: the guided card test's structures (`a_guided_walk_is_handed_its_
/// instance_and_leaf_and_ends_on_the_card`), the leaf a pair of the title's whose triangles
/// are the card's two (its vertices in the title's order, dword 15 saying I and J weigh each
/// input triangle's second and third), and five rounds of what the title's walk would test:
/// the root, the bottom level's root, the triangle of the leaf the card hit, the root again
/// with the extent the title's commit left, and a last round past done. Lanes in eight kinds
/// (four of each): a commit in triangle 0 or 1, a decline in either, a ray beside the square,
/// a commit followed by a nearer one (the extent 4 at the last round, the root), and one
/// whose last round is the triangle again with a longer extent (a hit short of it once done).
///
/// The counts read back are each kind's: every lane but those beside guided, entered and
/// handed its leaf, the leaf's triangle tested once with the title's distance, barycentrics
/// and face the card's, the commits done at the root and the declines declined there, four
/// guided node tests a walk, the nearer commit and the hit past done counted once each. The
/// title's answers at the leaf's triangle are the reference's. Skipped without a card that
/// traces inline.
#[test]
fn check_guided_counts_a_guided_walk_the_titles_on_the_card() {
    use super::host::{Dispatch, Geometry, Host, Instance, Root, Stride, View};
    use super::{RT_LEAF_VIEW, RT_ROW_BYTES, RT_SLOTS, USER_RT_VIEWS, rt_count};
    use crate::bvh::{self, NONE, Ray, tests as nodes};
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 card; skipped");
        return;
    };
    if !host.inline_ray_tracing() {
        eprintln!("the card has no raytracing tier 1.1; skipped");
        return;
    }
    const ROUNDS: u32 = 5;
    // Title memory: the rounds' records, then the top level and the bottom level.
    let records = ROUNDS * THREADS * CARD_RECORD;
    let top = CARD_BASE + u64::from(records);
    let bottom = top + 512;
    let mut memory = vec![0u32; (records as usize + 1024) / 4];
    let mut put = |at: u64, words: &[u32]| {
        let w = ((at - CARD_BASE) / 4) as usize;
        memory[w..w + words.len()].copy_from_slice(words);
    };
    // The top level as the guided card test's: header, root, instance 0 naming itself.
    const ROOT_POINTER: u32 = (64 >> 6 << 3) | 5;
    const ELEMENTS: u32 = 192;
    let instance = bvh::instance_child(ELEMENTS, 0).expect("a pointer");
    put(top + 48, &[ROOT_POINTER, ELEMENTS]);
    let scene = [-1.0f32, -1.0, -1.0, 10.0, 6.0, 1.0];
    let root = nodes::box32([instance, NONE, NONE, NONE], [scene, [f32::NAN; 6], [f32::NAN; 6], [f32::NAN; 6]]);
    put(top + 64, &root);
    put(top + u64::from(ELEMENTS) + 56, &[ROOT_POINTER, (bottom >> 8) as u32]);
    put(top + u64::from(ELEMENTS) + 112, &[0]);
    // The bottom level: its root's one child the leaf (in a box behind the rays), and the
    // leaf, the square's two triangles A B C and A C D as the title's builder keeps a pair:
    // node vertices B A C D (triangle 0 takes vertices 0 1 2, triangle 1 takes 1 3 2), its
    // byte of dword 15 naming I's and J's of them (triangle 0: I vertex 0, J vertex 2; 1: I
    // vertex 2, J vertex 1), dword 12 geometry 0 and the pair bit, 13 and 14 primitives 0, 1.
    // Its header names the one element and where the elements begin (dwords 3 and 13).
    put(bottom + 12, &[1]);
    put(bottom + 52, &[192]);
    let leaf: u32 = 192 >> 6 << 3;
    let leaf_at = bottom + 192;
    let behind = [-20.0f32, -1.0, -1.0, -10.0, 1.0, 1.0];
    let bottom_root = nodes::box32([leaf, NONE, NONE, NONE], [behind, [f32::NAN; 6], [f32::NAN; 6], [f32::NAN; 6]]);
    put(bottom + 64, &bottom_root);
    let (a, b, c, d) = ([5.0f32, -2.0, -2.0], [5.0, 2.0, -2.0], [5.0, 2.0, 2.0], [5.0, -2.0, 2.0]);
    let mut pair = nodes::triangles(&[b, a, c, d], 0b1000 | 0b0110 << 8);
    pair[12..15].copy_from_slice(&[bvh::TRIANGLE_PAIR | 1, 0, 1]);
    assert_eq!(bvh::triangle_vertices(&pair, 0), [a, b, c], "triangle 0 as the input's");
    assert_eq!(bvh::triangle_vertices(&pair, 1), [a, c, d], "triangle 1 as the input's");
    put(leaf_at, &pair[..16]);
    // The card's structure: the same two triangles, geometry 0, primitives 0 and 1.
    let square = [a, b, c, a, c, d];
    let instances = [Instance {
        transform: Instance::IDENTITY,
        id: 0,
        mask: 0xFF,
        flags: 0,
        geometry: Geometry::Triangles { vertices: &square, opaque: true },
    }];
    let leaves = [1u32, 0, 2, leaf, leaf];
    // The lanes' kinds, and the triangle each hits (A B C where y > z, A C D where y < z).
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Lane {
        Commits,
        Declines,
        Beside,
        CommitsNearer,
        HitPastDone,
    }
    let kinds = [
        (Lane::Commits, 0u32),
        (Lane::Commits, 1),
        (Lane::Declines, 0),
        (Lane::Beside, 0),
        (Lane::CommitsNearer, 1),
        (Lane::HitPastDone, 0),
        (Lane::Commits, 0),
        (Lane::Declines, 1),
    ];
    let lanes: Vec<(Ray, Lane, u32)> = (0..THREADS)
        .map(|t| {
            let (lane, half) = kinds[(t % 8) as usize];
            let z = (t / 8) as f32 / 4.0 - 0.375;
            let y = match lane {
                Lane::Beside => 5.0,
                _ if half == 0 => z + 0.5,
                _ => z - 0.5,
            };
            (Ray::new([0.0, y, z], [1.0, 0.0, 0.0], 1000.0), lane, half)
        })
        .collect();
    // Each round's records: the node and the ray with the round's extent.
    let pointer = |at: u64, kind: u64| (at >> 3) | kind;
    for (t, (ray, lane, half)) in lanes.iter().enumerate() {
        for r in 0..ROUNDS {
            let triangle = pointer(leaf_at, u64::from(*half));
            let (node, extent) = match (r, lane) {
                (0, _) => (pointer(top + 64, 5), ray.extent),
                (1, _) => (pointer(bottom + 64, 5), ray.extent),
                (2, _) => (triangle, ray.extent),
                (3, Lane::Commits | Lane::CommitsNearer | Lane::HitPastDone) => (pointer(top + 64, 5), 5.0),
                (3, _) => (pointer(top + 64, 5), ray.extent),
                (_, Lane::CommitsNearer) => (pointer(top + 64, 5), 4.0),
                (_, Lane::HitPastDone) => (triangle, 6.0),
                (_, Lane::Commits) => (pointer(top + 64, 5), 5.0),
                (_, _) => (pointer(top + 64, 5), ray.extent),
            };
            let at = ((r * THREADS + t as u32) * CARD_RECORD / 4) as usize;
            let w = &mut memory[at..at + 12];
            (w[0], w[1]) = (node as u32, (node >> 32) as u32);
            w[2] = f32::to_bits(extent);
            for k in 0..3 {
                w[3 + k] = ray.origin[k].to_bits();
                w[6 + k] = ray.direction[k].to_bits();
                w[9 + k] = ray.inverse[k].to_bits();
            }
        }
    }
    let mut table = vec![0u32; (RT_SLOTS * RT_ROW_BYTES / 4) as usize];
    table[..4].copy_from_slice(&[top as u32, (top >> 32) as u32, 320, 1]);
    let shader = card_shader(&guided_walk_program(ROUNDS), RAY_QUERY_CHECK_GUIDED);
    assert_eq!(shader.root_srvs, vec![SLOT_RT_TABLE]);
    assert_eq!(shader.root_uavs, vec![SLOT_RT_COUNTS], "the counts are the one root UAV");
    const STRUCTURE: u32 = 2;
    let filler = [0u32; 4];
    let mut views = vec![
        View::Buffer { data: &memory, stride: Stride::Raw },
        View::RawUav(4 * THREADS * ROUNDS),
        View::Structure(&instances),
    ];
    views.extend((1..RT_LEAF_VIEW).map(|_| View::Buffer { data: &filler, stride: Stride::Raw }));
    views.push(View::TypedUav { data: &leaves, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS, elem_bytes: 4 });
    // (the counts from byte 0: the word of where they begin is left 0)
    let mut constants = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        if u.root == RootType::Other(USER_RT_VIEWS) {
            constants[u.index as usize] = STRUCTURE;
        }
    }
    let (root_signature, pso) = host.compute_pipeline(&shader).unwrap_or_else(|e| panic!("{e}"));
    let out = host
        .dispatch(
            &root_signature,
            &pso,
            &Dispatch {
                // (root parameters by slot, then kind: the table's SRV, then the counts' UAV)
                roots: vec![
                    (0, Root::Constants(constants)),
                    (1, Root::View { srv: true, data: table.clone() }),
                    (2, Root::Uav(vec![0; (super::RT_COUNTS * 2) as usize])),
                ],
                views: &views,
                samplers: &[],
                groups: [1, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    // The title's own answer at the leaf's triangle, the reference's: a hit at the card's 5.
    for (t, (ray, lane, half)) in lanes.iter().enumerate() {
        let at = (2 * THREADS as usize + t) * 4;
        let want = bvh::intersect(&pair, *half, ray, true);
        assert_eq!(&out[0][at..at + 4], want, "lane {t} ({lane:?}), the leaf's triangle {half}");
        if *lane != Lane::Beside {
            let f = want.map(f32::from_bits);
            assert!((f[0] / f[1] - 5.0).abs() < 1e-5, "lane {t}: the title's hit at 5, {f:?}");
        }
    }
    // The counts, each two dwords, the low first (after the answers and the table of
    // leaves, which is read as a raw unordered access view, as the host's is).
    let count = |n: u32| u64::from(out[2][2 * n as usize]) | u64::from(out[2][2 * n as usize + 1]) << 32;
    let lanes_of = |k: &[Lane]| lanes.iter().filter(|(_, lane, _)| k.contains(lane)).count() as u64;
    let guided = lanes_of(&[Lane::Commits, Lane::Declines, Lane::CommitsNearer, Lane::HitPastDone]);
    let done = lanes_of(&[Lane::Commits, Lane::CommitsNearer, Lane::HitPastDone]);
    assert_eq!((guided, done), (28, 20));
    let want = [
        (rt_count::TRACED, 32),
        (rt_count::MISSED, lanes_of(&[Lane::Beside])),
        // (the leaf's triangle in every guided walk, and the hit past done)
        (rt_count::CANDIDATES, guided + lanes_of(&[Lane::HitPastDone])),
        (rt_count::BEFORE_BOUND, 0),
        (rt_count::ON_MISS, 0),
        (rt_count::SLOT_CHANGES, 0),
        (rt_count::GUIDED, guided),
        (rt_count::INSTANCE_BAD, 0),
        (rt_count::LEAF_REFUSED, 0),
        (rt_count::ENTERED, guided),
        (rt_count::LEAF_GIVEN, guided),
        (rt_count::REVISIT_DONE, done),
        (rt_count::DECLINED_INSTANCE, 0),
        (rt_count::DECLINED_TRIANGLE, lanes_of(&[Lane::Declines])),
        (rt_count::LATE_COMMIT, lanes_of(&[Lane::CommitsNearer])),
        (rt_count::LATE_CANDIDATE, lanes_of(&[Lane::HitPastDone])),
        (rt_count::LEAF_TESTED, guided),
        (rt_count::T_OFF, 0),
        (rt_count::UV_OFF, 0),
        (rt_count::FACING_OFF, 0),
        // (root, the bottom level's root, the leaf's triangle, the root again)
        (rt_count::VISITS, 4 * guided),
        (rt_count::LONG, 0),
    ];
    let got: Vec<(u32, u64)> = want.iter().map(|&(n, _)| (n, count(n))).collect();
    assert_eq!(got, want.to_vec(), "the counts by rt_count");
}
