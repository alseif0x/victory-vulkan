//! Synthetic Wave64 compute programs adapted from LarpCity #6131 and #6509
//! (VODKA v0.7.1 `emit/buffer_tests.rs`). Exercises `loop_barriers`,
//! `split_lds_atomics`, and `lane_pairs` on a simulated Wave32 host.

use super::{HostShader, lane_pairs, lower, paired_or_refused, with_test_host_wave};
use crate::dxbc::Container;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

const EMPTY: Container<'static> = Container {
    digest: [0; 16],
    version: (0, 0),
    parts: Vec::new(),
    raw: &[],
};

/// One console wave (64 threads). Loads the output UAV from the table in s4,
/// passes s0..s3 to `body` in v1..v4, and stores v0 at byte zero.
fn compute(body: &[u32], lds_bytes: u32) -> NativeProgram {
    compute_threads(body, lds_bytes, [64, 1, 1])
}

fn compute_threads(body: &[u32], lds_bytes: u32, threads: [u32; 3]) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        125 << 25,
    ];
    for i in 0..4 {
        words.push(0x7E00_0200 | (i + 1) << 17 | i); // v_mov_b32 v(i+1), s(i)
    }
    words.extend_from_slice(body);
    words.extend([
        0xE070_0000, // buffer_store_dword v0, off, s[8:11], 0
        0x8002_0000,
        0xBF81_0000, // s_endpgm
    ]);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | lds_bytes.div_ceil(512) << 15,
            threads,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn paired(native: &NativeProgram, p: &ir::Program) -> HostShader {
    let (shader, wave) = lane_pairs(&EMPTY, native, p).expect("lane pairs");
    assert_eq!(wave, Some(32));
    shader
}

/// Scans DXIL bitcode VALUE_SYMTAB and STRUCT_NAME records from a DXBC container
/// (adapted from VODKA `emit/lower.rs::dxil_names`).
fn dxil_names(dxil: &[u8]) -> Vec<String> {
    let container = Container::parse(dxil).expect("DXIL container");
    let part = container
        .part(crate::dxbc::FourCC::DXIL)
        .expect("DXIL part");
    // DXIL program header is 24 bytes: version/size/magic + bitcode header (magic/offset/size).
    let bc_off = u32::from_le_bytes(part.data[16..20].try_into().unwrap()) as usize + 8;
    let bc = &part.data[bc_off + 4..]; // skip 'B','C',0xC0,0xDE
    struct Bits<'a> {
        data: &'a [u8],
        pos: usize,
    }
    impl Bits<'_> {
        fn read(&mut self, n: usize) -> u64 {
            let mut v = 0u64;
            for i in 0..n {
                let bit = (self.data[self.pos / 8] >> (self.pos % 8)) & 1;
                v |= u64::from(bit) << i;
                self.pos += 1;
            }
            v
        }
        fn vbr(&mut self, width: usize) -> u64 {
            let mask = (1u64 << (width - 1)) - 1;
            let mut v = 0u64;
            let mut shift = 0;
            loop {
                let chunk = self.read(width);
                v |= (chunk & mask) << shift;
                if chunk >> (width - 1) == 0 {
                    return v;
                }
                shift += width - 1;
            }
        }
        fn align32(&mut self) {
            let rem = self.pos % 32;
            if rem != 0 {
                self.pos += 32 - rem;
            }
        }
    }
    let mut b = Bits { data: bc, pos: 0 };
    let mut stack: Vec<(u64, usize)> = Vec::new();
    let mut names = Vec::new();
    while b.pos + 2 <= bc.len() * 8 {
        let width = stack.last().map_or(2, |s| s.1);
        let abbrev = b.read(width);
        match abbrev {
            0 => {
                b.align32();
                if stack.pop().is_none() {
                    break;
                }
            }
            1 => {
                let id = b.vbr(8);
                let new_width = b.vbr(4) as usize;
                b.align32();
                let _len_words = b.read(32);
                stack.push((id, new_width));
            }
            3 => {
                let code = b.vbr(6);
                let n = b.vbr(6) as usize;
                let mut ops = Vec::with_capacity(n);
                for _ in 0..n {
                    ops.push(b.vbr(6));
                }
                let block = stack.last().unwrap().0;
                let chars = match (block, code) {
                    (14, 1) => &ops[1..], // VALUE_SYMTAB entry
                    (17, 19) => &ops[..], // STRUCT_NAME
                    _ => continue,
                };
                names.push(chars.iter().map(|&c| c as u8 as char).collect());
            }
            _ => break,
        }
    }
    names
}

/// Save EXEC and jump past the head on the first iteration. On subsequent
/// iterations s[12:13] excludes lanes that have already left.
const HEAD: [u32; 4] = [
    0xBE8E_047E, // s_mov_b64 s[14:15], exec
    0xBE8C_047E, // s_mov_b64 s[12:13], exec
    0xBF82_0001, // s_branch past the head
    0x87FE_0C00, // s_and_b64 exec, s[0:1], s[12:13]
];

const LANE_NUMBER: [u32; 4] = [
    0xD765_0005,
    126 | 128 << 9, // v_mbcnt_lo_u32_b32 v5, exec_lo, 0
    0xD766_0005,
    127 | 261 << 9, // v_mbcnt_hi_u32_b32 v5, exec_hi, v5
];

fn straight_line() -> Vec<u32> {
    let mut body = LANE_NUMBER.to_vec();
    body.extend([
        0x340C_0A82, // v_lshlrev_b32 v6, 2, v5
        0xD834_0000,
        0x0000_0506, // ds_write_b32 v6, v5
        0xD8D8_0000,
        0x0900_0006, // ds_read_b32 v9, v6
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    ]);
    body
}

#[test]
fn straight_line_group_memory_keeps_two_host_waves() {
    let native = compute(&straight_line(), 256);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("IO");
    with_test_host_wave(32, || {
        let split = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("split lowering");
        assert!(!split.loop_barriers);
        assert!(!split.split_lds_atomics);
        assert_eq!(split.wave_size, Some(32));
        assert!(split.group_barriers > 0);
        let emitted = super::emit(&EMPTY, &native, &p, &st, &io, &res).expect("emit");
        assert_eq!(emitted.dxil, split.dxil);
    });
}

/// The lowest remaining lane leaves each round. The two halves run 32
/// and 64 rounds respectively. The optional barrier has its own block.
fn rank_loop(barrier: bool) -> Vec<u32> {
    let mut body = HEAD.to_vec();
    if barrier {
        body.extend([0xBF8A_0000, 0xBF82_0000]); // s_barrier, s_branch +0
    }
    body.extend([
        0xD765_0008,
        126 | 128 << 9, // v_mbcnt_lo_u32_b32 v8, exec_lo, 0
        0xD766_0008,
        127 | 264 << 9,                          // v_mbcnt_hi_u32_b32 v8, exec_hi, v8
        0x7C00_0000 | 0xC2 << 17 | 8 << 9 | 128, // v_cmp_eq_u32 vcc, 0, v8
        0xBE80_246A,                             // s_and_saveexec_b64 s[0:1], vcc
        0x8A8C_7E0C,                             // s_andn2_b64 s[12:13], s[12:13], exec
        if barrier { 0xBF85_FFF5 } else { 0xBF85_FFF7 }, // s_cbranch_scc1 head
        0xBEFE_040E,                             // s_mov_b64 exec, s[14:15]
    ]);
    body
}

#[test]
fn explicit_barrier_in_a_divergent_loop_takes_lane_pairs() {
    // 256 VGPRs exceeds `crate::fold`'s 2-lane VGPR budget so this exercises the
    // non-folded retry ladder -> `local_waves` -> `loop_barriers` -> `lane_pairs` path.
    let mut native = compute(&rank_loop(true), 0);
    native.vgprs = 256;
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
    let st = structure::structure(&p).expect("structure");
    let barrier = p
        .blocks
        .iter()
        .position(|b| b.insts.iter().any(|i| i.name() == "s_barrier"))
        .expect("explicit barrier");
    assert!(!lower::own_loop_tests(&st).unwrap()[barrier]);
    assert!(lower::own_loop_blocks(&st).unwrap()[barrier]);

    // The EXEC join is in the barrier block. The first split lowering cannot
    // exchange that mask there. Exercise the emitter's retries, whose local
    // lane count still leaves the explicit barrier inside the loop.
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("IO");
    with_test_host_wave(32, || {
        let emitted = super::emit(&EMPTY, &native, &p, &st, &io, &res).expect("emit");
        assert_eq!(emitted, paired(&native, &p));
    });
}

#[test]
fn refused_pairing_fails_on_wave32_but_preserves_the_wave64_retry() {
    let native_straight = compute(&straight_line(), 256);
    let p_straight = ir::build(&native_straight.code, native_straight.wave64, native_straight.vgprs).expect("IR");
    let st_straight = structure::structure(&p_straight).expect("structure");
    let res_straight =
        resource::track(&p_straight, &native_straight.layout, native_straight.stage, Some(&st_straight))
            .expect("resources");
    let io_straight = io::raise(&p_straight, &native_straight).expect("IO");
    let split = with_test_host_wave(32, || {
        super::emit(&EMPTY, &native_straight, &p_straight, &st_straight, &io_straight, &res_straight)
            .expect("split emit")
    });

    let native = compute(&rank_loop(false), 0);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
    let pairs = paired(&native, &p);
    let hash = 0x0123_4567_89ab_cdef;
    for host32 in [true, false] {
        let choose = |attempt| paired_or_refused(Ok(split.clone()), attempt, hash, host32);
        assert_eq!(choose(None), Ok(split.clone()));
        assert_eq!(
            choose(Some(Ok((pairs.clone(), Some(32))))),
            Ok(pairs.clone())
        );
        let refusal = |what| (Err(ShaderError::Unsupported { offset: 0, what }), what);
        for (attempted, reason) in [
            refusal("lane pairs: a write to memory other than the thread group's"),
            refusal("a per-lane descriptor written where some lanes may keep the old one"),
            (Ok((pairs.clone(), Some(64))), "64-lane waves"),
        ] {
            let result = choose(Some(attempted));
            if !host32 {
                assert_eq!(result, Ok(split.clone()));
                continue;
            }
            let Err(ShaderError::Unsupported { what, .. }) = result else {
                panic!("expected Wave32 refusal for {reason}");
            };
            for detail in ["0123456789abcdef", "loop", "32-lane", reason] {
                assert!(what.contains(detail), "{detail:?} missing from {what:?}");
            }
        }
    }
}

/// Both peer-exchange shapes (same host thread `n ^ 32` and another host thread `(n + 1) & 63`)
/// must translate under lane pairs and keep group memory (`lds`) in the DXIL.
#[test]
fn paired_masked_peer_exchanges_keep_group_memory() {
    for peer in [
        &[0x3A10_0AA0][..],          // n ^ 32, on the same host thread
        &[0x4A10_0A81, 0x3610_10BF], // (n + 1) & 63, on another thread
    ] {
        let mut body = LANE_NUMBER.to_vec();
        body.extend([
            0x340C_0A82, // v6 = n * 4
            0x4A0E_0B02, // v7 = n + v2
        ]);
        body.extend_from_slice(peer);
        body.extend([
            0x4A14_1102,                             // v10 = peer + v2
            0x3410_1082,                             // v8 = peer * 4
            0x7C00_0000 | 0xC1 << 17 | 1 << 9 | 261, // v_cmp_lt_u32 vcc, v5, v1
            0xBE8C_246A,                             // s_and_saveexec_b64 s[12:13], vcc
            0xD834_0000,
            0x0000_0706, // ds_write_b32 v6, v7
            0xD8D8_0000,
            0x0900_0008,                              // ds_read_b32 v9, v8
            0xBF8C_C07F,                              // s_waitcnt lgkmcnt(0)
            0xBEFE_040C,                              // s_mov_b64 exec, s[12:13]
            0x7C00_0000 | 0xC5 << 17 | 10 << 9 | 265, // v_cmp_ne_u32 vcc, v9, v10
            0xBE90_106A,                              // s_bcnt1_i32_b64 s16, vcc
            0x7E00_0210,                              // v_mov_b32 v0, s16
        ]);
        let native = compute(&body, 256);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
        let shader = paired(&native, &p);
        let names = dxil_names(&shader.dxil);
        assert!(
            names.iter().any(|n| n == "lds"),
            "paired single-wave shader with masked peer exchanges must keep group memory: {names:?}"
        );
    }
}

/// Two returning LDS counter atomics in straight-line code (as in CS_Visibility,
/// `369cbe906ea72764`, which assigns emitter sort-key prefixes and sorted-buffer base
/// offsets on separate LDS dwords). Two 32-lane host waves race independently at each
/// atomic and can interleave in different orders, so the single console wave must pair.
#[test]
fn multiple_returning_lds_counter_atomics_take_lane_pairs() {
    let body = [
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x4A0C_0181, // v_add_nc_u32 v6, 1, v0
        0xD880_0008,
        0x0700_0005, // ds_add_rtn_u32 v7, v5, v0 offset:8
        0xD880_000C,
        0x0800_0605, // ds_add_rtn_u32 v8, v5, v6 offset:12
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x4A00_1107, // v_add_nc_u32 v0, v7, v8
    ];
    let native = compute(&body, 64);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("IO");
    with_test_host_wave(32, || {
        let split = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("split lowering");
        assert!(!split.loop_barriers);
        assert!(split.split_lds_atomics);
        assert!(split.group_barriers > 0);
        let emitted = super::emit(&EMPTY, &native, &p, &st, &io, &res).expect("emit");
        assert_ne!(emitted.dxil, split.dxil);
        assert_eq!(emitted, paired(&native, &p));
    });
    with_test_host_wave(64, || {
        let wave64 = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("wave64 lowering");
        assert!(!wave64.split_lds_atomics);
        assert_eq!(wave64.wave_size, Some(64));
    });
}

#[test]
fn single_returning_lds_counter_atomic_keeps_two_host_waves() {
    let body = [
        0x7E0A_0280, // v_mov_b32 v5, 0
        0xD880_0008,
        0x0700_0005, // ds_add_rtn_u32 v7, v5, v0 offset:8
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x7E00_0307, // v_mov_b32 v0, v7
    ];
    let native = compute(&body, 64);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("IR");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("IO");
    with_test_host_wave(32, || {
        let split = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("split lowering");
        assert!(!split.loop_barriers);
        assert!(!split.split_lds_atomics);
        assert_eq!(split.wave_size, Some(32));
        let emitted = super::emit(&EMPTY, &native, &p, &st, &io, &res).expect("emit");
        assert_eq!(emitted.dxil, split.dxil);
    });
}

/// Single-wave (64-thread) and multi-wave (256-thread, 0 LDS) compute shaders with a wave
/// ballot lowered via `lane_pairs` emit clean Wave32 DXIL containers (zero barriers for a
/// single wave; one prologue ticket-counter barrier for multi-wave groups).
#[test]
fn lane_pairs_rewrites_wave64_compute_with_ballot_to_wave32() {
    let body = [
        0x7C00_0000 | 0xC1 << 17 | 1 << 9 | 256, // v_cmp_lt_u32 vcc, v0, v1
        0xBE90_106A,                             // s_bcnt1_i32_b64 s16, vcc
        0x7E00_0210,                             // v_mov_b32 v0, s16
    ];
    let single = compute_threads(&body, 0, [64, 1, 1]);
    let p_single = ir::build(&single.code, single.wave64, single.vgprs).expect("IR");
    let s_single = paired(&single, &p_single);
    let b_single = super::bitcode::census::barrier_modes(&s_single.dxil).unwrap_or_default();
    assert!(
        b_single.is_empty(),
        "single-wave zero-LDS lane pairs must emit no barriers: {b_single:?}"
    );

    let multi = compute_threads(&body, 0, [16, 16, 1]);
    let p_multi = ir::build(&multi.code, multi.wave64, multi.vgprs).expect("IR");
    let s_multi = paired(&multi, &p_multi);
    let b_multi = super::bitcode::census::barrier_modes(&s_multi.dxil).unwrap_or_default();
    assert_eq!(
        b_multi.len(),
        1,
        "multi-wave zero-LDS lane pairs emits only the single prologue ticket-counter barrier: {b_multi:?}"
    );
}
