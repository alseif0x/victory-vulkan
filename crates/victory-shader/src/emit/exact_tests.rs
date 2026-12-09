//! Programs built from constructed words, translated end to end (the stages
//! `translate_plain` runs after it has picked the console program), for the
//! tests that hold a speed change to the same bytes: the output of every
//! program must be what it was before the change.
//!
//! The corpus has straight runs, uniform and divergent branches and loops,
//! a parked scalar, a wave reduction, group memory and wave64 programs on
//! hosts of 32 and 64 lanes. A program the translator refuses is part of
//! the corpus too: its refusal must read the same.

use crate::dxbc::Container;
use crate::fold::{Asm, Src, int, sgpr, vgpr};
use crate::gfx10::{self, Encoding};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const VCC: u8 = 106;
const EXEC: u8 = 126;

fn op(e: Encoding, name: &str) -> u32 {
    u32::from(gfx10::opcode(e, name).unwrap_or_else(|| panic!("no opcode {name}")))
}

/// Console code being written, with labels for its branches.
#[derive(Default)]
struct Code {
    a: Asm,
    labels: Vec<(&'static str, usize)>,
    jumps: Vec<(usize, &'static str)>,
}

impl Code {
    fn vop2(&mut self, name: &str, d: u8, s0: Src, s1: u8) {
        let (c, lit) = match s0 {
            Src::Code(c) => (u32::from(c), None),
            Src::Lit(l) => (255, Some(l)),
        };
        self.a
            .words
            .push(op(Encoding::Vop2, name) << 25 | u32::from(d) << 17 | u32::from(s1) << 9 | c);
        self.a.words.extend(lit);
    }

    fn vopc(&mut self, name: &str, s0: Src, s1: u8) {
        let Src::Code(c) = s0 else { panic!("literal") };
        self.a.words.push(
            0b011_1110 << 25 | op(Encoding::Vopc, name) << 17 | u32::from(s1) << 9 | u32::from(c),
        );
    }

    /// `buffer_store_dword v<data>, v<addr>, s[8:11], 0 offen offset:<offset>`
    fn store(&mut self, data: u8, addr: u8, offset: u32) {
        self.a
            .words
            .push(0x38 << 26 | op(Encoding::Mubuf, "buffer_store_dword") << 18 | 1 << 12 | offset);
        self.a
            .words
            .push(0x80 << 24 | 2 << 16 | u32::from(data) << 8 | u32::from(addr));
    }

    fn ds(&mut self, name: &str, dst: u8, addr: u8, data: u8) {
        self.a
            .words
            .push(0b11_0110 << 26 | op(Encoding::Ds, name) << 18);
        self.a
            .words
            .push(u32::from(dst) << 24 | u32::from(data) << 8 | u32::from(addr));
    }

    fn label(&mut self, name: &'static str) {
        self.labels.push((name, self.a.words.len()));
    }

    fn branch(&mut self, name: &str, to: &'static str) {
        self.jumps.push((self.a.words.len(), to));
        self.a.sopp(name, 0);
    }

    fn words(mut self) -> Vec<u32> {
        for (at, to) in self.jumps {
            let target = self.labels.iter().find(|l| l.0 == to).expect("label").1;
            let d = target as i64 - at as i64 - 1;
            self.a.words[at] |= u32::from(d as i16 as u16);
        }
        self.a.words
    }
}

/// A compute program of `threads` threads (thread index in v0) with 4 root
/// constants in s0..s3 and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32], wave64: bool, threads: u32, lds: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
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
            rsrc2: 5 << 1 | lds.div_ceil(512) << 15, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// One program of the corpus.
pub(super) struct Case {
    pub name: String,
    pub native: NativeProgram,
    /// The most lanes the host's waves have.
    pub host_wave: u32,
}

/// A run of `n` vector operations on v1..v3 ending in a store.
fn valu_run(n: u32) -> Code {
    let mut c = Code::default();
    c.a.vop1("v_mov_b32", 1, sgpr(0));
    c.a.vop1("v_mov_b32", 2, int(7 + n as i32));
    for k in 0..n {
        let (d, s) = [(1u8, 2u8), (2, 3), (3, 1)][k as usize % 3];
        c.vop2("v_add_nc_u32", d, vgpr(s), 0);
        c.vop2("v_xor_b32", s, Src::Lit(0x1234_5678 ^ k), d);
        c.vop2("v_lshlrev_b32", d, int(1 + (k % 5) as i32), d);
    }
    c.store(1, 0, 0);
    c
}

/// A branch on a scalar compare of two root constants around a run of
/// operations, with the join reading what both ways wrote.
fn uniform_diamond(n: u32) -> Code {
    let mut c = Code::default();
    c.a.sopc("s_cmp_eq_u32", sgpr(0), sgpr(1));
    c.branch("s_cbranch_scc1", "else");
    c.a.vop1("v_mov_b32", 1, int(3));
    for k in 0..n {
        c.vop2("v_add_nc_u32", 1, int(1 + k as i32), 1);
    }
    c.branch("s_branch", "join");
    c.label("else");
    c.a.vop1("v_mov_b32", 1, Src::Lit(0xABCD));
    c.label("join");
    c.vop2("v_add_nc_u32", 1, sgpr(2), 1);
    c.store(1, 0, 0);
    c
}

/// A loop on a scalar counter against a root constant.
fn uniform_loop(n: u32) -> Code {
    let mut c = Code::default();
    c.a.sop1("s_mov_b32", 6, int(0));
    c.a.vop1("v_mov_b32", 1, int(1));
    c.label("top");
    for k in 0..n {
        c.vop2("v_add_nc_u32", 1, int(1 + k as i32), 1);
        c.vop2("v_mul_u32_u24", 1, int(3), 1);
    }
    c.a.sop2("s_add_u32", 6, sgpr(6), int(1));
    c.a.sopc("s_cmp_lt_u32", sgpr(6), sgpr(1));
    c.branch("s_cbranch_scc1", "top");
    c.store(1, 0, 0);
    c
}

/// An `if` on the lane's own condition (threads below s0).
fn divergent_if(wave64: bool, n: u32) -> Code {
    let mut c = Code::default();
    let (save, or) = if wave64 {
        ("s_and_saveexec_b64", "s_or_b64")
    } else {
        ("s_and_saveexec_b32", "s_or_b32")
    };
    c.a.vop1("v_mov_b32", 1, int(5));
    c.vopc("v_cmp_gt_u32", sgpr(0), 0);
    c.a.sop1(save, 12, sgpr(VCC));
    c.branch("s_cbranch_execz", "skip");
    for k in 0..n {
        c.vop2("v_add_nc_u32", 1, int(2 + k as i32), 1);
    }
    c.label("skip");
    c.a.sop2(or, EXEC, sgpr(EXEC), sgpr(12));
    c.store(1, 0, 0);
    c
}

/// A loop each lane leaves at its own count.
fn divergent_loop(wave64: bool) -> Code {
    let mut c = Code::default();
    let (and, mov) = if wave64 {
        ("s_and_b64", "s_mov_b64")
    } else {
        ("s_and_b32", "s_mov_b32")
    };
    c.a.sop1(mov, 12, sgpr(EXEC));
    c.a.vop1("v_mov_b32", 1, int(0));
    c.label("top");
    c.vop2("v_add_nc_u32", 1, int(1), 1);
    c.vopc("v_cmp_gt_u32", sgpr(1), 1);
    c.a.sop2(and, EXEC, sgpr(EXEC), sgpr(VCC));
    c.branch("s_cbranch_execnz", "top");
    c.a.sop1(mov, EXEC, sgpr(12));
    c.store(1, 0, 0);
    c
}

/// A scalar parked in a lane of a spare VGPR and taken back later.
fn parked() -> Code {
    let mut c = Code::default();
    c.a.sop1("s_mov_b32", 20, sgpr(0));
    c.a.vop3("v_writelane_b32", 9, 0, &[sgpr(20), int(0)]);
    c.a.sop1("s_mov_b32", 20, int(0));
    c.a.vop1("v_mov_b32", 1, sgpr(1));
    c.a.vop3("v_readlane_b32", 21, 0, &[vgpr(9), int(0)]);
    c.vop2("v_add_nc_u32", 1, sgpr(21), 1);
    c.store(1, 0, 0);
    c
}

/// A wave64 branch whose saved mask has only its low dword parked in a lane
/// of a spare VGPR and taken back into the same register: two low dwords
/// then share one high dword.
fn parked_low_mask() -> Code {
    let mut c = Code::default();
    c.a.vop1("v_mov_b32", 1, int(5));
    c.vopc("v_cmp_gt_u32", sgpr(0), 0);
    c.a.sop1("s_and_saveexec_b64", 12, sgpr(VCC));
    c.a.vop3("v_writelane_b32", 9, 0, &[sgpr(12), int(0)]);
    c.a.sop1("s_mov_b32", 12, int(0));
    c.a.vop3("v_readlane_b32", 12, 0, &[vgpr(9), int(0)]);
    c.branch("s_cbranch_execz", "skip");
    c.vop2("v_add_nc_u32", 1, int(2), 1);
    c.label("skip");
    c.a.sop2("s_or_b64", EXEC, sgpr(EXEC), sgpr(12));
    c.vop2("v_add_nc_u32", 1, sgpr(13), 1);
    c.store(1, 0, 0);
    c
}

/// A wave reduction inside a branch on the lane's condition.
fn reduction(wave64: bool) -> Code {
    let mut c = Code::default();
    let (save, or) = if wave64 {
        ("s_and_saveexec_b64", "s_or_b64")
    } else {
        ("s_and_saveexec_b32", "s_or_b32")
    };
    c.a.vop1("v_mov_b32", 5, int(1));
    c.vop2("v_lshrrev_b32", 6, int(1), 0);
    c.vop2("v_lshlrev_b32", 7, vgpr(6), 5);
    c.vopc("v_cmp_gt_u32", sgpr(0), 0);
    c.a.sop1(save, 12, sgpr(VCC));
    c.branch("s_cbranch_execz", "skip");
    c.a.words.extend_from_slice(&super::wave::WAVE_OR_V7_TO_S7);
    c.a.vop1("v_mov_b32", 0, sgpr(7));
    c.label("skip");
    c.a.sop2(or, EXEC, sgpr(EXEC), sgpr(12));
    c.store(0, 0, 0);
    c
}

/// Group memory: each thread writes its number, the group waits, each reads
/// it back.
fn group_memory() -> Code {
    let mut c = Code::default();
    c.vop2("v_lshlrev_b32", 1, int(2), 0);
    c.ds("ds_write_b32", 0, 1, 0);
    c.a.sopp("s_waitcnt", 0);
    c.a.sopp("s_barrier", 0);
    c.ds("ds_read_b32", 2, 1, 0);
    c.a.sopp("s_waitcnt", 0);
    c.store(2, 1, 0);
    c
}

/// The corpus: each shape for a console of 32-lane waves on a host of 32,
/// and for one of 64-lane waves on hosts of 64 and of 32.
pub(super) fn corpus() -> Vec<Case> {
    let mut all = Vec::new();
    let mut add = |name: &str, code: Code, wave64: bool, host_wave: u32, lds: u32| {
        let threads = if wave64 { 64 } else { 32 };
        all.push(Case {
            name: format!("{name} wave64={wave64} host={host_wave}"),
            native: native(&code.words(), wave64, threads, lds),
            host_wave,
        });
    };
    for (wave64, host) in [(false, 32), (true, 64), (true, 32)] {
        for n in [1, 6, 24] {
            add(&format!("valu run {n}"), valu_run(n), wave64, host, 0);
            add(&format!("diamond {n}"), uniform_diamond(n), wave64, host, 0);
            add(&format!("loop {n}"), uniform_loop(n), wave64, host, 0);
            add(&format!("if {n}"), divergent_if(wave64, n), wave64, host, 0);
        }
        add("divergent loop", divergent_loop(wave64), wave64, host, 0);
        add("parked scalar", parked(), wave64, host, 0);
        if wave64 {
            add("reduction", reduction(wave64), wave64, host, 0);
            add("parked low mask", parked_low_mask(), wave64, host, 0);
        }
        add("group memory", group_memory(), wave64, host, 256);
    }
    all
}

/// What translating `case` gives: its DXIL and the user data it reads
/// (as bytes), or the refusal as text.
pub(super) fn translate_case(case: &Case) -> Result<(Vec<u8>, Vec<u8>), String> {
    let c = Container {
        digest: [0; 16],
        version: (0, 0),
        parts: Vec::new(),
        raw: &[],
    };
    let native = &case.native;
    let run = || -> Result<(Vec<u8>, Vec<u8>), crate::ShaderError> {
        let p = crate::spill::build(native)?;
        let st = structure::structure(&p);
        let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
        let io = io::raise(&p, native)?;
        let st = st?;
        let shader = super::emit(&c, native, &p, &st, &io, &res)?;
        let user: Vec<u8> = shader
            .user_data
            .iter()
            .flat_map(|u| {
                [
                    u.index.to_le_bytes().as_slice(),
                    &[u.slot],
                    &u.dword.to_le_bytes(),
                ]
                .concat()
            })
            .collect();
        Ok((shader.dxil, user))
    };
    super::with_test_host_wave(case.host_wave, run).map_err(|e| format!("{e:?}"))
}

/// The whole corpus translated: per program its name and output.
pub(super) fn translate_corpus() -> Vec<(String, Result<(Vec<u8>, Vec<u8>), String>)> {
    corpus()
        .iter()
        .map(|c| (c.name.clone(), translate_case(c)))
        .collect()
}

/// The corpus must be worth comparing: all of it must translate.
#[test]
fn the_corpus_translates() {
    let all = translate_corpus();
    let refused: Vec<_> = all
        .iter()
        .filter(|r| r.1.is_err())
        .map(|r| format!("{}: {:?}", r.0, r.1))
        .collect();
    assert!(
        refused.is_empty(),
        "{} of {} refused:\n{}",
        refused.len(),
        all.len(),
        refused.join("\n")
    );
    // for comparing builds by hand (`cargo test -- --nocapture`): one digest of every output
    let mut h = blake3::Hasher::new();
    for (name, out) in &all {
        h.update(name.as_bytes());
        if let Ok((dxil, user)) = out {
            h.update(&(dxil.len() as u64).to_le_bytes());
            h.update(dxil);
            h.update(user);
        }
    }
    eprintln!("corpus digest {}", &h.finalize().to_hex()[..32]);
}

/// A table's starting state changes the order it iterates in; no output may
/// depend on that order.
#[test]
fn the_corpus_translates_to_the_same_bytes_under_any_hash_seed() {
    let base = translate_corpus();
    for seed in [0x9E37_79B9_7F4A_7C15u64, 0xD1B5_4A32_D192_ED03] {
        let other = structure::with_test_seed(seed, translate_corpus);
        assert_eq!(base.len(), other.len());
        for (a, b) in base.iter().zip(&other) {
            assert_eq!(a.0, b.0);
            assert!(a.1 == b.1, "{}: output differs under seed {seed:#x}", a.0);
        }
    }
}

/// A switch read through `env_once!` keeps the value of its first read: the
/// translator reads each switch once per run, not at every use.
#[test]
fn a_switch_is_read_once() {
    fn read() -> Option<String> {
        env_once!("VSHADER_TEST_READ_ONCE").map(|v| v.to_string_lossy().into_owned())
    }
    // SAFETY: no other test or thread reads or writes this variable
    unsafe { std::env::set_var("VSHADER_TEST_READ_ONCE", "first") };
    assert_eq!(read().as_deref(), Some("first"));
    unsafe { std::env::set_var("VSHADER_TEST_READ_ONCE", "second") };
    assert_eq!(read().as_deref(), Some("first"));
    unsafe { std::env::remove_var("VSHADER_TEST_READ_ONCE") };
    assert_eq!(read().as_deref(), Some("first"));
}
