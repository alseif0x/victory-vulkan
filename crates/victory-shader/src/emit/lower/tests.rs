use super::{Lowered, Numeric, Parts, buffer_format, code_table_start, half_shift, lower};
use super::super::bitcode::pred;
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, spill, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

thread_local! {
    pub(super) static INSPECT_OFFSETS: std::cell::Cell<Option<fn(&super::super::bitcode::Module)>> =
        const { std::cell::Cell::new(None) };
}


/// A program's constant table starts after its instructions, unless a
/// load at a fixed offset reads below that.
#[test]
fn the_code_table_starts_after_the_instructions() {
    // s_nop 0, s_endpgm, then 1,000 dwords of constants.
    let mut words = vec![0xBF80_0000, S_ENDPGM];
    words.extend(0..1000u32);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 256).unwrap();
    let at = |offset: u32, dynamic: bool| resource::Address {
        param: resource::CODE,
        offset,
        dynamic: dynamic.then_some(ir::Value(0)),
        dynamic2: None,
    };
    let (computed, fixed_after, fixed_inside) = (at(0, true), at(12, false), at(4, false));
    // A load at a computed offset from the code's start: the table is
    // the constants only, not the whole program.
    assert_eq!(code_table_start(&p, &[&computed], 0), 8);
    assert_eq!(code_table_start(&p, &[&computed, &fixed_after], 0), 8);
    // A load at a fixed offset inside the instructions keeps the start.
    assert_eq!(code_table_start(&p, &[&computed, &fixed_inside], 0), 0);
    // Loads past the instructions only: from the lowest of them.
    assert_eq!(code_table_start(&p, &[&fixed_after], 12), 12);
}

/// A 128-thread group whose divergent region both reads and writes LDS. With that branch
/// taken by both halves of a wave, the program lowers to wave 32 and the LDS sites meet
/// per wave. Without the branch marked, no meet is emitted in the divergent block.
#[test]
fn half_meet_orders_a_128_thread_lds_region() {
    let words = [
        0x7E02_0281, // v_mov_b32 v1, 1
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0004, // s_cbranch_execz past the LDS pair
        0x36 << 26 | 0x0D << 18, // ds_write_b32
        1 << 8 | 1,
        0x36 << 26 | 0x36 << 18, // ds_read_b32
        2 << 24 | 1,
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        S_ENDPGM,
    ];
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Constants,
            table_offset_dwords: 0,
            sgprs: 2,
            base_register: 0,
            user_data: 0,
            slot: 0,
        }],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15 | 2 << 1,
            threads: [128, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, true, 16).unwrap();
    let lds_blocks: Vec<usize> = p
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, b)| {
            b.insts.iter().any(|i| i.name() == "ds_write_b32" || i.name() == "ds_read_b32")
        })
        .map(|(i, _)| i)
        .collect();
    assert!(!lds_blocks.is_empty(), "the LDS pair did not decode");
    let branch = p
        .blocks
        .iter()
        .position(|b| b.insts.iter().any(|i| i.name() == "s_cbranch_execz"))
        .unwrap();
    let mut wide = crate::structure::Set::default();
    wide.insert(branch);
    let st = structure::structure_wide(&p, &wide).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let was = super::TEST_HOST_WAVE.replace(Some(32));
    let lowered = super::with_half_meets(|| {
        lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
    });
    super::TEST_HOST_WAVE.set(was);
    let lowered = lowered.expect("wave 32 with a per-wave meet");
    assert_eq!(lowered.wave_size, Some(32));
    assert!(lowered.half_meets >= 1, "the LDS region did not meet per wave");
    assert!(lowered.group_barriers >= 1, "the entry lost its group barrier");
    for b in &lds_blocks {
        assert!(
            !lowered.group_sync_blocks.contains(b),
            "a group barrier landed inside the divergent LDS block {b}"
        );
    }
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let was = super::TEST_HOST_WAVE.replace(Some(32));
    let plain = super::with_half_meets(|| {
        lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        })
    });
    super::TEST_HOST_WAVE.set(was);
    match plain {
        Ok(l) => assert_eq!(l.half_meets, 0, "a meet was emitted where a half may not arrive"),
        Err(e) => {
            let crate::ShaderError::Unsupported { what, .. } = e else {
                panic!("unexpected {e}");
            };
            assert!(
                what == "a half-meet where not every lane runs"
                    || what == "no wave32 lowering for this wave64 program"
                    || what.ends_with("where not every lane runs"),
                "unexpected refusal: {what}"
            );
        }
    }
}

#[test]
fn whole_wave_sections_reject_side_effects() {
    let save = 0xBE86_3DC1; // s_or_saveexec_b32 s6, -1
    let restore = 0xBEFE_0306; // s_mov_b32 exec_lo, s6
    let barrier = [0xBF8A_0000]; // s_barrier
    let store = [0xE070_0000, 0x8002_0000]; // buffer_store_dword v0, off, s[8:11], 0
    let mov = 0x7E00_0301; // v_mov_b32 v0, v1
    let load_lds = [0xE031_0000, 0x8002_0000]; // buffer_load_dword to LDS

    for effect in [barrier.as_slice(), store.as_slice()] {
        let outside = [&[mov, save, restore], effect].concat();
        lowers_valu(&outside).unwrap();

        let inside = [&[mov, save], effect, &[restore]].concat();
        let error = lowers_valu(&inside).expect_err("the translator cannot preserve this effect");
        assert!(
            matches!(
                error,
                crate::ShaderError::Unsupported {
                    offset: 36,
                    what: "a side effect in a whole-wave section",
                }
            ),
            "{error}"
        );
    }
    assert!(matches!(
        lowers_valu(&[mov, save, load_lds[0], load_lds[1], restore]),
        Err(crate::ShaderError::Unsupported {
            offset: 36,
            what: "a side effect in a whole-wave section",
        })
    ));
}

#[test]
fn global_loads_into_lds_are_side_effects() {
    let words: [u32; 8] = [
        0x7E04_0280, // v_mov_b32 v2, 0
        0xBE84_0380, // s_mov_b32 s4, 0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xBE86_3DC1, // s_or_saveexec_b32 s6, -1
        0xDC30_A400,
        0x0004_0002, // global_load_dword v2, s[4:5] inst_offset:1024 lds
        0xBEFE_0306, // s_mov_b32 exec_lo, s6
        S_ENDPGM,
    ];
    let code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let program = crate::ir::build(&code, false, 256).unwrap();
    let load = &program.blocks[0].insts[4];
    assert!(matches!(load.fields, crate::gfx10::Fields::Flat { lds: true, .. }));
    assert!(super::whole_wave_side_effect(load));
}

#[test]
fn packed_pixel_inputs_find_their_second_row() {
    use super::super::container::SigElement;
    use super::half_input_partners;
    use crate::native::{PsInput, Usage};
    let entry = |row, row2, pack2| PsInput {
        usage: Usage::Generic,
        row,
        mask: 0xF,
        attr: row,
        flat: false,
        fp16: true,
        pack2,
        row2,
    };
    let element = |row| SigElement {
        name: "TEXCOORD".into(),
        index: row,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: true,
    };
    // Rows 0 and 3 pack and leave their second row out; 5 names its
    // own (6). Unnamed 16-bit rows: 1, 4, 6, 7.
    let io = StageIo::Ps {
        inputs: vec![entry(0, 0, true), entry(3, 3, true), entry(5, 6, true)],
        input_addr: 0,
        db_shader_control: 0,
        patches: vec![],
    };
    let sig: Vec<_> = [0, 1, 3, 4, 5, 6, 7].map(element).into();
    let p = half_input_partners(&io, &sig);
    assert_eq!(p.get(&0), Some(&1));
    assert_eq!(p.get(&3), Some(&4));
    assert_eq!(p.get(&5), None);
}

/// The packed pedestrian layouts of the title: an element
/// behind another one in its register follows in the first parameter
/// with a dword left, and is not a half of its register's row.
#[test]
fn packed_elements_behind_another_take_the_first_free_dword() {
    use super::super::container::SigElement;
    use super::packed_half;
    let element = |index, row, col, cols| SigElement {
        name: "TEXCOORD".into(),
        index,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col,
        cols,
        usage: 0,
        half: true,
    };
    // MS_VS_PedTransformPreSkinD_Packed 005fe88ec1bdc0c7 and its pixel
    // shader 93667197d3d05e1c: TEXCOORD6 is one value at register 4
    // column 3; parameter 3 (rows 6 and 7) carries it in dword 3.
    let sig = vec![
        element(1, 2, 0, 4),
        element(2, 3, 0, 4),
        element(4, 4, 0, 3),
        element(6, 4, 3, 1),
        element(3, 5, 0, 4),
        element(5, 6, 0, 4),
        element(7, 7, 0, 2),
        element(9, 9, 0, 3),
        element(11, 10, 0, 3),
        element(15, 12, 0, 4),
    ];
    let packs = [
        (2, Some(3)),
        (4, Some(5)),
        (6, Some(7)),
        (9, Some(10)),
        (12, None),
    ];
    let at = |a, h| packed_half(&sig, &packs, a, h);
    // Parameter 2: TEXCOORD4's three values, a zero half, TEXCOORD3.
    assert_eq!(at(4, 2), Some((4, 2)));
    assert_eq!(at(4, 3), None);
    assert_eq!(at(4, 4), Some((5, 0)));
    assert_eq!(at(4, 7), Some((5, 3)));
    // Parameter 3: TEXCOORD5, TEXCOORD7, then TEXCOORD6 alone.
    assert_eq!(at(6, 3), Some((6, 3)));
    assert_eq!(at(6, 5), Some((7, 1)));
    assert_eq!(at(6, 6), Some((4, 3)));
    assert_eq!(at(6, 7), None);
    // Parameters without such an element are as before.
    assert_eq!(at(9, 3), None);
    assert_eq!(at(9, 4), Some((10, 0)));
    assert_eq!(at(12, 3), Some((12, 3)));
    assert_eq!(at(12, 4), None);
    // The common layout (29805d23a495cdf8): TEXCOORD7 is two values at
    // register 1 columns 2-3; parameter 0 is TEXCOORD0, TEXCOORD1,
    // TEXCOORD7.
    let sig = vec![
        element(0, 1, 0, 2),
        element(7, 1, 2, 2),
        element(1, 2, 0, 4),
        element(2, 3, 0, 4),
        element(4, 4, 0, 3),
    ];
    let packs = [(3, Some(4)), (1, Some(2))];
    let at = |a, h| packed_half(&sig, &packs, a, h);
    assert_eq!(at(1, 1), Some((1, 1)));
    assert_eq!(at(1, 2), Some((2, 0)));
    assert_eq!(at(1, 5), Some((2, 3)));
    assert_eq!(at(1, 6), Some((1, 2)));
    assert_eq!(at(1, 7), Some((1, 3)));
    assert_eq!(at(3, 6), Some((4, 2)));
    assert_eq!(at(3, 7), None);
    // A row no element holds gives nothing, as before.
    assert_eq!(packed_half(&sig, &[(8, None)], 8, 0), None);
}

/// Whether a synthetic compute program translates with these input registers.
fn lowers(words: &[u32], rsrc2: u32) -> Result<(), crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
    .map(|_| ())
}

/// Lowers a compute program with the root parameters `layout` (in user
/// SGPRs from s0 on) and the used resources `used`.
fn lower_with(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
) -> Result<Lowered, crate::ShaderError> {
    lower_wave(words, layout, used, false)
}

/// [`lower_with`] in wave64 if `wave64`.
fn lower_wave(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    wave64: bool,
) -> Result<Lowered, crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sgprs: u32 = layout.iter().map(|p| p.sgprs).sum();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 256,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            // The layout's user SGPRs (at least two), 512 bytes of LDS.
            rsrc2: 1 << 15 | sgprs.max(2) << 1,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, wave64, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
}

/// Lowers a compute program that reads a root UAV descriptor from the
/// spilled user-data table and indexes it with the lane's v0. The
/// descriptor's dword 2 is `records`, dword 3 is `word3`; `idxen` selects
/// the index-only form rather than an offset-only one.
fn lower_spilled_root_buffer(
    records: u32,
    word3: u32,
    idxen: bool,
) -> Result<Lowered, crate::ShaderError> {
    let words = vec![
        0x8703_FF01,
        0x0000_00FF, // s_and_b32 s3, s1, 0xff
        0xBE82_0300, // s_mov_b32 s2, s0
        0xF404_0001,
        0xFA00_0000, // s_load_dwordx2 s[0:1], s[2:3], 0
        0xBE80_03FF | 18 << 16,
        records, // s_mov_b32 s18, records
        0xBE80_03FF | 19 << 16,
        word3, // s_mov_b32 s19, word3
        if idxen { 0xE030_2000 } else { 0xE030_1000 },
        0x8004_0100, // buffer_load_dword v1, v0, s[16:19], idxen or offen
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![RootParam {
            sgprs: 2,
            ..root(RootType::Descriptor, 16, 0)
        }],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 16,
            slot: 0,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15 | 2 << 1 | 1 << 7,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = spill::build(&native)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
}

fn iult_count(l: &Lowered) -> usize {
    l.cmp_preds.iter().filter(|&&p| p == pred::IULT).count()
}

#[test]
fn oob_select_one_checks_only_indexed_elements_past_num_records() {
    let oob_select_one = 1 << 28;
    let checked = lower_spilled_root_buffer(4, oob_select_one, true).unwrap();
    let other_mode = lower_spilled_root_buffer(4, 0, true).unwrap();
    let offset_only = lower_spilled_root_buffer(4, oob_select_one, false).unwrap();
    assert_eq!(
        iult_count(&checked),
        iult_count(&other_mode) + 1,
        "OOB_SELECT 1 idxen adds the element check"
    );
    assert_eq!(
        iult_count(&checked),
        iult_count(&offset_only) + 1,
        "an offset-only access has no element to check"
    );
    // The out-of-range address and its high half are replaced with zero.
    assert_eq!(checked.selects, other_mode.selects + 2);
    assert_eq!(checked.selects, offset_only.selects + 2);
}

/// Root parameter `slot` in user SGPRs from `user_data` on.
fn root(root: RootType, user_data: u8, slot: u8) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: if root == RootType::Descriptor { 2 } else { 1 },
        base_register: 0,
        user_data,
        slot,
    }
}

#[test]
fn scalar_table_load_uses_the_base_index_and_computed_soffset() {
    // User data: table byte base 160, base index 2, soffset index 3.
    INSPECT_OFFSETS.set(Some(|m| {
        let slots: Vec<_> = m
            .call_args("dx.op.createHandleFromHeap")
            .map(|args| m.address_value(args[1], &[160, 2, 3]))
            .collect();
        // The loads' handle, and since #559 the size query's own one at the same index.
        assert!(!slots.is_empty());
        assert!(slots.iter().all(|&s| s == Some((160 + (2 << 5) + (3 << 5) + 32) >> 5)), "{slots:?}");
    }));
    lower_with(
        &resource::tests::TWO_TERM_TABLE_LOAD,
        vec![
            root(RootType::Table, 0, 0),
            RootParam {
                sgprs: 2,
                ..root(RootType::Constants, 1, 1)
            },
        ],
        vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
    )
    .unwrap();
    assert!(INSPECT_OFFSETS.get().is_none());
}

#[test]
fn global_load_adds_the_root_view_index_and_computed_vgpr_offset() {
    let words = [
        0x8F06_8202, // s_lshl_b32 s6, s2, 2
        0x8004_0600, // s_add_u32 s4, s0, s6
        0x8205_8001, // s_addc_u32 s5, s1, 0
        0x7E02_0203, // v_mov_b32 v1, s3
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
        0xDC30_800C,
        0x0204_0001, // global_load_dword v2, v1, s[4:5] offset:12
        0xD834_0000,
        0x0000_0200, // ds_write_b32 v0, v2
        S_ENDPGM,
    ];
    INSPECT_OFFSETS.set(Some(|m| {
        let bytes: Vec<_> = m
            .call_args("dx.op.rawBufferLoad.f32")
            .map(|args| m.address_value(args[2], &[0, 0, 7, 11]))
            .collect();
        assert_eq!(bytes, [Some((7 << 2) + (11 << 2) + 12)]);
    }));
    let lowered = lower_with(
        &words,
        vec![
            root(RootType::Descriptor, 0, 0),
            RootParam {
                sgprs: 2,
                ..root(RootType::Constants, 2, 1)
            },
        ],
        vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Descriptor,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }],
    )
    .unwrap();
    assert_eq!(lowered.root_srvs, [0]);
    assert!(INSPECT_OFFSETS.get().is_none());
}

/// Lowers a one-thread compute program that copies four root constants
/// (s0..s3) into v1..v4, runs `body`, and stores v0 to a raw buffer from a
/// descriptor table, so the vector instructions in `body` have an effect.
fn lowers_valu(body: &[u32]) -> Result<(), crate::ShaderError> {
    lower_valu(body).map(|_| ())
}

fn lower_valu(body: &[u32]) -> Result<Lowered, crate::ShaderError> {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xFA00_0000,
    ];
    // v_mov_b32 v1..v4, s0..s3
    words.extend((0..4u32).map(|i| 0x7E00_0200 | (i + 1) << 17 | i));
    words.extend_from_slice(body);
    words.extend_from_slice(&[
        0xE070_0000, // buffer_store_dword v0, off, s[8:11], 0
        0x8002_0000,
        S_ENDPGM,
    ]);
    let constants = RootParam {
        sgprs: 4,
        ..root(RootType::Constants, 0, 0)
    };
    let buffer = UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    lower_with(
        &words,
        vec![constants, root(RootType::Table, 4, 1)],
        vec![buffer],
    )
}

#[test]
fn whole_wave_round_mode_changes_the_later_conversion() {
    let save = 0xBE86_3DC1;
    let restore = 0xBEFE_0306;
    let convert = 0x7E00_1501; // v_cvt_f16_f32 v0, v1
    let rtz = 0xBFA4_000C;
    let nearest = 0xBFA4_0000;
    let toward_zero = lower_valu(&[save, rtz, restore, convert]).unwrap().dxil;
    let round_to_nearest = lower_valu(&[save, nearest, restore, convert]).unwrap().dxil;
    assert_ne!(toward_zero, round_to_nearest);
}

#[test]
fn the_24_bit_multiplies_lower_both_halves() {
    // VOP2 `op v0, v1, v2`: v_mul_i32_i24 and v_mul_u32_u24 (the low
    // dword) and v_mul_hi_i32_i24 and v_mul_hi_u32_u24 (the high one).
    for op in [0x09u32, 0x0A, 0x0B, 0x0C] {
        let word = op << 25 | 2 << 9 | 0x101;
        lowers_valu(&[word]).unwrap_or_else(|e| panic!("VOP2 {op:#x}: {e}"));
    }
}

#[test]
fn buffer_cache_invalidations_lower_as_no_ops() {
    // MUBUF opcode 0x071/0x072 with no data operand: the title asks the
    // host to invalidate its cached view of a buffer.
    assert!(lowers(&[0xE1C4_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl0_inv");
    assert!(lowers(&[0xE1C8_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl1_inv");
}

#[test]
fn sums_of_absolute_differences_lower() {
    // VOP3 `op v0, v1, v2, v3`: v_sad_u8, v_sad_hi_u8, v_sad_u16,
    // v_sad_u32 and v_msad_u8.
    for op in [0x15Au32, 0x15B, 0x15C, 0x15D, 0x171] {
        let words = [0xD400_0000 | op << 16, 0x101 | 0x102 << 9 | 0x103 << 18];
        lowers_valu(&words).unwrap_or_else(|e| panic!("VOP3 {op:#x}: {e}"));
    }
}

#[test]
fn a_scalar_carry_chain_reaches_the_select() {
    // The high dword of a 64-bit add or subtract, then a select on the
    // carry (borrow) the high half leaves in SCC, and a branch on it
    // (only code with an effect needs its operands).
    let add = [
        0xBE80_03C1, // s_mov_b32 s0, -1
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8000_8100, // s_add_u32 s0, s0, 1
        0x8201_8001, // s_addc_u32 s1, s1, 0
        0x8502_0001, // s_cselect_b32 s2, s1, s0
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];
    let sub = [
        0xBE80_0380, // s_mov_b32 s0, 0
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8080_8100, // s_sub_u32 s0, s0, 1
        0x8281_8001, // s_subb_u32 s1, s1, 0
        0x8502_0001, // s_cselect_b32 s2, s1, s0
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];

    for words in [add, sub] {
        lowers(&words, 0).unwrap();
    }
}

fn perm_features(selector: u32) -> u64 {
    // Synthetic compute shader:
    // v0 is the thread ID and can supply a dynamic selector.
    // Store the result in LDS to keep the permutation live.
    let words = [
        0x7E02_02FFu32,
        0x817F_34AB,
        0x7E04_02FF,
        0xFE01_56CD,
        0xD744_0003,
        257 | (258 << 9) | (selector << 18),
        0x3408_0082,
        0xD834_0000,
        0x0000_0304,
        S_ENDPGM,
    ];

    let code: Vec<u8> = words.iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15,
            threads: [64, 1, 1],
        }),
        code,
    };

    let p = ir::build(&native.code, false, 256).unwrap();

    assert!(p.blocks.iter()
        .flat_map(|b| &b.insts)
        .any(|i| i.name() == "v_perm_b32"));

    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();

    let io = io::raise(&p, &native).unwrap();

    let emitted = lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    }).unwrap();

    let container =
        crate::Container::parse(&emitted.dxil).unwrap();

    let features =
        container.part(crate::FourCC::SFI0).unwrap();

    u64::from_le_bytes(features.data.try_into().unwrap())
}

#[test]
fn perm_constant_selector_needs_no_int64() {
    assert_eq!(perm_features(128) & 0x8000, 0);
}

#[test]
fn perm_dynamic_selector_needs_no_int64() {
    assert_eq!(
        perm_features(256) & 0x8000,
        0,
        "dynamic v_perm_b32 must not require INT64"
    );
}

#[test]
fn a_descriptor_selected_by_scc_picks_its_heap_index() {
    // Two buffer descriptors loaded from the table at s0, one picked by
    // a root constant (s1) with s_cselect_b64 per half, and loaded
    // through by index and stored to LDS so the load is needed.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
        0xF408_0302,
        0xFA00_0010, // s_load_dwordx4 s[12:15], s[4:5], 0x10
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0x8590_0C08, // s_cselect_b64 s[16:17], s[8:9], s[12:13]
        0x8592_0E0A, // s_cselect_b64 s[18:19], s[10:11], s[14:15]
        0xE030_2000,
        0x8004_0100, // buffer_load_dword v1, v0, s[16:19], 0 idxen
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let layout = || vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
    // Both are structured buffers of dwords in the table's range.
    let used = || {
        vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }]
    };
    lower_with(&words, layout(), used()).unwrap();
}

/// Tables of 2D textures at s0 and samplers at s1.
fn texture_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
    let range = |kind, user_data, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: if kind == ResourceType::Sampler { 4 } else { 8 },
        user_data,
        slot,
    };
    (
        vec![root(RootType::Table, 0, 0), root(RootType::Table, 1, 1)],
        vec![
            range(ResourceType::Srv, 0, 0),
            range(ResourceType::Sampler, 1, 1),
        ],
    )
}

#[test]
fn waterfall_loops_over_per_lane_descriptors_sample_with_each_lanes_own() {
    use crate::resource::tests::{
        WATERFALL_FETCHED_WAVE32, WATERFALL_FETCHED_WAVE64, WATERFALL_PICKED_WAVE32,
    };
    for (words, wave64) in [
        (WATERFALL_FETCHED_WAVE32, false),
        (WATERFALL_FETCHED_WAVE64, true),
        (WATERFALL_PICKED_WAVE32, false),
    ] {
        let (layout, used) = texture_tables();
        let l = lower_wave(words, layout, used, wave64).unwrap();
        // The loop's reads of the first lane became each lane's own
        // dwords: no wave operation is left.
        assert_eq!(l.nonuniform_handles, 1);
        assert!(!l.wave_ops);
    }
}

/// [`texture_tables`] with a raw buffer UAV at dword 16 of the first.
pub(crate) fn texture_and_uav_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
    let (layout, mut used) = texture_tables();
    used.push(UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 16,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
    });
    (layout, used)
}

#[test]
fn waterfall_loops_over_descriptors_joined_per_lane_sample_with_each_lanes_own() {
    use crate::resource::tests::{WATERFALL_JOINED_MIXED_WAVE32, WATERFALL_JOINED_WAVE32};
    for words in [WATERFALL_JOINED_WAVE32, WATERFALL_JOINED_MIXED_WAVE32] {
        let (layout, used) = texture_and_uav_tables();
        let l = lower_wave(words, layout, used, false).unwrap();
        // One image handle, from the join's per-lane heap index.
        assert_eq!(l.nonuniform_handles, 1);
        assert!(!l.wave_ops);
    }
}

#[test]
fn scalar_bit_tests_lower() {
    // Each tests one bit of a constant into SCC and branches on it (only
    // code with an effect needs its operands).
    let tail = [
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE84_0380, // s_mov_b32 s4, 0
        S_ENDPGM,
    ];
    let bit_tests: [&[u32]; 4] = [
        &[0xBE81_0387, 0xBF0C_8301], // s_mov_b32 s1, 7; s_bitcmp0_b32 s1, 3
        &[0xBE81_0387, 0xBF0D_8301], // s_mov_b32 s1, 7; s_bitcmp1_b32 s1, 3
        &[
            0xBE80_0387, // s_mov_b32 s0, 7
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBF0E_8300, // s_bitcmp0_b64 s[0:1], 3
        ],
        &[
            0xBE80_0387, // s_mov_b32 s0, 7
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBF0F_8300, // s_bitcmp1_b64 s[0:1], 3
        ],
    ];
    for head in bit_tests {
        let words: Vec<u32> = head.iter().chain(&tail).copied().collect();
        lowers(&words, 0).unwrap();
    }
}

#[test]
#[ignore = "ours marks joins read through joins only with VICTORY_STRICT_JOINS (40 programs stop otherwise)"]
fn a_missing_value_stays_missing_through_two_live_joins() {
    let mut words = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
        0xBF85_0001, // skip the first overwrite
        0xBE86_0380, // s_mov_b32 s6, 0
        0xBF06_8101, // s_cmp_eq_u32 s1, 1 (s1 = group id Y)
        0xBF85_0001, // skip the second overwrite
        0xBE86_0381, // s_mov_b32 s6, 1
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001, // use the result to branch
        0xBE83_0380,
        S_ENDPGM,
    ];
    let group_ids_xy = 3 << 7;
    // Compare to a direct read so future timestamp support works in both cases.
    let refusal = |code: &[u32]| match lowers(code, group_ids_xy) {
        Ok(()) => None,
        Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
        Err(error) => panic!("{error}"),
    };
    let direct = [&words[..2], &words[8..]].concat();
    assert_eq!(refusal(&words), refusal(&direct));
    words[8] = 0xBF07_8000; // read the group id instead; the timestamp is dead
    lowers(&words, group_ids_xy).expect("dead timestamp");
}

#[test]
fn buffer_formats_by_number() {
    // The numbers the disassembler names 8_8_8_8_UNORM, 16_16_SNORM,
    // 2_10_10_10_UNORM, 16_FLOAT, 32_32_32_32_FLOAT.
    assert_eq!(buffer_format(56), Some((&[8, 8, 8, 8][..], Numeric::Unorm)));
    assert_eq!(buffer_format(24), Some((&[16, 16][..], Numeric::Snorm)));
    assert_eq!(
        buffer_format(50),
        Some((&[10, 10, 10, 2][..], Numeric::Unorm))
    );
    assert_eq!(buffer_format(13), Some((&[16][..], Numeric::Float)));
    assert_eq!(
        buffer_format(77),
        Some((&[32, 32, 32, 32][..], Numeric::Float))
    );
    // Invalid, past the table.
    assert_eq!(buffer_format(0), None);
    assert_eq!(buffer_format(78), None);
}

#[test]
fn packed_buffer_formats_by_number() {
    // LLVM's `UfmtGFX10`: 10_11_11 is 30-36, 11_11_10 37-43,
    // 10_10_10_2 44-49. Channels from the lowest bits: R11G11B10_FLOAT
    // is 10_11_11 (Mesa), 10_10_10_2 has the 2-bit channel first.
    assert_eq!(buffer_format(30), Some((&[11, 11, 10][..], Numeric::Unorm)));
    assert_eq!(buffer_format(36), Some((&[11, 11, 10][..], Numeric::Float)));
    assert_eq!(buffer_format(37), Some((&[10, 11, 11][..], Numeric::Unorm)));
    assert_eq!(buffer_format(43), Some((&[10, 11, 11][..], Numeric::Float)));
    assert_eq!(
        buffer_format(44),
        Some((&[2, 10, 10, 10][..], Numeric::Unorm))
    );
    assert_eq!(
        buffer_format(45),
        Some((&[2, 10, 10, 10][..], Numeric::Snorm))
    );
    assert_eq!(
        buffer_format(46),
        Some((&[2, 10, 10, 10][..], Numeric::Uscaled))
    );
    assert_eq!(
        buffer_format(47),
        Some((&[2, 10, 10, 10][..], Numeric::Sscaled))
    );
    assert_eq!(
        buffer_format(48),
        Some((&[2, 10, 10, 10][..], Numeric::Uint))
    );
    assert_eq!(
        buffer_format(49),
        Some((&[2, 10, 10, 10][..], Numeric::Sint))
    );
}

/// A half's value (sign, 5-bit exponent biased 15, 10-bit mantissa), as
/// `legacyF16ToF32` widens it.
fn half(h: u32) -> f32 {
    let (s, e, m) = ((h >> 15) & 1, (h >> 10) & 31, h & 1023);
    let v = match e {
        0 => m as f32 * 2f32.powi(-24),
        31 if m == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1024 + m) as f32 * 2f32.powi(e as i32 - 25),
    };
    if s == 1 { -v } else { v }
}

#[test]
fn small_floats_widen_as_halves() {
    // Unsigned 11- and 10-bit floats: a 5-bit exponent biased 15 over a
    // 6- or 5-bit mantissa, no sign; values from the D3D/GL spec.
    let f11 = |x: u32| half(x << half_shift(11));
    let f10 = |x: u32| half(x << half_shift(10));
    assert_eq!(f11(0), 0.0);
    assert_eq!(f11(0x001), 2f32.powi(-20)); // smallest denormal
    assert_eq!(f11(0x03F), 63.0 * 2f32.powi(-20)); // largest denormal
    assert_eq!(f11(0x040), 2f32.powi(-14)); // smallest normal
    assert_eq!(f11(0x3C0), 1.0);
    assert_eq!(f11(0x3E0), 1.5);
    assert_eq!(f11(0x7BF), 65024.0); // largest
    assert_eq!(f11(0x7C0), f32::INFINITY);
    assert!(f11(0x7C1).is_nan());
    assert_eq!(f10(0x001), 2f32.powi(-19));
    assert_eq!(f10(0x020), 2f32.powi(-14));
    assert_eq!(f10(0x1E0), 1.0);
    assert_eq!(f10(0x3DF), 64512.0);
    assert_eq!(f10(0x3E0), f32::INFINITY);
    assert!(f10(0x3FF).is_nan());
    // A 16-bit float is a half already, sign included.
    assert_eq!(half(0xBC00 << half_shift(16)), -1.0);
}

#[test]
fn sdwa_16bit_reserved_dst_unused_is_refused() {
    for dst_sel in [4u32, 5] {
        // v_cvt_i16_f16_sdwa v1, v0 dst_sel:{WORD_0,WORD_1} dst_unused:3 (reserved);
        // ds_write_b32 v0, v1 to keep v1 live.
        let sdwa_ext = (dst_sel << 8) | (3 << 11) | (4 << 16);
        let words = [
            0x7E02_A6F9, // v_cvt_i16_f16 v1, sdwa
            sdwa_ext,
            0xD834_0000,
            0x0000_0100, // ds_write_b32 v0, v1
            S_ENDPGM,
        ];
        let err = lowers(&words, 1 << 15).expect_err("reserved dst_unused must fail");
        assert!(
            matches!(
                err,
                crate::ShaderError::Unsupported {
                    what: "an SDWA destination of a 16-bit operation",
                    ..
                }
            ),
            "unexpected error for dst_sel={dst_sel}: {err}"
        );
    }
}

#[test]
fn divergent_broadcast_quad_read_is_guarded() {
    use super::Lower;

    let words = [
        0x7E02_0281, // v_mov_b32 v1, 1
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0001, // s_cbranch_execz the one-word divergent body
        0x7E04_0282, // v_mov_b32 v2, 1
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        S_ENDPGM,
    ];
    let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code,
    };
    let p = ir::build(&native.code, false, 16).unwrap();
    let st = structure::structure(&p).unwrap();
    let all = super::all_lane_blocks(&st).expect("a structured program");
    let divergent = all.iter().position(|&a| !a).expect("a divergent block");
    let plain = all.iter().position(|&a| a).expect("a full-lane block");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let parts = Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    };
    let bad = crate::structure::Map::default();
    let empty = crate::structure::Set::default();
    let mut l = Lower::new(&parts, &bad, None, &empty, &empty, &empty);
    let ballot = "dx.op.waveActiveBallot";

    // A one-source broadcast in a block not every lane runs takes the guard.
    l.cur_ir = divergent;
    let x = l.s.m.i32(7);
    l.quad_read(x, [1, 1, 1, 1]);
    assert_eq!(l.s.m.call_args(ballot).count(), 1, "the broadcast skipped the guard");

    // The identity fast path in a block every lane runs stays unguarded.
    l.cur_ir = plain;
    let x = l.s.m.i32(7);
    l.quad_read(x, [0, 1, 2, 3]);
    assert_eq!(l.s.m.call_args(ballot).count(), 1, "the identity path added a guard");
}

/// Lowers a pixel program that exports `v0..v3` to render target 0 in
/// compressed form, with `layout` as its root parameters and a
/// 16-bit render target declared as `comp` (9 floats, 5 unsigned
/// integers, 4 signed ones). Gives the refusal's reason, if any.
fn compressed_export(layout: Vec<RootParam>, comp: u8) -> Option<&'static str> {
    use super::super::container::SigElement;
    use crate::native::PsInput;
    // exp mrt0 v0, v1, off, off compr done vm; s_endpgm
    let words = [0xF800_1C0F, 0x0000_0201, S_ENDPGM];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout,
        used: vec![],
        io: StageIo::Ps {
            inputs: Vec::<PsInput>::new(),
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let target = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0,
        half: true,
    };
    let p = ir::build(&native.code, false, 4).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    match lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![target],
        prims: vec![],
        mesh_stride: 0,
    }) {
        Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
        Err(_) => Some("another error"),
        Ok(_) => None,
    }
}

/// A compressed export is taken apart only for a program made from
/// loose pieces: a title's container keeps the refusal, whatever its
/// signature declares.
#[test]
fn a_compressed_export_is_unpacked_only_for_pieces() {
    let ours = |code| RootParam {
        root: RootType::Other(code),
        table_offset_dwords: 0,
        sgprs: 0,
        base_register: 0,
        user_data: 0,
        slot: u8::MAX,
    };
    for comp in [9, 5, 4] {
        assert_eq!(
            compressed_export(vec![], comp),
            Some("a compressed export"),
            "a title's program, comp {comp}"
        );
        // the host's own codes (0x100 range) are not pieces either
        assert_eq!(
            compressed_export(vec![ours(0x101)], comp),
            Some("a compressed export"),
            "a host-computed code, comp {comp}"
        );
        assert_eq!(
            compressed_export(vec![ours(crate::native::VERTEX_BUFFERS + 1)], comp),
            None,
            "a program made from pieces, comp {comp}"
        );
    }
}

/// `s_lshl1_add_u32` to `s_lshl4_add_u32` followed by `s_addc_u32` (which reads SCC) lower.
#[test]
fn shift_and_add_carry_feeds_addc() {
    for op in 0x2E..=0x31u32 {
        lowers_valu(&[
            0x8006_0100 | op << 23, // s_lshl<n>_add_u32 s6, s0, s1
            0x8207_8080,            // s_addc_u32 s7, 0, 0
            0x7E00_0207,            // v_mov_b32 v0, s7
        ])
        .unwrap_or_else(|e| panic!("op {op:#x}: {e}"));
    }
}

/// `s_lshl1_add_u32` to `s_lshl4_add_u32` leave the carry out of the whole sum in SCC,
/// which `s_addc_u32` adds to the high dword of an address.
#[test]
fn shift_and_add_leave_their_carry_in_scc() {
    let mut body = Vec::new();
    for op in 0x2E..=0x31u32 {
        body.extend([
            0x8006_0100 | op << 23, // s_lshl<n>_add_u32 s6, s0, s1
            0x8207_8080,            // s_addc_u32 s7, 0, 0
            0x7E00_0207,            // v_mov_b32 v0, s7
            0xE070_0000,
            0x8002_0000, // buffer_store_dword v0, off, s[8:11], 0
        ]);
    }
    INSPECT_OFFSETS.set(Some(|m| {
        let stored: Vec<_> = m.call_args("dx.op.rawBufferStore.i32").map(|a| a[4]).collect();
        assert_eq!(stored.len(), 5, "one store each, and the one `lower_valu` ends with");
        for (a, b) in [
            (0, 0),
            (1, 2),
            (0x1000_0000, 0),
            (0x2000_0000, 0),
            (0x4000_0000, 0),
            (0x8000_0000, 0),
            (0x7FFF_FFFF, 1),
            (0x7FFF_FFFF, 2),
            (0x0FFF_FFFF, 15),
            (0x0FFF_FFFF, 16),
            (0, u32::MAX),
            (1, u32::MAX),
            (u32::MAX, u32::MAX),
        ] {
            for (shift, &carry) in (1..=4).zip(&stored) {
                let sum = (u64::from(a) << shift) + u64::from(b);
                assert_eq!(
                    m.address_value(carry, &[a, b]),
                    Some(u32::from(sum > u64::from(u32::MAX))),
                    "({a:#x} << {shift}) + {b:#x}"
                );
            }
        }
    }));
    lower_valu(&body).unwrap();
    assert!(INSPECT_OFFSETS.get().is_none());
}

/// The group counter switch is read once per run; a test answers for its own
/// thread alone and the answer goes back after it.
#[test]
fn the_thread_ticket_hook_answers_for_its_thread_and_restores() {
    use super::{ticket_on, with_test_ticket};
    let default = ticket_on();
    assert!(default, "on unless VICTORY_THREAD_TICKET=0");
    assert!(!with_test_ticket(false, ticket_on));
    assert!(with_test_ticket(true, ticket_on));
    // nested: the inner answer, then the outer again
    with_test_ticket(false, || {
        assert!(with_test_ticket(true, ticket_on));
        assert!(!ticket_on());
    });
    assert_eq!(ticket_on(), default);
    // another thread does not see this one's answer
    with_test_ticket(false, || {
        assert!(std::thread::spawn(ticket_on).join().expect("thread"));
    });
}

/// `SLOT_MEMORY` (`USER_MEMORY_BASE + copy_id`) handles are emitted with
/// `bounded = true` so host memory copy views placed past `VIEW_LIMIT`
/// (e.g. Vulkan's `VK_MEMORY_VIEWS_BASE = 1_000_032`) are never clamped to
/// `999_999`, while ordinary title descriptor-table views remain clamped.
#[test]
fn memory_base_handles_are_not_clamped_at_view_heap_limit() {
    use super::super::shader::{SLOT_MEMORY, USER_MEMORY_BASE, with_view_heap_limit};

    with_view_heap_limit(999_999, || {
        // Control: an ordinary title descriptor-table handle IS clamped to 999_999.
        INSPECT_OFFSETS.set(Some(|m| {
            let bounds: Vec<_> = m
                .call_args("dx.op.createHandleFromHeap")
                .map(|args| m.umin_const_bound(args[1]))
                .collect();
            assert!(!bounds.is_empty());
            assert!(
                bounds.iter().all(|&b| b == Some(999_999)),
                "title table handles must remain clamped to VIEW_LIMIT: {bounds:?}"
            );
        }));
        lower_with(
            &resource::tests::TWO_TERM_TABLE_LOAD,
            vec![
                root(RootType::Table, 0, 0),
                RootParam {
                    sgprs: 2,
                    ..root(RootType::Constants, 1, 1)
                },
            ],
            vec![UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
        )
        .unwrap();
        assert!(INSPECT_OFFSETS.get().is_none());

        // Path 1 (`Lower::memory_view`): spilled root UAV accessed via `SLOT_MEMORY`.
        INSPECT_OFFSETS.set(Some(|m| {
            let calls: Vec<_> = m.call_args("dx.op.createHandleFromHeap").collect();
            assert!(!calls.is_empty(), "expected SLOT_MEMORY heap handle");
            for args in calls {
                assert_eq!(
                    m.umin_const_bound(args[1]),
                    None,
                    "USER_MEMORY_BASE handle must not be clamped to VIEW_LIMIT"
                );
            }
        }));
        let spilled = lower_spilled_root_buffer(4, 0, false).unwrap();
        assert!(INSPECT_OFFSETS.get().is_none());
        assert!(spilled.root_srvs.contains(&SLOT_MEMORY));
        assert!(
            spilled
                .user_data
                .iter()
                .any(|u| u.root == RootType::Other(USER_MEMORY_BASE))
        );

        // Path 2 (`Lower::memory_near_words` -> BOTH `memory_view` AND `memory_handle`
        // on a joined `Look` whose `view` is `None`): three VGPR-pair global loads.
        let words = [
            0x7E04_0200, // v_mov_b32 v2, s0
            0x7E06_0201, // v_mov_b32 v3, s1
            0x7E10_0202, // v_mov_b32 v8, s2
            0x7E12_0203, // v_mov_b32 v9, s3
            0xDC30_8000,
            0x047D_0002, // global_load_dword v4, v[2:3], off
            0xDC30_8000,
            0x057D_0008, // global_load_dword v5, v[8:9], off
            0xDC30_8004,
            0x067D_0008, // global_load_dword v6, v[8:9], off offset:4
            0x4A08_0B04, // v_add_nc_u32 v4, v4, v5
            0x4A08_0D04, // v_add_nc_u32 v4, v4, v6
            0xD834_0000,
            0x0000_0400, // ds_write_b32 v0, v4
            S_ENDPGM,
        ];
        INSPECT_OFFSETS.set(Some(|m| {
            let calls: Vec<_> = m.call_args("dx.op.createHandleFromHeap").collect();
            assert!(
                calls.len() >= 3,
                "expected heap handles from both memory_view and memory_handle, got {}",
                calls.len()
            );
            for args in calls {
                assert_eq!(
                    m.umin_const_bound(args[1]),
                    None,
                    "USER_MEMORY_BASE near/reused handle must not be clamped to VIEW_LIMIT"
                );
            }
        }));
        let near = lower_with(
            &words,
            vec![RootParam {
                sgprs: 4,
                ..root(RootType::Constants, 0, 0)
            }],
            vec![],
        )
        .unwrap();
        assert!(INSPECT_OFFSETS.get().is_none());
        assert!(near.root_srvs.contains(&SLOT_MEMORY));
        assert!(
            near.user_data
                .iter()
                .any(|u| u.root == RootType::Other(USER_MEMORY_BASE))
        );
    });
}

/// RDNA2 MUBUF `idxen=1`, `offen=0`, `soffset=0` (const 0 = 0x80).
const fn mubuf_idxen_test(op: u8, vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    [
        0x38 << 26 | (op as u32) << 18 | 1 << 13,
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

/// RDNA2 SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], byte_offset` (soffset = null).
const fn s_load_dwordx4_test(dst: u8, base: u8, byte_offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        (125 << 25) | (byte_offset & 0x1F_FFFF),
    ]
}

/// Typed `d16` UAV loads and stores (`buffer_load_format_d16_*` /
/// `buffer_store_format_d16_*`) branch on `VIEW_INTEGER`/`VIEW_SIGNED` so
/// integer views use typed integer handles (`0x405` uint4 / `0x404` int4) with
/// `bufferLoad.i32`/`bufferStore.i32`, and float/norm views stay on `0x409`
/// (`float4`) with `bufferLoad.f32`/`bufferStore.f32`.
#[test]
fn typed_d16_table_uav_uses_integer_handles_and_i32_ops() {
    use super::super::shader::{SLOT_STRIDES, SLOT_TABLE_STRIDES};

    let mut words = Vec::new();
    words.push(0xBE81_0380); // s_mov_b32 s1, 0
    // s[8:11] = table[0] (src typed UAV), s[12:15] = table[1] (dst typed UAV).
    words.extend_from_slice(&s_load_dwordx4_test(8, 0, 0));
    words.extend_from_slice(&s_load_dwordx4_test(12, 0, 32));
    // buffer_load_format_d16_xyzw v[2:3], v0, s[8:11], 0 idxen (op 0x83)
    words.extend_from_slice(&mubuf_idxen_test(0x83, 2, 0, 8));
    // buffer_store_format_d16_xyzw v[2:3], v0, s[12:15], 0 idxen (op 0x87)
    words.extend_from_slice(&mubuf_idxen_test(0x87, 2, 0, 12));
    // buffer_load_format_d16_x v4, v0, s[8:11], 0 idxen (op 0x80)
    words.extend_from_slice(&mubuf_idxen_test(0x80, 4, 0, 8));
    // buffer_store_format_d16_x v4, v0, s[12:15], 0 idxen (op 0x84)
    words.extend_from_slice(&mubuf_idxen_test(0x84, 4, 0, 12));
    words.push(S_ENDPGM);

    let layout = vec![root(RootType::Table, 0, 0)];
    let used: Vec<UsedResource> = (0..2u32)
        .map(|k| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: k * 8,
            lower_bound: k,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 0,
        })
        .collect();

    INSPECT_OFFSETS.set(Some(|m| {
        let load_i32: Vec<_> = m
            .call_args("dx.op.bufferLoad.i32")
            .map(|a| m.annotate_props(a[1]))
            .collect();
        let load_f32: Vec<_> = m
            .call_args("dx.op.bufferLoad.f32")
            .map(|a| m.annotate_props(a[1]))
            .collect();
        let store_i32: Vec<_> = m
            .call_args("dx.op.bufferStore.i32")
            .map(|a| (m.annotate_props(a[1]), m.int_value(a[8])))
            .collect();
        let store_f32: Vec<_> = m
            .call_args("dx.op.bufferStore.f32")
            .map(|a| (m.annotate_props(a[1]), m.int_value(a[8])))
            .collect();

        // 2 d16 loads -> 2 SINT (0x404) + 2 UINT (0x405) i32 loads, 2 FLOAT (0x409) f32 loads.
        assert_eq!(load_i32.len(), 4, "expected 4 bufferLoad.i32 calls: {load_i32:?}");
        assert_eq!(
            load_i32.iter().filter(|&&p| p == Some((10 | 0x1000, 0x405))).count(),
            2,
            "expected 2 uint4 UAV bufferLoad.i32 calls: {load_i32:?}"
        );
        assert_eq!(
            load_i32.iter().filter(|&&p| p == Some((10 | 0x1000, 0x404))).count(),
            2,
            "expected 2 int4 UAV bufferLoad.i32 calls: {load_i32:?}"
        );
        assert_eq!(
            load_f32,
            vec![Some((10 | 0x1000, 0x409)); 2],
            "bufferLoad.f32 must only use float4 (0x409) handles"
        );

        // 2 d16 stores -> 2 SINT (0x404) + 2 UINT (0x405) i32 stores, 2 FLOAT (0x409) f32 stores, all mask 0xF.
        assert_eq!(store_i32.len(), 4, "expected 4 bufferStore.i32 calls: {store_i32:?}");
        assert_eq!(
            store_i32.iter().filter(|&&p| p == (Some((10 | 0x1000, 0x405)), Some(0xF))).count(),
            2,
            "expected 2 uint4 UAV bufferStore.i32 calls: {store_i32:?}"
        );
        assert_eq!(
            store_i32.iter().filter(|&&p| p == (Some((10 | 0x1000, 0x404)), Some(0xF))).count(),
            2,
            "expected 2 int4 UAV bufferStore.i32 calls: {store_i32:?}"
        );
        assert_eq!(
            store_f32,
            vec![(Some((10 | 0x1000, 0x409)), Some(0xF)); 2],
            "bufferStore.f32 must only use float4 (0x409) handles"
        );
    }));

    let lowered = lower_with(&words, layout, used).expect("lower d16 UAV shader");
    assert!(INSPECT_OFFSETS.get().is_none());
    assert!(lowered.root_srvs.contains(&SLOT_TABLE_STRIDES));
    assert!(!lowered.root_srvs.contains(&SLOT_STRIDES));
}

/// Guarded (narrowed-EXEC) `d16` typed loads and stores across all four widths
/// (`x`, `xy`, `xyz`, `xyzw`) lower cleanly with valid structured CFG and
/// matching integer/float typed handles.
#[test]
fn typed_d16_guarded_all_widths_lower_with_matching_handles() {
    use super::super::shader::SLOT_TABLE_STRIDES;

    let mut words = Vec::new();
    words.push(0xBE81_0380); // s_mov_b32 s1, 0
    words.extend_from_slice(&s_load_dwordx4_test(8, 0, 0));
    words.extend_from_slice(&s_load_dwordx4_test(12, 0, 32));
    // v_cmp_gt_u32 vcc, 4, v0; s_and_saveexec_b32 s16, vcc (narrows EXEC -> lane guard)
    words.push(0x7D88_0084); // v_cmp_gt_u32_e32 vcc_lo, 4, v0
    words.push(0xBE90_3C6A); // s_and_saveexec_b32 s16, vcc_lo
    // d16_x (0x80/0x84), d16_xy (0x81/0x85), d16_xyz (0x82/0x86), d16_xyzw (0x83/0x87)
    for (load_op, store_op) in [(0x80, 0x84), (0x81, 0x85), (0x82, 0x86), (0x83, 0x87)] {
        words.extend_from_slice(&mubuf_idxen_test(load_op, 2, 0, 8));
        words.extend_from_slice(&mubuf_idxen_test(store_op, 2, 0, 12));
    }
    words.push(0xBEFE_0310); // s_mov_b32 exec_lo, s16
    words.push(S_ENDPGM);

    let layout = vec![root(RootType::Table, 0, 0)];
    let used: Vec<UsedResource> = (0..2u32)
        .map(|k| UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: k * 8,
            lower_bound: k,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 0,
        })
        .collect();

    INSPECT_OFFSETS.set(Some(|m| {
        assert_eq!(m.calls_to("bufferLoad.i32"), 8);
        assert_eq!(m.calls_to("bufferLoad.f32"), 4);
        assert_eq!(m.calls_to("bufferStore.i32"), 8);
        assert_eq!(m.calls_to("bufferStore.f32"), 4);
        for a in m.call_args("dx.op.bufferLoad.i32") {
            assert!(matches!(
                m.annotate_props(a[1]),
                Some((0x100A, 0x404)) | Some((0x100A, 0x405))
            ));
        }
        for a in m.call_args("dx.op.bufferStore.i32") {
            assert!(matches!(
                m.annotate_props(a[1]),
                Some((0x100A, 0x404)) | Some((0x100A, 0x405))
            ));
            assert_eq!(m.int_value(a[8]), Some(0xF));
        }
        for a in m.call_args("dx.op.bufferLoad.f32") {
            assert_eq!(m.annotate_props(a[1]), Some((0x100A, 0x409)));
        }
        for a in m.call_args("dx.op.bufferStore.f32") {
            assert_eq!(m.annotate_props(a[1]), Some((0x100A, 0x409)));
            assert_eq!(m.int_value(a[8]), Some(0xF));
        }
    }));
    let lowered = lower_with(&words, layout, used).expect("lower guarded d16 all widths");
    assert!(INSPECT_OFFSETS.get().is_none());
    assert!(lowered.root_srvs.contains(&SLOT_TABLE_STRIDES));
}

/// Typed `d16` SRV loads (both `Table` and `ResourceHeap`) emit SRV integer
/// handles (`(10, 0x405)` / `(10, 0x404)`, without the UAV bit `0x1000`) for
/// `bufferLoad.i32`, and `(10, 0x409)` for `bufferLoad.f32`.
#[test]
fn typed_d16_srv_and_resource_heap_use_matching_typed_handles() {
    use super::super::shader::{SLOT_STRIDES, SLOT_TABLE_STRIDES};

    // Case 1: Table SRV with buffer_load_format_d16_xy (op 0x81) -> raw UAV store.
    let mut table_words = Vec::new();
    table_words.push(0xBE81_0380); // s_mov_b32 s1, 0
    table_words.extend_from_slice(&s_load_dwordx4_test(8, 0, 0));
    table_words.extend_from_slice(&s_load_dwordx4_test(12, 0, 32));
    table_words.extend_from_slice(&mubuf_idxen_test(0x81, 2, 0, 8));
    // buffer_store_dword v2, v0, s[12:15], 0 offen (op 0x1C)
    table_words.extend_from_slice(&[
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | (12u32 >> 2) << 16 | (2u32 << 8),
    ]);
    table_words.push(S_ENDPGM);
    let table_layout = vec![root(RootType::Table, 0, 0)];
    let table_used = vec![
        UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 0,
        },
        UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 8,
            lower_bound: 1,
            stride: 1,
            dwords: 4,
            user_data: 0,
            slot: 0,
        },
    ];
    INSPECT_OFFSETS.set(Some(|m| {
        let mut load_i32: Vec<_> = m
            .call_args("dx.op.bufferLoad.i32")
            .map(|a| m.annotate_props(a[1]))
            .collect();
        load_i32.sort();
        let load_f32: Vec<_> = m
            .call_args("dx.op.bufferLoad.f32")
            .map(|a| m.annotate_props(a[1]))
            .collect();
        assert_eq!(load_i32, vec![Some((10, 0x404)), Some((10, 0x405))]);
        assert_eq!(load_f32, vec![Some((10, 0x409))]);
    }));
    let lowered = lower_with(&table_words, table_layout, table_used).expect("lower table d16 SRV");
    assert!(INSPECT_OFFSETS.get().is_none());
    assert!(lowered.root_srvs.contains(&SLOT_TABLE_STRIDES));
    assert!(!lowered.root_srvs.contains(&SLOT_STRIDES));

    // Case 2: ResourceHeap SRV with buffer_load_format_d16_x (op 0x80) -> LDS write.
    let mut heap_words = Vec::new();
    heap_words.push(0xBE81_0380); // s_mov_b32 s1, 0
    heap_words.extend_from_slice(&s_load_dwordx4_test(8, 0, 0));
    heap_words.extend_from_slice(&mubuf_idxen_test(0x80, 2, 0, 8));
    heap_words.extend_from_slice(&[0xD834_0000, 0x0000_0200]); // ds_write_b32 v0, v2
    heap_words.push(S_ENDPGM);
    let heap_layout = vec![root(RootType::ResourceHeap, 0, 0)];
    INSPECT_OFFSETS.set(Some(|m| {
        let mut load_i32: Vec<_> = m
            .call_args("dx.op.bufferLoad.i32")
            .map(|a| m.annotate_props(a[1]))
            .collect();
        load_i32.sort();
        let load_f32: Vec<_> = m
            .call_args("dx.op.bufferLoad.f32")
            .map(|a| m.annotate_props(a[1]))
            .collect();
        assert_eq!(load_i32, vec![Some((10, 0x404)), Some((10, 0x405))]);
        assert_eq!(load_f32, vec![Some((10, 0x409))]);
    }));
    let lowered = lower_with(&heap_words, heap_layout, vec![]).expect("lower heap d16 SRV");
    assert!(INSPECT_OFFSETS.get().is_none());
    assert!(lowered.root_srvs.contains(&SLOT_STRIDES));
    assert!(!lowered.root_srvs.contains(&SLOT_TABLE_STRIDES));
}

/// Non-`d16` typed loads (`buffer_load_format_x`) keep the single float handle
/// without adding `SLOT_TABLE_STRIDES` or CFG branches.
#[test]
fn typed_non_d16_table_load_stays_on_float_handle_without_strides() {
    use super::super::shader::{SLOT_STRIDES, SLOT_TABLE_STRIDES};

    let mut words = Vec::new();
    words.push(0xBE81_0380); // s_mov_b32 s1, 0
    words.extend_from_slice(&s_load_dwordx4_test(8, 0, 0));
    words.extend_from_slice(&mubuf_idxen_test(0x00, 2, 0, 8)); // buffer_load_format_x
    words.extend_from_slice(&[0xD834_0000, 0x0000_0200]); // ds_write_b32 v0, v2
    words.push(S_ENDPGM);
    let layout = vec![root(RootType::Table, 0, 0)];
    let used = vec![UsedResource {
        kind: ResourceType::Srv,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 0,
        slot: 0,
    }];
    INSPECT_OFFSETS.set(Some(|m| {
        assert_eq!(m.calls_to("bufferLoad.i32"), 0);
        let load_f32: Vec<_> = m
            .call_args("dx.op.bufferLoad.f32")
            .map(|a| m.annotate_props(a[1]))
            .collect();
        assert_eq!(load_f32, vec![Some((10, 0x409))]);
    }));
    let lowered = lower_with(&words, layout, used).expect("lower non-d16 typed SRV");
    assert!(INSPECT_OFFSETS.get().is_none());
    assert!(!lowered.root_srvs.contains(&SLOT_TABLE_STRIDES));
    assert!(!lowered.root_srvs.contains(&SLOT_STRIDES));
}
