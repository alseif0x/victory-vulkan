//! Per-program rules keyed by hash: what the general forms cannot give a program, and what
//! in its console code justifies the exception.
//!
//! All data tables in `emit/by_hash/*.rs` are parsed per-hash by `crates/victory-gpu/build.rs`
//! (`fingerprint.rs`) into `BY_HASH_RULES` so editing, adding, or removing an entry only
//! invalidates the shader cache key for that specific hash, leaving all untouched shaders warm.

use crate::dxbc::{Container, FourCC};

/// A stretch of one program's GFX10 code replaced before IR construction.
pub(crate) struct Code {
    /// The key: length in bytes and 64-bit FNV-1a of the program's GFX10 code as stored.
    pub len: usize,
    pub fnv: u64,
    /// The bytes replaced, `from..to`: `words`, padded with `s_nop` up to `to`.
    pub from: usize,
    pub to: usize,
    pub words: &'static [u32],
    /// Whether the rule holds on every host, or only on 32-lane hosts (`host_max_wave() == 32`).
    pub every_host: bool,
}

/// The targeted per-program code replacement table.
pub(crate) const CODE: &[Code] = include!("by_hash/code.rs");

const S_NOP: u32 = 0xBF80_0000;

/// The 64-bit FNV-1a of a program's stored GFX10 code: with the code's length, the key of a
/// [`Code`] rule (matches `victory-gpu/src/shader_cache.rs::code_key_fnv1a`).
pub fn code_key(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn code_rules_for(len: usize, fnv: u64) -> impl Iterator<Item = &'static Code> {
    let wave32 = super::lower::host_max_wave() == 32;
    CODE.iter()
        .filter(move |r| r.len == len && r.fnv == fnv && (r.every_host || wave32))
}

/// Fast check before allocating a copy of `code` in [`crate::NativeProgram::code_for_ir`]:
/// avoids hashing any program whose byte length does not appear in [`CODE`].
pub(crate) fn has_code_rules(code: &[u8]) -> bool {
    if !CODE.iter().any(|r| r.len == code.len()) {
        return false;
    }
    code_rules_for(code.len(), code_key(code)).next().is_some()
}

/// Applies all active [`CODE`] rules to the program's stored GFX10 code.
pub(crate) fn replace_code(code: &mut [u8]) {
    if !CODE.iter().any(|r| r.len == code.len()) {
        return;
    }
    let fnv = code_key(code);
    let rules: Vec<&'static Code> = code_rules_for(code.len(), fnv).collect();
    for rule in rules {
        let words = rule.words.iter().copied().chain(std::iter::repeat(S_NOP));
        for (at, word) in (rule.from..rule.to).step_by(4).zip(words) {
            code[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
}

/// Per-program lowering overrides keyed by the `DXIL` part BLAKE3 64-bit prefix.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Rules {
    /// `ds_swizzle_b32` gives 0 for a source lane outside EXEC, per the GFX10 ISA.
    pub swizzle_exec: bool,
}

const TABLE: &[(u64, &str, Rules)] = include!("by_hash/rules.rs");

fn dxil_key(c: &Container) -> Option<u64> {
    let code = c.part(FourCC::DXIL)?.data;
    let hash = blake3::hash(code);
    let mut first = [0u8; 8];
    first.copy_from_slice(&hash.as_bytes()[..8]);
    Some(u64::from_be_bytes(first))
}

/// The [`Rules`] of the program in `c`.
pub(super) fn rules(c: &Container) -> Rules {
    let Some(key) = dxil_key(c) else {
        return Rules::default();
    };
    TABLE
        .iter()
        .find(|row| row.0 == key)
        .map_or(Rules::default(), |row| row.2)
}

thread_local! {
    /// The rules of the program being emitted on this thread ([`enter`]).
    static CURRENT: std::cell::Cell<Rules> =
        const { std::cell::Cell::new(Rules { swizzle_exec: false }) };
}

/// Restores the rules that held before [`enter`] when dropped.
pub(super) struct Entered(Rules);

impl Drop for Entered {
    fn drop(&mut self) {
        CURRENT.set(self.0);
    }
}

/// Makes `rules` the current ones on this thread until the guard is dropped.
pub(super) fn enter(rules: Rules) -> Entered {
    Entered(CURRENT.replace(rules))
}

/// The rules of the program being emitted on this thread; default outside [`enter`].
pub(super) fn current() -> Rules {
    CURRENT.get()
}

thread_local! {
    /// The container hash of the program being emitted on this thread ([`enter_hash`]).
    static HASH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Restores the hash that held before [`enter_hash`] when dropped.
pub(super) struct EnteredHash(u64);

impl Drop for EnteredHash {
    fn drop(&mut self) {
        HASH.set(self.0);
    }
}

/// Makes `hash` the current program's container hash on this thread until the guard is dropped.
pub(super) fn enter_hash(hash: u64) -> EnteredHash {
    EnteredHash(HASH.replace(hash))
}

/// The container hash of the program being emitted on this thread; 0 outside [`enter_hash`].
pub(super) fn current_hash() -> u64 {
    HASH.get()
}

/// What wave32 lowering form is selected first for a console wave64 compute program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rule {
    /// One-console-wave thread group widened on the program as-is (no skips left out),
    /// with the two host waves exchanging through group memory.
    WaveWide,
    /// Two console lanes per host thread via DXIL bitcode pairing (`bitcode/pairs.rs`):
    /// a host wave of 32 holds all 64 console lanes with no cross-wave exchange needed.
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
    static LOWERING: std::cell::Cell<Lowering> =
        const { std::cell::Cell::new(Lowering { alike: false }) };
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

/// The whole-program rule for `c`, if any.
pub(super) fn rule(c: &Container) -> Option<Rule> {
    rule_of(hash(c))
}

fn rule_of(h: u64) -> Option<Rule> {
    WHOLE.iter().find(|e| e.0 == h).map(|e| e.1)
}

/// Whether `c` clamps inactive lanes' guarded `ds_read*` addresses to dword 0.
pub(super) fn idle_lds_reads(c: &Container) -> bool {
    IDLE_LDS_READS.contains(&hash(c))
}

/// Per-program lowering details for `c`.
pub(super) fn lowering(c: &Container) -> Lowering {
    let h = hash(c);
    Lowering {
        alike: ALIKE.contains(&h),
    }
}

/// Whether `c` keeps `s_cbranch_execz` marks when stripped (`ir::with_gone`).
pub(super) fn stripped_gone(c: &Container) -> bool {
    stripped_gone_of(hash(c))
}

fn stripped_gone_of(h: u64) -> bool {
    STRIPPED_GONE.contains(&h)
}

// CS_TemporalResolve2_Water. Adapted from TibixDev, iceboerg00/larp-amd #720
// (d13781ef). The two five-tap fallback searches omit the depth-guided
// taps' ray-ID check. These are byte offsets in this exact program.
const WATER_RESOLVE: u64 = 0x9a33_a94e_2820_9a2f;
const WATER_FALLBACK_LOADS: &[usize] = &[
    0x12244, 0x12294, 0x122d0, 0x12314, 0x1236c,
    0x1246c, 0x124bc, 0x124f8, 0x1253c, 0x12594,
];
// (root table slot, dword in the table), as returned by Lower::table_place.
const WATER_RADIANCE: (u8, u32) = (1, 13 * 8);
const WATER_RAY_ID: (u8, u32) = (1, 6 * 8);
// The center and all 85 guided neighbors mask bit 29 before accepting
// radiance (first v_and_b32 at 0x5f8). The no-ray sentinel also sets it.
pub(super) const WATER_REJECT_BIT: u32 = 1 << 29;

pub(super) fn water_ray_load(hash: u64, place: Option<(u8, u32)>) -> bool {
    hash == WATER_RESOLVE && place == Some(WATER_RAY_ID)
}

pub(super) fn water_fallback_load(hash: u64, offset: usize) -> bool {
    hash == WATER_RESOLVE && WATER_FALLBACK_LOADS.contains(&offset)
}

/// Reuse the ray ID only if the same table already supplies its texture SRV.
pub(super) fn water_ray_view(
    radiance: Option<(u8, u32)>,
    user_data: u8,
    used: &[crate::UsedResource],
) -> Option<(u8, u32)> {
    (radiance == Some(WATER_RADIANCE)
        && used.iter().any(|u| {
            u.root == crate::RootType::Table
                && u.kind == crate::ResourceType::Srv
                && u.user_data == user_data
                && (u.slot, u.table_offset_dwords) == WATER_RAY_ID
                && u.dwords == 8
        }))
    .then_some(WATER_RAY_ID)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx10::{self, Fields, Operand};
    use crate::{ResourceType, RootType, UsedResource};

    #[test]
    fn tables_name_each_program_once() {
        let tables: [(&str, Vec<u64>); 5] = [
            ("TABLE", TABLE.iter().map(|e| e.0).collect()),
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

    #[test]
    fn tiled_shadows_keep_distinct_routes_and_guarded_fallbacks() {
        let paired = [
            0xab5455fc6abb804f,
            0x31d703207b51549a,
            0x1d44a723bdebbf27,
            0x65de113e23fa4fdd,
            0x466ec41d3f9d24c0,
            0x56f3bf2d9388e5a7,
            0x240cb516c1af0bc3,
            0xb4b0427232707598,
            0xabd7a22106898c66,
            0xd7db57731ada919b,
            0x804b342cb4b9d1e9, // CS_ShadowRenderTiledMiscCB
        ];
        for h in paired {
            assert_eq!(rule_of(h), Some(Rule::LanePairs), "{h:016x}");
            assert!(stripped_gone_of(h), "missing guarded fallback: {h:016x}");
        }
        // The six #432 cascade routes + plain Cascades stay out of LanePairs and keep STRIPPED_GONE.
        for h in [
            0xf133e35efed2a48a,
            0x20b78ee12ecdb57d,
            0xce79e9eba7ae0348,
            0xfa0bd10a35bfef3c,
            0x922e1d0ee1e19a85,
            0xbe6ce5d849d51127,
            0x191ecaed66eea3b1,
        ] {
            assert_eq!(rule_of(h), None, "{h:016x}");
            assert!(stripped_gone_of(h), "missing guarded form: {h:016x}");
        }
    }

    #[test]
    fn only_two_five_tap_water_searches_are_guarded() {
        for base in [0x12244, 0x1246c] {
            for delta in [0, 0x50, 0x8c, 0xd0, 0x128] {
                let offset = base + delta;
                assert!(water_fallback_load(0x9a33_a94e_2820_9a2f, offset));
                assert!(!water_fallback_load(WATER_RESOLVE ^ 1, offset));
            }
        }
        assert!(!water_fallback_load(WATER_RESOLVE, 0x112bc)); // depth-guided tap
        assert!(!water_fallback_load(WATER_RESOLVE, 0x127b8)); // history input
    }

    #[test]
    fn water_ray_id_requires_the_matching_table_and_texture_view() {
        let id = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 48,
            lower_bound: 6,
            stride: 0,
            dwords: 8,
            user_data: 4,
            slot: 1,
        };
        let color = Some((1, 104));
        assert!(water_ray_load(WATER_RESOLVE, Some((1, 48))));
        assert!(!water_ray_load(WATER_RESOLVE ^ 1, Some((1, 48))));
        for wrong in [None, Some((2, 48)), Some((1, 40)), color] {
            assert!(!water_ray_load(WATER_RESOLVE, wrong));
        }
        assert_eq!(water_ray_view(color, 4, &[id]), Some((1, 48)));
        for wrong in [None, Some((2, 104)), Some((1, 96))] {
            assert_eq!(water_ray_view(wrong, 4, &[id]), None);
        }
        assert_eq!(water_ray_view(color, 4, &[]), None);
        for wrong in [
            UsedResource { slot: 2, ..id },
            UsedResource { user_data: 5, ..id },
            UsedResource { table_offset_dwords: 56, ..id },
            UsedResource { root: RootType::Descriptor, ..id },
            UsedResource { kind: ResourceType::Uav, ..id },
            UsedResource { dwords: 4, ..id },
        ] {
            assert_eq!(water_ray_view(color, 4, &[wrong]), None);
        }
    }

    #[test]
    fn code_rules_are_well_aligned_and_exclude_shadow_atlas_consumer_patches() {
        for r in CODE {
            assert!(r.from < r.to && r.to <= r.len, "bounds for {:016x}", r.fnv);
            assert_eq!(r.from % 4, 0, "from alignment for {:016x}", r.fnv);
            assert_eq!(r.to % 4, 0, "to alignment for {:016x}", r.fnv);
            assert!(
                r.words.len() * 4 <= r.to - r.from,
                "words exceed span for {:016x}",
                r.fnv
            );
            // #2806 shadow-atlas << 2 consumer patches MUST NOT be present in CODE.
            assert_ne!(r.fnv, 0x40c3_10aa_bce1_82f4, "eb9a057a81d18c42 #2806 must be omitted");
            assert_ne!(r.fnv, 0x342a_9848_c7dc_1377, "e6ac855a4cddb16d #2806 must be omitted");
        }
        // Unrelated code is left byte-for-byte untouched.
        let mut unrelated = vec![0xAAu8; 2240];
        let before = unrelated.clone();
        assert!(!has_code_rules(&unrelated));
        replace_code(&mut unrelated);
        assert_eq!(unrelated, before);
    }

    #[test]
    fn fog_tile_bounds_guard_decodes_and_only_reserves_visible_tiles() {
        const GUARD: &[u32] = include!("by_hash/fog_tile_bounds.rs");
        let end = 0x7b4 - 0x750;
        let mut code = vec![0xbf81_0000_u32; end / 4 + 1];
        code[..GUARD.len()].copy_from_slice(GUARD);
        let bytes: Vec<_> = code.into_iter().flat_map(u32::to_le_bytes).collect();
        let ins = gfx10::decode(&bytes).unwrap();
        assert_eq!(ins.len(), 5);
        assert_eq!(ins[2].name(), Some("s_cbranch_execz"));
        assert_eq!(ins[3].offset, GUARD.len() * 4);
        assert_eq!(ins[4].offset, end);

        let compares: [(usize, usize); 2] = std::array::from_fn(|i| {
            assert_eq!(ins[i].name(), Some("v_cmpx_gt_u32"));
            let Fields::Valu(operands) = ins[i].fields(false) else {
                panic!("expected a vector compare");
            };
            let [Operand::Scalar { code, .. }, Operand::Vector { reg, .. }] = operands.src[..]
            else {
                panic!("expected scalar dimension and vector coordinate");
            };
            let dim = match code {
                12 => 0,
                13 => 1,
                _ => panic!("unexpected dimension register s{code}"),
            };
            let coord = match reg {
                0 => 0,
                5 => 1,
                _ => panic!("unexpected coordinate register v{reg}"),
            };
            (dim, coord)
        });

        let append_lanes = |size: [u32; 2], tiles: [[u32; 2]; 4]| -> Option<[bool; 4]> {
            let mut exec = [true; 4];
            for (dim, coord) in compares {
                for (active, tile) in exec.iter_mut().zip(tiles) {
                    *active &= size[dim] > tile[coord];
                }
            }
            exec.contains(&true).then_some(exec)
        };

        for width in [1u32, 2, 159, 160, 161] {
            for height in [1u32, 2, 159, 160, 161] {
                let mut seen = vec![false; (width * height) as usize];
                for y in (0..height + 2).step_by(2) {
                    for x in (0..width + 2).step_by(2) {
                        let tiles = [[x, y], [x + 1, y], [x, y + 1], [x + 1, y + 1]];
                        let Some(exec) = append_lanes([width, height], tiles) else {
                            continue;
                        };
                        for (active, [tx, ty]) in exec.into_iter().zip(tiles) {
                            if active {
                                assert!(tx < width && ty < height);
                                let slot = &mut seen[(ty * width + tx) as usize];
                                assert!(!*slot);
                                *slot = true;
                            }
                        }
                    }
                }
                assert!(seen.iter().all(|&p| p));
            }
        }
        // Unsigned bounds reject negative / high coordinates.
        assert_eq!(
            append_lanes([160, 160], [[159, 0], [160, 0], [u32::MAX, 0], [1 << 31, 0]]),
            Some([true, false, false, false])
        );
    }
}
