//! Inline ray tracing (RayQuery) as the emitter writes it: the module the
//! DXIL validator accepts, the flags it declares, what the clean-up passes
//! may and may not merge, and what the card's ray tracing cores answer.
//!
//! The card tests (raytracing tier 1.1; skipped below it, which may be WARP)
//! pin down the DXR conventions the walks that ask the hardware rely on:
//!
//! - a ray that hits nothing leaves `CommittedRayT` at the trace's TMax and
//!   `CommittedStatus` at nothing;
//! - a FORCE_OPAQUE ray (by the query's own flags or the trace's) commits a
//!   triangle of a FORCE_NON_OPAQUE instance without a candidate step: the
//!   first `Proceed` is false; without it the same triangle is a candidate;
//! - `Proceed`'s result is a branch condition only: read as a value (a zero
//!   extension, a select) it was 0 on the RTX 5090 even where the branch on
//!   it went to the candidate, so what a walk did is learnt from the edges
//!   it took (the program's phi);
//! - with no cull flags back faces are hit as front faces are, and
//!   `CommittedTriangleFrontFace` tells them apart;
//! - for rays through the shared edge of two triangles, along the outer
//!   borders, at corners and a few ulps either side of them, against the
//!   console's watertight test ([`crate::bvh::triangle`], with every order
//!   the builder may store a triangle's vertices in):
//!   - inside the mesh, the shared edge too, the card hits wherever the
//!     console does, and nowhere it does not;
//!   - its distance is no more than [`EDGE_SLACK`] past the console's
//!     nearest (1.8e-7 at most, about 1.5 ulps), so a bound taken from it
//!     and widened by that much never prunes the title's own hit;
//!   - on the mesh's outer border, exactly on it and not an ulp inside, the
//!     card leaves out rays the console counts as hits (393 of 3825 here,
//!     on two of the square's four sides and their corners: DXR's rule
//!     that a point on an edge belongs to one triangle only, where the
//!     console's test takes both). A walk that takes the card's miss for a
//!     miss loses those grazing hits; one that takes the card's distance
//!     as a bound must not take its miss as a bound below TMax;
//! - a procedural candidate committed at 0 ends with `CommittedRayT` 0 and
//!   `CommittedStatus` a procedural hit (the veto's answer: everything may
//!   be hit from the start).

use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::host::{Dispatch, Geometry, Host, Instance, Root, Stride, View};
use super::shader::{Query, QueryVector, RayDesc, Shader, candidate, committed, flags, ray_flags};
use super::{HostShader, RayTracing, UserData, lower, validator};
use crate::bvh;
use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, RootType};

/// Lanes of the test program's group.
const LANES: u32 = 64;
/// Bytes of a lane's ray in the rays buffer: origin and TMin, then
/// direction and TMax.
const RAY_BYTES: u32 = 32;
/// Dwords of a lane's answer: the first `Proceed`, `CommittedStatus`,
/// `CommittedRayT`, the two committed barycentrics, the committed front
/// face, `CommittedInstanceID` and `CommittedPrimitiveIndex`.
const ANSWER: usize = 8;
/// How much farther than the console's nearest hit the card's may be, as a
/// fraction of it, at shared edges and borders: measured 1.8e-7 at most on
/// the RTX 5090 ([`the_card_hits_where_the_console_hits_at_edges_and_borders`]),
/// kept at about 8 ulps.
const EDGE_SLACK: f32 = 1e-6;

/// One ray: origin, TMin, direction, TMax.
#[derive(Clone, Copy, Debug)]
struct Ray {
    origin: [f32; 3],
    t_min: f32,
    direction: [f32; 3],
    t_max: f32,
}

impl Ray {
    fn new(origin: [f32; 3], direction: [f32; 3], t_max: f32) -> Self {
        Ray { origin, t_min: 0.0, direction, t_max }
    }

    fn words(&self) -> [u32; 8] {
        let [ox, oy, oz] = self.origin;
        let [dx, dy, dz] = self.direction;
        [ox, oy, oz, self.t_min, dx, dy, dz, self.t_max].map(f32::to_bits)
    }
}

/// What one lane's ray came to ([`ANSWER`]).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Answer {
    first: u32,
    status: u32,
    t: f32,
    barycentrics: [f32; 2],
    front: u32,
    id: u32,
    primitive: u32,
}

impl Answer {
    fn of(words: &[u32]) -> Self {
        Answer {
            first: words[0],
            status: words[1],
            t: f32::from_bits(words[2]),
            barycentrics: [f32::from_bits(words[3]), f32::from_bits(words[4])],
            front: words[5],
            id: words[6],
            primitive: words[7],
        }
    }
}

/// The test program, before it is finished: lane `i` traces ray `i` of the
/// raw buffer at heap slot 0 through the structure at the heap slot user
/// dword 0 names, with the trace's ray flags in user dword 1 and the
/// query's own in `fixed`; each candidate is committed (a procedural
/// primitive at distance 0); the answer goes to the raw UAV at heap slot 2,
/// [`ANSWER`] dwords a lane.
fn program(fixed: u32) -> Shader {
    let mut s = Shader::new(false);
    s.threads = Some([LANES, 1, 1]);
    s.user_data = 2;
    let (i32t, ret, cbuf) = (s.t.i32, s.t.res_ret, s.t.cbuf_ret);
    let b = s.entry;
    let zero = s.m.i32(0);
    // The lane and its ray.
    let lane = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
    let user = s.user_data_handle();
    let words = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, cbuf, 59, &[user, zero]);
    let (slot, trace_flags) = (s.m.extract(b, words, 0), s.m.extract(b, words, 1));
    let rays = s.heap_handle(b, zero, false, false, (11, 0));
    let ray_bytes = s.m.i32(RAY_BYTES);
    let at = s.m.bin(b, Bin::Mul, lane, ray_bytes);
    let sixteen = s.m.i32(16);
    let at_second = s.m.bin(b, Bin::Add, at, sixteen);
    let (undef, all, align) = (s.m.undef(i32t), s.m.i8(15), s.m.i32(4));
    let low = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, ret, 139, &[rays, at, undef, all, align]);
    let high = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, ret, 139, &[rays, at_second, undef, all, align]);
    let part = |s: &mut Shader, v: V, k: u32| s.m.extract(b, v, k);
    let ray = RayDesc {
        origin: [part(&mut s, low, 0), part(&mut s, low, 1), part(&mut s, low, 2)],
        t_min: part(&mut s, low, 3),
        direction: [part(&mut s, high, 0), part(&mut s, high, 1), part(&mut s, high, 2)],
        t_max: part(&mut s, high, 3),
    };
    // The trace, and its first step.
    let structure = s.structure_handle(b, slot, false);
    let q = s.ray_query(fixed);
    let mask = s.m.i32(0xFF);
    s.trace_ray_inline(b, q, structure, trace_flags, mask, &ray);
    let first = s.proceed(b, q);
    let (decide, procedural, triangle, next, done) =
        (s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block());
    s.m.terminate(b, Term::CondBr(first, decide, done));
    // Each candidate committed: a procedural primitive at 0, a triangle at
    // its own distance.
    let kind = s.query(decide, q, Query::CandidateType);
    let boxed = s.m.i32(candidate::PROCEDURAL_PRIMITIVE);
    let is_box = s.m.cmp(decide, pred::EQ, kind, boxed);
    s.m.terminate(decide, Term::CondBr(is_box, procedural, triangle));
    let at_zero = s.m.f32(0);
    s.commit_procedural(procedural, q, at_zero);
    s.m.terminate(procedural, Term::Br(next));
    s.commit_triangle(triangle, q);
    s.m.terminate(triangle, Term::Br(next));
    let more = s.proceed(next, q);
    s.m.terminate(next, Term::CondBr(more, decide, done));
    // The answer.
    let bits = |s: &mut Shader, v: V| s.m.cast(done, Cast::Bitcast, v, i32t);
    let wide = |s: &mut Shader, v: V| s.m.cast(done, Cast::ZExt, v, i32t);
    // Whether there was a candidate, from the edge `done` was reached by: the
    // first step's result read as a value is 0 on the card even where the
    // branch on it went to `decide` (see `Shader::proceed`).
    let first = s.m.phi(done, i32t);
    let (no, yes) = (s.m.i32(0), s.m.i32(1));
    s.m.set_phi(first, vec![(no, b), (yes, next)]);
    let status = s.query(done, q, Query::CommittedStatus);
    let t = s.query(done, q, Query::CommittedRayT);
    let t = bits(&mut s, t);
    let u = s.query_vector(done, q, QueryVector::CommittedTriangleBarycentrics, 0);
    let u = bits(&mut s, u);
    let v = s.query_vector(done, q, QueryVector::CommittedTriangleBarycentrics, 1);
    let v = bits(&mut s, v);
    let front = s.query(done, q, Query::CommittedTriangleFrontFace);
    let front = wide(&mut s, front);
    let id = s.query(done, q, Query::CommittedInstanceId);
    let primitive = s.query(done, q, Query::CommittedPrimitiveIndex);
    let two = s.m.i32(2);
    let out = s.heap_handle(done, two, false, false, (11 | 0x1000, 0));
    let answer_bytes = s.m.i32(ANSWER as u32 * 4);
    let at = s.m.bin(done, Bin::Mul, lane, answer_bytes);
    let at_second = s.m.bin(done, Bin::Add, at, sixteen);
    let void = s.t.void;
    for (at, values) in [(at, [first, status, t, u]), (at_second, [v, front, id, primitive])] {
        let [a, b2, c, d] = values;
        s.op(done, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[out, at, undef, a, b2, c, d, all, align]);
    }
    s.m.terminate(done, Term::Ret);
    s
}

/// [`program`]'s twin that commits nothing: lane `i` traces ray `i` as `program` does and
/// counts the candidates `Proceed` presents (each one stepped over, never committed); its answer
/// is that count, `CommittedStatus` and `CommittedRayT` in the first three dwords of the
/// [`ANSWER`] a lane has.
fn counting_program(fixed: u32) -> Shader {
    let mut s = Shader::new(false);
    s.threads = Some([LANES, 1, 1]);
    s.user_data = 2;
    let (i32t, ret, cbuf) = (s.t.i32, s.t.res_ret, s.t.cbuf_ret);
    let b = s.entry;
    let zero = s.m.i32(0);
    let lane = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
    let user = s.user_data_handle();
    let words = s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, cbuf, 59, &[user, zero]);
    let (slot, trace_flags) = (s.m.extract(b, words, 0), s.m.extract(b, words, 1));
    let rays = s.heap_handle(b, zero, false, false, (11, 0));
    let ray_bytes = s.m.i32(RAY_BYTES);
    let at = s.m.bin(b, Bin::Mul, lane, ray_bytes);
    let sixteen = s.m.i32(16);
    let at_second = s.m.bin(b, Bin::Add, at, sixteen);
    let (undef, all, align) = (s.m.undef(i32t), s.m.i8(15), s.m.i32(4));
    let low = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, ret, 139, &[rays, at, undef, all, align]);
    let high = s.op(b, "rawBufferLoad.f32", Attr::ReadOnly, ret, 139, &[rays, at_second, undef, all, align]);
    let part = |s: &mut Shader, v: V, k: u32| s.m.extract(b, v, k);
    let ray = RayDesc {
        origin: [part(&mut s, low, 0), part(&mut s, low, 1), part(&mut s, low, 2)],
        t_min: part(&mut s, low, 3),
        direction: [part(&mut s, high, 0), part(&mut s, high, 1), part(&mut s, high, 2)],
        t_max: part(&mut s, high, 3),
    };
    let structure = s.structure_handle(b, slot, false);
    let q = s.ray_query(fixed);
    let mask = s.m.i32(0xFF);
    s.trace_ray_inline(b, q, structure, trace_flags, mask, &ray);
    // The loop: a candidate is stepped over, the count one more, until `Proceed` says no more.
    let (step, body, done) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
    s.m.terminate(b, Term::Br(step));
    let count = s.m.phi(step, i32t);
    let more = s.proceed(step, q);
    s.m.terminate(step, Term::CondBr(more, body, done));
    let one = s.m.i32(1);
    let counted = s.m.bin(body, Bin::Add, count, one);
    s.m.terminate(body, Term::Br(step));
    s.m.set_phi(count, vec![(zero, b), (counted, body)]);
    let status = s.query(done, q, Query::CommittedStatus);
    let t = s.query(done, q, Query::CommittedRayT);
    let t = s.m.cast(done, Cast::Bitcast, t, i32t);
    let two = s.m.i32(2);
    let out = s.heap_handle(done, two, false, false, (11 | 0x1000, 0));
    let answer_bytes = s.m.i32(ANSWER as u32 * 4);
    let at = s.m.bin(done, Bin::Mul, lane, answer_bytes);
    let at_second = s.m.bin(done, Bin::Add, at, sixteen);
    let void = s.t.void;
    for (at, values) in [(at, [count, status, t, zero]), (at_second, [zero, zero, zero, zero])] {
        let [a, b2, c, d] = values;
        s.op(done, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[out, at, undef, a, b2, c, d, all, align]);
    }
    s.m.terminate(done, Term::Ret);
    s
}

/// [`program`] finished, with its two user dwords.
fn host_shader(s: Shader) -> HostShader {
    let user = |dword| UserData { index: dword, slot: 0, root: RootType::Constants, dword };
    HostShader {
        stage: HwStage::Cs,
        dxil: s.finish(),
        user_data: vec![user(0), user(1)],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        code_table: Vec::new(),
        ray_tracing: Default::default(),
    }
}

/// The validator, where `dxil.dll` is.
fn validator() -> Option<validator::Validator> {
    validator::Validator::load(validator::Validator::default_path().as_deref()).ok()
}

/// The shader feature bits of a container (`SFI0`).
fn features(dxil: &[u8]) -> u64 {
    let c = Container::parse(dxil).expect("a container");
    let part = c.part(FourCC::SFI0).expect("SFI0");
    u64::from_le_bytes(part.data[..8].try_into().expect("8 bytes"))
}

#[test]
fn a_trace_with_a_heap_structure_validates() {
    let s = program(ray_flags::NONE);
    assert_ne!(s.flags & flags::RAY_QUERY, 0, "the ray query flag (bit 25)");
    let shader = host_shader(s);
    // (the validator compares the flags with what the code uses: bit 25 there)
    assert_ne!(features(&shader.dxil) & 0x10_0000, 0, "SFI0 says raytracing tier 1.1");
    let Some(mut v) = validator() else {
        eprintln!("no dxil.dll; the validation is skipped");
        return;
    };
    v.validate(&mut shader.dxil.clone()).expect("the validator accepts the ray query module");
    // And with flags fixed on the query, as HLSL's RayQuery<flags> writes it.
    let forced = host_shader(program(ray_flags::FORCE_OPAQUE | ray_flags::CULL_NON_OPAQUE));
    v.validate(&mut forced.dxil.clone()).expect("the validator accepts fixed ray flags");
}

#[test]
fn a_shader_without_ray_queries_declares_none() {
    let mut s = Shader::new(false);
    s.threads = Some([1, 1, 1]);
    let b = s.entry;
    s.m.terminate(b, Term::Ret);
    assert_eq!(s.flags & flags::RAY_QUERY, 0);
    assert_eq!(features(&s.finish()) & 0x10_0000, 0);
}

/// Two reads of `CommittedRayT` with a `Proceed` between them are two
/// values (the walk moved on); two with nothing between are one.
#[test]
fn reads_of_the_query_are_kept_apart_by_a_proceed() {
    let mut s = Shader::new(false);
    s.threads = Some([1, 1, 1]);
    let b = s.entry;
    let (i32t, void) = (s.t.i32, s.t.void);
    let zero = s.m.i32(0);
    let structure = s.structure_handle(b, zero, false);
    let q = s.ray_query(ray_flags::NONE);
    let (one, far) = (s.m.f32(1.0f32.to_bits()), s.m.f32(100.0f32.to_bits()));
    let ray = RayDesc { origin: [one; 3], t_min: s.m.f32(0), direction: [one; 3], t_max: far };
    let mask = s.m.i32(0xFF);
    s.trace_ray_inline(b, q, structure, zero, mask, &ray);
    let before = s.query(b, q, Query::CommittedRayT);
    s.proceed(b, q);
    let after = s.query(b, q, Query::CommittedRayT);
    let again = s.query(b, q, Query::CommittedRayT);
    let out = s.heap_handle(b, zero, false, false, (11 | 0x1000, 0));
    let (undef, all, align) = (s.m.undef(i32t), s.m.i8(7), s.m.i32(4));
    let [before, after, again] = [before, after, again].map(|t| s.m.cast(b, Cast::Bitcast, t, i32t));
    s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[out, zero, undef, before, after, again, undef, all, align]);
    s.m.terminate(b, Term::Ret);
    s.m.optimise(super::bitcode::opt::MODULE);
    assert_eq!(s.m.calls_to("rayQuery_StateScalar.f32"), 2, "one read before the step, one after");
    assert_eq!(s.m.calls_to("rayQuery_Proceed.i1"), 1, "the step is kept, its result unread");
    assert_eq!(s.m.calls_to("allocateRayQuery"), 1);
    if let Some(mut v) = validator() {
        let mut dxil = host_shader(s).dxil;
        v.validate(&mut dxil).expect("the validator accepts it");
    }
}

#[test]
fn walks_say_where_they_run_and_come_back_from_the_cache() {
    use super::{RAY_QUERY_BOUND, RAY_QUERY_CHECK, RAY_QUERY_CHECK_GUIDED, RAY_QUERY_OFF, RAY_QUERY_ON};
    assert_eq!(RayTracing::of(0, 0, 0, RAY_QUERY_ON), RayTracing::NoWalks);
    assert_eq!(RayTracing::of(0, 3, 0, RAY_QUERY_ON), RayTracing::NoWalks, "no node test, no walk");
    assert_eq!(RayTracing::of(4, 0, 0, RAY_QUERY_OFF), RayTracing::Emulated(RayTracing::OFF));
    assert_eq!(RayTracing::of(4, 2, 0, RAY_QUERY_OFF), RayTracing::Emulated(RayTracing::OFF), "off is off");
    assert_eq!(RayTracing::of(4, 0, 0, RAY_QUERY_ON), RayTracing::Emulated(RayTracing::NOT_RECOGNISED));
    assert_eq!(RayTracing::of(4, 2, 0, RAY_QUERY_CHECK), RayTracing::Hardware { walks: 2, whole: 0 });
    // Every mode that asks says how many run whole; never more than all of them.
    for mode in [RAY_QUERY_ON, RAY_QUERY_CHECK, RAY_QUERY_BOUND, RAY_QUERY_CHECK_GUIDED] {
        assert_eq!(RayTracing::of(4, 2, 1, mode), RayTracing::Hardware { walks: 2, whole: 1 }, "mode {mode}");
        assert_eq!(RayTracing::of(4, 2, 7, mode), RayTracing::Hardware { walks: 2, whole: 2 }, "mode {mode}");
    }
    let mut every = vec![
        RayTracing::NoWalks,
        RayTracing::Hardware { walks: 1, whole: 0 },
        RayTracing::Hardware { walks: 40, whole: 0 },
        // whole == walks
        RayTracing::Hardware { walks: 1, whole: 1 },
        RayTracing::Hardware { walks: 3, whole: 3 },
        RayTracing::Hardware { walks: 0xFFFF, whole: 0xFFFF },
        // some of each
        RayTracing::Hardware { walks: 5, whole: 2 },
        RayTracing::Hardware { walks: 0xFFFF, whole: 1 },
    ];
    every.extend(RayTracing::WHY.map(RayTracing::Emulated));
    for r in every {
        assert_eq!(RayTracing::from_words(r.words()), Some(r), "{r:?}");
    }
    // None whole is written as before walks could run whole; some whole, as 3.
    assert_eq!(RayTracing::Hardware { walks: 4, whole: 0 }.words(), [1, 4]);
    assert_eq!(RayTracing::Hardware { walks: 4, whole: 3 }.words(), [3, (3 << 16) | 4]);
    // Dwords it never writes are refused, so the entry is translated again: among them more
    // whole than walks, none whole written as 3, and no walks at all.
    for words in [
        [0, 1],
        [1, 0],
        [2, RayTracing::WHY.len() as u32],
        [3, 0],
        [3, 4],
        [3, (4 << 16) | 3],
        [3, 1 << 16],
        [3, 0xFFFF_FFFE],
        [4, 0],
        [u32::MAX, u32::MAX],
    ] {
        assert_eq!(RayTracing::from_words(words), None, "{words:?}");
    }
    // Counts that do not fit a half are written as what is refused.
    assert_eq!(RayTracing::Hardware { walks: 0x1_0000, whole: 1 }.words(), [3, 0]);
    assert_eq!(RayTracing::Hardware { walks: 2, whole: 3 }.words(), [3, 0]);
    assert_eq!(RayTracing::Emulated("a reason not listed").words(), [2, RayTracing::WHY.len() as u32]);
    assert!(RayTracing::Hardware { walks: 1, whole: 0 }.hardware() && !RayTracing::NoWalks.hardware());
    // How many run whole, 0 where none ask.
    assert_eq!(RayTracing::Hardware { walks: 5, whole: 2 }.whole(), 2);
    assert_eq!(RayTracing::Hardware { walks: 5, whole: 0 }.whole(), 0);
    assert_eq!(RayTracing::NoWalks.whole(), 0);
    assert_eq!(RayTracing::Emulated(RayTracing::OFF).whole(), 0);
}

#[test]
fn walks_say_whether_they_run_guided_or_bound() {
    let said = |walks, whole| RayTracing::Hardware { walks, whole }.to_string();
    assert_eq!(said(1, 0), "hardware (bound), 1 walk");
    assert_eq!(said(3, 0), "hardware (bound), 3 walks");
    assert_eq!(said(1, 1), "hardware (guided), 1 walk");
    assert_eq!(said(4, 4), "hardware (guided), 4 walks");
    assert_eq!(said(5, 2), "hardware (guided 2, bound 3), 5 walks");
    assert_eq!(said(2, 1), "hardware (guided 1, bound 1), 2 walks");
    assert_eq!(RayTracing::NoWalks.to_string(), "none");
    assert_eq!(RayTracing::Emulated(RayTracing::OFF).to_string(), format!("emulated: {}", RayTracing::OFF));
}

#[test]
fn the_host_fact_is_one_of_eight_and_keys_the_cache() {
    use super::{
        RAY_QUERY_BOUND, RAY_QUERY_CHECK, RAY_QUERY_CHECK_GUIDED, RAY_QUERY_CHECK_NATIVE, RAY_QUERY_MASKED, RAY_QUERY_NATIVE, RAY_QUERY_NATIVE_CARD, RAY_QUERY_OFF,
        RAY_QUERY_ON, RAY_QUERY_PLACES,
    };
    for (asked, kept) in [
        (0, RAY_QUERY_OFF),
        (1, RAY_QUERY_ON),
        (2, RAY_QUERY_CHECK),
        (3, RAY_QUERY_BOUND),
        (4, RAY_QUERY_CHECK_GUIDED),
        (5, RAY_QUERY_NATIVE),
        (6, RAY_QUERY_NATIVE_CARD),
        (7, RAY_QUERY_CHECK_NATIVE),
        (8, RAY_QUERY_OFF),
        // (the mask flag rides on a native mode only, and keeps the whole word)
        (0x105, RAY_QUERY_NATIVE | RAY_QUERY_MASKED),
        (0x106, RAY_QUERY_NATIVE_CARD | RAY_QUERY_MASKED),
        (0x107, RAY_QUERY_CHECK_NATIVE | RAY_QUERY_MASKED),
        (0x101, RAY_QUERY_OFF),
        (0x104, RAY_QUERY_OFF),
        // (so does the places flag, alone or with the mask's, and no other flag does)
        (0x205, RAY_QUERY_NATIVE | RAY_QUERY_PLACES),
        (0x206, RAY_QUERY_NATIVE_CARD | RAY_QUERY_PLACES),
        (0x207, RAY_QUERY_CHECK_NATIVE | RAY_QUERY_PLACES),
        (0x307, RAY_QUERY_CHECK_NATIVE | RAY_QUERY_MASKED | RAY_QUERY_PLACES),
        (0x201, RAY_QUERY_OFF),
        (0x204, RAY_QUERY_OFF),
        (0x405, RAY_QUERY_OFF),
        (0x108, RAY_QUERY_OFF),
        (u32::MAX, RAY_QUERY_OFF),
    ] {
        assert_eq!(lower::ray_query_mode(asked), kept, "{asked:#x}");
    }
    // Only the three check modes count the bound, with or without the flag.
    for (mode, counts) in [
        (RAY_QUERY_OFF, false),
        (RAY_QUERY_ON, false),
        (RAY_QUERY_CHECK, true),
        (RAY_QUERY_BOUND, false),
        (RAY_QUERY_CHECK_GUIDED, true),
        (RAY_QUERY_NATIVE, false),
        (RAY_QUERY_NATIVE_CARD, false),
        (RAY_QUERY_CHECK_NATIVE, true),
        (RAY_QUERY_CHECK_NATIVE | RAY_QUERY_MASKED, true),
        (RAY_QUERY_NATIVE | RAY_QUERY_MASKED, false),
    ] {
        assert_eq!(lower::counts_bound(mode), counts, "mode {mode:#x}");
    }
    let before = super::translation_fingerprint();
    lower::TEST_RAY_QUERY.set(Some(RAY_QUERY_ON));
    let settings = super::host_settings();
    let after = super::translation_fingerprint();
    lower::TEST_RAY_QUERY.set(None);
    assert_eq!(settings[4], RAY_QUERY_ON);
    assert_ne!(before, after, "the shader cache keys on it");
}

// ---------------------------------------------------------------------------
// On the card
// ---------------------------------------------------------------------------

/// The card, when it traces rays inline (and holds the card for this test
/// alone); None skips.
fn card() -> Option<(Host, std::sync::MutexGuard<'static, ()>)> {
    let one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 card; skipped");
        return None;
    };
    if !host.inline_ray_tracing() {
        eprintln!("the card has no raytracing tier 1.1; skipped");
        return None;
    }
    Some((host, one))
}

/// Traces `rays` through a top level of `instances` with the query's own
/// flags `fixed` and the trace's `trace_flags`.
fn trace(host: &Host, fixed: u32, trace_flags: u32, instances: &[Instance], rays: &[Ray]) -> Vec<Answer> {
    trace_with(host, program(fixed), trace_flags, instances, rays)
}

/// [`trace`] of a program of the caller's ([`program`]'s or [`counting_program`]'s: the same
/// buffers and answer).
fn trace_with(host: &Host, program: Shader, trace_flags: u32, instances: &[Instance], rays: &[Ray]) -> Vec<Answer> {
    let shader = host_shader(program);
    if let Some(mut v) = validator() {
        v.validate(&mut shader.dxil.clone()).expect("the validator accepts the test program");
    }
    let (root, pso) = host.compute_pipeline(&shader).expect("the pipeline");
    let groups = (rays.len() as u32).div_ceil(LANES).max(1);
    // Lanes past the last ray trace a ray that misses everything.
    let miss = Ray::new([0.0, 0.0, 1e6], [0.0, 0.0, 1.0], 1.0);
    let words: Vec<u32> = (0..(groups * LANES) as usize)
        .flat_map(|i| rays.get(i).copied().unwrap_or(miss).words())
        .collect();
    let out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots: vec![(0, Root::Constants(vec![1, trace_flags, 0, 0]))],
                views: &[
                    View::Buffer { data: &words, stride: Stride::Raw },
                    View::Structure(instances),
                    View::RawUav(groups * LANES * ANSWER as u32),
                ],
                samplers: &[],
                groups: [groups, 1, 1],
            },
        )
        .expect("the dispatch");
    out[0].chunks(ANSWER).take(rays.len()).map(Answer::of).collect()
}

/// `D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_NON_OPAQUE`.
const INSTANCE_FORCE_NON_OPAQUE: u32 = 0x8;

/// One triangle in the plane z = 0 over x, y in [-1, 1].
const TRIANGLE: [[f32; 3]; 3] = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]];

fn instance(id: u32, flags: u32, geometry: Geometry<'_>) -> Instance<'_> {
    Instance { transform: Instance::IDENTITY, id, mask: 0xFF, flags, geometry }
}

#[test]
fn a_miss_leaves_the_distance_at_tmax() {
    let Some((host, _one)) = card() else { return };
    let instances = [instance(7, 0, Geometry::Triangles { vertices: &TRIANGLE, opaque: true })];
    let rays = [
        Ray::new([5.0, 5.0, -5.0], [0.0, 0.0, 1.0], 100.0),
        Ray::new([0.0, 0.0, -5.0], [0.0, 0.0, -1.0], 37.25),
        // Short of the triangle.
        Ray::new([0.0, 0.0, -5.0], [0.0, 0.0, 1.0], 4.5),
    ];
    for (ray, a) in rays.iter().zip(trace(&host, ray_flags::NONE, 0, &instances, &rays)) {
        assert_eq!(a.first, 0, "{ray:?}: no candidate");
        assert_eq!(a.status, committed::NOTHING, "{ray:?}");
        assert_eq!(a.t.to_bits(), ray.t_max.to_bits(), "{ray:?}: CommittedRayT is TMax");
    }
}

#[test]
fn force_opaque_commits_a_non_opaque_instance_without_a_step() {
    let Some((host, _one)) = card() else { return };
    let instances = [instance(3, INSTANCE_FORCE_NON_OPAQUE, Geometry::Triangles { vertices: &TRIANGLE, opaque: false })];
    let rays = [Ray::new([0.0, 0.0, -5.0], [0.0, 0.0, 1.0], 100.0)];
    for (fixed, trace_flags) in [(ray_flags::FORCE_OPAQUE, 0), (ray_flags::NONE, ray_flags::FORCE_OPAQUE)] {
        let a = trace(&host, fixed, trace_flags, &instances, &rays)[0];
        assert_eq!(a.first, 0, "fixed {fixed:#x}, traced {trace_flags:#x}: no candidate step");
        assert_eq!(a.status, committed::TRIANGLE_HIT, "fixed {fixed:#x}, traced {trace_flags:#x}");
        assert!((a.t - 5.0).abs() < 1e-5, "t {}", a.t);
        assert_eq!((a.id, a.primitive), (3, 0));
    }
    // Without it the same triangle is a candidate the program decides.
    let a = trace(&host, ray_flags::NONE, 0, &instances, &rays)[0];
    assert_eq!(a.first, 1, "a candidate step: {a:?}");
    assert_eq!(a.status, committed::TRIANGLE_HIT, "committed by the program");
    assert!((a.t - 5.0).abs() < 1e-5, "t {}", a.t);
}

#[test]
fn back_faces_are_hit_without_cull_flags() {
    let Some((host, _one)) = card() else { return };
    let instances = [instance(0, 0, Geometry::Triangles { vertices: &TRIANGLE, opaque: true })];
    let rays = [
        Ray::new([0.0, 0.0, -5.0], [0.0, 0.0, 1.0], 100.0),
        Ray::new([0.0, 0.0, 5.0], [0.0, 0.0, -1.0], 100.0),
    ];
    let a = trace(&host, ray_flags::NONE, 0, &instances, &rays);
    for (ray, a) in rays.iter().zip(&a) {
        assert_eq!(a.status, committed::TRIANGLE_HIT, "{ray:?}");
        assert!((a.t - 5.0).abs() < 1e-5, "{ray:?}: t {}", a.t);
    }
    assert_ne!(a[0].front, a[1].front, "one side is the front, the other the back");
    // And the cull flags do cull: the back face's ray misses with them.
    let back = usize::from(a[0].front != 0);
    let culled = trace(&host, ray_flags::NONE, ray_flags::CULL_BACK_FACING_TRIANGLES, &instances, &rays);
    assert_eq!(culled[back].status, committed::NOTHING, "the back face is culled");
    assert_eq!(culled[1 - back].status, committed::TRIANGLE_HIT, "the front face is not");
}

#[test]
fn a_procedural_candidate_committed_at_zero_ends_at_zero() {
    let Some((host, _one)) = card() else { return };
    let boxes = [[-1.0, -1.0, -1.0, 1.0, 1.0, 1.0]];
    let instances = [instance(9, 0, Geometry::Boxes { boxes: &boxes, opaque: false })];
    let rays = [
        Ray::new([0.0, 0.0, -5.0], [0.0, 0.0, 1.0], 100.0),
        // From inside the box.
        Ray::new([0.25, -0.5, 0.0], [0.3, 0.2, 1.0], 100.0),
    ];
    for (ray, a) in rays.iter().zip(trace(&host, ray_flags::NONE, 0, &instances, &rays)) {
        assert_eq!(a.first, 1, "{ray:?}: the box is a candidate: {a:?}");
        assert_eq!(a.status, committed::PROCEDURAL_PRIMITIVE_HIT, "{ray:?}");
        assert_eq!(a.t.to_bits(), 0, "{ray:?}: CommittedRayT is 0");
        assert_eq!(a.id, 9, "{ray:?}");
    }
}

/// A query forced non-opaque (`FORCE_NON_OPAQUE`, the driven walk's, `native.rs`) commits nothing
/// by itself: a ray through two parallel squares is presented both, as two candidates one
/// `Proceed` each, with nothing committed (`CommittedStatus` nothing, `CommittedRayT` the TMax) when
/// the program commits none; and when each is committed as it is presented, the committed
/// distance is the nearer square's, whichever the card presented first. A ray past both squares
/// is presented none.
#[test]
fn a_non_opaque_query_presents_every_triangle_the_ray_crosses() {
    let Some((host, _one)) = card() else { return };
    // Two squares across the z axis, at z = 3 and z = 7, each of two triangles.
    let square = |z: f32| [[-1.0, -1.0, z], [1.0, -1.0, z], [1.0, 1.0, z], [-1.0, -1.0, z], [1.0, 1.0, z], [-1.0, 1.0, z]];
    let (near, far) = (square(3.0), square(7.0));
    let instances = [
        instance(0, 0, Geometry::Triangles { vertices: &near, opaque: true }),
        instance(1, 0, Geometry::Triangles { vertices: &far, opaque: true }),
    ];
    let rays = [
        // through both squares, in the middle of their lower triangle
        Ray::new([0.5, -0.5, 0.0], [0.0, 0.0, 1.0], 100.0),
        // the same, the other way round (the far square first)
        Ray::new([0.5, -0.5, 20.0], [0.0, 0.0, -1.0], 100.0),
        // through none
        Ray::new([5.0, 5.0, 0.0], [0.0, 0.0, 1.0], 100.0),
        // short of the far one
        Ray::new([0.5, -0.5, 0.0], [0.0, 0.0, 1.0], 5.0),
    ];
    let counted = trace_with(&host, counting_program(ray_flags::FORCE_NON_OPAQUE), 0, &instances, &rays);
    assert_eq!(counted.iter().map(|a| a.first).collect::<Vec<_>>(), [2, 2, 0, 1], "the candidates presented: {counted:?}");
    for (ray, a) in rays.iter().zip(&counted) {
        assert_eq!(a.status, committed::NOTHING, "{ray:?}: nothing is committed by the card");
        assert_eq!(a.t.to_bits(), ray.t_max.to_bits(), "{ray:?}: CommittedRayT is TMax");
    }
    // Each committed as presented: the nearer square's distance, 3 from the first ray's origin, 13
    // from the second's.
    let committed_all = trace(&host, ray_flags::FORCE_NON_OPAQUE, 0, &instances, &rays);
    for (ray, want, a) in [(rays[0], 3.0f32, committed_all[0]), (rays[1], 13.0, committed_all[1]), (rays[3], 3.0, committed_all[3])] {
        assert_eq!(a.status, committed::TRIANGLE_HIT, "{ray:?}");
        assert!((a.t - want).abs() < 1e-4, "{ray:?}: the nearer square's distance {want}, got {}", a.t);
    }
    assert_eq!(committed_all[2].status, committed::NOTHING, "past both squares nothing is presented");
}

/// The console's nearest hit of `ray` among `triangles`, each tested with
/// its vertices in every order the builder may store them in (the three
/// rotations: the hit test's rounding depends on the order): the least
/// distance of any order that hits, None when no order of any triangle does.
fn console_nearest(triangles: &[[[f32; 3]; 3]], ray: &Ray) -> Option<f32> {
    let r = bvh::Ray::new(ray.origin, ray.direction, ray.t_max);
    let mut nearest: Option<f32> = None;
    for p in triangles {
        for k in 0..3 {
            let rotated = [p[k], p[(k + 1) % 3], p[(k + 2) % 3]];
            let [t, det, ..] = bvh::triangle(&rotated, &r);
            if t.is_finite() {
                let t = t / det;
                nearest = Some(nearest.map_or(t, |n| n.min(t)));
            }
        }
    }
    nearest
}

/// Rays through the shared edge of a square's two triangles, along its
/// outer borders and at its corners, a few ulps either side of each, from
/// several directions: inside the square the card hits where the console's
/// test hits and only there, no farther than [`EDGE_SLACK`] past it; on the
/// border it may leave out a ray exactly on it (see the module notes).
#[test]
fn the_card_hits_where_the_console_hits_at_edges_and_borders() {
    let Some((host, _one)) = card() else { return };
    let (a, b, c, d) = ([-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]);
    let triangles = [[a, b, c], [a, c, d]];
    let vertices: Vec<[f32; 3]> = triangles.iter().flatten().copied().collect();
    let instances = [instance(0, 0, Geometry::Triangles { vertices: &vertices, opaque: true })];
    // Points on the diagonal, the four borders and the corners.
    let mut points = Vec::new();
    for i in 0..=16 {
        let s = -1.0 + i as f32 / 8.0;
        points.extend([[s, s], [s, -1.0], [s, 1.0], [-1.0, s], [1.0, s]]);
    }
    // Each nudged by up to two ulps either way in x, then in y.
    let nudge = |x: f32, n: i32| (0..n.unsigned_abs()).fold(x, |x, _| if n > 0 { x.next_up() } else { x.next_down() });
    let mut targets = Vec::new();
    for &[x, y] in &points {
        for n in -2..=2 {
            targets.push([nudge(x, n), y]);
            if n != 0 {
                targets.push([x, nudge(y, n)]);
            }
        }
    }
    let directions = [[0.0, 0.0, 1.0], [0.3, 0.2, 1.0], [-0.7, 0.1, 0.5], [0.01, -0.02, 1.0], [0.6, -0.6, 0.2]];
    // (whether a point is within a few ulps of the square's outer border)
    let near_one = |v: f32| (v.abs() - 1.0).abs() <= 8.0 * f32::EPSILON;
    let mut rays = Vec::new();
    let mut on_border = Vec::new();
    for dir in directions {
        for &[x, y] in &targets {
            // The origin 4 directions back from the point.
            let origin = [x - 4.0 * dir[0], y - 4.0 * dir[1], -4.0 * dir[2]];
            rays.push(Ray::new(origin, dir, 100.0));
            on_border.push(near_one(x) || near_one(y));
        }
    }
    let answers = trace(&host, ray_flags::NONE, 0, &instances, &rays);
    // Rays the console hits; of them those the card misses, inside the
    // square and at its border; rays the card hits and the console does not;
    // and how far past the console's nearest the card's distance is.
    let (mut hits, mut missed_inside, mut missed_border, mut extra, mut worst) = (0, Vec::new(), 0, Vec::new(), 0.0f32);
    for ((ray, a), &border) in rays.iter().zip(&answers).zip(&on_border) {
        let card_hits = a.status == committed::TRIANGLE_HIT;
        let Some(console) = console_nearest(&triangles, ray) else {
            if card_hits {
                extra.push(*ray);
            }
            continue;
        };
        hits += 1;
        match (card_hits, border) {
            (true, _) => worst = worst.max((a.t - console) / console),
            (false, true) => {
                missed_border += 1;
                // A straight ray meets the plane where it starts: such a miss
                // is exactly on the border, never an ulp inside it.
                if ray.direction == [0.0, 0.0, 1.0] {
                    let [x, y, _] = ray.origin;
                    assert!(x.abs() == 1.0 || y.abs() == 1.0, "the card misses inside the border: {ray:?}");
                }
            }
            (false, false) => missed_inside.push(*ray),
        }
    }
    eprintln!(
        "{} rays, the console hits {hits}; the card misses {} inside and {missed_border} at the border; hits {} the console misses; farthest past the console's: {worst:e}",
        rays.len(),
        missed_inside.len(),
        extra.len()
    );
    assert!(hits > rays.len() / 2, "most rays hit the square");
    assert!(missed_inside.is_empty(), "the card misses where the console hits: {:?}", &missed_inside[..missed_inside.len().min(8)]);
    assert!(extra.is_empty(), "the card hits where the console misses: {:?}", &extra[..extra.len().min(8)]);
    assert!(worst <= EDGE_SLACK, "the card's distance is {worst:e} past the console's");
}
