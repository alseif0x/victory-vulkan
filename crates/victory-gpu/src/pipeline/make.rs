//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost. Passes over the
//! screen (no vertex input, no depth) have workers and a longer budget of
//! their own ([`screen_budget`]): the title fills its lighting tables with
//! such draws once, at the world's first frame, and behind a world's worth of
//! pipelines they were dropped; that run had no lamps and no diffuse light to
//! its end (run textures-d2, the first after a new translation; Belobug
//! 18e57db8 found the same).

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    /// Taken by a worker from [`Queue::slow`].
    was_slow: AtomicBool,
    /// Taken by a worker from the early or the slow list ([`keep_free`]).
    was_unasked: AtomicBool,
    /// A compute one taken by a worker from [`Queue::early`] or
    /// [`Queue::slow`] while [`compute_kept`] is on.
    was_early_compute: AtomicBool,
    /// Taken by a worker from the resolves' own line ([`Queue::resolves`]).
    as_resolve: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    key: String,
    used: AtomicBool,
    /// A pass over the screen ([`GraphicsState::screen_pass`]) or a confirmed
    /// opening-scene / bake producer that must never sit behind cold RT shaders.
    screen: bool,
    /// A skinned mesh ([`GraphicsState::skinned`]): a person's skin, hair,
    /// or body, waited for like a pass over the screen ([`character_wait`]).
    character: bool,
    /// Confirmed first-scene / bake producer prepared early even on a cold cache.
    scene_input: bool,
    /// Why this pipeline is intentionally skipped (e.g. RT resolve without BVH).
    left_out: Option<&'static str>,
    /// When a draw or dispatch first asked for it ([`stamp`]; 0: none has),
    /// and when it was put on [`Queue::requested`] (0: it was not). Both for
    /// [`skip_wait`].
    asked_ms: AtomicU64,
    queued_ms: AtomicU64,
    /// Set by [`ready`] for a first use while [`first_use_first`] is on:
    /// [`Queue::push_as`] then puts it at the front of the requested line.
    first_use: AtomicBool,
    /// A compute program known to take seconds to make ([`long_compute`]).
    long: bool,
    /// A per-material ray-tracing resolve (`CS_RaytracingResolve`): when
    /// requested it goes on [`Queue::resolves`], behind the other requested
    /// pipelines ([`resolve_split`]).
    resolve: bool,
    /// The last title frame a draw asked for it and found it not made
    /// ([`newest`]).
    asked_frame: AtomicU64,
    /// The worker thread making it now (its Windows thread id, and `1 << 32`
    /// for a worker of passes over the screen alone; 0: none), and how many
    /// draws are waiting for it this moment ([`boost`]).
    maker: AtomicU64,
    waiters: AtomicU32,
    /// One build at a time: a build the memory guard put off leaves `made`
    /// unset (so it is made again), which `OnceLock::get_or_init` alone cannot
    /// do.
    building: Mutex<()>,
    /// Until when (`crate::host::now_ms`) a compile put off for the PC's low
    /// memory is not tried again.
    retry_at: AtomicU64,
    /// The first frame whose draw of this pass over the screen was dropped
    /// after the whole wait (`u64::MAX`: none, or already drawn since).
    screen_dropped: AtomicU64,
    /// Draws dropped while it was not made yet ([`most_dropped`]).
    dropped_draws: AtomicU64,
    /// A pass over the screen whose wait ran out ([`screen_wait_once`]).
    ran_out: AtomicBool,
    /// Built speculatively on `"victory-vk-spec-cs"` into the Vulkan background PSO queue;
    /// cleared and promoted to `urgent` on first real use in [`ready`]/[`now`]/[`made_or_start`].
    was_speculative: AtomicBool,
}

/// Whether a compute shader of the pipeline carries `name`, a pipeline from
/// pieces by the book's record of its program (`Shader::has_name`).
fn named(shaders: &[Arc<Shader>], name: &[u8]) -> bool {
    shaders.iter().any(|s| s.stage == "compute" && s.has_name(name))
}

/// The compute programs that take 7 to 30 s each to make on a cold cache,
/// before the slow list knows any of them ([`compute_first`]).
fn long_compute(shaders: &[Arc<Shader>]) -> bool {
    named(shaders, b"CS_RaytracingResolve") || named(shaders, b"CS_GatherRaymarchedLocalLights")
}

/// Compute shader classes that only feed or walk ray-tracing structures and
/// produce unused work when the structure builder is off and every ray misses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeadRtKind {
    /// `CSComputeSkinning*`: poses animated meshes solely for BVH input.
    /// Non-RT skinning (`CS_PedStandardSkinning*`, `CS_PosOnlyLodSkinning*`,
    /// `computeclothSkinning`) uses different names and never matches.
    Skin,
    /// `CSGenerateHairVB`: generates hair geometry for BVH input.
    Hair,
    /// `CS_ScreenProbes_TraceRays*_BVH*`: traces screen probes against BVH
    /// (voxel and fallback forms do not walk BVH and must keep running).
    ProbeTraceBvh,
    /// `CS_RaytraceVBuffer*` (non-Voxels, non-Fallback): traces reflections
    /// against BVH.
    RaytraceVBuffer,
    /// `CS_Primary_GatherCopy`: primary probe gather/copy (opt-in skip via
    /// `VICTORY_RT_SKIP_GATHER_COPY=1`).
    PrimaryGatherCopy,
}

fn dead_rt_kind(container: &[u8]) -> Option<DeadRtKind> {
    let has = |needle: &[u8]| container.windows(needle.len()).any(|w| w == needle);
    if has(b"CSComputeSkinning") {
        Some(DeadRtKind::Skin)
    } else if has(b"CSGenerateHairVB") {
        Some(DeadRtKind::Hair)
    } else if has(b"CS_ScreenProbes_TraceRays")
        && has(b"_BVH")
        && !has(b"Voxels")
        && !has(b"Fallback")
    {
        Some(DeadRtKind::ProbeTraceBvh)
    } else if has(b"CS_RaytraceVBuffer") && !has(b"Voxels") && !has(b"Fallback") {
        Some(DeadRtKind::RaytraceVBuffer)
    } else if has(b"CS_Primary_GatherCopy") {
        Some(DeadRtKind::PrimaryGatherCopy)
    } else {
        None
    }
}

/// Configuration for opt-in skipping of ray-tracing compute passes while the
/// structure builder is off. Independently selectable from `VICTORY_BVH_NO_HIT`
/// so miss-only shaders and skipped producers can be A/B compared separately
/// against the same baseline; always off when `VICTORY_BVH_BUILDER=1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeadRtPolicy {
    skip_dead: bool,
    skip_gather_copy: bool,
}

impl DeadRtPolicy {
    fn from_env(
        builder_env: Option<&std::ffi::OsStr>,
        skip_dead_env: Option<&std::ffi::OsStr>,
        skip_gather_copy_env: Option<&std::ffi::OsStr>,
    ) -> Self {
        let builder_on = builder_env.is_some_and(|v| v == "1");
        let skip_dead = !builder_on && skip_dead_env.is_some_and(|v| v == "1");
        let skip_gather_copy = !builder_on && skip_gather_copy_env.is_some_and(|v| v == "1");
        Self {
            skip_dead,
            skip_gather_copy,
        }
    }

    fn current() -> Self {
        static POLICY: OnceLock<DeadRtPolicy> = OnceLock::new();
        *POLICY.get_or_init(|| {
            let policy = Self::from_env(
                std::env::var_os("VICTORY_BVH_BUILDER").as_deref(),
                std::env::var_os("VICTORY_RT_SKIP_DEAD").as_deref(),
                std::env::var_os("VICTORY_RT_SKIP_GATHER_COPY").as_deref(),
            );
            if policy.skip_dead || policy.skip_gather_copy {
                tracing::info!(
                    skip_dead = policy.skip_dead,
                    skip_gather_copy = policy.skip_gather_copy,
                    "opt-in ray-tracing compute pass skipping enabled while BVH builder is off"
                );
            }
            policy
        })
    }
}

fn dead_rt_left_out(shaders: &[Arc<Shader>], policy: DeadRtPolicy) -> Option<&'static str> {
    if !policy.skip_dead && !policy.skip_gather_copy {
        return None;
    }
    for shader in shaders {
        if shader.stage != "compute" {
            continue;
        }
        match dead_rt_kind(&shader.container) {
            Some(DeadRtKind::Skin) if policy.skip_dead => {
                return Some("ray-tracing skinning pass without BVH, left out");
            }
            Some(DeadRtKind::Hair) if policy.skip_dead => {
                return Some("ray-tracing hair geometry pass without BVH, left out");
            }
            Some(DeadRtKind::ProbeTraceBvh) if policy.skip_dead => {
                return Some("screen-probe BVH trace pass without BVH, left out");
            }
            Some(DeadRtKind::RaytraceVBuffer) if policy.skip_dead => {
                return Some("ray-tracing vbuffer pass without BVH, left out");
            }
            Some(DeadRtKind::PrimaryGatherCopy) if policy.skip_gather_copy => {
                return Some("primary probe gather-copy pass without BVH, left out");
            }
            _ => {}
        }
    }
    None
}

/// Shader hashes whose pipelines are left out in every build
/// (`VICTORY_LEAVE_OUT=<16 hex digits>[,..]`; `VICTORY_SKIP_PIPELINES` does
/// the same in diagnostics builds only). The decal heap's
/// `CS_DefragHeap_ComputeRelocations` (02384a60fda6f2d0), translatable for
/// 32-lane hosts through host waves that meet by spinning, took 11.85 ms of
/// the card a frame in the first gameplay area (timing run, 2026-11-26).
/// The hashes are those of the title's own containers, and a pipeline made
/// from pieces (`VICTORY_PIPELINE_PIECES=1`) is left out when the title's
/// container of the same program is named (`Shader::is`).
fn leave_out() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        std::env::var("VICTORY_LEAVE_OUT")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .collect()
    })
}

/// The light in the water's volume, in tiles (`water_shading:CS_TransmissionVolumetrics_Tiled`
/// and `_Tiled_LocalLights`, the title's 1.0.2.1): programs of one 64-lane wave a group, which a
/// host of 32-lane waves gets in the wave-wide form only (`victory_shader::emit`, 4 and 7
/// branches taken wave-wide). In that form they leave whole tiles of open water dark, around
/// boats, along shores and under bridges, and take about 15 ms of the card a frame (RTX 5070,
/// runs r_water1 and r_water3 of 2026-11-26: 25 fps with them, 30 without, the blocks gone;
/// fxceless/victory-fork's README of 2026-11-27 names the same two programs and form). Left
/// out there, the water has no light of its own depth (darker, bluer) and no blocks.
/// foxhound 0.2.0-pre.3 fixed the blocks (64-lane programs on 32-lane waves:
/// `VICTORY_LOOPS_WAVE`, `VICTORY_LDS_FIRST_INIT`), so they run now unless
/// `VICTORY_WATER_LIGHT=0` (an empty value, an earlier version's saved OFF, runs them too).
const WATER_LIGHT: [&str; 2] = ["5dc3b25986622949", "6f225b641c5b0708"];

fn water_light_left_out(shaders: &[Arc<Shader>]) -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| std::env::var_os("VICTORY_WATER_LIGHT").is_some_and(|v| v == "0"))
        && victory_shader::emit::host_settings()[0] == 32
        && shaders.iter().any(|s| WATER_LIGHT.iter().any(|h| s.is(h)))
}

/// Whether the title's own ray tracing is asked for: its structure builder
/// runs (`VICTORY_BVH_BUILDER=1`), which `VICTORY_RT_NATIVE=1` asks for as
/// well (the title's calls of the builder then also go through
/// `victory_hle::modules::bvh_builder`). With neither, nothing changes.
pub(super) fn builder_asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| {
        ["VICTORY_BVH_BUILDER", "VICTORY_RT_NATIVE"]
            .iter()
            .any(|name| std::env::var_os(name).is_some_and(|v| v == "1"))
    })
}

/// Draws and dispatches of the ray-tracing structure builder's stages dropped
/// because the builder is off, counted as left out on purpose (for the frame
/// line), so that real drops show there on their own.
pub(crate) fn count_left_out() {
    LEFT_OUT.fetch_add(1, Ordering::Relaxed);
}

/// `VICTORY_PIPELINE_FIRST_USE=1` (off by default): a pipeline's first use is
/// not given up for the backlog ([`backlog`], [`Skip::Behind`]) and goes to the
/// front of [`Queue::requested`]. A pass the title runs once (the face rig's
/// set-up compute, a hair simulation's start) is never asked for a second
/// time; dropped while its pipeline is still being made, it is lost for the
/// session (run play-20261127-103939: heads missing after a cold start). The
/// frame's budget still bounds the wait, so this narrows the window in which
/// such a dispatch is lost; it does not close it.
fn first_use_first() -> bool {
    crate::asked_for!("VICTORY_PIPELINE_FIRST_USE")
}

fn left_out(shaders: &[Arc<Shader>], dead_rt: DeadRtPolicy) -> Option<&'static str> {
    if !leave_out().is_empty() && shaders.iter().any(|s| leave_out().iter().any(|h| s.is(h))) {
        return Some("named in VICTORY_LEAVE_OUT, left out");
    }
    if water_light_left_out(shaders) {
        return Some("the water's tiled light on a host of 32-lane waves, left out (VICTORY_WATER_LIGHT=0)");
    }
    static SKIP_RT_RESOLVE: OnceLock<bool> = OnceLock::new();
    let skip_rt = *SKIP_RT_RESOLVE.get_or_init(|| {
        if builder_asked() {
            return false;
        }
        // Without BVH, ~1,000 CS_RaytracingResolve shaders shade no hits while
        // clogging the cold compiler queue; skip unless VICTORY_RT_RESOLVE=1.
        std::env::var_os("VICTORY_RT_RESOLVE").is_none_or(|v| v == "0")
    });
    if skip_rt && named(shaders, b"CS_RaytracingResolve") {
        return Some("shades ray-tracing hits without BVH, left out");
    }
    // The screen probes' ray activation runs without the structure builder
    // too: left out, the probes kept stale values and surfaces lit mostly by
    // them took a magenta or violet cast (papers on a wall, irises), at no
    // frame-rate gain (bisected and measured by a tester, issue #2 of the
    // public repository, 2026-11-27). `VICTORY_ACTIVATE_RAYS=0`: left out,
    // as before.
    static SKIP_ACTIVATE_RAYS: OnceLock<bool> = OnceLock::new();
    let skip_activate =
        *SKIP_ACTIVATE_RAYS.get_or_init(|| std::env::var_os("VICTORY_ACTIVATE_RAYS").is_some_and(|v| v == "0"));
    if skip_activate && named(shaders, b"CS_ScreenProbes_ActivateRays") {
        return Some("ray activation shader without BVH, left out");
    }
    if let Some(reason) = dead_rt_left_out(shaders, dead_rt) {
        return Some(reason);
    }
    None
}

/// The programs of the first scene's producers, by the hashes of the title's
/// own containers (`Shader::is` also matches them when made from pieces).
const SCENE_INPUT: [&str; 6] = [
    "970c4fbb3b017c0e",
    "068c90badc86f1fd",
    "e4a7e088c7780ce8",
    "ebe4e53f031f5249",
    "2cc4c197ee29e291",
    "369cbe906ea72764",
];

/// Confirmed first-scene producers. Prepare these at creation even on a cold
/// launch so cutscene lighting, tiling, and bakes never miss their first frame.
///
/// `61e54e90adccaf6a` is the compute program that builds the heads' blend-shape
/// map, which the title dispatches once: a dispatch dropped while its pipeline
/// was still being made left the faces without their skin, eyes and teeth
/// floating (the pipeline was made 29.8 s after its first bind on an RTX 4090,
/// TaynanGT/Vice-Tay#372; avatarmanz/VIctory-7900XTX#166). Made at creation it
/// was ready 48 s before that bind there.
fn scene_input(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|s| {
        SCENE_INPUT
            .iter()
            .chain(crate::draw::BAKE_PIXEL_SHADERS.iter())
            .chain(std::iter::once(&HEAD_BLEND_SHAPE_MAP))
            .any(|h| s.is(h))
    })
}

/// The compute program that builds the heads' blend-shape map ([`scene_input`]).
const HEAD_BLEND_SHAPE_MAP: &str = "61e54e90adccaf6a";

/// Whether GPU culling-chain pipelines (depth pyramid / HiZ, cull-arg resets,
/// meshlet/prop/tree/grass batch cullers, visibility & cull mask passes) are
/// started early and prioritized on screen workers so culling dispatches never
/// drop behind cold shaders (ported from VODKA v0.7.1 `cullfirst.rs`).
/// On by default; disable with `VICTORY_CULL_FIRST=0` or `LARP_CULL_FIRST=0`.
fn cull_first_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_CULL_FIRST")
            .ok()
            .or_else(|| std::env::var("LARP_CULL_FIRST").ok());
        let on = !matches!(
            raw.as_deref().map(str::trim),
            Some("0" | "off" | "false" | "OFF" | "FALSE")
        );
        tracing::info!(
            on,
            "culling: depth-pyramid and batch-cull pipelines prioritize early compilation (VICTORY_CULL_FIRST)"
        );
        on
    })
}

/// Program name embedded in a shader container (`group:Name_hash`, before `_Wrapped`).
fn cull_program_name(container: &[u8]) -> Option<&str> {
    const END: &[u8] = b"_Wrapped";
    let at = container.windows(END.len()).position(|w| w == END)?;
    let start = container[..at]
        .iter()
        .rposition(|&b| !(b.is_ascii_alphanumeric() || b == b'_' || b == b':'))
        .map_or(0, |i| i + 1);
    (at - start >= 4)
        .then(|| std::str::from_utf8(&container[start..at]).ok())
        .flatten()
}

/// Program name without its `group:` prefix and `_8hex` suffix.
fn cull_bare(name: &str) -> &str {
    let name = name.rsplit(':').next().unwrap_or(name);
    match name.rsplit_once('_') {
        Some((head, tail)) if tail.len() == 8 && tail.bytes().all(|b| b.is_ascii_hexdigit()) => head,
        _ => name,
    }
}

/// Whether `name` belongs to the frame's depth-pyramid / batch-culling chain.
fn cull_in_chain(name: &str) -> bool {
    let n = cull_bare(name);
    let has = |s: &str| n.contains(s);
    has("DepthPyramid")
        || has("DownsampleMinDepth")
        || has("HiZ")
        || has("Hiz")
        || has("BatchCull")
        || has("CullMeshlets")
        || has("CulledMeshlet")
        || has("BatchCSCull")
        || has("BatchNoCull")
        || has("CullMaskPass")
        || n == "CS_Visibility"
}

fn cull_of_container(stage: &str, container: &[u8]) -> bool {
    matches!(stage, "compute" | "pixel") && cull_program_name(container).is_some_and(cull_in_chain)
}

fn is_cull_chain(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|s| cull_of_container(s.stage, &s.container))
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        Self::new_with(shaders, graphics, DeadRtPolicy::current())
    }

    fn new_with(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Box<GraphicsState>>,
        dead_rt: DeadRtPolicy,
    ) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
        }
        key.update(graphics.as_ref().map(|g| g.describe()).unwrap_or_default().as_bytes());
        let scene_input = scene_input(&shaders);
        let cull = cull_first_on() && is_cull_chain(&shaders);
        let screen = (graphics.as_ref().is_some_and(|g| g.screen_pass())
            && shaders.iter().all(|s| s.stage != "mesh"))
            || scene_input
            || cull;
        let character = character_wait() && graphics.as_ref().is_some_and(|g| g.skinned());
        if character {
            let n = CHARACTERS.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(n, "skinned pipelines, waited for as passes over the screen (VICTORY_CHARACTER_WAIT)");
            }
        }
        let left_out = left_out(&shaders, dead_rt);
        let long = long_compute(&shaders);
        let resolve = named(&shaders, b"CS_RaytracingResolve");
        Pending {
            screen,
            character,
            scene_input,
            left_out,
            long,
            resolve,
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            was_slow: AtomicBool::new(false),
            was_unasked: AtomicBool::new(false),
            was_early_compute: AtomicBool::new(false),
            as_resolve: AtomicBool::new(false),
            asked_frame: AtomicU64::new(0),
            screen_dropped: AtomicU64::new(u64::MAX),
            dropped_draws: AtomicU64::new(0),
            ran_out: AtomicBool::new(false),
            was_speculative: AtomicBool::new(false),
            made: OnceLock::new(),
            key: key.finalize().to_hex()[..32].to_owned(),
            used: AtomicBool::new(false),
            asked_ms: AtomicU64::new(0),
            queued_ms: AtomicU64::new(0),
            first_use: AtomicBool::new(false),
            maker: AtomicU64::new(0),
            waiters: AtomicU32::new(0),
            building: Mutex::new(()),
            retry_at: AtomicU64::new(0),
        }
    }

    pub(super) fn key(&self) -> &str {
        &self.key
    }

    /// Why it is left out on purpose ([`left_out`]), as a run takes it: a
    /// pipeline written down ahead of a run (`known::note_compute`) and left
    /// out is never asked to be made, as a run never makes it.
    pub(super) fn left_out(&self) -> Option<&'static str> {
        self.left_out
    }

    /// Whether it goes to the screen list and waits up to the screen's
    /// budget.
    fn waits_as_screen(&self) -> bool {
        (self.screen || self.character) && screens_first()
    }

    fn make(&self) -> bool {
        self.make_with(|| {
            let began = Instant::now();
            // A panic in the translation or in the driver's compile is kept
            // here: let through, it ended the worker (or unwound into the
            // recording thread that made it itself), `made` stayed unset so
            // every later use waited or tried again, and the worker's
            // `WAITING` and `slow_now` were never given back, so the line was
            // never seen empty. Caught, the pipeline is what a refused one
            // is, and the bookkeeping after `make` runs as for any other.
            match contained(|| {
                let prev = CURRENT_PENDING_KEY.with(|cell| cell.borrow_mut().replace(self.key.clone()));
                let _key_guard = CurrentPendingKeyGuard(prev);
                HostPipeline::new(&self.shaders, self.graphics.as_deref())
            }) {
                Ok(made) => {
                    super::library::note_time(&self.key, began.elapsed().as_millis() as u64);
                    // The twin of a program of ours (`VICTORY_OURS=1`) is queued
                    // after the title's own pipeline is made: its compile and its
                    // pipeline state are on the worker `victory-ours-twin`, never
                    // on this thread, and until it is made the title's program runs.
                    if let Some(made) = &made {
                        made.queue_twin();
                    }
                    made
                }
                Err(why) => {
                    // (Once per pipeline: `made` is set by this and the
                    // initializer does not run for it again.)
                    tracing::error!(
                        key = %self.key,
                        shaders = %hashes(self),
                        why = %why,
                        "making a host pipeline panicked: its draws and dispatches go without it, as a refused one's do"
                    );
                    None
                }
            }
        })
    }

    /// Populates `self.made` under `self.building` if unset; returns `true` iff this call
    /// actually settled `self.made`.
    fn make_with(&self, build: impl FnOnce() -> Option<HostPipeline>) -> bool {
        let mut populated = false;
        {
            let _one = self.building.lock().unwrap_or_else(|e| e.into_inner());
            if self.made.get().is_none() {
                crate::memguard::take_deferred();
                // A failed translation must complete this queue entry and wake its waiters:
                // a panic left `made` empty for ever and the worker thread gone with it.
                // A compile no draw asked for (not asked, nobody waiting on it,
                // not on the screen list) gives the one compile place to one
                // a draw asked for (`compilemem::begin`).
                let unasked = self.asked_ms.load(Ordering::Relaxed) == 0
                    && self.waiters.load(Ordering::SeqCst) == 0
                    && !self.waits_as_screen();
                let (built, deferred) = match catch_unwind(AssertUnwindSafe(|| crate::compilemem::while_unasked(unasked, build))) {
                    Ok(pipeline) => (pipeline, crate::memguard::take_deferred()),
                    Err(_) => {
                        tracing::warn!(shaders = ?self.shaders, "host pipeline build panicked");
                        crate::memguard::take_deferred();
                        (None, false)
                    }
                };
                // Mark `was_speculative` strictly under `self.building` BEFORE `settle(&self.made, ...)`
                // so Release-Acquire synchronization through `OnceLock` guarantees any racing
                // `ready()`/`now()`/`made_or_start()` observes it cleanly and urgent builders
                // winning `self.building` first are never mis-tagged as speculative.
                let speculative_hit = built.is_some() && is_speculative_cs_build();
                if speculative_hit {
                    self.was_speculative.store(true, Ordering::Release);
                }
                if settle(&self.made, built, deferred) {
                    populated = true;
                } else {
                    if speculative_hit {
                        self.was_speculative.store(false, Ordering::Release);
                    }
                    if self.made.get().is_none() {
                        self.defer();
                    }
                }
            }
        }
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
        populated
    }
}

/// Runs `make`, and gives the panic's message instead if it panicked (the
/// text when the payload is a `&str` or a `String`, as `panic!` makes them).
/// The panic hook has already written it to the run's log by then ("panic
/// on thread"); this is for the line that says which pipeline it was.
fn contained<T>(make: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(make)).map_err(|payload| {
        // A formatted panic carries a `String`, a plain one a `&str`;
        // anything else (`panic_any`) has no text to give.
        if let Some(text) = payload.downcast_ref::<&str>() {
            (*text).to_owned()
        } else if let Some(text) = payload.downcast_ref::<String>() {
            text.clone()
        } else {
            "a panic with no message".to_owned()
        }
    })
}

/// How long a pipeline whose compile the memory guard put off waits before it
/// is tried again.
const RETRY_AFTER_MS: u64 = 1000;

/// Records what a build gave in `slot`, once: true if it was recorded. A build
/// that gave nothing because the memory guard put off its compile (`deferred`)
/// is not recorded: the pipeline is not refused, only not made yet, and the
/// next ask makes it. (A refusal of the host's own is recorded for the run.)
fn settle<T>(slot: &OnceLock<Option<T>>, built: Option<T>, deferred: bool) -> bool {
    if deferred && built.is_none() {
        return false;
    }
    slot.set(built).is_ok()
}

impl Pending {
    /// Whether a compile the memory guard put off waits for its time to be
    /// tried again.
    fn retry_waits(&self) -> bool {
        let at = self.retry_at.load(Ordering::Relaxed);
        at != 0 && crate::host::now_ms() < at
    }

    /// The build was put off for the PC's low memory: queued again by the next
    /// ask after [`RETRY_AFTER_MS`], not recorded as refused.
    fn defer(&self) {
        static SAID: AtomicU64 = AtomicU64::new(0);
        let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 || n.is_power_of_two() {
            tracing::warn!(
                shaders = ?self.shaders,
                so_far = n,
                "host pipeline not made: the PC is short of memory (memory guard); it is tried again {RETRY_AFTER_MS} ms later, its draws are dropped until then"
            );
        }
        PUT_OFF.fetch_add(1, Ordering::Relaxed);
        self.retry_at.store(crate::host::now_ms() + RETRY_AFTER_MS, Ordering::Relaxed);
        self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
    }
}

/// Why a pipeline has no host pipeline (diagnostics): left out on purpose
/// ([`left_out`]), its shaders that do not translate, else "refused" or
/// "being made"; `None` if it has one. (A pipeline left out is never made:
/// it was counted as "being made" in every frame, some 630 indirect
/// ray-tracing resolves a frame in gameplay, while no pipeline was queued.)
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    if let Some(why) = p.left_out {
        return Some(format!("left out on purpose: {why}"));
    }
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| s.refusal().is_some())
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// The hashes of the shaders `p` is made of.
pub(crate) fn hashes(p: &Pending) -> String {
    let hashes: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
    hashes.join("+")
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(500);
        tracing::info!(millis, "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// As [`wait_budget`], for passes over the screen (`VICTORY_SCREEN_WAIT_MS`,
/// 10 s; 0: like the others). Below the title's 30 s watchdog.
fn screen_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_SCREEN_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10_000);
        Duration::from_millis(millis)
    })
}

/// Whether passes over the screen go before the others.
fn screens_first() -> bool {
    !screen_budget().is_zero()
}

/// `VICTORY_CHARACTER_WAIT=1`: draws of skinned meshes wait for their
/// pipeline as passes over the screen do, instead of being dropped past the
/// frame's budget. On a cold library a character's body was missing for
/// seconds while its pipeline was made. Off: they wait as other draws, as
/// before.
fn character_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CHARACTER_WAIT").is_some_and(|v| v == "1"))
}

/// Skinned pipelines seen ([`character_wait`]).
static CHARACTERS: AtomicU64 = AtomicU64::new(0);

/// `VICTORY_SCREEN_EARLY=1`: a pass over the screen goes in the screen list
/// when the title creates it, not only once a draw asks for it, so it is not
/// queued behind the slow list or behind the requests of other draws. Screen
/// passes had sat 104 s in the queue behind about 2,100 slow-list creates,
/// their waits ran out 10 s at a time, and the title's 30 s watchdog killed
/// it. Off by default.
fn screen_early() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCREEN_EARLY").is_some_and(|v| v == "1"))
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Draws and dispatches (direct and indirect) asked of a pipeline left out on
/// purpose ([`left_out`]), since the last [`take_left_out`].
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);

/// See [`LEFT_OUT`] (for the frame line).
pub(crate) fn take_left_out() -> u64 {
    LEFT_OUT.swap(0, Ordering::Relaxed)
}

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    if p.left_out.is_some() {
        LEFT_OUT.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
    }
    if p.made.get().is_none() {
        // (Noted on every call until it is: beside `used` above, a second
        // thread could find `used` set and the time not yet.)
        let first = p.asked_ms.load(Ordering::Relaxed) == 0
            && p.asked_ms.compare_exchange(0, stamp(), Ordering::Relaxed, Ordering::Relaxed).is_ok();
        if first && first_use_first() {
            p.first_use.store(true, Ordering::Relaxed);
        }
        let frame = crate::frame::current();
        p.asked_frame.store(frame, Ordering::Relaxed);
        start(p, REQUESTED);
        // (A compile put off for memory is not waited for: nothing makes it
        // until its pause is over.)
        if !p.retry_waits() {
            if p.graphics.is_none() && compute_waits() && compute_room(frame) {
                // Made here, or waited for while a worker makes it.
                let began = Instant::now();
                p.make();
                compute_spent(frame, began.elapsed());
            } else {
                let frame = crate::frame::current();
                wait(p, frame, first);
                if p.graphics.is_some() && p.made.get().is_none() {
                    p.dropped_draws.fetch_add(1, Ordering::Relaxed);
                }
                if p.made.get().is_none() {
                    dropped(p, frame);
                }
            }
        }
    }
    if p.screen && p.screen_dropped.load(Ordering::Relaxed) != u64::MAX {
        screen_drawn(p);
    }
    let hp = p.made.get()?.as_ref()?;
    promote_if_speculative(p, hp);
    Some(hp)
}

/// [`crate::host::now_ms`], never 0 (its first call returns 0): 0 stands for
/// "never" where these are kept.
fn stamp() -> u64 {
    crate::host::now_ms().max(1)
}

/// How long ago `then` ([`stamp`]) was; `None` for 0.
fn since(then: u64, now: u64) -> Option<Duration> {
    (then != 0).then(|| Duration::from_millis(now.saturating_sub(then)))
}

/// Why [`wait`] does not wait ([`skip_wait`]).
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Skip {
    /// It was first asked for longer ago than a frame's budget.
    Old,
    /// No worker has it, and the oldest requested pipeline no worker has
    /// taken has stood for longer than a frame's budget.
    Behind,
}

/// Whether a wait for a pipeline can be given up before it begins, because it
/// cannot end within `budget`: `in_hand` is whether a worker is making it,
/// `front` how long the oldest entry of [`Queue::requested`] has stood there
/// (`None`: the list is empty), `asked` how long ago it was first asked for
/// (`None`: just now).
///
/// A pipeline that was asked for a whole budget ago was waited for then (or
/// was skipped for the reason below) and is still not made: a wait in every
/// later frame only holds the list. And while the front of the line has stood
/// a whole budget with no worker free for it, one behind it that no worker has
/// begun cannot be made in a budget either. A burst of new pipelines on a warm
/// cache has a young front (the workers take them within milliseconds), so its
/// first uses keep their waits; the length of the line says nothing of that
/// and is not asked.
fn skip_wait(in_hand: bool, front: Option<Duration>, asked: Option<Duration>, budget: Duration) -> Option<Skip> {
    if asked.is_some_and(|asked| asked > budget) {
        Some(Skip::Old)
    } else if !in_hand && front.is_some_and(|front| front > budget) {
        Some(Skip::Behind)
    } else {
        None
    }
}

/// When the oldest entry of [`Queue::requested`] was put there ([`stamp`]; 0:
/// the list is empty). Written under [`QUEUE`]'s lock, read by [`wait`]
/// without it.
static FRONT_MS: AtomicU64 = AtomicU64::new(0);

/// The same for the front of [`Queue::resolves`] (0: empty). With the split
/// ([`resolve_split`]) a resolve queues behind resolves only, so this is the
/// age its [`Skip::Behind`] rule reads.
static RESOLVES_FRONT_MS: AtomicU64 = AtomicU64::new(0);

/// Whether [`wait`] counts what it does and says so every few seconds:
/// `VICTORY_PIPELINE_WAIT_ONCE=1` or `=count` (the latter changes nothing
/// else, for the run to compare with).
fn waits_counted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_ONCE").is_some_and(|v| v == "1" || v == "count"))
}

/// Since the last line of [`waits_said`]: waits begun, microseconds waited,
/// waits that ended with the budget and no pipeline, waits not begun for
/// [`Skip::Old`], for [`Skip::Behind`], and those of the latter that were the
/// pipeline's first use.
static WAITS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// One line of [`WAITS`] at most every five seconds, from the thread that
/// ends a wait then (a list thread of ours, or a recording thread).
fn waits_said() {
    static SAID_MS: AtomicU64 = AtomicU64::new(0);
    let (now, last) = (stamp(), SAID_MS.load(Ordering::Relaxed));
    if now.saturating_sub(last) < 5_000 || SAID_MS.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let n: Vec<u64> = WAITS.iter().map(|n| n.swap(0, Ordering::Relaxed)).collect();
    tracing::info!(
        "waits for host pipelines by draws and dispatches in the last {:.1} s: {} begun, {} ms waited in all, {} ended with \
         the budget and no pipeline; not waited for: {} first asked for longer ago than the budget, {} behind a line that \
         stood longer than the budget ({} of them a first use); {} being made (VICTORY_PIPELINE_WAIT_ONCE=1 leaves those \
         waits out, =count only counts)",
        now.saturating_sub(last) as f64 / 1e3,
        n[0],
        n[1] / 1000,
        n[2],
        n[3],
        n[4],
        n[5],
        waiting(),
    );
}

/// The host pipeline if it is made; otherwise queues it (on first use) and
/// returns `None` at once, for a draw that has another pipeline to fall back
/// on meanwhile.
pub(crate) fn made_or_start(p: &Arc<Pending>) -> Option<&HostPipeline> {
    if p.left_out.is_some() {
        return None;
    }
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
    }
    match p.made.get() {
        Some(made) => {
            if let Some(hp) = made.as_ref() {
                promote_if_speculative(p, hp);
            }
            made.as_ref()
        }
        None => {
            start(p, REQUESTED);
            None
        }
    }
}

/// The pipelines a frame's draws were dropped for, logged when the next
/// frame drops one (at most 4 lines a second, `VICTORY_PIPELINE_DROP_LOG=0`:
/// none). A scene can drop hundreds of draws a frame for many frames in a
/// row; these say which pipelines they waited on.
#[derive(Default)]
struct Dropped {
    frame: u64,
    draws: u64,
    pipelines: std::collections::HashSet<usize>,
    keys: Vec<String>,
    logged_at: Option<Instant>,
    lines: u32,
    skipped: u64,
}

fn dropped(p: &Arc<Pending>, frame: u64) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_DROP_LOG").is_none_or(|v| v != "0")) {
        return;
    }
    static DROPPED: Mutex<Option<Dropped>> = Mutex::new(None);
    let mut d = DROPPED.lock().unwrap_or_else(|e| e.into_inner());
    let d = d.get_or_insert_with(Dropped::default);
    if d.frame != frame {
        if d.draws > 0 {
            let now = Instant::now();
            if d.logged_at.is_none_or(|at| now - at >= Duration::from_secs(1)) {
                d.logged_at = Some(now);
                d.lines = 0;
            }
            if d.lines < 4 {
                d.lines += 1;
                tracing::info!(
                    frame = d.frame,
                    draws = d.draws,
                    pipelines = d.pipelines.len(),
                    frames_not_logged = d.skipped,
                    keys = %d.keys.join(" "),
                    "draws dropped for pipelines not made yet"
                );
                d.skipped = 0;
            } else {
                d.skipped += 1;
            }
        }
        d.frame = frame;
        d.draws = 0;
        d.pipelines.clear();
        d.keys.clear();
    }
    d.draws += 1;
    if d.pipelines.insert(Arc::as_ptr(p) as usize) && d.keys.len() < 16 {
        d.keys.push(p.key.clone());
    }
}

/// Whether a dispatch waits for its compute pipeline until it is made,
/// whatever the frame's budget ([`wait_budget`]); a draw still waits within
/// the budget and is dropped while its pipeline is not there.
///
/// A dropped draw is drawn again in the next frame. A dropped dispatch may
/// not be: the title runs some compute passes once, when a scene changes
/// (a buffer reset or cleared), and what they leave is read for as long as
/// the scene lasts. In the prison corridor a compute program met for the
/// first time took 4.4 s to make on a 16 GB machine; its one dispatch was
/// dropped after the half second of budget, and the windows of the room
/// before stayed blended over the whole picture for minutes (run 195).
/// A wait of seconds once (the pipeline library has it on the next run)
/// against a picture wrong until the scene ends.
/// On by default; `VICTORY_PIPELINE_COMPUTE_WAIT=0`: within the budget, as
/// before.
fn compute_waits_most() -> Duration {
    static MOST: OnceLock<Duration> = OnceLock::new();
    *MOST.get_or_init(|| {
        let ms = std::env::var("VICTORY_PIPELINE_COMPUTE_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(3000);
        Duration::from_millis(ms)
    })
}

/// The frame [`compute_spent`] counts for, and what its dispatches waited
/// for their compute pipelines so far.
static COMPUTE_SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));

/// A delayed request or completion must leave a newer frame's budget intact.
fn compute_time_for_frame(spent: &mut (u64, Duration), frame: u64) -> Option<&mut Duration> {
    if spent.0 == u64::MAX || frame > spent.0 {
        *spent = (frame, Duration::ZERO);
    }
    (spent.0 == frame).then_some(&mut spent.1)
}

/// Whether a dispatch of `frame` may still wait for its compute pipeline
/// until it is made: after completed waits reach [`compute_waits_most`]
/// (`VICTORY_PIPELINE_COMPUTE_WAIT_MS`, 3000), later dispatches use the ordinary
/// budget. An inline call can still run over the remaining time. On a first
/// run, with nothing in the pipeline library,
/// one frame of the prologue met dozens of compute programs and made them
/// one after the other for over 30 s; the title's own watchdog ends the game
/// when its frames stop that long (the access violation at
/// `+0x23cf683`, #1031, #1428).
fn compute_room(frame: u64) -> bool {
    let mut spent = COMPUTE_SPENT.lock().unwrap_or_else(|e| e.into_inner());
    compute_time_for_frame(&mut spent, frame).is_some_and(|time| *time < compute_waits_most())
}

/// `took` was waited by a dispatch of `frame` for its compute pipeline.
fn compute_spent(frame: u64, took: Duration) {
    let mut spent = COMPUTE_SPENT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(time) = compute_time_for_frame(&mut spent, frame) else { return };
    *time += took;
    if *time >= compute_waits_most() && *time - took < compute_waits_most() {
        tracing::info!(frame, waited_ms = time.as_millis() as u64, "compute pipelines: this frame waited its most for them; the rest are made by the workers");
    }
}

fn compute_waits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_COMPUTE_WAIT").is_none_or(|v| v != "0"))
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    if p.left_out.is_some() {
        return false;
    }
    p.make();
    match p.made.get().and_then(Option::as_ref) {
        Some(hp) => {
            promote_if_speculative(p, hp);
            true
        }
        None => false,
    }
}

/// `VICTORY_PIPELINE_PREFETCH=0`: the early list's pipelines are started only
/// when the title creates them, as before.
fn prefetch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_PREFETCH").is_none_or(|v| v != "0"))
}

/// The early list's pipelines by key, made ready from the book of known
/// pipelines (`known::recipes`) before the title creates them, or as the
/// title created them first: one for each key, kept for the run.
static PREFETCHED: Mutex<Option<std::collections::HashMap<String, Arc<Pending>>>> = Mutex::new(None);

/// The pending pipeline for a title pipeline just described: the one made
/// ready for its key if there is one (it may be made already), else `p`.
///
/// Why: the title creates about 900 of the early list's pipelines only when
/// it loads a save, seconds before the world's first frame; loaded from the
/// library then, at 0.2 s each while the title's threads run, 150 were still
/// queued at that frame and the world came in at 3 to 15 fps for 30 to 45 s
/// (RTX 3060). Started from the book at the title's first pipeline, they
/// are loaded during the logos and the menu.
pub(crate) fn adopt(p: Pending) -> Arc<Pending> {
    if !prefetch_on() || !super::library::wanted_early(&p.key) {
        return Arc::new(p);
    }
    let mut map = PREFETCHED.lock().unwrap_or_else(|e| e.into_inner());
    map.get_or_insert_default().entry(p.key.clone()).or_insert_with(|| Arc::new(p)).clone()
}

/// Whether the startup `victory-pipeline-prefetch` pass has finished enqueuing `early` recipes
/// (or was skipped/disabled). Gated before starting idle-time speculative compute pre-warming.
static PREFETCH_DONE: AtomicBool = AtomicBool::new(false);

/// At the title's first pipeline: the early list's pipelines are described
/// from the book and started (once, on a thread of their own).
fn prefetch() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !prefetch_on() {
        PREFETCH_DONE.store(true, Ordering::Release);
        return;
    }
    ONCE.call_once(|| {
        let Some(dir) = super::library::folder() else {
            PREFETCH_DONE.store(true, Ordering::Release);
            return;
        };
        let spawned = std::thread::Builder::new().name("victory-pipeline-prefetch".into()).spawn(move || {
            let began = Instant::now();
            let wanted = super::library::early_keys();
            let recipes = super::known::recipes(&dir, &wanted);
            let described = recipes.len();
            let mut started = 0;
            for (shaders, graphics) in recipes {
                let p = adopt(Pending::new(shaders, graphics));
                if p.queue_state.load(Ordering::Relaxed) == NOT_QUEUED && p.made.get().is_none() {
                    started += 1;
                }
                early_start(&p);
            }
            PREFETCH_DONE.store(true, Ordering::Release);
            tracing::info!(
                wanted = wanted.len(),
                described,
                started,
                ms = began.elapsed().as_millis() as u64,
                "the early list's pipelines started from the book (VICTORY_PIPELINE_PREFETCH=0: not)"
            );
        });
        if spawned.is_err() {
            PREFETCH_DONE.store(true, Ordering::Release);
        }
    });
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it),
/// or if it is a confirmed opening-scene / bake producer.
pub(crate) fn early(p: &Arc<Pending>) {
    prefetch();
    early_start(p);
}

fn early_start(p: &Arc<Pending>) {
    if p.left_out.is_some() {
        return;
    }
    let screen = p.screen && screens_first() && screen_early();
    if !p.shaders.is_empty() && (p.scene_input || screen || super::library::wanted_early(&p.key)) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, if p.scene_input { REQUESTED } else { EARLY });
    }
}

/// Queues `p` for the workers at once, ahead of any draw or dispatch: for
/// pipelines that are all needed in the same instant (the structure
/// builder's, which run all or none). Nothing waits here; [`now`] waits
/// for one a worker has begun and makes one no worker has taken yet.
///
/// The builder's were made by [`now`] alone at first: one after the other
/// on the title's recording thread at the first builder dispatch, some
/// fifty programs at two to four a second on a cache that had none of
/// them. The frame stood for 32 s and the title's own watchdog (30 s)
/// ended the run.
pub(super) fn ahead(p: &Arc<Pending>) {
    // (One left out on purpose is never made; one without shaders has
    // nothing to make.)
    if p.left_out.is_some() || p.shaders.is_empty() {
        return;
    }
    start(p, REQUESTED);
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `VICTORY_PIPELINE_WAIT_SHARED=0` counts as before.
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

/// Workers raised to the title's priority for a waiting draw, since the start.
static BOOSTED: AtomicU64 = AtomicU64::new(0);

/// Whether the worker making a pipeline a draw waits for runs at the title's
/// own priority while the draw waits. Workers run at the lowest priority
/// (`VICTORY_PIPELINE_LOWEST`), below every title thread: at world entry the
/// title keeps every core busy, and a recording thread waiting for a
/// pipeline (up to `VICTORY_PIPELINE_WAIT_MS` of its frame) can stall behind
/// a starved worker for what a library load does in milliseconds. The waiting
/// thread does nothing meanwhile, so the worker takes its share; the priority
/// goes back when the wait ends, or at the worker's next pipeline. On by
/// default upstream; on this fork `VICTORY_PIPELINE_BOOST=1` (its scheduling
/// of the workers, first uses and slow extras, is measured without it).
fn boosting() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_BOOST").is_some_and(|v| v == "1"))
}

/// A worker's own priority between boosts.
fn base_priority(screens_only: bool) -> i32 {
    use windows_sys::Win32::System::Threading::{THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_LOWEST};
    let lowest = !screens_only && std::env::var_os("VICTORY_PIPELINE_LOWEST").is_none_or(|v| v != "0");
    if lowest { THREAD_PRIORITY_LOWEST } else { THREAD_PRIORITY_BELOW_NORMAL }
}

/// Sets the priority of the worker making `p`, if one is: the title's own
/// (`up`) or the worker's base again.
fn boost(p: &Pending, up: bool) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        OpenThread, SetThreadPriority, THREAD_PRIORITY_NORMAL, THREAD_SET_LIMITED_INFORMATION,
    };
    if !boosting() {
        return;
    }
    let maker = p.maker.load(Ordering::SeqCst);
    if maker == 0 {
        return;
    }
    let (id, screens_only) = (maker as u32, maker >> 32 != 0);
    // SAFETY: a thread of this process by id; the handle is closed here. A
    // worker that moved on meanwhile takes its base again at its next
    // pipeline.
    unsafe {
        let thread = OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, id);
        if thread.is_null() {
            return;
        }
        let priority = if up { THREAD_PRIORITY_NORMAL } else { base_priority(screens_only) };
        if SetThreadPriority(thread, priority) != 0 && up {
            BOOSTED.fetch_add(1, Ordering::Relaxed);
        }
        CloseHandle(thread);
    }
}

/// When a frame last reached our window, in microseconds from [`EPOCH`]
/// plus one (0: none yet), for [`held_room`].
static PRESENTED_US: AtomicU64 = AtomicU64::new(0);
static EPOCH: OnceLock<Instant> = OnceLock::new();
/// The present whose held frame was told of (one line per held frame).
static HELD_TOLD: AtomicU64 = AtomicU64::new(0);

fn since_epoch_us() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_micros() as u64
}

/// A frame reached our window.
pub(crate) fn presented() {
    if held_limit().is_some() {
        PRESENTED_US.store(since_epoch_us() + 1, Ordering::Relaxed);
    }
}

/// How long the title may go without a present before pipeline waits stop
/// (`VICTORY_HELD_FRAME_MS`, off by default). The title's GPU watchdog (the
/// thread at image+0x2215a60) counts 30 one-second looks at the frame tick
/// and then writes to address 0. Budgets are per title frame, so on a cold
/// library one frame that is held can still wait a whole budget for each of
/// several passes and stay held past 30 s.
fn held_limit() -> Option<Duration> {
    static LIMIT: OnceLock<Option<Duration>> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let millis = std::env::var("VICTORY_HELD_FRAME_MS")
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()?;
        tracing::info!(millis, "pipeline waits stop once a frame is held this long");
        (millis > 0).then(|| Duration::from_millis(millis))
    })
}

/// What is left of [`held_limit`] since the last present (`None`: no limit,
/// or nothing presented yet). Past it, says so once for that present.
fn held_room() -> Option<Duration> {
    let limit = held_limit()?;
    let at = PRESENTED_US.load(Ordering::Relaxed);
    if at == 0 {
        return None;
    }
    let held = Duration::from_micros(since_epoch_us().saturating_sub(at - 1));
    let room = limit.saturating_sub(held);
    if room.is_zero() && HELD_TOLD.swap(at, Ordering::Relaxed) != at {
        tracing::warn!(
            held_ms = held.as_millis() as u64,
            still_being_made = waiting(),
            "a frame held past VICTORY_HELD_FRAME_MS: its draws do not wait for pipelines until the next present"
        );
    }
    Some(room)
}

/// Whether a draw waits only for a pipeline a worker can make now: one
/// being made, or one queued while a worker is free. On a cold driver cache
/// the world's first 25 s had every worker in a driver compile of about
/// 10 s, 250 requested pipelines queued behind them, and each new one met
/// took the frame's whole 500 ms before its draws were dropped: 2 to 3 fps.
/// Its draws are dropped from the first frame on, as they were after the
/// wait. Passes over the screen keep waiting.
/// `VICTORY_PIPELINE_WAIT_FREE=1`: on. Off by default.
fn wait_free_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_FREE").is_some_and(|v| v == "1"))
}

/// Whether a pass over the screen whose wait ran out once is not waited for
/// again: its draws are dropped until a worker has made it, as other draws'
/// are past their budget. In one run's world loading every screen wait that
/// reached the 10 s budget ended without the pipeline (55 waits, 550 s) and
/// 34 of the 43 waits after such a one ran out again, while every wait under
/// 5 s got its pipeline. `VICTORY_SCREEN_WAIT_ONCE=1`; off by default.
fn screen_wait_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCREEN_WAIT_ONCE").is_some_and(|v| v == "1"))
}

/// `VICTORY_PIPELINE_WAIT_BACKLOG=n` (read once, unset by default): past
/// `n` pipelines queued, a draw's pipeline is not waited for at all and the
/// draw is dropped at once, as it is when the budget runs out. Unset, every
/// draw waits as before.
fn backlog() -> Option<u64> {
    static MOST: OnceLock<Option<u64>> = OnceLock::new();
    *MOST.get_or_init(|| {
        let most = std::env::var("VICTORY_PIPELINE_WAIT_BACKLOG").ok().and_then(|v| v.trim().parse::<u64>().ok());
        if let Some(most) = most {
            tracing::info!(most, "host pipelines are not waited for while more than this many are queued");
        }
        most
    })
}

/// Waits for `p` while frame `frame` has budget left; `first` is whether this
/// is the first time a draw or dispatch asks for it.
fn wait(p: &Pending, frame: u64, first: bool) {
    let screen = p.waits_as_screen();
    if screen && p.ran_out.load(Ordering::Relaxed) {
        return;
    }
    let budget = if screen { screen_budget() } else { wait_budget() };
    let room = held_room();
    if budget.is_zero() || room.is_some_and(|r| r.is_zero()) {
        return;
    }
    if !screen
        && wait_free_only()
        && p.queue_state.load(Ordering::Relaxed) != MAKING
        && GENERAL_BUSY.load(Ordering::Relaxed) >= GENERAL_WORKERS.load(Ordering::Relaxed)
    {
        return;
    }
    // with more queued than the workers can make within the budget, the
    // pipeline asked for here will not arrive in time, and waiting only
    // costs the frame: run 5 spent the whole 500 ms in every frame for two
    // minutes while 470 were queued (about 290 ms a frame, two frames in
    // the line), run 10 sat at 3 fps with 600 queued. passes over the
    // screen keep their own budget and workers.
    // (A first use keeps its wait under `VICTORY_PIPELINE_FIRST_USE=1`.)
    let keep = first && first_use_first();
    if !screen && !keep && backlog().is_some_and(|most| WAITING.load(Ordering::Relaxed) > most) {
        return;
    }
    // `VICTORY_PIPELINE_WAIT_ONCE=1` (off by default): a wait that cannot end
    // within the budget is not begun ([`skip_wait`]). Without it a thread
    // takes what is left of the frame's budget in every frame in which a
    // pipeline it draws with is unmade, whether or not a worker has it: the
    // list stands, the line behind it does, and the title waits at its
    // present. Up to about 215 ms a frame while pipelines asked for long ago
    // are unmade (run of 2026-11-26 with the title's ray tracing, the same
    // place before and after its queue ran empty: list threads 780 to 260 ms a
    // frame, the title at its presents 258 to 41 ms). A cold pipeline first
    // asked for while the workers keep up still costs one wait of up to the
    // budget, as before: of the two rules only the one about the line applies
    // to a first use, and a pass the title runs once is never asked for a
    // second time, so the rule about age cannot lose it. Passes over the
    // screen keep their own budget. Compiled and tested, not yet seen in a
    // run; the line of [`waits_said`] is what a run shows it by.
    let counted = !screen && waits_counted();
    if !screen && !keep && p.made.get().is_none() && crate::asked_for!("VICTORY_PIPELINE_WAIT_ONCE") {
        let now = stamp();
        let skip = skip_wait(
            p.queue_state.load(Ordering::Relaxed) == MAKING,
            since(
                if p.resolve && resolve_split() { &RESOLVES_FRONT_MS } else { &FRONT_MS }.load(Ordering::Relaxed),
                now,
            ),
            since(p.asked_ms.load(Ordering::Relaxed), now),
            budget,
        );
        if let Some(skip) = skip {
            if counted {
                WAITS[if skip == Skip::Old { 3 } else { 4 }].fetch_add(1, Ordering::Relaxed);
                if skip == Skip::Behind && first {
                    WAITS[5].fetch_add(1, Ordering::Relaxed);
                }
                waits_said();
            }
            return;
        }
    }
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now); of the passes over the screen too.
    static SPENT: [Mutex<(u64, Duration)>; 2] = [const { Mutex::new((u64::MAX, Duration::ZERO)) }; 2];
    let spent_of = &SPENT[usize::from(screen)];
    let shared = shared_budget();
    let left = {
        let mut spent = spent_of.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        let left = budget
            .saturating_sub(spent.1)
            .min(room.unwrap_or(Duration::MAX));
        if shared {
            spent.1 += left;
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    // A draw waits: the worker making it runs at the title's priority
    // meanwhile ([`boost`]).
    if p.waiters.fetch_add(1, Ordering::SeqCst) == 0 {
        boost(p, true);
    }
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    // A pipeline whose compile was put off for memory is not waited for: it
    // is paused for a second ([`Pending::defer`] stores the pause before it
    // takes `DONE` to wake us, and this is checked under `DONE`, so no wake
    // is lost), and the wait would only spend the budget on it.
    while p.made.get().is_none() && !p.retry_waits() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        let _span = crate::timeline::span("wait for demanded pipeline");
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(held);
    if p.waiters.fetch_sub(1, Ordering::SeqCst) == 1 && p.made.get().is_none() {
        boost(p, false);
    }
    let waited = started.elapsed().min(left);
    if counted {
        WAITS[0].fetch_add(1, Ordering::Relaxed);
        WAITS[1].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
        if p.made.get().is_none() {
            WAITS[2].fetch_add(1, Ordering::Relaxed);
        }
        waits_said();
    }
    if screen
        && screen_wait_once()
        && p.made.get().is_none()
        && !p.ran_out.swap(true, Ordering::Relaxed)
    {
        tracing::info!(
            ms = waited.as_millis() as u64,
            shaders = ?p.shaders,
            "a pass over the screen ran out its wait: later frames draw without it until it is made (VICTORY_SCREEN_WAIT_ONCE)"
        );
    }
    if screen && waited > Duration::from_millis(500) {
        tracing::info!(
            ms = waited.as_millis() as u64,
            made = p.made.get().is_some(),
            frame,
            formats = ?target_formats(p),
            character = p.character,
            shaders = ?p.shaders,
            "a pass over the screen was waited for (VICTORY_SCREEN_WAIT_MS=0: dropped past half a second a frame)"
        );
    }
    if screen && p.made.get().is_none() {
        let _ = p.screen_dropped.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed);
    }
    {
        let mut spent = spent_of.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            if shared {
                spent.1 = spent.1.saturating_sub(left - waited);
            } else {
                spent.1 += waited;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

/// The formats a draw with `p` draws into.
fn target_formats(p: &Pending) -> &[DXGI_FORMAT] {
    p.graphics.as_ref().map_or(&[], |g| &g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize])
}

/// Logs the first draw of a pass over the screen that finds its pipeline
/// made after a frame had dropped it: whether the title draws such a pass
/// again or only once (a lighting table filled once and never again).
#[cold]
fn screen_drawn(p: &Pending) {
    if p.made.get().is_none_or(Option::is_none) {
        return;
    }
    let first = p.screen_dropped.swap(u64::MAX, Ordering::Relaxed);
    if first != u64::MAX {
        tracing::info!(
            dropped_at = first,
            frame = crate::frame::current(),
            formats = ?target_formats(p),
            shaders = ?p.shaders,
            "a pass over the screen dropped after its wait is drawn"
        );
    }
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

/// How many workers may make pipelines at once that are known to take long
/// and that no draw has asked for: a quarter of them. On a fresh cache (a
/// change of the translator or the driver) the early list begins with
/// programs that take tens of seconds each: all 16 workers were in them
/// through the whole of the title's loading, 97 pipelines made in 20 s, and
/// the first minute and a half of the world ran at 0.5 to 1.6 s a frame,
/// dropping up to 2,900 draws a frame (run shaders-1).
/// `VICTORY_PIPELINE_SLOW=0`: in the order the title creates them, as before.
///
/// Not while a warm library serves the run ([`serving`]): the slow list only
/// grows (a pipeline once slow to make stays on it), and from a library the
/// slow ones load as quickly as the others. Keeping them throttled at a
/// quarter of the workers and lowest priority lets hundreds of cached early
/// pipelines spill into world entry, where draws wait up to 500 ms for them.
/// The limit still holds for cold starts (no library or rejected library),
/// until the library is open, and while the run makes many pipelines afresh.
/// `VICTORY_PIPELINE_SLOW=1`: the limit with a warm library too, as before.
fn slow_limit() -> usize {
    static COLD: OnceLock<usize> = OnceLock::new();
    let cold = *COLD.get_or_init(|| (worker_count(None, std::thread::available_parallelism().map_or(2, |n| n.get())) / 4).max(1));
    static ASKED: OnceLock<Option<bool>> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| match std::env::var_os("VICTORY_PIPELINE_SLOW") {
        Some(v) if v == "0" => Some(false),
        Some(v) if v == "1" => Some(true),
        _ => None,
    });
    slow_limit_for(asked, serving(), cold)
}

/// Whether a warm library serves this run: it is one an earlier run saved
/// and the host took, and at most one pipeline in four of those that came in
/// so far was made afresh by the driver.
fn serving() -> bool {
    use super::library::{LOADED, MADE};
    super::library::warm() && MADE.load(Ordering::Relaxed) * 4 <= LOADED.load(Ordering::Relaxed)
}

/// [`slow_limit`] for the switch (`Some(false)`: no limit, `Some(true)`: the
/// limit always), a warm library or not, and the limit of a cold start.
fn slow_limit_for(asked: Option<bool>, warm: bool, cold: usize) -> usize {
    match asked {
        Some(false) => usize::MAX,
        Some(true) => cold,
        None if warm => usize::MAX,
        None => cold,
    }
}

/// `VICTORY_PIPELINE_KEEP_FREE=n`: early and slow pipelines, which no draw
/// has asked for, take at most all workers but `n`, so a pipeline a draw asks
/// for finds a free worker. On a cold driver cache early ones held every
/// worker in the minute before the world, 6 s each, and the ones the world
/// asked for queued behind them: every frame then waited its 500 ms in vain
/// for 25 s. Off (0) by default.
fn keep_free() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let n = std::env::var("VICTORY_PIPELINE_KEEP_FREE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        n.min(GENERAL_WORKERS.load(Ordering::Relaxed).saturating_sub(1))
    })
}

/// How long nothing but known slow pipelines must have been queued before
/// [`quiet_slow_limit`] holds.
const QUIET: Duration = Duration::from_secs(2);

/// [`slow_limit`] while the title queues nothing else
/// (`VICTORY_PIPELINE_SLOW_QUIET`). `=all`: every worker; `=3/4`: three
/// quarters of them; unset or `=0`: a quarter at all times, as before. Once
/// the early list runs out, a quarter of the workers can sit on hundreds of
/// slow ones while the rest idle, and a drive later asks for them all at once.
fn quiet_slow_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let workers = worker_count(None, std::thread::available_parallelism().map_or(2, |n| n.get()));
        quiet_limit(std::env::var("VICTORY_PIPELINE_SLOW_QUIET").ok().as_deref(), workers, slow_limit())
    })
}

fn quiet_limit(asked: Option<&str>, workers: usize, slow: usize) -> usize {
    match asked.map(str::trim) {
        Some("all") => workers.max(slow),
        Some("3/4") => (workers * 3 / 4).max(slow),
        _ => slow,
    }
}

/// `VICTORY_PIPELINE_SLOW_FIRST=1`: the slow list's longest first (by the
/// longest each took before), and those of [`LONG_MS`] or more made at
/// normal priority, so one that takes minutes to translate is not started
/// last. Off by default: in the order queued.
fn longest_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_SLOW_FIRST").is_some_and(|v| v == "1"))
}

const LONG_MS: u64 = 10_000;

/// The unclaimed entry of `list` that took longest by `ms` (the first among
/// equals); claimed ones are dropped from it.
fn longest(list: &mut VecDeque<Arc<Pending>>, ms: impl Fn(&str) -> u64) -> Option<Arc<Pending>> {
    list.retain(|p| p.queue_state.load(Ordering::Relaxed) == EARLY);
    let at = (0..list.len()).max_by_key(|&i| (ms(&list[i].key), std::cmp::Reverse(i)))?;
    list.remove(at)
}

/// `VICTORY_PIPELINE_RESOLVES=0`: the ray-tracing resolves a draw asked for
/// stay in the one requested line, as before. On by default: they take the
/// driver seconds each and there are hundreds at once, so in the one line
/// every other pipeline a draw asked for stood behind them (a 1 ms pipeline
/// waited 245 s behind 7 to 25 s ray-tracing creates, in another fork's
/// run). It matters only with `VICTORY_RT_NATIVE=1` or
/// `VICTORY_BVH_BUILDER=1`, which are what request them.
fn resolve_split() -> bool {
    crate::toggled!("VICTORY_PIPELINE_RESOLVES")
}

/// How many workers may make requested ray-tracing resolves at once: all but
/// a quarter of them, which stay free for the pipelines draws ask for.
fn resolve_limit_for(workers: usize) -> usize {
    (workers - workers / 4).max(1)
}

/// [`resolve_limit_for`] the workers that take any pipeline
/// ([`GENERAL_WORKERS`], set before the first one runs).
fn resolve_limit() -> usize {
    resolve_limit_for(GENERAL_WORKERS.load(Ordering::Relaxed))
}

struct Queue {
    /// Requested passes over the screen: before all others, and the only ones
    /// [`SCREEN_WORKERS`] take.
    screen: VecDeque<Arc<Pending>>,
    early: VecDeque<Arc<Pending>>,
    /// Those of the early ones known to take long, and how many of them are
    /// being made ([`slow_limit`]).
    slow: VecDeque<Arc<Pending>>,
    slow_now: usize,
    promotions_since_sweep: usize,
    requested: VecDeque<Arc<Pending>>,
    /// Requested ray-tracing resolves ([`Pending::resolve`]), taken after
    /// everything else requested, and how many are being made
    /// ([`resolve_limit`]).
    resolves: VecDeque<Arc<Pending>>,
    resolves_now: usize,
    /// Early and slow pipelines being made ([`keep_free`]).
    unasked_now: usize,
    /// When a pipeline last went into a list other than the slow one.
    others_at: Option<Instant>,
    /// Compute ones being made that no draw asked for, and how many may be
    /// ([`compute_kept`]).
    early_compute_now: usize,
    early_compute_cap: usize,
    /// Compute ones being made by the workers ([`compute_ahead_places`]).
    compute_now: usize,
}

impl Queue {
    const fn new() -> Self {
        Self {
            screen: VecDeque::new(),
            early: VecDeque::new(),
            slow: VecDeque::new(),
            slow_now: 0,
            promotions_since_sweep: 0,
            requested: VecDeque::new(),
            resolves: VecDeque::new(),
            resolves_now: 0,
            unasked_now: 0,
            others_at: None,
            early_compute_now: 0,
            early_compute_cap: usize::MAX,
            compute_now: 0,
        }
    }

    /// How many slow pipelines may be made at once now.
    fn slow_cap(&self) -> usize {
        if self.others_at.is_none_or(|at| at.elapsed() >= QUIET) { quiet_slow_limit() } else { slow_limit() }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let slow = slow_limit() != usize::MAX
            && super::library::slow(&p.key)
            && !(p.screen && screen_early());
        self.push_as(p, priority, slow)
    }

    fn push_as(&mut self, p: &Arc<Pending>, priority: u8, slow: bool) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED || !slow {
            self.others_at = Some(Instant::now());
        }
        if p.screen && screens_first() && screen_early() {
            // In the screen list since its creation.
            if prev == NOT_QUEUED {
                self.screen.push_back(p.clone());
            }
        } else if priority == REQUESTED && p.waits_as_screen() {
            self.screen.push_back(p.clone());
        } else if priority == REQUESTED {
            p.queued_ms.store(stamp(), Ordering::Relaxed);
            // (A resolve has its own line, so the others a draw asked for are
            // not behind it.)
            let line = if p.resolve && resolve_split() { &mut self.resolves } else { &mut self.requested };
            if p.first_use.load(Ordering::Relaxed) {
                line.push_front(p.clone());
            } else {
                line.push_back(p.clone());
            }
        } else if slow {
            self.slow.push_back(p.clone());
        } else {
            self.early.push_back(p.clone());
        }
        if prev == EARLY {
            self.promotions_since_sweep += 1;
        }
        Some(prev == NOT_QUEUED)
    }

    fn pop(&mut self, screens_only: bool, slow_limit: usize) -> Option<Arc<Pending>> {
        self.pop_in(screens_only, false, slow_limit)
    }

    /// As [`Queue::pop`]; `asked_only`: of what draws are waiting on alone
    /// ([`asked_workers`]), never the early or slow lists.
    fn pop_in(&mut self, screens_only: bool, asked_only: bool, slow_limit: usize) -> Option<Arc<Pending>> {
        self.pop_with(screens_only, asked_only, slow_limit, resolve_limit())
    }

    /// As [`Queue::pop_in`], with the places for ray-tracing resolves given
    /// ([`resolve_limit`]).
    fn pop_with(
        &mut self,
        screens_only: bool,
        asked_only: bool,
        slow_limit: usize,
        resolve_limit: usize,
    ) -> Option<Arc<Pending>> {
        // Requested work can keep stale early entries behind an unclaimed one.
        // Sweep on a worker, only after enough promotions to pay for this scan.
        let early_slots = self.early.len() + self.slow.len();
        if self.promotions_since_sweep != 0 && self.promotions_since_sweep >= early_slots.div_ceil(2) {
            let early = |p: &Arc<Pending>| p.queue_state.load(Ordering::Relaxed) == EARLY;
            self.early.retain(early);
            self.slow.retain(early);
            self.promotions_since_sweep = 0;
        }
        // An early entry can have been promoted and claimed already.
        // While early compute ones hold all they may, a graphics one only.
        let compute_free = self.early_compute_now < self.early_compute_cap;
        let unclaimed = |list: &mut VecDeque<Arc<Pending>>| {
            if compute_free {
                return std::iter::from_fn(|| list.pop_front()).find(|p| p.queue_state.load(Ordering::Relaxed) == EARLY);
            }
            let at = list.iter().position(|p| p.graphics.is_some() && p.queue_state.load(Ordering::Relaxed) == EARLY)?;
            list.remove(at)
        };
        let mut p = self.screen.pop_front();
        let mut unasked = false;
        if p.is_none() && !screens_only {
            if compute_first() && compute_ahead_places().is_none_or(|n| self.compute_now < n) {
                p = compute_ahead(&mut self.requested, super::library::slow_ms);
            }
            if p.is_none() {
                p = if most_dropped_first() { most_dropped(&mut self.requested) } else { newest(&mut self.requested) }
                    .map(|p| quickest(&mut self.requested, p));
            }
            // Resolves a draw asked for come after the other requested ones,
            // and never on the workers kept free for those.
            if p.is_none() && self.resolves_now < resolve_limit {
                p = self.resolves.pop_front();
                if let Some(p) = &p {
                    p.as_resolve.store(true, Ordering::Relaxed);
                    self.resolves_now += 1;
                }
            }
            let free = keep_free() == 0 || self.unasked_now + keep_free() < GENERAL_WORKERS.load(Ordering::Relaxed);
            let mut early = p.is_none() && free && !asked_only;
            if early {
                p = unclaimed(&mut self.early);
                unasked = p.is_some();
            }
            if p.is_none() && free && !asked_only && self.slow_now < slow_limit {
                p = if hits_first() {
                    shortest(&mut self.slow, super::library::slow_ms)
                } else if longest_first() {
                    longest(&mut self.slow, super::library::slow_ms)
                } else {
                    unclaimed(&mut self.slow)
                };
                if let Some(p) = &p {
                    p.was_slow.store(true, Ordering::Relaxed);
                    self.slow_now += 1;
                    unasked = true;
                }
            }
            early &= p.is_some();
            if let Some(p) = p.as_ref().filter(|p| early && p.graphics.is_none() && self.early_compute_cap != usize::MAX) {
                p.was_early_compute.store(true, Ordering::Relaxed);
                self.early_compute_now += 1;
            }
        }
        let p = p?;
        if unasked && keep_free() > 0 {
            p.was_unasked.store(true, Ordering::Relaxed);
            self.unasked_now += 1;
        }
        p.queue_state.store(MAKING, Ordering::Relaxed);
        if p.graphics.is_none() && compute_ahead_places().is_some() {
            self.compute_now += 1;
        }
        Some(p)
    }

    /// For a thread of [`slow_extras`]: the first slow pipeline still
    /// unclaimed, only while nothing is requested and no pass over the
    /// screen waits. It does not count in `slow_now` and is not marked
    /// `was_slow`: the workers' own limit and places stay as they are.
    fn take_slow(&mut self) -> Option<Arc<Pending>> {
        if !self.requested.is_empty() || !self.resolves.is_empty() || !self.screen.is_empty() {
            return None;
        }
        // (One promoted since it was queued is skipped, as in `pop`.)
        let p = std::iter::from_fn(|| self.slow.pop_front()).find(|p| p.queue_state.load(Ordering::Relaxed) == EARLY)?;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }

    /// When the oldest requested pipeline no worker has taken was queued
    /// ([`FRONT_MS`]).
    fn front_ms(&self) -> u64 {
        self.requested.front().map_or(0, |p| p.queued_ms.load(Ordering::Relaxed))
    }

    /// When the oldest resolve no worker has taken was queued
    /// ([`RESOLVES_FRONT_MS`]).
    fn resolves_front_ms(&self) -> u64 {
        self.resolves.front().map_or(0, |p| p.queued_ms.load(Ordering::Relaxed))
    }
}

/// `VICTORY_COMPUTE_FIRST=1`: compute pipelines dispatches have asked for go
/// ahead of the graphics requests, the one the slow list says is made
/// soonest first (in the order asked among equals). The long ray-tracing
/// resolves ([`long_compute`]) keep their place in the order asked. With
/// `VICTORY_PIPELINE_COMPUTE_WAIT=0` a dispatch waits only within the frame's
/// budget, and in a cold run CS_DepthCopy (a full-screen depth copy, 1 ms to
/// make) waited 245 s behind 7 to 25 s ray-tracing creates while the world
/// stayed black. Off by default.
fn compute_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMPUTE_FIRST").is_some_and(|v| v == "1"))
}

/// `VICTORY_COMPUTE_AHEAD=N`: [`compute_first`] takes compute ahead of the
/// graphics requests only while fewer than N compute pipelines are being
/// made; past that they go in the order asked. In a cold run the workers
/// made 377 compute pipelines and 26 graphics ones once the world began, and
/// 600 to 770 graphics requests waited. Unset: no limit.
fn compute_ahead_places() -> Option<usize> {
    static N: OnceLock<Option<usize>> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_COMPUTE_AHEAD").ok().and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0))
}

/// For [`compute_first`]: the requested compute pipeline `ms` says is made
/// soonest, never a long one.
fn compute_ahead(list: &mut VecDeque<Arc<Pending>>, ms: impl Fn(&str) -> u64) -> Option<Arc<Pending>> {
    let at = (0..list.len()).filter(|&i| list[i].graphics.is_none() && !list[i].long).min_by_key(|&i| ms(&list[i].key))?;
    list.remove(at)
}

/// `VICTORY_PIPELINE_NOW_FIRST=1`: of the requested pipelines, the first
/// one a draw of this frame or the one before asked for, else the oldest.
/// In the order asked alone, a cold library had the world's requests waiting
/// 10 to 175 s behind requests of scenes the title had already left, and the
/// frame on screen got none of its own until those were made. Off: in the
/// order asked, as before.
fn now_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_NOW_FIRST").is_some_and(|v| v == "1"))
}

fn newest(list: &mut VecDeque<Arc<Pending>>) -> Option<Arc<Pending>> {
    if !now_first() {
        return list.pop_front();
    }
    let since = crate::frame::current().saturating_sub(1);
    let at = list.iter().position(|p| p.asked_frame.load(Ordering::Relaxed) >= since);
    match at {
        Some(at) => list.remove(at),
        None => list.pop_front(),
    }
}

/// `VICTORY_PIPELINE_HITS_FIRST=1`: the slow list is taken shortest first
/// (by the longest each took before). A cold run puts on it library loads of
/// 0.2-0.7 s beside driver compiles of 4-13 s; taken in the order queued, the
/// loads waited 12-21 s behind the compiles while the game clock stood still.
/// Off by default: in the order queued.
fn hits_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_HITS_FIRST").is_some_and(|v| v == "1"))
}

/// The unclaimed entry of `list` that took least by `ms` (the first among
/// equals), for [`hits_first`]; claimed ones are dropped.
fn shortest(list: &mut VecDeque<Arc<Pending>>, ms: impl Fn(&str) -> u64) -> Option<Arc<Pending>> {
    list.retain(|p| p.queue_state.load(Ordering::Relaxed) == EARLY);
    let at = (0..list.len()).min_by_key(|&i| (ms(&list[i].key), i))?;
    list.remove(at)
}

/// `VICTORY_PIPELINE_MOST_DROPPED=1`: of the requested pipelines, the one
/// most draws were dropped for so far is made first (in the order asked
/// among equals). In the order asked, on a cold library the world's depth
/// prepass and G-buffer pipelines were asked with some 600 others ahead,
/// which the workers took at about one a second: none was made a minute
/// later and the world stayed black, while thousands of draws were dropped
/// for each. Off: as [`newest`].
fn most_dropped_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_PIPELINE_MOST_DROPPED").is_some_and(|v| v == "1")
    })
}

fn most_dropped(list: &mut VecDeque<Arc<Pending>>) -> Option<Arc<Pending>> {
    let at = (0..list.len())
        .max_by_key(|&i| (list[i].dropped_draws.load(Ordering::Relaxed), std::cmp::Reverse(i)))?;
    list.remove(at)
}

/// `VICTORY_PIPELINE_QUICK_FIRST=1`: when the next requested pipeline is a
/// compute one, the requested compute one the slow list says is made soonest
/// goes instead (one not on it first; in the order asked among equals). In a
/// cold run draws asked for 323 compute pipelines: 107 of them took the
/// driver 20 s or more each (2,989 s in all) and the other 216 616 s in all,
/// but in the order asked they waited behind the long ones, half of them
/// 160 s or more, their dispatches dropped all the while. Graphics keep their
/// order. Off: in the order asked, as before.
fn quick_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_QUICK_FIRST").is_some_and(|v| v == "1"))
}

/// For [`quick_first`]: `p`, taken from `list`, or a quicker compute one
/// in its place.
fn quickest(list: &mut VecDeque<Arc<Pending>>, p: Arc<Pending>) -> Arc<Pending> {
    if !quick_first() || p.graphics.is_some() {
        return p;
    }
    quicker(list, p, super::library::slow_ms)
}

fn quicker(list: &mut VecDeque<Arc<Pending>>, p: Arc<Pending>, ms: impl Fn(&str) -> u64) -> Arc<Pending> {
    let at = (0..list.len()).filter(|&i| list[i].graphics.is_none()).min_by_key(|&i| ms(&list[i].key));
    match at {
        Some(at) if ms(&list[at].key) < ms(&p.key) => {
            let q = list.remove(at).expect("in the list");
            list.push_front(p);
            q
        }
        _ => p,
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.queue_state.load(Ordering::Relaxed) >= priority || p.retry_waits() {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        // (One woken could be a worker that takes passes over the screen
        // alone: it would leave the pipeline to nobody.)
        AVAILABLE.notify_all();
        FRONT_MS.store(queue.front_ms(), Ordering::Relaxed);
        RESOLVES_FRONT_MS.store(queue.resolves_front_ms(), Ordering::Relaxed);
    }
}

/// `VICTORY_COMPUTE_KEEP=N`: compute pipelines no draw has asked for (early
/// and slow ones) take all workers but N, so that a compute one a dispatch
/// waits for finds a worker free; at least one stays open to them. In a cold
/// run the world stayed black for 245 s: early compute creates of 7 to 25 s
/// held every worker while CS_DepthCopy, a 1 ms create its dispatch asked
/// for, waited behind them. Off (0) by default.
fn compute_kept() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_COMPUTE_KEEP").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// Workers that make passes over the screen alone, besides the others.
const SCREEN_WORKERS: usize = 2;

/// Workers that take any pipeline (not passes over the screen alone), and
/// how many of them are making one now ([`wait_free_only`]).
static GENERAL_WORKERS: AtomicUsize = AtomicUsize::new(0);
static GENERAL_BUSY: AtomicUsize = AtomicUsize::new(0);

/// `VICTORY_PIPELINE_ASKED_WORKERS=n` (0 to 8, default 0): n workers more
/// that make only what a draw is waiting on (passes over the screen first,
/// then the rest asked for), never the early or slow lists. A pass over the
/// screen had waited 184.6 s behind 2,111 slow-list jobs that held every
/// worker, 15 to 41 s each.
fn asked_workers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_PIPELINE_ASKED_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
            .min(8)
    })
}

fn next(screens_only: bool, asked_only: bool) -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let quiet = quiet_slow_limit() > slow_limit();
        let cap = if quiet { queue.slow_cap() } else { slow_limit() };
        if let Some(p) = queue.pop_in(screens_only, asked_only, cap) {
            FRONT_MS.store(queue.front_ms(), Ordering::Relaxed);
            RESOLVES_FRONT_MS.store(queue.resolves_front_ms(), Ordering::Relaxed);
            // Nothing asked for is left: the extra threads may take slow
            // ones now ([`slow_extras`]).
            if EXTRAS.load(Ordering::Relaxed) > 0
                && queue.requested.is_empty()
                && queue.resolves.is_empty()
                && queue.screen.is_empty()
                && !queue.slow.is_empty()
            {
                AVAILABLE.notify_all();
            }
            return p;
        }
        if quiet {
            // (Woken again after QUIET: the slow list's limit can have risen.)
            queue = AVAILABLE.wait_timeout(queue, QUIET).unwrap_or_else(|e| e.into_inner()).0;
        } else {
            queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// For a thread of [`slow_extras`]: the next slow pipeline, waited for.
fn next_slow() -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(p) = queue.take_slow() {
            return p;
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// The threads of [`slow_extras`] that were started.
static EXTRAS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// More threads that make early pipelines known to take long, only while
/// nothing is requested (`VICTORY_PIPELINE_SLOW_WORKERS=<n>`, 0 by
/// default): at most `processors - workers - 4`, none where the PC's memory
/// is short or [`slow_limit`] puts nothing on the slow list. They take
/// nothing a draw asks for and do not count in the workers' slow limit, so
/// the workers keep their places for requested work.
///
/// It helps when the slow list is known but its pipelines are not cheap in
/// this run yet: after the shaders were translated again, a driver change,
/// or a run that ended before they were made. Runs that showed the queue
/// at the world's first frame (2026-11-26): -221426, -222450, -223904 and
/// -224808, 485 and 526 queued in the last two, where four workers took
/// slow ones while twelve stood idle through menu and loading; runs with
/// settled caches showed none (-220729, -225818, -230328, -231606), and
/// there the extra threads stay idle. Expected from the measured 3.5-4 a
/// second with sixteen threads: the queue at the world's first frame falls
/// to between 0 and about 150; not verified in a run. The risk to measure
/// in a pair of runs on an unsettled cache: in the world up to `n` slow
/// compiles run beside the workers at the same priority; if requested
/// pipelines come later with the switch ("dropped N without a host
/// pipeline", the time to "host pipelines all made"), the extras need a
/// further gate before this is recommended.
fn slow_extras(workers: usize, processors: usize) -> usize {
    if crate::residency::limited_host_ram() || slow_limit() == usize::MAX {
        return 0;
    }
    let asked = std::env::var("VICTORY_PIPELINE_SLOW_WORKERS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0);
    extras_for(asked, workers, processors)
}

/// `asked` extra threads, capped at the processors left after `workers`
/// and four more.
fn extras_for(asked: usize, workers: usize, processors: usize) -> usize {
    asked.min(processors.saturating_sub(workers + 4))
}

/// How many workers make pipelines: `asked` (`VICTORY_PIPELINE_WORKERS`, 1 to
/// 64), else two thirds of the logical processors, 2 to 16. They run below the
/// title's own threads, and a cold cache queues hundreds at once.
fn worker_count(asked: Option<usize>, processors: usize) -> usize {
    worker_count_for(asked, processors, false)
}

fn worker_count_for(asked: Option<usize>, processors: usize, limited_ram: bool) -> usize {
    match asked {
        Some(n) => n.clamp(1, 64),
        None if limited_ram => (processors * 3 / 4).clamp(2, 8),
        None => (processors * 2 / 3).clamp(2, 16),
    }
}

/// The pipeline workers' reserved stack size, if not Rust's default (2 MiB).
///
/// The host shader compiler (dxil-spirv / vkd3d-proton / GPU driver) compiles
/// on these threads and can recurse past 2 MiB on large compute/mesh shaders.
/// `VICTORY_WORKER_STACK_MB=<n>` overrides it (`0`: default; capped at 1024 MiB);
/// unset defaults to 64 MiB. Reserved, not committed: it costs virtual address
/// space, not physical RAM.
fn worker_stack() -> Option<usize> {
    let mb = std::env::var("VICTORY_WORKER_STACK_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok());
    match mb {
        Some(0) => None,
        Some(mb) => Some(mb.min(1024) << 20),
        None => Some(64 << 20),
    }
}

/// Starts the workers ([`worker_count`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        crate::indirect::early();
        let workers = worker_count_for(
            std::env::var("VICTORY_PIPELINE_WORKERS")
                .ok()
                .and_then(|v| v.trim().parse().ok()),
            std::thread::available_parallelism().map_or(2, |n| n.get()),
            crate::residency::limited_host_ram(),
        );
        tracing::info!(workers, "pipeline workers");
        GENERAL_WORKERS.store(workers, Ordering::Relaxed);
        if compute_kept() > 0 {
            let cap = workers.saturating_sub(compute_kept()).max(1);
            tracing::info!(cap, "workers for compute pipelines no draw asked for (VICTORY_COMPUTE_KEEP)");
            QUEUE.lock().unwrap_or_else(|e| e.into_inner()).early_compute_cap = cap;
        }
        let stack = worker_stack();
        let screens = if screens_first() { SCREEN_WORKERS } else { 0 };
        for i in 0..workers + screens + asked_workers() {
            let screens_only = (workers..workers + screens).contains(&i);
            let asked_only = i >= workers + screens;
            let mut builder = std::thread::Builder::new().name(format!("victory-pipelines-{i}"));
            if let Some(stack) = stack {
                builder = builder.stack_size(stack);
            }
            let spawned = builder
                .spawn(move || {
                    use windows_sys::Win32::System::Threading::{
                        GetCurrentThread, GetCurrentThreadId, SetThreadPriority, THREAD_PRIORITY_NORMAL,
                    };
                    // Below the title's own threads (loading, recording),
                    // and the streaming one, which is below normal itself
                    // (`VICTORY_PIPELINE_LOWEST=0`: level with it, as before),
                    // except while a draw waits ([`boost`]).
                    if !screens_only {
                        crate::cores::keep_off_the_frames_cores("victory-pipelines");
                    }
                    // A worker for what draws wait on alone is never at the
                    // lowest: its maker word says so, as a screen worker's does.
                    let not_lowest = screens_only || asked_only;
                    let base = base_priority(not_lowest);
                    // SAFETY: plain calls on our own thread.
                    let me = unsafe { u64::from(GetCurrentThreadId()) } | (u64::from(not_lowest) << 32);
                    let set = |priority| {
                        // SAFETY: a plain call on our own thread.
                        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
                    };
                    loop {
                        let p = next(screens_only, asked_only);
                        // Set at every pipeline: a waiting draw may have
                        // raised this thread during the last one ([`boost`]).
                        p.maker.store(me, Ordering::SeqCst);
                        let long = longest_first()
                            && p.was_slow.load(Ordering::Relaxed)
                            && super::library::slow_ms(&p.key) >= LONG_MS;
                        let waited = boosting() && p.waiters.load(Ordering::SeqCst) > 0;
                        if waited {
                            BOOSTED.fetch_add(1, Ordering::Relaxed);
                        }
                        set(if long || waited { THREAD_PRIORITY_NORMAL } else { base });
                        // (`LONG_MS` is also the slow-list time for a worker to be held on the fast cores.)
                        let hold = crate::cores::hold_long_on_fast_cores()
                            && p.was_slow.load(Ordering::Relaxed)
                            && super::library::slow_ms(&p.key) >= LONG_MS;
                        if hold {
                            crate::cores::hold_on_fast_cores(true);
                        }
                        if !screens_only && !asked_only {
                            GENERAL_BUSY.fetch_add(1, Ordering::Relaxed);
                        }
                        p.make();
                        p.maker.store(0, Ordering::SeqCst);
                        if !screens_only && !asked_only {
                            GENERAL_BUSY.fetch_sub(1, Ordering::Relaxed);
                        }
                        if hold {
                            crate::cores::hold_on_fast_cores(false);
                        }
                        if long {
                            set(base);
                        }
                        let slow = p.was_slow.swap(false, Ordering::Relaxed);
                        let unasked = p.was_unasked.swap(false, Ordering::Relaxed);
                        let early_compute = p.was_early_compute.swap(false, Ordering::Relaxed);
                        let compute = p.graphics.is_none() && compute_ahead_places().is_some();
                        let resolve = p.as_resolve.swap(false, Ordering::Relaxed);
                        if slow || unasked || early_compute || compute || resolve {
                            let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                            queue.slow_now -= usize::from(slow);
                            queue.unasked_now -= usize::from(unasked);
                            queue.early_compute_now -= usize::from(early_compute);
                            queue.compute_now -= usize::from(compute);
                            queue.resolves_now -= usize::from(resolve);
                            AVAILABLE.notify_all();
                        }
                        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                            drained();
                        } else {
                            super::library::save_while_busy();
                        }
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "no pipeline worker");
            } else {
                running = true;
            }
        }
        // Read once, here ([`slow_extras`]); none with it unset. the screen
        // workers count among the threads already making pipelines.
        let extras = if running { slow_extras(workers + screens, std::thread::available_parallelism().map_or(2, |n| n.get())) } else { 0 };
        for i in 0..extras {
            let mut builder = std::thread::Builder::new().name(format!("victory-pipelines-slow-{i}"));
            if let Some(stack) = stack {
                builder = builder.stack_size(stack);
            }
            let spawned = builder.spawn(|| {
                let lowest = std::env::var_os("VICTORY_PIPELINE_LOWEST").is_none_or(|v| v != "0");
                // SAFETY: a plain call on our own thread.
                unsafe {
                    use windows::Win32::System::Threading::*;
                    let priority = if lowest { THREAD_PRIORITY_LOWEST } else { THREAD_PRIORITY_BELOW_NORMAL };
                    let _ = SetThreadPriority(GetCurrentThread(), priority);
                }
                loop {
                    let p = next_slow();
                    p.make();
                    // As the workers do: "(N being made)" comes back to zero
                    // and the cache is saved.
                    if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                        drained();
                    } else {
                        super::library::save(false);
                    }
                }
            });
            match spawned {
                Ok(_) => {
                    EXTRAS.fetch_add(1, Ordering::Relaxed);
                }
                Err(e) => tracing::warn!(error = %e, "no extra pipeline thread for slow ones"),
            }
        }
        if extras > 0 {
            tracing::info!(
                extras = EXTRAS.load(Ordering::Relaxed),
                "threads that make slow pipelines while nothing is requested (VICTORY_PIPELINE_SLOW_WORKERS)"
            );
        }
        if let Some(every) = save_timer() {
            tracing::info!(secs = every.as_secs(), "pipeline library also saved on a timer");
            let saver = std::thread::Builder::new().name("victory-pipelines-save".into()).spawn(move || loop {
                std::thread::sleep(every);
                super::library::save(false);
            });
            if let Err(e) = saver {
                tracing::warn!(error = %e, "no pipeline library saver");
            }
        }
        running
    })
}

/// `VICTORY_LIBRARY_SAVE_TIMER_S=N`: the library is also saved every N
/// seconds (5 to 3600) on a thread of its own. The workers save only after a
/// pipeline is made, and the save when the queue runs dry is skipped inside
/// the 20 s window of the one before, so the last pipelines of a burst wait
/// for the next pipeline to be saved; with none made before the process ends
/// without an exit save, they are lost. A save with nothing added writes
/// nothing. Unset (the default): no timer.
fn save_timer() -> Option<Duration> {
    save_timer_from(std::env::var("VICTORY_LIBRARY_SAVE_TIMER_S").ok().as_deref())
}

fn save_timer_from(v: Option<&str>) -> Option<Duration> {
    let secs: u64 = v?.trim().parse().ok()?;
    (secs > 0).then(|| Duration::from_secs(secs.clamp(5, 3600)))
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// Compiles the memory guard put off since the workers last ran out
/// ([`Pending::defer`]); they are tried again later, so "all made" is not
/// true while there are some.
static PUT_OFF: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    let put_off = PUT_OFF.swap(0, Ordering::Relaxed);
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        if put_off == 0 {
            tracing::info!(
                made = MADE.load(Ordering::Relaxed),
                loaded = LOADED.load(Ordering::Relaxed),
                started_early = EARLY.load(Ordering::Relaxed),
                boosted = BOOSTED.load(Ordering::Relaxed),
                "host pipelines all made"
            );
        } else {
            tracing::info!(
                made = MADE.load(Ordering::Relaxed),
                loaded = LOADED.load(Ordering::Relaxed),
                started_early = EARLY.load(Ordering::Relaxed),
                boosted = BOOSTED.load(Ordering::Relaxed),
                put_off,
                "host pipelines: the line is empty, compiles put off for memory are tried again"
            );
        }
    }
    super::refused::summary(false);
    super::library::save(false);
}

// ---------------------------------------------------------------------------
// Idle-time speculative compute PSO pre-warming (Vulkan bypass only)
// ---------------------------------------------------------------------------

thread_local! {
    /// Set to `true` strictly on `"victory-vk-spec-cs"` while building a speculative compute
    /// `HostPipeline`, directing `pipeline/host.rs` to `vulkan_bridge::on_compute_pipeline_speculative`.
    static SPECULATIVE_CS_BUILD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The 32-hex-char `Pending::key` currently being built inside `HostPipeline::new` on this thread.
    static CURRENT_PENDING_KEY: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

struct CurrentPendingKeyGuard(Option<String>);
impl Drop for CurrentPendingKeyGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        CURRENT_PENDING_KEY.with(|cell| *cell.borrow_mut() = prev);
    }
}

/// Returns the 32-hex-char `Pending::key` currently being built on this thread, if any.
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
pub(super) fn current_key() -> Option<String> {
    CURRENT_PENDING_KEY.with(|cell| cell.borrow().clone())
}

/// Whether the current thread is building a speculative background compute pipeline.
#[inline]
pub(super) fn is_speculative_cs_build() -> bool {
    SPECULATIVE_CS_BUILD.get()
}

struct SpeculativeCsGuard;
impl Drop for SpeculativeCsGuard {
    fn drop(&mut self) {
        SPECULATIVE_CS_BUILD.set(false);
    }
}

#[inline]
fn promote_if_speculative(p: &Pending, hp: &HostPipeline) {
    if hp.compute && p.was_speculative.swap(false, Ordering::AcqRel) {
        crate::vulkan_bridge::promote_compute_pipeline(hp.vk_pso_id);
    }
}

fn spec_cs_prewarm_on_for(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim),
        Some(v)
            if v == "0"
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off")
    )
}

fn spec_cs_prewarm_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("VICTORY_VK_SPEC_CS_PREWARM").ok();
        spec_cs_prewarm_on_for(raw.as_deref())
    })
}

fn spec_cs_prewarm_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_VK_SPEC_CS_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(128)
    })
}

struct SpecCsQueue {
    pending: VecDeque<std::sync::Weak<Pending>>,
    seen_keys: std::collections::HashSet<String>,
    capped: bool,
}

impl SpecCsQueue {
    fn new() -> Self {
        Self {
            pending: VecDeque::new(),
            seen_keys: std::collections::HashSet::new(),
            capped: false,
        }
    }
}

static SPEC_CS_QUEUE: OnceLock<(Mutex<SpecCsQueue>, Condvar)> = OnceLock::new();

fn spec_cs_queue() -> &'static (Mutex<SpecCsQueue>, Condvar) {
    SPEC_CS_QUEUE.get_or_init(|| (Mutex::new(SpecCsQueue::new()), Condvar::new()))
}

#[inline]
fn queue_has_urgent(q: &Queue) -> bool {
    !q.screen.is_empty()
        || !q.requested.is_empty()
        || !q.resolves.is_empty()
        || !q.early.is_empty()
}

fn has_urgent_make_work() -> bool {
    if WAITING.load(Ordering::Relaxed) == 0 {
        return false;
    }
    let q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    queue_has_urgent(&q)
}

/// Registers a boot-created compute pipeline for idle-time speculative pre-warming under
/// Vulkan bypass (`VICTORY_VK_SPEC_CS_PREWARM`, default on; capped by `VICTORY_VK_SPEC_CS_CAP`,
/// default 128). Never calls `library::note_used` and skips any pipeline already queued/made.
pub(super) fn note_speculative_compute(p: &Arc<Pending>) {
    if !spec_cs_prewarm_on() || spec_cs_prewarm_cap() == 0 {
        return;
    }
    if p.graphics.is_some()
        || p.left_out.is_some()
        || p.shaders.is_empty()
        || p.made.get().is_some()
        || p.queue_state.load(Ordering::Relaxed) != NOT_QUEUED
    {
        return;
    }
    let (lock, cv) = spec_cs_queue();
    {
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        if q.capped || !q.seen_keys.insert(p.key.clone()) {
            return;
        }
        q.pending.push_back(Arc::downgrade(p));
        cv.notify_one();
    }
    ensure_spec_cs_thread();
}

fn ensure_spec_cs_thread() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let cap = spec_cs_prewarm_cap();
        let mut builder = std::thread::Builder::new().name("victory-vk-spec-cs".into());
        if let Some(stack) = worker_stack() {
            builder = builder.stack_size(stack);
        }
        let spawned = builder.spawn(move || {
            #[cfg(windows)]
            {
                use windows_sys::Win32::System::Threading::{
                    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_IDLE,
                };
                // SAFETY: plain priority call on our own background thread.
                unsafe {
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_IDLE);
                }
            }
            crate::cores::keep_off_the_frames_cores("victory-vk-spec-cs");

            // Wait until frame >= 30 AND `early` prefetch + initial pipeline queue are idle.
            while crate::frame::current() < 30
                || !PREFETCH_DONE.load(Ordering::Acquire)
                || WAITING.load(Ordering::Relaxed) > 0
            {
                std::thread::sleep(Duration::from_millis(100));
            }

            tracing::info!(
                cap,
                frame = crate::frame::current(),
                "starting idle-time speculative compute PSO pre-warming (VICTORY_VK_SPEC_CS_PREWARM)"
            );

            let (lock, cv) = spec_cs_queue();
            let mut built = 0usize;
            while built < cap {
                if crate::vulkan_bridge::has_urgent_pso_work() || has_urgent_make_work() {
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                }
                // Pop strictly under `spec_cs_queue`'s lock (never nested with `QUEUE`).
                let next_weak = {
                    let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while q.pending.is_empty() {
                        q = cv.wait(q).unwrap_or_else(|e| e.into_inner());
                    }
                    q.pending.pop_front()
                };
                let Some(weak) = next_weak else {
                    continue;
                };
                let Some(p) = weak.upgrade() else {
                    continue;
                };
                if p.left_out.is_some()
                    || p.made.get().is_some()
                    || p.used.load(Ordering::Acquire)
                    || p.retry_waits()
                {
                    continue;
                }
                // Atomically verify urgency AND transition `NOT_QUEUED -> MAKING` under
                // `QUEUE.lock()`, preserving `Queue::push_as`'s locking invariant.
                enum Claim {
                    Claimed,
                    Skip,
                    UrgentBusy,
                }
                let claim = if crate::vulkan_bridge::has_urgent_pso_work() {
                    Claim::UrgentBusy
                } else {
                    let queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                    if queue_has_urgent(&queue) {
                        Claim::UrgentBusy
                    } else if p.queue_state.load(Ordering::Acquire) != NOT_QUEUED
                        || p.made.get().is_some()
                        || p.used.load(Ordering::Acquire)
                    {
                        Claim::Skip
                    } else {
                        p.queue_state.store(MAKING, Ordering::Release);
                        Claim::Claimed
                    }
                };
                match claim {
                    Claim::Skip => continue,
                    Claim::UrgentBusy => {
                        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                        if !q.capped {
                            q.pending.push_front(Arc::downgrade(&p));
                        }
                        drop(q);
                        std::thread::sleep(Duration::from_millis(50));
                        continue;
                    }
                    Claim::Claimed => {}
                }
                SPECULATIVE_CS_BUILD.set(true);
                let _tls_guard = SpeculativeCsGuard;
                let populated = p.make();
                drop(_tls_guard);
                if !populated {
                    if p.made.get().is_none() {
                        // Build deferred by `memguard`: back off briefly.
                        std::thread::sleep(Duration::from_millis(100));
                    }
                    continue;
                }
                built += 1;
                std::thread::sleep(Duration::from_millis(25));
            }

            {
                let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                q.capped = true;
                q.pending.clear();
                q.seen_keys.clear();
            }
            tracing::info!(
                built,
                cap,
                "speculative compute PSO pre-warming reached session cap (VICTORY_VK_SPEC_CS_CAP)"
            );
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "failed to spawn victory-vk-spec-cs thread");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_cs_prewarm_env_and_tls_guard_behave_cleanly() {
        assert!(spec_cs_prewarm_on_for(None));
        assert!(spec_cs_prewarm_on_for(Some("")));
        assert!(spec_cs_prewarm_on_for(Some("1")));
        assert!(spec_cs_prewarm_on_for(Some("true")));
        assert!(!spec_cs_prewarm_on_for(Some("0")));
        assert!(!spec_cs_prewarm_on_for(Some("false")));
        assert!(!spec_cs_prewarm_on_for(Some("OFF")));

        assert!(!is_speculative_cs_build());
        {
            SPECULATIVE_CS_BUILD.set(true);
            let _guard = SpeculativeCsGuard;
            assert!(is_speculative_cs_build());
        }
        assert!(!is_speculative_cs_build());
        assert_eq!(current_key(), None);
        {
            let prev = CURRENT_PENDING_KEY.with(|c| c.borrow_mut().replace("0123456789abcdef0123456789abcdef".into()));
            let _outer = CurrentPendingKeyGuard(prev);
            assert_eq!(current_key().as_deref(), Some("0123456789abcdef0123456789abcdef"));
            {
                let prev2 = CURRENT_PENDING_KEY.with(|c| c.borrow_mut().replace("fedcba9876543210fedcba9876543210".into()));
                let _inner = CurrentPendingKeyGuard(prev2);
                assert_eq!(current_key().as_deref(), Some("fedcba9876543210fedcba9876543210"));
            }
            assert_eq!(current_key().as_deref(), Some("0123456789abcdef0123456789abcdef"));
        }
        assert_eq!(current_key(), None);
    }

    /// The slow limit is lifted once a warm library serves the run, unless
    /// forced on (`VICTORY_PIPELINE_SLOW=1`).
    #[test]
    fn the_slow_limit_is_lifted_with_a_warm_library() {
        assert_eq!(slow_limit_for(None, false, 3), 3, "cold: a quarter of the workers");
        assert_eq!(slow_limit_for(None, true, 3), usize::MAX, "warm: no limit");
        assert_eq!(slow_limit_for(Some(true), true, 3), 3, "VICTORY_PIPELINE_SLOW=1: as before");
        assert_eq!(slow_limit_for(Some(false), false, 3), usize::MAX, "VICTORY_PIPELINE_SLOW=0: none");
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (a, b) = (new(), new());
        let mut queue = Queue::new();
        assert_eq!(queue.push_as(&a, EARLY, true), Some(true));
        assert_eq!(queue.push_as(&b, EARLY, true), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(false, usize::MAX).unwrap(), &a));
        assert!(Arc::ptr_eq(&queue.pop(false, usize::MAX).unwrap(), &b));
    }

    /// A draw waiting for a pipeline raises the worker making it to normal
    /// priority, and the end of the wait lowers it again.
    #[test]
    fn a_waiting_draw_raises_the_worker_making_its_pipeline() {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetCurrentThreadId, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_LOWEST,
            THREAD_PRIORITY_NORMAL,
        };
        if !boosting() {
            return;
        }
        let p = Arc::new(Pending::new(Vec::new(), None));
        let (to_test, from_worker) = std::sync::mpsc::channel::<i32>();
        let (to_worker, from_test) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            // SAFETY: plain calls on this thread.
            unsafe {
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
                to_test.send(GetCurrentThreadId() as i32).unwrap();
                for () in from_test {
                    to_test.send(GetThreadPriority(GetCurrentThread())).unwrap();
                }
            }
        });
        let id = from_worker.recv().unwrap() as u32;
        let ask = || {
            to_worker.send(()).unwrap();
            from_worker.recv().unwrap()
        };
        boost(&p, true);
        assert_eq!(ask(), THREAD_PRIORITY_LOWEST);
        p.maker.store(u64::from(id), Ordering::SeqCst);
        boost(&p, true);
        assert_eq!(ask(), THREAD_PRIORITY_NORMAL, "raised while a draw waits");
        boost(&p, false);
        assert_eq!(ask(), base_priority(false), "its own again after the wait");
        drop(to_worker);
        worker.join().unwrap();
    }

    /// The title's description of an early-list pipeline made ready before it
    /// gets the same pending pipeline; one not on the list gets its own.
    #[test]
    fn a_pipeline_made_ready_is_the_one_the_title_gets() {
        // A shader of its own (a hash no other test uses), so the programs
        // other tests note as used cannot put this key on the early list
        // before the test does.
        let graphics = || None;
        let shaders = || {
            vec![Arc::new(Shader {
                stage: "compute",
                hash: "made-ready-test-only".to_owned(),
                #[cfg(windows)]
                key: 1,
                #[cfg(windows)]
                program: None,
                #[cfg(windows)]
                stock: OnceLock::new(),
                container: Vec::new(),
                #[cfg(windows)]
                ambient: None,
                #[cfg(windows)]
                mirror: None,
                #[cfg(windows)]
                ours: None,
                #[cfg(windows)]
                ours_pieces: OnceLock::new(),
                ours_slots: OnceLock::new(),
                #[cfg(windows)]
                translated: OnceLock::new(),
                #[cfg(windows)]
                masked: false,
                #[cfg(windows)]
                masked_twin: OnceLock::new(),
            })]
        };
        let first = adopt(Pending::new(shaders(), graphics()));
        let again = adopt(Pending::new(shaders(), graphics()));
        assert!(!Arc::ptr_eq(&first, &again), "not on the early list: each its own");
        super::super::library::note_used(&first.key);
        let ready = adopt(Pending::new(shaders(), graphics()));
        let title = adopt(Pending::new(shaders(), graphics()));
        assert!(Arc::ptr_eq(&ready, &title), "on the early list: one for its key");
    }

    #[test]
    fn save_timer_is_off_unless_asked() {
        assert_eq!(save_timer_from(None), None);
        assert_eq!(save_timer_from(Some("0")), None);
        assert_eq!(save_timer_from(Some("x")), None);
        assert_eq!(save_timer_from(Some("20")), Some(Duration::from_secs(20)));
        assert_eq!(save_timer_from(Some("1")), Some(Duration::from_secs(5)));
    }

    #[test]
    fn compute_budget_ignores_older_frames() {
        let mut spent = (u64::MAX, Duration::ZERO);
        assert_eq!(compute_time_for_frame(&mut spent, 41).copied(), Some(Duration::ZERO));
        let exhausted = Duration::from_secs(3);
        *compute_time_for_frame(&mut spent, 42).unwrap() = exhausted;
        assert!(compute_time_for_frame(&mut spent, 41).is_none());
        assert_eq!(compute_time_for_frame(&mut spent, 42).copied(), Some(exhausted));
        assert_eq!(compute_time_for_frame(&mut spent, 43).copied(), Some(Duration::ZERO));
    }

    #[test]
    fn worker_count_follows_the_processors_and_the_switch() {
        assert_eq!(worker_count(None, 1), 2);
        assert_eq!(worker_count(None, 24), 16);
        assert_eq!(worker_count(None, 64), 16);
        assert_eq!(worker_count(Some(0), 24), 1);
        assert_eq!(worker_count(Some(20), 24), 20);
        assert_eq!(worker_count_for(None, 8, true), 6);
        assert_eq!(worker_count_for(None, 16, true), 8);
        assert_eq!(worker_count_for(None, 24, true), 8);
        assert_eq!(worker_count_for(Some(12), 8, true), 12);
    }

    /// A compile the memory guard put off is not recorded as refused: the
    /// pipeline is made again once the pause is over and the memory is back.
    #[test]
    fn a_compile_put_off_for_memory_is_tried_again_not_recorded() {
        let slot: OnceLock<Option<u32>> = OnceLock::new();
        // Put off for memory: nothing recorded, so a later build still can be.
        assert!(!settle(&slot, None, true));
        assert!(slot.get().is_none());
        // The memory is back: made, and recorded once.
        assert!(settle(&slot, Some(7), false));
        assert_eq!(slot.get(), Some(&Some(7)));
        assert!(!settle(&slot, Some(8), false), "recorded once");
        // A build that gave something is recorded even if a compile of
        // another pipeline was put off on the thread meanwhile.
        let other: OnceLock<Option<u32>> = OnceLock::new();
        assert!(settle(&other, Some(1), true));
        // The host's own refusal is recorded for the run, as before.
        let own: OnceLock<Option<u32>> = OnceLock::new();
        assert!(settle(&own, None, false));
        assert_eq!(own.get(), Some(&None));
    }

    /// The same through [`Pending::make_with`]: the first build is put off for
    /// memory and leaves the pipeline unmade and unqueued, paused; after the
    /// pause the next build is made and recorded.
    #[test]
    fn a_pipeline_whose_compile_was_put_off_for_memory_is_made_later() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        p.queue_state.store(MAKING, Ordering::Relaxed);
        p.make_with(|| {
            // What the gate does on this thread when it will not start a compile.
            let low = Some(crate::memguard::figures_of(1 << 35, 1 << 36, 1 << 30, 0));
            crate::memguard::refuse_compile("a test", crate::memguard::Verdict::Commit, low);
            None
        });
        assert!(p.made.get().is_none(), "not recorded as refused");
        assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED, "the next ask queues it again");
        assert!(p.retry_waits(), "but not at once");
        assert!(!crate::memguard::deferred(), "the thread's flag is taken");
        // Not queued during the pause, and a draw does not wait for it.
        start(&p, REQUESTED);
        assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let began = Instant::now();
        assert!(ready(&p).is_none());
        assert!(began.elapsed() < Duration::from_millis(400), "no budget spent waiting for a paused pipeline");
        // The pause is over and the memory is back: the build runs again.
        p.retry_at.store(0, Ordering::Relaxed);
        assert!(!p.retry_waits());
        let mut ran = false;
        p.make_with(|| {
            ran = true;
            None
        });
        assert!(ran);
        assert!(matches!(p.made.get(), Some(None)), "now recorded (here: the host had no pipeline for no shaders)");
    }

    /// A wait for a pipeline whose compile is put off for memory ends at the
    /// put-off and spends no budget on the pause (the wait budget is 500 ms).
    #[test]
    fn a_wait_ends_when_its_compile_is_put_off() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let maker = {
            let p = Arc::clone(&p);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(50));
                p.make_with(|| {
                    crate::memguard::refuse_compile("a test", crate::memguard::Verdict::Commit, None);
                    None
                });
            })
        };
        let began = Instant::now();
        // A frame number no other test uses, so the budget is this wait's own.
        wait(&p, 0x7e57_0b0b, true);
        let took = began.elapsed();
        maker.join().unwrap();
        assert!(took >= Duration::from_millis(40), "it waited for the put-off: {took:?}");
        assert!(took < Duration::from_millis(400), "and not for the budget: {took:?}");
        assert!(p.made.get().is_none(), "a put-off pipeline is not recorded");
        assert!(p.retry_waits());
    }

    /// A panic after a compile was put off on the thread is a failure of its
    /// own, recorded, not a pause.
    #[test]
    fn a_panicking_build_is_recorded_even_after_a_put_off_compile() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        p.make_with(|| {
            crate::memguard::refuse_compile("a test", crate::memguard::Verdict::Commit, None);
            panic!("synthetic build panic after a compile was put off")
        });
        assert!(matches!(p.made.get(), Some(None)));
        assert!(!p.retry_waits());
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A panic while a pipeline is made comes back as its message, the
    /// text of a formatted or a plain one alike, and a call that does not
    /// panic gives its own answer; nothing unwinds past `contained`, so the
    /// worker that made it goes on to its bookkeeping.
    #[test]
    fn a_panic_while_making_is_kept_and_named() {
        let formatted = contained(|| -> Option<u32> { panic!("stage {} refused", 3) });
        assert_eq!(formatted, Err("stage 3 refused".to_owned()));
        let plain = contained(|| -> Option<u32> { panic!("no root signature") });
        assert_eq!(plain, Err("no root signature".to_owned()));
        let other = contained(|| -> Option<u32> { std::panic::panic_any(7u32) });
        assert_eq!(other, Err("a panic with no message".to_owned()));
        assert_eq!(contained(|| Some(5u32)), Ok(Some(5)));
        assert_eq!(contained(|| None::<u32>), Ok(None));
    }

    /// A panic inside a build must not take the worker thread with it, nor
    /// leave the queue entry open for ever.
    #[test]
    fn a_panicking_pipeline_is_refused_and_the_worker_continues() {
        let bad = Arc::new(Pending::new(Vec::new(), None));
        let good = Arc::new(Pending::new(Vec::new(), None));
        let failed = bad.clone();
        let next = good.clone();
        let worker = std::thread::spawn(move || {
            failed.make_with(|| panic!("synthetic pipeline build panic"));
            next.make_with(|| None);
        });

        worker.join().expect("the pipeline worker should survive");
        assert!(matches!(bad.made.get(), Some(None)));
        assert!(matches!(good.made.get(), Some(None)));

        bad.make_with(|| panic!("the refused pipeline should stay complete"));
        assert!(matches!(bad.made.get(), Some(None)));
    }

    /// A pipeline left out on purpose (a ray-tracing resolve without the structure builder)
    /// is never queued, so never made: it is counted as left out, and named so, not as
    /// "being made" (some 630 indirect dispatches a frame were, in every gameplay frame).
    #[test]
    fn pipelines_left_out_are_counted_and_never_queued() {
        let mut p = Pending::new(Vec::new(), None);
        p.left_out = Some("shades ray-tracing hits without BVH, left out");
        let p = Arc::new(p);
        let before = LEFT_OUT.load(Ordering::Relaxed);
        assert!(ready(&p).is_none());
        assert!(ready(&p).is_none());
        assert!(!now(&p));
        assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert!(p.made.get().is_none());
        assert!(LEFT_OUT.load(Ordering::Relaxed) >= before + 2);
        #[cfg(feature = "diagnostics")]
        assert_eq!(
            missing(&p).as_deref(),
            Some("left out on purpose: shades ray-tracing hits without BVH, left out")
        );
    }

    /// The heads' blend-shape map is a first-scene producer: started when the
    /// title creates its pipeline, first in the workers' queue, and its dispatch
    /// waits with the passes over the screen's budget, not the ordinary one.
    #[test]
    fn the_most_dropped_is_taken_first() {
        let one = |(key, draws): (&str, u64)| {
            let mut p = Pending::new(Vec::new(), None);
            p.key = key.to_owned();
            p.dropped_draws.store(draws, Ordering::Relaxed);
            Arc::new(p)
        };
        let mut list: VecDeque<_> =
            [("a", 3), ("b", 0), ("c", 4013), ("d", 3), ("e", 40)].map(one).into();
        let taken: Vec<String> =
            std::iter::from_fn(|| most_dropped(&mut list)).map(|p| p.key.clone()).collect();
        assert_eq!(taken, ["c", "e", "a", "d", "b"]);
    }

    #[test]
    fn the_head_blend_shape_map_is_made_at_creation() {
        let shader = |hash: &str| {
            Arc::new(Shader {
                stage: "compute",
                hash: hash.to_owned(),
                #[cfg(windows)]
                key: 1,
                #[cfg(windows)]
                program: None,
                #[cfg(windows)]
                stock: OnceLock::new(),
                container: Vec::new(),
                #[cfg(windows)]
                ambient: None,
                #[cfg(windows)]
                mirror: None,
                #[cfg(windows)]
                ours: None,
                #[cfg(windows)]
                ours_pieces: OnceLock::new(),
                ours_slots: OnceLock::new(),
                #[cfg(windows)]
                translated: OnceLock::new(),
                #[cfg(windows)]
                masked: false,
                #[cfg(windows)]
                masked_twin: OnceLock::new(),
            })
        };
        let head = Pending::new(vec![shader(HEAD_BLEND_SHAPE_MAP)], None);
        assert!(head.scene_input && head.screen, "made at creation, with the screen passes' budget");
        let other = Pending::new(vec![shader("0123456789abcdef")], None);
        assert!(!other.scene_input && !other.screen);
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        let r = ready(&p);
        if compute_waits() {
            // A compute pipeline is made on the asking thread (#243,
            // `VICTORY_PIPELINE_COMPUTE_WAIT`, on by default): nothing waits
            // for the next launch.
            assert!(p.made.get().is_some());
            return;
        }
        assert!(r.is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    /// Kept workers go to compute ones a dispatch asked for, or to graphics.
    #[test]
    fn kept_workers_are_not_for_early_compute_ones() {
        let compute = || Arc::new(Pending::new(Vec::new(), None));
        let (early_a, early_b, long_c, asked) = (compute(), compute(), compute(), compute());
        let mut queue = Queue::new();
        queue.early_compute_cap = 1;
        queue.push_as(&early_a, EARLY, false);
        queue.push_as(&early_b, EARLY, false);
        queue.push_as(&long_c, EARLY, true);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &early_a));
        assert!(queue.pop(false, 1).is_none(), "the kept worker is not for early or slow ones");
        queue.push_as(&asked, REQUESTED, false);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &asked));
        assert_eq!(queue.early_compute_now, 1, "an asked-for one is not counted");
        queue.early_compute_now -= 1;
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &early_b));
    }

    #[test]
    fn a_quicker_compute_one_goes_first() {
        let one = |key: &str| {
            let mut p = Pending::new(Vec::new(), None);
            p.key = key.to_owned();
            Arc::new(p)
        };
        let ms = |key: &str| match key {
            "long" => 20_000,
            "slow" => 3_000,
            _ => 0,
        };
        let (long, slow, quick, also_quick) = (one("long"), one("slow"), one("quick"), one("also quick"));
        let mut list: VecDeque<_> = [slow.clone(), quick.clone(), also_quick.clone()].into();
        assert!(Arc::ptr_eq(&quicker(&mut list, long.clone(), ms), &quick));
        assert!(Arc::ptr_eq(&list[0], &long), "the long one is next in line again");
        assert!(Arc::ptr_eq(&quicker(&mut list, quick.clone(), ms), &quick), "none is quicker");
        assert_eq!(list.len(), 3);
    }

    #[test]
    fn compute_ahead_takes_the_quickest_and_never_a_long_one() {
        let one = |key: &str, long: bool| {
            let mut p = Pending::new(Vec::new(), None);
            p.key = key.to_owned();
            p.long = long;
            Arc::new(p)
        };
        let ms = |key: &str| if key == "slow" { 3_000 } else { 0 };
        let (slow, resolve, quick, also_quick) =
            (one("slow", false), one("resolve", true), one("quick", false), one("also quick", false));
        let mut list: VecDeque<_> = [slow.clone(), resolve.clone(), quick.clone(), also_quick.clone()].into();
        assert!(Arc::ptr_eq(&compute_ahead(&mut list, ms).unwrap(), &quick));
        assert!(Arc::ptr_eq(&compute_ahead(&mut list, ms).unwrap(), &also_quick));
        assert!(Arc::ptr_eq(&compute_ahead(&mut list, ms).unwrap(), &slow));
        assert!(compute_ahead(&mut list, ms).is_none(), "the long one waits its turn");
        assert_eq!(list.len(), 1);
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &requested));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &earlier));
        assert!(queue.pop(false, 1).is_none());
    }

    /// A worker of what draws wait on takes screen and asked ones, and
    /// leaves the early and slow lists to the others.
    #[test]
    fn asked_workers_leave_the_slow_list() {
        let of = |screen| {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = screen;
            Arc::new(p)
        };
        let (slow, early, asked, screen) = (of(false), of(false), of(false), of(true));
        let mut queue = Queue::new();
        assert_eq!(queue.push_as(&slow, EARLY, true), Some(true));
        assert_eq!(queue.push_as(&early, EARLY, false), Some(true));
        assert_eq!(queue.push_as(&asked, REQUESTED, false), Some(true));
        assert_eq!(queue.push_as(&screen, REQUESTED, false), Some(true));
        assert!(Arc::ptr_eq(&queue.pop_in(false, true, 1).unwrap(), &screen));
        assert!(Arc::ptr_eq(&queue.pop_in(false, true, 1).unwrap(), &asked));
        assert!(queue.pop_in(false, true, 1).is_none());
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &early));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &slow));
    }

    #[test]
    fn promoted_work_releases_its_early_references_while_requests_continue() {
        let mut queue = Queue::new();
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (regular, slow) = (new(), new());
        queue.push_as(&regular, EARLY, false);
        queue.push_as(&slow, EARLY, true);
        let mut completed = Vec::new();
        for i in 0..128 {
            let p = new();
            completed.push(Arc::downgrade(&p));
            assert_eq!(queue.push_as(&p, EARLY, i % 2 == 0), Some(true));
            assert_eq!(queue.push_as(&p, REQUESTED, false), Some(false));
            assert!(Arc::ptr_eq(&p, &queue.pop(false, 1).unwrap()));
        }
        let held = completed.iter().filter(|p| p.strong_count() != 0).count();
        assert!(held <= 2, "{held} completed jobs still held by early queues");
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &regular));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &slow));
        assert!(queue.pop(false, 1).is_none());
    }

    #[test]
    fn pipelines_known_to_take_long_leave_workers_for_the_others() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (long, longer, asked, quick) = (new(), new(), new(), new());
        let mut queue = Queue::new();
        for p in [&long, &longer, &asked] {
            assert_eq!(queue.push_as(p, EARLY, true), Some(true));
        }
        assert_eq!(queue.push_as(&quick, EARLY, false), Some(true));
        // The quick one first, then one long one at a time; one a draw asks
        // for waits for nobody.
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &quick));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &long));
        assert!(queue.pop(false, 1).is_none());
        assert_eq!(queue.push_as(&asked, REQUESTED, true), Some(false));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &asked));
        assert!(!asked.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        queue.slow_now -= 1;
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &longer));
        assert!(queue.pop(false, 1).is_none());
    }

    /// An extra thread takes a slow pipeline only while nothing is requested
    /// and no pass over the screen waits, skips one promoted since, and
    /// leaves the workers' slow count alone; the extras are capped at the
    /// processors left.
    #[test]
    fn extra_threads_take_slow_ones_only_when_nothing_is_asked_for() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (long, promoted, longer, asked) = (new(), new(), new(), new());
        let mut queue = Queue::new();
        for p in [&long, &promoted, &longer] {
            assert_eq!(queue.push_as(p, EARLY, true), Some(true));
        }
        assert_eq!(queue.push_as(&asked, REQUESTED, false), Some(true));
        assert!(queue.take_slow().is_none());
        assert!(Arc::ptr_eq(&queue.pop(false, 0).unwrap(), &asked));
        let screen = {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = true;
            Arc::new(p)
        };
        if screens_first() {
            assert_eq!(queue.push(&screen, REQUESTED), Some(true));
            assert!(queue.take_slow().is_none());
            assert!(Arc::ptr_eq(&queue.pop(true, 0).unwrap(), &screen));
        }
        assert!(Arc::ptr_eq(&queue.take_slow().unwrap(), &long));
        assert_eq!(long.queue_state.load(Ordering::Relaxed), MAKING);
        assert!(!long.was_slow.load(Ordering::Relaxed));
        assert_eq!(queue.slow_now, 0);
        // A draw asked for this one meanwhile, and a worker has it.
        assert_eq!(queue.push_as(&promoted, REQUESTED, true), Some(false));
        assert!(Arc::ptr_eq(&queue.pop(false, 0).unwrap(), &promoted));
        assert!(Arc::ptr_eq(&queue.take_slow().unwrap(), &longer));
        assert!(queue.take_slow().is_none());
        assert_eq!(queue.slow_now, 0);
        assert_eq!(extras_for(12, 16, 32), 12);
        assert_eq!(extras_for(20, 16, 32), 12);
        assert_eq!(extras_for(4, 16, 8), 0);
        assert_eq!(extras_for(0, 2, 32), 0);
    }

    /// A wait is given up before it begins only when it cannot end within
    /// the budget: the pipeline was first asked for longer ago than that, or
    /// no worker has it and the front of the line has stood that long.
    #[test]
    fn a_wait_that_cannot_end_in_the_budget_is_not_begun() {
        let budget = Duration::from_millis(500);
        let (young, old) = (Some(Duration::from_millis(20)), Some(Duration::from_millis(501)));
        // A first use on a warm cache: the front is young, the wait is kept.
        assert_eq!(skip_wait(false, young, Some(Duration::ZERO), budget), None);
        assert_eq!(skip_wait(false, None, None, budget), None);
        // In a worker's hands and asked for within the budget: kept, whatever the line.
        assert_eq!(skip_wait(true, old, young, budget), None);
        assert_eq!(skip_wait(true, old, Some(budget), budget), None);
        // Asked for longer ago than the budget: not begun, in hand or not.
        assert_eq!(skip_wait(true, young, old, budget), Some(Skip::Old));
        assert_eq!(skip_wait(false, None, old, budget), Some(Skip::Old));
        // No worker has it and the front has stood a budget: not begun, a first use too.
        assert_eq!(skip_wait(false, old, Some(Duration::ZERO), budget), Some(Skip::Behind));
        assert_eq!(skip_wait(false, old, None, budget), Some(Skip::Behind));
        // A time never noted is "just now", not "long ago".
        assert_eq!(since(0, 10_000), None);
        assert_eq!(since(1, 601), Some(Duration::from_millis(600)));
        assert_eq!(since(700, 601), Some(Duration::ZERO));
        assert_eq!(skip_wait(true, None, since(0, 10_000), budget), None);
    }

    /// The front of the requested line is the oldest entry no worker took.
    #[test]
    fn the_front_of_the_line_is_the_oldest_requested_one() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (early, first, second) = (new(), new(), new());
        let mut queue = Queue::new();
        assert_eq!(queue.front_ms(), 0);
        assert_eq!(queue.push_as(&early, EARLY, false), Some(true));
        assert_eq!(queue.front_ms(), 0);
        assert_eq!(queue.push_as(&first, REQUESTED, false), Some(true));
        first.queued_ms.store(7, Ordering::Relaxed);
        assert_eq!(queue.push_as(&second, REQUESTED, false), Some(true));
        second.queued_ms.store(9, Ordering::Relaxed);
        assert_eq!(queue.front_ms(), 7);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &first));
        assert_eq!(queue.front_ms(), 9);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &second));
        assert_eq!(queue.front_ms(), 0);
        assert_eq!(early.queued_ms.load(Ordering::Relaxed), 0);
    }

    /// A first use (`VICTORY_PIPELINE_FIRST_USE=1`) goes to the front of the
    /// requested line, ahead of those queued before it; the front's time is its own.
    #[test]
    fn a_first_use_goes_to_the_front_of_the_line() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (older, first) = (new(), new());
        first.first_use.store(true, Ordering::Relaxed);
        let mut queue = Queue::new();
        assert_eq!(queue.push_as(&older, REQUESTED, false), Some(true));
        assert_eq!(queue.push_as(&first, REQUESTED, false), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &first));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &older));
    }

    /// The structure builder's drops are counted as left out.
    #[test]
    fn the_builder_left_out_is_counted() {
        let before = LEFT_OUT.load(Ordering::Relaxed);
        count_left_out();
        assert!(LEFT_OUT.load(Ordering::Relaxed) > before);
    }

    #[test]
    fn slow_pipelines_get_the_quiet_limit_while_nothing_else_is_queued() {
        let mut queue = Queue::new();
        assert_eq!(queue.slow_cap(), quiet_slow_limit());
        let long = Arc::new(Pending::new(Vec::new(), None));
        assert_eq!(queue.push_as(&long, EARLY, true), Some(true));
        assert_eq!(queue.slow_cap(), quiet_slow_limit());
        let quick = Arc::new(Pending::new(Vec::new(), None));
        assert_eq!(queue.push_as(&quick, EARLY, false), Some(true));
        assert_eq!(queue.slow_cap(), slow_limit());
        queue.others_at = Instant::now().checked_sub(QUIET);
        assert_eq!(queue.slow_cap(), quiet_slow_limit());
    }

    #[test]
    fn the_quiet_slow_limit_follows_its_switch() {
        assert_eq!(quiet_limit(None, 24, 6), 6);
        assert_eq!(quiet_limit(Some("0"), 24, 6), 6);
        assert_eq!(quiet_limit(Some("3/4"), 24, 6), 18);
        assert_eq!(quiet_limit(Some("3/4"), 4, 2), 3);
        assert_eq!(quiet_limit(Some("all"), 24, 6), 24);
        assert_eq!(quiet_limit(Some("all"), 1, 1), 1);
    }

    #[test]
    fn the_longest_unclaimed_is_taken_first() {
        let one = |key: &str| {
            let mut p = Pending::new(Vec::new(), None);
            p.key = key.to_owned();
            p.queue_state.store(EARLY, Ordering::Relaxed);
            Arc::new(p)
        };
        let ms = |key: &str| match key {
            "a" => 5_000,
            "b" | "c" | "d" => 130_000,
            _ => 0,
        };
        let mut list: VecDeque<_> = ["a", "b", "c", "d", "e"].map(one).into();
        list[1].queue_state.store(MAKING, Ordering::Relaxed);
        let taken: Vec<String> = std::iter::from_fn(|| longest(&mut list, ms)).map(|p| p.key.clone()).collect();
        assert_eq!(taken, ["c", "d", "a", "e"]);
    }

    #[test]
    fn the_shortest_unclaimed_is_taken_first() {
        let one = |key: &str| {
            let mut p = Pending::new(Vec::new(), None);
            p.key = key.to_owned();
            p.queue_state.store(EARLY, Ordering::Relaxed);
            Arc::new(p)
        };
        let ms = |key: &str| match key {
            "a" => 5_000,
            "b" | "c" => 1_200,
            "d" => 130_000,
            _ => 0,
        };
        let mut list: VecDeque<_> = ["a", "b", "c", "d", "e"].map(one).into();
        list[1].queue_state.store(MAKING, Ordering::Relaxed);
        let taken: Vec<String> = std::iter::from_fn(|| shortest(&mut list, ms)).map(|p| p.key.clone()).collect();
        assert_eq!(taken, ["e", "c", "a", "d"]);
    }

    /// Passes over the screen go before all others, and workers of their own
    /// take nothing else.
    #[test]
    fn passes_over_the_screen_go_first() {
        let of = |screen| {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = screen;
            Arc::new(p)
        };
        let (world, screen) = (of(false), of(true));
        let mut queue = Queue::new();
        assert_eq!(queue.push(&world, REQUESTED), Some(true));
        assert_eq!(queue.push(&screen, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(true, 1).unwrap(), &screen));
        assert!(queue.pop(true, 1).is_none());
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &world));
    }

    #[test]
    fn dead_rt_container_matcher_skips_only_rt_passes_and_never_non_rt_skinning() {
        assert_eq!(
            dead_rt_kind(b"..\0CSComputeSkinningRigidVelocity_1c34db0a_Wrapped\0.."),
            Some(DeadRtKind::Skin)
        );
        assert_eq!(
            dead_rt_kind(b"..\0CSComputeSkinningTreeAnimVelocity_a1b2c3d4_Wrapped\0.."),
            Some(DeadRtKind::Skin)
        );
        assert_eq!(
            dead_rt_kind(b"..\0CSComputeSkinningPedSecMotionVelocity_deadbeef_Wrapped\0.."),
            Some(DeadRtKind::Skin)
        );
        assert_eq!(
            dead_rt_kind(b"..\0CSGenerateHairVB_c88a8f19_Wrapped\0.."),
            Some(DeadRtKind::Hair)
        );

        // Non-RT raster/cloth skinning passes must NEVER match.
        assert_eq!(
            dead_rt_kind(b"..\0CS_PedStandardSkinning_3_00aa11bb_Wrapped\0.."),
            None
        );
        assert_eq!(
            dead_rt_kind(b"..\0CS_PosOnlyLodSkinning_01234567_Wrapped\0.."),
            None
        );
        assert_eq!(dead_rt_kind(b"..\0computeclothSkinning\0.."), None);
        assert_eq!(dead_rt_kind(b"..\0PS_PedSkin_0001\0.."), None);

        // BVH trace passes match, while Voxels / Fallback / TemporalResolve NEVER match.
        assert_eq!(
            dead_rt_kind(b"..\0CS_ScreenProbes_TraceRays_RayBinning_BVH_Mixed\0.."),
            Some(DeadRtKind::ProbeTraceBvh)
        );
        assert_eq!(
            dead_rt_kind(b"..\0CS_ScreenProbes_TraceRays_Voxels\0.."),
            None
        );
        assert_eq!(
            dead_rt_kind(b"..\0CS_ScreenProbes_TraceRays_Fallback\0.."),
            None
        );
        assert_eq!(
            dead_rt_kind(b"..\0CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped\0.."),
            None
        );
        assert_eq!(
            dead_rt_kind(b"..\0CS_RaytraceVBuffer_ShaderBinning_WithFar\0.."),
            Some(DeadRtKind::RaytraceVBuffer)
        );
        assert_eq!(
            dead_rt_kind(b"..\0CS_RaytraceVBuffer_Voxels_RayBinning\0.."),
            None
        );
        assert_eq!(
            dead_rt_kind(b"..\0CS_RaytraceVBuffer_Fallback\0.."),
            None
        );

        // Primary gather-copy is classified separately (opt-in only).
        assert_eq!(
            dead_rt_kind(b"..\0CS_Primary_GatherCopy_00112233_Wrapped\0.."),
            Some(DeadRtKind::PrimaryGatherCopy)
        );
    }

    #[test]
    fn dead_rt_policy_is_opt_in_independent_and_blocked_when_builder_is_on() {
        use std::ffi::OsStr;
        let s = OsStr::new;

        assert_eq!(
            DeadRtPolicy::from_env(None, None, None),
            DeadRtPolicy {
                skip_dead: false,
                skip_gather_copy: false,
            }
        );
        assert_eq!(
            DeadRtPolicy::from_env(Some(s("0")), Some(s("0")), Some(s("0"))),
            DeadRtPolicy {
                skip_dead: false,
                skip_gather_copy: false,
            }
        );
        assert_eq!(
            DeadRtPolicy::from_env(None, Some(s("1")), None),
            DeadRtPolicy {
                skip_dead: true,
                skip_gather_copy: false,
            }
        );
        assert_eq!(
            DeadRtPolicy::from_env(None, None, Some(s("1"))),
            DeadRtPolicy {
                skip_dead: false,
                skip_gather_copy: true,
            }
        );
        assert_eq!(
            DeadRtPolicy::from_env(Some(s("0")), Some(s("1")), Some(s("1"))),
            DeadRtPolicy {
                skip_dead: true,
                skip_gather_copy: true,
            }
        );
        assert_eq!(
            DeadRtPolicy::from_env(Some(s("1")), Some(s("1")), Some(s("1"))),
            DeadRtPolicy {
                skip_dead: false,
                skip_gather_copy: false,
            }
        );
    }

    #[test]
    fn dead_rt_policy_gates_pending_pipelines_by_stage_and_opt_in() {
        let shader = |stage: &'static str, name: &[u8]| {
            Arc::new(Shader {
                stage,
                hash: "1122334455667788".to_owned(),
                key: 1,
                program: None,
                stock: OnceLock::new(),
                container: name.to_vec(),
                ambient: None,
                mirror: None,
                ours: None,
                ours_pieces: OnceLock::new(),
                ours_slots: OnceLock::new(),
                translated: OnceLock::from(Err(String::new())),
                masked: false,
                masked_twin: OnceLock::new(),
            })
        };
        let skip_dead_only = DeadRtPolicy {
            skip_dead: true,
            skip_gather_copy: false,
        };
        let gather_only = DeadRtPolicy {
            skip_dead: false,
            skip_gather_copy: true,
        };
        let default_off = DeadRtPolicy {
            skip_dead: false,
            skip_gather_copy: false,
        };

        let rt_skin = Pending::new_with(
            vec![shader("compute", b"CSComputeSkinningRigidVelocity_1")],
            None,
            skip_dead_only,
        );
        assert!(rt_skin.left_out.is_some());

        let non_compute = Pending::new_with(
            vec![shader("vertex", b"CSComputeSkinningRigidVelocity_1")],
            None,
            skip_dead_only,
        );
        assert_eq!(non_compute.left_out, None);

        let ped_skin = Pending::new_with(
            vec![shader("compute", b"CS_PedStandardSkinning_3")],
            None,
            skip_dead_only,
        );
        assert_eq!(ped_skin.left_out, None);

        let gather_without_opt_in = Pending::new_with(
            vec![shader("compute", b"CS_Primary_GatherCopy_1")],
            None,
            skip_dead_only,
        );
        assert_eq!(gather_without_opt_in.left_out, None);

        let gather_independent = Pending::new_with(
            vec![shader("compute", b"CS_Primary_GatherCopy_1")],
            None,
            gather_only,
        );
        assert!(gather_independent.left_out.is_some());

        let rt_skin_under_gather_only = Pending::new_with(
            vec![shader("compute", b"CSComputeSkinningRigidVelocity_1")],
            None,
            gather_only,
        );
        assert_eq!(rt_skin_under_gather_only.left_out, None);

        let rt_skin_default = Pending::new_with(
            vec![shader("compute", b"CSComputeSkinningRigidVelocity_1")],
            None,
            default_off,
        );
        assert_eq!(rt_skin_default.left_out, None);
    }

    /// A requested resolve waits behind the other requested pipelines, and
    /// no more than the limit of them are made at once, so that workers stay
    /// free for the others.
    #[test]
    fn resolves_queue_behind_draws_and_leave_workers_free() {
        let of = |resolve| {
            let mut p = Pending::new(Vec::new(), None);
            p.resolve = resolve;
            Arc::new(p)
        };
        let (r1, r2, r3, draw1, draw2) = (of(true), of(true), of(true), of(false), of(false));
        let mut queue = Queue::new();
        assert_eq!(queue.push(&r1, REQUESTED), Some(true));
        assert_eq!(queue.push(&r2, REQUESTED), Some(true));
        assert_eq!(queue.push(&r3, REQUESTED), Some(true));
        assert_eq!(queue.push(&draw1, REQUESTED), Some(true));
        // Draws jump ahead of queued resolves, wherever they were asked.
        assert!(Arc::ptr_eq(&queue.pop_with(false, false, 1, 2).unwrap(), &draw1));
        assert!(Arc::ptr_eq(&queue.pop_with(false, false, 1, 2).unwrap(), &r1));
        assert!(Arc::ptr_eq(&queue.pop_with(false, false, 1, 2).unwrap(), &r2));
        assert!(r1.as_resolve.load(Ordering::Relaxed) && r2.as_resolve.load(Ordering::Relaxed));
        assert_eq!(queue.resolves_now, 2);
        // At the limit the third waits, and a draw asked for meanwhile goes first.
        assert!(queue.pop_with(false, false, 1, 2).is_none());
        assert_eq!(queue.push(&draw2, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop_with(false, false, 1, 2).unwrap(), &draw2));
        // One finishing frees its place.
        queue.resolves_now -= 1;
        assert!(Arc::ptr_eq(&queue.pop_with(false, false, 1, 2).unwrap(), &r3));
        assert!(!draw1.as_resolve.load(Ordering::Relaxed));
        assert_eq!(resolve_limit_for(16), 12);
        assert_eq!(resolve_limit_for(8), 6);
        assert_eq!(resolve_limit_for(1), 1);
    }

    /// The extra threads leave the slow list alone while a resolve is asked
    /// for, and a first use that is no resolve still goes to the front of
    /// the requested line.
    #[test]
    fn a_queued_resolve_is_something_asked_for_and_first_uses_keep_the_front() {
        let mut resolve = Pending::new(Vec::new(), None);
        resolve.resolve = true;
        let (resolve, slow, older, first) = (
            Arc::new(resolve),
            Arc::new(Pending::new(Vec::new(), None)),
            Arc::new(Pending::new(Vec::new(), None)),
            Arc::new(Pending::new(Vec::new(), None)),
        );
        let mut queue = Queue::new();
        assert_eq!(queue.push_as(&slow, EARLY, true), Some(true));
        assert_eq!(queue.push_as(&resolve, REQUESTED, false), Some(true));
        assert!(queue.take_slow().is_none());
        assert_eq!(queue.push_as(&older, REQUESTED, false), Some(true));
        first.first_use.store(true, Ordering::Relaxed);
        assert_eq!(queue.push_as(&first, REQUESTED, false), Some(true));
        assert!(Arc::ptr_eq(&queue.pop_with(false, false, 1, 1).unwrap(), &first));
        assert!(Arc::ptr_eq(&queue.pop_with(false, false, 1, 1).unwrap(), &older));
        assert!(Arc::ptr_eq(&queue.pop_with(false, false, 1, 1).unwrap(), &resolve));
        // With nothing asked for left, the slow one is free for the extras.
        assert!(Arc::ptr_eq(&queue.take_slow().unwrap(), &slow));
    }

    /// A resolve queued behind an old resolve front is skipped as `Behind`
    /// by the resolves line's own stamp, while a draw with a young requested
    /// front keeps its wait.
    #[test]
    fn a_resolve_behind_old_resolves_is_skipped_and_a_draw_keeps_its_wait() {
        let of = |resolve| {
            let mut p = Pending::new(Vec::new(), None);
            p.resolve = resolve;
            Arc::new(p)
        };
        let (old_resolve, draw) = (of(true), of(false));
        let mut queue = Queue::new();
        assert_eq!(queue.resolves_front_ms(), 0);
        assert_eq!(queue.push(&old_resolve, REQUESTED), Some(true));
        old_resolve.queued_ms.store(1, Ordering::Relaxed);
        assert_eq!(queue.push(&draw, REQUESTED), Some(true));
        draw.queued_ms.store(900, Ordering::Relaxed);
        if resolve_split() {
            // The resolves line has its own front; the draw line's is the draw's.
            assert_eq!(queue.resolves_front_ms(), 1);
            assert_eq!(queue.front_ms(), 900);
            let budget = Duration::from_millis(500);
            assert_eq!(skip_wait(false, since(queue.resolves_front_ms(), 1000), None, budget), Some(Skip::Behind));
            assert_eq!(skip_wait(false, since(queue.front_ms(), 1000), None, budget), None);
        }
    }

    #[test]
    fn cull_chain_names_are_detected_from_containers() {
        assert_eq!(
            cull_program_name(b"\0\x01billboard_nobump:CS_RaytracingResolve_a56bfb9c_Wrapped\0"),
            Some("billboard_nobump:CS_RaytracingResolve_a56bfb9c")
        );
        assert_eq!(cull_program_name(b"nothing here"), None);
        for n in [
            "g:CS_InitDepthPyramid3x3_0123abcd",
            "CS_DepthPyramid4",
            "PS_DownsampleMinDepth",
            "CS_InitBatchCullDispatchArgs",
            "CS_BatchCullInitArgs",
            "CS_InitTotalCulledMeshlets",
            "CS_ClearCulledMeshletOffsets",
            "CS_AllocBatchCSCullOutput",
            "x:CS_BatchCullMeshlets_Prev_deadbeef",
            "CS_Tree_BatchCull",
            "CS_Visibility",
            "CS_CullMaskPass",
        ] {
            assert!(cull_in_chain(n), "{n}");
        }
        for n in ["CS_LodBlend", "CS_RaytracingResolve", "PS_Visibility2", "CS_Tonemap_0123abcd"] {
            assert!(!cull_in_chain(n), "{n}");
        }
        assert!(cull_of_container("compute", b"a:CS_Tree_BatchCull_0123abcd_Wrapped"));
        assert!(cull_of_container("pixel", b"a:PS_DownsampleMinDepth_0123abcd_Wrapped"));
        assert!(!cull_of_container("vertex", b"a:CS_Tree_BatchCull_0123abcd_Wrapped"));
    }
}
