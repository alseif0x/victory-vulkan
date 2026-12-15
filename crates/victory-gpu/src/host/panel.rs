//! The run's numbers on the picture, in every build (`VICTORY_PANEL=1`; off
//! by default; F3 or the settings menu shows and hides it while our window
//! has the focus; the time spent recording is counted in diagnostics builds
//! only): white
//! text on a black box in the upper left corner of what is shown, so that a
//! screenshot carries them, with what it costs itself on the submitting
//! thread. Made again twice a second from the counters of
//! the frame-rate line, memory and textures; a frame itself only copies the
//! box out of a buffer in the card's memory. Copied onto the swap chain's
//! buffer, behind the title's picture: saved frames and the frame recorder
//! see the title's own.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::font::{colours, glyph};
use super::{Host, HostList, transition};

/// How often the numbers change.
const EVERY: Duration = Duration::from_millis(500);

/// A character's dots, and with the space beside and below it.
const GLYPH: (u32, u32) = (5, 7);
const CELL: (u32, u32) = (6, 9);
/// Characters in a line, lines, and the box's rim in dots.
const COLUMNS: u32 = 40;
const LINES: u32 = 14;
const RIM: u32 = 3;

/// Graphs under the text (FPS, the game's CPU, its memory, the card's
/// memory): each [`GRAPH`] dots high with [`GRAPH_GAP`] below, one sample a
/// dot across the box, the newest on the right (two minutes at [`EVERY`]).
const GRAPHS: u32 = 4;
const GRAPH: u32 = 16;
const GRAPH_GAP: u32 = 3;
const HISTORY: usize = (COLUMNS * CELL.0) as usize;

/// The texts are put into one of these in turn: the card reads the others,
/// at most half a second old.
const UPLOADS: usize = 4;

fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PANEL"))
}

/// Whether it is shown now.
pub(super) fn shown() -> &'static AtomicBool {
    static SHOWN: OnceLock<AtomicBool> = OnceLock::new();
    SHOWN.get_or_init(|| AtomicBool::new(asked()))
}

/// F3 was pressed since the last call, with one of our windows in front
/// (latched every 10 ms by `menu::watch_keys` so taps are never dropped at low FPS).
fn pressed() -> bool {
    super::menu::watch_keys();
    super::menu::take_f3_pressed()
}

/// F8 or F7 was pressed since the last call, with one of our windows in
/// front: the flush it asks for (`crate::resource::ask_flush`).
fn flush_pressed() -> Option<u8> {
    super::menu::watch_keys();
    let f8 = super::menu::take_f8_pressed();
    let f7 = super::menu::take_f7_pressed();
    if f7 {
        Some(crate::resource::FLUSH_HARD)
    } else if f8 {
        Some(crate::resource::FLUSH_SOFT)
    } else {
        None
    }
}

/// A box's characters in a line, and lines.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Shape {
    columns: u32,
    lines: u32,
    /// Graphs under the lines ([`GRAPHS`]).
    graphs: u32,
}

/// The numbers panel's box.
const PANEL: Shape = Shape { columns: COLUMNS, lines: LINES, graphs: GRAPHS };

impl Shape {
    /// A box of text alone: `columns` characters a line, `lines` lines, no
    /// graphs (the stage times, `stage_times.rs`).
    pub(super) const fn text(columns: u32, lines: u32) -> Shape {
        Shape { columns, lines, graphs: 0 }
    }
}

/// The height in pixels of the top `lines` lines of a text box with its rim,
/// a dot being `scale` pixels: what [`Buffers::copy_high`] copies of a box
/// whose lower lines are empty.
pub(super) const fn lines_high(lines: u32, scale: u32) -> u32 {
    (lines * CELL.1 + 2 * RIM) * scale
}

/// The height in pixels of the numbers panel's box at `scale`: what lies
/// below it in the corner starts there.
pub(super) const fn panel_high(scale: u32) -> u32 {
    size(PANEL, scale).1
}

/// Placement and repaint state of a HUD layer for backend-agnostic Vulkan blitting.
#[cfg(feature = "vulkan")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HudPaint {
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) w: u32,
    pub(crate) h: u32,
    pub(crate) bpp: usize,
    pub(crate) dirty: bool,
    pub(crate) tag: u64,
}

/// The box's size in pixels, a dot being `scale` of them each way.
pub(super) const fn size(shape: Shape, scale: u32) -> (u32, u32) {
    (
        (shape.columns * CELL.0 + 2 * RIM) * scale,
        (shape.lines * CELL.1 + shape.graphs * (GRAPH + GRAPH_GAP) + 2 * RIM) * scale,
    )
}

/// Pixels to a dot for a picture that high: a 720-line screenshot of it
/// shows one and a third.
pub(super) fn scale(height: u32) -> u32 {
    (height / 540).max(1)
}

/// Whether a dot of the picture of `lines` and `graphs` is white.
fn lit(lines: &[String], graphs: &[Vec<f32>], shape: Shape, x: u32, y: u32) -> bool {
    let (Some(x), Some(y)) = (x.checked_sub(RIM), y.checked_sub(RIM)) else {
        return false;
    };
    if let Some(below) = y.checked_sub(shape.lines * CELL.1) {
        return graph_lit(graphs, shape, x, below);
    }
    if x % CELL.0 >= GLYPH.0 || y % CELL.1 >= GLYPH.1 || x / CELL.0 >= shape.columns {
        return false;
    }
    let Some(&c) = lines.get((y / CELL.1) as usize).and_then(|l| l.as_bytes().get((x / CELL.0) as usize)) else {
        return false;
    };
    (glyph(c.to_ascii_uppercase())[(y % CELL.1) as usize] >> (GLYPH.0 - 1 - x % CELL.0)) & 1 != 0
}

/// Whether a dot `below` the lines, `x` across, is white: a bar as high as
/// the sample in its column (0 to 1 of the graph's scale), and a dotted line
/// at the bottom of each graph.
fn graph_lit(graphs: &[Vec<f32>], shape: Shape, x: u32, below: u32) -> bool {
    let (i, within) = ((below / (GRAPH + GRAPH_GAP)) as usize, below % (GRAPH + GRAPH_GAP));
    let width = shape.columns * CELL.0;
    if i >= shape.graphs as usize || within >= GRAPH || x >= width {
        return false;
    }
    if within == GRAPH - 1 {
        return x % 2 == 0;
    }
    let Some(samples) = graphs.get(i) else {
        return false;
    };
    // The newest on the right.
    let back = (width - 1 - x) as usize;
    let Some(&value) = samples.len().checked_sub(1 + back).and_then(|k| samples.get(k)) else {
        return false;
    };
    let high = (value.clamp(0.0, 1.0) * (GRAPH - 1) as f32).round() as u32;
    within + high >= GRAPH - 1
}

/// Paints the top `max_height` pixels (clamped to `size(shape, scale).1`) of the box
/// as rows of `pitch` bytes into `out` (reusing its allocation).
pub(super) fn painted_into(
    lines: &[String],
    graphs: &[Vec<f32>],
    shape: Shape,
    scale: u32,
    colours: [&[u8]; 2],
    pitch: usize,
    max_height: u32,
    out: &mut Vec<u8>,
) {
    let (width, full_height) = size(shape, scale);
    let height = full_height.min(max_height);
    let bytes = colours[0].len();
    out.clear();
    out.resize(pitch * height as usize, 0);
    let dot_rows = height / scale;
    let dot_cols = width / scale;
    for y in 0..dot_rows {
        let top = pitch * (y * scale) as usize;
        for x in 0..dot_cols {
            let colour = colours[usize::from(lit(lines, graphs, shape, x, y))];
            for i in 0..scale {
                let at = top + (x * scale + i) as usize * bytes;
                out[at..at + bytes].copy_from_slice(colour);
            }
        }
        for i in 1..scale as usize {
            out.copy_within(top..top + pitch, top + i * pitch);
        }
    }
}

/// The box as rows of `pitch` bytes.
fn painted(lines: &[String], graphs: &[Vec<f32>], shape: Shape, scale: u32, colours: [&[u8]; 2], pitch: usize) -> Vec<u8> {
    let mut out = Vec::new();
    painted_into(lines, graphs, shape, scale, colours, pitch, u32::MAX, &mut out);
    out
}

/// The counters read for it. They grow, and go back to 0 with the frame-rate
/// line (right behind a look of ours).
#[derive(Clone, Copy, Default)]
struct Counters([u64; COUNTERS]);

const COUNTERS: usize = 11;

impl Counters {
    fn now() -> Counters {
        use super::{CARD_CLOCK_US, COPY_BACK, PREPARING};
        #[cfg(feature = "diagnostics")]
        let recording = crate::copystat::peek(crate::copystat::C::RecordNs);
        #[cfg(not(feature = "diagnostics"))]
        let recording = 0;
        let get = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
        Counters([
            super::worked(),
            get(&CARD_CLOCK_US[0]),
            get(&CARD_CLOCK_US[1]),
            get(&CARD_CLOCK_US[2]),
            get(&PREPARING[3]),
            get(&COPY_BACK[0]),
            get(&COPY_BACK[1]),
            get(&crate::shadow::CARD_STATS[0]),
            crate::draw::dropped_now(),
            recording,
            crate::draw::drawn(),
        ])
    }

    /// What came since `before`, per frame.
    fn since(self, before: Counters, frames: f64) -> [f64; COUNTERS] {
        let mut out = [0.0; COUNTERS];
        for (i, out) in out.iter_mut().enumerate() {
            let (was, is) = (before.0[i], self.0[i]);
            *out = if is >= was { is - was } else { is } as f64 / frames;
        }
        out
    }
}

/// The process's memory in bytes: in physical memory, and committed
/// (private bytes).
pub(crate) fn process_memory() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as u64, c.PagefileUsage as u64)
}

/// The PC's memory in bytes: physical free and in all, and what is left to
/// commit before the system's limit.
fn pc_memory() -> (u64, u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (m.ullAvailPhys, m.ullTotalPhys, m.ullAvailPageFile)
}

/// CPU time in 100 ns units: this process's (kernel and user), and the
/// whole PC's idle and busy-or-idle (kernel, which holds idle, and user).
fn cpu_times() -> (u64, u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes, GetSystemTimes};
    let t = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime);
    let z = || FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (z(), z(), z(), z());
    // SAFETY: our own process; room for the answers.
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) };
    let (mut idle, mut sys_kernel, mut sys_user) = (z(), z(), z());
    // SAFETY: room for the answers.
    unsafe { GetSystemTimes(&mut idle, &mut sys_kernel, &mut sys_user) };
    (t(kernel) + t(user), t(idle), t(sys_kernel) + t(sys_user))
}

/// The game's and the PC's CPU use in percent between two [`cpu_times`]
/// `seconds` apart on `cores` logical processors.
fn cpu_percent(before: (u64, u64, u64), now: (u64, u64, u64), seconds: f64, cores: f64) -> (f64, f64) {
    let ours = now.0.saturating_sub(before.0) as f64 / 1e7;
    let game = 100.0 * ours / (seconds * cores).max(1e-9);
    let (idle, all) = (now.1.saturating_sub(before.1) as f64, now.2.saturating_sub(before.2) as f64);
    let pc = if all > 0.0 { 100.0 * (all - idle) / all } else { 0.0 };
    (game.clamp(0.0, 100.0), pc.clamp(0.0, 100.0))
}

/// What the panel says of the PC beside the run's counters.
#[derive(Clone, Copy, Default)]
struct Pc {
    cpu_game: f64,
    cpu_pc: f64,
    free: u64,
    total: u64,
    commit_left: u64,
}

/// The lines of [`Pc`].
fn pc_lines(pc: Pc) -> [String; 2] {
    let gb = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    [
        format!("CPU GAME {:.0}%  PC {:.0}%", pc.cpu_game, pc.cpu_pc),
        format!("FREE RAM {:.1}/{:.0} GB  COMMIT LEFT {:.1}", gb(pc.free), gb(pc.total), gb(pc.commit_left)),
    ]
}

/// The line that names the graphs, top to bottom.
const LEGEND: &str = "GRAPHS 2 MIN: FPS/60 CPU RAM/PC VRAM";

/// Show the applied mode and, when the backend reports it, the last present count.
pub(super) fn generated(fps: f64, reading: crate::streamline::FramegenReading) -> String {
    use crate::streamline::FramegenReading;
    match reading {
        FramegenReading::Off => "FRAME GEN OFF".to_owned(),
        FramegenReading::Dlss(None) => "FRAME GEN ON  WAITING FOR PRESENT".to_owned(),
        FramegenReading::Dlss(Some(per)) => {
            format!("FRAME GEN ON {per}X  SHOWN {:.1} FPS", fps * f64::from(per))
        }
        FramegenReading::Fsr => "FSR 3 FRAME GEN ON  TARGET 2X".to_owned(),
    }
}

/// The upscaling line: DLSS's mode and preset, or that the title's own
/// upscaling runs.
fn upscaler(dlss: Option<(&str, Option<char>)>) -> String {
    match dlss {
        Some((mode, Some(preset))) => format!("DLSS {mode}  PRESET {preset}").to_uppercase(),
        Some((mode, None)) => format!("DLSS {mode}").to_uppercase(),
        None => "DLSS OFF  THE TITLE UPSCALES".to_owned(),
    }
}

/// The text. `c`: [`Counters`] per frame, `ms` a frame's time, `worst` the
/// longest frame's, `cost` what this takes of a frame, in microseconds,
/// `output` the picture's size.
fn text(c: &[f64; COUNTERS], ms: f64, worst: f64, cost: f64, pc: Pc, output: (u32, u32), host: &Host) -> Vec<String> {
    let gb = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    let (_, private) = process_memory();
    let [budget, used, _, shared] = host.video_memory().unwrap_or_default();
    let idle = (c[1] / 1e3).min(ms);
    let fps = 1e3 / ms.max(0.001);
    let console = match crate::console::current() {
        crate::console::Console::SeriesS => "SERIES S",
        crate::console::Console::SeriesX => "SERIES X",
    };
    let dlss = crate::streamline::upscaled_lately();
    let size = |[w, h]: [u32; 2]| format!("{w}X{h}");
    let picture = match dlss {
        Some((_, scene, out, _)) => format!("SCENE {}  OUTPUT {}", size(scene), size(out)),
        None => format!("OUTPUT {}", size([output.0, output.1])),
    };
    let rays = if std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1") { "RAY TRACING ON" } else { "RAY TRACING OFF" };
    let [cpu, free] = pc_lines(pc);
    vec![
        format!("FPS {fps:.1}  FRAME {ms:.1} MS  LONGEST {worst:.0}"),
        format!("{console}  BUILD {}", env!("VICTORY_BUILD")).to_uppercase(),
        picture,
        upscaler(dlss.map(|(mode, _, _, preset)| (mode, preset))),
        generated(fps, crate::streamline::framegen_reading()),
        rays.to_owned(),
        format!("GPU BUSY {:.1} MS  WAITS FOR GPU {:.1}", ms - idle, c[3] / 1e3),
        format!("DRAWS {:.0}  DROPPED {:.0}", c[10], c[8]),
        format!("RAM {:.1} GB", gb(private)),
        format!("VRAM {:.1}/{:.1} GB  SHARED {:.1}", gb(used), gb(budget), gb(shared)),
        cpu,
        free,
        format!("THIS PANEL {:.0} US A FRAME", cost),
        LEGEND.to_owned(),
    ]
}

/// Per-frame Vulkan counter deltas over one `Panel` sampling window.
#[derive(Clone, Copy, Debug, Default)]
struct VkPanelDeltas {
    rec_ms: f64,
    sub_ms: f64,
    pres_ms: f64,
    wait_ms: f64,
    prep_ms: f64,
    preimp_ms: f64,
    wsync_ms: f64,
    draws: f64,
    mesh_draws: f64,
    dispatches: f64,
    skip_pso: f64,
    out_fps: f64,
    d_gen: u64,
    d_ofa: u64,
    d_bypass: u64,
}

impl VkPanelDeltas {
    fn between(
        before: &crate::vulkan_bridge::VkHudTelemetrySnapshot,
        now: &crate::vulkan_bridge::VkHudTelemetrySnapshot,
        frames: f64,
        secs: f64,
    ) -> Self {
        let frames = frames.max(1.0);
        let secs = secs.max(1e-6);
        let ms_per = |a: u64, b: u64| a.saturating_sub(b) as f64 / 1e3 / frames;
        let per = |a: u64, b: u64| a.saturating_sub(b) as f64 / frames;
        let d_gen = now.mvfg.generated_frames.saturating_sub(before.mvfg.generated_frames);
        let d_ofa = now.mvfg.ofa_frames.saturating_sub(before.mvfg.ofa_frames);
        let d_bypass = now.mvfg.bypass_frames.saturating_sub(before.mvfg.bypass_frames);
        Self {
            rec_ms: ms_per(now.rec_us, before.rec_us),
            sub_ms: ms_per(now.submit_us, before.submit_us),
            pres_ms: ms_per(now.present_us, before.present_us),
            wait_ms: ms_per(now.wait_us, before.wait_us),
            prep_ms: ms_per(now.submit_prep_us, before.submit_prep_us),
            preimp_ms: ms_per(now.preimport_us, before.preimport_us),
            wsync_ms: ms_per(now.watch_sync_us, before.watch_sync_us),
            draws: per(now.draws, before.draws),
            mesh_draws: per(now.mesh_draws, before.mesh_draws),
            dispatches: per(now.dispatches, before.dispatches),
            skip_pso: per(now.skip_draw_pso, before.skip_draw_pso),
            out_fps: (frames + d_gen as f64) / secs,
            d_gen,
            d_ofa,
            d_bypass,
        }
    }
}

/// Keeps a Vulkan panel row strictly within `COLUMNS` (40) characters and valid font glyphs.
fn clamp_panel_line(line: String) -> String {
    line.chars().take(COLUMNS as usize).collect()
}

/// The 14-line Vulkan native stats panel text (every line `<= 40` chars, valid `font::glyph` chars).
#[allow(clippy::too_many_arguments)]
fn text_vk(
    d: &VkPanelDeltas,
    snap: &crate::vulkan_bridge::VkHudTelemetrySnapshot,
    ms: f64,
    worst: f64,
    cost: f64,
    hud_us: u32,
    pc: Pc,
    private_ram: u64,
    output: (u32, u32),
) -> Vec<String> {
    let gb = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    let ms_c = |v: f64| if v.is_finite() { v.clamp(0.0, 999.9) } else { 0.0 };
    let fps = ms_c(1e3 / ms.max(0.001));
    let frame_ms = ms_c(ms);
    let worst_ms = if worst.is_finite() { worst.clamp(0.0, 9999.0) } else { 0.0 };
    let console = match crate::console::current() {
        crate::console::Console::SeriesS => "SERIES S",
        crate::console::Console::SeriesX => "SERIES X",
    };
    let line2 = if output.0 > 0 && output.1 > 0 {
        format!("VULKAN NATIVE  {console}  {}X{}", output.0, output.1)
    } else {
        format!("VULKAN NATIVE  {console}")
    };
    let mvfg_line = match snap.mvfg.mode {
        crate::vk_mvfg::MvfgMode::Off => "MVFG OFF".to_owned(),
        mode => {
            let mult = mode.multiplier();
            let cuts = snap.mvfg.scene_cuts.min(99_999);
            if snap.mvfg.gate_active || (d.d_gen == 0 && d.d_bypass > 0) {
                let s = format!("MVFG {mult}X BYPASS  OUT {fps:.1} FPS  CUTS {cuts}");
                if s.len() <= COLUMNS as usize {
                    s
                } else {
                    format!("MVFG {mult}X BYPASS  CUTS {cuts}")
                }
            } else {
                let backend = if d.d_ofa > 0 || (d.d_gen == 0 && snap.mvfg.ofa_frames > 0) {
                    "OFA"
                } else {
                    "CMP"
                };
                let out = ms_c(if d.out_fps > 0.0 { d.out_fps } else { fps * f64::from(mult) });
                let s = format!("MVFG {mult}X {backend}  OUT {out:.1} FPS  CUTS {cuts}");
                if s.len() <= COLUMNS as usize {
                    s
                } else {
                    format!("MVFG {mult}X {backend}  OUT {out:.1}  CUTS {cuts}")
                }
            }
        }
    };
    let sharp = if snap.sharpen > 0.001 {
        format!("{:.2}", snap.sharpen.clamp(0.0, 1.0))
    } else {
        "OFF".to_owned()
    };
    let ll2 = if snap.ll2 { "ON" } else { "OFF" };
    let pm = snap.present_mode.to_ascii_uppercase();
    let line4 = {
        let s = format!("SHARPEN {sharp}  LL2 {ll2}  PM {pm}");
        if s.len() <= COLUMNS as usize {
            s
        } else {
            format!("SHARPEN {sharp} LL2 {ll2} PM {pm}")
        }
    };
    let line5 = if snap.rt_active {
        let mode = snap.rt_mode.to_ascii_uppercase();
        let blas = snap.rt_blas.min(99_999);
        let tlas = snap.rt_tlas.min(9_999);
        let s = format!("RT {mode}  BLAS {blas}  TLAS {tlas}");
        if s.len() <= COLUMNS as usize {
            s
        } else {
            format!("RT {mode} BLAS {blas} TLAS {tlas}")
        }
    } else {
        "RT OFF".to_owned()
    };
    let line6 = {
        let (r, s, p, w) = (ms_c(d.rec_ms), ms_c(d.sub_ms), ms_c(d.pres_ms), ms_c(d.wait_ms));
        let wide = format!("REC {r:.1}  SUB {s:.1}  PRES {p:.1}  WAIT {w:.1}");
        if wide.len() <= COLUMNS as usize {
            wide
        } else {
            format!("REC {r:.1} SUB {s:.1} PRES {p:.1} WAIT {w:.1}")
        }
    };
    let line7 = {
        let (pr, pi, ws) = (ms_c(d.prep_ms), ms_c(d.preimp_ms), ms_c(d.wsync_ms));
        let wide = format!("PREP {pr:.1}  PREIMP {pi:.1}  WSYNC {ws:.1} MS");
        if wide.len() <= COLUMNS as usize {
            wide
        } else {
            format!("PREP {pr:.1} PREIMP {pi:.1} WSYNC {ws:.1} MS")
        }
    };
    let line8 = format!(
        "DRAWS {:.0}  MESH {:.0}  DISP {:.0}",
        d.draws.clamp(0.0, 99_999.0),
        d.mesh_draws.clamp(0.0, 99_999.0),
        d.dispatches.clamp(0.0, 99_999.0),
    );
    let line9 = format!(
        "RAM {:.1} GB  FREE {:.1}/{:.0} GB",
        gb(private_ram).clamp(0.0, 999.9),
        gb(pc.free).clamp(0.0, 999.9),
        gb(pc.total).clamp(0.0, 9999.0),
    );
    let vram_used = gb(snap.vram_used_bytes).clamp(0.0, 999.9);
    let vram_budget = gb(snap.vram_budget_bytes).clamp(0.0, 999.9);
    let tex_gb = (snap.tex_mb as f64 / 1024.0).clamp(0.0, 999.9);
    let slab_gb = (snap.vram_slab_mb as f64 / 1024.0).clamp(0.0, 999.9);
    let line10 = {
        let wide = format!("VRAM {vram_used:.1}/{vram_budget:.1} GB  TEX {tex_gb:.1}  SLAB {slab_gb:.1}");
        if wide.len() <= COLUMNS as usize {
            wide
        } else {
            format!("VRAM {vram_used:.1}/{vram_budget:.1}G TEX {tex_gb:.1} SLAB {slab_gb:.1}")
        }
    };
    let line11 = format!("CPU GAME {:.0}%  PC {:.0}%", pc.cpu_game.clamp(0.0, 100.0), pc.cpu_pc.clamp(0.0, 100.0));
    let line12 = {
        let pso = snap.pso_cached.min(99_999);
        let pend = snap.pso_slow_pending.min(9_999);
        let skip = d.skip_pso.clamp(0.0, 9_999.0);
        let hud = hud_us.min(9_999);
        let wide = format!("PSO {pso}  PEND {pend}  SKIP {skip:.0}  HUD {hud} US");
        if wide.len() <= COLUMNS as usize {
            wide
        } else {
            format!("PSO {pso} PEND {pend} SKIP {skip:.0} HUD {hud} US")
        }
    };
    let line13 = if snap.mvfg.mode != crate::vk_mvfg::MvfgMode::Off && snap.mvfg.pace_p50_ms > 0.0 {
        format!(
            "MVFG PACE P50 {:.1}  P95 {:.1} MS",
            ms_c(snap.mvfg.pace_p50_ms),
            ms_c(snap.mvfg.pace_p95_ms),
        )
    } else {
        format!(
            "COMMIT LEFT {:.1} GB  PANEL {:.0} US",
            gb(pc.commit_left).clamp(0.0, 999.9),
            cost.clamp(0.0, 9_999.0),
        )
    };
    vec![
        clamp_panel_line(format!("FPS {fps:.1}  FRAME {frame_ms:.1} MS  WORST {worst_ms:.0}")),
        clamp_panel_line(line2),
        clamp_panel_line(mvfg_line),
        clamp_panel_line(line4),
        clamp_panel_line(line5),
        clamp_panel_line(line6),
        clamp_panel_line(line7),
        clamp_panel_line(line8),
        clamp_panel_line(line9),
        clamp_panel_line(line10),
        clamp_panel_line(line11),
        clamp_panel_line(line12),
        clamp_panel_line(line13),
        LEGEND.to_owned(),
    ]
}

/// The buffers of a box that size and format.
pub(super) struct Buffers {
    shape: Shape,
    format: DXGI_FORMAT,
    scale: u32,
    pitch: u32,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    card: ID3D12Resource,
    /// The upload written last.
    turn: usize,
    /// It is not in the card's buffer yet.
    fresh: bool,
}

// SAFETY: free-threaded resources, and memory only written under the presenter's lock.
unsafe impl Send for Buffers {}

impl Buffers {
    /// The swap chain format and pixels to a dot these were made for.
    pub(super) fn made_for(&self) -> (DXGI_FORMAT, u32) {
        (self.format, self.scale)
    }

    pub(super) fn new(host: &Host, shape: Shape, format: DXGI_FORMAT, scale: u32) -> Option<Buffers> {
        let (width, height) = size(shape, scale);
        let pitch = (width * colours(format)?[0].len() as u32).next_multiple_of(256);
        let bytes = u64::from(pitch) * u64::from(height);
        let uploads = (0..UPLOADS).map(|_| host.upload_buffer(bytes)).collect::<Option<Vec<_>>>()?;
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut card: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        unsafe {
            host.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut card)
                .ok()?;
        }
        Some(Buffers { shape, format, scale, pitch, uploads, card: card?, turn: 0, fresh: false })
    }

    pub(super) fn write(&mut self, lines: &[String], graphs: &[Vec<f32>]) {
        let Some(colours) = colours(self.format) else { return };
        let picture = painted(lines, graphs, self.shape, self.scale, colours, self.pitch as usize);
        self.turn = (self.turn + 1) % UPLOADS;
        // SAFETY: a mapped upload buffer of the picture's size, which the card read a second or more ago.
        unsafe { std::ptr::copy_nonoverlapping(picture.as_ptr(), self.uploads[self.turn].1, picture.len()) };
        self.fresh = true;
    }

    /// Records the copy of the box onto `back` (of `width` x `height`, in the
    /// state to be copied into), its upper left corner at `at`.
    fn copy(&mut self, list: &ID3D12GraphicsCommandList, back: &ID3D12Resource, at: (u32, u32), (width, height): (u32, u32)) {
        self.copy_high(list, back, at, (width, height), u32::MAX);
    }

    /// [`Buffers::copy`] of the top `high` pixels of the box at most: a box
    /// made for more lines than it holds now is copied down to its last line
    /// and rim ([`lines_high`]), the rest of the picture left alone.
    pub(super) fn copy_high(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        at: (u32, u32),
        (width, height): (u32, u32),
        high: u32,
    ) {
        let (w, full) = size(self.shape, self.scale);
        let h = full.min(high);
        if at.0 >= width || at.1 >= height || h == 0 {
            return;
        }
        // SAFETY: an open list and live resources; the box lies within both.
        unsafe {
            if std::mem::take(&mut self.fresh) {
                list.CopyResource(&self.card, &self.uploads[self.turn].0);
                crate::barstat::rb(list, &[transition(&self.card, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            }
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&self.card),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: self.format,
                            Width: w,
                            Height: h,
                            Depth: 1,
                            RowPitch: self.pitch,
                        },
                    },
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(back),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let part = D3D12_BOX { left: 0, top: 0, front: 0, right: w.min(width - at.0), bottom: h.min(height - at.1), back: 1 };
            list.CopyTextureRegion(&to, at.0, at.1, 0, &from, Some(&part));
        }
    }
}

/// The panel of a presenter.
pub(crate) struct Panel {
    since: Instant,
    frames: u32,
    last: Instant,
    worst: f64,
    /// What this took since the last text.
    cost: Duration,
    before: Counters,
    vk_before: Option<crate::vulkan_bridge::VkHudTelemetrySnapshot>,
    lines: Vec<String>,
    changed: bool,
    buffers: Option<Buffers>,
    failed: bool,
    /// The picture's size, as the last draw had it.
    output: (u32, u32),
    /// The graphs' samples, 0 to 1 of their scales ([`GRAPHS`]).
    history: Vec<Vec<f32>>,
    /// [`cpu_times`] at the last text, and when.
    cpu: Option<((u64, u64, u64), Instant)>,
}

impl Panel {
    pub(crate) fn new() -> Panel {
        let now = Instant::now();
        Panel {
            since: now,
            frames: 0,
            last: now,
            worst: 0.0,
            cost: Duration::ZERO,
            before: Counters::default(),
            vk_before: None,
            lines: Vec::new(),
            changed: false,
            buffers: None,
            failed: false,
            output: (0, 0),
            history: vec![Vec::new(); GRAPHS as usize],
            cpu: None,
        }
    }

    /// Updates the swapchain output size used by the Vulkan panel header row.
    #[cfg(feature = "vulkan")]
    pub(crate) fn set_output(&mut self, width: u32, height: u32) {
        self.output = (width, height);
    }

    /// The PC's numbers now, and a sample for each graph using explicit VRAM `(used, budget)`.
    fn sample_with_vram(&mut self, fps: f64, used: u64, budget: u64) -> Pc {
        let now = (cpu_times(), Instant::now());
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get()) as f64;
        let (cpu_game, cpu_pc) = match self.cpu.replace(now) {
            Some((before, at)) => cpu_percent(before, now.0, (now.1 - at).as_secs_f64(), cores),
            None => (0.0, 0.0),
        };
        let (free, total, commit_left) = pc_memory();
        let (_, private) = process_memory();
        let ratio = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f32 / b as f32 };
        let samples = [(fps / 60.0) as f32, (cpu_game / 100.0) as f32, ratio(private, total), ratio(used, budget)];
        for (graph, sample) in self.history.iter_mut().zip(samples) {
            if graph.len() == HISTORY {
                graph.remove(0);
            }
            graph.push(sample);
        }
        Pc { cpu_game, cpu_pc, free, total, commit_left }
    }

    /// The PC's numbers now, and a sample for each graph.
    fn sample(&mut self, fps: f64, host: &Host) -> Pc {
        let [budget, used, ..] = host.video_memory().unwrap_or_default();
        self.sample_with_vram(fps, used, budget)
    }

    /// A frame was presented; `line`: the counters go back to 0 right behind
    /// this call. (Not shown it asks for the key's state and no more.)
    pub(crate) fn frame(&mut self, line: bool) {
        if let Some(kind) = flush_pressed() {
            crate::resource::ask_flush(kind);
        }
        if pressed() {
            shown().fetch_xor(true, Ordering::Relaxed);
        }
        if !shown().load(Ordering::Relaxed) {
            self.frames = 0;
            self.vk_before = None;
            return;
        }
        let now = Instant::now();
        if self.frames == 0 && now - self.last > 2 * EVERY {
            // (Shown from here on.)
            (self.since, self.last, self.worst, self.before) = (now, now, 0.0, Counters::now());
            self.vk_before = crate::vulkan_bridge::bypass_d3d12()
                .then(crate::vulkan_bridge::hud_telemetry_snapshot)
                .flatten();
            self.frames = 0;
        }
        if self.frames == 0
            && self.vk_before.is_none()
            && crate::vulkan_bridge::bypass_d3d12()
        {
            self.vk_before = crate::vulkan_bridge::hud_telemetry_snapshot();
        }
        self.frames += 1;
        self.worst = self.worst.max((now - self.last).as_secs_f64() * 1e3);
        self.last = now;
        let elapsed = now - self.since;
        if elapsed < EVERY && !(line && elapsed * 2 >= EVERY) {
            return;
        }
        let frames = f64::from(self.frames);
        let cost = self.cost.as_secs_f64() * 1e6 / frames;
        let ms = elapsed.as_secs_f64() * 1e3 / frames;
        let fps = 1e3 / ms.max(0.001);
        if crate::vulkan_bridge::bypass_d3d12() {
            let Some(snap) = crate::vulkan_bridge::hud_telemetry_snapshot() else { return };
            let before = self.vk_before.unwrap_or(snap);
            let deltas = VkPanelDeltas::between(&before, &snap, frames, elapsed.as_secs_f64());
            self.vk_before = Some(snap);
            let pc = self.sample_with_vram(fps, snap.vram_used_bytes, snap.vram_budget_bytes);
            let (_, private) = process_memory();
            let hud_us = super::menu::vk_hud_last_record_us();
            self.lines = text_vk(&deltas, &snap, ms, self.worst, cost, hud_us, pc, private, self.output);
            self.changed = true;
            (self.since, self.frames, self.worst) = (now, 0, 0.0);
            self.cost = now.elapsed();
            return;
        }
        let Some(host) = super::host() else { return };
        let counters = Counters::now();
        let c = counters.since(self.before, frames);
        self.before = counters;
        let pc = self.sample(fps, host);
        self.lines = text(&c, ms, self.worst, cost, pc, self.output, host);
        self.changed = true;
        (self.since, self.frames, self.worst) = (now, 0, 0.0);
        self.cost = now.elapsed();
    }

    /// Queries placement and dirty state for Vulkan CPU HUD painting (does not clear dirty yet).
    #[cfg(feature = "vulkan")]
    pub(crate) fn vk_state(
        &mut self,
        (width, height): (u32, u32),
        bpp: usize,
    ) -> Option<HudPaint> {
        self.output = (width, height);
        if !shown().load(Ordering::Relaxed) || self.lines.is_empty() || width == 0 || height == 0 {
            return None;
        }
        let sc = scale(height);
        let (w, h) = size(PANEL, sc);
        Some(HudPaint {
            x: 0,
            y: 0,
            w,
            h,
            bpp,
            dirty: self.changed,
            tag: 0,
        })
    }

    /// Paints the panel into `out` (tight row pitch `w * bpp`) and clears its dirty flag.
    #[cfg(feature = "vulkan")]
    pub(crate) fn vk_paint(
        &mut self,
        height: u32,
        colours: [&[u8]; 2],
        out: &mut Vec<u8>,
    ) {
        let began = Instant::now();
        let sc = scale(height);
        let (w, h) = size(PANEL, sc);
        let pitch = w as usize * colours[0].len();
        painted_into(&self.lines, &self.history, PANEL, sc, colours, pitch, h, out);
        self.changed = false;
        self.cost += began.elapsed();
    }

    /// Records the copy of the box onto `back`, a buffer of the swap chain of
    /// that size and format in the state to be copied into.
    pub(super) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
    ) {
        if !shown().load(Ordering::Relaxed) || self.lines.is_empty() || self.failed {
            return;
        }
        let began = Instant::now();
        self.output = (width, height);
        // Not the title's: the frame recorder leaves it out.
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        let scale = scale(height);
        if self.buffers.as_ref().is_none_or(|b| (b.format, b.scale) != (format, scale)) {
            // (What the card may still read stays: a picture's size changes once or twice in a run.)
            std::mem::forget(self.buffers.take());
            self.buffers = Buffers::new(host, PANEL, format, scale);
            self.failed = self.buffers.is_none();
            self.changed = true;
        }
        let Some(buffers) = &mut self.buffers else { return };
        if std::mem::take(&mut self.changed) {
            buffers.write(&self.lines, &self.history);
        }
        buffers.copy(&list.list, back, (0, 0), (width, height));
        self.cost += began.elapsed();
    }
}

/// How long the start's notice stays.
const NOTICE_FOR: Duration = Duration::from_secs(30);
/// The longest notice line, in characters.
const NOTICE_COLUMNS: u32 = 52;

/// What this card does for frame generation, said at the top of the picture
/// for the first [`NOTICE_FOR`] of a run (`crate::streamline::notice`), and
/// what HDR output was chosen and why (`crate::hdr::notice`); in every
/// build, nothing without a notice.
pub(crate) struct Notice {
    lines: Vec<String>,
    shape: Shape,
    since: Option<Instant>,
    buffers: Option<Buffers>,
    written: bool,
    done: bool,
}

impl Notice {
    pub(crate) fn new() -> Notice {
        // The first start of a new victory.exe says first that it restarts by itself (menu.rs).
        let warmup = super::menu::warmup_seconds().map(super::menu::warmup_notice).unwrap_or_default();
        // What the start itself has to say comes before both, with an empty line after it.
        let mut start = crate::start_notice::lines();
        if !start.is_empty() {
            start.push(String::new());
        }
        // HDR last: made in `presenter` after the swap chain answered, so it says what the chain is.
        // On Vulkan Native (`VICTORY_VK_BYPASS_D3D12=1`), omit D3D12 Streamline/DLSS/FSR notices.
        let sl_notice = if crate::vulkan_bridge::bypass_d3d12() {
            Vec::new()
        } else {
            crate::streamline::notice()
        };
        let lines: Vec<String> = start
            .into_iter()
            .chain(warmup)
            .chain(sl_notice)
            .chain(crate::hdr::notice())
            .map(|l| l.to_ascii_uppercase())
            .collect();
        let columns = lines.iter().map(|l| l.len() as u32).max().unwrap_or(0).min(NOTICE_COLUMNS);
        let shape = Shape { columns, lines: lines.len() as u32, graphs: 0 };
        Notice { done: lines.is_empty(), lines, shape, since: None, buffers: None, written: false }
    }

    /// Records the copy of the notice onto `back` (as [`Panel::draw`]), at
    /// the top in the middle, while it is due.
    pub(super) fn draw(&mut self, host: &Host, list: &HostList, back: &ID3D12Resource, (width, height): (u32, u32), format: DXGI_FORMAT) {
        if self.done {
            return;
        }
        let since = *self.since.get_or_insert_with(Instant::now);
        if since.elapsed() > NOTICE_FOR {
            // (Its buffers stay: the card may still read them.)
            std::mem::forget(self.buffers.take());
            self.done = true;
            return;
        }
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        let scale = scale(height);
        if self.buffers.as_ref().is_none_or(|b| (b.format, b.scale) != (format, scale)) {
            std::mem::forget(self.buffers.take());
            self.buffers = Buffers::new(host, self.shape, format, scale);
            self.written = false;
            if self.buffers.is_none() {
                self.done = true;
                return;
            }
        }
        let Some(buffers) = &mut self.buffers else { return };
        if !std::mem::replace(&mut self.written, true) {
            buffers.write(&self.lines, &[]);
        }
        let (w, _) = size(self.shape, scale);
        let at = (width.saturating_sub(w) / 2, 24 * scale);
        buffers.copy(&list.list, back, at, (width, height));
    }

    /// Queries placement and dirty state for Vulkan CPU HUD painting.
    #[cfg(feature = "vulkan")]
    pub(crate) fn vk_state(
        &mut self,
        (width, height): (u32, u32),
        bpp: usize,
    ) -> Option<HudPaint> {
        if self.done || width == 0 || height == 0 {
            return None;
        }
        let since = *self.since.get_or_insert_with(Instant::now);
        if since.elapsed() > NOTICE_FOR {
            self.done = true;
            return None;
        }
        let sc = scale(height);
        let (w, h) = size(self.shape, sc);
        if w == 0 || h == 0 {
            self.done = true;
            return None;
        }
        Some(HudPaint {
            x: width.saturating_sub(w) / 2,
            y: 24 * sc,
            w,
            h,
            bpp,
            dirty: !self.written,
            tag: 0,
        })
    }

    /// Paints the startup notice into `out` (tight row pitch `w * bpp`).
    #[cfg(feature = "vulkan")]
    pub(crate) fn vk_paint(
        &mut self,
        height: u32,
        colours: [&[u8]; 2],
        out: &mut Vec<u8>,
    ) {
        let sc = scale(height);
        let (w, h) = size(self.shape, sc);
        let pitch = w as usize * colours[0].len();
        painted_into(&self.lines, &[], self.shape, sc, colours, pitch, h, out);
        self.written = true;
    }
}

/// Whether the performance explainer is shown (`VICTORY_ADVISOR=1`; the settings menu's
/// "WHAT LIMITS FPS" changes it).
pub(super) fn advisor_shown() -> &'static AtomicBool {
    static SHOWN: OnceLock<AtomicBool> = OnceLock::new();
    SHOWN.get_or_init(|| AtomicBool::new(crate::switch::on("VICTORY_ADVISOR")))
}

/// The explainer's box: what holds the frame rate back now, and what helps.
const ADVISOR: Shape = Shape { columns: 68, lines: 9, graphs: 0 };
/// The lines [`advice`] may fill; the last two are the first start's ([`FIRST_START`]).
const ADVICE_LINES: usize = 7;

/// F2 was pressed since the last call, with one of our windows in front: the explainer is
/// shown or hidden (latched every 10 ms by `menu::watch_keys`).
fn f2_pressed() -> bool {
    super::menu::watch_keys();
    super::menu::take_f2_pressed()
}

/// How long the explainer is shown on the first start of a build, whether it is asked for.
const FIRST_START_FOR: Duration = Duration::from_secs(60);
/// What it says then, below the advice.
const FIRST_START: [&str; 2] = [
    "SHOWN FOR 1 MINUTE ON THE FIRST START OF A NEW BUILD, TO SAY WHAT",
    "THE GAME IS DOING. KEEP IT ON: F2, OR F1 > WHAT LIMITS FPS (F2)",
];

/// Whether this is the first start of this build here: its mark
/// (`%LOCALAPPDATA%\victory\advisor-shown\<build>`) is written now, so the next start is not.
/// `VICTORY_ADVISOR_FIRST=0`: never shown by itself.
fn first_start_of_build() -> bool {
    if std::env::var_os("VICTORY_ADVISOR_FIRST").is_some_and(|v| v == "0") {
        return false;
    }
    let Some(home) = std::env::var_os("LOCALAPPDATA") else { return false };
    let build: String = env!("VICTORY_BUILD").chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' }).collect();
    let mark = std::path::Path::new(&home).join("victory").join("advisor-shown").join(build);
    if mark.exists() {
        return false;
    }
    let _ = std::fs::create_dir_all(mark.parent().unwrap_or(&mark));
    // (Unwritten, it is shown again at the next start: no harm.)
    let _ = std::fs::write(&mark, "the performance explainer was shown on this build's first start\r\n");
    true
}

/// What a half second of play said, for [`advice`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sample {
    fps: f64,
    /// A frame's time, the card's busy part of it and the submitting thread's wait for the card.
    ms: f64,
    gpu_ms: f64,
    wait_ms: f64,
    /// Pipelines being made, and draws a frame skipped for want of one.
    making: u64,
    dropped: f64,
    /// Video memory in use and the budget, in GB.
    vram: f64,
    budget: f64,
    /// The frame rate cap (0: none), ray tracing, the upscaler's mode, frame generation's factor.
    cap: f64,
    rays: bool,
    dlss: Option<&'static str>,
    framegen: u32,
    /// Native Vulkan bypass backend active (recommends MVFG / Sharpen / Render Scale, not DLSS).
    vk_native: bool,
}

/// The explainer's lines for `s`: a headline, then each cause with what helps.
fn advice(s: &Sample) -> Vec<String> {
    let mut out = vec![format!("{:.0} FPS  ({:.1} MS PER FRAME)", s.fps, s.ms)];
    let mut add = |what: String, help: &str| {
        if out.len() + 2 <= ADVICE_LINES {
            out.push(what);
            out.push(format!("  TRY: {help}"));
        }
    };
    let capped = s.cap > 0.0 && s.fps >= s.cap * 0.95;
    let gpu = s.gpu_ms >= s.ms * 0.85 || s.wait_ms >= s.ms * 0.25;
    let gpu_help = if s.vk_native {
        if s.rays {
            "TURN OFF RAY TRACING IN F1, OR LOWER RENDER SCALE"
        } else if s.framegen < 2 {
            "TURN ON VULKAN FRAMEGEN (MVFG) OR LOWER RENDER SCALE IN F1"
        } else {
            "LOWER RENDER SCALE OR ADJUST VULKAN SHARPEN IN F1"
        }
    } else if s.rays {
        "TURN OFF RAY TRACING IN F1, OR PICK A LOWER DLSS MODE"
    } else if matches!(s.dlss, Some("quality" | "dlaa") | None) {
        "SET DLSS TO BALANCED OR PERFORMANCE IN F1"
    } else if s.framegen < 2 {
        "TURN ON FRAME GENERATION IN F1"
    } else {
        "PICK A LOWER DLSS MODE OR A SMALLER RESOLUTION"
    };
    let gpu_line = |lead: &str| format!("{lead}: YOUR GPU IS FULLY BUSY ({:.0} OF EVERY {:.0} MS)", s.gpu_ms, s.ms);
    if s.making > 0 {
        // The processor is making them: what it says of the CPU then is the compiling.
        let shader_help = if s.vk_native {
            "WAIT, VULKAN PIPELINES ARE CACHED AUTOMATICALLY FOR NEXT RUN"
        } else {
            "WAIT, IT CLEARS BY ITSELF. RUN THE PRELOAD BEFORE PLAYING"
        };
        add(
            format!("LIMIT: {} SHADERS STILL COMPILING (STUTTER, MISSING OBJECTS)", s.making),
            shader_help,
        );
        if gpu {
            add(gpu_line("ALSO"), gpu_help);
        }
    } else if capped {
        add(format!("LIMIT: THE FRAME RATE CAP ({:.0} FPS)", s.cap), "RAISE FRAME RATE CAP IN F1");
    } else if gpu {
        add(gpu_line("LIMIT"), gpu_help);
    } else {
        let help = if s.vk_native {
            if s.framegen < 2 {
                "TURN ON VULKAN FRAMEGEN IN F1. LOWER SCALE WILL NOT HELP"
            } else {
                "CLOSE BACKGROUND APPS. LOWER RENDER SCALE WILL NOT HELP"
            }
        } else if s.framegen < 2 {
            "TURN ON FRAME GENERATION IN F1. LOWER GRAPHICS WILL NOT HELP"
        } else {
            "CLOSE BACKGROUND APPS. LOWER GRAPHICS WILL NOT HELP"
        };
        let idle = (s.ms - s.gpu_ms).max(0.0);
        add(format!("LIMIT: YOUR CPU (THE GPU WAITS {idle:.0} OF EVERY {:.0} MS)", s.ms), help);
    }
    if s.budget > 0.0 && s.vram >= s.budget * 0.97 {
        let vram_help = if s.vk_native {
            "LOWER RENDER SCALE IN F1, OR CLOSE APPS THAT USE THE GPU"
        } else {
            "A LOWER DLSS MODE, OR CLOSE APPS THAT USE THE GPU"
        };
        add(
            format!("ALSO: VIDEO MEMORY IS FULL ({:.1} OF {:.1} GB)", s.vram, s.budget),
            vram_help,
        );
    }
    if s.making == 0 && s.dropped >= 1.0 {
        add(
            format!("NOTE: {:.0} DRAWS SKIPPED, THEIR SHADERS CANNOT BE CONVERTED YET", s.dropped),
            "NOTHING ON YOUR SIDE. A LATER BUILD FIXES THESE",
        );
    }
    out
}

/// The explainer at the top in the middle (`VICTORY_ADVISOR=1`, or F1): what limits the frame
/// rate now (shaders being made, video memory, the card, the processor or the cap) and what
/// helps, made again twice a second from the stats panel's counters.
pub(crate) struct Advisor {
    since: Instant,
    frames: u32,
    before: Counters,
    vk_before: Option<crate::vulkan_bridge::VkHudTelemetrySnapshot>,
    lines: Vec<String>,
    changed: bool,
    buffers: Option<Buffers>,
    failed: bool,
    /// The first start of this build ([`first_start_of_build`]): shown for [`FIRST_START_FOR`]
    /// from when it is first drawn, whether it is asked for.
    first: bool,
    first_since: Option<Instant>,
}

impl Advisor {
    /// Whether it is shown now: asked for, or the first start's minute.
    fn on(&self) -> bool {
        advisor_shown().load(Ordering::Relaxed) || self.first
    }

    pub(crate) fn new() -> Advisor {
        Advisor {
            since: Instant::now(),
            frames: 0,
            before: Counters::default(),
            vk_before: None,
            lines: Vec::new(),
            changed: false,
            buffers: None,
            failed: false,
            first: first_start_of_build(),
            first_since: None,
        }
    }

    /// A frame was presented.
    pub(crate) fn frame(&mut self) {
        if f2_pressed() {
            // On during the first start's minute: kept on. Off: off, that minute too.
            let on = !self.on();
            advisor_shown().store(on, Ordering::Relaxed);
            self.first = false;
            self.changed = true;
        }
        if self.first_since.is_some_and(|at| at.elapsed() >= FIRST_START_FOR) {
            self.first = false;
            self.changed = true;
        }
        if !self.on() {
            self.frames = 0;
            self.vk_before = None;
            return;
        }
        let now = Instant::now();
        if self.frames == 0 {
            (self.since, self.before) = (now, Counters::now());
            self.vk_before = crate::vulkan_bridge::bypass_d3d12()
                .then(crate::vulkan_bridge::hud_telemetry_snapshot)
                .flatten();
        }
        self.frames += 1;
        let elapsed = now - self.since;
        if elapsed < EVERY || self.frames < 2 {
            return;
        }
        let frames = f64::from(self.frames - 1);
        let ms = elapsed.as_secs_f64() * 1e3 / frames;
        let gb = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        let cap = std::env::var("VICTORY_MENU_FPS").ok().and_then(|v| v.parse::<f64>().ok()).filter(|&c| c < 1000.0);
        if crate::vulkan_bridge::bypass_d3d12() {
            let Some(snap) = crate::vulkan_bridge::hud_telemetry_snapshot() else { return };
            let before = self.vk_before.unwrap_or(snap);
            let deltas = VkPanelDeltas::between(&before, &snap, frames, elapsed.as_secs_f64());
            self.vk_before = Some(snap);
            let wait_ms = deltas.wait_ms.min(ms);
            let gpu_ms = if wait_ms >= ms * 0.25 { ms } else { wait_ms };
            let sample = Sample {
                fps: 1e3 / ms.max(0.001),
                ms,
                gpu_ms,
                wait_ms,
                making: snap.pso_slow_pending,
                dropped: deltas.skip_pso,
                vram: gb(snap.vram_used_bytes),
                budget: gb(snap.vram_budget_bytes),
                cap: cap.unwrap_or(0.0),
                rays: snap.rt_active,
                dlss: None,
                framegen: snap.mvfg.mode.multiplier(),
                vk_native: true,
            };
            self.lines = advice(&sample);
            self.changed = true;
            (self.since, self.frames) = (now, 1);
            return;
        }
        let Some(host) = super::host() else { return };
        let counters = Counters::now();
        let c = counters.since(self.before, frames);
        self.before = counters;
        let [budget, used, _, _] = host.video_memory().unwrap_or_default();
        let dlss = crate::streamline::upscaled_lately().map(|(mode, ..)| mode);
        let dlss = dlss.and_then(|m| {
            ["quality", "balanced", "performance", "ultraperformance", "dlaa"].into_iter().find(|k| m.eq_ignore_ascii_case(k))
        });
        let sample = Sample {
            fps: 1e3 / ms.max(0.001),
            ms,
            gpu_ms: ms - (c[1] / 1e3).min(ms),
            wait_ms: c[3] / 1e3,
            making: crate::pipeline::making(),
            dropped: c[8],
            vram: gb(used),
            budget: gb(budget),
            cap: cap.unwrap_or(0.0),
            rays: std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"),
            dlss,
            framegen: crate::streamline::shown_per_frame(),
            vk_native: false,
        };
        self.lines = advice(&sample);
        self.changed = true;
        (self.since, self.frames) = (now, 1);
    }

    /// Queries placement and dirty state for Vulkan CPU HUD painting.
    #[cfg(feature = "vulkan")]
    pub(crate) fn vk_state(
        &mut self,
        (width, height): (u32, u32),
        bpp: usize,
        notice: bool,
    ) -> Option<HudPaint> {
        if notice || !self.on() || self.lines.is_empty() || width == 0 || height == 0 {
            return None;
        }
        if self.first && self.first_since.is_none() {
            self.first_since = Some(Instant::now());
        }
        let sc = scale(height);
        let (w, h) = size(ADVISOR, sc);
        Some(HudPaint {
            x: width.saturating_sub(w) / 2,
            y: 0,
            w,
            h,
            bpp,
            dirty: self.changed,
            tag: u64::from(self.first && !advisor_shown().load(Ordering::Relaxed)),
        })
    }

    /// Paints the advisor into `out` (tight row pitch `w * bpp`) and clears its dirty flag.
    #[cfg(feature = "vulkan")]
    pub(crate) fn vk_paint(
        &mut self,
        height: u32,
        colours: [&[u8]; 2],
        out: &mut Vec<u8>,
    ) {
        let sc = scale(height);
        let (w, h) = size(ADVISOR, sc);
        let pitch = w as usize * colours[0].len();
        let mut lines = self.lines.clone();
        lines.resize(ADVICE_LINES, String::new());
        if self.first && !advisor_shown().load(Ordering::Relaxed) {
            lines.extend(FIRST_START.map(str::to_owned));
        }
        lines.resize(ADVISOR.lines as usize, String::new());
        painted_into(&lines, &[], ADVISOR, sc, colours, pitch, h, out);
        self.changed = false;
    }

    /// Records the copy of the box onto `back` (as [`Panel::draw`]), at the top in the middle;
    /// not while the start's notice has that place.
    pub(super) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
        notice: bool,
    ) {
        if notice || !self.on() || self.lines.is_empty() || self.failed {
            return;
        }
        if self.first && self.first_since.is_none() {
            self.first_since = Some(Instant::now());
        }
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        let scale = scale(height);
        if self.buffers.as_ref().is_none_or(|b| (b.format, b.scale) != (format, scale)) {
            std::mem::forget(self.buffers.take());
            self.buffers = Buffers::new(host, ADVISOR, format, scale);
            self.failed = self.buffers.is_none();
            self.changed = true;
        }
        let Some(buffers) = &mut self.buffers else { return };
        if std::mem::take(&mut self.changed) {
            let mut lines = self.lines.clone();
            lines.resize(ADVICE_LINES, String::new());
            if self.first && !advisor_shown().load(Ordering::Relaxed) {
                lines.extend(FIRST_START.map(str::to_owned));
            }
            lines.resize(ADVISOR.lines as usize, String::new());
            buffers.write(&lines, &[]);
        }
        let (w, _) = size(ADVISOR, scale);
        buffers.copy(&list.list, back, (width.saturating_sub(w) / 2, 0), (width, height));
    }
}

impl Notice {
    /// Whether the start's notice is still due.
    pub(crate) fn showing(&self) -> bool {
        !self.done
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every character the lines use has its own picture, and no two look
    /// alike.
    #[test]
    fn characters_differ() {
        let used: Vec<u8> = (b'0'..=b'9').chain(b'A'..=b'Z').chain(*b"./- %:").collect();
        for (i, a) in used.iter().enumerate() {
            assert_ne!(glyph(*a), glyph(b'#'), "{} has a picture", *a as char);
            assert!(glyph(*a).iter().all(|row| row >> GLYPH.0 == 0));
            for b in &used[i + 1..] {
                assert_ne!(glyph(*a), glyph(*b), "{} {}", *a as char, *b as char);
            }
        }
    }

    /// Every HDR line of the notice fits its box and has its letters.
    #[test]
    fn hdr_notice_fits() {
        for status in crate::hdr::every_status() {
            for line in crate::hdr::notice_of(&status) {
                assert!(line.len() <= NOTICE_COLUMNS as usize, "{line}");
                assert!(line.bytes().all(|c| glyph(c) != glyph(b'#')), "{line}");
            }
        }
    }

    /// The frame generation line fits the box and says what is shown.
    #[test]
    fn generated_frames_are_told() {
        use crate::streamline::FramegenReading::*;
        assert_eq!(generated(27.5, Off), "FRAME GEN OFF");
        assert_eq!(generated(27.5, Dlss(None)), "FRAME GEN ON  WAITING FOR PRESENT");
        assert_eq!(generated(27.5, Dlss(Some(0))), "FRAME GEN ON 0X  SHOWN 0.0 FPS");
        assert_eq!(generated(27.5, Dlss(Some(1))), "FRAME GEN ON 1X  SHOWN 27.5 FPS");
        assert_eq!(generated(27.5, Dlss(Some(2))), "FRAME GEN ON 2X  SHOWN 55.0 FPS");
        assert_eq!(generated(27.5, Fsr), "FSR 3 FRAME GEN ON  TARGET 2X");
        assert!(generated(999.9, Dlss(Some(6))).len() <= COLUMNS as usize);
    }

    /// The upscaling line names DLSS's mode and preset, and fits the box.
    #[test]
    fn the_upscaler_is_told() {
        assert_eq!(upscaler(Some(("quality", Some('K')))), "DLSS QUALITY  PRESET K");
        assert_eq!(upscaler(Some(("ultra performance", None))), "DLSS ULTRA PERFORMANCE");
        assert_eq!(upscaler(None), "DLSS OFF  THE TITLE UPSCALES");
        assert!(upscaler(Some(("ultra performance", Some('M')))).len() <= COLUMNS as usize);
    }

    #[test]
    fn a_box_is_painted() {
        let lines = vec!["I".to_owned(), " i".to_owned()];
        for scale in [1, 2, 4] {
            let (width, height) = size(PANEL, scale);
            let pitch = (width * 4).next_multiple_of(256) as usize;
            let colours = colours(DXGI_FORMAT_R10G10B10A2_UNORM).unwrap();
            let picture = painted(&lines, &[], PANEL, scale, colours, pitch);
            assert_eq!(picture.len(), pitch * height as usize);
            let at = |x: u32, y: u32| &picture[y as usize * pitch + x as usize * 4..][..4];
            // The rim is black, the first letter's top row lit in its middle.
            assert_eq!(at(0, 0), colours[0]);
            assert_eq!(at((RIM + 2) * scale, RIM * scale), colours[1]);
            assert_eq!(at((RIM + 2) * scale + scale - 1, RIM * scale + scale - 1), colours[1]);
            assert_eq!(at(RIM * scale, RIM * scale), colours[0]);
            // Small letters are shown as capitals, a line and a cell on.
            assert_eq!(at((RIM + CELL.0 + 2) * scale, (RIM + CELL.1) * scale), colours[1]);
            // Nothing past a line's end.
            assert_eq!(at((RIM + CELL.0 * 2 + 2) * scale, (RIM + CELL.1) * scale), colours[0]);
        }
    }

    /// A graph's newest sample is its rightmost column, as high as its value;
    /// a column with no sample yet is dark but for the dotted bottom line.
    #[test]
    fn graphs_are_bars_of_their_samples() {
        let lines: Vec<String> = Vec::new();
        let graphs = vec![vec![0.0, 1.0], vec![0.5]];
        let top = RIM + LINES * CELL.1;
        let right = RIM + COLUMNS * CELL.0 - 1;
        let at = |x: u32, y: u32| lit(&lines, &graphs, PANEL, x, y);
        // First graph, newest sample 1.0: lit from its top down.
        assert!(at(right, top));
        assert!(at(right, top + GRAPH - 2));
        // The one before it, 0.0: dark above the bottom line.
        assert!(!at(right - 1, top));
        assert!(!at(right - 1, top + GRAPH - 2));
        // No sample further left: dark.
        assert!(!at(right - 5, top + GRAPH - 2));
        // The bottom line is dotted.
        assert_ne!(at(RIM, top + GRAPH - 1), at(RIM + 1, top + GRAPH - 1));
        // Second graph, 0.5: dark at its top, lit near its bottom.
        let second = top + GRAPH + GRAPH_GAP;
        assert!(!at(right, second));
        assert!(at(right, second + GRAPH - 3));
        // The gap between graphs is dark.
        assert!(!at(right, top + GRAPH));
        // The box holds the graphs.
        let (_, height) = size(PANEL, 1);
        assert_eq!(height, top + GRAPHS * (GRAPH + GRAPH_GAP) + RIM);
    }

    /// CPU use in percent: the game's of all processors, the PC's of its
    /// busy time.
    #[test]
    fn cpu_use_is_told_in_percent() {
        // One second on 4 processors; the game used 2 s of CPU; the PC was
        // idle 1 s of 4.
        let (game, pc) = cpu_percent((0, 0, 0), (20_000_000, 10_000_000, 40_000_000), 1.0, 4.0);
        assert!((game - 50.0).abs() < 1e-6);
        assert!((pc - 75.0).abs() < 1e-6);
        assert_eq!(cpu_percent((5, 5, 5), (5, 5, 5), 1.0, 4.0), (0.0, 0.0));
    }

    /// The PC's lines and the legend fit the box.
    #[test]
    fn the_pc_lines_fit() {
        let pc = Pc { cpu_game: 100.0, cpu_pc: 100.0, free: 127 << 30, total: 128 << 30, commit_left: 199 << 30 };
        for line in pc_lines(pc).iter().map(String::as_str).chain([LEGEND]) {
            assert!(line.len() <= COLUMNS as usize, "{line}");
        }
    }

    #[test]
    fn counters_that_went_back_to_nothing_count_from_there() {
        let (mut a, mut b) = (Counters::default(), Counters::default());
        (a.0[0], b.0[0]) = (10, 30);
        (a.0[1], b.0[1]) = (50, 20);
        let c = b.since(a, 10.0);
        assert_eq!((c[0], c[1]), (2.0, 2.0));
    }

    #[test]
    fn the_advisor_names_what_limits_the_frame_rate() {
        let base = Sample {
            fps: 20.0,
            ms: 50.0,
            gpu_ms: 46.0,
            wait_ms: 1.0,
            budget: 10.0,
            vram: 6.0,
            rays: true,
            dlss: Some("quality"),
            ..Sample::default()
        };
        let lines = advice(&base);
        assert!(lines[1].starts_with("LIMIT: YOUR GPU"), "{lines:?}");
        assert!(lines[2].contains("TURN OFF RAY TRACING"), "{lines:?}");
        let cpu = advice(&Sample { gpu_ms: 20.0, ..base });
        assert!(cpu[1].starts_with("LIMIT: YOUR CPU") && cpu[1].contains("WAITS 30"), "{cpu:?}");
        let busy = advice(&Sample { making: 40, dropped: 12.0, vram: 10.0, ..base });
        assert!(busy[1].starts_with("LIMIT: 40 SHADERS") && busy[3].starts_with("ALSO: YOUR GPU") && busy[5].starts_with("ALSO: VIDEO MEMORY"), "{busy:?}");
        assert_eq!(busy.len(), ADVICE_LINES);
        let skipped = advice(&Sample { dropped: 47.0, ..base });
        assert!(skipped[3].starts_with("NOTE: 47 DRAWS SKIPPED"), "{skipped:?}");
        let capped = advice(&Sample { fps: 60.0, ms: 16.7, cap: 60.0, ..base });
        assert!(capped[1].contains("CAP"), "{capped:?}");
        let compiling = advice(&Sample { making: 247, gpu_ms: 39.0, ..base });
        assert!(compiling[1].starts_with("LIMIT: 247 SHADERS") && !compiling.iter().any(|l| l.contains("CPU")), "{compiling:?}");
        let first = FIRST_START.map(str::to_owned);
        for line in lines.iter().chain(&cpu).chain(&busy).chain(&skipped).chain(&capped).chain(&compiling).chain(&first) {
            assert!(line.len() <= ADVISOR.columns as usize, "{line}");
            assert!(line.bytes().all(|b| b == b' ' || glyph(b) != glyph(b'~')), "{line}");
        }
    }

    #[test]
    fn vulkan_panel_lines_fit_and_have_valid_glyphs() {
        use crate::vk_mvfg::{MvfgMode, MvfgTelemetry};
        let pc = Pc {
            cpu_game: 34.0,
            cpu_pc: 48.0,
            free: 18u64 << 30,
            total: 32u64 << 30,
            commit_left: 24u64 << 30,
        };
        let deltas = VkPanelDeltas {
            rec_ms: 11.2,
            sub_ms: 0.4,
            pres_ms: 0.9,
            wait_ms: 14.1,
            prep_ms: 1.8,
            preimp_ms: 0.7,
            wsync_ms: 9.4,
            draws: 1420.0,
            mesh_draws: 680.0,
            dispatches: 210.0,
            skip_pso: 3.0,
            out_fps: 54.8,
            d_gen: 14,
            d_ofa: 14,
            d_bypass: 0,
        };
        let cases = [
            (MvfgMode::Off, false, 0, 0, false, "off", 0.0f32, "mailbox"),
            (MvfgMode::X2, false, 14, 14, true, "native-card", 0.35, "fifo"),
            (MvfgMode::X2, false, 14, 0, true, "native", 0.50, "fifo_relaxed"),
            (MvfgMode::X2, true, 0, 0, true, "check-guided", 0.70, "immediate"),
            (MvfgMode::X3, false, 28, 28, true, "native-card", 1.00, "fifo"),
        ];
        for (mode, gate, gen_frames, ofa, rt_active, rt_mode, sharpen, pm) in cases {
            let snap = crate::vulkan_bridge::VkHudTelemetrySnapshot {
                rec_us: 100_000,
                submit_us: 10_000,
                present_us: 20_000,
                wait_us: 50_000,
                submit_prep_us: 30_000,
                preimport_us: 15_000,
                watch_sync_us: 25_000,
                draws: 14_200,
                mesh_draws: 6_800,
                dispatches: 2_100,
                pso_cached: 3395,
                pso_slow_pending: 12,
                skip_draw_pso: 30,
                vram_used_bytes: (52u64 << 30) / 10,
                vram_budget_bytes: 8u64 << 30,
                tex_mb: 1945,
                vram_slab_mb: 1228,
                rt_active,
                rt_mode,
                rt_blas: 412,
                rt_tlas: 1,
                sharpen,
                ll2: true,
                present_mode: pm,
                mvfg: MvfgTelemetry {
                    mode,
                    generated_frames: gen_frames,
                    scene_cuts: 12,
                    ofa_frames: ofa,
                    bypass_frames: u64::from(gate) * 10,
                    gate_active: gate,
                    present_mode: pm,
                    pace_p50_ms: if mode == MvfgMode::Off { 0.0 } else { 18.2 },
                    pace_p95_ms: if mode == MvfgMode::Off { 0.0 } else { 21.4 },
                },
            };
            let mut d = deltas;
            d.d_gen = gen_frames;
            d.d_ofa = ofa;
            d.d_bypass = u64::from(gate) * 10;
            let lines = text_vk(&d, &snap, 36.5, 48.0, 22.0, 28, pc, 9u64 << 30, (1920, 1080));
            assert_eq!(lines.len(), LINES as usize);
            assert_eq!(lines.last().unwrap(), LEGEND);
            for line in &lines {
                assert!(line.len() <= COLUMNS as usize, "too wide: {line}");
                assert!(
                    line.bytes().all(|b| b == b' ' || glyph(b.to_ascii_uppercase()) != glyph(b'#')),
                    "invalid glyph in: {line}"
                );
            }
        }
    }

    #[test]
    fn vulkan_advisor_recommends_mvfg_and_render_scale_not_dlss() {
        let base = Sample {
            fps: 24.0,
            ms: 41.6,
            gpu_ms: 40.0,
            wait_ms: 15.0,
            budget: 8.0,
            vram: 7.9,
            rays: true,
            framegen: 1,
            vk_native: true,
            ..Sample::default()
        };
        let cases = [
            base,
            Sample { rays: false, ..base },
            Sample { rays: false, framegen: 2, ..base },
            Sample { gpu_ms: 4.0, wait_ms: 4.0, framegen: 1, ..base },
            Sample { gpu_ms: 4.0, wait_ms: 4.0, framegen: 2, ..base },
            Sample { making: 25, ..base },
        ];
        for s in cases {
            let lines = advice(&s);
            for line in &lines {
                assert!(!line.contains("DLSS"), "Vulkan advisor mentioned DLSS: {line}");
                assert!(line.len() <= ADVISOR.columns as usize, "too wide: {line}");
                assert!(line.bytes().all(|b| b == b' ' || glyph(b) != glyph(b'~')), "bad glyph: {line}");
            }
        }
    }
}
