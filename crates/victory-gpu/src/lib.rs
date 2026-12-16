//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
pub mod frame_bound;
#[cfg(windows)]
mod ahead;
#[cfg(windows)]
mod alias_rt;
#[cfg(windows)]
mod barstat;
mod ambient;
#[cfg(windows)]
mod aspect;
#[cfg(windows)]
mod mirror;
#[cfg(windows)]
mod ours;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod cardmeter;
#[cfg(windows)]
pub mod screenshot;
#[cfg(windows)]
mod compose;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(all(windows, feature = "diagnostics"))]
mod memprobe;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
#[cfg(windows)]
mod cores;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
#[cfg(windows)]
pub mod dxr;
pub mod dxgi;
#[cfg(windows)]
mod external;
pub mod fence;
pub mod frame;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod gpudetile;
#[cfg(windows)]
mod heap_marks;
pub mod hdr;
#[cfg(windows)]
pub mod heap_hooks;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod vulkan_bridge;
pub mod vk_gpu_detile;
pub mod vk_vram_residency;
#[cfg(all(windows, feature = "vulkan"))]
mod vk_rt;
#[cfg(all(windows, feature = "vulkan"))]
pub(crate) mod vk_hud;
pub mod vk_warm;
pub mod vk_upscale;
pub mod vk_mvfg;
#[cfg(windows)]
pub use host::{settings_pad_capture, settings_pad_key};
/// Controller access to the in-process settings menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsPadMode {
    Off,
    MenuOnly,
    StickShortcut,
}

#[cfg(windows)]
pub fn settings_pad_mode() -> SettingsPadMode {
    static MODE: std::sync::OnceLock<SettingsPadMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_MENU_PAD").as_deref() {
        Ok("menu") => SettingsPadMode::MenuOnly,
        Ok("1") => SettingsPadMode::StickShortcut,
        _ => SettingsPadMode::Off,
    })
}
/// The F1 settings menu is shown (`host/menu.rs`): the title gets no keyboard meanwhile
/// (read by the input module).
pub static SETTINGS_MENU_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The keys of the keyboard's stand-in gamepad, which the F1 menu changes.
pub mod keybinds;
/// Counts the times F1's KEY BINDINGS wrote the mouse and keyboard bindings file: the input
/// module reads the file again when it changes.
pub static MNK_BINDINGS_CHANGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod hlsl;
mod mesh_rest;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod port;
#[cfg(windows)]
mod port_cbv;
#[cfg(windows)]
mod land;
pub mod list;
#[cfg(windows)]
pub mod loading;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
pub mod procmem;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
#[cfg(windows)]
mod residency;
mod fetchmem;
mod memguard;
mod compilemem;
pub mod resource;
pub mod save_share;
pub mod root;
mod rt;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
mod sampled;
#[cfg(windows)]
pub mod shader_cache;
pub mod shader_replace;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod pairmiss;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod tiles;
pub mod signature;
#[cfg(windows)]
pub mod start_notice;
#[cfg(windows)]
pub mod streamline;
#[cfg(windows)]
pub mod upscale_fallback;
#[cfg(windows)]
mod stream_pace;
mod switch;
mod heap;
mod hot;
// Also in builds with the `ab` feature alone (A/B in a release build).
#[cfg(all(windows, any(feature = "diagnostics", feature = "ab")))]
mod ab;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texture;
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
#[cfg(all(windows, feature = "diagnostics"))]
mod facewatch;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod texback;

#[cfg(windows)]
pub use host::on_failure;
pub use host::log_defrag_counters;

/// Drops spare D3D12 upload scratch buffers to reclaim Windows committed memory.
/// Returns the bytes freed; call before retrying a failed [`VirtualAlloc(MEM_COMMIT)`].
#[cfg(windows)]
pub use host::trim_spare_chunks;
/// Reserves the address space for memory shaders read by address; call it
/// first thing, before the process's other allocations can fill [4 GiB, 2^37).
#[cfg(windows)]
pub use upload::reserve_space as reserve_upload_space;

/// Whether `switch` is on now, if it is one of those `VICTORY_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, any(feature = "diagnostics", feature = "ab")))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}

/// For a run of the title, not for the tools: the process on the cores with the larger
/// last-level cache, where a processor has them on one half (`VICTORY_CACHE_CORES`).
#[cfg(windows)]
pub fn place_process() {
    cores::place_process();
}

/// For a thread of another crate below the frame's in priority (DirectStorage's): on the
/// half the process was not placed on ([`place_process`]); nothing where it was not.
#[cfg(windows)]
pub fn keep_off_the_frames_cores(what: &str) {
    cores::keep_off_the_frames_cores(what);
}

/// The logical processors [`keep_off_the_frames_cores`] leaves a thread on.
pub fn off_the_frames_cores() -> usize {
    #[cfg(windows)]
    {
        cores::off_the_frames_cores()
    }
    #[cfg(not(windows))]
    {
        std::thread::available_parallelism().map_or(4, |n| n.get())
    }
}

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}

/// When the first frame of 500 draws or more was presented: the world, past
/// the menus and loading screens (the same test as `VICTORY_CAPTURE_WORLD`).
/// Scripted keys count from it with `VICTORY_KEYS_FROM=world`.
pub fn world_since() -> Option<std::time::Instant> {
    WORLD_SINCE.get().copied()
}

static WORLD_SINCE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// The draws a frame the meter last counted (over its last window, about a second), rounded;
/// 0 until the first line. Off Windows nothing presents, so it stays 0.
pub(crate) static METER_DRAWS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The draws a frame of the last second, as the `draws/frame` of the frame-rate line; 0 before
/// the first one. The input module's `VICTORY_AUTOPILOT` tells a screen from the world by it.
pub fn last_second_draws() -> u32 {
    METER_DRAWS.load(std::sync::atomic::Ordering::Relaxed)
}

/// At a present: the draws run on the host so far.
#[cfg(windows)]
pub(crate) fn world_frame(drawn: u64) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LAST: AtomicU64 = AtomicU64::new(0);
    let before = LAST.swap(drawn, Relaxed);
    if WORLD_SINCE.get().is_none() && world_reached(before, drawn) && WORLD_SINCE.set(std::time::Instant::now()).is_ok() {
        tracing::info!(frames = frames_begun(), "the world: the first frame of 500 draws or more");
    }
}

/// Whether a frame that ran the draws from `before` to `drawn` is one of the world's.
fn world_reached(before: u64, drawn: u64) -> bool {
    drawn.saturating_sub(before) >= 500
}

#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_section_gone, title_memory_view};
#[cfg(windows)]
pub use memory::{packed_structure_len, read_title_memory, structure_copied, structure_extent, structure_extent_at, structure_extent_from, structure_size_early, structure_sizes_early, structure_sizes_held, structures_walked};
#[cfg(windows)]
pub use host::call_stamps::{
    CALL_STAMP_ASSISTED, CALL_STAMP_HW_BOTTOM, CALL_STAMP_MIXED, CALL_STAMP_WHOLE, CALL_STAMP_HW_TOP, CALL_STAMP_KINDS, CALL_STAMP_TRACE, CallStamp, CallStampKey, CallStampSums, call_stamp_begin,
    call_stamp_end, call_stamps_taken,
};
/// The layouts of the title's geometry descriptions and instance records,
/// described once (`rt`), for the builder's interposer in victory-hle, with
/// what it hands over of a bottom or top level and why one could not be read.
pub use rt::{BottomBuild, GeometryDesc, InstanceRecord, Refused as RtRefused, TopBuild};
/// How the title's builder library reads two of the formats it names
/// (`rt`'s decode): the stride's bits that are stride, the quantized
/// positions' header before vertex 0, and a cluster stream's bytes.
pub use rt::decode::{QUANTIZED_HEADER as RT_QUANTIZED_HEADER, STRIDE_BITS as RT_STRIDE_BITS, stream_len as rt_cluster_stream_len};
/// The hardware's bottom and top levels mirrored from the builder's calls
/// (`rt`): builds and updates, unpacked statics, the title's copies, and the
/// stats line's clauses of them.
#[cfg(windows)]
pub use rt::{rt_bottom_said, rt_top_said, structure_copied_hw, structures_built_hw, structures_static_hw};
/// What the walks counted by program in check mode (`VICTORY_RT_HW=check`):
/// the hardware's traces and the title's own hits against the bound.
pub use rt::RtCheck;
#[cfg(windows)]
pub use rt::rt_check_taken;
/// Whether the hardware's ray tracing structures are on for the run
/// (`VICTORY_RT_HW` with `VICTORY_RT_NATIVE=1`, on a card of tier 1.1): false
/// until the host's device is made, so asked each time.
pub use rt::on as rt_on;
/// (`VICTORY_VK_RT_CARD_PAGES=<MiB>`, `0`: off.) The bottom levels at `updated` (title
/// address, bytes) are updated in place by the builder's call about to be recorded, and
/// `others` are the extents the same call builds otherwise; under the Vulkan bridge the
/// whole pages of the first are kept in card memory (`vulkan_bridge::rt_card_pages`).
#[cfg(windows)]
pub fn rt_card_pages(updated: &[(u64, u64)], others: &[(u64, u64)]) {
    vulkan_bridge::rt_card_pages(updated, others);
}
/// Whether the native modes (`VICTORY_RT_HW=native`, `native-card` or
/// `check-native`) are on for the run: [`rt_on`] and one of those values.
pub use rt::native_on as rt_native;
/// The seal's part of the builder's stats line over the frames given (what
/// was sealed, refused, let go, the rows whole and not, the ids out), its
/// counts back to zero; empty outside the native modes.
pub use rt::seal_said as rt_seal_said;
/// The trace of what the veto's causes count (`VICTORY_RT_MISSING_TRACE=1`):
/// whether it is on, and the title's unpacking calls as the interposer sees
/// them.
pub use rt::missing_trace::{on as rt_missing_trace_on, rehydrate_detail as rt_missing_rehydrate_detail, rehydrated as rt_missing_rehydrated};
#[cfg(windows)]
pub use shadow::{
    TitleRange, title_memory_gpu_readonly, title_memory_gpu_writable, title_memory_write_combined, title_range_in_buffers,
};
#[cfg(windows)]
pub use watch::{
    SoftViews, kernel_writing, soft_view_guards, title_memory_allocated, title_memory_freed, title_memory_made_real,
    title_memory_by_range, title_memory_reading, title_memory_reading_of, title_memory_reading_of_now,
    title_memory_remapped, title_memory_remapping, title_memory_remapping_of, title_memory_splitting, title_memory_unmapping,
    title_memory_written, title_placeholder_reserved, use_lazy_views, use_soft_views, writing as kernel_will_write, Remapping,
};

#[cfg(test)]
mod world_tests {
    #[test]
    fn a_frame_of_500_draws_is_the_world() {
        assert!(!super::world_reached(0, 499));
        assert!(super::world_reached(0, 500));
        assert!(super::world_reached(10_000, 10_600));
        // A counter that went back (never expected) is not a world frame.
        assert!(!super::world_reached(10_000, 20));
    }
}
#[doc(hidden)]
pub use watch::set_range_lock;
