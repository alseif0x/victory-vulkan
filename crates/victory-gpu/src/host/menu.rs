//! The F1 settings menu. F1 shows and hides it while our window has the
//! focus; Up/Down pick a setting, Left/Right change it, Enter runs the line
//! picked (save, save and restart, preload shaders, clear the shader cache,
//! reset, close), Esc closes. Preloading saves, ends this run and has the
//! launcher make every shader before the title starts again
//! (`VICTORY_PRELOAD=1`, `victory preload`); clearing does the same but has it
//! delete the shaders and pipelines made so far instead
//! (`VICTORY_CLEAR_SHADERS=1`, `victory clear-shaders`). Both ask for a second
//! Enter first. While it is
//! shown the title sees no keyboard (`crate::SETTINGS_MENU_OPEN`, read by the
//! input module). By default a pad still works. With `VICTORY_MENU_PAD=1`,
//! press both stick buttons on the physical pad in slot 0 to toggle F1. Use the D-pad to
//! navigate, A to select, and B to go back.
//!
//! The settings are read once at start, so a change is saved at once (as well as by the save
//! lines) to the file
//! `VICTORY_MENU_FILE` names (`scripts\play-foxhound.ps1` sets it to
//! `victory-settings.txt` in the repository's folder and applies it at every
//! start) and takes effect at the next start; "SAVE AND RESTART" starts the
//! launcher again (`VICTORY_MENU_PLAY`, with `VICTORY_MENU_ARGS`) and ends
//! this run. The `VICTORY_MENU_...` settings are the launcher's own choices
//! (DLSS mode, frame generation, frame rate, console, picture size), which it
//! turns into the layer's switches; the others are the switches themselves.
//!
//! After the settings come the keys of the keyboard's stand-in pad
//! (`crate::keybinds`): Enter on one waits for the next key pressed and
//! makes it that control's key at once (Esc gives up), Left/Right put the
//! default back. Those are saved at once as `VICTORY_KEY_...` with the rest.
//!
//! In every build, as the stats panel is. Drawn as
//! that panel is: white text on a black box, copied onto the swap chain's
//! buffer, in the middle of the picture.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_DOWN, VK_ESCAPE, VK_F1, VK_F2, VK_F3, VK_F7, VK_F8, VK_LEFT, VK_RETURN,
    VK_RIGHT, VK_UP,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use super::font::{colours, glyph};
use crate::keybinds::{self, BINDS};
use super::{Host, HostList, transition};

const GLYPH: (u32, u32) = (5, 7);
const CELL: (u32, u32) = (6, 9);
const SELECTION_MARKER: [u8; GLYPH.1 as usize] = [
    0b10000, 0b11000, 0b11110, 0b11111, 0b11110, 0b11000, 0b10000,
];
const COLUMNS: u32 = 60;
/// Lines of the box: a title, a help line, a blank, the settings shown, a
/// blank, what the line picked does (`ABOUT`, else blank), a note and the
/// repository's link.
const ROWS: usize = 20;
const LINES: u32 = ROWS as u32 + 9;
/// The action that preloads shaders, and what is said of it while it is picked.
const PRELOAD: usize = 2;
const ABOUT_PRELOAD: [&str; 3] = [
    "MAKES EVERY SHADER AHEAD, THEN STARTS THE GAME AGAIN.",
    "TAKES A WHILE: MAYBE A LONG TIME, DEPENDING ON HARDWARE.",
    "A LATER UPDATE OF THIS BUILD MAY NEED A NEW PRELOAD.",
];
/// The action that deletes the shaders and pipelines made so far (`VICTORY_CLEAR_SHADERS=1` at
/// the start it asks for, `victory clear-shaders`), and what is said of it while it is picked.
const CLEAR: usize = 3;
// The first start after a clear may draw without parts of the picture (a head, in a
// test of the same clear on an RTX 4070: pipelines not made yet, as on a fresh
// install); the next start, or a preload, has them (#629).
const ABOUT_CLEAR: [&str; 3] = [
    "DELETES THE SHADERS AND PIPELINES MADE SO FAR AND RESTARTS.",
    "THE FIRST START AFTER IT MAY MISS PARTS OF THE PICTURE:",
    "START ONCE MORE, OR PRELOAD SHADERS. SAVES ARE KEPT.",
];
/// The note after the first Enter on it: the second one does it.
const CONFIRM_CLEAR: &str = "ENTER AGAIN: SAVE, CLOSE THE GAME AND CLEAR SHADERS";
/// The line that sets every setting back to the play defaults.
const RESET: usize = 4;
/// The actions that export and import the game's save (`crate::save_share`), and what is said
/// of them while they are picked.
const EXPORT: usize = 5;
const IMPORT: usize = 6;
const ABOUT_EXPORT: [&str; 3] = [
    "MAKES A ZIP OF YOUR SAVE IN SAVES, IN THE FOLDER OF",
    "GAME_SCARLETT_MASTER.EXE. SEND THAT ZIP TO SHARE IT.",
    "YOUR SAVE STAYS AS IT IS. GAME SETTINGS ARE LEFT OUT.",
];
const ABOUT_IMPORT: [&str; 3] = [
    "PUT A SAVE ZIP INTO SAVES, IN THE FOLDER OF",
    "GAME_SCARLETT_MASTER.EXE, THEN PRESS ENTER HERE AND",
    "PICK IT FROM THE LIST. YOUR GAME SETTINGS ARE KEPT.",
];
/// The list IMPORT SAVE opens: the saves in `Saves`, then a line back to the settings.
const PICK_TITLE: &str = "IMPORT SAVE                       ESC GOES BACK";
const PICK_HELP: &str = "UP/DOWN PICK  ENTER TWICE IMPORTS IT";
const PICK_NONE: &str = "  NONE YET: PUT A SAVE ZIP INTO SAVES IN THE GAME FOLDER";
const PICK_BACK: &str = "BACK TO THE SETTINGS";
const ABOUT_PICK: [&str; 3] = [
    "THE SAVE ZIPS IN SAVES, IN THE GAME FOLDER, NEWEST FIRST.",
    "ENTER TWICE: THE GAME RESTARTS WITH THE SAVE PICKED.",
    "YOUR OLD SAVE IS ZIPPED INTO SAVES FIRST, SO IT IS KEPT.",
];
/// The note after the first Enter on a save in the list: the second one imports it.
const CONFIRM_IMPORT: &str = "ENTER AGAIN: IMPORT IT AND RESTART THE GAME";
/// The longest save name shown in the list.
const IMPORT_NAME: usize = 56;

/// A save's file name as the menu's letters can show it.
fn shown_name(name: &str) -> String {
    name.chars()
        .map(|c| c.to_ascii_uppercase())
        .map(|c| if c.is_ascii() && glyph(c as u8) != glyph(b'#') { c } else { '-' })
        .take(IMPORT_NAME)
        .collect()
}

/// The setting that turns MFG Unlocker on, and what is said of it while it is picked.
const MFG: &str = "VICTORY_MFG_UNLOCKER";
/// The setting that forces 3x DLSS frame generation on an RTX 40 card through MFG Unlocker, and
/// what is said of it while it is picked.
const FORCE_MFG: &str = "VICTORY_FORCE_MFG_RTX40";
const ABOUT_FORCE_MFG: [&str; 3] = [
    "RTX 40: 3X DLSS FRAME GEN THROUGH MFG UNLOCKER (A MOD).",
    "NO FLIP METERING ON RTX 40: PACING IS LESS EVEN THAN 2X.",
    "IF THE CARD GIVES FEWER, 2X STAYS. APPLIES AT NEXT START.",
];
const ABOUT_MFG: [&str; 3] = [
    "A MOD, NOT OURS: DLSS FRAME GEN ON RTX 20 AND 30 CARDS.",
    "ON: DOWNLOADED FROM ITS GITHUB, RUN WITH DLSS FRAME GEN.",
    "NVIDIA DOES NOT SUPPORT IT. IF THE GAME FAILS, TURN IT OFF.",
];
/// The HDR rows: while one is picked, the about lines are the run's HDR
/// state from `crate::hdr::about` (what the output is now and why, what
/// the title renders, what HDR10+ is here).
const HDR_ROWS: [&str; 3] = ["VICTORY_HDR", "VICTORY_HDR_WHITE", "VICTORY_HDR_TITLE"];
/// The DLSS setting, and what is said while it is picked on in a start without NVIDIA's files.
const DLSS: &str = "VICTORY_MENU_DLSS";
const ABOUT_NO_DLSS: [&str; 3] = [
    "NVIDIA DLSS FILES MISSING (ABOUT 70 MB FROM NVIDIA).",
    "IN VICTORY PLAY, SAVE AND RESTART NOW TO DOWNLOAD.",
    "FOR THE SCRIPT LAUNCHER, RUN GET-NVIDIA-DLSS.CMD.",
];
/// Frame generation that this run did not start with: it is made ready only at a start with it
/// on (a start with it ready but off held some PCs at 14 fps, #515, #574), so turning it on takes
/// a restart; a run started with it on changes it, or turns it off, live.
const ABOUT_FRAMEGEN_RESTART: [&str; 3] = [
    "RESTART REQUIRED TO ENABLE FRAME GENERATION: THIS RUN",
    "STARTED WITHOUT IT. SAVE AND RESTART NOW TURNS IT ON.",
    "AFTER THAT IT CHANGES, OR TURNS OFF, LIVE.",
];
const FRAMEGEN: &str = "VICTORY_MENU_FRAMEGEN";
/// The console, and the picture row of each: only the one of the console picked is shown.
const CONSOLE: &str = "VICTORY_MENU_CONSOLE";
const X_RES: &str = "VICTORY_MENU_RES";
const S_RES: &str = "VICTORY_MENU_S_RES";
/// The Series S scene sizes and the DLSS mode of each (the picture is 1920x1080). Only DLSS
/// changes it: the title's own FidelityFX path from 540 stopped it at the start (0xc0000094,
/// a division by zero in the title, 2026-11-28), so with DLSS off the scene stays at 720.
/// No 1080 and no DLAA: with its scene at 1920x1080 the Series S title stops during the boot
/// screens (`streamline::Mode::on_console`, #707, #710).
const S_MODES: [(&str, &str); 4] = [("720", "quality"), ("626", "balanced"), ("540", "performance"), ("360", "ultraperformance")];
const ABOUT_S_RES: [&str; 3] = [
    "THE SIZE THE GAME RENDERS AT. THE PICTURE IS 1920X1080.",
    "OTHER THAN 720 NEEDS DLSS: 720 QUALITY, 626 BALANCED, 540",
    "PERFORMANCE, 360 ULTRA PERF. NO DLAA: IT STOPS THE GAME.",
];
/// The note after the first Enter on it: the second one does it.
const CONFIRM_PRELOAD: &str = "ENTER AGAIN: SAVE, CLOSE THE GAME AND PRELOAD";
/// The last line of the box: where this build comes from.
const REPO: &str = "GITHUB.COM/TRUSTNO1-CODER/VICTORY-NVIDIA";
const RIM: u32 = 4;
const UPLOADS: usize = 4;

/// A setting: the variable, its name in the menu, the values it takes
/// (`""`: not set, the build's own default), and whether a change applies at once.
struct Item {
    var: &'static str,
    label: &'static str,
    values: &'static [(&'static str, &'static str)],
    live: bool,
}

impl Item {
    /// Its values: [`ADAPTER`]'s are the PC's cards, found at the first look.
    fn values(&self) -> &'static [(&'static str, &'static str)] {
        if self.var == ADAPTER { adapters() } else { self.values }
    }
}

/// The card the game runs on (`VICTORY_ADAPTER`, a part of its name; empty: the one the monitor
/// is plugged into, else the one with the most memory). Read at the start: a change restarts.
const ADAPTER: &str = "VICTORY_ADAPTER";

/// AUTO, then each card of the PC's with 2 GB of its own memory or more (no virtual displays,
/// no integrated GPUs), by its full name.
fn adapters() -> &'static [(&'static str, &'static str)] {
    static ALL: std::sync::OnceLock<&'static [(&'static str, &'static str)]> = std::sync::OnceLock::new();
    ALL.get_or_init(|| {
        let mut all: Vec<(&'static str, &'static str)> = vec![("", "AUTO")];
        #[cfg(windows)]
        // SAFETY: a factory of our own, adapters only described.
        unsafe {
            use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1};
            if let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() {
                for i in 0.. {
                    let Ok(adapter) = factory.EnumAdapters1(i) else { break };
                    let Ok(desc) = adapter.GetDesc1() else { continue };
                    if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 || (desc.DedicatedVideoMemory as u64) < (2 << 30) {
                        continue;
                    }
                    let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
                    let name = String::from_utf16_lossy(&desc.Description[..len]).trim().to_owned();
                    if all.iter().any(|(v, _)| *v == name) {
                        continue;
                    }
                    let gb = (desc.DedicatedVideoMemory as u64 + (512 << 20)) >> 30;
                    let shown = format!("{} {gb} GB", name.trim_start_matches("NVIDIA ").trim_start_matches("GeForce ").to_ascii_uppercase());
                    all.push((Box::leak(name.into_boxed_str()), Box::leak(shown.into_boxed_str())));
                }
            }
        }
        Box::leak(all.into_boxed_slice())
    })
}

const ON_UNSET: &[(&str, &str)] = &[("1", "ON"), ("", "OFF")];
const UNSET_ON: &[(&str, &str)] = &[("", "OFF"), ("1", "ON")];
const STAGES: &[(&str, &str)] = &[("2", "2"), ("1", "1"), ("0", "0 OFF")];
const ABOUT_SHADOW_LIFT: [&str; 3] = [
    "BRIGHTENS DARK SCENE PIXELS BEFORE THE INTERFACE.",
    "0% IS OFF, 100% IS THE MAXIMUM GRAY LIFT.",
    "APPLIES LIVE AND SAVES WITHOUT RESTARTING.",
];

/// Vulkan-native rows shown only when `vulkan_bridge::bypass_d3d12()` is active.
const VK_ONLY_VARS: [&str; 5] = [
    "VICTORY_VK_FRAMEGEN",
    "VICTORY_VK_MVFG_MIN_FPS",
    "VICTORY_VK_SHARPEN",
    "VICTORY_RENDER_SCALE",
    "VICTORY_BVH_NO_HIT",
];

/// D3D12/Streamline-only rows hidden when `vulkan_bridge::bypass_d3d12()` is active.
const D3D12_ONLY_VARS: [&str; 13] = [
    DLSS,
    FRAMEGEN,
    "VICTORY_MENU_FG_TYPE",
    "VICTORY_MOVIE_GATE",
    MFG,
    FORCE_MFG,
    "VICTORY_DLSS_PRESET",
    "VICTORY_DLSS_RR",
    "VICTORY_DLSS_NR",
    "VICTORY_RR_PRESET",
    "VICTORY_REFLEX",
    "VICTORY_REFLEX_ORIGIN_SLEEP",
    "VICTORY_SHADOW_LIFT",
];

/// The first value of each is what the launcher starts with.
#[rustfmt::skip]
const ITEMS: &[Item] = &[
    // Top HUD & Vulkan-native controls (Vulkan-only items hidden under D3D12).
    Item { var: "VICTORY_FPS_LINE", label: "FPS AT THE TOP", values: &[("1", "COMPACT"), ("2", "DETAILED"), ("0", "OFF")], live: true },
    Item { var: "VICTORY_PANEL", label: "STATS PANEL (F3)", values: &[("0", "OFF"), ("1", "ON")], live: true },
    Item { var: "VICTORY_VK_FRAMEGEN", label: "VULKAN FRAMEGEN (MVFG)", values: &[("0", "OFF"), ("2", "2X"), ("3", "3X")], live: true },
    Item { var: "VICTORY_VK_MVFG_MIN_FPS", label: "MVFG MIN FPS GATE", values: &[("16", "16 FPS"), ("12", "12 FPS"), ("20", "20 FPS"), ("24", "24 FPS"), ("0", "OFF")], live: true },
    Item { var: "VICTORY_VK_SHARPEN", label: "VULKAN SHARPEN (NIS)", values: &[("0", "OFF"), ("0.20", "0.20"), ("0.35", "0.35"), ("0.50", "0.50"), ("0.70", "0.70"), ("1.00", "1.00")], live: true },
    Item { var: "VICTORY_RENDER_SCALE", label: "RENDER SCALE", values: &[("auto", "AUTO (720P)"), ("1.0", "100%"), ("0.85", "85%"), ("0.75", "75%"), ("0.67", "67%"), ("0.58", "58%"), ("0.50", "50%")], live: false },
    Item { var: "VICTORY_BVH_NO_HIT", label: "RAY TRACING (RTX)", values: &[("0", "ON"), ("1", "OFF (FASTER)")], live: false },
    // What holds the frame rate back, and what helps (panel.rs, `Advisor`; F2).
    Item { var: "VICTORY_ADVISOR", label: "WHAT LIMITS FPS (F2)", values: &[("0", "OFF"), ("1", "ON")], live: true },
    // The launcher's own choices.
    Item { var: "VICTORY_MENU_DLSS", label: "DLSS", values: &[("quality", "QUALITY"), ("balanced", "BALANCED"), ("performance", "PERFORMANCE"), ("ultraperformance", "ULTRA PERFORMANCE"), ("dlaa", "DLAA (NATIVE)"), ("off", "OFF")], live: false },
    Item { var: "VICTORY_MENU_FRAMEGEN", label: "FRAME GENERATION", values: &[("0", "OFF"), ("2", "2X"), ("3", "3X"), ("4", "4X"), ("5", "5X"), ("6", "6X (MOST)")], live: false },
    // DLSS Frame Generation where it runs (RTX 40 and later), else AMD's FSR 3 (2X only).
    Item { var: "VICTORY_MENU_FG_TYPE", label: "FRAME GEN TYPE", values: &[("auto", "AUTO"), ("dlss", "DLSS"), ("fsr", "FSR 3 (OLDER CARDS)"), ("fsr4", "FSR 4 (EXPERIMENTAL)")], live: false },
    // Frame generation paused while the title works a Bink movie. In the world it does that
    // about every frame, so ON leaves frame generation off for the whole game (streamline.rs).
    Item { var: "VICTORY_MOVIE_GATE", label: "FRAME GEN PAUSED IN MOVIES", values: UNSET_ON, live: false },
    // Someone else's mod (apps\victory\src\play.rs): downloaded at the next start, then loaded.
    Item { var: MFG, label: "MFG UNLOCKER (MOD, RTX 20/30)", values: UNSET_ON, live: false },
    Item { var: FORCE_MFG, label: "FORCE 3X ON RTX 40 (MOD)", values: UNSET_ON, live: false },
    Item { var: "VICTORY_MENU_FPS", label: "FRAME RATE CAP", values: &[("1000", "NONE"), ("120", "120"), ("60", "60"), ("30", "30 (THE GAME)")], live: false },
    Item { var: "VICTORY_FULLSCREEN", label: "FULLSCREEN (NO BORDER)", values: UNSET_ON, live: false },
    Item { var: "VICTORY_CONTROLS", label: "CONTROLS", values: &[("", "AUTO"), ("keyboard", "KEYBOARD"), ("gamepad", "GAMEPAD"), ("dualsense", "DUALSENSE (NATIVE)")], live: false },
    Item { var: "VICTORY_MOUSE_CAPTURE", label: "MOUSE CAPTURE", values: UNSET_ON, live: false },
    // Keys and sensitivity in bindings.ini in %LOCALAPPDATA%\victory (apps\victory\src\play.rs).
    Item { var: "VICTORY_MNK", label: "MOUSE AND KEYBOARD", values: UNSET_ON, live: false },
    Item { var: BINDS_PAGE, label: "KEY BINDINGS", values: &[("", "ENTER OPENS")], live: false },
    Item { var: "VICTORY_VEHICLE_AUTO_CENTER", label: "VEHICLE AUTO-CENTER", values: UNSET_ON, live: true },
    Item { var: "VICTORY_IME_ENGLISH", label: "ENGLISH KEYBOARD", values: UNSET_ON, live: false },
    // The PC's cards (`adapters`): the list here is only a stand-in.
    Item { var: ADAPTER, label: "GPU", values: &[("", "AUTO")], live: false },
    Item { var: "VICTORY_MENU_CONSOLE", label: "CONSOLE", values: &[("series-x", "SERIES X"), ("series-s", "SERIES S (FASTER)")], live: false },
    Item { var: X_RES, label: "SERIES X PICTURE", values: &[("1440", "2560X1440"), ("1080to1440", "1080P TO 1440P"), ("4k", "3840X2160"), ("wide", "5120X1440 (32:9)"), ("ultrawide", "3440X1440 (21:9)")], live: false },
    // In place of SERIES X PICTURE when CONSOLE is Series S.
    Item { var: S_RES, label: "SERIES S PICTURE", values: &[("720", "1280X720 (THE GAME)"), ("626", "1113X626"), ("540", "960X540"), ("360", "640X360 (FASTEST)")], live: false },
    // The milliseconds of a frame by stage in the upper left corner (`stage_times.rs`): the frame, the submitting
    // thread and its largest parts, its wait for the card, the card by kind of list, the list translating threads,
    // ray tracing. After the picture rows, so that the list's first page still holds them. Unset: off, and nothing
    // of it runs but the look at this switch.
    Item { var: "VICTORY_STAGE_TIMES", label: "STAGE TIMES (MS)", values: &[("", "OFF"), ("1", "COMPACT"), ("2", "FULL")], live: true },
    // The layer's switches.
    // All three HDR items apply at the next start: the title asks about HDR at start and sets up its own picture by
    // the answer, the swap chain's format is fixed then, and all three are read once (`crate::hdr`). The paper white
    // is the level the F1/F3 text and any SDR picture sit at. The third is who makes the HDR picture: the game itself
    // (it is told HDR is on and renders HDR; the default), or this layer from the game's SDR picture, placed at
    // paper white (`VICTORY_HDR_TITLE=0`, what every build before 2026-11-27 did). It does nothing with HDR10 off.
    // While any of the three is picked, the lines under the list say what this run's output is (`HDR_ROWS`).
    // The launcher's `--hdr` and `--hdr-white` set the first two; a value saved here goes over them.
    Item { var: "VICTORY_HDR", label: "HDR10 OUTPUT", values: UNSET_ON, live: false },
    Item { var: "VICTORY_HDR_WHITE", label: "HDR PAPER WHITE (NITS)", values: &[("", "203"), ("80", "80"), ("100", "100"), ("120", "120"), ("160", "160"), ("250", "250"), ("300", "300"), ("400", "400")], live: false },
    Item { var: "VICTORY_HDR_TITLE", label: "HDR PICTURE", values: &[("", "THE GAME RENDERS HDR"), ("0", "SDR PLACED IN HDR10")], live: false },
    // the wide picture's runner defaults this to 16x9, and an empty saved value means unset, so the launcher drops the
    // key and the runner's default stands (16x9 is what the runner exports, so it shows the same); 0 is read by compose::ui_aspect as no letterbox.
    Item { var: "VICTORY_UI_LETTERBOX", label: "INTERFACE ON A WIDE PICTURE", values: &[("", "16:9 IN THE MIDDLE"), ("0", "STRETCHED"), ("16x9", "16:9 IN THE MIDDLE")], live: false },
    // AUTO = what NVIDIA's own override recommends per the mode the picture
    // is actually upscaled at (M for performance, L for ultra performance,
    // K for the rest); DEFAULT is the model the game ships with.
    Item { var: "VICTORY_DLSS_PRESET", label: "DLSS MODEL", values: &[("", "DEFAULT"), ("auto", "AUTO (BY MODE)"), ("k", "K"), ("j", "J"), ("m", "M"), ("l", "L")], live: false },
    // DLSS Ray Reconstruction (`streamline`, `VICTORY_DLSS_RR`): draws in place of Super Resolution wherever the title's
    // G-buffer is found and converted, once the run's survey has confirmed how it is read, and Super Resolution takes
    // every other upscale. Needs DLSS on; victory play and PLAY_FRAMEGEN.cmd fetch its two files at the next start.
    // On with DLSS unless saved off: off is saved as 0, since an empty value is the default, which is on
    // (in victory play, PLAY.cmd and PLAY_FRAMEGEN.cmd alike).
    Item { var: "VICTORY_DLSS_RR", label: "RAY RECONSTRUCTION", values: &[("1", "ON"), ("0", "OFF")], live: false },
    // DLSS Neural Rendering (`streamline::nr`, `VICTORY_DLSS_NR`): the plugin is probed and its files checked, and
    // nothing is drawn by it, because its options header is not public. Needs DLSS on; applies at the next start.
    Item { var: "VICTORY_DLSS_NR", label: "NEURAL RENDERING (OPTIONS PRIVATE)", values: UNSET_ON, live: false },
    // Its model (`streamline::plan::rr_preset`, `VICTORY_RR_PRESET`): D, E and F are Ray Reconstruction's own
    // transformer models, F the newest. F needs driver 580 or newer; on an older one NGX falls back by itself.
    Item { var: "VICTORY_RR_PRESET", label: "RAY RECONSTRUCTION MODEL", values: &[("", "DEFAULT"), ("f", "F (NEWEST)"), ("e", "E"), ("d", "D")], live: false },
    Item { var: "VICTORY_AMBIENT", label: "LIGHT ESTIMATE", values: &[("0.8", "0.8"), ("1", "1"), ("0.5", "0.5"), ("", "OFF")], live: false },
    Item { var: "VICTORY_SHADOW_LIFT", label: "GRAY SHADOW LIFT", values: &[("0", "0% (OFF)"), ("0.03", "10%"), ("0.06", "20%"), ("0.09", "30%"), ("0.12", "40%"), ("0.15", "50%"), ("0.18", "60%"), ("0.21", "70%"), ("0.24", "80%"), ("0.27", "90%"), ("0.3", "100% (MAX)")], live: true },
    Item { var: "VICTORY_PROBE_NEUTRAL", label: "NEUTRAL PROBE LIGHT", values: &[("0.3", "ON"), ("0", "OFF")], live: false },
    Item { var: "VICTORY_AMBIENT_SPECULAR", label: "REFLECTION ESTIMATE", values: ON_UNSET, live: false },
    Item { var: "VICTORY_AMBIENT_AIR", label: "FOG CAP", values: &[("1.5", "1.5"), ("1", "1"), ("2", "2"), ("", "NONE")], live: false },
    Item { var: "VICTORY_BVH_BUILDER", label: "RAY TRACING (SLOW, BROKEN)", values: UNSET_ON, live: false },
    // The same builder, with the title's seven calls of it through `victory_hle::modules::bvh_builder`: before each is
    // recorded, every structure's and scratch memory's length (the library's own prebuild size), the slot a build stores
    // its compacted size at and a copy's length by its mode are handed to this side. The structures are still built and
    // walked by the title's translated programs, in place in the layer's copies on the card. Still untested: no run of
    // fifteen minutes or at 21:9 or 32:9 yet (docs/fork-ray-tracing.md, "The native path").
    Item { var: "VICTORY_RT_NATIVE", label: "RAY TRACING NATIVE (UNTESTED)", values: UNSET_ON, live: false },
    // The title's walks asking the card's ray tracing cores (`crate::rt`, VICTORY_RT_HW): DXR structures built from the
    // title's own builder calls, and the walks it recognises bounded by an inline trace of them first. Needs RAY TRACING
    // NATIVE on and a card of ray tracing tier 1.1; without either the walks stay emulated. CHECK traces as BOUND ONLY does
    // but keeps the title's full walk, to count what the bound would have changed. BOUND ONLY is the bound as
    // ON first shipped it (the trace only says where the title's boxes begin), to measure ON against. CHECK GUIDED
    // counts as CHECK does, with the walks the card ends or guides beside the full walk, to prove they answer the same.
    // NATIVE has the card drive the lane walks (the title's own triangle test on the leaf handed over), NATIVE (CARD
    // TRIANGLE) answers that leaf from the card's own hit, and CHECK NATIVE runs the title's whole walk behind the driven
    // one and counts both.
    Item {
        var: "VICTORY_RT_HW",
        label: "RAY TRACING HARDWARE (RTX)",
        values: &[("", "OFF"), ("1", "ON"), ("bound", "BOUND ONLY"), ("check", "CHECK (SLOW)"), ("check-guided", "CHECK GUIDED (SLOW)"), ("native", "NATIVE"), ("native-card", "NATIVE (CARD TRIANGLE)"), ("check-native", "CHECK NATIVE (SLOW)")],
        live: false,
    },
    // The native modes' trace using the walk's own instance mask where one is recognised (`crate::rt`,
    // VICTORY_RT_HW_MASK). Only read in the native modes; unset, every instance is presented.
    Item { var: "VICTORY_RT_HW_MASK", label: "RAY TRACING NATIVE: WALK MASK", values: UNSET_ON, live: false },
    // The native modes finding the title's instance node of a candidate by a table of places made on the
    // card (`crate::rt`, VICTORY_RT_HW_PLACES). Only read in the native modes; unset, by the candidate's index.
    Item { var: "VICTORY_RT_HW_PLACES", label: "RAY TRACING NATIVE: INSTANCE PLACES", values: UNSET_ON, live: false },
    // Reflex by itself (`streamline::reflex`): its sleep and the frame's own markers. Needs DLSS or frame
    // generation on, which load Streamline.
    Item { var: "VICTORY_REFLEX", label: "REFLEX", values: &[("", "OFF"), ("on", "ON"), ("boost", "ON + BOOST")], live: false },
    // On unless "0": Reflex's sleep at the frame origin wait of a frame with no simulation to take (`streamline::frame_begins`).
    Item { var: "VICTORY_REFLEX_ORIGIN_SLEEP", label: "REFLEX SLEEP AT FRAME START", values: &[("", "ON"), ("0", "OFF")], live: false },
    // On unless "0": a file saved by an earlier version holds an empty value (its OFF) or "1",
    // and both start it on, so nobody keeps it off from before by accident (2026-11-27).
    Item { var: "VICTORY_WATER_LIGHT", label: "WATER LIGHT", values: &[("", "ON"), ("0", "OFF")], live: false },
    Item { var: "VICTORY_LEAVE_OUT", label: "FACE RELOCATION AND HEAT HAZE", values: &[("02384a60fda6f2d0,731a39171b568298", "LEFT OUT"), ("", "RUN (SLOWER, SMEARS)")], live: false },
    Item { var: "VICTORY_EARLY_DEPTH", label: "EARLY DEPTH TEST", values: ON_UNSET, live: false },
    Item { var: "VICTORY_WC_NO_BACK", label: "SKIP BIG COPY-BACKS", values: ON_UNSET, live: false },
    Item { var: "VICTORY_SOFT_VIEWS", label: "SOFT VIEWS (NO CUT FREEZES)", values: &[("copies", "ON"), ("", "OFF")], live: false },
    Item { var: "VICTORY_TEXTURE_NO_WAIT", label: "TEXTURE NO WAIT", values: ON_UNSET, live: false },
    // Before a draw of the title's bake (`draw::early_budgets`): the pass over every texture picked by
    // index, or only the bake's own sources (0).
    Item { var: "VICTORY_BAKE_TEXTURES_MS", label: "ALL TEXTURES BEFORE A BAKE", values: &[("", "ON (HITCHES)"), ("0", "OFF")], live: false },
    Item { var: "VICTORY_PAINTED_EVERY", label: "REPAINTED TEXTURES", values: &[("", "OFF"), ("1", "EVERY FRAME"), ("4", "EVERY 4 FRAMES")], live: false },
    Item { var: "VICTORY_RELAY", label: "RELAY (SPEED, TRIANGLES)", values: STAGES, live: false },
    Item { var: "VICTORY_CARD_STEPS", label: "CARD STEPS", values: STAGES, live: false },
    // The card steps' limit (`card_steps::most`): a submission that needs more is refused and waits for flights.
    // Raising it raises the card memory between them with it; values under 12288 are read as 12288.
    Item { var: "VICTORY_CARD_STEPS_MOST", label: "CARD STEPS MOST", values: &[("", "12288"), ("49152", "49152")], live: false },
    // For the refusal that carries most of the waiting (a copy at its place in a list writes what it reads):
    // READS does on the card the fills behind such a copy that read only what it writes; ORDER lets the copy stand
    // in the way only of what is behind it in the lists, and cuts the submission behind its list. Untested: READS
    // showed one character's skin as coloured noise in two runs before `placed_read_on_cpu` refused that case,
    // and ORDER's case never came up in the runs it was made in.
    Item { var: "VICTORY_PLACED_READS", label: "PLACED READS (UNTESTED)", values: UNSET_ON, live: false },
    Item { var: "VICTORY_PLACED_ORDER", label: "PLACED ORDER (UNTESTED)", values: UNSET_ON, live: false },
    // One refresh step per host copy between title writes, over the span of its ranges (`refresh_spans`).
    Item { var: "VICTORY_REFRESH_SPANS", label: "REFRESH SPANS", values: UNSET_ON, live: false },
    Item { var: "VICTORY_PLACED_FILLS", label: "CONSTANTS AFTER PLACED COPIES", values: UNSET_ON, live: false },
    Item { var: "VICTORY_NARROW_BARRIERS", label: "NARROW GPU BARRIERS", values: UNSET_ON, live: false },
    Item { var: "VICTORY_INDIRECT_BATCH", label: "INDIRECT BATCH", values: STAGES, live: false },
    // Lists' command allocators taken anew when 30 s old, idle pooled lists and spare scratch nobody took let go
    // (`crate::host::allocator_trim`; read once at start): for long sessions and PCs short of memory. Upstream's port of
    // skornuta's memory stack; the row stands in for Zeitad/VIctory-NVIDIA-MemoryStack's profile switch. On by
    // default, as `victory play` sets it; OFF saves it empty, which takes the launcher's setting back. The log's
    // `memory sample` line shows what it did.
    Item { var: "VICTORY_ALLOCATOR_TRIM", label: "TRIM LIST MEMORY (LONG PLAY)", values: ON_UNSET, live: false },
    // Draws bring their bound targets and depth to their states once per list epoch (`draw::targets_once`).
    Item { var: "VICTORY_TARGETS_ONCE", label: "TARGETS ONCE", values: UNSET_ON, live: false },
    Item { var: "VICTORY_CARD_BUFFERS_MIN_KB", label: "CARD COMPARES FROM (KB)", values: &[("64", "64"), ("1024", "1024")], live: false },
    Item { var: "VICTORY_PORT_CONSTANTS", label: "CONSTANTS HEAP IN PLACE", values: UNSET_ON, live: false },
    // THIN records the title's list calls on our threads: switches for it and for what goes with it.
    // Faces without skin come from the first start, before the pipelines are made, with THIN on or off
    // (PR 66: RTX 5070, 5070 Ti and 5080); on a Ryzen 5 9600X with an RTX 5080 THIN was the faster
    // (23.6 frames a second against 21.1, warm cache). Frame generation needs the line of submissions:
    // without THIN, ASYNC SUBMIT gives it.
    Item { var: "VICTORY_THIN", label: "THIN LISTS", values: ON_UNSET, live: false },
    Item { var: "VICTORY_JOIN_PARTS", label: "JOIN PARTS", values: &[("8", "8"), ("", "1 (OFF)")], live: false },
    Item { var: "VICTORY_ASYNC_SUBMIT", label: "ASYNC SUBMIT (FRAME GEN WITHOUT THIN)", values: UNSET_ON, live: false },
];
/// What the highlighted line does, in the three lines under the list (the more particular
/// notes, such as [`ABOUT_NO_DLSS`], go first). Every setting has one
/// (`every_line_says_what_it_does`).
fn about_item(var: &str) -> [&'static str; 3] {
    match var {
        "VICTORY_ADVISOR" => [
            "A LINE AT THE TOP SAYS WHAT HOLDS THE FRAME RATE BACK",
            "(THE CARD, THE CPU, SHADERS STILL BEING MADE) AND WHAT",
            "MAY HELP. F2 TURNS IT ON OR OFF WHILE YOU PLAY.",
        ],
        DLSS => [
            "NVIDIA DLSS: THE GAME DRAWS A SMALLER PICTURE AND DLSS",
            "UPSCALES IT. QUALITY LOOKS BEST, PERFORMANCE IS FASTER.",
            "NEEDS AN RTX CARD. OFF: THE PICTURE AS THE GAME DRAWS IT.",
        ],
        FRAMEGEN => [
            "ADDS FRAMES MADE BETWEEN THE GAME FRAMES: SMOOTHER",
            "MOTION, A LITTLE MORE DELAY ON YOUR INPUT. 2X SHOWS TWICE",
            "THE FRAMES. 3X AND MORE NEED AN RTX 50 CARD (OR A MOD).",
        ],
        "VICTORY_MENU_FG_TYPE" => [
            "WHICH FRAME GENERATION: DLSS ON RTX 40 AND LATER, OR",
            "AMD FSR 3 ON OLDER CARDS (2X ONLY). AUTO PICKS THE ONE",
            "YOUR CARD RUNS.",
        ],
        "VICTORY_MOVIE_GATE" => [
            "ON: FRAME GENERATION PAUSES WHILE THE GAME PLAYS A MOVIE.",
            "IN THE WORLD THE GAME WORKS ON A MOVIE NEARLY EVERY FRAME,",
            "SO ON MAY LEAVE FRAME GENERATION OFF THE WHOLE TIME.",
        ],
        "VICTORY_MENU_FPS" => [
            "THE MOST FRAMES A SECOND SHOWN. 30 IS WHAT THE GAME RUNS",
            "AT ON THE CONSOLE. A CAP KEEPS FRAMES EVEN AND THE CARD",
            "COOLER. NONE: AS MANY AS THE PC MAKES.",
        ],
        "VICTORY_FPS_LINE" => [
            "THE LINE AT THE TOP OF THE SCREEN WITH THE FRAME RATE,",
            "FRAMEGEN OUTPUT AND VRAM. DETAILED ADDS RAM AND TIMINGS.",
            "APPLIES LIVE.",
        ],
        "VICTORY_VK_FRAMEGEN" => [
            "NATIVE VULKAN FRAME GENERATION (OPTICAL FLOW + MOTION).",
            "2X OR 3X OUTPUT FPS. CHANGES LIVE AND RECREATES SWAPCHAIN.",
            "OFF: NATIVE FRAMES ONLY.",
        ],
        "VICTORY_VK_MVFG_MIN_FPS" => [
            "PAUSES VULKAN FRAMEGEN WHEN NATIVE FPS DROPS BELOW THIS",
            "LIMIT TO AVOID ARTIFACTS. OFF: ALWAYS GENERATE FRAMES.",
            "APPLIES LIVE.",
        ],
        "VICTORY_VK_SHARPEN" => [
            "NVIDIA IMAGE SCALING SHARPENING ON THE 3D SCENE BEFORE UI.",
            "HIGHER IS SHARPER. 0.35 IS RECOMMENDED WITH RENDER SCALE.",
            "OFF: NO SHARPENING PASS. APPLIES LIVE.",
        ],
        "VICTORY_RENDER_SCALE" => [
            "INTERNAL 3D RESOLUTION SCALE OF THE GAME. LOWER IS FASTER",
            "AND USES LESS VRAM. PAIR WITH VULKAN SHARPEN (NIS).",
            "APPLIES AT NEXT START.",
        ],
        "VICTORY_BVH_NO_HIT" => [
            "NATIVE VULKAN HARDWARE RAY TRACING (RTX CORES).",
            "OFF SKIPS RT TRAVERSAL FOR HIGHER FPS AND LOWER VRAM.",
            "APPLIES AT NEXT START.",
        ],
        "VICTORY_PANEL" => [
            "A PANEL OF NUMBERS: FRAME TIMES, CARD AND MEMORY USE,",
            "WHAT WAS SKIPPED OR IS WAITED FOR. F3 TURNS IT ON OR",
            "OFF WHILE YOU PLAY.",
        ],
        "VICTORY_STAGE_TIMES" => [
            "MILLISECONDS A FRAME BY STAGE IN THE TOP LEFT CORNER: THE",
            "SUBMIT THREAD AND ITS PARTS, WAITS FOR THE CARD, CARD TIME,",
            "LIST THREADS, RAY TRACING. FULL SHOWS EVERY ROW. LIVE.",
        ],
        "VICTORY_FULLSCREEN" => [
            "ON: THE GAME FILLS THE SCREEN IN A WINDOW WITH NO BORDER.",
            "OFF: A NORMAL WINDOW YOU CAN MOVE AND RESIZE.",
            "",
        ],
        "VICTORY_CONTROLS" => [
            "AUTO: CONTROLLER PROMPTS, KEYBOARD ONES WHEN MOUSE AND",
            "KEYBOARD IS ON. GAMEPAD, DUALSENSE: CONTROLLERS ONLY.",
            "KEYBOARD: THE GAME ALWAYS SEES THE KEYBOARD AND MOUSE.",
        ],
        "VICTORY_MOUSE_CAPTURE" => [
            "ON: THE MOUSE STAYS IN THE GAME WINDOW AND ITS POINTER",
            "IS HIDDEN WHILE YOU PLAY. OFF: THE POINTER STAYS FREE.",
            "",
        ],
        "VICTORY_MNK" => [
            "ON: PLAY WITH A KEYBOARD AND MOUSE (THE KEYS ARE IN KEY",
            "BINDINGS), AND THE GAME SHOWS KEYBOARD PROMPTS.",
            "OFF: CONTROLLERS ONLY, WITH CONTROLLER PROMPTS.",
        ],
        BINDS_PAGE => [
            "ENTER OPENS THE LIST OF ACTIONS AND THEIR KEYS, TO PUT",
            "ANOTHER KEY OR MOUSE BUTTON ON ONE. NEEDS MOUSE AND",
            "KEYBOARD ON.",
        ],
        "VICTORY_VEHICLE_AUTO_CENTER" => [
            "ON: THE GAME SWINGS THE CAMERA BACK BEHIND A VEHICLE",
            "YOU DRIVE. OFF: THE CAMERA STAYS WHERE YOU TURNED IT.",
            "",
        ],
        "VICTORY_IME_ENGLISH" => [
            "ON: AN ENGLISH KEYBOARD LAYOUT IS USED IN THE GAME",
            "WINDOW, SO ANOTHER LANGUAGE INPUT DOES NOT TAKE THE KEYS.",
            "",
        ],
        ADAPTER => [
            "WHICH GRAPHICS CARD RUNS THE GAME, ON A PC WITH MORE",
            "THAN ONE. AUTO LETS WINDOWS AND THE GAME PICK.",
            "",
        ],
        "VICTORY_MENU_CONSOLE" => [
            "WHICH CONSOLE THE GAME RUNS AS. SERIES X: MORE DETAIL AT",
            "A BIGGER SIZE. SERIES S: LESS DETAIL, SMALLER, FASTER ON",
            "SMALLER CARDS.",
        ],
        X_RES => [
            "THE SIZE THE GAME DRAWS AT AS A SERIES X. SMALLER IS",
            "FASTER. 1080P TO 1440P: DRAWN AT 1080P, SHOWN AT 1440P.",
            "",
        ],
        S_RES => ABOUT_S_RES,
        "VICTORY_DLSS_PRESET" => [
            "THE DLSS MODEL THAT UPSCALES. DEFAULT: THE ONE THE GAME",
            "SHIPS WITH. AUTO: WHAT NVIDIA ADVISES FOR THE DLSS MODE.",
            "OR PICK ONE YOURSELF.",
        ],
        "VICTORY_AMBIENT" => [
            "LIGHT FOR PLACES THE GAME LIGHTS WITH ITS RAY TRACING,",
            "MADE WITHOUT IT. HIGHER IS BRIGHTER IN SHADE.",
            "OFF: NONE, SO ROOMS AND SHADOWS ARE DARKER.",
        ],
        "VICTORY_PROBE_NEUTRAL" => [
            "ON: PLAIN GRAY LIGHT WHERE THE LIGHT ESTIMATE HAS NONE,",
            "IN PLACE OF A COLOURED CAST. NO EFFECT WITH RAY TRACING",
            "ON OR LIGHT ESTIMATE OFF.",
        ],
        "VICTORY_AMBIENT_SPECULAR" => [
            "ON: REFLECTIONS GET A STAND-IN FOR WHAT THEY WOULD SHOW,",
            "IN PLACE OF THE SKY. IT CAN TAKE ODD COLOURS: OFF IF",
            "REFLECTIONS LOOK WRONG.",
        ],
        "VICTORY_AMBIENT_AIR" => [
            "THE MOST LIGHT THE FOG AND HAZE MAY HAVE. LOWER KEEPS",
            "FOG FROM GLOWING TOO BRIGHT. NONE: AS THE GAME MAKES IT.",
            "",
        ],
        "VICTORY_BVH_BUILDER" => [
            "THE RAY TRACING OF THE GAME: LIGHT, SHADOWS, REFLECTIONS.",
            "LOOKS BEST, BUT SLOWER, AND IT NEEDS MORE CARD MEMORY.",
            "OFF: LIGHT ESTIMATE STANDS IN.",
        ],
        "VICTORY_WATER_LIGHT" => [
            "ON: THE WATER GETS THE LIGHT OF ITS OWN DEPTH. OFF: THE",
            "WATER IS DARKER AND BLUER, A LITTLE FASTER.",
            "",
        ],
        "VICTORY_LEAVE_OUT" => [
            "LEFT OUT: TWO STEPS OF THE GAME ARE SKIPPED, THE FACE",
            "RELOCATION AND THE HEAT HAZE. FASTER, AND THEY BROKE THE",
            "PICTURE ON SOME CARDS. RUN: THE GAME DOES BOTH.",
        ],
        "VICTORY_EARLY_DEPTH" => [
            "ON: PIXELS HIDDEN BEHIND OTHERS ARE DROPPED BEFORE THEY",
            "ARE COLOURED, AS ON THE CONSOLE. FASTER. OFF IS FOR",
            "TESTS.",
        ],
        "VICTORY_WC_NO_BACK" => [
            "ON: WHAT SHADERS WRITE INTO BIG BUFFERS STAYS ON THE",
            "CARD, NOT COPIED BACK TO THE PC EACH FRAME. FASTER.",
            "OFF ONLY TO TEST A MISSING PART OF THE PICTURE.",
        ],
        "VICTORY_SOFT_VIEWS" => [
            "ON: MEMORY THE GAME MAPS TWICE IS KEPT AS COPIES, NOT",
            "AS WINDOWS VIEWS, WHICH FROZE THE GAME AT CUTS.",
            "",
        ],
        "VICTORY_TEXTURE_NO_WAIT" => [
            "ON: A TEXTURE STILL LOADING IS SHOWN WITH WHAT IS THERE,",
            "NOT WAITED FOR. FEWER STALLS, A BLURRY TEXTURE FOR A",
            "MOMENT.",
        ],
        "VICTORY_PAINTED_EVERY" => [
            "TEXTURES THE GAME PAINTS AGAIN WITHOUT SAYING SO ARE",
            "LOOKED AT THIS OFTEN. OFTENER SHOWS CHANGES SOONER,",
            "BUT COSTS TIME. OFF: THE USUAL CHECKS.",
        ],
        "VICTORY_RELAY" => [
            "SENDS THE DRAWING OF THE GAME TO THE CARD FROM A THREAD",
            "OF OURS. HIGHER STAGES ARE FASTER, AND MAY SHOW BROKEN",
            "TRIANGLES ON SOME PCS: LOWER IT IF THEY DO.",
        ],
        "VICTORY_CARD_STEPS" => [
            "STEPS THAT WAITED FOR THE CARD ON THE CPU ARE DONE ON THE",
            "CARD IN ORDER. HIGHER STAGES ARE FASTER: LOWER IT IF",
            "THE PICTURE BREAKS.",
        ],
        "VICTORY_PLACED_FILLS" => [
            "ON: A FILL THAT READS WHAT A COPY JUST WROTE TAKES IT",
            "FROM THE CARD, NOT AFTER A WAIT. FASTER ON SOME PCS.",
            "",
        ],
        "VICTORY_NARROW_BARRIERS" => [
            "ON: THE WAITS BETWEEN GPU WORK COVER ONLY WHAT IS USED,",
            "NOT EVERYTHING. CAN BE FASTER. A TEST: OFF IF THE",
            "PICTURE BREAKS.",
        ],
        "VICTORY_INDIRECT_BATCH" => [
            "DRAWS THE GAME HAS THE CARD WORK OUT ARE SENT IN BATCHES.",
            "HIGHER STAGES BATCH MORE: FASTER. LOWER IT IF PARTS OF",
            "THE PICTURE GO MISSING.",
        ],
        "VICTORY_CARD_BUFFERS_MIN_KB" => [
            "THE SMALLEST GAME BUFFER CHECKED FOR CHANGES ON THE CARD",
            "IN PLACE OF THE CPU. 64 CHECKS MORE OF THEM THERE: LESS",
            "CPU TIME, MORE CARD MEMORY.",
        ],
        "VICTORY_PORT_CONSTANTS" => [
            "ON: THE SMALL GRAPHICS HEAP OF THE GAME LIVES IN CARD",
            "MEMORY IN PLACE, NOT AS COPIES. A TEST: OFF IF THE",
            "PICTURE BREAKS.",
        ],
        "VICTORY_THIN" => [
            "ON: THE DRAWING CALLS OF THE GAME ARE RECORDED ON OUR",
            "THREADS. USUALLY FASTER. FRAME GENERATION NEEDS IT, OR",
            "ASYNC SUBMIT.",
        ],
        "VICTORY_JOIN_PARTS" => [
            "HOW MANY PARTS OF THE GAME WORK ARE SENT TO THE CARD AS",
            "ONE. 8 SENDS FEWER, BIGGER PIECES: LESS CPU TIME.",
            "",
        ],
        "VICTORY_ASYNC_SUBMIT" => [
            "ON: WORK FOR THE CARD IS SENT FROM A THREAD OF OURS, IN",
            "ORDER. LETS FRAME GENERATION RUN WITH THIN LISTS OFF.",
            "",
        ],
        MFG => ABOUT_MFG,
        FORCE_MFG => ABOUT_FORCE_MFG,
        "VICTORY_SHADOW_LIFT" => ABOUT_SHADOW_LIFT,
        // This fork's rows.
        "VICTORY_UI_LETTERBOX" => [
            "WITH A 21:9 OR 32:9 PICTURE: THE MENUS AND THE HUD STAY",
            "16:9 IN THE MIDDLE, OR STRETCH ACROSS THE WHOLE WIDTH.",
            "",
        ],
        "VICTORY_DLSS_RR" => [
            "DLSS RAY RECONSTRUCTION CLEANS THE RAY TRACED LIGHT WHILE",
            "IT UPSCALES. NEEDS DLSS ON. ITS TWO FILES ARE FETCHED AT",
            "THE NEXT START.",
        ],
        "VICTORY_DLSS_NR" => [
            "DLSS NEURAL RENDERING: THE PLUGIN IS ASKED FOR AND ITS",
            "FILES ARE CHECKED. NOTHING IS DRAWN BY IT YET: NVIDIA HAS",
            "NOT MADE ITS OPTIONS PUBLIC. NEEDS DLSS ON.",
        ],
        "VICTORY_RR_PRESET" => [
            "THE MODEL RAY RECONSTRUCTION RUNS. F IS THE NEWEST AND",
            "NEEDS DRIVER 580 OR NEWER. DEFAULT: AS NVIDIA PICKS.",
            "",
        ],
        "VICTORY_RT_HW" => [
            "RAY TRACING ON THE RTX CARD CORES: THE WALKS THE GAME ASKS",
            "FOR GO TO THE CARD. NEEDS RAY TRACING NATIVE ON. NATIVE",
            "LETS THE CARD DRIVE THEM. THE CHECK MODES ARE SLOW.",
        ],
        "VICTORY_RT_HW_PLACES" => [
            "THE NATIVE MODES FIND THE INSTANCE OF A HIT BY A TABLE MADE",
            "ON THE CARD, FOR INSTANCES KEPT OUT OF ORDER. NEEDS A NATIVE",
            "HARDWARE MODE. LEAVE IT OFF UNLESS CHECK NATIVE ASKS FOR IT.",
        ],
        "VICTORY_RT_HW_MASK" => [
            "THE NATIVE MODES SKIP THE INSTANCES THE WALK ITSELF WOULD",
            "SKIP BY ITS MASK. NEEDS A NATIVE HARDWARE MODE. IF CHECK",
            "NATIVE COUNTS A MASK WRONG, LEAVE IT OFF.",
        ],
        "VICTORY_RT_NATIVE" => [
            "RAY TRACING BUILT AND WALKED ON THE CARD AS THE GAME ASKS.",
            "ON: MORE LIGHT AND REFLECTIONS, A LOWER FRAME RATE.",
            "UNTESTED IN LONG RUNS AND ON WIDE PICTURES.",
        ],
        "VICTORY_REFLEX" => [
            "NVIDIA REFLEX: LESS DELAY BETWEEN YOUR INPUT AND THE",
            "PICTURE. BOOST KEEPS THE CARD CLOCKED UP. NEEDS DLSS OR",
            "FRAME GENERATION ON.",
        ],
        "VICTORY_REFLEX_ORIGIN_SLEEP" => [
            "THE REFLEX WAIT BEFORE A FRAME THAT TAKES NO INPUT. OFF: THE",
            "FRAME STARTS AT ONCE. THE MARKERS STAY AND NOTHING DRAWN",
            "CHANGES. NEEDS REFLEX ON.",
        ],
        "VICTORY_BAKE_TEXTURES_MS" => [
            "BEFORE THE GAME BAKES A PICTURE OF ITS OWN, ON BRINGS",
            "EVERY TEXTURE UP TO DATE FIRST (RIGHT, WITH HITCHES).",
            "OFF: ONLY THE TEXTURES THE BAKE READS.",
        ],
        "VICTORY_CARD_STEPS_MOST" => [
            "THE MOST STEPS DONE ON THE CARD FOR ONE SUBMISSION. MORE",
            "WAITS LESS AND USES MORE CARD MEMORY.",
            "",
        ],
        "VICTORY_PLACED_READS" => [
            "FILLS BEHIND A COPY AT ITS PLACE ARE DONE ON THE CARD WHEN",
            "THEY READ ONLY WHAT IT WRITES. UNTESTED: IT ONCE SHOWED",
            "A CHARACTER AS COLOURED NOISE.",
        ],
        "VICTORY_PLACED_ORDER" => [
            "A COPY AT ITS PLACE HOLDS UP ONLY WHAT COMES AFTER IT, AND",
            "THE SUBMISSION IS CUT BEHIND ITS LIST. UNTESTED.",
            "",
        ],
        "VICTORY_REFRESH_SPANS" => [
            "ONE REFRESH PER HOST COPY BETWEEN THE GAME WRITES, OVER ALL",
            "OF ITS RANGES, IN PLACE OF ONE FOR EACH RANGE.",
            "",
        ],
        "VICTORY_ALLOCATOR_TRIM" => [
            "LISTS TAKE NEW MEMORY FOR THEIR COMMANDS ONCE THE OLD IS 30",
            "SECONDS OLD, AND IDLE LISTS AND SPARES ARE LET GO. FOR",
            "LONG PLAY AND PCS SHORT OF MEMORY.",
        ],
        "VICTORY_TARGETS_ONCE" => [
            "DRAWS BRING THEIR TARGETS AND DEPTH TO THE RIGHT STATE",
            "ONCE PER LIST, NOT AT EVERY DRAW.",
            "",
        ],
        _ => [""; 3],
    }
}

/// What the action lines without a note of their own do.
const ABOUT_SAVE_RESTART: [&str; 3] = [
    "SAVES THESE SETTINGS AND STARTS THE GAME AGAIN WITH THEM.",
    "PROGRESS SINCE YOUR LAST GAME SAVE IS LOST.",
    "",
];
const ABOUT_SAVE_NEXT: [&str; 3] = [
    "SAVES THESE SETTINGS FOR THE NEXT START. EACH CHANGE IS",
    "SAVED AS YOU MAKE IT TOO: THIS ONLY MAKES SURE.",
    "",
];
const ABOUT_RESET: [&str; 3] = [
    "DELETES YOUR SAVED SETTINGS: THE LAUNCHER DEFAULTS COME",
    "BACK AT THE NEXT START. YOUR GAME SAVES ARE KEPT.",
    "",
];
const ABOUT_CLOSE: [&str; 3] = [
    "CLOSES THIS MENU. CHANGES ARE SAVED AS YOU MAKE THEM.",
    "",
    "",
];
/// The lines after the settings.
const ACTIONS: [&str; 8] = [
    "SAVE AND RESTART NOW",
    "SAVE FOR NEXT START",
    "PRELOAD SHADERS (RESTARTS THE GAME)",
    "CLEAR SHADER CACHE (RESTARTS THE GAME)",
    "RESET ALL TO PLAY DEFAULTS",
    "EXPORT SAVE (TO SAVES IN THE GAME FOLDER)",
    "IMPORT SAVE (PICK FROM SAVES)",
    "CLOSE",
];
/// The line under MOUSE AND KEYBOARD that opens the list of key bindings ([`binds`]):
/// a setting of one value, never saved.
/// The row that opens the mouse-and-keyboard bindings page (`binds`); the
/// stand-in pad's own keys are [`BINDS`]' rows.
const BINDS_PAGE: &str = "VICTORY_MENU_KEY_BINDINGS";
const BINDS_TITLE: &str = "KEY BINDINGS                      ESC GOES BACK";
const BINDS_HELP: &str = "UP/DOWN PICK  ENTER, THEN A KEY OR MOUSE BUTTON";
const BINDS_BACK: &str = "BACK TO THE SETTINGS";
const BINDS_OFF: &str = "TURN ON MOUSE AND KEYBOARD AND RESTART FIRST";
const ABOUT_BINDS: [&str; 3] = [
    "THE KEY OR MOUSE BUTTON PRESSED REPLACES THE LINE KEYS.",
    "ESC CANCELS. LEFT/RIGHT CHANGES THE SENSITIVITY.",
    "SAVED TO BINDINGS.INI AND USED AT ONCE.",
];

/// What the start a restart asks for does before the game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Then {
    /// Nothing: the game at once.
    Play,
    /// Makes every shader first (`VICTORY_PRELOAD=1`, for that start alone).
    Preload,
    /// Deletes the shaders and pipelines made so far first (`VICTORY_CLEAR_SHADERS=1`, for that
    /// start alone).
    ClearShaders,
}

impl Then {
    /// The PowerShell that sets the start's variable, before the launcher's command.
    fn switch(self) -> &'static str {
        match self {
            Then::Play => "",
            Then::Preload => "$env:VICTORY_PRELOAD='1'; ",
            Then::ClearShaders => "$env:VICTORY_CLEAR_SHADERS='1'; ",
        }
    }
}

fn get(var: &str) -> String {
    std::env::var(var).unwrap_or_default()
}

/// Where the menu saves: the file `VICTORY_MENU_FILE` names (`victory play` sets it); else,
/// however the game was started (a script, another launcher), the one `victory play` reads at
/// every start, `victory-settings.txt` in `VICTORY_HOME` or `%LOCALAPPDATA%\victory`.
fn settings_file() -> Option<std::path::PathBuf> {
    let set = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    set("VICTORY_MENU_FILE")
        .or_else(|| set("VICTORY_HOME").map(|home| home.join("victory-settings.txt")))
        .or_else(|| set("LOCALAPPDATA").map(|base| base.join("victory").join("victory-settings.txt")))
}

/// The first start of a new victory.exe: the seconds it plays before it starts
/// again by itself (`VICTORY_WARMUP_RESTART`, set by the launcher while the exe
/// has no mark under `%LOCALAPPDATA%\victory\warmed`). On the RTX 5070, every
/// new build's first run stayed at a flat 14 fps (Present ~40 ms) for as long as
/// it ran, and every later run was normal (27-29 fps), even after a first run of
/// 45 seconds; a copy of an exe already run was fast at once (2026-11-27). Likely
/// the driver's cache of the program; not ours to fix, so it is run through once.
/// Draws in a frame from which the warm-up's time counts: the game's scenes
/// (loading into the world: about 300, in the world: thousands), not its
/// title screen and menus (about 10).
const SCENE_DRAWS: u64 = 100;

pub(crate) fn warmup_seconds() -> Option<u64> {
    get("VICTORY_WARMUP_RESTART").parse().ok().filter(|s| *s > 0)
}

/// Marks this victory.exe as warmed up, whether it went down. Only a
/// written mark can end the warm-up: the launcher arms a new one whenever
/// none exists (`apps/victory/src/play.rs`, `warmup_mark`), so the write's
/// result is what decides whether the restart is safe to do.
fn mark_written(mark: &std::path::Path) -> bool {
    if let Some(dir) = mark.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    std::fs::write(mark, "this victory.exe was warmed up (its first start, then a restart)\r\n").is_ok()
}

/// The start's notice lines for the warm-up start ([`warmup_seconds`]).
pub(crate) fn warmup_notice(seconds: u64) -> Vec<String> {
    vec![
        "FIRST START OF THIS VERSION: A ONE-TIME WARM-UP".to_owned(),
        format!("THE GAME RESTARTS BY ITSELF {seconds} SECONDS AFTER IT"),
        "LOADS INTO THE GAME (PRESS A AT THE TITLE SCREEN)".to_owned(),
        "THIS HAPPENS ONCE PER NEW VERSION, AND IS NEEDED:".to_owned(),
        "WITHOUT IT THE FIRST RUN STAYS AT ABOUT 14 FPS".to_owned(),
        String::new(),
    ]
}

/// Starts `command_line` in a console window of its own, with that console's input and output.
/// (`std::process::Command` always hands its child this process's standard handles: the restarted
/// launcher then wrote into the old launcher's pipe and log, not its own window, and kept the old
/// launcher waiting on that pipe.)
fn new_console(command_line: &str, cwd: Option<&std::ffi::OsStr>) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{CREATE_NEW_CONSOLE, CreateProcessW, PROCESS_INFORMATION, STARTUPINFOW};
    let mut line: Vec<u16> = command_line.encode_utf16().chain(Some(0)).collect();
    let cwd = cwd.map(|p| p.encode_wide().chain(Some(0)).collect::<Vec<_>>());
    // SAFETY: plain structs, zero is their empty value.
    let mut startup: STARTUPINFOW = unsafe { std::mem::zeroed() };
    startup.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
    let mut process: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: `line` is a writable, terminated UTF-16 string; no handles inherited; this
    // process's environment. The optional directory stays alive through the call.
    let made = unsafe {
        CreateProcessW(
            std::ptr::null(),
            line.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            0,
            CREATE_NEW_CONSOLE,
            std::ptr::null(),
            cwd.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
            &startup,
            &mut process,
        )
    };
    if made == 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: the two handles CreateProcessW gave, closed once.
    unsafe {
        CloseHandle(process.hThread);
        CloseHandle(process.hProcess);
    }
    Ok(())
}

/// Whether a change of `item` shows at once. Frame generation does when this run started with
/// it ready (the launcher asks for that whenever Streamline is there).
fn live(item: &Item) -> bool {
    item.live || (item.var == "VICTORY_MENU_FRAMEGEN" && crate::streamline::framegen_live())
}

/// Top FPS line display modes (`VICTORY_FPS_LINE`).
const FPS_LINE_OFF: u8 = 0;
const FPS_LINE_COMPACT: u8 = 1;
const FPS_LINE_DETAILED: u8 = 2;

fn parse_fps_line_mode(raw: Option<&str>) -> u8 {
    let Some(v) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return FPS_LINE_COMPACT;
    };
    if matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no") {
        FPS_LINE_OFF
    } else if matches!(v.to_ascii_lowercase().as_str(), "2" | "detailed" | "full") {
        FPS_LINE_DETAILED
    } else {
        FPS_LINE_COMPACT
    }
}

/// Top frame-rate line mode while the menu is closed (`0=OFF`, `1=COMPACT`, `2=DETAILED`).
fn fps_line_on() -> &'static AtomicU8 {
    static MODE: OnceLock<AtomicU8> = OnceLock::new();
    MODE.get_or_init(|| {
        AtomicU8::new(parse_fps_line_mode(
            std::env::var("VICTORY_FPS_LINE").ok().as_deref(),
        ))
    })
}

/// MVFG output FPS in tenths (published by `vk_hud::VkFrameMeter` every 0.5 s).
pub(crate) static VK_HUD_OUT_FPS_TENTHS: AtomicU32 = AtomicU32::new(0);
/// MVFG window backend tag (`0=off`, `1=ofa`, `2=cmp`, `3=bypass`).
const VK_MVFG_STATE_OFF: u8 = 0;
const VK_MVFG_STATE_OFA: u8 = 1;
const VK_MVFG_STATE_CMP: u8 = 2;
const VK_MVFG_STATE_BYPASS: u8 = 3;
static VK_HUD_MVFG_STATE: AtomicU8 = AtomicU8::new(VK_MVFG_STATE_OFF);
static VK_HUD_REC_MS_TENTHS: AtomicU32 = AtomicU32::new(0);
static VK_HUD_WSYNC_MS_TENTHS: AtomicU32 = AtomicU32::new(0);
static VK_HUD_WAIT_MS_TENTHS: AtomicU32 = AtomicU32::new(0);
static VK_HUD_RAM_TENTHS_GB: AtomicU32 = AtomicU32::new(0);
static VK_HUD_LAST_RECORD_US: AtomicU32 = AtomicU32::new(0);

/// Publishes one 0.5 s rolling window of Vulkan HUD summary metrics (called by `vk_hud`).
#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn publish_vk_hud_metrics(
    out_fps_tenths: u32,
    mvfg_state: u8,
    rec_ms_tenths: u32,
    wsync_ms_tenths: u32,
    wait_ms_tenths: u32,
    ram_tenths_gb: u32,
) {
    VK_HUD_OUT_FPS_TENTHS.store(out_fps_tenths, Ordering::Relaxed);
    VK_HUD_MVFG_STATE.store(mvfg_state, Ordering::Relaxed);
    VK_HUD_REC_MS_TENTHS.store(rec_ms_tenths, Ordering::Relaxed);
    VK_HUD_WSYNC_MS_TENTHS.store(wsync_ms_tenths, Ordering::Relaxed);
    VK_HUD_WAIT_MS_TENTHS.store(wait_ms_tenths, Ordering::Relaxed);
    VK_HUD_RAM_TENTHS_GB.store(ram_tenths_gb, Ordering::Relaxed);
}

#[cfg(feature = "vulkan")]
pub(crate) fn set_vk_hud_last_record_us(us: u32) {
    VK_HUD_LAST_RECORD_US.store(us, Ordering::Relaxed);
}

pub(super) fn vk_hud_last_record_us() -> u32 {
    VK_HUD_LAST_RECORD_US.load(Ordering::Relaxed)
}

/// The height in pixels of the frame-rate line's box in the top left corner as the last
/// [`Menu::draw`] copied it (0: none), on the thread that presents: the stage times
/// (`stage_times.rs`) go under it.
static CORNER_HIGH: AtomicU32 = AtomicU32::new(0);

/// [`CORNER_HIGH`] as of the last draw.
pub(super) fn corner_high() -> u32 {
    CORNER_HIGH.load(Ordering::Relaxed)
}

/// Formats the Vulkan native top FPS line (`mode` = `1` compact or `2` detailed).
/// Every output line is guaranteed `<= COLUMNS` (60) chars using only valid `font::glyph` chars.
#[allow(clippy::too_many_arguments)]
fn format_vk_fps_line(
    mode: u8,
    fps: f64,
    out_fps: f64,
    mvfg_mode: crate::vk_mvfg::MvfgMode,
    mvfg_state: u8,
    gate_active: bool,
    vram_used_bytes: u64,
    vram_budget_bytes: u64,
    ram_gb: f64,
    rec_ms: f64,
    wsync_ms: f64,
    wait_ms: f64,
    pso_pending: u64,
    loading: &str,
) -> String {
    let fps = fps.clamp(0.1, 999.9);
    let frame_ms = (1e3 / fps).clamp(0.1, 999.9);
    let gb = |b: u64| (b as f64 / (1u64 << 30) as f64).clamp(0.0, 99.9);
    let vram_suffix = if vram_budget_bytes > 0 {
        format!("  VRAM {:.1}/{:.1}G", gb(vram_used_bytes), gb(vram_budget_bytes))
    } else if vram_used_bytes > 0 {
        format!("  VRAM {:.1}G", gb(vram_used_bytes))
    } else {
        String::new()
    };
    let line1 = match mvfg_mode {
        crate::vk_mvfg::MvfgMode::Off => {
            format!("FPS: {fps:.1} ({frame_ms:.1} MS){vram_suffix}")
        }
        m => {
            let mult = m.multiplier();
            if gate_active || mvfg_state == VK_MVFG_STATE_BYPASS {
                format!("FPS: {fps:.1} (BYPASS {mult}X){vram_suffix}")
            } else {
                let backend = match mvfg_state {
                    VK_MVFG_STATE_OFA => "OFA",
                    VK_MVFG_STATE_CMP | _ => "CMP",
                };
                let out = if out_fps > 0.0 {
                    out_fps.clamp(0.1, 999.9)
                } else {
                    (fps * f64::from(mult)).clamp(0.1, 999.9)
                };
                format!("FPS: {fps:.1} ({out:.1} OUT {mult}X {backend}){vram_suffix}")
            }
        }
    };
    let mut out: String = line1.chars().take(COLUMNS as usize).collect();
    if mode >= FPS_LINE_DETAILED {
        let line2 = format!(
            "RAM {:.1}G  REC {:.1}  WSYNC {:.1}  WAIT {:.1} MS",
            ram_gb.clamp(0.0, 999.9),
            rec_ms.clamp(0.0, 999.9),
            wsync_ms.clamp(0.0, 999.9),
            wait_ms.clamp(0.0, 999.9),
        );
        out.push('\n');
        out.extend(line2.chars().take(COLUMNS as usize));
    }
    if pso_pending > 0 {
        out.push_str(&format!("\nSHADERS: {pso_pending}"));
    }
    out.push_str(loading);
    out
}

/// That line: the frames rendered a second and, while frame generation shows more, those shown.
/// It also carries the loading lines (`crate::loading`).
fn fps_line() -> Option<String> {
    let mode = fps_line_on().load(Ordering::Relaxed);
    if mode == FPS_LINE_OFF {
        return None;
    }
    // The stats panel has that corner (F3), and says the same.
    if super::panel::shown().load(Ordering::Relaxed) {
        return None;
    }
    let fps = f64::from(super::METER_FPS_TENTHS.load(Ordering::Relaxed)) / 10.0;
    if fps <= 0.0 {
        return None;
    }
    if crate::vulkan_bridge::bypass_d3d12() {
        let snap = crate::vulkan_bridge::hud_telemetry_snapshot();
        let out_fps = f64::from(VK_HUD_OUT_FPS_TENTHS.load(Ordering::Relaxed)) / 10.0;
        let mvfg_state = VK_HUD_MVFG_STATE.load(Ordering::Relaxed);
        let rec_ms = f64::from(VK_HUD_REC_MS_TENTHS.load(Ordering::Relaxed)) / 10.0;
        let wsync_ms = f64::from(VK_HUD_WSYNC_MS_TENTHS.load(Ordering::Relaxed)) / 10.0;
        let wait_ms = f64::from(VK_HUD_WAIT_MS_TENTHS.load(Ordering::Relaxed)) / 10.0;
        let ram_gb = f64::from(VK_HUD_RAM_TENTHS_GB.load(Ordering::Relaxed)) / 10.0;
        let (mvfg_mode, gate_active, vram_used, vram_budget, pso_pending) = match snap {
            Some(s) => (
                s.mvfg.mode,
                s.mvfg.gate_active,
                s.vram_used_bytes,
                s.vram_budget_bytes,
                s.pso_slow_pending,
            ),
            None => (
                crate::vk_mvfg::active_mode(),
                false,
                0,
                0,
                crate::pipeline::making(),
            ),
        };
        let loading = crate::loading::lines();
        return Some(format_vk_fps_line(
            mode,
            fps,
            out_fps,
            mvfg_mode,
            mvfg_state,
            gate_active,
            vram_used,
            vram_budget,
            ram_gb,
            rec_ms,
            wsync_ms,
            wait_ms,
            pso_pending,
            &loading,
        ));
    }
    let mut line = match crate::streamline::shown_per_frame() {
        1 => format!("FPS: {fps:.1}"),
        per => format!("FPS: {fps:.1}  FG: {:.1}", fps * f64::from(per)),
    };
    // a second line under it while host pipelines are still being made:
    // draws that need one are dropped until it is, so a dark or patchy
    // picture with this count up is the cache warming, not a fault (run 10:
    // 600 queued at world entry after a translator change, a black screen
    // for about a minute).
    let making = crate::pipeline::making();
    if making > 0 {
        line.push_str(&format!("\nSHADERS: {making}"));
    }
    // then what the title is loading or streaming, one line each and only
    // while its number is not zero (taken once a second by the meter, so this
    // is four atomic loads): directstorage rate and queue, textures waiting
    // for upload, uploads in flight. they are part of this line, so
    // VICTORY_FPS_LINE=0 and the stats panel hide them with it.
    line.push_str(&crate::loading::lines());
    Some(line)
}

/// The index of `value` among the item's values (an unknown value: shown as
/// itself, at the end).
fn index_of(item: &Item, value: &str) -> Option<usize> {
    if value.is_empty()
        && matches!(
            item.var,
            "VICTORY_SHADOW_LIFT"
                | "VICTORY_FPS_LINE"
                | "VICTORY_VK_FRAMEGEN"
                | "VICTORY_VK_MVFG_MIN_FPS"
                | "VICTORY_VK_SHARPEN"
                | "VICTORY_RENDER_SCALE"
                | "VICTORY_BVH_NO_HIT"
        )
    {
        return Some(0);
    }
    item.values().iter().position(|(v, _)| *v == value)
}

/// The menu waits for a key to give a control of the stand-in pad: the key
/// thread then also reports every key pressed, as `CAPTURED | vk`.
static CAPTURE: AtomicBool = AtomicBool::new(false);
/// Marks a key in the pressed list as one seen while [`CAPTURE`] was set.
const CAPTURED: u16 = 0x100;
/// What the menu shows for `value`: its label, an unknown value as itself,
/// and a value the launcher did not set (a start without play.ps1) as
/// "NOT SET" rather than a blank.
fn shown_value(item: &Item, value: &str) -> String {
    match index_of(item, value) {
        Some(i) => item.values()[i].1.to_owned(),
        None if value.is_empty() => "NOT SET".to_owned(),
        None => value.to_ascii_uppercase(),
    }
}

#[derive(Clone, Copy)]
enum MenuKey {
    Keyboard(u16),
    Pad(u16),
}

static MENU_KEYS: Mutex<Vec<MenuKey>> = Mutex::new(Vec::new());

// A toggle stays pending until the frame has applied it or focus loss cancels it.
// The input sampler can run many times before a single presented frame.
static PAD_TOGGLES: AtomicUsize = AtomicUsize::new(0);
// Invalidate pad events even if a frame has already taken them out of the queue.
static PAD_GENERATION: AtomicUsize = AtomicUsize::new(0);

/// Whether F1 is open, and whether a controller toggle is queued or being processed.
pub fn settings_pad_capture() -> (bool, bool) {
    let pending = PAD_TOGGLES.load(Ordering::Acquire) != 0;
    (crate::SETTINGS_MENU_OPEN.load(Ordering::Relaxed), pending)
}

/// Queue a controller action from GameInput's pad sampler. When the pad loses
/// focus or disconnects, cancel its unconsumed actions. Keyboard events retain
/// their original order in both cases.
pub fn settings_pad_key(key: Option<u16>) {
    let mut keys = MENU_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    match key {
        Some(vk) => {
            if vk == VK_F1 {
                PAD_TOGGLES.fetch_add(1, Ordering::Relaxed);
            }
            keys.push(MenuKey::Pad(vk));
        }
        None => {
            PAD_GENERATION.fetch_add(1, Ordering::Release);
            keys.retain(|key| {
                if matches!(key, MenuKey::Pad(VK_F1)) {
                    PAD_TOGGLES.fetch_sub(1, Ordering::Release);
                }
                matches!(key, MenuKey::Keyboard(_))
            });
        }
    }
}

fn focused() -> bool {
    let mut process = 0;
    // SAFETY: plain queries; room for the answer.
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    process == std::process::id()
}

/// Lock-free edge-triggered latches for F2/F3/F7/F8 populated by the 10 ms `watch_keys()` thread
/// so quick key taps are never missed at 20-30 FPS.
static F2_PRESSED: AtomicBool = AtomicBool::new(false);
static F3_PRESSED: AtomicBool = AtomicBool::new(false);
static F7_PRESSED: AtomicBool = AtomicBool::new(false);
static F8_PRESSED: AtomicBool = AtomicBool::new(false);

pub(super) fn take_f2_pressed() -> bool {
    F2_PRESSED.swap(false, Ordering::AcqRel)
}

pub(super) fn take_f3_pressed() -> bool {
    F3_PRESSED.swap(false, Ordering::AcqRel)
}

pub(super) fn take_f7_pressed() -> bool {
    F7_PRESSED.swap(false, Ordering::AcqRel)
}

pub(super) fn take_f8_pressed() -> bool {
    F8_PRESSED.swap(false, Ordering::AcqRel)
}

/// Keys pressed, gathered on a thread of their own every 10 ms: a frame
/// lasts 50 ms and more, and a short press would fall between two frames.
pub(super) fn watch_keys() {
    static WATCH: std::sync::Once = std::sync::Once::new();
    WATCH.call_once(|| {
        let _ = std::thread::Builder::new().name("settings menu keys".into()).spawn(|| {
            const WATCHED: [u16; 7] = [VK_F1, VK_UP, VK_DOWN, VK_LEFT, VK_RIGHT, VK_RETURN, VK_ESCAPE];
            let mut was = [false; WATCHED.len()];
            let panel_watched: [(u16, &AtomicBool); 4] = [
                (VK_F2, &F2_PRESSED),
                (VK_F3, &F3_PRESSED),
                (VK_F7, &F7_PRESSED),
                (VK_F8, &F8_PRESSED),
            ];
            let mut panel_was = [false; 4];
            // while capturing, every key the input module reports; the
            // first scan only takes the keys' state, so that the Enter that
            // started the capture is not taken as the new key
            let mut all_was = [false; 256];
            let mut scanning = false;
            loop {
                std::thread::sleep(Duration::from_millis(10));
                let ours = focused();
                for (i, &vk) in WATCHED.iter().enumerate() {
                    // SAFETY: a plain query.
                    let down = ours && unsafe { GetAsyncKeyState(i32::from(vk)) } < 0;
                    if down && !was[i] {
                        MENU_KEYS.lock().unwrap_or_else(|e| e.into_inner()).push(MenuKey::Keyboard(vk));
                    }
                    was[i] = down;
                }
                for (i, &(vk, latch)) in panel_watched.iter().enumerate() {
                    // SAFETY: a plain query.
                    let down = ours && unsafe { GetAsyncKeyState(i32::from(vk)) } < 0;
                    if down && !panel_was[i] {
                        latch.store(true, Ordering::Release);
                    }
                    panel_was[i] = down;
                }
                // about 240 queries every 10 ms, only while the menu waits for a key
                if ours && CAPTURE.load(Ordering::Relaxed) {
                    for vk in (0x08..=0xFE_u8).filter(|&vk| keybinds::usable(vk) || vk == 0x1B) {
                        // SAFETY: a plain query.
                        let down = unsafe { GetAsyncKeyState(i32::from(vk)) } < 0;
                        if scanning && down && !all_was[usize::from(vk)] {
                            MENU_KEYS.lock().unwrap_or_else(|e| e.into_inner()).push(MenuKey::Keyboard(CAPTURED | u16::from(vk)));
                        }
                        all_was[usize::from(vk)] = down;
                    }
                    scanning = true;
                } else {
                    scanning = false;
                }
            }
        });
    });
}

/// The box's size in pixels.
const fn size(scale: u32) -> (u32, u32) {
    ((COLUMNS * CELL.0 + 2 * RIM) * scale, (LINES * CELL.1 + 2 * RIM) * scale)
}

fn lit(lines: &[String], x: u32, y: u32) -> bool {
    let (Some(x), Some(y)) = (x.checked_sub(RIM), y.checked_sub(RIM)) else {
        return false;
    };
    if x % CELL.0 >= GLYPH.0 || y % CELL.1 >= GLYPH.1 || x / CELL.0 >= COLUMNS {
        return false;
    }
    let Some(&c) = lines.get((y / CELL.1) as usize).and_then(|l| l.as_bytes().get((x / CELL.0) as usize)) else {
        return false;
    };
    // Only the leading `>` is a selection marker. The value brackets keep their normal glyphs.
    let bitmap = if x < CELL.0 && c == b'>' { SELECTION_MARKER } else { glyph(c.to_ascii_uppercase()) };
    (bitmap[(y % CELL.1) as usize] >> (GLYPH.0 - 1 - x % CELL.0)) & 1 != 0
}

/// Paints a tight `(width, height)` pixel rect (multiples of `scale`) of `lines` into `out`.
#[cfg(feature = "vulkan")]
fn painted_rect_into(
    lines: &[String],
    width: u32,
    height: u32,
    scale: u32,
    colours: [&[u8]; 2],
    pitch: usize,
    out: &mut Vec<u8>,
) {
    let bytes = colours[0].len();
    out.clear();
    out.resize(pitch * height as usize, 0);
    let dot_cols = width / scale;
    let dot_rows = height / scale;
    for y in 0..dot_rows {
        let top = pitch * (y * scale) as usize;
        for x in 0..dot_cols {
            let colour = colours[usize::from(lit(lines, x, y))];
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

fn painted(lines: &[String], scale: u32, colours: [&[u8]; 2], pitch: usize) -> Vec<u8> {
    let (width, height) = size(scale);
    let bytes = colours[0].len();
    let mut out = vec![0; pitch * height as usize];
    for y in 0..height / scale {
        let top = pitch * (y * scale) as usize;
        for x in 0..width / scale {
            let colour = colours[usize::from(lit(lines, x, y))];
            for i in 0..scale {
                let at = top + (x * scale + i) as usize * bytes;
                out[at..at + bytes].copy_from_slice(colour);
            }
        }
        for i in 1..scale as usize {
            out.copy_within(top..top + pitch, top + i * pitch);
        }
    }
    out
}

struct Buffers {
    format: DXGI_FORMAT,
    scale: u32,
    pitch: u32,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    card: ID3D12Resource,
    turn: usize,
    fresh: bool,
    /// The card's buffer was copied into before (it is in the copy-source state;
    /// at first it is in the common state, promoted by the first copy).
    used: bool,
}

// SAFETY: free-threaded resources, and memory only written under the presenter's lock.
unsafe impl Send for Buffers {}

impl Buffers {
    fn new(host: &Host, format: DXGI_FORMAT, scale: u32) -> Option<Buffers> {
        let (width, height) = size(scale);
        let pitch = (width * colours(format)?[0].len() as u32).next_multiple_of(256);
        let bytes = u64::from(pitch) * u64::from(height);
        let uploads = (0..UPLOADS).map(|_| host.upload_buffer(bytes)).collect::<Option<Vec<_>>>()?;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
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
        Some(Buffers { format, scale, pitch, uploads, card: card?, turn: 0, fresh: false, used: false })
    }

    fn write(&mut self, lines: &[String]) {
        let Some(colours) = colours(self.format) else { return };
        let picture = painted(lines, self.scale, colours, self.pitch as usize);
        self.turn = (self.turn + 1) % UPLOADS;
        // SAFETY: a mapped upload buffer of the picture's size, which the card read frames ago.
        unsafe { std::ptr::copy_nonoverlapping(picture.as_ptr(), self.uploads[self.turn].1, picture.len()) };
        self.fresh = true;
    }
}

/// The menu of a presenter.
pub(crate) struct Menu {
    /// The values chosen, by item (as at start until changed).
    values: Vec<String>,
    /// The values at start.
    started: Vec<String>,
    /// The line picked: an item, or an action after them.
    at: usize,
    note: String,
    changed: bool,
    /// What the buffer holds: the frame-rate line, or (none) the menu's lines.
    painted: Option<String>,
    buffers: Option<Buffers>,
    failed: bool,
    /// The saves in `Saves` that can be imported (read when the menu opens), and the line
    /// picked in their list (`imports.len()`: the line back), shown while `picking`.
    imports: Vec<String>,
    import_at: usize,
    picking: bool,
    /// The key bindings list, while it is shown.
    binds: Option<binds::Binds>,
    /// The control (a place in `BINDS`) waiting for its new key.
    capturing: Option<usize>,
}

/// Lines of the menu: the settings, the keys, then the actions.
const TOTAL: usize = ITEMS.len() + BINDS.len() + ACTIONS.len();

/// The line of the first action (`ACTIONS`), after the settings and the keys.
const ACTS: usize = ITEMS.len() + BINDS.len();

/// The control of a line, if it is one of the keys' lines.
fn bind_at(row: usize) -> Option<usize> {
    row.checked_sub(ITEMS.len()).filter(|&j| j < BINDS.len())
}

/// The key a saved value stands for: the default when it is empty or not a usable key.
fn bound_key(j: usize, value: &str) -> u8 {
    keybinds::parse(value).unwrap_or(BINDS[j].default)
}

/// Formats an active Vulkan sharpen strength to match `VICTORY_VK_SHARPEN` menu values.
fn sharpen_menu_value(strength: f32) -> String {
    if !strength.is_finite() || strength <= 0.001 {
        "0".to_owned()
    } else {
        format!("{:.2}", strength.clamp(0.0, 1.0))
    }
}

/// Formats an active MVFG min-FPS threshold to match `VICTORY_VK_MVFG_MIN_FPS` menu values.
fn mvfg_min_fps_menu_value(min_fps: f32) -> String {
    if !min_fps.is_finite() || min_fps <= 0.0 {
        "0".to_owned()
    } else {
        format!("{}", min_fps.round() as u32)
    }
}

impl Menu {
    pub(crate) fn new() -> Menu {
        // Start the key thread now: F1 must be seen while the menu is closed.
        watch_keys();
        // `VICTORY_MENU_OPEN=1`: shown from the start (to look at it in a run nobody presses keys in).
        if std::env::var_os("VICTORY_MENU_OPEN").is_some_and(|v| v == "1") {
            crate::SETTINGS_MENU_OPEN.store(true, Ordering::Relaxed);
        }
        let values: Vec<String> = ITEMS
            .iter()
            .map(|i| {
                let v = get(i.var);
                match i.var {
                    "VICTORY_VEHICLE_AUTO_CENTER" if v != "1" => String::new(),
                    "VICTORY_FPS_LINE" => match parse_fps_line_mode((!v.is_empty()).then_some(v.as_str())) {
                        FPS_LINE_OFF => "0".to_owned(),
                        FPS_LINE_DETAILED => "2".to_owned(),
                        _ => "1".to_owned(),
                    },
                    "VICTORY_PANEL" if v.is_empty() => {
                        if super::panel::shown().load(Ordering::Relaxed) { "1" } else { "0" }.to_owned()
                    }
                    "VICTORY_ADVISOR" if v.is_empty() => {
                        if super::panel::advisor_shown().load(Ordering::Relaxed) { "1" } else { "0" }.to_owned()
                    }
                    "VICTORY_VK_FRAMEGEN" => match crate::vk_mvfg::active_mode() {
                        crate::vk_mvfg::MvfgMode::Off => "0".to_owned(),
                        crate::vk_mvfg::MvfgMode::X2 => "2".to_owned(),
                        crate::vk_mvfg::MvfgMode::X3 => "3".to_owned(),
                    },
                    "VICTORY_VK_MVFG_MIN_FPS" => {
                        mvfg_min_fps_menu_value(crate::vk_mvfg::min_fps_threshold())
                    }
                    "VICTORY_VK_SHARPEN" => {
                        sharpen_menu_value(crate::vk_upscale::sharpen_strength())
                    }
                    "VICTORY_RENDER_SCALE" if v.is_empty() => "auto".to_owned(),
                    "VICTORY_BVH_NO_HIT" if v.is_empty() => "0".to_owned(),
                    _ => v,
                }
            })
            // then one per key binding (`BINDS`), as `save` walks both
            .chain(BINDS.iter().map(|b| get(b.var)))
            .collect();
        Menu { started: values.clone(), values, at: 0, note: String::new(), changed: true, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, capturing: None }
    }

    fn open() -> bool {
        crate::SETTINGS_MENU_OPEN.load(Ordering::Relaxed)
    }

    /// The value of the setting `var` as the menu holds it now.
    fn value(&self, var: &str) -> &str {
        ITEMS.iter().position(|i| i.var == var).map_or("", |i| self.values[i].as_str())
    }

    /// Row `row` is left out for backend `vk_bypass`: hides inactive console picture row,
    /// D3D12/Streamline-only rows on Vulkan bypass, and Vulkan-only rows on D3D12.
    fn hidden_for(&self, row: usize, vk_bypass: bool) -> bool {
        let series_s = self.value(CONSOLE) == "series-s";
        ITEMS.get(row).is_some_and(|i| {
            let res_hidden = if series_s { i.var == X_RES } else { i.var == S_RES };
            let backend_hidden = if vk_bypass {
                D3D12_ONLY_VARS.contains(&i.var)
            } else {
                VK_ONLY_VARS.contains(&i.var)
            };
            res_hidden || backend_hidden
        })
    }

    /// The rows shown for backend `vk_bypass`, settings then actions.
    fn rows_for(&self, vk_bypass: bool) -> Vec<usize> {
        (0..TOTAL).filter(|r| !self.hidden_for(*r, vk_bypass)).collect()
    }

    /// The rows shown, settings then actions.
    fn rows(&self) -> Vec<usize> {
        self.rows_for(crate::vulkan_bridge::bypass_d3d12())
    }

    /// The row shown `step` (+1 / -1) from the one picked, round the ends.
    fn step(&self, step: isize) -> usize {
        let rows = self.rows();
        let n = rows.len() as isize;
        match rows.iter().position(|r| *r == self.at) {
            Some(p) => rows[(p as isize + step).rem_euclid(n) as usize],
            None => rows.iter().copied().find(|r| *r > self.at).unwrap_or(rows[0]),
        }
    }

    fn lines(&self) -> Vec<String> {
        self.lines_with_options(
            std::env::var_os("VICTORY_STREAMLINE_DIR").is_some(),
            crate::vulkan_bridge::bypass_d3d12(),
        )
    }

    #[cfg(test)]
    fn lines_with_streamline(&self, streamline_configured: bool) -> Vec<String> {
        self.lines_with_options(streamline_configured, crate::vulkan_bridge::bypass_d3d12())
    }

    fn lines_with_options(&self, streamline_configured: bool, vk_bypass: bool) -> Vec<String> {
        if self.picking {
            return self.pick_lines();
        }
        if let Some(b) = &self.binds {
            return self.bind_lines(b);
        }
        let rows = self.rows_for(vk_bypass);
        let total = rows.len();
        let at = rows.iter().position(|r| *r == self.at).unwrap_or(0);
        let first = at.saturating_sub(ROWS / 2).min(total.saturating_sub(ROWS));
        let pad_help = "D-PAD/ARROWS PICK OR CHANGE   A/CROSS OR ENTER SELECTS";
        let (title, help) = match crate::settings_pad_mode() {
            crate::SettingsPadMode::StickShortcut => ("SETTINGS       F1/ESC OR L3+R3 OR B/CIRCLE CLOSES", pad_help),
            crate::SettingsPadMode::MenuOnly => ("SETTINGS       F1/ESC OR B/CIRCLE CLOSES", pad_help),
            crate::SettingsPadMode::Off => ("SETTINGS                       F1 OR ESC CLOSES", "UP/DOWN PICK  LEFT/RIGHT CHANGE  ENTER DOES IT"),
        };
        let mut out = vec![title.to_owned(), help.to_owned(), String::new()];
        for &row in &rows[first..(first + ROWS).min(total)] {
            let cursor = if row == self.at { '>' } else { ' ' };
            let line = if let Some(item) = ITEMS.get(row) {
                let value = &self.values[row];
                let shown = shown_value(item, value);
                let mark = if *value != self.started[row] { if live(item) { " *LIVE" } else { " *" } } else if live(item) { " LIVE" } else { "" };
                format!("{cursor} {:<27} < {shown} >{mark}", item.label)
            } else if let Some(j) = bind_at(row) {
                // the keys apply at once, so they are always live
                let shown = if self.capturing == Some(j) { "PRESS A KEY".to_owned() } else { keybinds::name(bound_key(j, &self.values[row])) };
                let mark = if self.values[row] != self.started[row] { " *LIVE" } else { " LIVE" };
                format!("{cursor} {:<27} < {shown} >{mark}", BINDS[j].label)
            } else {
                format!("{cursor} {}", ACTIONS[row - ITEMS.len() - BINDS.len()])
            };
            out.push(line.chars().take(COLUMNS as usize).collect());
        }
        while out.len() < 3 + ROWS {
            out.push(String::new());
        }
        out.push(String::new());
        // The HDR rows say the run's HDR state (`crate::hdr::about`), read at each repaint, so it
        // is the state of the swap chain as it answered last.
        let about: [String; 3] = if ITEMS.get(self.at).is_some_and(|i| HDR_ROWS.contains(&i.var)) {
            crate::hdr::about()
        } else {
            (if self.at == ACTS + PRELOAD {
                ABOUT_PRELOAD
            } else if self.at == ACTS + CLEAR {
                ABOUT_CLEAR
            } else if self.at == ACTS + EXPORT {
                ABOUT_EXPORT
            } else if self.at == ACTS + IMPORT {
                ABOUT_IMPORT
            } else if ITEMS.get(self.at).is_some_and(|i| i.var == MFG) {
                ABOUT_MFG
            } else if ITEMS.get(self.at).is_some_and(|i| i.var == S_RES) {
                ABOUT_S_RES
            } else if ITEMS.get(self.at).is_some_and(|i| i.var == FORCE_MFG) {
                ABOUT_FORCE_MFG
            } else if ITEMS.get(self.at).is_some_and(|i| i.var == "VICTORY_SHADOW_LIFT") {
                ABOUT_SHADOW_LIFT
            } else if ITEMS.get(self.at).is_some_and(|i| i.var == DLSS)
                && !matches!(self.values[self.at].as_str(), "" | "off")
                && !streamline_configured
            {
                ABOUT_NO_DLSS
            } else if ITEMS.get(self.at).is_some_and(|i| i.var == FRAMEGEN && !live(i))
                && !matches!(self.values[self.at].as_str(), "" | "0")
            {
                ABOUT_FRAMEGEN_RESTART
            } else if self.at == ACTS {
                ABOUT_SAVE_RESTART
            } else if self.at == ACTS + 1 {
                ABOUT_SAVE_NEXT
            } else if self.at == ACTS + RESET {
                ABOUT_RESET
            } else if self.at == ACTS + ACTIONS.len() - 1 {
                ABOUT_CLOSE
            } else {
                ITEMS.get(self.at).map_or([""; 3], |i| about_item(i.var))
            })
            .map(String::from)
        };
        // (each fits by its test; cut all the same, so a line never runs out of the box)
        out.extend(about.into_iter().map(|l| l.chars().take(COLUMNS as usize).collect::<String>()));
        out.push(if self.note.is_empty() { "* = CHANGED: APPLIES AT THE NEXT START UNLESS LIVE".to_owned() } else { self.note.chars().take(COLUMNS as usize).collect() });
        out.push(REPO.to_owned());
        out
    }

    /// The list KEY BINDINGS opens, in the box's lines.
    fn bind_lines(&self, b: &binds::Binds) -> Vec<String> {
        let mut out = vec![BINDS_TITLE.to_owned(), BINDS_HELP.to_owned(), String::new()];
        let total = binds::ROWS.len() + 1;
        let first = b.at.saturating_sub(ROWS / 2).min(total.saturating_sub(ROWS));
        for row in first..(first + ROWS).min(total) {
            let cursor = if row == b.at { '>' } else { ' ' };
            let line = match binds::ROWS.get(row) {
                Some((name, label)) => {
                    let value = b.value(name);
                    format!("{cursor} {label:<27} {}", if value.is_empty() { "NONE" } else { &value })
                }
                None => format!("{cursor} {BINDS_BACK}"),
            };
            out.push(line.chars().take(COLUMNS as usize).collect());
        }
        while out.len() < 3 + ROWS {
            out.push(String::new());
        }
        out.push(String::new());
        out.extend(ABOUT_BINDS.iter().map(|l| (*l).to_owned()));
        out.push(if self.note.is_empty() { "* = CHANGED: APPLIES AT THE NEXT START UNLESS LIVE".to_owned() } else { self.note.clone() });
        out.push(REPO.to_owned());
        out
    }

    /// While a binding waits for its key: the key or button pressed is written.
    fn hear_binding(&mut self) {
        let Some(b) = self.binds.as_mut() else { return };
        let Some(vk) = b.heard() else { return };
        let (name, label) = binds::ROWS[b.at];
        let key = binds::name(vk);
        self.note = if b.set(name, &key) { format!("{label}: {}", key.to_ascii_uppercase()) } else { "COULD NOT SAVE BINDINGS.INI".to_owned() };
        self.note = self.note.chars().take(COLUMNS as usize).collect();
        self.changed = true;
    }

    /// The list IMPORT SAVE opens, in the box's lines.
    fn pick_lines(&self) -> Vec<String> {
        let (title, help) = if crate::settings_pad_mode() != crate::SettingsPadMode::Off {
            ("IMPORT SAVE                 ESC OR B/CIRCLE GOES BACK", "UP/DOWN PICK   ENTER OR A/CROSS TWICE TO IMPORT")
        } else {
            (PICK_TITLE, PICK_HELP)
        };
        let mut out = vec![title.to_owned(), help.to_owned(), String::new()];
        if self.imports.is_empty() {
            out.push(PICK_NONE.to_owned());
        }
        let rows = ROWS - (out.len() - 3);
        let total = self.imports.len() + 1;
        let first = self.import_at.saturating_sub(rows / 2).min(total.saturating_sub(rows));
        for row in first..(first + rows).min(total) {
            let cursor = if row == self.import_at { '>' } else { ' ' };
            let name = self.imports.get(row).map_or_else(|| PICK_BACK.to_owned(), |n| shown_name(n));
            out.push(format!("{cursor} {name}").chars().take(COLUMNS as usize).collect());
        }
        while out.len() < 3 + ROWS {
            out.push(String::new());
        }
        out.push(String::new());
        out.extend(ABOUT_PICK.iter().map(|l| (*l).to_owned()));
        out.push(if self.note.is_empty() { format!("{} IN SAVES", self.imports.len()) } else { self.note.clone() });
        out.push(REPO.to_owned());
        out
    }

    /// Changes item `i` by `step` (+1 / -1) through its values.
    fn change(&mut self, i: usize, step: isize) {
        let item = &ITEMS[i];
        let n = item.values().len() as isize;
        let now = index_of(item, &self.values[i]).map_or(-1, |x| x as isize);
        let mut next = if now < 0 { if step > 0 { 0 } else { n - 1 } } else { (now + step).rem_euclid(n) };
        // No DLAA on Series S (`S_MODES`): the DLSS line goes past it.
        if item.var == DLSS && item.values()[next as usize].0 == "dlaa" && self.value(CONSOLE) == "series-s" {
            next = (next + step.signum()).rem_euclid(n);
        }
        self.values[i] = item.values()[next as usize].0.to_owned();
        if live(item) {
            self.apply_live(i);
        }
        self.note.clear();
        if item.var == FRAMEGEN && !live(item) && !matches!(self.values[i].as_str(), "" | "0") {
            "RESTART REQUIRED TO ENABLE FRAME GENERATION".clone_into(&mut self.note);
        }
        self.match_series_s(item.var);
    }

    /// On Series S the scene's size and DLSS's mode are one choice: a change of either
    /// (`changed`) sets the other. DLSS off is the game's 720, and 720 picked leaves it off.
    fn match_series_s(&mut self, changed: &str) {
        let (Some(dlss), Some(res)) = (ITEMS.iter().position(|i| i.var == DLSS), ITEMS.iter().position(|i| i.var == S_RES)) else {
            return;
        };
        if self.value(CONSOLE) != "series-s" {
            return;
        }
        // DLAA, picked on Series X before the console changed: the game's 720 at quality.
        if self.values[dlss] == "dlaa" {
            "quality".clone_into(&mut self.values[dlss]);
            "720".clone_into(&mut self.values[res]);
            return;
        }
        let off = matches!(self.values[dlss].as_str(), "" | "off");
        if changed == DLSS {
            let size = S_MODES.iter().find(|(_, m)| *m == self.values[dlss]).map_or("720", |(s, _)| *s);
            size.clone_into(&mut self.values[res]);
        } else if changed == S_RES
            && !(off && self.values[res] == "720")
            && let Some((_, mode)) = S_MODES.iter().find(|(s, _)| *s == self.values[res])
        {
            (*mode).clone_into(&mut self.values[dlss]);
        }
    }

    /// Gives control `j` the key `vk` (or its default, for `None`), at once,
    /// saves it at once as a setting row's change is, and says which other
    /// control has the same key if one does.
    fn bind(&mut self, j: usize, vk: Option<u8>) {
        let row = ITEMS.len() + j;
        self.values[row] = vk.filter(|&vk| vk != BINDS[j].default).map(keybinds::value).unwrap_or_default();
        let vk = bound_key(j, &self.values[row]);
        keybinds::set(j, vk);
        // the same key on two controls presses both; allowed, but said
        let other = (0..BINDS.len()).find(|&k| k != j && keybinds::key(k) == vk);
        let note = match other {
            Some(k) => format!("{} IS ALSO {}", keybinds::name(vk), BINDS[k].label.trim_start_matches("KEY: ")),
            None => format!("{} IS NOW {}", BINDS[j].label.trim_start_matches("KEY: "), keybinds::name(vk)),
        };
        // Saved here too: a key changed and the menu closed without a save
        // line was lost at the next start. The note says which key it is when
        // the save worked; otherwise the save's own note says why it did not.
        if self.save() {
            self.note = note;
        }
    }

    /// A key pressed while the menu waited for one for control `j`.
    fn captured(&mut self, j: usize, vk: u8) {
        self.stop_capture();
        if vk == 0x1B {
            self.note = "KEY NOT CHANGED".to_owned();
        } else if keybinds::usable(vk) {
            self.bind(j, Some(vk));
        } else {
            self.note = "THAT KEY CANNOT BE USED".to_owned();
        }
    }

    /// Stops waiting for a key.
    fn stop_capture(&mut self) {
        self.capturing = None;
        CAPTURE.store(false, Ordering::Relaxed);
    }

    /// A setting the build reads at each use: changed in this run's environment at once.
    fn apply_live(&self, i: usize) {
        let (var, value) = (ITEMS[i].var, &self.values[i]);
        // SAFETY: the variables changed here are read by this build with
        // std::env::var at each use; Windows' environment block is locked by
        // the process heap's routines, and std holds its own lock.
        unsafe {
            if value.is_empty() {
                std::env::remove_var(var);
            } else {
                std::env::set_var(var, value);
            }
        }
        match var {
            // Off (0) or the frames shown for each one rendered, from the next present on.
            "VICTORY_MENU_FRAMEGEN" => crate::streamline::set_framegen(value.parse().unwrap_or(0)),
            "VICTORY_FPS_LINE" => fps_line_on().store(parse_fps_line_mode(Some(value)), Ordering::Relaxed),
            "VICTORY_PANEL" => super::panel::shown().store(value == "1", Ordering::Relaxed),
            "VICTORY_ADVISOR" => super::panel::advisor_shown().store(value == "1", Ordering::Relaxed),
            "VICTORY_STAGE_TIMES" => super::stage_times::set(value),
            "VICTORY_VK_FRAMEGEN" => {
                let mode = crate::vk_mvfg::parse_mvfg_mode(Some(value), None, None);
                crate::vk_mvfg::set_active_mode(mode);
                crate::vulkan_bridge::request_mvfg_reconfigure();
            }
            "VICTORY_VK_MVFG_MIN_FPS" => {
                let min_fps = crate::vk_mvfg::parse_min_fps(Some(value));
                crate::vk_mvfg::set_min_fps_threshold(min_fps);
            }
            "VICTORY_VK_SHARPEN" => {
                let strength = value.parse::<f32>().unwrap_or(0.0);
                crate::vk_upscale::set_sharpen_strength(strength);
            }
            _ => {}
        }
    }

    /// Writes the changed values over those in the settings file.
    fn save(&mut self) -> bool {
        let Some(path) = settings_file() else {
            self.note = "NO FOLDER FOR THE SETTINGS FILE".to_owned();
            return false;
        };
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let mut kept: Vec<(String, String)> = std::fs::read_to_string(&path)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| l.split_once('=').map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned())))
            .filter(|(k, _)| k.starts_with("VICTORY_"))
            .collect();
        // the settings, then the keys, by the same places as `values`
        let vars = ITEMS.iter().map(|i| i.var).chain(BINDS.iter().map(|b| b.var));
        for (i, var) in vars.enumerate() {
            if self.values[i] == self.started[i] {
                continue;
            }
            kept.retain(|(k, _)| k != var);
            kept.push((var.to_owned(), self.values[i].clone()));
        }
        let mut text = String::from("# Saved by the F1 menu; applied over the play settings at every start (an empty value: unset).\r\n");
        for (k, v) in &kept {
            text.push_str(&format!("{k}={v}\r\n"));
        }
        match std::fs::write(&path, text) {
            Ok(()) => {
                tracing::info!(path = %path.display(), "settings menu: saved");
                self.started = self.values.clone();
                self.note = if std::env::var_os("VICTORY_MENU_FILE").is_some() {
                    "SAVED. APPLIES AT THE NEXT START"
                } else {
                    // Started some other way (a script, another launcher): the file `victory play`
                    // reads at every start, which this start did not.
                    "SAVED. APPLIES WHEN VICTORY.EXE STARTS THE GAME"
                }
                .to_owned();
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "settings menu: not saved");
                self.note = "COULD NOT SAVE THE SETTINGS FILE".to_owned();
                false
            }
        }
    }

    /// Starts the launcher again in a new console, a few seconds on, and ends this run.
    /// `then` says what that start does before the game ([`Then::switch`]).
    fn restart(&mut self, then: Then) {
        self.restart_as(then, false);
    }

    /// [`Menu::restart`]; `own_command`: without the launcher's line (a start of victory.exe by
    /// hand), with the command this process was started with (a save import, which must not
    /// leave the game running; the settings' restarts keep asking for the launcher).
    fn restart_as(&mut self, then: Then, own_command: bool) {
        let quoted = |s: &std::ffi::OsStr| single_quoted(&s.to_string_lossy());
        let (play, args) = match std::env::var_os("VICTORY_MENU_PLAY").filter(|play| !play.is_empty()) {
            // By its variable, not its text: PowerShell also reads typographic quotes as quotes,
            // and a launcher's path with one broke the quoted command (#563).
            Some(_) => ("$env:VICTORY_MENU_PLAY".to_owned(), get("VICTORY_MENU_ARGS")),
            None => {
                let Some(exe) = std::env::current_exe().ok().filter(|_| own_command) else {
                    self.note = "SAVED. START THE LAUNCHER AGAIN YOURSELF".to_owned();
                    return;
                };
                let args: Vec<String> = std::env::args_os().skip(1).map(|a| quoted(&a)).collect();
                (quoted(exe.as_os_str()), args.join(" "))
            }
        };
        // The folder the launcher was started in, not the one the title may have moved to: a
        // relative path given to the launcher is read from there again. One that is gone would
        // fail the start (CreateProcessW refuses it): this process's folder then, as before.
        let cwd = std::env::var_os("VICTORY_MENU_CWD").filter(|p| !p.is_empty() && std::path::Path::new(p).is_dir());
        // What that start does first is asked by a variable both launchers read (victory.exe's
        // preload is `--preload`, the script's `-Preload`: the script's flag given to victory.exe
        // was refused, and the window closed before it could be read, 2026-11-27). A launcher that
        // fails keeps its window until Enter.
        let command = format!(
            "Start-Sleep 3; {}& {play} {args}; if ($LASTEXITCODE) {{ Read-Host 'The start failed (see above). Press Enter to close this window' }}",
            then.switch()
        );
        let shell = format!(
            "powershell.exe -NoProfile -ExecutionPolicy Bypass -Command \"{}\"",
            command.replace('"', "\\\"")
        );
        match new_console(&shell, cwd.as_deref()) {
            Ok(()) => {
                tracing::info!(command, ?then, "settings menu: restarting");
                // Ended at once: std::process::exit runs the DLLs' unloading, which with
                // Streamline loaded did not come back (a windowless leftover process).
                // SAFETY: this process, with nothing of its own left to save.
                unsafe {
                    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
                    TerminateProcess(GetCurrentProcess(), 0);
                }
                std::process::exit(0);
            }
            Err(e) => {
                tracing::warn!(error = %e, "settings menu: restart failed");
                self.note = "SAVED, BUT THE RESTART FAILED".to_owned();
            }
        }
    }

    /// The warm-up start ([`warmup_seconds`]): once the game has drawn whole
    /// scenes for that long, this exe is marked as warmed up
    /// (`VICTORY_WARMUP_MARK`) and the game starts again. The time counts
    /// from the first frame of [`SCENE_DRAWS`] draws or more, not from the
    /// start: a player who waited on the title screen ("press A", about ten
    /// draws a frame) was restarted after 20 seconds and still had the 14 fps
    /// first run after it (2026-11-27).
    fn warmup(&mut self) {
        static BEGAN: OnceLock<std::time::Instant> = OnceLock::new();
        static DONE: AtomicBool = AtomicBool::new(false);
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let Some(seconds) = warmup_seconds() else { return };
        if DONE.load(Ordering::Relaxed) {
            return;
        }
        let ever = crate::list::draws_ever();
        let this_frame = ever.saturating_sub(LAST.swap(ever, Ordering::Relaxed));
        if BEGAN.get().is_none() && this_frame < SCENE_DRAWS {
            return;
        }
        if BEGAN.get_or_init(std::time::Instant::now).elapsed() < Duration::from_secs(seconds) {
            return;
        }
        DONE.store(true, Ordering::Relaxed);
        let mark = std::path::PathBuf::from(get("VICTORY_WARMUP_MARK"));
        let marked = mark.as_os_str().is_empty() || mark_written(&mark);
        if marked {
            tracing::info!(seconds, mark = %mark.display(), "first start of this victory.exe: warmed up; the game starts again");
            self.restart(Then::Play);
        } else {
            // The launcher arms a warm-up whenever no mark exists: one the
            // host could not write would have the game come back here for
            // ever, so this start goes on at its slow pace instead.
            tracing::warn!(mark = %mark.display(), "first start: the warmed mark could not be written; the game goes on, no restart");
            self.note = "WARMED UP, BUT THE MARK WOULD NOT WRITE: THIS RUN GOES ON".to_owned();
        }
    }

    /// Reads which saves `Saves` holds, keeping the one picked if it is still there.
    fn read_imports(&mut self) {
        let picked = self.imports.get(self.import_at).cloned();
        self.imports = crate::save_share::share().map(|s| crate::save_share::exports(&s)).unwrap_or_default();
        self.import_at = picked.and_then(|p| self.imports.iter().position(|n| *n == p)).unwrap_or(0);
    }

    /// Writes the game's save into a new zip in `Saves`.
    fn export_save(&mut self) {
        let (Some(data), Some(share)) = (crate::save_share::data(), crate::save_share::share()) else {
            self.note = "SAVE FOLDERS NOT KNOWN IN THIS START".to_owned();
            return;
        };
        let name = format!("save {}", crate::save_share::stamp());
        match crate::save_share::export(&data, &share, &name) {
            Ok(to) => {
                tracing::info!(to = %to.display(), "settings menu: save exported");
                self.note = format!("EXPORTED TO SAVES: {}.ZIP", shown_name(&name));
                self.read_imports();
            }
            Err(e) => {
                tracing::warn!(error = %e, share = %share.display(), "settings menu: save not exported");
                self.note = if e.kind() == std::io::ErrorKind::NotFound {
                    "NOTHING TO EXPORT: THE GAME HAS NOT SAVED YET"
                } else {
                    "EXPORT FAILED: THE GAME FOLDER CANNOT BE WRITTEN"
                }
                .to_owned();
            }
        }
    }

    /// Stages the save picked to be put in place at the next start, and starts the game again.
    fn import_save(&mut self) {
        let (Some(data), Some(share)) = (crate::save_share::data(), crate::save_share::share()) else {
            self.note = "SAVE FOLDERS NOT KNOWN IN THIS START".to_owned();
            return;
        };
        let Some(name) = self.imports.get(self.import_at).cloned() else {
            self.note = "NO SAVE TO IMPORT: PUT ONE IN SAVES FIRST".to_owned();
            return;
        };
        if let Err(e) = crate::save_share::stage(&data, &share, &name) {
            tracing::warn!(error = %e, name, "settings menu: save import not staged");
            self.note = if e.kind() == std::io::ErrorKind::NotFound {
                "IMPORT FAILED: NO SAVE IN THAT ZIP"
            } else {
                "IMPORT FAILED: THAT ZIP IS DAMAGED OR NOT A SAVE"
            }
            .to_owned();
            return;
        }
        tracing::info!(name, "settings menu: save import staged; put in place at the next start");
        // At once, before an autosave of this run (the staged save replaces the live one at
        // the start, so the import itself is safe either way). Back here only if it failed.
        self.note.clear();
        self.restart_as(Then::Play, true);
        if !self.note.is_empty() {
            self.note = "IMPORTED, BUT THE RESTART FAILED: CLOSE THE GAME NOW".to_owned();
        }
    }

    /// Removes the settings file: the launcher's own settings at the next start.
    fn reset(&mut self) {
        if let Some(path) = settings_file() {
            let _ = std::fs::remove_file(path);
        }
        self.note = "RESET. PLAY DEFAULTS AT THE NEXT START".to_owned();
    }

    /// Changes a setting and saves it at once: many players changed settings and closed the
    /// menu without the save lines, and lost them. The save lines stay (and restart, preload).
    fn change_and_save(&mut self, i: usize, step: isize) {
        self.change(i, step);
        if self.save() && live(&ITEMS[i]) {
            self.note = "SAVED. ON NOW".to_owned();
        }
    }

    /// A frame was presented: the keys pressed since the last one.
    pub(crate) fn frame(&mut self) {
        self.warmup();
        let (pressed, generation) = {
            let mut keys = MENU_KEYS.lock().unwrap_or_else(|e| e.into_inner());
            (std::mem::take(&mut *keys), PAD_GENERATION.load(Ordering::Relaxed))
        };
        if pressed.is_empty() {
            self.hear_binding();
            return;
        }
        let toggles = pressed.iter().filter(|key| matches!(key, MenuKey::Pad(VK_F1))).count();
        for event in pressed {
            let vk = match event {
                MenuKey::Keyboard(vk) => vk,
                MenuKey::Pad(vk) if focused() && generation == PAD_GENERATION.load(Ordering::Acquire) => vk,
                MenuKey::Pad(_) => continue,
            };
            let open = Self::open();
            // waiting for a key: only the keys the capture saw count, and F1
            if let Some(j) = self.capturing {
                if vk & CAPTURED != 0 {
                    self.captured(j, (vk & 0xFF) as u8);
                    self.changed = true;
                    continue;
                }
                if vk != VK_F1 {
                    continue;
                }
                self.stop_capture();
            }
            // (one seen by a capture that has just ended)
            if vk & CAPTURED != 0 {
                continue;
            }
            // Esc in the key bindings: a wait for a key ends, else back to the settings.
            if open && vk == VK_ESCAPE && let Some(b) = self.binds.as_mut() {
                if b.waiting.take().is_none() {
                    self.binds = None;
                }
                self.note.clear();
                self.changed = true;
                continue;
            }
            // Esc in the list of saves goes back to the settings.
            if open && self.picking && vk == VK_ESCAPE {
                self.picking = false;
                self.note.clear();
                self.changed = true;
                continue;
            }
            if vk == VK_F1 || (open && vk == VK_ESCAPE) {
                crate::SETTINGS_MENU_OPEN.store(!open && vk == VK_F1, Ordering::Relaxed);
                self.note.clear();
                self.picking = false;
                self.binds = None;
                if !open {
                    self.read_imports();
                    if let Some(i) = ITEMS.iter().position(|item| item.var == "VICTORY_VEHICLE_AUTO_CENTER") {
                        self.values[i] = if get(ITEMS[i].var) == "1" { "1" } else { "" }.to_owned();
                    }
                    if let Some(i) = ITEMS.iter().position(|item| item.var == "VICTORY_PANEL") {
                        self.values[i] = if super::panel::shown().load(Ordering::Relaxed) { "1" } else { "0" }.to_owned();
                    }
                    if let Some(i) = ITEMS.iter().position(|item| item.var == "VICTORY_ADVISOR") {
                        self.values[i] = if super::panel::advisor_shown().load(Ordering::Relaxed) { "1" } else { "0" }.to_owned();
                    }
                }
                self.changed = true;
                continue;
            }
            if !open {
                continue;
            }
            // Only an Enter right after the first one starts a preload, a clearing or an import
            // (any other key clears the note, so the line picked is the one the note is about).
            let confirmed = [CONFIRM_PRELOAD, CONFIRM_CLEAR, CONFIRM_IMPORT].contains(&self.note.as_str());
            if confirmed {
                self.note.clear();
            }
            if self.picking {
                let (n, back) = (self.imports.len() + 1, self.import_at >= self.imports.len());
                match vk {
                    VK_UP => self.import_at = (self.import_at + n - 1) % n,
                    VK_DOWN => self.import_at = (self.import_at + 1) % n,
                    VK_RETURN if back => self.picking = false,
                    VK_RETURN if !confirmed => self.note = CONFIRM_IMPORT.to_owned(),
                    VK_RETURN => self.import_save(),
                    _ => {}
                }
                self.changed = true;
                continue;
            }
            if let Some(b) = self.binds.as_mut() {
                let n = binds::ROWS.len() + 1;
                let sensitivity = binds::ROWS.get(b.at).is_some_and(|(name, _)| *name == binds::SENSITIVITY);
                if b.waiting.is_none() {
                    match vk {
                        VK_UP => b.at = (b.at + n - 1) % n,
                        VK_DOWN => b.at = (b.at + 1) % n,
                        VK_RETURN if b.at == binds::ROWS.len() => self.binds = None,
                        VK_LEFT | VK_RIGHT if sensitivity => {
                            self.note = match b.sensitivity(if vk == VK_LEFT { -1 } else { 1 }) {
                                Some(v) => format!("MOUSE SENSITIVITY: {v}"),
                                None => "COULD NOT SAVE BINDINGS.INI".to_owned(),
                            };
                        }
                        VK_RETURN if !sensitivity => {
                            let label = binds::ROWS[b.at].1;
                            b.listen();
                            self.note = format!("PRESS A KEY OR MOUSE BUTTON: {label}").chars().take(COLUMNS as usize).collect();
                        }
                        _ => {}
                    }
                }
                self.changed = true;
                continue;
            }
            match vk {
                VK_UP => self.at = self.step(-1),
                VK_DOWN => self.at = self.step(1),
                VK_LEFT if self.at < ITEMS.len() => self.change_and_save(self.at, -1),
                VK_RIGHT if self.at < ITEMS.len() => self.change_and_save(self.at, 1),
                VK_RETURN if ITEMS.get(self.at).is_some_and(|i| i.var == BINDS_PAGE) => match binds::Binds::open() {
                    Some(b) => {
                        self.binds = Some(b);
                        self.note.clear();
                    }
                    None => BINDS_OFF.clone_into(&mut self.note),
                },
                VK_RETURN if self.at < ITEMS.len() => self.change_and_save(self.at, 1),
                VK_LEFT | VK_RIGHT if bind_at(self.at).is_some() => self.bind(self.at - ITEMS.len(), None),
                VK_RETURN if bind_at(self.at).is_some() => {
                    self.capturing = bind_at(self.at);
                    CAPTURE.store(true, Ordering::Relaxed);
                    self.note = "PRESS THE NEW KEY. ESC KEEPS THE OLD ONE".to_owned();
                }
                VK_RETURN => match self.at - ITEMS.len() - BINDS.len() {
                    0 => {
                        if self.save() {
                            self.restart(Then::Play);
                        }
                    }
                    1 => {
                        self.save();
                    }
                    PRELOAD if !confirmed => self.note = CONFIRM_PRELOAD.to_owned(),
                    PRELOAD => {
                        if self.save() {
                            self.restart(Then::Preload);
                        }
                    }
                    CLEAR if !confirmed => self.note = CONFIRM_CLEAR.to_owned(),
                    CLEAR => {
                        if self.save() {
                            self.restart(Then::ClearShaders);
                        }
                    }
                    RESET => self.reset(),
                    EXPORT => self.export_save(),
                    IMPORT => {
                        self.read_imports();
                        self.import_at = 0;
                        self.picking = true;
                    }
                    _ => crate::SETTINGS_MENU_OPEN.store(false, Ordering::Relaxed),
                },
                _ => {}
            }
            self.changed = true;
        }
        if toggles != 0 {
            PAD_TOGGLES.fetch_sub(toggles, Ordering::Release);
        }
        self.hear_binding();
    }

    /// Records the copy of the box onto `back` (in the copy-destination state). Answers the size
    /// in pixels of the frame-rate line's box in the corner when this draw copied it, else `None`
    /// (the present watch looks for it in the frame).
    pub(super) fn draw(&mut self, host: &Host, list: &HostList, back: &ID3D12Resource, (width, height): (u32, u32), format: DXGI_FORMAT) -> Option<(u32, u32)> {
        // (Nothing in the corner until this draw says otherwise.)
        CORNER_HIGH.store(0, Ordering::Relaxed);
        if self.failed {
            return None;
        }
        // Closed: the frame-rate line in the top left corner, if it is wanted and there is a rate.
        let open = Self::open();
        let line = if open { None } else { fps_line() };
        if !open && line.is_none() {
            return None;
        }
        // Our own copies are not part of a recorded frame (the recorder is in diagnostics builds).
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        let scale = (height / 540).max(1);
        if self.buffers.as_ref().is_none_or(|b| (b.format, b.scale) != (format, scale)) {
            std::mem::forget(self.buffers.take());
            self.buffers = Buffers::new(host, format, scale);
            self.failed = self.buffers.is_none();
            self.changed = true;
        }
        if self.painted != line {
            self.painted = line.clone();
            self.changed = true;
        }
        // (the corner line may hold a second line, split at its newline)
        let lines = if self.changed {
            Some(line.as_ref().map_or_else(|| self.lines(), |l| l.split('\n').map(String::from).collect()))
        } else {
            None
        };
        let Some(buffers) = &mut self.buffers else { return None };
        if let Some(lines) = lines {
            self.changed = false;
            buffers.write(&lines);
        }
        // The whole box in the middle, or of it the first line's part in the corner.
        let (w, h) = match &line {
            Some(l) => {
                // as wide as its longest line, as tall as its lines
                let widest = l.split('\n').map(str::len).max().unwrap_or(0) as u32;
                let rows = l.split('\n').count() as u32;
                ((widest * CELL.0 + 2 * RIM) * scale, (rows * CELL.1 + 2 * RIM) * scale)
            }
            None => size(scale),
        };
        let (w, h) = (w.min(width), h.min(height));
        let (x, y) = if line.is_some() { (0, 0) } else { ((width - w) / 2, (height - h) / 2) };
        if line.is_some() {
            CORNER_HIGH.store(h, Ordering::Relaxed);
        }
        let list = &list.list;
        // SAFETY: an open list and live resources; the box lies within both.
        unsafe {
            if std::mem::take(&mut buffers.fresh) {
                if std::mem::replace(&mut buffers.used, true) {
                    crate::barstat::rb(list, &[transition(&buffers.card, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
                }
                list.CopyResource(&buffers.card, &buffers.uploads[buffers.turn].0);
                crate::barstat::rb(list, &[transition(&buffers.card, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            }
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffers.card),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: size(scale).0, Height: size(scale).1, Depth: 1, RowPitch: buffers.pitch },
                    },
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(back),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let part = D3D12_BOX { left: 0, top: 0, front: 0, right: w, bottom: h, back: 1 };
            list.CopyTextureRegion(&to, x, y, 0, &from, Some(&part));
        }
        line.is_some().then_some((w, h))
    }

    /// Queries placement, tight rect, dirty state, and snapshotted FPS-line text for Vulkan CPU HUD blitting.
    #[cfg(feature = "vulkan")]
    pub(crate) fn vk_state(
        &self,
        (width, height): (u32, u32),
        bpp: usize,
    ) -> Option<(super::panel::HudPaint, Option<String>)> {
        CORNER_HIGH.store(0, Ordering::Relaxed);
        if width == 0 || height == 0 {
            return None;
        }
        let open = Self::open();
        let line = if open { None } else { fps_line() };
        if !open && line.is_none() {
            return None;
        }
        let scale = (height / 540).max(1);
        let (x, y, w, h, tag) = match &line {
            Some(l) => {
                let widest = l
                    .split('\n')
                    .take(LINES as usize)
                    .map(|s| s.len().min(COLUMNS as usize))
                    .max()
                    .unwrap_or(0) as u32;
                let rows = l.split('\n').count().min(LINES as usize) as u32;
                if widest == 0 || rows == 0 {
                    return None;
                }
                let w = (widest * CELL.0 + 2 * RIM) * scale;
                let h = (rows * CELL.1 + 2 * RIM) * scale;
                CORNER_HIGH.store(h.min(height), Ordering::Relaxed);
                (0, 0, w, h, 0u64)
            }
            None => {
                let (w, h) = size(scale);
                (width.saturating_sub(w) / 2, height.saturating_sub(h) / 2, w, h, 1u64)
            }
        };
        let dirty = self.changed || self.painted != line;
        Some((
            super::panel::HudPaint { x, y, w, h, bpp, dirty, tag },
            line,
        ))
    }

    /// Paints the tight `fps_line` rect or full `F1` menu into `out` and clears the dirty flag.
    #[cfg(feature = "vulkan")]
    pub(crate) fn vk_paint(
        &mut self,
        height: u32,
        w: u32,
        h: u32,
        line: Option<String>,
        colours: [&[u8]; 2],
        out: &mut Vec<u8>,
    ) {
        let scale = (height / 540).max(1);
        let pitch = w as usize * colours[0].len();
        let lines: Vec<String> = match &line {
            Some(l) => l.split('\n').take(LINES as usize).map(String::from).collect(),
            None => self.lines(),
        };
        painted_rect_into(&lines, w, h, scale, colours, pitch, out);
        self.painted = line;
        self.changed = false;
    }
}

/// `text` as one single-quoted string of the Windows PowerShell line
/// [`Menu::restart`] starts the launcher with, every quote in it doubled
/// (apps/victory's play.rs quotes `VICTORY_MENU_ARGS` by the same rule).
/// PowerShell ends such a string at a typographic single quote as it does at
/// the plain one: with only `'` doubled, a launcher under a folder named with
/// U+2019 left "The string is missing the terminator" in place of a restart.
fn single_quoted(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('\'');
    for c in text.chars() {
        // (U+2018 to U+201B: the four PowerShell reads as `'`.)
        if matches!(c, '\'' | '\u{2018}'..='\u{201B}') {
            out.push(c);
        }
        out.push(c);
    }
    out.push('\'');
    out
}

/// The mouse and keyboard bindings (`bindings.ini`, F1's MOUSE AND KEYBOARD) as KEY BINDINGS
/// edits them: a line's keys replaced by the one pressed, written at once.
mod binds {
    use std::path::PathBuf;
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;

    pub(super) const SENSITIVITY: &str = "Sensitivity";
    /// The name in the file, and on the line.
    pub(super) const ROWS: [(&str, &str); 21] = [
        ("MoveUp", "MOVE FORWARD"),
        ("MoveDown", "MOVE BACK"),
        ("MoveLeft", "MOVE LEFT"),
        ("MoveRight", "MOVE RIGHT"),
        ("RT", "RT (SHOOT, ACCELERATE)"),
        ("LT", "LT (AIM, BRAKE)"),
        ("A", "A (CONFIRM)"),
        ("B", "B (BACK)"),
        ("X", "X"),
        ("Y", "Y (CAR IN OR OUT)"),
        ("LB", "LB"),
        ("RB", "RB"),
        ("LS", "LEFT STICK CLICK"),
        ("RS", "RIGHT STICK CLICK"),
        ("Menu", "MENU"),
        ("View", "VIEW"),
        ("DpadUp", "D-PAD UP"),
        ("DpadDown", "D-PAD DOWN"),
        ("DpadLeft", "D-PAD LEFT"),
        ("DpadRight", "D-PAD RIGHT"),
        (SENSITIVITY, "MOUSE SENSITIVITY"),
    ];

    pub(super) struct Binds {
        file: PathBuf,
        text: String,
        pub(super) at: usize,
        /// Waiting for a key: what was held when the wait began (it must be let go first).
        pub(super) waiting: Option<[bool; 256]>,
    }

    impl Binds {
        /// The file the game was started with (VICTORY_MNK_BINDINGS), if any.
        pub(super) fn open() -> Option<Binds> {
            let file = PathBuf::from(std::env::var_os("VICTORY_MNK_BINDINGS")?);
            let text = std::fs::read_to_string(&file).ok()?;
            Some(Binds { file, text, at: 0, waiting: None })
        }

        #[cfg(test)]
        pub(super) fn of(text: &str) -> Binds {
            Binds { file: PathBuf::new(), text: text.to_owned(), at: 0, waiting: None }
        }

        /// What the file sets `name` to, upper case ("" if nothing).
        pub(super) fn value(&self, name: &str) -> String {
            self.text.lines().find_map(|l| setting(l, name)).map(|v| v.trim().to_ascii_uppercase()).unwrap_or_default()
        }

        /// `name` set to `value` (its first line replaced, others of it dropped), written.
        pub(super) fn set(&mut self, name: &str, value: &str) -> bool {
            self.text = with(&self.text, name, value);
            let written = std::fs::write(&self.file, &self.text).is_ok();
            if written {
                crate::MNK_BINDINGS_CHANGED.fetch_add(1, Relaxed);
            }
            written
        }

        /// The sensitivity a step up or down (0.015 each), written; the new value.
        pub(super) fn sensitivity(&mut self, step: isize) -> Option<String> {
            let now = self.value(SENSITIVITY).parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0).unwrap_or(0.135);
            let next = format!("{:.3}", (now + 0.015 * step as f32).clamp(0.015, 1.5));
            self.set(SENSITIVITY, &next).then_some(next)
        }

        pub(super) fn listen(&mut self) {
            self.waiting = Some(held());
        }

        /// While waiting: a key or mouse button pressed since (not Esc, which cancels, nor F1).
        pub(super) fn heard(&mut self) -> Option<u8> {
            let was = self.waiting.as_mut()?;
            let now = held();
            let key = (1..255).find(|&vk| now[vk] && !was[vk] && !matches!(vk, 0x1B | 0x70)).map(|vk| vk as u8);
            *was = now;
            if key.is_some() {
                self.waiting = None;
            }
            key
        }
    }

    fn held() -> [bool; 256] {
        let mut down = [false; 256];
        for (vk, d) in down.iter_mut().enumerate().skip(1).take(254) {
            // SAFETY: a plain query.
            *d = unsafe { GetAsyncKeyState(vk as i32) } < 0;
        }
        down
    }

    /// The value of a `name = value` line (case aside), comments cut.
    fn setting<'a>(line: &'a str, name: &str) -> Option<&'a str> {
        let (k, v) = line.split('#').next()?.split_once('=')?;
        k.trim().eq_ignore_ascii_case(name).then_some(v)
    }

    fn with(text: &str, name: &str, value: &str) -> String {
        let end = if text.contains("\r\n") { "\r\n" } else { "\n" };
        let mut out: Vec<String> = Vec::new();
        let mut done = false;
        for line in text.lines() {
            if setting(line, name).is_some() {
                if !done {
                    out.push(format!("{name} = {value}"));
                    done = true;
                }
                continue;
            }
            out.push(line.to_owned());
        }
        if !done {
            out.push(format!("{name} = {value}"));
        }
        out.join(end) + end
    }

    /// A key as the bindings file names it (what the input module reads).
    pub(super) fn name(vk: u8) -> String {
        match vk {
            b'A'..=b'Z' | b'0'..=b'9' => (vk as char).to_string(),
            1 => "Mouse1".into(),
            2 => "Mouse2".into(),
            4 => "Mouse3".into(),
            5 => "Mouse4".into(),
            6 => "Mouse5".into(),
            8 => "Backspace".into(),
            9 => "Tab".into(),
            13 => "Enter".into(),
            16 => "Shift".into(),
            17 => "Ctrl".into(),
            18 => "Alt".into(),
            32 => "Space".into(),
            37 => "Left".into(),
            38 => "Up".into(),
            39 => "Right".into(),
            40 => "Down".into(),
            _ => format!("0x{vk:02X}"),
        }
    }

    #[cfg(test)]
    pub(super) fn edited(text: &str, name: &str, value: &str) -> String {
        with(text, name, value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keybinds::control as bind;

    /// The tests that change where the settings file is
    /// (`VICTORY_MENU_FILE`, `VICTORY_HOME`) take this first: run side by
    /// side, one saved into the other's file.
    static SETTINGS_FILE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The restart line's program path: every quote PowerShell knows doubled.
    #[test]
    fn the_program_path_doubles_every_quote() {
        assert_eq!(single_quoted(r"C:\games\victory.exe"), r"'C:\games\victory.exe'");
        assert_eq!(single_quoted(r"C:\it's\victory.exe"), r"'C:\it''s\victory.exe'");
        assert_eq!(
            single_quoted("a\u{2018}b\u{2019}c\u{201A}d\u{201B}"),
            "'a\u{2018}\u{2018}b\u{2019}\u{2019}c\u{201A}\u{201A}d\u{201B}\u{201B}'"
        );
    }

    /// Every setting says what it does under the list, in lines that fit the box and that the
    /// menu's letters can draw.
    #[test]
    fn every_line_says_what_it_does() {
        use super::{
            ABOUT_CLOSE, ABOUT_RESET, ABOUT_SAVE_NEXT, ABOUT_SAVE_RESTART, COLUMNS, ITEMS, about_item, glyph,
        };
        let fits = |line: &str| {
            assert!(line.chars().count() <= COLUMNS as usize, "too long: {line}");
            for c in line.chars() {
                assert!(c == ' ' || (c.is_ascii() && glyph(c as u8) != glyph(b'#')), "{c:?} in {line}");
            }
        };
        // (The HDR rows say what this run's output is, `crate::hdr::about`, not a line of their own.)
        for item in ITEMS.iter().filter(|i| !super::HDR_ROWS.contains(&i.var)) {
            let about = about_item(item.var);
            assert!(!about[0].is_empty(), "{} ({}) says nothing", item.label, item.var);
            about.iter().for_each(|l| fits(l));
        }
        for about in [ABOUT_SAVE_RESTART, ABOUT_SAVE_NEXT, ABOUT_RESET, ABOUT_CLOSE] {
            about.iter().for_each(|l| fits(l));
        }
    }

    #[test]
    fn gray_shadow_lift_is_live_and_saved_as_a_percentage() {
        struct Restore(Vec<(&'static str, Option<std::ffi::OsString>)>);
        impl Drop for Restore {
            fn drop(&mut self) {
                for (key, value) in &self.0 {
                    // SAFETY: restore the two variables changed by this Windows-only test.
                    unsafe {
                        match value {
                            Some(value) => std::env::set_var(key, value),
                            None => std::env::remove_var(key),
                        }
                    }
                }
            }
        }
        let _file = SETTINGS_FILE.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = Restore(["VICTORY_MENU_FILE", "VICTORY_SHADOW_LIFT"].map(|key| (key, std::env::var_os(key))).into());
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("victory-settings.txt");
        // SAFETY: the focused test runs serially; Windows serializes environment access.
        unsafe {
            std::env::set_var("VICTORY_MENU_FILE", &file);
            std::env::remove_var("VICTORY_SHADOW_LIFT");
        }
        let row = ITEMS.iter().position(|i| i.var == "VICTORY_SHADOW_LIFT").unwrap();
        // The settings, then the keys' rows, as `Menu::new` lays them out.
        let values: Vec<String> = ITEMS.iter().map(|i| i.var).chain(BINDS.iter().map(|b| b.var)).map(get).collect();
        let mut menu = Menu { started: values.clone(), values, at: row, note: String::new(), changed: true, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, capturing: None };
        assert_eq!(shown_value(&ITEMS[row], ""), "0% (OFF)");
        assert!(live(&ITEMS[row]));
        for percent in 1..=10 {
            menu.change_and_save(row, 1);
            // The same value reader feeds every newly recorded composition.
            assert!((crate::compose::shadow_lift() - percent as f32 * 0.03).abs() < 0.000001);
            assert_eq!(menu.note, "SAVED. ON NOW");
            let saved = std::fs::read_to_string(&file).unwrap();
            assert!(saved.lines().any(|line| line == format!("VICTORY_SHADOW_LIFT={}", menu.values[row])));
        }
        assert!(menu.lines().iter().any(|line| line.contains("100% (MAX)") && line.contains("LIVE")));
        menu.change_and_save(row, 1);
        assert_eq!(crate::compose::shadow_lift(), 0.0);
        assert!(std::fs::read_to_string(&file).unwrap().contains("VICTORY_SHADOW_LIFT=0\r\n"));
        menu.change_and_save(row, -1);
        assert_eq!(crate::compose::shadow_lift(), 0.3);
    }

    /// A mark that lands ends the warm-up; one that cannot (here, beside a
    /// file of the same name) does not: the launcher arms a new warm-up
    /// whenever no mark exists, and a restart without one would come back
    /// here for ever.
    #[test]
    fn a_mark_that_cannot_be_written_does_not_end_the_warm_up() {
        let dir = tempfile::tempdir().unwrap();
        let blocked = dir.path().join("a file");
        std::fs::write(&blocked, b"not a folder").unwrap();
        assert!(mark_written(&dir.path().join("warmed").join("mark")));
        assert!(!mark_written(&blocked.join("mark")));
    }

    #[test]
    fn preload_restart_preserves_paths_and_working_directory() {
        // A successful menu restart exits its process. Only the child takes that path.
        const RESULT: &str = "VICTORY_TEST_PRELOAD_RESTART_RESULT";
        if std::env::var_os(RESULT).is_some() {
            let mut menu = Menu::new();
            menu.restart(Then::Preload);
            panic!("restart returned: {}", menu.note);
        }

        let tmp = tempfile::tempdir().unwrap();
        let original = tmp.path().join("Launcher 雪");
        let game_dir = tmp.path().join("Game directory");
        std::fs::create_dir(&original).unwrap();
        std::fs::create_dir(&game_dir).unwrap();
        let play = original.join("Player’s launcher.ps1");
        let title = game_dir.join("Player’s game.exe");
        let result = tmp.path().join("result.txt");
        std::fs::write(original.join("launcher.txt"), "").unwrap();
        std::fs::write(
            &play,
            r#"param([string]$Exe)
[IO.File]::WriteAllLines($env:VICTORY_TEST_PRELOAD_RESTART_RESULT, [string[]]@(
    $Exe, $env:VICTORY_PRELOAD, (Test-Path -LiteralPath '.\launcher.txt')
))
"#,
        )
        .unwrap();
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg(std::thread::current().name().unwrap())
            .current_dir(game_dir)
            .env(RESULT, &result)
            .env("VICTORY_MENU_PLAY", play)
            .env("VICTORY_MENU_EXE", &title)
            .env("VICTORY_MENU_ARGS", "-Exe $env:VICTORY_MENU_EXE")
            .env("VICTORY_MENU_CWD", original)
            .env_remove("VICTORY_PRELOAD")
            .status()
            .unwrap();
        assert!(status.success(), "menu process exited with {status}");
        let began = std::time::Instant::now();
        loop {
            if let Ok(text) = std::fs::read_to_string(&result)
                && text.ends_with('\n')
            {
                assert_eq!(
                    text.lines().collect::<Vec<_>>(),
                    [title.to_str().unwrap(), "1", "True"]
                );
                break;
            }
            assert!(
                began.elapsed() < std::time::Duration::from_secs(30),
                "the restarted launcher did not report"
            );
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }

    #[test]
    fn selection_marker_is_filled_without_changing_value_brackets() {
        let lines = ["> >".to_owned(), "  >".to_owned()];
        let center_y = RIM + GLYPH.1 / 2;
        for x in 0..GLYPH.0 {
            assert!(lit(&lines, RIM + x, center_y));
            assert_eq!(lit(&lines, RIM + 2 * CELL.0 + x, center_y), x == GLYPH.0 - 1);
            assert!(!lit(&lines, RIM + x, center_y + CELL.1));
        }
    }

    #[test]
    fn a_change_is_saved_at_once_however_the_game_was_started() {
        let _file = SETTINGS_FILE.lock().unwrap_or_else(|e| e.into_inner());
        let home = std::env::temp_dir().join(format!("victory-menu-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        // SAFETY: no other test in this crate reads these two.
        unsafe {
            std::env::remove_var("VICTORY_MENU_FILE");
            std::env::set_var("VICTORY_HOME", &home);
        }
        // One value per setting and one per key binding, as `save` walks both.
        let mut menu = Menu { values: vec![String::new(); ITEMS.len() + BINDS.len()], started: Vec::new(), at: 0, note: String::new(), changed: false, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, capturing: None };
        menu.started = menu.values.clone();
        let dlss = ITEMS.iter().position(|i| i.var == "VICTORY_MENU_DLSS").expect("in the menu");
        menu.change_and_save(dlss, 1);
        let text = std::fs::read_to_string(home.join("victory-settings.txt")).expect("saved without a save line");
        assert!(text.contains("VICTORY_MENU_DLSS=quality"), "{text}");
        assert_eq!(menu.note, "SAVED. APPLIES WHEN VICTORY.EXE STARTS THE GAME");
        // A key row is saved at once too ('P' is no control's default), and
        // its note names the key; its default back saves an empty value.
        let line = |text: &str| text.lines().find_map(|l| l.strip_prefix(BINDS[bind::A].var).and_then(|v| v.strip_prefix('=')).map(str::to_owned));
        menu.bind(bind::A, Some(b'P'));
        let text = std::fs::read_to_string(home.join("victory-settings.txt")).expect("the key saved");
        assert_eq!(line(&text), Some(keybinds::value(b'P')), "{text}");
        assert!(text.contains("VICTORY_MENU_DLSS=quality"), "{text}");
        assert!(menu.note.ends_with("IS NOW P"), "{}", menu.note);
        menu.bind(bind::A, None);
        let text = std::fs::read_to_string(home.join("victory-settings.txt")).expect("the default saved");
        assert_eq!(line(&text), Some(String::new()), "{text}");
        assert_eq!(keybinds::key(bind::A), BINDS[bind::A].default);
        // A later start may have no NVIDIA files. An unrelated F1 edit must merge with
        // the settings on disk, even if that launcher showed DLSS as off.
        menu.values[dlss] = "off".to_owned();
        let fps = ITEMS.iter().position(|i| i.var == "VICTORY_MENU_FPS").expect("in the menu");
        menu.values[fps] = "120".to_owned();
        menu.started = menu.values.clone();
        menu.change_and_save(fps, 1);
        let text = std::fs::read_to_string(home.join("victory-settings.txt")).unwrap();
        assert!(text.lines().any(|line| line == "VICTORY_MENU_DLSS=quality"));
        assert!(text.lines().any(|line| line == "VICTORY_MENU_FPS=60"));

        // Every note fits the box and has its letters.
        for note in [menu.note.as_str(), "SAVED. ON NOW", "SAVED. APPLIES AT THE NEXT START", "NO FOLDER FOR THE SETTINGS FILE"] {
            assert!(note.len() <= COLUMNS as usize, "{note}");
            assert!(note.bytes().all(|c| glyph(c) != glyph(b'#')), "{note}");
        }
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn every_line_fits_and_every_character_has_a_picture() {
        let mut menu = Menu { values: vec![String::new(); ITEMS.len() + BINDS.len()], started: Vec::new(), at: 0, note: String::new(), changed: false, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, capturing: None };
        menu.started = menu.values.clone();
        for at in 0..TOTAL {
            menu.at = at;
            // a key's line both as it is and while it waits for a key
            menu.capturing = bind_at(at);
            for line in menu.lines() {
                assert!(line.len() <= COLUMNS as usize, "{line}");
                for c in line.bytes() {
                    assert_ne!(glyph(c.to_ascii_uppercase()), glyph(b'#'), "{line}: {}", c as char);
                }
            }
        }
    }

    #[test]
    fn loading_lines_have_a_picture_for_every_character() {
        // constructed numbers, all four lines shown
        let text = crate::loading::render([1234, 5, 6, 7]);
        for c in text.bytes().filter(|&c| c != b'\n') {
            assert_ne!(glyph(c.to_ascii_uppercase()), glyph(b'#'), "{}", c as char);
        }
        let longest = text.split('\n').map(|l| l.chars().count()).max().unwrap_or(0);
        assert!(longest <= COLUMNS as usize, "{text}");
    }

    #[test]
    fn the_link_is_always_right_under_the_note() {
        let mut menu = Menu { values: vec![String::new(); ITEMS.len() + BINDS.len()], started: Vec::new(), at: 0, note: String::new(), changed: false, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, capturing: None };
        menu.started = menu.values.clone();
        for note in ["", "SAVED"] {
            menu.note = note.to_owned();
            for at in 0..TOTAL {
                menu.at = at;
                let lines = menu.lines();
                assert_eq!(lines.len(), LINES as usize);
                let n = lines.len();
                assert!(lines[n - 2].starts_with("* = CHANGED") || lines[n - 2] == note, "{}", lines[n - 2]);
                assert_eq!(lines[n - 1], REPO);
                // What a preload costs, what MFG Unlocker is, and what HDR is doing now, is said
                // while its line is picked, and only then.
                let about = &lines[n - 5..n - 2];
                if at == ACTS + PRELOAD {
                    assert_eq!(about, ABOUT_PRELOAD);
                } else if at == ACTS + CLEAR {
                    assert_eq!(about, ABOUT_CLEAR);
                } else if at == ACTS + EXPORT {
                    assert_eq!(about, ABOUT_EXPORT);
                } else if at == ACTS + IMPORT {
                    assert_eq!(about, ABOUT_IMPORT);
                } else if at < ITEMS.len() && ITEMS[at].var == MFG {
                    assert_eq!(about, ABOUT_MFG);
                } else if at < ITEMS.len() && HDR_ROWS.contains(&ITEMS[at].var) {
                    assert_eq!(about, crate::hdr::about());
                } else if at < ITEMS.len() && ITEMS[at].var == S_RES {
                    assert_eq!(about, ABOUT_S_RES);
                } else if at < ITEMS.len() && ITEMS[at].var == FORCE_MFG {
                    assert_eq!(about, ABOUT_FORCE_MFG);
                } else if at < ITEMS.len() && ITEMS[at].var == "VICTORY_SHADOW_LIFT" {
                    assert_eq!(about, ABOUT_SHADOW_LIFT);
                } else if at < ITEMS.len() {
                    // DLSS and FRAME GENERATION may show their own notes instead.
                    if !matches!(ITEMS[at].var, DLSS | FRAMEGEN) {
                        assert_eq!(about, about_item(ITEMS[at].var));
                    }
                } else if at < ACTS {
                    // A key's row says nothing more: its name and key are on it.
                    assert_eq!(about, [""; 3]);
                } else if at == ACTS {
                    assert_eq!(about, ABOUT_SAVE_RESTART);
                } else if at == ACTS + 1 {
                    assert_eq!(about, ABOUT_SAVE_NEXT);
                } else if at == ACTS + RESET {
                    assert_eq!(about, ABOUT_RESET);
                } else {
                    assert_eq!(about, ABOUT_CLOSE);
                }
            }
        }
        assert_eq!(ACTIONS[PRELOAD], "PRELOAD SHADERS (RESTARTS THE GAME)");
        assert!(CONFIRM_PRELOAD.len() <= COLUMNS as usize);
        assert_eq!(ACTIONS[CLEAR], "CLEAR SHADER CACHE (RESTARTS THE GAME)");
        assert_eq!(ACTIONS[RESET], "RESET ALL TO PLAY DEFAULTS");
        assert_eq!(ACTIONS[EXPORT], "EXPORT SAVE (TO SAVES IN THE GAME FOLDER)");
        assert_eq!(ACTIONS[IMPORT], "IMPORT SAVE (PICK FROM SAVES)");
        let pick = [PICK_TITLE, PICK_HELP, PICK_NONE, PICK_BACK, CONFIRM_IMPORT, "IMPORT FAILED: THAT ZIP IS DAMAGED OR NOT A SAVE"];
        for line in ABOUT_EXPORT.iter().chain(&ABOUT_IMPORT).chain(&ABOUT_PICK).chain(&ABOUT_CLEAR).chain(&pick).chain(&[CONFIRM_CLEAR]) {
            assert!(line.len() <= COLUMNS as usize, "{line}");
            assert!(line.bytes().all(|c| glyph(c) != glyph(b'#')), "{line}");
        }
        assert!(ABOUT_MFG.iter().all(|l| l.len() <= COLUMNS as usize));
        assert!(ABOUT_FORCE_MFG.iter().all(|l| l.len() <= COLUMNS as usize && l.bytes().all(|c| glyph(c) != glyph(b'#'))));
        for line in ABOUT_NO_DLSS {
            assert!(line.len() <= COLUMNS as usize && line.bytes().all(|c| glyph(c) != glyph(b'#')), "{line}");
        }
        // DLSS download instructions must not depend on the test process environment.
        let dlss = ITEMS.iter().position(|i| i.var == DLSS).expect("in the menu");
        menu.at = dlss;
        menu.values[dlss] = "quality".to_owned();

        let lines = menu.lines_with_streamline(false);
        assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_NO_DLSS);

        // With the files there, or with DLSS off: what DLSS is.
        let lines = menu.lines_with_streamline(true);
        assert_eq!(&lines[lines.len() - 5..lines.len() - 2], about_item(DLSS));

        menu.values[dlss] = "off".to_owned();
        for configured in [false, true] {
            let lines = menu.lines_with_streamline(configured);
            assert_eq!(&lines[lines.len() - 5..lines.len() - 2], about_item(DLSS));
        }
        assert_eq!(ITEMS.iter().filter(|i| i.var == MFG).count(), 1);
        // Frame generation turned on in a run started without it (no Streamline in tests): a
        // restart is required, and the menu says so; OFF needs no word.
        for line in ABOUT_FRAMEGEN_RESTART {
            assert!(line.len() <= COLUMNS as usize && line.bytes().all(|c| glyph(c) != glyph(b'#')), "{line}");
        }
        let fg = ITEMS.iter().position(|i| i.var == FRAMEGEN).expect("in the menu");
        menu.at = fg;
        menu.values[fg] = "0".to_owned();
        menu.change(fg, 1);
        assert_eq!(menu.values[fg], "2");
        assert_eq!(menu.note, "RESTART REQUIRED TO ENABLE FRAME GENERATION");
        let lines = menu.lines();
        assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_FRAMEGEN_RESTART);
        menu.change(fg, -1);
        assert!(menu.note.is_empty());
        let lines = menu.lines();
        assert_eq!(&lines[lines.len() - 5..lines.len() - 2], about_item(FRAMEGEN));
        // each HDR row is in the menu once
        for var in HDR_ROWS {
            assert_eq!(ITEMS.iter().filter(|i| i.var == var).count(), 1, "{var}");
        }
    }

    #[test]
    fn every_hdr_line_fits_and_has_a_picture() {
        for status in crate::hdr::every_status() {
            for line in crate::hdr::about_of(&status) {
                assert!(line.len() <= COLUMNS as usize, "{line}");
                assert!(line.bytes().all(|c| glyph(c) != glyph(b'#')), "{line}");
            }
        }
        // every value of the HDR rows fits beside the longest label
        for item in ITEMS.iter().filter(|i| HDR_ROWS.contains(&i.var)) {
            for (_, shown) in item.values {
                let line = format!("> {:<27} < {shown} > *", item.label);
                assert!(line.len() <= COLUMNS as usize, "{line}");
                assert!(line.bytes().all(|c| glyph(c) != glyph(b'#')), "{line}");
            }
        }
    }

    #[test]
    fn the_picture_line_is_the_consoles() {
        let mut menu = Menu { values: vec![String::new(); ITEMS.len() + BINDS.len()], started: Vec::new(), at: 0, note: String::new(), changed: false, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, capturing: None };
        menu.started = menu.values.clone();
        let at = |var: &str| ITEMS.iter().position(|i| i.var == var).expect("in the menu");
        let (console, x, s, dlss) = (at(CONSOLE), at(X_RES), at(S_RES), at(DLSS));
        let shown = |menu: &Menu, label: &str| menu.lines().iter().any(|l| l.contains(label));
        "series-x".clone_into(&mut menu.values[console]);
        assert!(shown(&menu, "SERIES X PICTURE") && !shown(&menu, "SERIES S PICTURE"));
        // down from the console: the Series X line, never the hidden one
        menu.at = console;
        assert_eq!(menu.step(1), x);
        assert!(!menu.rows().contains(&s));
        "series-s".clone_into(&mut menu.values[console]);
        assert!(shown(&menu, "SERIES S PICTURE") && !shown(&menu, "SERIES X PICTURE"));
        assert_eq!(menu.step(1), s);
        assert_eq!(menu.step(-1), console - 1);
        // the size and DLSS's mode follow each other on Series S
        "quality".clone_into(&mut menu.values[dlss]);
        "720".clone_into(&mut menu.values[s]);
        menu.change(s, 1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("626", "balanced"));
        menu.change(s, 1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("540", "performance"));
        menu.change(dlss, -2);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("720", "quality"));
        // DLSS off is 720, and 720 leaves it off; another size turns DLSS on at its mode
        menu.change(dlss, -1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("720", "off"));
        menu.change(s, -1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("360", "ultraperformance"));
        // no DLAA on Series S: no 1080, and the DLSS line goes past DLAA both ways
        assert!(ITEMS[s].values.iter().all(|(v, _)| *v != "1080"));
        menu.change(dlss, 1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("720", "off"));
        menu.change(dlss, -1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("360", "ultraperformance"));
        // Series X keeps DLAA; picked there, it is 720 at quality once the console is Series S
        "series-x".clone_into(&mut menu.values[console]);
        menu.change(dlss, 1);
        assert_eq!(menu.values[dlss], "dlaa");
        menu.change(console, 1);
        assert_eq!(menu.values[console], "series-s");
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("720", "quality"));
        "off".clone_into(&mut menu.values[dlss]);
        "626".clone_into(&mut menu.values[s]);
        menu.change(s, -1);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("720", "off"));
        menu.change(s, 2);
        assert_eq!((menu.values[s].as_str(), menu.values[dlss].as_str()), ("540", "performance"));
        menu.at = s;
        assert_eq!(&menu.lines()[menu.lines().len() - 5..menu.lines().len() - 2], ABOUT_S_RES);
        for line in ABOUT_S_RES {
            assert!(line.len() <= COLUMNS as usize && line.bytes().all(|b| glyph(b) != glyph(b'#') || b == b'#'), "{line}");
        }
    }

    #[test]
    fn key_bindings_are_shown_and_written() {
        let text = "# keys\r\nSensitivity = 0.135\r\nRT = Mouse1\r\nY = F # car\r\nY = G\r\n";
        let edited = binds::edited(text, "Y", "E");
        assert_eq!(edited, "# keys\r\nSensitivity = 0.135\r\nRT = Mouse1\r\nY = E\r\n");
        assert!(binds::edited("A = Shift\n", "LB", "Tab").ends_with("LB = Tab\n"));
        let b = binds::Binds::of(&edited);
        assert_eq!((b.value("rt").as_str(), b.value("Y").as_str(), b.value("LB").as_str()), ("MOUSE1", "E", ""));
        assert_eq!((binds::name(b'W'), binds::name(1), binds::name(0xA2)), ("W".to_owned(), "Mouse1".to_owned(), "0xA2".to_owned()));
        let mut menu = Menu { values: vec![String::new(); ITEMS.len() + BINDS.len()], started: Vec::new(), at: 0, note: String::new(), changed: false, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: Some(b), capturing: None };
        menu.started = menu.values.clone();
        let mut fixed = [BINDS_TITLE, BINDS_HELP, BINDS_BACK, BINDS_OFF, "COULD NOT SAVE BINDINGS.INI", "MOUSE SENSITIVITY: 0.150"].map(str::to_owned).to_vec();
        fixed.extend(binds::ROWS.iter().map(|(_, l)| format!("PRESS A KEY OR MOUSE BUTTON: {l}")));
        for at in 0..=binds::ROWS.len() {
            menu.binds.as_mut().expect("shown").at = at;
            let lines = menu.lines();
            assert_eq!(lines.len(), 3 + ROWS + 1 + 3 + 2);
            assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_BINDS);
            assert!(lines.iter().any(|l| l.starts_with('>')));
            fixed.extend(lines);
        }
        for line in fixed.iter().map(String::as_str).chain(ABOUT_BINDS) {
            assert!(line.len() <= COLUMNS as usize, "{line}");
            for c in line.bytes() {
                assert_ne!(glyph(c.to_ascii_uppercase()), glyph(b'#'), "{line}: {}", c as char);
            }
        }
    }

    #[test]
    fn values_cycle_both_ways() {
        let mut menu = Menu { values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).chain(BINDS.iter().map(|_| String::new())).collect(), started: Vec::new(), at: 0, note: String::new(), changed: false, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, capturing: None };
        menu.started = menu.values.clone();
        let n = ITEMS[0].values.len();
        for _ in 0..n {
            menu.change(0, 1);
        }
        assert_eq!(menu.values[0], ITEMS[0].values[0].0);
        menu.change(0, -1);
        assert_eq!(menu.values[0], ITEMS[0].values[n - 1].0);
    }

    #[test]
    fn every_key_name_and_note_has_a_picture() {
        let mut menu = Menu { values: vec![String::new(); ITEMS.len() + BINDS.len()], started: Vec::new(), at: 0, note: String::new(), changed: false, painted: None, buffers: None, failed: false, imports: Vec::new(), import_at: 0, picking: false, binds: None, capturing: None };
        menu.started = menu.values.clone();
        // each usable key on the longest label, and the note it leaves
        for vk in (0..=0xFF_u8).filter(|&vk| keybinds::usable(vk)) {
            menu.values[ITEMS.len() + bind::RIGHT_STICK_RIGHT] = keybinds::value(vk);
            menu.at = ITEMS.len() + bind::RIGHT_STICK_RIGHT;
            menu.note = format!("{} IS ALSO {}", keybinds::name(vk), "RIGHT STICK RIGHT");
            for line in menu.lines() {
                assert!(line.len() <= COLUMNS as usize, "{line}");
                for c in line.bytes() {
                    assert_ne!(glyph(c.to_ascii_uppercase()), glyph(b'#'), "{line}: {}", c as char);
                }
            }
        }
    }

    #[test]
    fn a_saved_key_reads_back_and_the_default_saves_as_unset() {
        assert_eq!(bound_key(bind::A, ""), BINDS[bind::A].default);
        assert_eq!(bound_key(bind::A, &keybinds::value(b'P')), b'P');
        assert_eq!(bound_key(bind::A, "nonsense"), BINDS[bind::A].default);
    }

    #[test]
    fn vehicle_auto_center_zero_is_normalized_to_off() {
        let item = ITEMS.iter().find(|i| i.var == "VICTORY_VEHICLE_AUTO_CENTER").expect("in the menu");
        assert_eq!(shown_value(item, ""), "OFF");
        assert_eq!(shown_value(item, "1"), "ON");
        // SAFETY: isolated env var check inside menu unit tests.
        let prev = std::env::var_os("VICTORY_VEHICLE_AUTO_CENTER");
        unsafe { std::env::set_var("VICTORY_VEHICLE_AUTO_CENTER", "0") };
        let menu = Menu::new();
        let idx = ITEMS.iter().position(|i| i.var == "VICTORY_VEHICLE_AUTO_CENTER").unwrap();
        assert_eq!(menu.values[idx], "");
        assert_eq!(menu.started[idx], "");
        assert_eq!(shown_value(item, &menu.values[idx]), "OFF");
        unsafe {
            match prev {
                Some(v) => std::env::set_var("VICTORY_VEHICLE_AUTO_CENTER", v),
                None => std::env::remove_var("VICTORY_VEHICLE_AUTO_CENTER"),
            }
        }
    }

    #[test]
    fn a_shared_save_name_is_shown_in_letters_the_menu_has() {
        let names = vec!["save 2026-11-27 23-45-10.zip".to_owned(), "Jason's boat ~ 100% [\u{e9}] and a very long name that goes on and on.zip".to_owned()];
        let mut menu = Menu { values: vec![String::new(); ITEMS.len() + BINDS.len()], started: Vec::new(), at: ACTS + IMPORT, note: String::new(), changed: false, painted: None, buffers: None, failed: false, imports: names, import_at: 0, picking: true, binds: None, capturing: None };
        menu.started = menu.values.clone();
        let check = |menu: &Menu| {
            let lines = menu.lines();
            assert_eq!(lines.len(), LINES as usize);
            assert_eq!(lines[lines.len() - 1], REPO);
            assert_eq!(&lines[lines.len() - 5..lines.len() - 2], ABOUT_PICK);
            for line in &lines {
                assert!(line.len() <= COLUMNS as usize, "{line}");
                assert!(line.bytes().all(|c| glyph(c.to_ascii_uppercase()) != glyph(b'#')), "{line}");
            }
            lines
        };
        let lines = check(&menu);
        assert!(lines.iter().any(|l| l == "> SAVE 2026-11-27 23-45-10.ZIP"), "{lines:?}");
        assert!(lines.iter().any(|l| l == &format!("  {PICK_BACK}")), "{lines:?}");
        menu.import_at = 1;
        check(&menu);
        menu.import_at = 2;
        assert!(check(&menu).iter().any(|l| l == &format!("> {PICK_BACK}")));
        // Many saves: the list scrolls and the box keeps its size.
        menu.imports = (0..50).map(|i| format!("save {i}.zip")).collect();
        for at in [0, 25, 49, 50] {
            menu.import_at = at;
            let lines = check(&menu);
            let picked = if at == 50 { format!("> {PICK_BACK}") } else { format!("> SAVE {at}.ZIP") };
            assert!(lines.contains(&picked), "{at}: {lines:?}");
        }
        menu.imports.clear();
        menu.import_at = 0;
        let lines = check(&menu);
        assert!(lines.iter().any(|l| l == PICK_NONE));
        assert!(lines.iter().any(|l| l == &format!("> {PICK_BACK}")));
    }

    #[test]
    fn a_restart_asks_its_start_for_what_it_was_picked_for() {
        assert_eq!(Then::Play.switch(), "");
        assert_eq!(Then::Preload.switch(), "$env:VICTORY_PRELOAD='1'; ");
        assert_eq!(Then::ClearShaders.switch(), "$env:VICTORY_CLEAR_SHADERS='1'; ");
    }

    #[test]
    fn fps_line_mode_parses_compact_detailed_and_off() {
        assert_eq!(parse_fps_line_mode(None), FPS_LINE_COMPACT);
        assert_eq!(parse_fps_line_mode(Some("")), FPS_LINE_COMPACT);
        assert_eq!(parse_fps_line_mode(Some("1")), FPS_LINE_COMPACT);
        assert_eq!(parse_fps_line_mode(Some("compact")), FPS_LINE_COMPACT);
        assert_eq!(parse_fps_line_mode(Some("2")), FPS_LINE_DETAILED);
        assert_eq!(parse_fps_line_mode(Some("DETAILED")), FPS_LINE_DETAILED);
        assert_eq!(parse_fps_line_mode(Some("full")), FPS_LINE_DETAILED);
        assert_eq!(parse_fps_line_mode(Some("0")), FPS_LINE_OFF);
        assert_eq!(parse_fps_line_mode(Some("off")), FPS_LINE_OFF);
    }

    #[test]
    fn vulkan_fps_line_modes_fit_width_and_have_valid_glyphs() {
        use crate::vk_mvfg::MvfgMode;
        let loading = crate::loading::render([120, 3, 14, 2]);
        let cases = [
            (FPS_LINE_COMPACT, MvfgMode::Off, VK_MVFG_STATE_OFF, false, 0),
            (FPS_LINE_COMPACT, MvfgMode::X2, VK_MVFG_STATE_OFA, false, 0),
            (FPS_LINE_COMPACT, MvfgMode::X2, VK_MVFG_STATE_CMP, false, 0),
            (FPS_LINE_COMPACT, MvfgMode::X2, VK_MVFG_STATE_BYPASS, true, 0),
            (FPS_LINE_COMPACT, MvfgMode::X3, VK_MVFG_STATE_OFA, false, 18),
            (FPS_LINE_DETAILED, MvfgMode::Off, VK_MVFG_STATE_OFF, false, 0),
            (FPS_LINE_DETAILED, MvfgMode::X2, VK_MVFG_STATE_OFA, false, 7),
            (FPS_LINE_DETAILED, MvfgMode::X3, VK_MVFG_STATE_BYPASS, true, 42),
        ];
        for (mode, mvfg_mode, mvfg_state, gate, pso_pending) in cases {
            let text = format_vk_fps_line(
                mode,
                27.4,
                54.8,
                mvfg_mode,
                mvfg_state,
                gate,
                (52u64 << 30) / 10,
                8u64 << 30,
                9.1,
                11.2,
                9.4,
                1.4,
                pso_pending,
                &loading,
            );
            let lines: Vec<&str> = text.split('\n').collect();
            if mode == FPS_LINE_DETAILED {
                assert!(lines[1].starts_with("RAM 9.1G  REC 11.2"), "{text}");
            }
            if pso_pending > 0 {
                assert!(lines.iter().any(|l| *l == format!("SHADERS: {pso_pending}")), "{text}");
            }
            for line in lines {
                assert!(line.len() <= COLUMNS as usize, "too wide: {line}");
                for b in line.bytes() {
                    assert_ne!(glyph(b.to_ascii_uppercase()), glyph(b'#'), "bad glyph {b:?} in {line}");
                }
            }
        }
        // Check exact compact formats from #541/#570.
        assert_eq!(
            format_vk_fps_line(FPS_LINE_COMPACT, 27.4, 27.4, MvfgMode::Off, VK_MVFG_STATE_OFF, false, (52u64 << 30) / 10, 8u64 << 30, 0.0, 0.0, 0.0, 0.0, 0, ""),
            "FPS: 27.4 (36.5 MS)  VRAM 5.2/8.0G"
        );
        assert_eq!(
            format_vk_fps_line(FPS_LINE_COMPACT, 27.4, 54.8, MvfgMode::X2, VK_MVFG_STATE_OFA, false, (52u64 << 30) / 10, 8u64 << 30, 0.0, 0.0, 0.0, 0.0, 0, ""),
            "FPS: 27.4 (54.8 OUT 2X OFA)  VRAM 5.2/8.0G"
        );
        assert_eq!(
            format_vk_fps_line(FPS_LINE_COMPACT, 27.4, 54.8, MvfgMode::X2, VK_MVFG_STATE_CMP, false, (52u64 << 30) / 10, 8u64 << 30, 0.0, 0.0, 0.0, 0.0, 0, ""),
            "FPS: 27.4 (54.8 OUT 2X CMP)  VRAM 5.2/8.0G"
        );
        assert_eq!(
            format_vk_fps_line(FPS_LINE_COMPACT, 27.4, 27.4, MvfgMode::X2, VK_MVFG_STATE_BYPASS, true, (52u64 << 30) / 10, 8u64 << 30, 0.0, 0.0, 0.0, 0.0, 0, ""),
            "FPS: 27.4 (BYPASS 2X)  VRAM 5.2/8.0G"
        );
    }

    #[test]
    fn vulkan_f1_menu_hides_d3d12_rows_and_exposes_vulkan_rows_with_valid_glyphs() {
        let mut menu = Menu {
            values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).chain(BINDS.iter().map(|_| String::new())).collect(),
            started: Vec::new(),
            at: 0,
            note: String::new(),
            changed: false,
            painted: None,
            buffers: None,
            failed: false,
            imports: Vec::new(),
            import_at: 0,
            picking: false,
            binds: None,
            capturing: None,
        };
        menu.started = menu.values.clone();
        let vk_rows = menu.rows_for(true);
        let d3d_rows = menu.rows_for(false);
        // Top 8 Vulkan rows appear in exact blueprint order.
        let expected_top = [
            "VICTORY_FPS_LINE",
            "VICTORY_PANEL",
            "VICTORY_VK_FRAMEGEN",
            "VICTORY_VK_MVFG_MIN_FPS",
            "VICTORY_VK_SHARPEN",
            "VICTORY_RENDER_SCALE",
            "VICTORY_BVH_NO_HIT",
            "VICTORY_ADVISOR",
        ];
        for (pos, var) in expected_top.iter().enumerate() {
            assert_eq!(ITEMS[vk_rows[pos]].var, *var, "top row {pos}");
        }
        // D3D12-only rows are hidden on Vulkan, and Vulkan-only rows are hidden on D3D12.
        for var in D3D12_ONLY_VARS {
            let idx = ITEMS.iter().position(|i| i.var == var).expect(var);
            assert!(!vk_rows.contains(&idx), "D3D12 row leaked into Vulkan F1: {var}");
        }
        for var in VK_ONLY_VARS {
            let idx = ITEMS.iter().position(|i| i.var == var).expect(var);
            assert!(!d3d_rows.contains(&idx), "Vulkan row leaked into D3D12 F1: {var}");
            assert!(vk_rows.contains(&idx), "Vulkan row missing from Vulkan F1: {var}");
        }
        // Every Vulkan menu row & every choice fits <= COLUMNS and uses valid font glyphs.
        for &row in &vk_rows {
            menu.at = row;
            if let Some(item) = ITEMS.get(row) {
                for &(val, shown) in item.values {
                    menu.values[row] = val.to_owned();
                    let mark = if item.live { " *LIVE" } else { " *" };
                    let rendered = format!("> {:<27} < {shown} >{mark}", item.label);
                    assert!(rendered.len() <= COLUMNS as usize, "row too wide: {rendered}");
                    for line in menu.lines_with_options(false, true) {
                        assert!(line.len() <= COLUMNS as usize, "line too wide: {line}");
                        for c in line.bytes() {
                            assert_ne!(glyph(c.to_ascii_uppercase()), glyph(b'#'), "bad glyph in {line}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn vulkan_live_setters_update_mvfg_min_fps_and_sharpen() {
        let prev_mode = crate::vk_mvfg::active_mode();
        let prev_min = crate::vk_mvfg::min_fps_threshold();
        let prev_sharp = crate::vk_upscale::sharpen_strength();
        let mut menu = Menu {
            values: ITEMS.iter().map(|i| i.values[0].0.to_owned()).chain(BINDS.iter().map(|_| String::new())).collect(),
            started: Vec::new(),
            at: 0,
            note: String::new(),
            changed: false,
            painted: None,
            buffers: None,
            failed: false,
            imports: Vec::new(),
            import_at: 0,
            picking: false,
            binds: None,
            capturing: None,
        };
        menu.started = menu.values.clone();
        let fg_idx = ITEMS.iter().position(|i| i.var == "VICTORY_VK_FRAMEGEN").unwrap();
        let gate_idx = ITEMS.iter().position(|i| i.var == "VICTORY_VK_MVFG_MIN_FPS").unwrap();
        let sharp_idx = ITEMS.iter().position(|i| i.var == "VICTORY_VK_SHARPEN").unwrap();
        menu.values[fg_idx] = "2".to_owned();
        menu.apply_live(fg_idx);
        assert_eq!(crate::vk_mvfg::active_mode(), crate::vk_mvfg::MvfgMode::X2);
        menu.values[gate_idx] = "20".to_owned();
        menu.apply_live(gate_idx);
        assert!((crate::vk_mvfg::min_fps_threshold() - 20.0).abs() < 1e-4);
        menu.values[sharp_idx] = "0.50".to_owned();
        menu.apply_live(sharp_idx);
        assert!((crate::vk_upscale::sharpen_strength() - 0.50).abs() < 1e-4);
        // Restore global state for test isolation.
        crate::vk_mvfg::set_active_mode(prev_mode);
        crate::vk_mvfg::set_min_fps_threshold(prev_min);
        crate::vk_upscale::set_sharpen_strength(prev_sharp);
    }
}
