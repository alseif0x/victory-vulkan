//! The title's life cycle. A console title is never told it is closing:
//! quitting it or launching a new game first constrains it (its
//! constrained-change routines run), then suspends it (its suspend routines
//! run, and it has a second to save) and then ends the process. Closing the
//! title's window does the same here; a new launch then starts `victory`
//! again, which waits for this process to be gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::time::Duration;

use windows_sys::Win32::Foundation::{
    GetLastError, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, SetLastError, WPARAM,
};
use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThreadId, TerminateProcess};
use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, HMENU};
use windows_sys::core::{PCSTR, PCWSTR, w};

use crate::{HleModule, hle_export};

/// A suspend routine (`quiesced`) or a constrained-change routine
/// (`constrained`): both take a flag and the title's context.
type Routine = extern "system" fn(flag: u8, context: *mut c_void);

/// Registration id, routine and context.
type Registration = (usize, Routine, usize);

/// Each suspend routine.
static ROUTINES: Mutex<Vec<Registration>> = Mutex::new(Vec::new());

/// Each constrained-change routine.
static CONSTRAINED: Mutex<Vec<Registration>> = Mutex::new(Vec::new());

fn routines() -> MutexGuard<'static, Vec<Registration>> {
    ROUTINES.lock().unwrap_or_else(|e| e.into_inner())
}

fn constrained() -> MutexGuard<'static, Vec<Registration>> {
    CONSTRAINED.lock().unwrap_or_else(|e| e.into_inner())
}

/// How long the console lets suspend routines run before it ends the title.
const SUSPEND_DEADLINE: Duration = Duration::from_secs(1);

const ERROR_INVALID_PARAMETER: u32 = 87;

/// Adds `routine` to `list` and writes its registration id.
fn register(
    mut list: MutexGuard<'static, Vec<Registration>>,
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    let Some(routine) = routine else {
        return ERROR_INVALID_PARAMETER;
    };
    if registration.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    list.push((id, routine, context as usize));
    // SAFETY: checked non-null; the title passes room for its registration.
    unsafe { registration.write(id) };
    0
}

pub extern "system" fn RegisterAppStateChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    register(routines(), routine, context, registration)
}

pub extern "system" fn UnregisterAppStateChangeNotification(registration: usize) {
    routines().retain(|&(id, ..)| id != registration);
}

/// The host's own version never calls the routine (a desktop app is never
/// constrained), so a title waiting for it would never suspend.
pub extern "system" fn RegisterAppConstrainedChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    register(constrained(), routine, context, registration)
}

pub extern "system" fn UnregisterAppConstrainedChangeNotification(registration: usize) {
    constrained().retain(|&(id, ..)| id != registration);
}

/// Best-effort marker property that `victory_gpu`'s `title_window` checks to
/// distinguish a title window from foreign windows of the process. The actual
/// original `WNDPROC` lives in process-local [`TITLE_PROCS`] so message
/// forwarding never depends on `SetPropW`/`GetPropW` (which fail when the
/// global atom table is exhausted, #2155).
const TITLE_PROC: PCWSTR = w!("victory.wndproc");
/// The window procedure each subclassed title window had before ours, keyed by
/// `hwnd as usize`.
static TITLE_PROCS: LazyLock<Mutex<HashMap<usize, isize>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
/// An owned black backdrop window placed behind an aspect-fitted fullscreen window.
const BACKDROP_PROP: PCWSTR = w!("victory.backdrop");

/// Fullscreen, the English keyboard and the mouse capture are asked for
/// (`=1`, or the F1 menu): left unset, the window and input stay as before.
pub(super) fn enabled(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1" || (name == "VICTORY_FULLSCREEN" && v == "stretch"))
}

/// Opts the process into Per-Monitor V2 DPI awareness (`VICTORY_DPI_AWARE=0`
/// leaves Windows virtualization on) so high-DPI 4K and ultrawide displays
/// report physical pixels instead of DWM-scaled coordinates.
fn ensure_dpi_aware() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("VICTORY_DPI_AWARE").is_some_and(|v| v == "0") {
            return;
        }
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
        // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
        const PER_MONITOR_AWARE_V2: isize = -4;
        // SAFETY: `user32.dll` is loaded in GUI processes; signature matches Win32 ABI.
        unsafe {
            let user32 = GetModuleHandleW(w!("user32.dll"));
            if !user32.is_null()
                && let Some(proc) = GetProcAddress(user32, c"SetProcessDpiAwarenessContext".as_ptr().cast())
            {
                let set_dpi: unsafe extern "system" fn(isize) -> i32 = std::mem::transmute(proc);
                let ok = set_dpi(PER_MONITOR_AWARE_V2);
                tracing::info!(ok = ok != 0, "per-monitor v2 DPI awareness requested");
            }
        }
    });
}

/// Computes the centred `(x, y, w, h)` box for `content_w` x `content_h`
/// inside `screen_w` x `screen_h`, preserving proportions unless `stretch`.
fn fullscreen_box(
    screen_w: i32,
    screen_h: i32,
    content_w: i32,
    content_h: i32,
    stretch: bool,
) -> (i32, i32, i32, i32) {
    if stretch || content_w <= 0 || content_h <= 0 || screen_w <= 0 || screen_h <= 0 {
        return (0, 0, screen_w, screen_h);
    }
    let scale = f64::min(
        f64::from(screen_w) / f64::from(content_w),
        f64::from(screen_h) / f64::from(content_h),
    );
    let w = ((f64::from(content_w) * scale).round() as i32).clamp(1, screen_w);
    let h = ((f64::from(content_h) * scale).round() as i32).clamp(1, screen_h);
    ((screen_w - w) / 2, (screen_h - h) / 2, w, h)
}

fn spawn_backdrop(hwnd: HWND, screen_w: i32, screen_h: i32) {
    use windows_sys::Win32::Graphics::Gdi::{BLACK_BRUSH, GetStockObject};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    static CLASS: std::sync::Once = std::sync::Once::new();
    const CLASS_NAME: PCWSTR = w!("VictoryBackdrop");
    // SAFETY: registers a minimal black-background class once and creates a disabled,
    // non-activating tool window placed directly behind `hwnd` in Z-order.
    unsafe {
        CLASS.call_once(|| {
            let wc = wm::WNDCLASSEXW {
                cbSize: size_of::<wm::WNDCLASSEXW>() as u32,
                style: 0,
                lpfnWndProc: Some(wm::DefWindowProcW),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: GetModuleHandleW(std::ptr::null()),
                hIcon: std::ptr::null_mut(),
                hCursor: std::ptr::null_mut(),
                hbrBackground: GetStockObject(BLACK_BRUSH),
                lpszMenuName: std::ptr::null(),
                lpszClassName: CLASS_NAME,
                hIconSm: std::ptr::null_mut(),
            };
            let _ = wm::RegisterClassExW(&wc);
        });
        let backdrop = wm::CreateWindowExW(
            wm::WS_EX_TOOLWINDOW | wm::WS_EX_NOACTIVATE,
            CLASS_NAME,
            w!(""),
            wm::WS_POPUP | wm::WS_DISABLED,
            0,
            0,
            screen_w,
            screen_h,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            GetModuleHandleW(std::ptr::null()),
            std::ptr::null(),
        );
        if !backdrop.is_null() {
            wm::SetPropW(hwnd, BACKDROP_PROP, backdrop);
            wm::SetWindowPos(
                backdrop,
                hwnd,
                0,
                0,
                screen_w,
                screen_h,
                wm::SWP_NOACTIVATE | wm::SWP_SHOWWINDOW,
            );
        }
    }
}

fn fullscreen(hwnd: HWND, orig_w: i32, orig_h: i32) {
    if !enabled("VICTORY_FULLSCREEN") {
        return;
    }
    ensure_dpi_aware();
    let stretch = std::env::var_os("VICTORY_FULLSCREEN").is_some_and(|v| v == "stretch");
    // SAFETY: this thread owns the newly created top-level window.
    unsafe {
        let (cw, ch) = if orig_w > 0 && orig_h > 0 {
            (orig_w, orig_h)
        } else {
            let mut client = RECT::default();
            if wm::GetClientRect(hwnd, &mut client) != 0 {
                (client.right - client.left, client.bottom - client.top)
            } else {
                (0, 0)
            }
        };
        let (sw, sh) = std::env::var("VICTORY_FULLSCREEN_RES")
            .ok()
            .as_deref()
            .and_then(parse_window_limit)
            .unwrap_or_else(|| (wm::GetSystemMetrics(wm::SM_CXSCREEN), wm::GetSystemMetrics(wm::SM_CYSCREEN)));
        let (x, y, width, height) = fullscreen_box(sw, sh, cw, ch, stretch);
        enter_borderless(hwnd, RECT { left: x, top: y, right: x + width, bottom: y + height });
        let bars = std::env::var_os("VICTORY_FULLSCREEN_BARS").is_none_or(|v| v != "0");
        if bars && cw >= 320 && ch >= 200 && (width < sw || height < sh) {
            spawn_backdrop(hwnd, sw, sh);
        }
        tracing::info!(
            screen = ?(sw, sh),
            content = ?(cw, ch),
            placed = ?(x, y, width, height),
            stretch,
            "borderless fullscreen applied"
        );
    }
}

/// The style bits of a borderless full-screen window: no frame or title
/// bar, `WS_POPUP`, none of the edge styles. Pure, for testing.
fn borderless_style(style: u32, ex: u32) -> (u32, u32) {
    (
        (style & !wm::WS_OVERLAPPEDWINDOW) | wm::WS_POPUP,
        ex & !(wm::WS_EX_CLIENTEDGE | wm::WS_EX_WINDOWEDGE | wm::WS_EX_DLGMODALFRAME | wm::WS_EX_STATICEDGE),
    )
}

/// What a window was before it was made borderless: Alt+Enter goes back to it.
struct Windowed {
    window: usize,
    style: u32,
    ex: u32,
    rect: RECT,
}
static WINDOWED: Mutex<Option<Windowed>> = Mutex::new(None);

/// Makes `hwnd` borderless over `area` (screen coordinates), keeping what
/// it was to go back to.
///
/// # Safety
/// `hwnd` is a window of this thread.
unsafe fn enter_borderless(hwnd: HWND, area: RECT) {
    // SAFETY: the caller's window; local out-parameters.
    unsafe {
        let style = wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32;
        let ex = wm::GetWindowLongW(hwnd, wm::GWL_EXSTYLE) as u32;
        let mut rect = RECT::default();
        wm::GetWindowRect(hwnd, &mut rect);
        *WINDOWED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Windowed { window: hwnd as usize, style, ex, rect });
        let (style, ex) = borderless_style(style, ex);
        wm::SetWindowLongW(hwnd, wm::GWL_STYLE, style as i32);
        wm::SetWindowLongW(hwnd, wm::GWL_EXSTYLE, ex as i32);
        wm::SetWindowPos(hwnd, std::ptr::null_mut(), area.left, area.top, area.right - area.left, area.bottom - area.top,
            wm::SWP_FRAMECHANGED | wm::SWP_NOZORDER | wm::SWP_NOACTIVATE);
    }
}

/// Alt+Enter: borderless over the window's monitor, or back to the style and
/// rectangle it had. The swap chain keeps its size (the title's render
/// size); the system scales it to the window. Exclusive full screen is not used.
/// Going back also removes the black backdrop `VICTORY_FULLSCREEN` may have
/// put behind an aspect-fitted window.
fn toggle_fullscreen(hwnd: HWND) {
    use windows_sys::Win32::Graphics::Gdi as gdi;
    // SAFETY: runs on the window's thread; local structures.
    unsafe {
        let saved = {
            let mut windowed = WINDOWED.lock().unwrap_or_else(|e| e.into_inner());
            if windowed.as_ref().is_some_and(|w| w.window == hwnd as usize) { windowed.take() } else { None }
        };
        if let Some(saved) = saved {
            let backdrop = wm::RemovePropW(hwnd, BACKDROP_PROP);
            if !backdrop.is_null() {
                wm::DestroyWindow(backdrop);
            }
            wm::SetWindowLongW(hwnd, wm::GWL_STYLE, saved.style as i32);
            wm::SetWindowLongW(hwnd, wm::GWL_EXSTYLE, saved.ex as i32);
            let r = saved.rect;
            wm::SetWindowPos(hwnd, std::ptr::null_mut(), r.left, r.top, r.right - r.left, r.bottom - r.top,
                wm::SWP_FRAMECHANGED | wm::SWP_NOZORDER | wm::SWP_NOACTIVATE);
            return;
        }
        let mut info: gdi::MONITORINFO = std::mem::zeroed();
        info.cbSize = std::mem::size_of::<gdi::MONITORINFO>() as u32;
        let monitor = gdi::MonitorFromWindow(hwnd, gdi::MONITOR_DEFAULTTONEAREST);
        if monitor.is_null() || gdi::GetMonitorInfoW(monitor, &mut info) == 0 {
            return;
        }
        enter_borderless(hwnd, info.rcMonitor);
    }
}

/// Alt+Enter as the window procedure sees it: the key's down, up or
/// character message with Alt held (bit 29 of `lparam`). Pure, for testing.
fn is_alt_enter(message: u32, wparam: WPARAM, lparam: LPARAM) -> bool {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::VK_RETURN;
    let alt = lparam & (1 << 29) != 0;
    match message {
        wm::WM_SYSKEYDOWN | wm::WM_SYSKEYUP => alt && wparam == VK_RETURN as usize,
        wm::WM_SYSCHAR => alt && wparam == 0x0d,
        _ => false,
    }
}

fn english_input() {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse as kb;
    if !enabled("VICTORY_IME_ENGLISH") {
        return;
    }
    // SAFETY: enumerate loaded layouts; activate only on the window's thread.
    unsafe {
        static ENGLISH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let layout = *ENGLISH.get_or_init(|| {
            let mut layouts = vec![std::ptr::null_mut(); kb::GetKeyboardLayoutList(0, std::ptr::null_mut()).max(0) as usize];
            let count = kb::GetKeyboardLayoutList(layouts.len() as i32, layouts.as_mut_ptr()).max(0) as usize;
            let found = layouts.iter().take(count).find(|&&h| h as usize & 0xffff_ffff == 0x0409_0409).copied();
            if found.is_none() { tracing::warn!("en-US keyboard layout unavailable; keeping current input language"); }
            found.unwrap_or(std::ptr::null_mut()) as usize
        });
        if layout != 0 { kb::ActivateKeyboardLayout(layout as kb::HKL, 0); }
    }
}

#[derive(Default)]
struct MouseCapture {
    window: usize,
    center: (i32, i32),
    reference: Option<(i32, i32)>,
    hidden: i32,
}
static MOUSE_CAPTURE: std::sync::LazyLock<Mutex<MouseCapture>> =
    std::sync::LazyLock::new(|| Mutex::new(MouseCapture::default()));

fn mouse_capture_enabled() -> bool {
    use super::gameinput::{Controls, controls};

    match controls() {
        Controls::Auto | Controls::Keyboard => enabled("VICTORY_MOUSE_CAPTURE"),
        Controls::Gamepad | Controls::DualSense => false,
    }
}

static MOUSE_DRAGGING: AtomicBool = AtomicBool::new(false);

pub(crate) fn mouse_dragging() -> bool {
    MOUSE_DRAGGING.load(Ordering::Relaxed)
}

fn capture_mouse(hwnd: HWND, active: bool) {
    if super::gameinput::native_mouse_enabled() || !mouse_capture_enabled() || offscreen() { return; }
    let mut state = MOUSE_CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: runs on the window thread; local geometry, balanced cursor count.
    unsafe {
        if active && !wm::GetParent(hwnd).is_null() { return; }
        let active = active
            && !MOUSE_DRAGGING.load(Ordering::Relaxed)
            && wm::GetForegroundWindow() == hwnd
            && wm::IsIconic(hwnd) == 0;
        if !active {
            if state.window == hwnd as usize {
                wm::ClipCursor(std::ptr::null());
                for _ in 0..state.hidden { wm::ShowCursor(1); }
                *state = MouseCapture::default();
            }
            return;
        }
        if state.window != 0 && state.window != hwnd as usize { return; }
        let (mut area, mut origin) = (RECT::default(), POINT::default());
        if wm::GetClientRect(hwnd, &mut area) == 0 || ClientToScreen(hwnd, &mut origin) == 0
            || area.right <= 0 || area.bottom <= 0 { return; }
        let center = (origin.x + area.right / 2, origin.y + area.bottom / 2);
        area.left += origin.x; area.right += origin.x;
        area.top += origin.y; area.bottom += origin.y;
        if wm::ClipCursor(&area) == 0 { return; }
        if state.window == 0 {
            state.hidden = 1 + (wm::ShowCursor(0) + 1).max(0);
            for _ in 1..state.hidden { wm::ShowCursor(0); }
        }
        if state.center != center { state.reference = None; }
        state.window = hwnd as usize;
        state.center = center;
    }
}

pub(super) fn captured_mouse_delta() -> Option<(i64, i64)> {
    if super::gameinput::native_mouse_enabled() || !mouse_capture_enabled() { return None; }
    let mut state = MOUSE_CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: sampling and warping serialize with capture/focus messages.
    unsafe {
        if state.window == 0
            || MOUSE_DRAGGING.load(Ordering::Relaxed)
            || wm::GetForegroundWindow() as usize != state.window
        {
            return None;
        }
        let mut point = POINT::default();
        if wm::GetCursorPos(&mut point) == 0 { state.reference = None; return None; }
        let point = (point.x, point.y);
        let warp = std::env::var_os("VICTORY_MOUSE_WARP").is_some_and(|v| v == "1");
        let warped = (warp && wm::SetCursorPos(state.center.0, state.center.1) != 0)
            .then_some(state.center);
        Some(mouse_motion(&mut state.reference, point, warped))
    }
}

fn mouse_motion(reference: &mut Option<(i32, i32)>, point: (i32, i32), warped: Option<(i32, i32)>) -> (i64, i64) {
    let delta = reference.map_or((0, 0), |(x, y)|
        (i64::from(point.0) - i64::from(x), i64::from(point.1) - i64::from(y)));
    *reference = Some(warped.unwrap_or(point));
    delta
}

pub extern "system" fn CreateWindowExW(
    ex_style: u32,
    class: PCWSTR,
    name: PCWSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let (orig_w, orig_h) = (width, height);
    let (x, y, width, height) = fit(parent, x, y, width, height);
    let (ex_style, x, y) = offscreen_at_creation(parent, ex_style, x, y);
    // SAFETY: the title's own arguments, forwarded (the size fitted).
    let hwnd = unsafe {
        wm::CreateWindowExW(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        )
    };
    hook(hwnd, orig_w, orig_h);
    hwnd
}

/// See [`CreateWindowExW`].
pub extern "system" fn CreateWindowExA(
    ex_style: u32,
    class: PCSTR,
    name: PCSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let (orig_w, orig_h) = (width, height);
    let (x, y, width, height) = fit(parent, x, y, width, height);
    let (ex_style, x, y) = offscreen_at_creation(parent, ex_style, x, y);
    // SAFETY: the title's own arguments, forwarded (the size fitted).
    let hwnd = unsafe {
        wm::CreateWindowExA(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        )
    };
    hook(hwnd, orig_w, orig_h);
    hwnd
}

/// Whether the title's window is kept off every screen
/// (`VICTORY_WINDOW_OFFSCREEN=1`; off by default): background test runs
/// (nothing of a test may show on the user's screen). The top-level window
/// is made at -32000,-32000 with no taskbar button, is never activated (it
/// does not take the keyboard from the user), and every later move of it
/// stays there ([`window_proc`], `WM_WINDOWPOSCHANGING`, on the title's own
/// thread, so no move from outside can lose a race with it). It is not
/// minimized or hidden: the title renders and presents as on screen. The
/// scripted keys (`VICTORY_KEYS`) work without focus. Fullscreen and mouse
/// capture are skipped for it. (Port of ScarlettPort 5831360.)
fn offscreen() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_OFFSCREEN").is_some_and(|v| v == "1"))
}

/// Where [`offscreen`] puts a window.
const OFFSCREEN: i32 = -32000;

/// [`offscreen`]: a top-level window's extended style and place at creation.
fn offscreen_at_creation(parent: HWND, ex_style: u32, x: i32, y: i32) -> (u32, i32, i32) {
    if !offscreen() || !parent.is_null() {
        return (ex_style, x, y);
    }
    tracing::info!("the title's window is kept off the screen (VICTORY_WINDOW_OFFSCREEN=1)");
    (ex_style | wm::WS_EX_TOOLWINDOW | wm::WS_EX_NOACTIVATE, OFFSCREEN, OFFSCREEN)
}

/// A console title sizes its window to its render target (
/// the title: 3840x2160 on a Series X), which can exceed the host's screen.
/// A top-level window larger than the work area is shrunk to fit, keeping
/// its proportions, and centred; what it shows is scaled to it (the swap
/// chain stretches). `VICTORY_WINDOW_MAX=WIDTHxHEIGHT` applies a smaller
/// limit without changing the title's render targets.
fn fit(parent: HWND, x: i32, y: i32, width: i32, height: i32) -> (i32, i32, i32, i32) {
    if parent.is_null() && width >= 320 && height >= 200 {
        ensure_dpi_aware();
    }
    let mut area = RECT::default();
    // SAFETY: `area` receives the primary monitor's work area.
    let known =
        unsafe { wm::SystemParametersInfoW(wm::SPI_GETWORKAREA, 0, (&raw mut area).cast(), 0) };
    let limit = window_limit();
    let fitted = fit_with_limit(&area, width, height, limit);
    if !parent.is_null() || known == 0 {
        return (x, y, width, height);
    }
    if fitted == (width, height) {
        if x == 0 && y == 0 && width >= 320 && height >= 200 {
            let left = area.left + (area.right - area.left - width) / 2;
            let top = area.top + (area.bottom - area.top - height) / 2;
            return (left, top, width, height);
        }
        return (x, y, width, height);
    }
    tracing::info!(width, height, to = ?fitted, ?limit, "title window fitted to the screen");
    let (w, h) = fitted;
    let left = area.left + (area.right - area.left - w) / 2;
    let top = area.top + (area.bottom - area.top - h) / 2;
    (left, top, w, h)
}

fn parse_window_limit(value: &str) -> Option<(i32, i32)> {
    let (width, height) = value.trim().split_once(['x', 'X'])?;
    let (width, height) = (width.trim().parse().ok()?, height.trim().parse().ok()?);
    (width > 0 && height > 0).then_some((width, height))
}

fn window_limit() -> Option<(i32, i32)> {
    static LIMIT: std::sync::OnceLock<Option<(i32, i32)>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let value = std::env::var_os("VICTORY_WINDOW_MAX")?;
        let parsed = value.to_str().and_then(parse_window_limit);
        if parsed.is_none() {
            tracing::warn!(
                ?value,
                "ignoring invalid VICTORY_WINDOW_MAX; expected positive WIDTHxHEIGHT"
            );
        }
        parsed
    })
}

fn fit_with_limit(
    area: &RECT,
    width: i32,
    height: i32,
    limit: Option<(i32, i32)>,
) -> (i32, i32) {
    let Some((max_width, max_height)) = limit else {
        return fit_into(area, width, height);
    };
    let bounded = RECT {
        left: 0,
        top: 0,
        right: (area.right - area.left).min(max_width),
        bottom: (area.bottom - area.top).min(max_height),
    };
    fit_into(&bounded, width, height)
}

/// `width` x `height` scaled down to fit `area`, or unchanged if it fits
/// (or is `CW_USEDEFAULT`).
fn fit_into(area: &RECT, width: i32, height: i32) -> (i32, i32) {
    let (aw, ah) = (area.right - area.left, area.bottom - area.top);
    if width <= 0 || height <= 0 || aw <= 0 || ah <= 0 || (width <= aw && height <= ah) {
        return (width, height);
    }
    let scale = f64::min(
        f64::from(aw) / f64::from(width),
        f64::from(ah) / f64::from(height),
    );
    (
        (f64::from(width) * scale) as i32,
        (f64::from(height) * scale) as i32,
    )
}

/// Whether the title's windows are logged as they change (`VICTORY_PRESENT_WATCH`, the switch of
/// the present watch in victory-gpu: on unless `=0`, read once). Window changes are few and
/// early, and what a white start needs from this thread is when its window was made, shown,
/// restyled and sized, and on which thread; [`WINDOW_LINES`] caps what a run can write.
fn watch_windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRESENT_WATCH").is_none_or(|v| v != "0"))
}

/// The most lines of the title's windows a run writes.
const MOST_WINDOW_LINES: u32 = 200;

/// Lines of the title's windows written so far.
static WINDOW_LINES: AtomicU32 = AtomicU32::new(0);

/// What a line of the title's windows may do: be written, be the one that says the cap is
/// reached, or be dropped. `count` is the lines asked for so far.
#[derive(Debug, PartialEq)]
enum Line {
    Write,
    Last,
    Drop,
}

fn window_line_slot(count: &AtomicU32, most: u32) -> Line {
    match count.fetch_add(1, Ordering::Relaxed) {
        n if n < most => Line::Write,
        n if n == most => Line::Last,
        _ => Line::Drop,
    }
}

/// Writes one line about the title's windows, if the watch is on and the cap is not reached.
fn window_log(line: impl FnOnce() -> String) {
    if !watch_windows() {
        return;
    }
    match window_line_slot(&WINDOW_LINES, MOST_WINDOW_LINES) {
        Line::Write => tracing::info!("{}", line()),
        Line::Last => tracing::info!("present watch: further window changes are not logged"),
        Line::Drop => {}
    }
}

/// The place a `WM_WINDOWPOSCHANGED` carries (`WINDOWPOS`).
struct Place {
    x: i32,
    y: i32,
    cx: i32,
    cy: i32,
    flags: u32,
}

/// What a `WINDOWPOS`' flags say was done, in words: moved, sized, z-order, shown, hidden, frame changed.
fn place_changes(flags: u32) -> String {
    let mut done = Vec::new();
    if flags & wm::SWP_NOMOVE == 0 {
        done.push("moved");
    }
    if flags & wm::SWP_NOSIZE == 0 {
        done.push("sized");
    }
    if flags & wm::SWP_NOZORDER == 0 {
        done.push("z-order");
    }
    if flags & wm::SWP_SHOWWINDOW != 0 {
        done.push("shown");
    }
    if flags & wm::SWP_HIDEWINDOW != 0 {
        done.push("hidden");
    }
    if flags & wm::SWP_FRAMECHANGED != 0 {
        done.push("frame changed");
    }
    if done.is_empty() { "nothing".to_owned() } else { done.join(", ") }
}

/// Why a `WM_SHOWWINDOW` came (its `lparam`).
fn show_reason(lparam: LPARAM) -> &'static str {
    match lparam as u32 {
        0 => "a call to ShowWindow",
        wm::SW_PARENTCLOSING => "its parent was minimised or hidden",
        wm::SW_OTHERZOOM => "another window was maximised",
        wm::SW_PARENTOPENING => "its parent was restored or shown",
        wm::SW_OTHERUNZOOM => "another window was restored",
        _ => "another reason",
    }
}

/// The event and details a window message says, for the log; `None` for a message that is none
/// of the ones logged. `place` and `style` are what `lparam` points to for the messages that
/// carry a structure there (`WINDOWPOS`; `STYLESTRUCT`'s old and new style), read by the caller.
fn window_event(message: u32, wparam: WPARAM, lparam: LPARAM, place: Option<Place>, style: Option<(u32, u32)>) -> Option<(&'static str, String)> {
    Some(match message {
        wm::WM_SHOWWINDOW => (if wparam != 0 { "shown" } else { "hidden" }, format!("reason={}", show_reason(lparam))),
        wm::WM_WINDOWPOSCHANGED => {
            let p = place?;
            ("placed", format!("rect=({},{},{},{}) {}", p.x, p.y, p.x + p.cx, p.y + p.cy, place_changes(p.flags)))
        }
        wm::WM_STYLECHANGED => {
            let (old, new) = style?;
            let which = if wparam as i32 == wm::GWL_EXSTYLE { "ex" } else { "style" };
            ("restyled", format!("{which} {old:#010x} -> {new:#010x}"))
        }
        wm::WM_SIZE => {
            let event = match wparam as u32 {
                wm::SIZE_MINIMIZED => "minimised",
                wm::SIZE_MAXIMIZED => "maximised",
                wm::SIZE_RESTORED => "restored",
                _ => "resized",
            };
            (event, format!("client={}x{}", lparam as u16, (lparam >> 16) as u16))
        }
        wm::WM_ACTIVATE => (if wparam as u16 != 0 { "activated" } else { "deactivated" }, "window".to_owned()),
        wm::WM_ACTIVATEAPP => (if wparam != 0 { "activated" } else { "deactivated" }, "app".to_owned()),
        wm::WM_DISPLAYCHANGE => ("display changed", format!("bits={} size={}x{}", wparam, lparam as u16, (lparam >> 16) as u16)),
        wm::WM_DPICHANGED => ("dpi changed", format!("dpi={}", wparam as u16)),
        wm::WM_NCDESTROY => ("destroyed", String::new()),
        _ => return None,
    })
}

/// Logs what `message` says of the title's window, before the message goes on to the title.
/// On the title's own thread (the window's), so the time and thread are the change's own.
fn log_window_message(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) {
    if !watch_windows() {
        return;
    }
    // Only these messages; every other is one comparison.
    if !matches!(
        message,
        wm::WM_SHOWWINDOW
            | wm::WM_WINDOWPOSCHANGED
            | wm::WM_STYLECHANGED
            | wm::WM_SIZE
            | wm::WM_ACTIVATE
            | wm::WM_ACTIVATEAPP
            | wm::WM_DISPLAYCHANGE
            | wm::WM_DPICHANGED
            | wm::WM_NCDESTROY
    ) {
        return;
    }
    // SAFETY: for these two messages the system passes a pointer to a structure that lives for
    // the call; a null or unaligned one is read as nothing and unaligned.
    let (place, style) = unsafe {
        let place = (message == wm::WM_WINDOWPOSCHANGED && lparam != 0)
            .then(|| std::ptr::read_unaligned(lparam as *const wm::WINDOWPOS))
            .map(|p| Place { x: p.x, y: p.y, cx: p.cx, cy: p.cy, flags: p.flags });
        let style = (message == wm::WM_STYLECHANGED && lparam != 0)
            .then(|| std::ptr::read_unaligned(lparam as *const wm::STYLESTRUCT))
            .map(|s| (s.styleOld, s.styleNew));
        (place, style)
    };
    let Some((event, details)) = window_event(message, wparam, lparam, place, style) else { return };
    window_log(|| {
        // SAFETY: plain queries on the window the message is for.
        let (top_level, tid) = unsafe { (wm::GetParent(hwnd).is_null(), GetCurrentThreadId()) };
        format!("title window {event}: hwnd={:#x} top_level={top_level} tid={tid} {details}", hwnd as usize)
    });
}

/// Puts our procedure in front of the title's.
fn hook(hwnd: HWND, orig_w: i32, orig_h: i32) {
    if hwnd.is_null() {
        return;
    }
    let ours = window_proc as *const () as isize;
    // SAFETY: a window this thread just created. The title's procedure is
    // recorded in process-local `TITLE_PROCS` before installing `window_proc`,
    // so every forwarded message reaches it even if `SetPropW` fails (#2155).
    unsafe {
        let previous = wm::GetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC);
        if previous == 0 || previous == ours {
            return;
        }
        TITLE_PROCS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(hwnd as usize, previous);
        SetLastError(0);
        let replaced = wm::SetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC, ours);
        if replaced == 0 && GetLastError() != 0 {
            TITLE_PROCS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&(hwnd as usize));
            tracing::warn!(
                hwnd = hwnd as usize,
                error = %std::io::Error::last_os_error(),
                "title window: failed to install window procedure; leaving original intact"
            );
            return;
        }
        if replaced != 0 && replaced != previous && replaced != ours {
            TITLE_PROCS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(hwnd as usize, replaced);
        }
        // Best-effort marker for `victory_gpu::host::title_window`.
        let _ = wm::SetPropW(hwnd, TITLE_PROC, 1usize as *mut c_void);
        // The window as it is made, before the title shows it and before `fullscreen` changes it.
        window_log(|| {
            let mut rect: RECT = std::mem::zeroed();
            wm::GetWindowRect(hwnd, &mut rect);
            format!(
                "title window made: hwnd={:#x} parent={:#x} style={:#010x} ex={:#010x} rect=({},{},{},{}) asked={orig_w}x{orig_h} visible={} tid={}",
                hwnd as usize,
                wm::GetParent(hwnd) as usize,
                wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32,
                wm::GetWindowLongW(hwnd, wm::GWL_EXSTYLE) as u32,
                rect.left,
                rect.top,
                rect.right,
                rect.bottom,
                wm::IsWindowVisible(hwnd) != 0,
                GetCurrentThreadId()
            )
        });
        if wm::GetParent(hwnd).is_null() && !offscreen() {
            fullscreen(hwnd, orig_w, orig_h);
            english_input();
            detach_ime(hwnd);
            super::icon::start(hwnd);
            super::theme::apply(hwnd);
            capture_mouse(hwnd, true);
        }
    }
    super::gameinput::register_raw_mouse(hwnd);
}

/// Detaches the Windows IME from `hwnd` so CJK / non-Latin input methods never
/// pop up candidate boxes or intercept WASD/Shift keys during gameplay.
/// Opt out with `VICTORY_IME_DETACH=0` (ported from `larp` commit `24699cf`).
fn detach_ime(hwnd: HWND) {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ENABLED.get_or_init(|| {
        std::env::var("VICTORY_IME_DETACH")
            .ok()
            .as_deref()
            .map(str::trim)
            != Some("0")
    });
    if !enabled || hwnd.is_null() {
        return;
    }
    #[link(name = "imm32")]
    unsafe extern "system" {
        fn ImmAssociateContextEx(hwnd: HWND, himc: *mut c_void, flags: u32) -> i32;
    }
    // SAFETY: `hwnd` is a valid window handle on this thread; passing a null
    // HIMC with flags=0 detaches the IME only from this window.
    unsafe {
        let _ = ImmAssociateContextEx(hwnd, std::ptr::null_mut(), 0);
    }
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // First, so each change of the window is logged as it arrives, before anything below can answer it.
    log_window_message(hwnd, message, wparam, lparam);
    if message == wm::WM_SETCURSOR
        && (lparam as u16) == wm::HTCLIENT as u16
        && !super::gameinput::native_mouse_enabled()
        && super::gameinput::mnk::enabled()
        && unsafe { wm::GetForegroundWindow() } == hwnd
    {
        // F1 open: the arrow, for the mouse is free then.
        let menu = victory_gpu::SETTINGS_MENU_OPEN.load(std::sync::atomic::Ordering::Relaxed);
        unsafe {
            wm::SetCursor(if menu { wm::LoadCursorW(std::ptr::null_mut(), wm::IDC_ARROW) } else { std::ptr::null_mut() })
        };
        return 1;
    }
    if message == wm::WM_SETFOCUS {
        english_input();
        detach_ime(hwnd);
    }
    // The title's own icon is let through; ours arrive the same way.
    if message == wm::WM_SETICON && !super::icon::is_ours(lparam) {
        tracing::debug!(big = wparam == wm::ICON_BIG as usize, "icon: the title set its own");
    }
    // A live theme switch: the top-level window's caption follows it.
    // SAFETY: a plain query on our window.
    if message == wm::WM_SETTINGCHANGE && unsafe { wm::GetParent(hwnd) }.is_null() {
        super::theme::apply_for_setting(hwnd, lparam);
    }
    if message == wm::WM_MOUSEWHEEL {
        // The wheel as WheelUp / WheelDown in the mouse and keyboard bindings.
        super::gameinput::mnk::wheel_scroll(hwnd, ((wparam >> 16) as u16 as i16).into());
    }
    // A close asked of the window ends the title as the console would (`close_request`).
    // SAFETY: the window this procedure runs for.
    let top_level = message == wm::WM_CLOSE && unsafe { wm::GetParent(hwnd) }.is_null();
    if let Some(why) = close_request(message, wparam, top_level) {
        super::gameinput::on_window_unfocused(hwnd);
        end_title(why, Box::new(|| {}));
        return 0;
    }
    // Alt or F10 puts a window into menu mode: the system runs a modal menu
    // loop on the thread that owns the window, which is the title's. The
    // title then stops (no frames, no input) until a key ends the loop, and
    // nothing shows it, since the window has no menu bar;
    // the title aborts itself about half a minute later. A console has no window
    // menu. The mouse still opens it from the title bar.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_KEYMENU as usize {
        return 0;
    }
    let f1_open = victory_gpu::SETTINGS_MENU_OPEN.load(Ordering::Relaxed);
    match message {
        wm::WM_SETCURSOR => {
            if super::gameinput::native_mouse_enabled()
                && (lparam & 0xffff) == wm::HTCLIENT as isize
            {
                // SAFETY: hides cursor during live gameplay capture; restores standard
                // arrow cursor whenever released (Map / Pause / Frontend / F1 menu).
                unsafe {
                    if super::gameinput::mouse_captured() {
                        wm::SetCursor(std::ptr::null_mut());
                    } else {
                        wm::SetCursor(wm::LoadCursorW(std::ptr::null_mut(), wm::IDC_ARROW));
                    }
                }
                return 1;
            }
        }
        wm::WM_INPUT => {
            if super::gameinput::mouse_captured() {
                super::gameinput::on_raw_input(hwnd, lparam);
                return 0;
            }
        }
        wm::WM_KILLFOCUS => {
            MOUSE_DRAGGING.store(false, Ordering::Relaxed);
            capture_mouse(hwnd, false);
            super::gameinput::on_window_unfocused(std::ptr::null_mut());
        }
        wm::WM_NCDESTROY => {
            MOUSE_DRAGGING.store(false, Ordering::Relaxed);
            capture_mouse(hwnd, false);
            super::gameinput::on_window_unfocused(hwnd);
        }
        wm::WM_ENTERSIZEMOVE | wm::WM_NCLBUTTONDOWN => {
            MOUSE_DRAGGING.store(true, Ordering::Relaxed);
            capture_mouse(hwnd, false);
        }
        wm::WM_EXITSIZEMOVE => {
            if MOUSE_DRAGGING.swap(false, Ordering::Relaxed) {
                capture_mouse(hwnd, true);
            }
        }
        wm::WM_LBUTTONDOWN => {
            MOUSE_DRAGGING.store(false, Ordering::Relaxed);
            capture_mouse(hwnd, true);
            if !f1_open && super::gameinput::on_client_lbutton_down(hwnd) {
                return 0;
            }
        }
        wm::WM_LBUTTONUP => {
            super::gameinput::on_lbutton_up();
        }
        wm::WM_MOUSEWHEEL => {
            if super::gameinput::mouse_captured() {
                let delta = ((wparam >> 16) as u16) as i16;
                super::gameinput::on_mouse_wheel(delta);
                return 0;
            }
        }
        wm::WM_KEYDOWN if (lparam & (1 << 30)) == 0 && !f1_open => match wparam as u32 {
            0x77 if super::gameinput::native_mouse_enabled() => {
                // VK_F8 toggles vehicle camera auto-center bypass
                crate::mousehook::toggle_vehicle_auto_center();
                return 0;
            }
            0x78 => {
                // VK_F9 toggles manual capture override
                super::gameinput::toggle_user_mouse_capture(hwnd);
                return 0;
            }
            0xDB if super::gameinput::native_mouse_enabled() => {
                // '[' decreases sensitivity
                super::gameinput::adjust_mouse_sensitivity(1.0 / 1.15);
                return 0;
            }
            0xDD if super::gameinput::native_mouse_enabled() => {
                // ']' increases sensitivity
                super::gameinput::adjust_mouse_sensitivity(1.15);
                return 0;
            }
            _ => {}
        },
        wm::WM_ACTIVATE => {
            let active = wparam & 0xffff != wm::WA_INACTIVE as usize;
            if !active {
                MOUSE_DRAGGING.store(false, Ordering::Relaxed);
            }
            capture_mouse(hwnd, active);
            if active {
                // SAFETY: `backdrop` was stored by `spawn_backdrop` for this window.
                unsafe {
                    let backdrop = wm::GetPropW(hwnd, BACKDROP_PROP);
                    if !backdrop.is_null() {
                        wm::SetWindowPos(
                            backdrop,
                            hwnd,
                            0,
                            0,
                            0,
                            0,
                            wm::SWP_NOMOVE | wm::SWP_NOSIZE | wm::SWP_NOACTIVATE,
                        );
                    }
                }
            }
        }
        wm::WM_ACTIVATEAPP if wparam == 0 => {
            super::gameinput::on_window_unfocused(std::ptr::null_mut());
        }
        wm::WM_SETFOCUS => capture_mouse(hwnd, true),
        wm::WM_MOVE | wm::WM_SIZE => {
            if !MOUSE_DRAGGING.load(Ordering::Relaxed) {
                capture_mouse(hwnd, true);
            }
            super::gameinput::refresh_cursor_clip(hwnd);
        }
        _ => {}
    }
    // Alt+Enter toggles borderless full screen; the title does not see it,
    // and the system's own switch to exclusive full screen is off
    // (`DXGI_MWA_NO_ALT_ENTER` on every swap chain the host makes).
    if is_alt_enter(message, wparam, lparam) {
        // Not on key repeat (bit 30), and only for a top-level window.
        // SAFETY: a plain query on the window of this call.
        if message == wm::WM_SYSKEYDOWN && lparam & (1 << 30) == 0 && unsafe { wm::GetParent(hwnd) }.is_null() {
            toggle_fullscreen(hwnd);
        }
        return 0;
    }
    // `VICTORY_WINDOW_OFFSCREEN`: a move of a top-level window stays off the
    // screen, and nothing activates it.
    if message == wm::WM_WINDOWPOSCHANGING
        && lparam != 0
        && offscreen()
        // SAFETY: a plain query of the window this message is for.
        && unsafe { wm::GetParent(hwnd) }.is_null()
    {
        // SAFETY: the system passes a WINDOWPOS with this message.
        let pos = unsafe { &mut *(lparam as *mut wm::WINDOWPOS) };
        pos.x = OFFSCREEN;
        pos.y = OFFSCREEN;
        pos.flags = (pos.flags & !wm::SWP_NOMOVE) | wm::SWP_NOACTIVATE;
    }
    // CONTROLS GAMEPAD (or AUTO without MOUSE AND KEYBOARD): the title gets no key, character
    // or mouse message either. It took those as "a keyboard is in use" and showed its key
    // prompts, although it was given no keyboard device (`gameinput::pads_only`).
    if super::gameinput::pads_only() && keys_or_mouse(message) {
        // SAFETY: the system's default handling of a message of this window.
        return unsafe { wm::DefWindowProcW(hwnd, message, wparam, lparam) };
    }
    let title = {
        let mut procs = TITLE_PROCS.lock().unwrap_or_else(|e| e.into_inner());
        if message == wm::WM_NCDESTROY {
            procs.remove(&(hwnd as usize))
        } else {
            procs.get(&(hwnd as usize)).copied()
        }
    };
    // SAFETY: `title` is the procedure or Win32 ANSI/Unicode call-proc token
    // saved by `hook`. Fall back to `DefWindowProcW` if absent rather than
    // calling `CallWindowProcW(NULL, ...)`.
    unsafe {
        if message == wm::WM_NCDESTROY {
            let backdrop = wm::RemovePropW(hwnd, BACKDROP_PROP);
            if !backdrop.is_null() {
                wm::DestroyWindow(backdrop);
            }
            wm::RemovePropW(hwnd, TITLE_PROC);
        }
        match title.filter(|&p| p != 0) {
            Some(proc) => {
                let proc = std::mem::transmute::<isize, wm::WNDPROC>(proc);
                wm::CallWindowProcW(proc, hwnd, message, wparam, lparam)
            }
            None => wm::DefWindowProcW(hwnd, message, wparam, lparam),
        }
    }
}

/// How a close asked of the window is said in the log, if `message` is one: the
/// user's (close button, Alt+F4, the window or taskbar menu: `SC_CLOSE`), or a
/// `WM_CLOSE` to the top-level window from another program (`Process.CloseMainWindow`,
/// `taskkill` without `/F`). A console title never sees either. Passed on to the
/// title, a `WM_CLOSE` destroyed the window while the title went on presenting to
/// it, until the process was killed (#726).
fn close_request(message: u32, wparam: WPARAM, top_level: bool) -> Option<&'static str> {
    match message {
        wm::WM_SYSCOMMAND if wparam & 0xFFF0 == wm::SC_CLOSE as usize => Some("window closed"),
        wm::WM_CLOSE if top_level => Some("window closed (WM_CLOSE)"),
        _ => None,
    }
}

/// Suspends the title as the console does when it ends it, runs `then`
/// (once), then ends the process. Returns at once; later calls do nothing.
pub(crate) fn end_title(why: &'static str, then: Box<dyn FnOnce() + Send>) {
    static ENDING: AtomicBool = AtomicBool::new(false);
    if ENDING.swap(true, Ordering::SeqCst) {
        return;
    }
    let constrain = constrained().clone();
    let suspend = routines().clone();
    tracing::info!(
        constrained = constrain.len(),
        routines = suspend.len(),
        "{why}: suspending the title"
    );
    victory_gpu::log_defrag_counters();
    // Whoever comes first (the routines or the deadline) runs `then`; the
    // other waits for it, so the process never ends halfway through.
    let then = std::sync::Arc::new(Mutex::new(Some(then)));
    let finish = move |how: &str| {
        let mut then = then.lock().unwrap_or_else(|e| e.into_inner());
        tracing::info!("{how}; ending the title");
        if let Some(then) = then.take() {
            then();
        }
        end();
    };
    let late = finish.clone();
    // Not on the calling thread: titles hand the suspend to their window
    // thread and wait for it inside the routine.
    std::thread::spawn(move || {
        constrain_then_suspend(&constrain, &suspend);
        finish("title suspended");
    });
    std::thread::spawn(move || {
        std::thread::sleep(SUSPEND_DEADLINE);
        late("title did not finish suspending in time");
    });
}

/// Runs the constrained-change routines (constrained), then the suspend
/// routines (quiesced), as the console does when it suspends a title.
/// The title's suspend routine waits for a state that only its
/// constrained routine brings about; called alone it never returns.
fn constrain_then_suspend(constrain: &[Registration], suspend: &[Registration]) {
    for &(_, routine, context) in constrain.iter().chain(suspend) {
        routine(1, context as *mut c_void);
    }
}

/// Set in the environment of a relaunched `victory`: an inherited handle
/// of the process it replaces.
const RELAUNCHED_FROM: &str = "VICTORY_RELAUNCHED_FROM";

/// Starts `victory` again with `args` (after the title has suspended); the
/// new process waits until this one has ended.
pub(crate) fn relaunch(args: Vec<std::ffi::OsString>) {
    use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
    let mut me: HANDLE = std::ptr::null_mut();
    // SAFETY: an inheritable duplicate of our own process handle.
    let duplicated = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentProcess(),
            GetCurrentProcess(),
            &mut me,
            0,
            1,
            DUPLICATE_SAME_ACCESS,
        )
    } != 0;
    let spawned = std::env::current_exe().and_then(|exe| {
        let mut command = std::process::Command::new(exe);
        command.args(&args);
        if duplicated {
            command.env(RELAUNCHED_FROM, (me as usize).to_string());
        }
        command.spawn()
    });
    match spawned {
        Ok(child) => tracing::info!(pid = child.id(), ?args, "relaunched"),
        Err(e) => tracing::warn!(%e, "relaunch failed; the title just ends"),
    }
}

/// In a relaunched `victory`: waits (30 s at most) for the process it
/// replaces to be gone, so the two never share the title's files.
pub fn wait_for_previous() {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::WaitForSingleObject;
    let Some(handle) = std::env::var(RELAUNCHED_FROM)
        .ok()
        .and_then(|h| h.parse::<usize>().ok())
    else {
        return;
    };
    // SAFETY: removing our own variable before any other thread reads it.
    unsafe { std::env::remove_var(RELAUNCHED_FROM) };
    let handle = handle as HANDLE;
    // SAFETY: the inherited process handle the previous process gave us.
    unsafe {
        WaitForSingleObject(handle, 30_000);
        CloseHandle(handle);
    }
}

fn end() {
    // A pad left rumbling would run on until it is switched off.
    crate::modules::gameinput::stop_rumble();
    // Compiled host pipelines kept for the next run.
    #[cfg(windows)]
    victory_gpu::pipeline::save_pipeline_cache();
    // SAFETY: ends this process, as the console ends a suspended title.
    unsafe { TerminateProcess(GetCurrentProcess(), 0) };
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "lifecycle",
        dlls: &[
            "api-ms-win-core-psm-appnotify-*",
            "ext-ms-win-rtcore-ntuser-window-*",
        ],
        exports: vec![
            hle_export!(RegisterAppStateChangeNotification),
            hle_export!(UnregisterAppStateChangeNotification),
            hle_export!(RegisterAppConstrainedChangeNotification),
            hle_export!(UnregisterAppConstrainedChangeNotification),
            hle_export!(CreateWindowExW),
            hle_export!(CreateWindowExA),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mouse_reference_handles_focus_reset_and_warp() {
        if !mouse_capture_enabled() { assert_eq!(captured_mouse_delta(), None); }
        let mut reference = None;
        assert_eq!(mouse_motion(&mut reference, (480, 390), None), (0, 0));
        assert_eq!(mouse_motion(&mut reference, (500, 400), None), (20, 10));
        reference = None; // Refocus never reports motion from another application.
        assert_eq!(mouse_motion(&mut reference, (500, 400), Some((960, 540))), (0, 0));
        assert_eq!(mouse_motion(&mut reference, (970, 535), Some((960, 540))), (10, -5));
        assert_eq!(mouse_motion(&mut reference, (960, 540), None), (0, 0));
        assert_eq!(reference, Some((960, 540))); // Failed/disabled warp uses the sample.
    }

    extern "system" fn noop(_: u8, _: *mut c_void) {}

    #[test]
    fn registrations_come_and_go() {
        let (mut a, mut b) = (0, 0);
        assert_eq!(
            RegisterAppStateChangeNotification(Some(noop), std::ptr::null_mut(), &mut a),
            0
        );
        assert_eq!(
            RegisterAppStateChangeNotification(Some(noop), std::ptr::null_mut(), &mut b),
            0
        );
        UnregisterAppStateChangeNotification(a);
        let left: Vec<_> = routines().iter().map(|r| r.0).collect();
        assert_eq!(left, [b]);
    }

    #[test]
    fn constrained_registrations_come_and_go() {
        let (mut a, mut b) = (0, 0);
        assert_eq!(
            RegisterAppConstrainedChangeNotification(Some(noop), std::ptr::null_mut(), &mut a),
            0
        );
        assert_eq!(
            RegisterAppConstrainedChangeNotification(Some(noop), std::ptr::null_mut(), &mut b),
            0
        );
        assert_eq!(
            RegisterAppConstrainedChangeNotification(None, std::ptr::null_mut(), &mut a),
            ERROR_INVALID_PARAMETER
        );
        UnregisterAppConstrainedChangeNotification(a);
        let left: Vec<_> = constrained().iter().map(|r| r.0).collect();
        assert_eq!(left, [b]);
    }

    /// What `recording_routine` saw: (context, flag) per call, in order.
    static CALLS: Mutex<Vec<(usize, u8)>> = Mutex::new(Vec::new());

    extern "system" fn recording_routine(flag: u8, context: *mut c_void) {
        CALLS.lock().unwrap().push((context as usize, flag));
    }

    #[test]
    fn constrained_routines_run_before_suspend_routines() {
        let r: Routine = recording_routine;
        constrain_then_suspend(&[(1, r, 10), (2, r, 11)], &[(3, r, 20), (4, r, 21)]);
        assert_eq!(*CALLS.lock().unwrap(), [(10, 1), (11, 1), (20, 1), (21, 1)]);
    }

    #[test]
    fn oversized_windows_shrink_to_the_screen() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        assert_eq!(fit_into(&area, 3840, 2160), (1848, 1040));
        assert_eq!(fit_into(&area, 1280, 720), (1280, 720));
        assert_eq!(
            fit_into(&area, wm::CW_USEDEFAULT, 0),
            (wm::CW_USEDEFAULT, 0)
        );
    }

    #[test]
    fn configured_window_limit_fits_4k_into_1080p() {
        let area = RECT {
            left: 100,
            top: 50,
            right: 2660,
            bottom: 1490,
        };
        assert_eq!(fit_with_limit(&area, 3840, 2160, Some((1920, 1080))), (1920, 1080));
        assert_eq!(fit_with_limit(&area, 640, 480, Some((1920, 1080))), (640, 480));
        assert_eq!(fit_with_limit(&area, 3840, 2160, None), (2560, 1440));
    }

    #[test]
    fn configured_window_limit_still_respects_the_work_area() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        assert_eq!(fit_with_limit(&area, 3840, 2160, Some((2560, 1440))), (1848, 1040));
        assert_eq!(
            fit_with_limit(&area, wm::CW_USEDEFAULT, 0, Some((1920, 1080))),
            (wm::CW_USEDEFAULT, 0)
        );
    }

    #[test]
    fn configured_window_limit_preserves_non_widescreen_proportions() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 2560,
            bottom: 1440,
        };
        assert_eq!(fit_with_limit(&area, 1600, 1200, Some((1920, 1080))), (1440, 1080));
    }

    #[test]
    fn window_limit_requires_two_positive_dimensions() {
        assert_eq!(parse_window_limit("1920x1080"), Some((1920, 1080)));
        assert_eq!(parse_window_limit(" 1920 X 1080 "), Some((1920, 1080)));
        for bad in [
            "",
            "1920",
            "0x1080",
            "1920x0",
            "-1x1080",
            "1920x-1",
            "1920x1080x2",
            "2147483648x1080",
        ] {
            assert_eq!(parse_window_limit(bad), None, "{bad}");
        }
    }

    #[test]
    fn window_messages_are_said_in_words() {
        // WINDOWPOS flags
        assert_eq!(place_changes(0), "moved, sized, z-order");
        assert_eq!(place_changes(wm::SWP_NOMOVE | wm::SWP_NOSIZE | wm::SWP_NOZORDER), "nothing");
        assert_eq!(place_changes(wm::SWP_NOMOVE | wm::SWP_NOZORDER | wm::SWP_FRAMECHANGED), "sized, frame changed");
        assert_eq!(place_changes(wm::SWP_NOSIZE | wm::SWP_NOZORDER | wm::SWP_SHOWWINDOW), "moved, shown");
        assert_eq!(place_changes(wm::SWP_NOSIZE | wm::SWP_NOMOVE | wm::SWP_NOZORDER | wm::SWP_HIDEWINDOW), "hidden");
        // placed
        let place = Place { x: 10, y: 20, cx: 1280, cy: 720, flags: wm::SWP_NOZORDER };
        assert_eq!(
            window_event(wm::WM_WINDOWPOSCHANGED, 0, 0, Some(place), None),
            Some(("placed", "rect=(10,20,1290,740) moved, sized".to_owned()))
        );
        assert_eq!(window_event(wm::WM_WINDOWPOSCHANGED, 0, 0, None, None), None);
        // shown and hidden, with the reason
        assert_eq!(window_event(wm::WM_SHOWWINDOW, 1, 0, None, None), Some(("shown", "reason=a call to ShowWindow".to_owned())));
        assert_eq!(
            window_event(wm::WM_SHOWWINDOW, 0, wm::SW_PARENTCLOSING as isize, None, None),
            Some(("hidden", "reason=its parent was minimised or hidden".to_owned()))
        );
        // restyled: style, then extended style
        assert_eq!(
            window_event(wm::WM_STYLECHANGED, wm::GWL_STYLE as usize, 0, None, Some((0x16cf_0000, 0x9000_0000))),
            Some(("restyled", "style 0x16cf0000 -> 0x90000000".to_owned()))
        );
        assert_eq!(
            window_event(wm::WM_STYLECHANGED, wm::GWL_EXSTYLE as usize, 0, None, Some((0x100, 0x8))),
            Some(("restyled", "ex 0x00000100 -> 0x00000008".to_owned()))
        );
        assert_eq!(window_event(wm::WM_STYLECHANGED, 0, 0, None, None), None);
        // sized: the client size is in lparam's two words
        let size = (720isize << 16) | 1280;
        assert_eq!(window_event(wm::WM_SIZE, wm::SIZE_MINIMIZED as usize, size, None, None), Some(("minimised", "client=1280x720".to_owned())));
        assert_eq!(window_event(wm::WM_SIZE, wm::SIZE_MAXIMIZED as usize, size, None, None).map(|e| e.0), Some("maximised"));
        assert_eq!(window_event(wm::WM_SIZE, wm::SIZE_RESTORED as usize, size, None, None).map(|e| e.0), Some("restored"));
        // activation: the window's carries the state in the low word of wparam
        assert_eq!(window_event(wm::WM_ACTIVATE, 0x0001_0001, 0, None, None).map(|e| e.0), Some("activated"));
        assert_eq!(window_event(wm::WM_ACTIVATE, 0x0001_0000, 0, None, None).map(|e| e.0), Some("deactivated"));
        assert_eq!(window_event(wm::WM_ACTIVATEAPP, 1, 0, None, None).map(|e| e.0), Some("activated"));
        assert_eq!(window_event(wm::WM_ACTIVATEAPP, 0, 0, None, None).map(|e| e.0), Some("deactivated"));
        assert_eq!(window_event(wm::WM_DISPLAYCHANGE, 32, size, None, None), Some(("display changed", "bits=32 size=1280x720".to_owned())));
        assert_eq!(window_event(wm::WM_DPICHANGED, 0x0078_0078, 0, None, None), Some(("dpi changed", "dpi=120".to_owned())));
        assert_eq!(window_event(wm::WM_NCDESTROY, 0, 0, None, None), Some(("destroyed", String::new())));
        // anything else is not logged
        assert_eq!(window_event(wm::WM_MOUSEMOVE, 0, 0, None, None), None);
    }

    #[test]
    fn a_run_writes_at_most_the_capped_number_of_window_lines_and_then_one_more() {
        let count = AtomicU32::new(0);
        let slots: Vec<Line> = (0..6).map(|_| window_line_slot(&count, 3)).collect();
        assert_eq!(slots, [Line::Write, Line::Write, Line::Write, Line::Last, Line::Drop, Line::Drop]);
    }

    #[test]
    fn fullscreen_box_preserves_aspect_on_ultrawide_and_tall_screens() {
        // 4K 16:9 on a 5120x2160 (21:9) display: native 1:1 3840x2160 centred with 640px bars.
        assert_eq!(fullscreen_box(5120, 2160, 3840, 2160, false), (640, 0, 3840, 2160));
        // 1440p 16:9 on a 5120x2160 (21:9) display: scaled 1.5x to 3840x2160 centred.
        assert_eq!(fullscreen_box(5120, 2160, 2560, 1440, false), (640, 0, 3840, 2160));
        // 1440p 16:9 on a 5120x1440 (32:9) display: 2560x1440 centred with 1280px bars.
        assert_eq!(fullscreen_box(5120, 1440, 2560, 1440, false), (1280, 0, 2560, 1440));
        // 16:9 on a 16:10 (2560x1600) display: letterboxed vertically at 2560x1440.
        assert_eq!(fullscreen_box(2560, 1600, 2560, 1440, false), (0, 80, 2560, 1440));
        // Explicit stretch fills the screen.
        assert_eq!(fullscreen_box(5120, 2160, 3840, 2160, true), (0, 0, 5120, 2160));
    }

    #[test]
    fn borderless_style_drops_the_frame_and_keeps_the_rest() {
        let style = wm::WS_OVERLAPPEDWINDOW | wm::WS_VISIBLE;
        let ex = wm::WS_EX_WINDOWEDGE | wm::WS_EX_CLIENTEDGE | wm::WS_EX_TOPMOST;
        let (s, e) = borderless_style(style, ex);
        assert_eq!(s, wm::WS_POPUP | wm::WS_VISIBLE);
        assert_eq!(e, wm::WS_EX_TOPMOST);
        assert_eq!(borderless_style(s, e), (s, e));
    }

    #[test]
    fn alt_enter_is_told_from_enter_and_other_keys() {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{VK_F4, VK_RETURN};
        let alt = 1isize << 29;
        let ret = VK_RETURN as usize;
        assert!(is_alt_enter(wm::WM_SYSKEYDOWN, ret, alt));
        assert!(is_alt_enter(wm::WM_SYSKEYUP, ret, alt));
        assert!(is_alt_enter(wm::WM_SYSCHAR, 0x0d, alt));
        assert!(!is_alt_enter(wm::WM_SYSKEYDOWN, ret, 0));
        assert!(!is_alt_enter(wm::WM_KEYDOWN, ret, alt));
        assert!(!is_alt_enter(wm::WM_SYSKEYDOWN, VK_F4 as usize, alt));
    }

    #[test]
    fn hooked_windows_still_reach_the_title_procedure() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("before"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        let mut text = [0u16; 16];
        // SAFETY: our window; the buffer holds 16 characters.
        unsafe {
            assert_eq!(wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32 & wm::WS_POPUP != 0, enabled("VICTORY_FULLSCREEN"));
            wm::SetWindowTextW(hwnd, w!("after"));
            let n = wm::GetWindowTextW(hwnd, text.as_mut_ptr(), 16);
            assert_eq!(String::from_utf16_lossy(&text[..n as usize]), "after");
            assert!(
                TITLE_PROCS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains_key(&(hwnd as usize))
            );
            wm::DestroyWindow(hwnd);
            assert!(
                !TITLE_PROCS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains_key(&(hwnd as usize))
            );
        }
    }

    thread_local! {
        /// The system commands `recording` received, low four bits cleared.
        static COMMANDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Stands in for a title's procedure: notes system commands and acts
    /// on none of them (no menu loop, no minimising).
    extern "system" fn recording(
        hwnd: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if message == wm::WM_SYSCOMMAND {
            COMMANDS.with(|c| c.borrow_mut().push(wparam & 0xFFF0));
            return 0;
        }
        // SAFETY: the system's default procedure, called as the system would.
        unsafe { wm::DefWindowProcW(hwnd, message, wparam, lparam) }
    }

    #[test]
    fn the_keyboard_menu_never_reaches_the_title() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("menu"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        // SAFETY: our window, owned by this thread, so each message is
        // handled before SendMessageW returns. `recording` stands in for the
        // title's procedure and the original is put back before the window
        // is destroyed.
        unsafe {
            let title = TITLE_PROCS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(hwnd as usize, recording as *const () as isize);
            let command = |c: u32, key: u8| {
                wm::SendMessageW(hwnd, wm::WM_SYSCOMMAND, c as usize, LPARAM::from(key))
            };
            command(wm::SC_KEYMENU, 0); // Alt or F10
            command(wm::SC_KEYMENU, b' '); // Alt+Space
            command(wm::SC_KEYMENU | 1, 0); // the low bits are the system's
            command(wm::SC_MINIMIZE, 0);
            if let Some(title) = title {
                TITLE_PROCS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(hwnd as usize, title);
            }
            wm::DestroyWindow(hwnd);
        }
        let seen = COMMANDS.with(|c| c.borrow().clone());
        assert_eq!(seen, [wm::SC_MINIMIZE as usize]);
    }

    /// The user's close and another program's WM_CLOSE to the top-level window
    /// end the title; nothing else does.
    #[test]
    fn closes_asked_of_the_window_end_the_title() {
        let command = |c: u32| close_request(wm::WM_SYSCOMMAND, c as usize, true);
        assert_eq!(command(wm::SC_CLOSE), Some("window closed"));
        assert_eq!(command(wm::SC_CLOSE | 2), Some("window closed")); // the low bits are the system's
        assert_eq!(close_request(wm::WM_CLOSE, 0, true), Some("window closed (WM_CLOSE)"));
        assert_eq!(close_request(wm::WM_CLOSE, 0, false), None); // a child window's
        for c in [wm::SC_KEYMENU, wm::SC_MINIMIZE, wm::SC_MAXIMIZE] {
            assert_eq!(command(c), None);
        }
        for message in [wm::WM_DESTROY, wm::WM_NCDESTROY, wm::WM_SIZE] {
            assert_eq!(close_request(message, wm::SC_CLOSE as usize, true), None);
        }
    }
}

/// Whether `message` is a key, character, raw-input or mouse message (`WM_INPUT`, `WM_KEYFIRST`
/// to `WM_KEYLAST`, `WM_MOUSEFIRST` to `WM_MOUSELAST`).
#[cfg(windows)]
fn keys_or_mouse(message: u32) -> bool {
    message == 0x00FF || (0x0100..=0x0109).contains(&message) || (0x0200..=0x020E).contains(&message)
}
