//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap
//! (unless `VICTORY_LATE_WAIT=1`, see [`late`]);
//! overlap them with per-submission fences once more than clears run.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::Context;
use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WAIT_OBJECT_0, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough.
const RTV_RING: u32 = 1024;

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<u64>,
    event: HANDLE,
    // Kept alive so `rtv_start` remains valid.
    #[allow(dead_code)]
    rtvs: ID3D12DescriptorHeap,
    rtv_start: usize,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`.
    #[allow(dead_code)]
    dsvs: ID3D12DescriptorHeap,
    dsv_start: usize,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// With `VICTORY_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Presentation>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
    /// 1-descriptor shader-visible fallback heaps bound when a command list
    /// omits a view or sampler heap while using directly-indexed root signatures.
    fallback_view: OnceLock<Option<ID3D12DescriptorHeap>>,
    fallback_sampler: OnceLock<Option<ID3D12DescriptorHeap>>,
    /// With [`relay_copy`]: the card's copy queue and the list for it, made
    /// once ([`Host::relay_copying`]); `None` inside if they could not be.
    relay_copying: OnceLock<Option<(Prelude, ID3D12CommandQueue)>>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
const RETIRED_SHARDS: usize = 16;
static RETIRED: [Mutex<std::collections::VecDeque<(u64, Retired)>>; RETIRED_SHARDS] =
    [const { Mutex::new(std::collections::VecDeque::new()) }; RETIRED_SHARDS];

fn retired_shard() -> &'static Mutex<std::collections::VecDeque<(u64, Retired)>> {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local! {
        static INDEX: usize = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & (RETIRED_SHARDS - 1);
    }
    &RETIRED[INDEX.with(|&i| i)]
}
/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A retired object, dropped on whatever thread finishes the submission.
#[allow(dead_code)]
enum Retired {
    Any(Box<dyn std::any::Any>),
    /// What a descriptor slot showed: 20,000 a frame, without a box each.
    Resource(ID3D12Resource),
}
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// [`now_ms`] to the system's tick (16 ms): a few nanoseconds, where the
/// performance counter's are 25. For what is noted tens of thousands of
/// times a frame and read in tenths of a second.
pub(crate) fn coarse_ms() -> u64 {
    use windows_sys::Win32::System::SystemInformation::GetTickCount64;
    // The same beginning as `now_ms`.
    static BEGAN: OnceLock<u64> = OnceLock::new();
    // SAFETY: a plain query.
    let now = unsafe { GetTickCount64() };
    now.saturating_sub(*BEGAN.get_or_init(|| now.saturating_sub(now_ms())))
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start. Host copies of title memory, staging buffers and
/// host textures note when they were last used with it.
pub(crate) fn moment() -> u64 {
    (crate::frame::current() << 32) | ((coarse_ms() / 100) & 0xffff_ffff)
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// How long host copies of textures the title fills must have been idle to
/// be let go, in milliseconds, and how many bytes of them go at most (the
/// longest idle first): none but those of ten minutes while what is in use
/// of the card (`used`: without what our own blocks have free, with what is
/// kept free for others) is under 88 % of its budget, else enough to come
/// down to 85 %. `VICTORY_TEXTURE_KEEP=0`: [`vram_idle_ms`]' older rule,
/// all that are idle; `=1`: that rule with its two longer times.
///
/// (By those times everything idle for 2.5 s went from 75 % of the budget
/// on: 61,000 of them in the first 300 s of session play-1125-0203, at 78 to
/// 80 %, of which 13,000 were made and uploaded again.)
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn vram_keep(budget: u64, used: u64) -> (u64, u64) {
    vram_keep_below(budget, used, budget / 100 * 90)
}

/// [`vram_keep`] around the texture queue's line `line` (`crate::resource::room_line`)
/// instead of 90 % of the budget: none go while `used` is 2 % of the budget
/// under it or more, those idle 5 s go down to 5 % under it while it is
/// under 5 % over it, those idle 1.5 s above that. (At a line of 90 %: 88,
/// 85 and 95 %, as [`vram_keep`] was.)
pub(crate) fn vram_keep_below(budget: u64, used: u64, line: u64) -> (u64, u64) {
    const KEPT_MS: u64 = 600_000;
    const IDLE_MS: u64 = 5_000;
    const SHORT_MS: u64 = 1_500;
    if budget == 0 {
        return (IDLE_MS, u64::MAX);
    }
    let step = budget / 100;
    let aim = line.saturating_sub(5 * step);
    if used < line.saturating_sub(2 * step) {
        (KEPT_MS, u64::MAX)
    } else if used < line + 5 * step {
        (IDLE_MS, used.saturating_sub(aim))
    } else {
        (SHORT_MS, used.saturating_sub(aim))
    }
}

/// Effective idle timeout (in milliseconds) for VRAM-backed host textures,
/// scaled down under VRAM pressure. Never returns less than 1,000 ms so
/// handles not yet recorded into a list or slot remain protected.
///
/// With room on the card nothing has to go: in session play-1125-0127 88,000
/// of them (31 GB) went after 5 s with 7 GB of the card free, and 24,700
/// (12 GB) had to be made and uploaded again.
/// `VICTORY_TEXTURE_KEEP=0`: 5 s there too, as before.
pub(crate) fn vram_idle_ms(video_memory: Option<[u64; 4]>) -> u64 {
    static KEEP: OnceLock<bool> = OnceLock::new();
    let keep = *KEEP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_KEEP").is_none_or(|v| v != "0"));
    vram_idle_for(video_memory, keep)
}

fn vram_idle_for(video_memory: Option<[u64; 4]>, keep: bool) -> u64 {
    const KEPT_MS: u64 = 600_000;
    const LONG_MS: u64 = 30_000;
    const NORMAL_MS: u64 = 5_000;
    const MODERATE_MS: u64 = 2_500;
    const HIGH_MS: u64 = 1_000;
    let Some([budget, used, ..]) = video_memory else {
        return NORMAL_MS;
    };
    if budget == 0 {
        return NORMAL_MS;
    }
    let used_pct = (u128::from(used) * 100) / u128::from(budget);
    if used_pct >= 85 {
        HIGH_MS
    } else if used_pct >= 75 {
        MODERATE_MS
    } else if !keep {
        NORMAL_MS
    } else if used_pct >= 68 {
        LONG_MS
    } else {
        KEPT_MS
    }
}

/// Whether new memory is made resident, and waited for, before anything can
/// name it (on by default; `VICTORY_WAIT_RESIDENT=0`: as before). A heap or
/// resource of the default kind is resident once it is made, but its
/// mapping into the card's address space is work of the system's that runs
/// later: only lists sent after it wait for it. Lists sent before run on,
/// and read our descriptor heaps as they are: a slot that shows a texture
/// in a new block is a page fault for them until the block is mapped. The
/// device losses of the night of 2026-11-25 were that (run n08: the fault
/// lay in a texture made in the same tenth of a second, in a new block).
fn wait_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_RESIDENT").is_none_or(|v| v != "0"))
}

/// Whether plain buffers are waited for as well ([`wait_resident`]).
/// `VICTORY_WAIT_RESIDENT=textures` waits for texture blocks and textures
/// only: the device losses above lay in texture blocks, and the waits for
/// buffers are most of them (an RTX 4090 run: 59,000 waits, 18.1 s, the
/// longest 1.2 s; on an RTX 3080, 212,000 waits, 60.8 s, Belobug issue #346).
fn wait_resident_buffers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_RESIDENT").is_none_or(|v| v != "0" && v != "textures"))
}

/// The flag memory is made with that [`resident`] waits for.
pub(crate) fn not_resident() -> D3D12_HEAP_FLAGS {
    if wait_resident() { D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT } else { D3D12_HEAP_FLAG_NONE }
}

/// [`not_resident`], [`resident`] and [`mapped`] for a plain buffer
/// ([`wait_resident_buffers`]).
pub(crate) fn buffer_not_resident() -> D3D12_HEAP_FLAGS {
    if wait_resident_buffers() { not_resident() } else { D3D12_HEAP_FLAG_NONE }
}

pub(crate) fn buffer_resident(device: &ID3D12Device, object: &impl Interface) -> windows::core::Result<()> {
    if wait_resident_buffers() { resident(device, object) } else { Ok(()) }
}

pub(crate) fn buffer_mapped(device: &ID3D12Device) -> windows::core::Result<()> {
    if wait_resident_buffers() { mapped(device) } else { Ok(()) }
}

struct MappedBarrier<S> {
    needed: std::sync::atomic::AtomicU64,
    done: std::sync::atomic::AtomicU64,
    state: Mutex<S>,
}

impl<S> MappedBarrier<S> {
    const fn new(state: S) -> Self {
        Self {
            needed: std::sync::atomic::AtomicU64::new(0),
            done: std::sync::atomic::AtomicU64::new(0),
            state: Mutex::new(state),
        }
    }

    fn wait<E>(&self, flush: impl FnOnce(&mut S) -> Result<(), E>) -> Result<bool, E> {
        let ticket = self.needed.fetch_add(1, Ordering::AcqRel) + 1;
        if self.done.load(Ordering::Acquire) >= ticket {
            return Ok(false);
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.done.load(Ordering::Acquire) >= ticket {
            return Ok(false);
        }
        let covered = self.needed.load(Ordering::Acquire);
        flush(&mut state)?;
        self.done.store(covered, Ordering::Release);
        Ok(true)
    }
}

/// How much new memory is made without zeros (`VICTORY_NOT_ZEROED`, default
/// 0: all of it zeroed). 1: texture blocks and committed textures the title
/// fills, whose every texel is uploaded before anything reads it. 2: render
/// targets and depth buffers too, which the title clears before use. Never
/// unordered-access textures or buffers. The system zeroes memory it hands
/// to a process unless it was that process's own before; in a play
/// run of 2026-11-27 making new memory resident took 2.4 s of the first
/// world frame (29k calls, 23.9 s over the run).
fn zero_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_NOT_ZEROED").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// [`not_resident`], plus not zeroed for memory of `level` (see
/// [`zero_level`]: 1 title-filled textures and their blocks, 2 targets and
/// depth).
pub(crate) fn fresh(level: u8) -> D3D12_HEAP_FLAGS {
    if level != 0 && zero_level() >= level {
        not_resident() | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED
    } else {
        not_resident()
    }
}

/// A queue of its own that new memory is waited for with ([`mapped`]).
struct Aside {
    queue: ID3D12CommandQueue,
    list: ID3D12CommandList,
    fence: ID3D12Fence,
    event: windows::Win32::Foundation::HANDLE,
    value: u64,
    _keep: (ID3D12CommandAllocator, [ID3D12Resource; 2]),
}
// SAFETY: D3D12 objects are free-threaded, the event is waited on by one
// thread at a time (the lock).
unsafe impl Send for Aside {}

static ASIDE: MappedBarrier<Option<Aside>> = MappedBarrier::new(None);

/// New memory of the card is mapped into its address space when this
/// returns: a copy of a few bytes is sent to a queue of ours after the
/// memory was made, which the system starts only when all mappings asked
/// for so far are done, and waited for. (`MakeResident` came back before
/// that: run n11 was lost as n08 was with it alone.) Best done off a hot
/// path: a tenth of a millisecond to some. Concurrent callers coalesce onto
/// a single queue flush that starts after all of them arrived.
pub(crate) fn mapped(device: &ID3D12Device) -> windows::core::Result<()> {
    if !wait_resident() {
        return Ok(());
    }
    let _fb = crate::frame_bound::new_memory();
    let started = std::time::Instant::now();
    let flushed = ASIDE.wait(|aside| -> windows::core::Result<()> {
        // SAFETY: plain object creation; the objects the list names are kept.
        unsafe {
            if aside.is_none() {
                let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> windows::core::Result<ID3D12Resource> {
                    let mut made: Option<ID3D12Resource> = None;
                    device.CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: 256,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut made,
                    )?;
                    made.ok_or_else(windows::core::Error::empty)
                };
                let from = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
                let to = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
                let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    ..Default::default()
                })?;
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                list.CopyBufferRegion(&to, 0, &from, 0, 16);
                list.Close()?;
                *aside = Some(Aside {
                    queue,
                    list: list.cast()?,
                    fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                    event: CreateEventW(None, false, false, None)?,
                    value: 0,
                    _keep: (allocator, [from, to]),
                });
            }
            let Some(a) = aside.as_mut() else { return Ok(()) };
            a.queue.ExecuteCommandLists(&[Some(a.list.clone())]);
            a.value += 1;
            a.queue.Signal(&a.fence, a.value)?;
            if a.fence.GetCompletedValue() < a.value {
                a.fence.SetEventOnCompletion(a.value, a.event)?;
                WaitForSingleObject(a.event, INFINITE);
            }
            Ok(())
        }
    })?;
    if !flushed {
        MAPPED[3].fetch_add(1, Ordering::Relaxed);
        return Ok(());
    }
    let us = started.elapsed().as_micros() as u64;
    MAPPED[0].fetch_add(1, Ordering::Relaxed);
    MAPPED[1].fetch_add(us, Ordering::Relaxed);
    MAPPED[2].fetch_max(us, Ordering::Relaxed);
    let n = MAPPED[0].load(Ordering::Relaxed);
    if n == 1 || n.is_multiple_of(200) {
        let coalesced = MAPPED[3].load(Ordering::Relaxed);
        tracing::info!(
            "new card memory waited for until it is mapped (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times ({coalesced} coalesced), {:.1} ms, the longest {:.1} ms",
            MAPPED[1].load(Ordering::Relaxed) as f64 / 1000.0,
            MAPPED[2].load(Ordering::Relaxed) as f64 / 1000.0
        );
    }
    Ok(())
}

/// Times, microseconds, longest, and coalesced waiters of [`mapped`].
static MAPPED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Runs `f` on the dedicated `COPY` queue under `ASIDE`'s lock, then signals
/// and waits for completion so GPU page-table updates (`UpdateTileMappings`)
/// are visible to every queue before returning.
pub(crate) fn with_copy_queue_sync(
    device: &ID3D12Device,
    f: impl FnOnce(&ID3D12CommandQueue),
) -> windows::core::Result<()> {
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    let mut aside = ASIDE.state.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: plain queue/fence/event initialization and synchronous fence wait.
    unsafe {
        if aside.is_none() {
            let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> windows::core::Result<ID3D12Resource> {
                let mut made: Option<ID3D12Resource> = None;
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut made,
                )?;
                made.ok_or_else(windows::core::Error::empty)
            };
            let from = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let to = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.CopyBufferRegion(&to, 0, &from, 0, 16);
            list.Close()?;
            *aside = Some(Aside {
                queue,
                list: list.cast()?,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                event: CreateEventW(None, false, false, None)?,
                value: 0,
                _keep: (allocator, [from, to]),
            });
        }
        let Some(a) = aside.as_mut() else { return Ok(()) };
        f(&a.queue);
        a.value += 1;
        a.queue.Signal(&a.fence, a.value)?;
        if a.fence.GetCompletedValue() < a.value {
            a.fence.SetEventOnCompletion(a.value, a.event)?;
            WaitForSingleObject(a.event, INFINITE);
        }
    }
    Ok(())
}

/// New memory (made with [`not_resident`]) is resident when this returns.
pub(crate) fn resident(device: &ID3D12Device, object: &impl Interface) -> windows::core::Result<()> {
    if !wait_resident() {
        return Ok(());
    }
    let _fb = crate::frame_bound::new_memory();
    let started = std::time::Instant::now();
    let object: ID3D12Pageable = object.cast()?;
    // SAFETY: a live heap or resource of the device's.
    let made = unsafe { device.MakeResident(&[Some(object)]) };
    let us = started.elapsed().as_micros() as u64;
    RESIDENT[0].fetch_add(1, Ordering::Relaxed);
    RESIDENT[1].fetch_add(us, Ordering::Relaxed);
    RESIDENT[2].fetch_max(us, Ordering::Relaxed);
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = RESIDENT[0].load(Ordering::Relaxed);
    if n >= 1000 * (SAID.load(Ordering::Relaxed) + 1) {
        SAID.store(n / 1000, Ordering::Relaxed);
        tracing::info!(
            "new memory waited for (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
            RESIDENT[1].load(Ordering::Relaxed) as f64 / 1000.0,
            RESIDENT[2].load(Ordering::Relaxed) as f64 / 1000.0
        );
    }
    made
}

/// Whether memory of the card that shaders use every frame is made with the
/// highest residency priority (`VICTORY_RESIDENCY_HIGH=1`; off by default):
/// card buffers (card sides of title buffers and windows, hash buffers) and
/// render targets, depth, and unordered-access textures and their twins.
/// Plain textures keep the normal priority. When the card's budget runs short
/// the system moves memory into the PC's, and with this it moves plain
/// textures first. Same-settings runs step once into frames 40% slower at
/// 167-240 s and stay there, the card busy at low power, as if something it
/// reads every frame went to the PC's memory.
fn residency_high() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RESIDENCY_HIGH").is_some_and(|v| v == "1"))
}

/// Gives new card memory shaders use every frame the highest residency
/// priority, with [`residency_high`].
pub(crate) fn hot(device: &ID3D12Device, object: &impl Interface) {
    if !residency_high() {
        return;
    }
    let (Ok(device), Ok(object)) = (device.cast::<ID3D12Device1>(), object.cast::<ID3D12Pageable>()) else {
        return;
    };
    // SAFETY: a live heap or resource of the device's, one object and one priority.
    let set = unsafe { device.SetResidencyPriority(1, &Some(object), &D3D12_RESIDENCY_PRIORITY_MAXIMUM) };
    let n = HOT[0].fetch_add(1, Ordering::Relaxed) + 1;
    if set.is_err() {
        HOT[1].fetch_add(1, Ordering::Relaxed);
    }
    if n == 1 || n.is_multiple_of(1000) {
        tracing::info!(
            "card memory shaders use every frame kept on the card before textures (VICTORY_RESIDENCY_HIGH), since the start: {n} allocations, {} refused",
            HOT[1].load(Ordering::Relaxed)
        );
    }
}

/// Allocations [`hot`] gave the highest priority, and those the system refused.
static HOT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// Whether new memory is only asked to be made resident where it is made
/// (`VICTORY_RESIDENT_LATER=1`; off by default), with
/// `EnqueueMakeResident`: the system pages it in while we go on and signals
/// a fence of ours. What could name it waits then: a slot of our descriptor
/// heap before it is written ([`settle`]: on the CPU, then [`mapped`] once for
/// all asked so far, since lists already sent read the heap as it is), and a
/// queue before lists are sent to it ([`before_send`]: on the card). Memory the
/// CPU maps where it is made is still waited for there.
fn resident_later() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RESIDENT_LATER").is_some_and(|v| v == "1"))
}

/// The fence [`resident_soon`] asks with, and the device that asks.
static LATER: OnceLock<Option<(ID3D12Device3, ID3D12Fence)>> = OnceLock::new();
/// The last value asked for, and the last one [`settle`] waited for.
static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SETTLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Asked, microseconds asking, settles that waited, microseconds of them
/// (with [`mapped`]), the longest, queue waits.
static LATER_STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// New memory (made with [`not_resident`]) is resident when this returns,
/// and mapped too with `map`; with [`resident_later`], asked to be.
pub(crate) fn resident_soon(device: &ID3D12Device, object: &impl Interface, map: bool) -> windows::core::Result<()> {
    if !wait_resident() {
        return Ok(());
    }
    if resident_later()
        && let Some((asker, fence)) = LATER
            .get_or_init(|| {
                // SAFETY: plain creation.
                let made = device.cast::<ID3D12Device3>().and_then(|d| Ok((d, unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? })));
                made.inspect_err(|e| tracing::warn!(error = %e, "no EnqueueMakeResident: new memory is waited for where it is made")).ok()
            })
            .as_ref()
    {
        static ASKING: Mutex<()> = Mutex::new(());
        let started = std::time::Instant::now();
        let object: ID3D12Pageable = object.cast()?;
        let _one = ASKING.lock().unwrap_or_else(|e| e.into_inner());
        let value = ASKED.load(Ordering::Relaxed) + 1;
        // SAFETY: a live heap or resource of the device's, our fence.
        unsafe { asker.EnqueueMakeResident(D3D12_RESIDENCY_FLAG_NONE, &[Some(object)], fence, value)? };
        ASKED.store(value, Ordering::Release);
        LATER_STATS[0].fetch_add(1, Ordering::Relaxed);
        LATER_STATS[1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        return Ok(());
    }
    resident(device, object)?;
    if map { mapped(device) } else { Ok(()) }
}

/// What [`resident_soon`] asked for is resident and mapped when this
/// returns. Called before a slot of our descriptor heap is written.
pub(crate) fn settle() {
    let asked = ASKED.load(Ordering::Acquire);
    if asked != SETTLED.load(Ordering::Acquire) {
        wait_asked(asked);
    }
}

#[cold]
fn wait_asked(asked: u64) {
    // (The event's handle as a number: a handle is not Send.)
    static WAITING: Mutex<Option<usize>> = Mutex::new(None);
    let Some(Some((asker, fence))) = LATER.get() else { return };
    let started = std::time::Instant::now();
    let mut event = WAITING.lock().unwrap_or_else(|e| e.into_inner());
    if SETTLED.load(Ordering::Acquire) >= asked {
        return;
    }
    // SAFETY: our fence, an event only this lock's holder waits on.
    unsafe {
        if fence.GetCompletedValue() < asked {
            if event.is_none() {
                *event = CreateEventW(None, false, false, None).ok().map(|e| e.0 as usize);
            }
            match event.map(|e| HANDLE(e as *mut _)) {
                Some(e) if fence.SetEventOnCompletion(asked, e).is_ok() => {
                    WaitForSingleObject(e, INFINITE);
                }
                _ => {
                    while fence.GetCompletedValue() < asked {
                        std::thread::yield_now();
                    }
                }
            }
        }
    }
    if let Ok(device) = asker.cast::<ID3D12Device>()
        && let Err(e) = mapped(&device)
    {
        tracing::warn!(error = %e, "new memory not waited for until it is mapped");
    }
    SETTLED.fetch_max(asked, Ordering::Release);
    let us = started.elapsed().as_micros() as u64;
    let n = LATER_STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
    LATER_STATS[3].fetch_add(us, Ordering::Relaxed);
    LATER_STATS[4].fetch_max(us, Ordering::Relaxed);
    if n == 1 || n.is_multiple_of(200) {
        let ms = |i: usize| LATER_STATS[i].load(Ordering::Relaxed) as f64 / 1000.0;
        tracing::info!(
            "new memory asked to be resident where it is made (VICTORY_RESIDENT_LATER=1), since the start: {} times, {:.1} ms asking; waited for before a descriptor slot {n} times, {:.1} ms with the mapping, the longest {:.1} ms; queues waited on the card {} times",
            LATER_STATS[0].load(Ordering::Relaxed),
            ms(1),
            ms(3),
            ms(4),
            LATER_STATS[5].load(Ordering::Relaxed)
        );
    }
}

/// Lists sent to `queue` after this wait on the card for what
/// [`resident_soon`] asked for.
pub(crate) fn before_send(queue: &ID3D12CommandQueue) {
    let asked = ASKED.load(Ordering::Acquire);
    if asked == 0 {
        return;
    }
    let Some(Some((_, fence))) = LATER.get() else { return };
    // SAFETY: our fence and a live queue.
    unsafe {
        if fence.GetCompletedValue() < asked {
            let _ = queue.Wait(fence, asked);
            LATER_STATS[5].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Times, microseconds and the longest of [`resident`].
static RESIDENT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether memory the card was given stays with it while there is room (on
/// by default; `VICTORY_KEEP_FREED=0`: it is given back as before). A shader
/// that reads past a view (a raw load through a typed, structured or
/// constant buffer view has no end on AMD: `indirect::tests::raw_loads_past_views`)
/// or through a slot that shows wrong data reads whatever lies there, and
/// nothing happens; where memory was given back it is a page fault, and the
/// device is lost. Both losses of 2026-11-25 were reads in memory given back
/// seconds before (a block of textures; a list's scratch and a window of
/// title memory). Kept are: empty blocks of textures ([`crate::pool`]) below
/// 85 % of the card's budget, windows of title memory and staging buffers
/// for five minutes with 12 GiB of the PC's memory free, and 1 GiB of
/// scratch chunks.
pub(crate) fn keep_freed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_FREED").is_none_or(|v| v != "0"))
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (staging
/// buffers, loose shadows, and the mapped pipeline library), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
/// With plenty of it five minutes ([`keep_freed`]).
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    let effective = match (avail_phys, crate::residency::headroom()) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    ram_idle_for(effective, keep_freed() && !crate::residency::limited_host_ram())
}

fn ram_idle_for(avail_phys: Option<u64>, keep: bool) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const KEPT_MS: u64 = 300_000;
    if keep && avail_phys.is_some_and(|avail| avail >= 12 * GIB) {
        return KEPT_MS;
    }
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Whether the sweep runs on its own thread (`VICTORY_SWEEP_ASYNC=1`, off by
/// default): below normal priority, kept off the frames' cores, without the
/// wait for the card the inline sweep makes at a present sent ahead. Only
/// with objects let go queued for [`bury_lag`] submissions, which is what
/// keeps what the sweep lets go of from being freed under a running list:
/// with `VICTORY_BURY_LAG=0` it is off.
pub(crate) fn sweep_async() -> bool {
    sweep_async_with(crate::asked_for!("VICTORY_SWEEP_ASYNC"), bury_lag())
}

/// [`sweep_async`] for a given switch and lag.
fn sweep_async_with(switch: bool, lag: u64) -> bool {
    switch && lag > 0
}

#[cfg(test)]
mod sweep_async_tests {
    use super::*;

    /// The sweep on its own thread needs the switch and a bury lag: with the
    /// lag 0 what it lets go of would be freed at once, under running lists.
    #[test]
    fn sweep_async_is_off_without_a_bury_lag() {
        assert!(sweep_async_with(true, 1));
        assert!(sweep_async_with(true, 64));
        assert!(!sweep_async_with(true, 0));
        assert!(!sweep_async_with(false, 64));
        assert!(!sweep_async_with(false, 0));
    }

    /// Retired objects wait for the submissions that may use them: one let
    /// go with submissions in the air is not dropped by the retiring.
    #[test]
    fn a_retired_object_waits_for_the_submissions() {
        struct Probe(std::sync::Arc<std::sync::atomic::AtomicBool>);
        impl Drop for Probe {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        if bury_lag() == 0 {
            return; // retiring drops at once with `VICTORY_BURY_LAG=0`
        }
        let dropped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let before = RETIREMENTS[1].load(Ordering::Relaxed);
        retire(Probe(dropped.clone()));
        assert!(!dropped.load(Ordering::SeqCst), "queued, not dropped");
        assert!(RETIREMENTS[1].load(Ordering::Relaxed) > before);
    }
}

/// Wakes the thread that runs [`sweep`] (started on the first call); the
/// sweep runs on the calling thread if that thread cannot be started. A wake
/// while a sweep runs is not queued: the next look comes in a second or so.
fn sweep_wake() {
    static SIGNAL: OnceLock<Option<&'static (Mutex<bool>, std::sync::Condvar)>> = OnceLock::new();
    let signal = SIGNAL.get_or_init(|| {
        let pair: &'static (Mutex<bool>, std::sync::Condvar) =
            Box::leak(Box::new((Mutex::new(false), std::sync::Condvar::new())));
        let spawned = std::thread::Builder::new().name("victory-sweep".into()).spawn(move || {
            crate::cores::keep_off_the_frames_cores("victory-sweep");
            // Below normal: the sweep never preempts the submitting thread,
            // the helpers or the title's threads.
            // SAFETY: the priority of the calling thread, always valid.
            unsafe {
                windows_sys::Win32::System::Threading::SetThreadPriority(
                    windows_sys::Win32::System::Threading::GetCurrentThread(),
                    windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL,
                );
            }
            loop {
                {
                    let mut due = pair.0.lock().unwrap_or_else(|e| e.into_inner());
                    while !*due {
                        due = pair.1.wait(due).unwrap_or_else(|e| e.into_inner());
                    }
                    *due = false;
                }
                sweep();
            }
        });
        match spawned {
            Ok(_) => Some(pair),
            Err(e) => {
                tracing::warn!(error = %e, "could not start the victory-sweep thread; sweeping inline");
                None
            }
        }
    });
    match signal {
        Some(pair) => {
            if let Ok(mut due) = pair.0.try_lock()
                && !*due
            {
                *due = true;
                pair.1.notify_one();
            }
        }
        None => sweep(),
    }
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory, staging buffers,
/// host copies of textures the title fills).
/// `VICTORY_SWEEP=0` keeps everything, as before. The memory sample of every
/// build is logged from here too (`VICTORY_MEMORY_SAMPLE_S`).
fn sweep() {
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`).
    crate::inplace::tick();
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::book::check();
    crate::residency::refresh();
    if crate::residency::pressured() {
        trim_spare_uploads();
        trim_spare_chunks();
        crate::texback::trim_read_backs();
        send::trim();
    }
    uav_pool::sweep_uav_spare();
    let video = host().and_then(|h| h.video_memory());
    crate::pool::room(video);
    memory_now(video);
    crate::pipeline::trim_library();
    crate::shadow::let_go_idle();
    crate::texture::let_go_idle();
    crate::resource::let_go_idle();
    // The memory sample of every build, after what the sweep let go
    // (`VICTORY_MEMORY_SAMPLE_S`: seconds between lines, 0 for none).
    memory_sample::tick(now);
}

/// Once a second at info: the process's committed memory and the card's
/// memory in use (for the scene-change benchmark's table): whether they
/// climb at scene changes, where residency waits pile up.
fn memory_now(video: Option<[u64; 4]>) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    let [budget, used, _, shared] = video.unwrap_or_default();
    tracing::info!(
        "memory now: committed {} MB, the card's own {} MB in use of a budget of {} MB, the PC's shared with the card {} MB in use",
        c.PagefileUsage >> 20,
        used >> 20,
        budget >> 20,
        shared >> 20
    );
}

/// The number of the newest submission begun, and of the newest of which all
/// before it have finished too.
pub(crate) fn submissions() -> (u64, u64) {
    (STARTED.load(Ordering::Acquire), FINISHED.load(Ordering::Acquire))
}

/// Monotonically advances [`FINISHED`] to at least `submission` once its GPU
/// commands have actually completed (invoked by `vulkan_bridge::CompletionHub`).
pub(crate) fn advance_finished(submission: u64) {
    FINISHED.fetch_max(submission, Ordering::Release);
}

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    // (Those the title made and the host has not begun get the next numbers.)
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    retired_shard()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back((started, Retired::Any(Box::new(object))));
}

/// [`retire`] for a resource.
pub(crate) fn retire_resource(object: ID3D12Resource) {
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    retired_shard()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back((started, Retired::Resource(object)));
}

/// How many submissions later than it could (the last one that may use it
/// has finished) an object let go is dropped, and a host list that has run
/// is reset, about two frames: the device losses of the night of 2026-11-25
/// were page faults in memory nothing of ours named any more, at no command
/// in particular. Objects let go while nothing runs wait as well: lists
/// recorded and not yet sent may name them. `VICTORY_BURY_LAG=0`: not.
fn bury_lag() -> u64 {
    static LAG: OnceLock<u64> = OnceLock::new();
    *LAG.get_or_init(|| {
        let default = if crate::residency::limited_host_ram() { 16 } else { 64 };
        std::env::var("VICTORY_BURY_LAG").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
    })
}

/// Drops what waited for submissions up to `finished` ([`bury_lag`]): on
/// the thread that only drops ([`grave`]), or with `VICTORY_BURY_ASIDE=0`
/// here. The numbers come in order within each thread's shard.
fn bury(finished: u64) {
    uav_pool::drain_retired_uavs(finished);
    bury_from(&RETIRED, finished, bury_lag(), bury_aside().then(grave).flatten());
}

/// [`bury`] from `shards`: what waited for submissions up to `finished`
/// less `lag` is taken out of each shard into one batch, which goes to
/// `grave` in one piece, or without one (or when it is behind) is dropped
/// here, now.
fn bury_from<T: Send + 'static>(
    shards: &[Mutex<std::collections::VecDeque<(u64, T)>>],
    finished: u64,
    lag: u64,
    grave: Option<&grave::Grave<T>>,
) {
    let finished = finished.saturating_sub(lag);
    let timing = relay_timing().then(Instant::now);
    let mut done: Vec<T> = Vec::new();
    let mut lock_time = timing.map(|_| Duration::ZERO);
    for shard in shards {
        let asked = timing.map(|_| Instant::now());
        let mut retired = shard.lock().unwrap_or_else(|e| e.into_inner());
        if let (Some(asked), Some(total)) = (asked, lock_time.as_mut()) {
            *total += asked.elapsed();
        }
        due_into(&mut retired, finished, &mut done);
    }
    if done.is_empty() && timing.is_none() {
        return;
    }
    let count = done.len();
    let drained = timing.map(|_| Instant::now());
    // Handed to the grave, which keeps the batch when it is not behind;
    // else dropped here.
    let handed_off = match grave {
        Some(grave) if count > 0 => grave.hand(done),
        _ => {
            drop(done);
            false
        }
    };
    if let (Some(start), Some(lock_time), Some(drained)) = (timing, lock_time, drained) {
        let total = start.elapsed();
        if total >= Duration::from_millis(5) {
            tracing::info!(
                finished,
                objects = count,
                handed_off,
                thread = std::thread::current().name().unwrap_or("unnamed"),
                total_us = total.as_micros() as u64,
                lock_us = lock_time.as_micros() as u64,
                drain_us = drained.duration_since(start).saturating_sub(lock_time).as_micros() as u64,
                release_us = total.saturating_sub(drained.duration_since(start)).as_micros() as u64,
                "slow retirement"
            );
        }
    }
}

/// What of `retired` (in order of the submission each waits for) waited
/// for submissions up to `finished`, taken out.
#[cfg(test)]
fn due<T>(retired: &mut std::collections::VecDeque<(u64, T)>, finished: u64) -> Vec<T> {
    let mut done = Vec::new();
    due_into(retired, finished, &mut done);
    done
}

/// [`due`], appended to `done` without a collect of its own (the shards'
/// locks are held meanwhile).
fn due_into<T>(retired: &mut std::collections::VecDeque<(u64, T)>, finished: u64, done: &mut Vec<T>) {
    let n = retired.iter().take_while(|(at, _)| *at <= finished).count();
    done.extend(retired.drain(..n).map(|(_, object)| object));
}

/// The end of a landing whose last flight was `last` (0: none), the
/// finished count already stored: `tell` gives the line its new state and
/// wakes the waiters; `bury` lets go what waited for the flights. With the
/// grave (`aside`) after the telling, so no waiter waits for releases;
/// without, before it, as it always was.
fn tell_and_bury(last: u64, aside: bool, mut bury: impl FnMut(u64), tell: impl FnOnce()) {
    if last > 0 && !aside {
        bury(last);
    }
    tell();
    if last > 0 && aside {
        bury(last);
    }
}

/// Whether what [`bury`] lets go is dropped by a thread of its own
/// ([`grave`]), and a landing tells the title and wakes its waiters before
/// it buries (`VICTORY_BURY_ASIDE=0`: dropped by the thread that buries,
/// the relay's after the finished count and before the line; `VICTORY_AB`
/// can flip it while the title runs).
pub(crate) fn bury_aside() -> bool {
    crate::toggled!("VICTORY_BURY_ASIDE")
}

/// The thread that drops what [`bury`] lets go (`grave`); none if it could
/// not be made (then dropped where buried).
fn grave() -> Option<&'static grave::Grave<Retired>> {
    static GRAVE: OnceLock<Option<grave::Grave<Retired>>> = OnceLock::new();
    GRAVE
        .get_or_init(|| {
            let made = grave::Grave::new("victory-bury", grave::MOST);
            if made.is_none() {
                tracing::warn!("no thread to drop retired objects: the thread that buries them drops them");
            }
            made
        })
        .as_ref()
}

/// For the relay's line: who dropped what [`bury`] let go, per frame.
fn graveyard(frames: f64) -> String {
    let aside = bury_aside();
    // Switched off: no thread is started just to report on it.
    if !aside {
        return "what landed submissions let go was dropped by the thread that lands (VICTORY_BURY_ASIDE=0)".into();
    }
    let Some(grave) = grave() else {
        return "what landed submissions let go was dropped by the thread that lands (no thread of its own)".into();
    };
    let c = grave.counts();
    let take = |a: &std::sync::atomic::AtomicU64| a.swap(0, Ordering::Relaxed) as f64 / frames;
    let (dropped, us, batches, behind) = (take(&c.dropped), take(&c.dropping_us), take(&c.batches), take(&c.behind));
    let (now, most) = c.backlog();
    format!(
        "what landed submissions let go (VICTORY_BURY_ASIDE={}): {dropped:.0} objects dropped by the thread of its own in {batches:.1} \n         batches, {:.2} ms, {now} waiting for it now and at most {most} (it is behind past {}: the thread that buries then drops \n         them, {behind:.0} objects)",
        u8::from(aside),
        us / 1000.0,
        grave::MOST,
    )
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline library calls, saves and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses of runs 72, 73 and 82 each came within 5 ms of a
/// pipeline library call that no line of the log tied to them.
/// `VICTORY_TRAIL=0`: nothing is kept and nothing is said.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

fn trail_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRAIL").is_none_or(|v| v != "0"))
}

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]); `what` is only
/// run when the trail is kept.
pub(crate) fn trail(what: impl FnOnce() -> String) {
    if !trail_on() {
        return;
    }
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline library's state and the calls running in it,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions (nothing of ours was running on the card)",
        1 => "preparing a submission (nothing of ours was running on the card)",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote (nothing of ours was running on the card)",
    };
    let mut text = format!(
        "the submitting thread was {phase}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::library_removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed.
pub(crate) fn log_removal_context() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !(trail_on() || dred_any()) || SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("when the host device went: {}", removal_context());
    if dred_any() {
        let data = host().map(|h| h.removal_data(&[])).unwrap_or_default();
        tracing::error!("device-removed data{}", if data.is_empty() { "; none" } else { &data });
    }
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued; how much of
/// that while the thread that holds the submission lock was working (the
/// card idle behind us: preparing and copying back are done with the card
/// standing); and how long that thread stood waiting for the card.
///
/// Every send of lists to the queue is followed by a signal on a fence of
/// the clock's own ([`Host::card_sent`]). A thread of the clock waits for
/// the newest signal and notes the moment the card reached it with nothing
/// newer sent; the next send ends that idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    gaps::change(gaps::Change::Work(on));
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// What [`CARD_CLOCK_US`] is measured with.
struct CardClock {
    fence: ID3D12Fence,
    /// Signals sent so far; and, while the card has reached the last of
    /// them, since when and what [`worked`] said then.
    state: Mutex<(u64, Option<(std::time::Instant, u64)>)>,
    sent: std::sync::Condvar,
}

// SAFETY: a fence (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread: waits for the newest signal sent and notes when the
/// card got there with nothing newer behind it.
fn card_clock_watch(clock: &'static CardClock) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut seen = 0;
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.0 == seen {
                state = clock.sent.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.0
        };
        // SAFETY: the clock's fence and this thread's event.
        seen = target;
        if unsafe {
            clock.fence.SetEventOnCompletion(target, event).is_err()
                || WaitForSingleObject(event, INFINITE) != WAIT_OBJECT_0
                || !(target..u64::MAX).contains(&clock.fence.GetCompletedValue())
        } {
            continue;
        }
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 == target && state.1.is_none() {
            state.1 = Some((std::time::Instant::now(), worked()));
            gaps::change(gaps::Change::Empty(true));
            crate::timeline::point("queue observed empty", target);
        }
    }
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time.
fn card_clock_line(frames: f64, ms: f64) {
    gaps::report();
    let [idle, behind, stood] = [0, 1, 2].map(|i| CARD_CLOCK_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    tracing::info!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest outside marked submit work; the submitting thread stood waiting for the card {stood:.1} ms",
        if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 }
    );
}

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of run 60,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second allocator and list, made when it
/// first needs one, [`lazy_prelude`]); and, in diagnostics builds, the
/// bytes the process's private memory grew by while lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in run 65, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in run 69: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (diagnostics: around the making of lists).
#[cfg(feature = "diagnostics")]
fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`VICTORY_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            text.push_str(&format!("; device removed: {e}"));
            log_removal_context();
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; a diagnostics build with VICTORY_D3D12_DEBUG=1 names the command",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    // Tests have no log: the reason goes to their output.
    #[cfg(test)]
    eprintln!("host GPU failure: {text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

static HOST: OnceLock<Option<Host>> = OnceLock::new();

/// The host GPU if it is made already.
pub(crate) fn made_host() -> Option<&'static Host> {
    HOST.get()?.as_ref()
}

/// Capture the budgets at the failing reset; an earlier periodic sample may
/// describe a different frame. The original error survives unavailable counters.
fn reset_error(part: &str, error: &windows::core::Error) -> String {
    let mut text = format!("a host command {part} did not reset ({error})");
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        out_of_memory_figures(&mut text);
    }
    text
}

/// The memory figures that go with a refusal for want of memory: the PC's free
/// RAM and commit, and the system's use and budget of both memory groups of
/// the card. Appended to `text`; whatever the system does not say is left out.
fn out_of_memory_figures(text: &mut String) {
    use std::fmt::Write;

    if let Some(m) = crate::residency::memory_status() {
        let _ = write!(
            text, "; available RAM {} MiB, available commit {} MiB",
            m.ullAvailPhys >> 20, m.ullAvailPageFile >> 20
        );
    }
    if let Some([local, shared]) = made_host().and_then(Host::video_memory_groups) {
        let _ = write!(
            text, "; DXGI usage/budget: local {}/{} MiB, non-local {}/{} MiB",
            local[1] >> 20, local[0] >> 20, shared[1] >> 20, shared[0] >> 20
        );
    }
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
/// The most of the card's memory taken as this process's budget, in bytes, whatever the system
/// gives (`VICTORY_VRAM_BUDGET_MB=<n>`, 2048 at least; not given: the system's budget). The
/// texture queue's line, the card copies of title buffers and what is kept for render targets
/// are all sized from the budget, so a smaller one leaves the rest of the card to other
/// programs, and keeps a card with little memory from being filled to the point where the
/// system moves its memory into the PC's.
fn vram_budget_cap() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let mb = std::env::var("VICTORY_VRAM_BUDGET_MB").ok()?.trim().parse::<u64>().ok()?;
        let mb = mb.max(2048);
        tracing::info!(mb, "the card's memory: no more than this is taken as the budget (VICTORY_VRAM_BUDGET_MB)");
        Some(mb << 20)
    })
}

/// The host if it has been made (never makes it).
pub(crate) fn host_made() -> Option<&'static Host> {
    HOST.get().and_then(|h| h.as_ref())
}

/// With the image (`VICTORY_IMAGE`): makes the twins of an imaged copy where a
/// shader write that comes back is declared for it, on the recording thread
/// that declares it, so the two buffers are not made by the submitting thread
/// under the submission lock (the first run measured about 13 buffers a frame
/// made there). The twins are filled from LIVE later, by the prelude of the
/// first take that sees them. Does nothing for a copy that is not imaged, with
/// the switch unset, or before the host exists.
pub(crate) fn image_twins_ahead(shadow: &crate::shadow::Shadow) {
    if !image::on() || !shadow.imaged() {
        return;
    }
    if let Some(host) = host_made() {
        image::twins_ahead(host, shadow);
    }
}

pub(crate) fn host() -> Option<&'static Host> {
    HOST.get_or_init(|| match create() {
        Ok(host) => Some(host),
        Err(e) => {
            tracing::warn!(error = %format_args!("{e:#}"), "no host D3D12 device; command lists will not run");
            None
        }
    })
    .as_ref()
}

/// What `make` makes, made on a thread of ours (`name`) at the first ask
/// and `None` until then, so the thread asking (a list thread, the
/// submission) never waits in the driver for it: a list thread that made
/// pipelines inline waited in the driver cache behind the pipeline threads,
/// and the title's watchdog killed the run. `VICTORY_MADE_ASIDE=1`; off by
/// default: made by the thread that asks, as before.
pub(crate) fn made_aside<T: Send + Sync>(
    cell: &'static OnceLock<Option<T>>,
    asked: &'static std::sync::Once,
    name: &'static str,
    make: fn() -> Option<T>,
) -> Option<&'static T> {
    static ON: OnceLock<bool> = OnceLock::new();
    // Tests check what is made, at once.
    if cfg!(test) || !*ON.get_or_init(|| std::env::var_os("VICTORY_MADE_ASIDE").is_some_and(|v| v == "1")) {
        return cell.get_or_init(make).as_ref();
    }
    asked.call_once(|| {
        let spawned = std::thread::Builder::new().name(name.into()).spawn(move || {
            let began = std::time::Instant::now();
            cell.get_or_init(make);
            tracing::info!(ms = began.elapsed().as_millis() as u64, name, "made aside");
        });
        if spawned.is_err() {
            let _ = cell.set(None);
        }
    });
    cell.get()?.as_ref()
}

fn create() -> anyhow::Result<Host> {
    crate::vulkan_bridge::init();
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics.
        let debug = cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DEBUG");
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
            // GPU-based validation (`VICTORY_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if crate::switch::on("VICTORY_D3D12_GBV")
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        if dred_any() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                if dred_on() || dred_light() {
                    dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                }
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                tracing::info!(
                    breadcrumbs = dred_on() || dred_light(),
                    markers = dred_on(),
                    "crash tracing on (device-removed data)"
                );
            } else {
                tracing::warn!("crash tracing asked for and not there: no device-removed data settings");
            }
        }
        let mut device: Option<ID3D12Device> = None;
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        if cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_WARP") {
            let adapter = warp_adapter().context("selecting the WARP adapter")?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
                .context("D3D12CreateDevice(WARP, FL 12_0, ID3D12Device)")?;
            tracing::info!("host device on the software adapter (WARP)");
        } else {
            // The card the monitor is on, else the one with the most memory (or the one
            // VICTORY_ADAPTER names), not Windows' first adapter, which is
            // often an integrated GPU.
            if let Some((adapter, name, own)) = victory_shader::emit::host::hardware_adapter()
                && D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
                    .inspect_err(|e| tracing::warn!(adapter = %name, error = %e, "D3D12CreateDevice(selected adapter, FL 12_0, ID3D12Device) failed"))
                    .is_ok()
            {
                tracing::info!(adapter = %name, own_memory_mb = own >> 20, "host device on the card the monitor is on, else the one with the most memory of its own (VICTORY_ADAPTER names another)");
            }
            if device.is_none() {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)
                    .context("D3D12CreateDevice(default adapter, FL 12_0, ID3D12Device)")?;
            }
            // Whether a GPU hang ends the run or freezes the PC (#1054).
            crate::tdr::log();
        }
        let device = device
            .ok_or_else(windows::core::Error::empty)
            .context("D3D12CreateDevice returned an empty device")?;
        require_direct_heaps(&device);
        // Before anything is made with it (`VICTORY_RECORD`).
        #[cfg(feature = "diagnostics")]
        crate::replay::record::from_env(&device);
        // Before anything else has a static sampler (`pipeline::samplers`): the
        // first thing made with the device, in the run as in the tools. Made
        // after Streamline had the device (DLSS loaded, in the run only), the
        // run drew a white-painted material black with the pipelines `victory
        // warm` had compiled (launcher run rel4, 2026-11-27).
        crate::pipeline::samplers::prime(&device);
        // `VICTORY_D3D12_BACKGROUND=0`: the runtime's background work (the
        // driver compiling shaders again on the "D3D Background Thread"s,
        // for minutes after pipelines were made or loaded) is switched off.
        // An experiment: while those threads ran, the same shot took
        // 1,000-1,200 ms a frame, and 830-950 ms from the moment they
        // stopped (run 54, 08:32:01 to 08:32:06). Left as it is by default:
        // whether the card is slower with the shaders it then keeps is not
        // known.
        if std::env::var_os("VICTORY_D3D12_BACKGROUND").is_some_and(|v| v == "0")
            && let Ok(device6) = device.cast::<ID3D12Device6>()
        {
            let set = device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                None,
                None,
            );
            tracing::info!(ok = set.is_ok(), "the host's background shader work is switched off (VICTORY_D3D12_BACKGROUND=0)");
        }
        // `VICTORY_DRIVER_CACHE=0`: the driver's own shader cache (and the
        // runtime's, for a driver without one) is not used by this run, so a
        // run with an empty `VICTORY_LIBRARY_DIR` makes its pipelines really
        // cold. Needs Windows developer mode. Switched off for this process
        // only, never cleared.
        if std::env::var_os("VICTORY_DRIVER_CACHE").is_some_and(|v| v == "0") {
            let off = device.cast::<ID3D12Device9>().and_then(|device9| {
                device9.ShaderCacheControl(
                    D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_DRIVER_MANAGED | D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CACHE_FOR_DRIVER,
                    D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE,
                )
            });
            match off {
                Ok(()) => tracing::info!("the driver's shader cache is off for this run (VICTORY_DRIVER_CACHE=0)"),
                Err(e) => tracing::warn!(error = %e, "the driver's shader cache could not be switched off"),
            }
        }
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
            .is_ok()
        {
            tracing::info!(min = o1.WaveLaneCountMin, max = o1.WaveLaneCountMax, "host wave lanes");
            victory_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
            // (RDNA has waves of 32 and 64, the vendor's older cards of 64 alone.)
            // `VICTORY_HOST_RDNA=1` takes any card for one, to time `VICTORY_RDNA_FLOAT`'s
            // host-neutral bits (2, the legacy products) elsewhere.
            let amd = crate::indirect::amd(&device);
            let forced = std::env::var_os("VICTORY_HOST_RDNA").is_some_and(|v| v == "1");
            victory_shader::emit::set_host_rdna(forced || amd && o1.WaveLaneCountMin == 32 && o1.WaveLaneCountMax == 64);
        }
        // Whether the card's ray tracing cores can be reached from the
        // translated programs (tier 1.1), noted from the device being made;
        // with `VICTORY_RT_HW` the structures' memory is begun on a worker
        // here, before the world loads. Given the device, never `host()`:
        // this runs inside the host's own making.
        // Under Vulkan bypass (`VICTORY_VK_BYPASS_D3D12=1`), D3D12 allocates
        // 0 bytes of RT pools/rings and Vulkan owns hardware RT initialization.
        if crate::vulkan_bridge::bypass_d3d12() {
            crate::rt::note_vulkan_device();
        } else {
            crate::rt::note_device(&device);
        }
        // Every translated shader is SM 6.6: below it each pipeline is refused (E_INVALIDARG),
        // and the title falls over within seconds (Windows 10's own D3D12, 2026-11-27).
        match crate::streamline::device_shader_model(&device) {
            Some(sm) if sm >= crate::streamline::SHADER_MODEL_NEEDED => {
                let runtime = crate::streamline::d3d12_core_path().map(|p| p.display().to_string());
                tracing::info!(model = %format!("{}.{}", sm.0, sm.1), ?runtime, "host shader model");
            }
            sm => tracing::error!(
                model = %sm.map_or("unknown".to_owned(), |sm| format!("{}.{}", sm.0, sm.1)),
                "host shader model below 6.6: no translated shader can run here. On Windows 10, \
                 `victory play` fetches Microsoft's newer Direct3D 12 runtime (D3D12\\D3D12Core.dll \
                 beside victory.exe); otherwise update the graphics driver"
            ),
        }
        // The rest of the PC a run had, beside the card's name and memory
        // above: a player's log then says how many CPUs the workers shared and
        // how much memory there was without asking (0: Windows did not say).
        let logical_cpus = std::thread::available_parallelism().map_or(0, |n| n.get());
        let (ram_total, ram_free) = crate::residency::physical_memory().unwrap_or((0, 0));
        tracing::info!(logical_cpus, ram_total_mb = ram_total >> 20, ram_free_mb = ram_free >> 20, "this PC");
        crate::pipeline::refused::read_caps(&device);
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        // Streamline is given the device (DLSS, `VICTORY_DLSS`); for frame
        // generation (`VICTORY_FRAMEGEN`) the direct queue is made through
        // its device proxy.
        let queue: ID3D12CommandQueue = match crate::streamline::device_made(&device) {
            Some(queue) => queue,
            None => device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .context("CreateCommandQueue(DIRECT)")?,
        };
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .context("CreateFence")?;
        let event = CreateEventW(None, false, false, None).context("CreateEventW")?;
        let rtvs: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })
            .context("CreateDescriptorHeap(RTV)")?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })
            .context("CreateDescriptorHeap(DSV)")?;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        // NVIDIA's graphics stages read user data at rows the driver cannot know
        // (`victory_shader::emit::USER_ZERO`, upstream #433 / #2811).
        let is_nvidia = adapter
            .as_ref()
            .and_then(|a| a.GetDesc1().ok())
            .is_some_and(|d| d.VendorId == 0x10DE);
        victory_shader::emit::set_host_nvidia(is_nvidia);
        tracing::info!(nvidia = is_nvidia, "host GPU vendor for shader translation");
        let rtv_start = rtvs.GetCPUDescriptorHandleForHeapStart().ptr;
        let dsv_start = dsvs.GetCPUDescriptorHandleForHeapStart().ptr;
        tracing::info!("host D3D12 device ready");
        crate::upload::reserve_early();
        // The image's start thread (off unless VICTORY_IMAGE or VICTORY_IMAGE_PROBE is set).
        image::start();
        Ok(Host {
            device,
            queue,
            fence,
            submitted: Mutex::new(0),
            event,
            rtvs,
            rtv_start,
            rtv_size,
            dsvs,
            dsv_start,
            dsv_size,
            next_dsv: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(Presentation::default()),
            adapter,
            fallback_view: OnceLock::new(),
            fallback_sampler: OnceLock::new(),
            relay_copying: OnceLock::new(),
        })
    }
}

impl Host {
    /// The driver's version, as the system counts it (0: not known).
    pub(crate) fn driver(&self) -> i64 {
        let adapter = self.adapter.as_ref();
        // SAFETY: a plain query.
        adapter.map_or(0, |a| unsafe { a.CheckInterfaceSupport(&IDXGIDevice::IID) }.unwrap_or(0))
    }
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
pub(crate) fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn mapped_barrier_coalesces_concurrent_waiters() {
        use std::sync::{
            Arc, Barrier,
            atomic::{AtomicUsize, Ordering},
        };

        let gate = Arc::new(super::MappedBarrier::new(()));
        let in_first = Arc::new(Barrier::new(2));
        let release_first = Arc::new(Barrier::new(2));
        let flushes = Arc::new(AtomicUsize::new(0));
        let coalesced = Arc::new(AtomicUsize::new(0));

        let g0 = gate.clone();
        let inf = in_first.clone();
        let rel = release_first.clone();
        let fl0 = flushes.clone();
        let t0 = std::thread::spawn(move || {
            let ran = g0
                .wait(|_| -> Result<(), ()> {
                    fl0.fetch_add(1, Ordering::SeqCst);
                    inf.wait();
                    rel.wait();
                    Ok(())
                })
                .unwrap();
            assert!(ran);
        });

        in_first.wait();
        let mut waiters = Vec::new();
        for _ in 0..5 {
            let g = gate.clone();
            let fl = flushes.clone();
            let co = coalesced.clone();
            waiters.push(std::thread::spawn(move || {
                let ran = g
                    .wait(|_| -> Result<(), ()> {
                        fl.fetch_add(1, Ordering::SeqCst);
                        Ok(())
                    })
                    .unwrap();
                if !ran {
                    co.fetch_add(1, Ordering::SeqCst);
                }
            }));
        }
        while gate.needed.load(Ordering::Acquire) < 6 {
            std::thread::yield_now();
        }
        release_first.wait();
        t0.join().unwrap();
        for w in waiters {
            w.join().unwrap();
        }
        assert_eq!(flushes.load(Ordering::SeqCst), 2);
        assert_eq!(coalesced.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn mapped_barrier_flushes_late_arrival_and_retries_after_error() {
        let gate = super::MappedBarrier::new(0usize);
        let err = gate.wait(|n| {
            *n += 1;
            Err("transient")
        });
        assert_eq!(err, Err("transient"));
        assert_eq!(gate.done.load(std::sync::atomic::Ordering::Acquire), 0);

        let ran1 = gate
            .wait(|n| -> Result<(), ()> {
                *n += 1;
                Ok(())
            })
            .unwrap();
        assert!(ran1);
        let ran2 = gate
            .wait(|n| -> Result<(), ()> {
                *n += 1;
                Ok(())
            })
            .unwrap();
        assert!(ran2);
        assert_eq!(*gate.state.lock().unwrap(), 3);
    }

    /// A failed call waits a second; a success clears the wait.
    #[test]
    fn swap_chain_failures_retry_once_per_second_and_success_clears_the_wait() {
        use super::{Duration, Instant, SwapChainRetry};

        let start = Instant::now();
        let mut retry = SwapChainRetry::default();
        let mut attempts = 0;
        // Two seconds at 60 Hz, with a failure on every eligible attempt.
        for frame in 0..120 {
            retry.attempt(start + Duration::from_millis(frame * 1000 / 60), || {
                attempts += 1;
                Err::<(), _>("desktop unavailable")
            });
        }
        assert_eq!(attempts, 2);
        let recovered = start + Duration::from_secs(2);
        assert_eq!(retry.attempt(recovered, || Ok::<_, ()>(42)), Some(Ok(42)));
        assert_eq!(retry.attempt(recovered, || Ok::<_, ()>(43)), Some(Ok(43)));
    }

    /// A list of ours is found by its name, with the debug layer's note or not.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn a_list_is_found_by_the_number_in_its_name() {
        assert_eq!(super::list_number("victory host list 7"), Some(7));
        assert_eq!(super::list_number("victory host list 158 (debug layer indirect)"), Some(158));
        assert_eq!(super::list_number("victory host list 7x"), None);
        assert_eq!(super::list_number("victory host list 7 x"), None);
        assert_eq!(super::list_number("another list 7"), None);
        assert_eq!(super::list_number(""), None);
    }

    /// What is there of a range some of whose pages are not: those bytes,
    /// counted, and zeros for the rest, whatever the buffer held.
    #[test]
    fn what_is_there_is_read_and_the_rest_is_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const SIZE: usize = 0x8_0000;
        // SAFETY: a reservation of ours; only committed pages are written.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!at.is_null());
            // 0-0x1_1000 and 0x3_0000-0x4_0000 are there.
            for (from, len) in [(0, 0x1_1000), (0x3_0000, 0x1_0000)] {
                assert!(!VirtualAlloc(at.add(from).cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null());
                at.add(from).write_bytes(0x5a, len);
            }
            // From an address inside a page, as textures are packed.
            let mut out = vec![0x77u8; SIZE - 0x300];
            assert_eq!(super::read_there(at.add(0x300), &mut out), 0x1_1000 - 0x300 + 0x1_0000);
            for (i, &b) in out.iter().enumerate() {
                let from = i + 0x300;
                let there = from < 0x1_1000 || (0x3_0000..0x4_0000).contains(&from);
                assert_eq!(b, if there { 0x5a } else { 0 }, "byte {from:#x}");
            }
            // All there: one read.
            let mut out = vec![0x77u8; 0x1_0000];
            assert_eq!(super::read_there(at.add(0x1000), &mut out), 0x1_0000);
            assert!(out.iter().all(|&b| b == 0x5a));
            // Nothing there.
            let mut out = vec![0x77u8; 0x1_0000];
            assert_eq!(super::read_there(at.add(0x5_0000), &mut out), 0);
            assert!(out.iter().all(|&b| b == 0));
            assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`) are
    /// placeholders to the host: their bytes are read from their pages,
    /// beside memory read as before and memory that is not there (zeros),
    /// and they count as committed.
    #[test]
    fn views_in_the_books_alone_are_read_from_their_pages() {
        use crate::watch::test_books::{IN_BOOKS, books};
        use windows_sys::Win32::System::Memory::*;
        const K: usize = 64 << 10;
        books();
        let (pages, more) = (vec![0x22u8; K], vec![0x33u8; K]);
        // SAFETY: a reservation of ours, of which the first block is
        // committed and written; the second and the fourth are views in the
        // books, the third is not there.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), 4 * K, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!at.is_null());
            assert!(!VirtualAlloc(at.cast(), K, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.write_bytes(0x11, K);
            let views = [(at as usize + K, K, pages.as_ptr() as usize), (at as usize + 3 * K, K, more.as_ptr() as usize)];
            IN_BOOKS.lock().unwrap().extend(views);
            let expected = |from: usize| match from / K {
                0 => 0x11,
                1 => 0x22,
                3 => 0x33,
                _ => 0,
            };
            // All there, from inside a page into the view in the books.
            let mut out = vec![0xeeu8; 2 * K - 0x300];
            assert!(super::read_into(at.add(0x300), &mut out));
            assert!(out.iter().enumerate().all(|(i, &b)| b == expected(i + 0x300)));
            // Over the block that is not there: no whole read; the copy has
            // zeros there and the bytes around it, the views' from the pages.
            let mut out = vec![0xeeu8; 4 * K];
            assert!(!super::read_into(at, &mut out));
            let mut out = vec![0xeeu8; 4 * K - 54];
            super::copy_mapped(out.as_mut_ptr(), at.add(27), 4 * K - 54, false);
            for (i, &b) in out.iter().enumerate() {
                assert_eq!(b, expected(i + 27), "byte {:#x}", i + 27);
            }
            let mut out = vec![0xeeu8; 4 * K];
            assert_eq!(super::read_there(at, &mut out), 3 * K);
            assert!(out.iter().enumerate().all(|(i, &b)| b == expected(i)));
            // Committed, as far as the title goes; the hole is not.
            assert!(crate::texture::committed(at, 2 * K));
            assert!(crate::texture::committed(at.add(K + 5), K - 5));
            assert!(!crate::texture::committed(at, 3 * K));
            assert!(crate::texture::committed(at.add(3 * K), K));
            IN_BOOKS.lock().unwrap().retain(|view| !views.contains(view));
            assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// Zeros for a title destination that went meanwhile are no fault.
    #[test]
    fn zeros_where_nothing_is_are_lost() {
        use windows_sys::Win32::System::Memory::*;
        // SAFETY: a reservation of ours, its first page committed.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.write_bytes(7, 4096);
            super::zero(at, 4096);
            assert!(std::slice::from_raw_parts(at, 4096).iter().all(|&b| b == 0));
            super::zero(at.add(4096), 4096);
            VirtualFree(at.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn sparse_copies_preserve_islands_and_observe_remaps() {
        use windows_sys::Win32::System::Memory::*;
        const N: usize = 5 << 16;
        // SAFETY: we reserve a private region, commit selected pages inside it,
        // and only directly access the pages while they are writable.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            let mut expected = vec![0; N];
            for (offset, value) in [(0, 9), (2 << 16, 37), (N - 4096, 85)] {
                let at = base.add(offset);
                assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                at.write_bytes(value, 4096);
                expected[offset..offset + 4096].fill(value);
            }
            for remap in [false, true] {
                if remap {
                    let mut old = 0;
                    assert_ne!(VirtualProtect(base.cast(), 4096, PAGE_NOACCESS, &mut old), 0);
                    expected[..4096].fill(0);
                    let at = base.add(1 << 16);
                    assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                    at.write_bytes(0xc7, 4096);
                    expected[1 << 16..(1 << 16) + 4096].fill(0xc7);
                }
                let mut out = vec![0xee; N];
                super::copy_mapped(out.as_mut_ptr().add(27), base.add(27), N - 54, false);
                assert_eq!(out[27..N - 27], expected[27..N - 27]);
                assert!(out[..27].iter().chain(&out[N - 27..]).all(|&v| v == 0xee));
            }
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    use super::*;

    #[test]
    fn reset_error_preserves_the_operation_and_hresult() {
        use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
        use windows::core::Error;
        let oom = reset_error("allocator", &Error::from_hresult(E_OUTOFMEMORY));
        assert!(oom.starts_with("a host command allocator did not reset"));
        assert!(oom.contains("0x8007000E"));
        let invalid = Error::from_hresult(E_INVALIDARG);
        assert_eq!(reset_error("list", &invalid), format!("a host command list did not reset ({invalid})"));
    }

    #[test]
    #[ignore = "requires a D3D12 adapter with DXGI memory budgets"]
    fn reset_error_reports_live_memory_budgets() {
        let device = host().expect("D3D12 adapter");
        // SAFETY: the adapter belongs to the live device.
        let desc = unsafe { device.adapter.as_ref().expect("DXGI adapter").GetDesc1() }.unwrap();
        let n = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        eprintln!("D3D12 adapter: {}", String::from_utf16_lossy(&desc.Description[..n]));
        let error = windows::core::Error::from_hresult(windows::Win32::Foundation::E_OUTOFMEMORY);
        let report = reset_error("list", &error);
        eprintln!("{report}");
        for field in ["available RAM ", "available commit ", "DXGI usage/budget: local ", "non-local "] {
            assert!(report.contains(field), "{report}");
        }
    }

    #[test]
    fn warp_adapter_accepts_only_software() {
        // This probes DXGI without creating a D3D12 device or running a title.
        // SAFETY: plain DXGI adapter queries.
        let raw = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return;
            };
            factory.EnumWarpAdapter::<IDXGIAdapter>()
        };
        let Ok(raw) = raw else { return };
        // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
        // IDXGIAdapter1; `raw` owns that interface.
        let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
        eprintln!(
            "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
            desc.VendorId, desc.Flags
        );
        assert_eq!(
            warp_adapter().is_ok(),
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        );
    }

    /// Write-combined callers never get write-back chunks, while write-back
    /// callers prefer write-back chunks and reuse write-combined fallback ones.
    #[test]
    fn spare_pool_separates_streaming_and_reuses_wb_fallbacks() {
        let mut spare: Spare<(u32, bool)> = Spare::new();
        assert!(spare.give((1, false), 4096, 65536, false).is_empty());
        assert!(spare.give((2, true), 4096, 65536, false).is_empty());
        // Write-combined request skips the newer write-back entry.
        assert_eq!(take_spare_wb(&mut spare, 4096, false, |x| x.1), Some((1, false)));
        // Write-combined request never receives the remaining write-back entry.
        assert_eq!(take_spare_wb(&mut spare, 4096, false, |x| x.1), None);
        // Write-back request prefers write-back when both exist.
        assert!(spare.give((3, false), 4096, 65536, false).is_empty());
        assert_eq!(take_spare_wb(&mut spare, 4096, true, |x| x.1), Some((2, true)));
        // After a fallback, write-back still reuses the kept write-combined chunk.
        assert_eq!(take_spare_wb(&mut spare, 4096, true, |x| x.1), Some((3, false)));
    }
}

/// Scratch buffers of batched clamps that lists which have run gave back
/// ([`HostList::reset`]), in the common state, for the next list to batch.
static BATCH_SPARES: Mutex<Vec<ID3D12Resource>> = Mutex::new(Vec::new());
/// How many of them are kept (64 KiB each; the system counts 256 KiB).
const BATCH_SPARES_KEPT: usize = 512;

/// The batches of clamped records in one scratch buffer
/// ([`HostList::batch_place`]).
const BATCHES: u32 = 8;

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    /// Its command allocator and when it was made ([`now_ms`]): with
    /// [`allocator_trim`] a reset now and then takes a new one, and the old
    /// one, which keeps the most memory its list ever recorded into it, goes.
    allocator: Mutex<(ID3D12CommandAllocator, u64)>,
    pub(crate) list: ID3D12GraphicsCommandList,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// Shared memory for root constant buffers (`fill_scratch`) that the card
    /// may fill too ([`card_steps`]), reused after a reset.
    shared_scratch: Mutex<Scratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// What the list does with depth textures that have a colour twin, by
    /// twin ([`TwinUse`]).
    twins: Mutex<std::collections::HashMap<usize, TwinUse>>,
    /// Physical-page ownership tracker for aliased transient RTs (`crate::alias_rt`),
    /// so aliasing barriers are emitted only on cross-resource write handoffs.
    alias_tracker: Mutex<crate::alias_rt::ListAliasTracker>,
    /// Aliased textures whose first write took over pages, and the state
    /// that write moves them to: [`HostList::transition`] queues them, and
    /// the caller records them after its own barrier
    /// ([`HostList::record_discards`]), so no earlier barrier of the same
    /// batch lands after the discard.
    pending_discards: Mutex<Vec<(std::sync::Arc<crate::resource::HostTexture>, u32)>>,
    /// Set once `deferred.prelude_uploads` is non-empty so `prelude_uploads`
    /// skips locking `deferred` on lists with none.
    has_prelude_uploads: std::sync::atomic::AtomicBool,
    /// Set once `twins` is non-empty so `twins_written` skips locking on
    /// lists with no depth twins.
    has_twins: std::sync::atomic::AtomicBool,
    /// The list that runs those transitions just before this one: taken
    /// from [`PRELUDES`] when a submission of the list first needs one, given
    /// back when the list is reset (every submission of it has run).
    /// With it, when its allocator was made ([`allocator_trim`]).
    prelude: Mutex<Option<(Prelude, u64)>>,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>,
    /// What its indirect executions ran, for the report of a removed device.
    #[cfg(feature = "diagnostics")]
    indirects: indirects::Shared,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps:
    /// a buffer of its own, or with [`budget_pack`] a slot of a shared one.
    budget: OnceLock<Option<Budget>>,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, its notes copied to `budget` when the list closes.
    card_budget: OnceLock<Option<ID3D12Resource>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// Scratch buffers of the batched clamps (`crate::indirect::batch`), and
    /// how many batches of this recording have a place in them.
    batch_args: Mutex<(Vec<ID3D12Resource>, u32)>,
    /// Refreshes of host copies that a thread of ours is still finding, and
    /// where among the list's steps they belong ([`aside`]).
    coming: Mutex<Option<(usize, std::sync::Arc<aside::Coming>)>>,
    /// Another number each time something changes that what a draw reads
    /// depends on ([`HostList::changed_something`]); no two lists have the
    /// same.
    epoch: std::sync::atomic::AtomicU64,
    /// The title calls that may record into the list ([`HostList::title_call`]).
    title_calls: std::sync::atomic::AtomicU64,
    /// The run of indirect executions the list's last one belongs to
    /// ([`crate::indirect::merge`]), and its execution if it is held back.
    indirect_run: Mutex<Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>>,
    /// Whether an execution is held back.
    holding: std::sync::atomic::AtomicBool,
    /// Whether this recording has any `Step::Placed` copy (`place::HostList::place_constant`).
    has_placed: std::sync::atomic::AtomicBool,
    /// The upscaling (`crate::streamline`) recorded in the list, noted for
    /// the present after its submission; 0 for none.
    upscale: std::sync::atomic::AtomicU64,
    /// The copy of the colour without the interface (`crate::streamline`)
    /// recorded in the list, noted likewise; 0 for none.
    hudless: std::sync::atomic::AtomicU64,
    /// Left open and empty, as made or reset, for the title's next reset
    /// ([`HostList::leave_open`]): that reset finds nothing to undo. The
    /// list's title calls and epoch then, each plus one (0: not left open).
    left_open: [std::sync::atomic::AtomicU64; 2],
    /// A mesh pipeline is bound on the list ([`HostList::leave_mesh`]).
    mesh_bound: std::sync::atomic::AtomicBool,
    /// The times the rest pipeline was bound in place of a mesh pipeline
    /// ([`crate::mesh_rest`]): a draw state that saw another number binds
    /// its pipeline and root signature again.
    rests: std::sync::atomic::AtomicU64,
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The pair of timestamps its run is timed with since its last reset
    /// (`crate::cardmeter`), or none.
    meter: AtomicU32,
    /// With `crate::cardmeter::pipelines`: the pair of the pipeline bound
    /// last, open until the next one is bound or the list closes.
    pipeline_meter: AtomicU32,
    /// With `VICTORY_PROGRAM_STATS`: the run of draws into one set of
    /// targets that is open in this list ([`program_stamps`]), until the
    /// targets change, a dispatch comes or the list closes.
    program_run: Mutex<Option<program_stamps::Run>>,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: std::sync::Arc<Mutex<Vec<Note>>>,
    /// With `VICTORY_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
}

/// A list's prelude: an allocator and a closed list.
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// Preludes no list holds. Each host list kept its own from its first
/// submission that needed one until the list went: 1,140 alive in a
/// 25-minute run (leak3), beside 1,526 lists, each pair of an allocator and
/// a list costing the driver about 2.9 MB of the PC's memory at creation. A
/// prelude is used only while its list's submission runs, so a list takes
/// one then and gives it back at its reset; the lists in the air hold
/// theirs. `VICTORY_PRELUDE_POOL=0`: each list keeps its own, as before.
/// (Each with when its allocator was made, for [`allocator_trim`].)
static PRELUDES: Mutex<Vec<(Prelude, u64)>> = Mutex::new(Vec::new());

impl Drop for HostList {
    fn drop(&mut self) {
        if self.prelude.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
            PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
        }
        let mut uavs = Vec::new();
        if let Some(card) = self.card_budget.take().flatten() {
            uavs.push((card, uav_pool::CARD_BUDGET_BYTES));
        }
        if let Some(ind) = self.indirect_args.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            uavs.push(ind);
        }
        let batches = std::mem::take(&mut self.batch_args.get_mut().unwrap_or_else(|e| e.into_inner()).0);
        uavs.extend(batches.into_iter().map(|b| (b, uav_pool::BATCH_ARGS_BYTES)));
        uav_pool::retire_uavs(uavs);
    }
}

/// The most preludes [`PRELUDES`] keeps.
const PRELUDES_KEPT: usize = 256;

fn prelude_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRELUDE_POOL").is_none_or(|v| v != "0"))
}

/// Preludes alive (held by a list or kept), for the memory line.
pub(crate) static PRELUDES_ALIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the new host list each of the title's lists gets when it is
/// submitted is left open for the title's next reset ([`HostList::leave_open`];
/// `VICTORY_FRESH_OPEN=0`: closed at once and reset again, as before). What
/// runs on the card is the same: those lists are empty either way.
fn fresh_open() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FRESH_OPEN").is_none_or(|v| v != "0"))
}

/// Since the last frame line: host lists left open ([`fresh_open`]), the
/// title's resets that found one so and did nothing to it, and those closed
/// after all (submitted again without a reset, or recorded into before it).
static FRESH_OPEN: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`FRESH_OPEN`], for the frame-rate line.
fn fresh_open_line(frames: f64) {
    let [open, kept, closed] = [0, 1, 2].map(|i| FRESH_OPEN[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if open + kept + closed > 0.0 {
        tracing::info!(
            "new host lists for the title's lists left open per frame (VICTORY_FRESH_OPEN=0: closed at once): {open:.1}, \
             {kept:.1} resets of the title found them so and had nothing to undo, {closed:.2} closed after all"
        );
    }
}

/// Whether a host list's prelude is made when the list first needs one. A
/// prelude runs the texture transitions and twin copies a list needs before
/// it; lists that name no texture never have one, and every host list was
/// made with one all the same: twice the host objects per list, for the
/// title's 630 lists and for every list made anew.
/// `VICTORY_LAZY_PRELUDE=0`: made with the list, as before.
fn lazy_prelude() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_PRELUDE").is_none_or(|v| v != "0"))
}

// Allocator trim: memory stack by skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0),
// patches 13 and 17.

/// Whether host command allocators are taken anew now and then
/// (`VICTORY_ALLOCATOR_TRIM=1`; off when unset, set by `victory play` and
/// the launchers), and after how many
/// seconds. A D3D12 command allocator never gives back the memory of the
/// most its list ever recorded into it: a list that once took a loading
/// frame's commands keeps that for the run, and upstream 1,600 of them
/// (host lists and their preludes) held about 2.3 GB of private memory
/// beside the card's own. With the switch a list's reset (and a prelude's,
/// before it records again: the only moments its allocator holds nothing
/// that runs) takes a new allocator when the one it has is
/// `VICTORY_ALLOCATOR_TRIM_S` seconds old (30, 5 to 3600), and the old one
/// goes behind the submissions still running ([`retire`]). Idle pooled
/// lists not taken for that long go too (`crate::list`), and every ten
/// seconds the spare scratch chunks nobody took all that while
/// ([`Spare::trim`]). A title list executed again without a reset keeps
/// its allocator: only resets swap.
pub(crate) fn allocator_trim() -> Option<u64> {
    static S: OnceLock<Option<u64>> = OnceLock::new();
    *S.get_or_init(|| {
        std::env::var_os("VICTORY_ALLOCATOR_TRIM").is_some_and(|v| v == "1").then(|| {
            std::env::var("VICTORY_ALLOCATOR_TRIM_S")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(30u64)
                .clamp(5, 3600)
        })
    })
}

/// Since the start: host list allocators and prelude allocators taken anew
/// ([`allocator_trim`]).
pub(crate) static ALLOCATOR_TRIMS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// With [`allocator_trim`]: `allocator`, made at `made`, is replaced by a
/// new one if it is old enough, and the old one is retired. Whether it was
/// (the new one needs no reset). To be called only where the allocator's
/// last commands have run. Without the switch: nothing, false.
fn allocator_refresh(allocator: &mut ID3D12CommandAllocator, made: &mut u64, count: &std::sync::atomic::AtomicU64) -> bool {
    let Some(secs) = allocator_trim() else {
        return false;
    };
    let now = now_ms();
    if now.saturating_sub(*made) < secs * 1000 {
        return false;
    }
    let Some(host) = host() else {
        return false;
    };
    // SAFETY: plain object creation.
    let fresh: windows::core::Result<ID3D12CommandAllocator> =
        unsafe { host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) };
    match fresh {
        Ok(fresh) => {
            retire(std::mem::replace(allocator, fresh));
            *made = now;
            count.fetch_add(1, Ordering::Relaxed);
            true
        }
        Err(_) => {
            // No new one now: the old one serves on, and is asked again later.
            *made = now;
            false
        }
    }
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States = std::collections::HashMap<
    usize,
    (u32, u32, std::sync::Arc<crate::resource::HostTexture>),
>;

/// What a list does with a depth texture that has a colour twin
/// ([`crate::resource::Twin`]). Lists are recorded on many threads and run
/// in submission order, so a list cannot know which side an earlier list
/// leaves behind: it notes which sides it uses as it finds them, and its
/// prelude copies one side into the other at submission if that side is
/// behind then. From its first use of a side on, the list knows.
struct TwinUse {
    /// The depth texture (the title resource's host copy) and its twin.
    depth: std::sync::Arc<crate::resource::HostTexture>,
    twin: std::sync::Arc<crate::resource::Twin>,
    /// The sides (depth texture, twin) the list uses as it finds them.
    needs: [bool; 2],
    /// Whether each side lacks what the other was written last, where the
    /// list is now; `None`: as the list found it.
    behind: [Option<bool>; 2],
    /// The draw or dispatch being prepared writes the twin.
    writing: bool,
    /// The depth plane's twin holds what the plane lacks although the list
    /// copied the twins since: the plane's pass waits for the list's close.
    late: bool,
}

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
const PLANE_STEPS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<uint> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
const PLANE_FLOATS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<float> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Per kind of twin and depth format, the root signature and pipeline
/// made when first needed (`None` if the host refused).
struct PlanePass {
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

/// A shader-visible heap owned by this twin. Each draw may still read its
/// descriptor when another list records a pass, so populate each (slice,
/// mip) exactly once. Lists retain the twin through their last execution.
fn plane_views(
    device: &ID3D12Device,
    plane: &ID3D12Resource,
    desc: &D3D12_RESOURCE_DESC,
    step: u32,
) -> windows::core::Result<ID3D12DescriptorHeap> {
    let mips = u32::from(desc.MipLevels);
    let count = u32::from(desc.DepthOrArraySize) * mips;
    // SAFETY: the live plane supplies the mip and array bounds. Each write
    // goes to its own slot before the heap is published.
    unsafe {
        let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: count,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?;
        let mut cpu = heap.GetCPUDescriptorHandleForHeapStart();
        for slot in 0..count {
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: if desc.Format == DXGI_FORMAT_R16_TYPELESS { DXGI_FORMAT_R16_UINT } else { DXGI_FORMAT_R32_FLOAT },
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: slot % mips,
                        MipLevels: 1,
                        FirstArraySlice: slot / mips,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            device.CreateShaderResourceView(plane, Some(&view), cpu);
            cpu.ptr += step as usize;
        }
        Ok(heap)
    }
}

/// Compiles function `entry` of `source` for `target`: the system's
/// compiler, then DXC ([`crate::hlsl::compile_for`]; Wine's builtin compiler
/// refuses many of these helpers), as the indirect-argument clamp is.
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    // SAFETY: both are NUL-terminated literals of our own.
    let (entry, target) = unsafe { (entry.to_string().unwrap_or_default(), target.to_string().unwrap_or_default()) };
    crate::hlsl::compile_for("a shader of ours", source, &entry, &target)
}

/// `VICTORY_COMPOSER_ASIDE=1` (off without it): the composer for two planes
/// in `format` is made on a thread of ours, so the present thread never
/// waits in the driver for it: `None` while it is being made (the first
/// plane is shown alone meanwhile), then what was made, once.
fn composer_aside(format: DXGI_FORMAT) -> Option<Result<crate::compose::Composer, String>> {
    type Slot = Option<(i32, Option<Result<crate::compose::Composer, String>>)>;
    static SLOT: Mutex<Slot> = Mutex::new(None);
    let make = move || {
        let made = host()
            .ok_or_else(|| "no host".to_string())
            .and_then(|host| crate::compose::Composer::new(host, format).map_err(|e| e.to_string()));
        let mut slot = SLOT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((f, kept)) = slot.as_mut()
            && *f == format.0
            && kept.is_none()
        {
            *kept = Some(made);
        }
    };
    let mut slot = SLOT.lock().unwrap_or_else(|e| e.into_inner());
    match slot.as_mut() {
        Some((f, kept)) if *f == format.0 => {
            let made = kept.take();
            if made.is_some() {
                *slot = None;
            }
            made
        }
        _ => {
            *slot = Some((format.0, None));
            drop(slot);
            let _ = std::thread::Builder::new().name("victory-composer".into()).spawn(make);
            None
        }
    }
}

fn composer_aside_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMPOSER_ASIDE").is_some_and(|v| v == "1"))
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "no pipeline to draw a depth plane from its twin: such planes stay as they are"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        // Both stages of one kind: when DXC made the pixel shader (Wine's
        // own compiler leaves out its root signature), it makes this too.
        let vs = if crate::hlsl::is_dxil(&ps) {
            crate::hlsl::dxc_compile_for("the depth planes' corners", PLANE_CORNERS, "corner", "vs_6_0")?
        } else {
            compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?
        };
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: the root signature is inside the pixel shader; the
        // description points at live data and never releases its pointer.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps[..])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Draws a readable twin into a writable depth plane.
/// A caller that continues recording must restore the guest's bindings.
fn record_plane_pass(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
    views: &Mutex<Option<ID3D12DescriptorHeap>>,
) {
    static PASS: PlanePass = PlanePass { made: Mutex::new(Vec::new()) };
    let Some(host) = host() else { return };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = PASS.pipeline(steps, format) else {
        return;
    };
    // SAFETY: a plain query on the device that owns the plane and heap.
    let step = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    let heap = {
        let mut views = views.lock().unwrap_or_else(|e| e.into_inner());
        match views.as_ref() {
            Some(heap) => heap.clone(),
            None => match plane_views(&host.device, plane, &twin, step) {
                Ok(heap) => views.insert(heap).clone(),
                Err(e) => {
                    tracing::warn!(error = %e, "no descriptor heap for a depth-plane twin");
                    return;
                }
            },
        }
    };
    // SAFETY: the list holds this twin and its immutable heap until reset.
    let base = unsafe {
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        heap.GetGPUDescriptorHandleForHeapStart()
    };
    for slice in 0..u32::from(of.DepthOrArraySize) {
        for mip in 0..u32::from(of.MipLevels) {
            let slot = slice * u32::from(of.MipLevels) + mip;
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: base.ptr + u64::from(slot) * u64::from(step) };
            // SAFETY: an open list, immutable SRV and live resources.
            unsafe {
                list.SetGraphicsRootSignature(&root);
                list.SetPipelineState(&pipeline);
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
                );
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records into `list` the copy of a depth texture into its colour twin
/// (`colour`) or of the twin into the depth texture, both already in their
/// copy states: whole textures of one size in one format family, which the
/// host copies as they are; or, for the twin of a stencil plane, that plane
/// alone, through the twin's buffer.
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    twin: &crate::resource::Twin,
    colour: bool,
) {
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test, run 29), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures.
        unsafe { list.CopyResource(to, from) };
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let Some(host) = host() else { return };
    // SAFETY: a live texture.
    let of = unsafe { depth.GetDesc() };
    let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
    let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
    // SAFETY: a plain query writing `planes` footprints.
    unsafe {
        host.device.GetCopyableFootprints(
            &of,
            planes,
            planes,
            0,
            Some(rows.as_mut_ptr()),
            None,
            None,
            None,
        );
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        crate::barstat::rb(list, &[transition(through, common, dest)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
        }
        crate::barstat::rb(list, &[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
        }
        crate::barstat::rb(list, &[transition(through, source, common)]);
    }
}

/// Whether device-removed data is on (`VICTORY_D3D12_DRED`, diagnostics
/// builds; `=faults` alone is in every build, [`dred_faults`]).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DRED") && !dred_faults() && !dred_light())
}

/// Breadcrumbs and the faulting address, but no markers and no texts
/// (`VICTORY_D3D12_DRED=light`): which list a removed device stopped in, at
/// which of its commands, and the pipelines the list binds; formatting a text
/// for every command is what makes the whole of it slow.
pub(crate) fn dred_light() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "light")
    })
}

/// Any of the three.
pub(crate) fn dred_any() -> bool {
    dred_on() || dred_light() || dred_faults()
}

/// Whether only the faulting address of a removed device is kept
/// (`VICTORY_D3D12_DRED=faults`): no breadcrumbs, no markers and no texts, so
/// it costs next to nothing and can stay on while the title is played. In
/// every build, release too (the other two need a diagnostics build): a
/// removal in a release run could not be told a fault or a hang, because
/// the page-fault tracking was compiled out (the removal of 2026-11-28).
/// It names our objects as well, so the faulting address can be said by
/// allocation.
pub(crate) fn dred_faults() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "faults"))
}

/// The lists alive while device-removed data is on, by the number their name
/// ends in, with their marker texts and the pipelines they bind: a report made
/// on another thread than the one that submits has no lists of its own.
#[cfg(feature = "diagnostics")]
#[allow(clippy::type_complexity)]
static LIST_NOTES: Mutex<
    std::collections::BTreeMap<
        u32,
        (
            std::sync::Weak<Mutex<Vec<Note>>>,
            std::sync::Weak<Mutex<std::collections::BTreeSet<String>>>,
            std::sync::Weak<Mutex<indirects::Indirects>>,
        ),
    >,
> = Mutex::new(std::collections::BTreeMap::new());

/// The number in the name of a list of ours ("victory host list 7", which the
/// debug layer ends with a note of its own in brackets).
#[cfg(feature = "diagnostics")]
fn list_number(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("victory host list ")?;
    let digits = rest.split(' ').next()?;
    (rest.len() == digits.len() || rest[digits.len()..].starts_with(" (")).then(|| digits.parse().ok()).flatten()
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Indirect records that ran empty for want of their list's budget, and the
/// largest cost of one (told from 2^22 on), likewise.
static BUDGET_NOTES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a list's indirect-work budget lives in the card's own memory
/// (`VICTORY_INDIRECT_CARD_BUDGET=0` keeps it in memory the CPU maps, as
/// before). The clamp charges it with atomics, at least two in a row for
/// every clamp; in mapped memory on a card of its own each of them
/// crosses the bus.
fn card_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_CARD_BUDGET").is_none_or(|v| v != "0"))
}

// Indirect budgets packed: memory stack by skornuta (skornuta/victory-memory-stack 57fb136,
// GPL-3.0), patch 23.

/// Whether host lists' indirect-work budgets in memory the CPU maps share
/// buffers (`VICTORY_BUDGET_PACK=1`; off when unset, set by `victory play`
/// and the launchers). Those words are 256
/// bytes, and each list made a shared buffer of its own for them: a
/// committed buffer takes 64 KiB, and 602 of them held 37 MB in the first
/// area upstream. With the switch a list's mapped budget is a 256-byte slot
/// of a 64 KiB buffer of [`BUDGET_SLABS`], zeroed when taken, given back
/// behind the submissions running when its list goes ([`retire`]).
///
/// Only the mapped words are packed. Shaders reach them through their
/// address (a root view: no barrier names the buffer), and with the card's
/// copy ([`card_budget`], on by default) the list only copies its notes
/// into them at its end, with the buffer promoted from common as every
/// buffer is, never moved between states by a barrier of ours. The card's
/// copy is moved between states by the list's own barriers, so it stays a
/// buffer of its own: other lists sharing it would see those barriers. A
/// list whose card copy could not be made while the others have theirs
/// has its shaders write the mapped words, so its mapped budget stays a
/// buffer of its own too ([`budget_packs`]).
fn budget_pack() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BUDGET_PACK").is_some_and(|v| v == "1"))
}

/// Whether a list's mapped budget may be a slot of a buffer other lists
/// use too: when the list has its card copy (the slot is then only ever a
/// copy destination, at the list's end), or when no list has one
/// (`VICTORY_INDIRECT_CARD_BUDGET=0`: every list's shaders write it). A
/// list whose card copy could not be made while the others have theirs
/// keeps a buffer of its own: its shaders would write, through the root
/// address, the buffer the other lists of the submission copy into, and
/// one buffer is promoted from common to one write state in a submission,
/// not to two. (Guard from Zeitad/VIctory-NVIDIA-MemoryStack 397e584, a
/// port of skornuta/victory-memory-stack. There the list's card copy alone
/// decides, which would leave nothing packed without card budgets.)
fn budget_packs(card: bool, card_budgets: bool) -> bool {
    card || !card_budgets
}

/// The bytes of one budget, and of one buffer of [`BUDGET_SLABS`].
const BUDGET_SLOT: u64 = 256;
const BUDGET_SLAB: u64 = 64 << 10;

/// The packed budgets' buffers (buffer, mapping), and the free slots
/// (buffer by its place, offset), taken from the end.
#[allow(clippy::type_complexity)]
static BUDGET_SLABS: Mutex<(Vec<(ID3D12Resource, usize)>, Vec<(usize, u64)>)> = Mutex::new((Vec::new(), Vec::new()));

/// A host list's indirect-work budget in memory the CPU maps: a buffer of
/// its own (as without [`budget_pack`]), or a slot of a shared one.
enum Budget {
    Own(ID3D12Resource, usize),
    Packed(BudgetSlot),
}

/// A slot of [`BUDGET_SLABS`]: its buffer (held, for the copy of the
/// card's notes into it), where in it, and the slot's mapped address. Given
/// back when dropped, behind the submissions running then.
struct BudgetSlot {
    buffer: ID3D12Resource,
    slab: usize,
    offset: u64,
    data: usize,
}

/// Gives a slot back when dropped ([`retire`] drops it once the
/// submissions running at its list's end have finished).
struct BudgetFree(usize, u64);

impl Drop for BudgetFree {
    fn drop(&mut self) {
        BUDGET_SLABS.lock().unwrap_or_else(|e| e.into_inner()).1.push((self.0, self.1));
    }
}

impl Drop for BudgetSlot {
    fn drop(&mut self) {
        retire(BudgetFree(self.slab, self.offset));
    }
}

impl Budget {
    /// A list's mapped budget. `pack`: whether it may be a slot of a buffer
    /// other lists use too ([`budget_packs`]); it is one only with
    /// [`budget_pack`] on as well, and a buffer of its own otherwise.
    fn new(pack: bool) -> Option<Budget> {
        if !(pack && budget_pack()) {
            let (b, d) = host()?.shared_buffer(BUDGET_SLOT)?;
            return Some(Budget::Own(b, d as usize));
        }
        let mut slabs = BUDGET_SLABS.lock().unwrap_or_else(|e| e.into_inner());
        if slabs.1.is_empty() {
            let (buffer, data) = host()?.shared_buffer(BUDGET_SLAB)?;
            name(&buffer, || "indirect budgets".into());
            let at = slabs.0.len();
            slabs.0.push((buffer, data as usize));
            // Taken from the end: the buffer's first slot first.
            slabs.1.extend((0..BUDGET_SLAB / BUDGET_SLOT).rev().map(|k| (at, k * BUDGET_SLOT)));
        }
        let (slab, offset) = slabs.1.pop()?;
        let (buffer, data) = &slabs.0[slab];
        let (buffer, data) = (buffer.clone(), data + offset as usize);
        drop(slabs);
        // A slot given back holds its last list's words: zeroed, as a new
        // buffer is.
        // SAFETY: the slot's 256 mapped bytes, ours alone now (its last
        // list's submissions have run).
        unsafe { std::ptr::write_bytes(data as *mut u8, 0, BUDGET_SLOT as usize) };
        Some(Budget::Packed(BudgetSlot { buffer, slab, offset, data }))
    }

    /// The mapped address of the budget's first word.
    fn data(&self) -> usize {
        match self {
            Budget::Own(_, data) => *data,
            Budget::Packed(slot) => slot.data,
        }
    }

    /// The buffer that holds the budget, and where in it.
    fn place(&self) -> (&ID3D12Resource, u64) {
        match self {
            Budget::Own(buffer, _) => (buffer, 0),
            Budget::Packed(slot) => (&slot.buffer, slot.offset),
        }
    }
}

/// What a list leaves out when it closes (`VICTORY_CLOSE_LEAN`): `notes` 1,
/// the copy of the clamp's notes out of the card's budget and the barriers
/// around it (the notes only feed the log: largest mesh group count,
/// records refused); any other value but `0`, 2, also the moves of the
/// list's indirect scratch buffers back to common. Each of these buffers
/// is the list's own and decays to common when the submission finishes,
/// as every buffer does, so the next recording finds it there anyway.
fn close_lean() -> u8 {
    static LEAN: OnceLock<u8> = OnceLock::new();
    *LEAN.get_or_init(|| match std::env::var("VICTORY_CLOSE_LEAN").as_deref() {
        Err(_) | Ok("0") => 0,
        Ok("notes") => 1,
        Ok(_) => 2,
    })
}

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands and every command's time summed by
/// pipeline (`VICTORY_GPU_TIMING`, diagnostics builds).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GPU_TIMING"))
}

/// Whether every noted command is timed on the card with the submissions
/// left as they are, summed by pipeline for the five-second report
/// (`VICTORY_GPU_TIMES`, diagnostics builds). `VICTORY_GPU_TIMING` reads
/// about ten times the real frame, as the card stands between its lists.
#[cfg(feature = "diagnostics")]
fn gpu_times() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GPU_TIMES"))
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on), or for
/// the frame recorder (`VICTORY_RECORD`).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    #[cfg(feature = "diagnostics")]
    if crate::book::on()
        && let Ok(resource) = object.cast::<ID3D12Resource>()
    {
        let text = text();
        crate::book::made(&resource, || text.clone());
        return name_it(object, || text);
    }
    name_it(object, text);
}

fn name_it(object: &impl Interface, text: impl FnOnce() -> String) {
    #[cfg(feature = "diagnostics")]
    if crate::replay::record::on() {
        let text = text();
        crate::replay::record::name(object, &text);
        if dred_any()
            && let Ok(object) = object.cast::<ID3D12Object>()
        {
            // SAFETY: a plain call on a live object.
            let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text)) };
        }
        return;
    }
    if dred_any()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
struct Counted {
    /// Not reset since it was made.
    fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of scratch/upload memory for lists: the buffer, its mapping, its
/// cached GPU virtual address, and whether it uses CPU write-back (`L0`) memory.
struct Chunk {
    buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
    wb: bool,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Scratch chunks handed out front to back: the chunks (each with its
/// bytes), the one in use, the bytes used in it, and whether the chunks lie
/// in [`Host::shared_buffer`] memory instead of upload memory.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
    shared: bool,
}

impl Scratch {
    fn shared() -> Self {
        Scratch {
            chunks: Vec::new(),
            current: 0,
            used: 0,
            shared: true,
        }
    }
}

// SAFETY: the chunk pointers are persistent mappings of D3D12 buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks_to(std::mem::take(&mut self.chunks), self.shared);
    }
}

const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk when the chunks are shared ([`scratch_pool`]): most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
const SPARE_MOST: u64 = 128 << 20;
/// The few bytes of chunks kept even when the PC's memory is short
/// ([`spare_trim_to`]).
const SPARE_FLOOR: u64 = 16 << 20;
/// The same with [`keep_freed`].
const SPARE_KEPT: u64 = 1 << 30;

/// Whether lists share their scratch chunks: a list takes a chunk when it
/// first needs one, a small one first, and gives all of them back when it
/// is reset or dropped, for the next list. Before, a list kept every chunk
/// it ever took (4 MiB each) for as long as it lived, used or not, and the
/// host lists of held submissions, which live for one submission, each
/// made theirs anew: some 57 upload buffers of 4 MiB made, zeroed and
/// freed per frame of gameplay (run 60).
/// `VICTORY_SCRATCH_POOL=0`: chunks of 4 MiB kept by their list, as before.
fn scratch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_POOL").is_none_or(|v| v != "0"))
}

/// Whether a list gives its scratch chunks back when its submission lands
/// ([`HostList::release_scratch`]; on by default, `VICTORY_SCRATCH_AT_LANDING=0`:
/// at its reset, as before).
fn scratch_at_landing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_AT_LANDING").is_none_or(|v| v != "0"))
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
struct Spare<T> {
    /// In the order they were given back: a give appends, and a take or an
    /// eviction removes without reordering the rest.
    kept: Vec<(T, u64)>,
    bytes: u64,
    /// How many of `kept`, from the front, were already kept at the last
    /// [`Spare::trim`]: kept all the while since and never asked for (memory
    /// stack by skornuta, skornuta/victory-memory-stack 57fb136, GPL-3.0).
    /// They are always a prefix, by `kept`'s order. Counted by thing, not by
    /// bytes: a count of bytes could not tell such a thing from one given
    /// back since, of a size that fits in it.
    old: usize,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0, old: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        self.take_if(size, |_| true)
    }

    /// A kept thing of `size` bytes matching `pred`, the one given last.
    fn take_if(&mut self, size: u64, pred: impl Fn(&T) -> bool) -> Option<T> {
        let at = self.kept.iter().rposition(|(t, s)| *s == size && pred(t))?;
        self.bytes -= size;
        // A thing taken from the old prefix leaves it one shorter.
        if at < self.old {
            self.old -= 1;
        }
        Some(self.kept.remove(at).0)
    }

    /// With [`allocator_trim`]: takes out the things kept since the last trim
    /// and never asked for in all that time, to be freed. What was given back
    /// since stays, whatever its size. The first trim knows no window yet
    /// and takes nothing.
    fn trim(&mut self) -> Vec<(T, u64)> {
        self.trim_above(0)
    }

    /// As [`Spare::trim`], keeping at least `floor` bytes warm: the oldest
    /// of the things kept all the window go while the rest of them still
    /// come to `floor` bytes.
    fn trim_above(&mut self, floor: u64) -> Vec<(T, u64)> {
        let old = self.old.min(self.kept.len());
        let mut left: u64 = self.kept[..old].iter().map(|(_, s)| *s).sum();
        let mut count = 0;
        while count < old && left.saturating_sub(self.kept[count].1) >= floor {
            left -= self.kept[count].1;
            count += 1;
        }
        let out: Vec<(T, u64)> = self.kept.drain(..count).collect();
        self.bytes -= out.iter().map(|(_, size)| size).sum::<u64>();
        // Everything kept now has been kept for one window.
        self.old = self.kept.len();
        out
    }

    /// Release the oldest prefix down to the pressure limit. Preserve the
    /// most recently returned chunks and their order for exact-size reuse.
    fn trim_to(&mut self, most: u64) -> Vec<(T, u64)> {
        if self.bytes <= most { return Vec::new(); }
        if most == 0 {
            self.bytes = 0;
            self.old = 0;
            return std::mem::take(&mut self.kept);
        }
        let mut count = 0;
        for (_, size) in &self.kept {
            self.bytes -= size;
            count += 1;
            if self.bytes <= most { break; }
        }
        // The oldest go first: those of the old prefix before any other.
        self.old = self.old.saturating_sub(count);
        self.kept.drain(..count).collect()
    }

    /// Keeps `thing` (`size` bytes). Where that takes the kept bytes past
    /// `most`, the things kept longest go first to make room (`evict`, see
    /// [`spare_evict`]): they were given back before everything else kept
    /// and not asked for since, while what was just given back is of a size
    /// in use. Gives what is not kept, to be freed: those evicted, or
    /// `thing` itself when it is larger than `most` alone, or (`evict` off)
    /// when it does not fit, as before.
    fn give(&mut self, thing: T, size: u64, most: u64, evict: bool) -> Vec<(T, u64)> {
        if size > most || (!evict && self.bytes + size > most) {
            return vec![(thing, size)];
        }
        let mut out = Vec::new();
        // `kept` is in the order things were given back: the front is the
        // oldest (a take removes, a give appends).
        let over = (self.bytes + size).saturating_sub(most);
        if over > 0 {
            let (mut freed, mut count) = (0, 0);
            while freed < over && count < self.kept.len() {
                freed += self.kept[count].1;
                count += 1;
            }
            out.extend(self.kept.drain(..count));
            self.bytes -= freed;
            // The oldest go first: those kept since the last trim before any
            // given back after it.
            self.old = self.old.saturating_sub(count);
        }
        // (`thing` was not kept at the last trim: it goes after `old`.)
        self.bytes += size;
        self.kept.push((thing, size));
        out
    }
}

/// `VICTORY_SPARE_EVICT=0`: a scratch chunk given back to a full pool is
/// freed, and the chunks kept stay, as before. On by default: the oldest
/// kept chunks are freed to keep it.
fn spare_evict() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPARE_EVICT").is_none_or(|v| v != "0"))
}

/// Whether [`HostList::fill_scratch`] uses shared memory so [`card_steps`]
/// can fill root constant buffers on the card (`VICTORY_SCRATCH_SHARED=1`;
/// off unless asked for: upload memory, our scratch path). On by default
/// upstream; off here, since it rewrites our scratch under the launcher's
/// `VICTORY_CARD_STEPS=2` and its own end-to-end check
/// (`shared_scratch_eliminates_flight_settle_end_to_end`) fails, upstream too.
fn scratch_shared() -> bool {
    crate::asked_for!("VICTORY_SCRATCH_SHARED")
}

/// Scratch chunks no list holds: upload memory, then shared memory.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());
static SPARE_SHARED: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// Whether pooled [`HostList`] scratch chunks (`<= SCRATCH_CHUNK`) use CPU
/// write-back (`L0`) memory: on by default on discrete NVIDIA adapters, or set
/// via `VICTORY_SCRATCH_WB=1`/`0`.
fn scratch_wb(host: &Host) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("VICTORY_SCRATCH_WB") {
        Some(v) if v == "0" => false,
        Some(_) => true,
        None => host.discrete_nvidia(),
    })
}

/// Picks a kept chunk of `size` bytes from `spare`: write-combined callers
/// (`wb == false`) only take write-combined chunks; write-back callers prefer
/// write-back chunks and reuse write-combined fallback chunks when none exist.
fn take_spare_wb<T>(spare: &mut Spare<T>, size: u64, wb: bool, is_wb: impl Fn(&T) -> bool) -> Option<T> {
    spare
        .take_if(size, |t| is_wb(t) == wb)
        .or_else(|| wb.then(|| spare.take(size)).flatten())
}

/// A scratch chunk of `size` bytes or more: one kept ([`SPARE`]) or a new
/// one; and its size. `wb` requests CPU write-back (`L0`) memory for hot
/// pooled scratch chunks; streaming callers (`plane_upload`) pass `false` so
/// they stay write-combined and never swap with write-back scratch chunks.
///
/// A small first chunk ([`SCRATCH_FIRST`]) asked for while none of them is
/// kept is a kept 4 MiB one of the same memory. Without that, on an RTX 5080
/// (Jason's balcony, Series S) the spares sat at their bound the whole time,
/// all of them 4 MiB ones, while some 35 small first chunks a frame were made
/// new and as many came back past the bound and were freed (about 1 ms each,
/// a committed upload buffer).
fn take_chunk(host: &Host, size: u64, wb: bool) -> Option<(Chunk, u64)> {
    take_chunk_kind(host, size, wb, false)
}

/// [`take_chunk`], from the shared-memory pool ([`SPARE_SHARED`]) with `shared`.
fn take_chunk_kind(host: &Host, size: u64, wb: bool, shared: bool) -> Option<(Chunk, u64)> {
    let pool = if shared { &SPARE_SHARED } else { &SPARE };
    if scratch_pool() {
        let mut spare = pool.lock().unwrap_or_else(|e| e.into_inner());
        // A write-back chunk asked for and none kept: a write-combined one
        // serves (`take_spare_wb`).
        let any = scratch_any_size();
        if let Some((chunk, size)) = take_kept(&mut spare, size, any, |c| shared || c.wb == wb)
            .or_else(|| (wb && !shared).then(|| take_kept(&mut spare, size, any, |_| true)).flatten())
        {
            ALIVE[3].fetch_sub(1, Ordering::Relaxed);
            ALIVE[4].fetch_sub(size, Ordering::Relaxed);
            ALIVE[5].fetch_add(1, Ordering::Relaxed);
            return Some((chunk, size));
        }
    }
    let (buffer, data, actual_wb) = if shared {
        let (b, d) = host.shared_buffer(size)?;
        (b, d, false)
    } else {
        host.upload_buffer_maybe_wb(size, wb)?
    };
    name(&buffer, || if shared { "list shared scratch" } else { "list scratch" }.into());
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    let chunk = Chunk {
        buffer,
        data: data as usize,
        gpu,
        wb: actual_wb,
    };
    Some((chunk, size))
}

/// A kept chunk matching `fits` for a list that asks for `size` bytes, and
/// its size: one of that size, else, for a small first chunk with `any`, a
/// kept 4 MiB one.
fn take_kept<T>(spare: &mut Spare<T>, size: u64, any: bool, fits: impl Fn(&T) -> bool) -> Option<(T, u64)> {
    spare.take_if(size, &fits).map(|c| (c, size)).or_else(|| {
        (any && size == SCRATCH_FIRST)
            .then(|| spare.take_if(SCRATCH_CHUNK, &fits).map(|c| (c, SCRATCH_CHUNK)))
            .flatten()
    })
}

/// Whether a list's small first chunk may be a kept 4 MiB one
/// (`VICTORY_SCRATCH_ANY_SIZE`, on; `=0`: only one of its own size).
fn scratch_any_size() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_ANY_SIZE").is_none_or(|v| v != "0"))
}

/// The most bytes of scratch chunks the spare pools keep together.
fn spare_limit() -> u64 {
    if keep_freed() && !crate::residency::limited_host_ram() {
        SPARE_KEPT
    } else {
        SPARE_MOST
    }
}

/// Gives `things` to `spare` while they fit within `most` bytes, without
/// evicting anything kept ([`Spare::give`] with `evict` off); the ones that
/// do not fit are handed back, in their order.
fn spare_split<T>(spare: &mut Spare<T>, things: Vec<(T, u64)>, most: u64) -> Vec<(T, u64)> {
    let mut rest = Vec::new();
    for (thing, size) in things {
        rest.extend(spare.give(thing, size, most, false));
    }
    rest
}

/// [`give_chunks_to`] for a list whose submission has landed but which is
/// reset only after the bury lag ([`HostList::release_scratch`]): the chunks
/// the spare pool takes go there, and the others are handed back, to be
/// freed at that reset as before (nothing is freed earlier than it was).
/// `shared`: the chunks are of shared memory ([`SPARE_SHARED`]).
fn spare_what_fits(chunks: Vec<(Chunk, u64)>, shared: bool) -> Vec<(Chunk, u64)> {
    let pool = if shared { &SPARE_SHARED } else { &SPARE };
    let mut spare = pool.lock().unwrap_or_else(|e| e.into_inner());
    // What the other pool keeps counts against the limit, as in
    // [`give_chunks_to`].
    let other = ALIVE[4].load(Ordering::Relaxed).saturating_sub(spare.bytes);
    let (count, bytes) = (chunks.len() as u64, chunks.iter().map(|c| c.1).sum::<u64>());
    let rest = spare_split(&mut spare, chunks, spare_limit().saturating_sub(other));
    let (left, left_bytes) = (rest.len() as u64, rest.iter().map(|c| c.1).sum::<u64>());
    ALIVE[3].fetch_add(count - left, Ordering::Relaxed);
    ALIVE[4].fetch_add(bytes - left_bytes, Ordering::Relaxed);
    rest
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    give_chunks_to(chunks, false);
}

fn give_chunks_to(chunks: Vec<(Chunk, u64)>, shared: bool) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let pool = if shared { &SPARE_SHARED } else { &SPARE };
        let mut spare = pool.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            if !scratch_pool() {
                ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                freed.push(chunk);
                continue;
            }
            let limit = spare_limit();
            let other = ALIVE[4].load(Ordering::Relaxed).saturating_sub(spare.bytes);
            // Counted as kept first: what comes back is either this chunk or
            // chunks kept before it, and both are counted out the same way.
            ALIVE[3].fetch_add(1, Ordering::Relaxed);
            ALIVE[4].fetch_add(size, Ordering::Relaxed);
            for (chunk, size) in spare.give(chunk, size, limit.saturating_sub(other), spare_evict()) {
                ALIVE[3].fetch_sub(1, Ordering::Relaxed);
                ALIVE[4].fetch_sub(size, Ordering::Relaxed);
                ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                SPARE_EVICTED.fetch_add(size, Ordering::Relaxed);
                freed.push(chunk);
            }
        }
    }
    // With `VICTORY_ALLOCATOR_TRIM=1`, every ten seconds: the chunks kept all
    // that while and never taken go too (memory stack by skornuta,
    // skornuta/victory-memory-stack 57fb136, GPL-3.0). No list holds them.
    if allocator_trim().is_some() {
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let now = now_ms();
        let last = LAST.load(Ordering::Relaxed);
        if now >= last + 10_000 && LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            for pool in [&SPARE, &SPARE_SHARED] {
                let trimmed = pool.lock().unwrap_or_else(|e| e.into_inner()).trim();
                for (chunk, size) in trimmed {
                    ALIVE[3].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[4].fetch_sub(size, Ordering::Relaxed);
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    SPARE_TRIMMED.fetch_add(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// Bytes of scratch chunks freed when given back to a full pool (the oldest
/// kept ones, or the chunk itself with `VICTORY_SPARE_EVICT=0`) since the
/// start.
pub(crate) static SPARE_EVICTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes of spare scratch chunks freed by the trim ([`allocator_trim`])
/// since the start.
pub(crate) static SPARE_TRIMMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Copy sources of [`HostList::upload`] no list holds: upload buffers,
/// then shared buffers, by size class.
static UPLOAD_SPARE: [Mutex<Spare<Chunk>>; 2] = [const { Mutex::new(Spare::new()) }; 2];

/// The most bytes [`UPLOAD_SPARE`] keeps of each kind
/// (`VICTORY_UPLOAD_POOL_MB`, 1024, 128 on a small host; 0: no pool, a
/// buffer per copy as before). Every copy a list recorded made a buffer of
/// its own and waited for it to be resident: 19,324 shared buffers and 9.3 s
/// of waits in a 5-minute session (RTX 4090). Two kinds of it sit in L0:
/// with under 24 GiB of RAM they add up past the 8 GiB Windows gives the
/// card (issue #1520).
fn upload_pool_most() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        crate::residency::scaled_default(
            std::env::var("VICTORY_UPLOAD_POOL_MB").ok().and_then(|v| v.trim().parse().ok()),
            128,
            1024,
        )
    }) << 20
}

fn take_upload(shared: bool, class: u64) -> Option<Chunk> {
    UPLOAD_SPARE[usize::from(shared)].lock().unwrap_or_else(|e| e.into_inner()).take_if(class, |c| !c.wb)
}

/// The copy sources of a list whose submissions have run.
fn give_uploads(pooled: Vec<(Chunk, u64, bool)>) {
    if pooled.is_empty() {
        return;
    }
    let most = upload_pool_most();
    let mut freed = Vec::new();
    for (chunk, class, shared) in pooled {
        let back = UPLOAD_SPARE[usize::from(shared)].lock().unwrap_or_else(|e| e.into_inner()).give(chunk, class, most, false);
        freed.extend(back.into_iter().map(|(chunk, _)| chunk));
    }
    // Freed outside the lock.
    drop(freed);
}

/// Under memory pressure: the kept copy sources down to [`SPARE_MOST`] of
/// each kind, the ones given last kept, while plenty of the PC's memory is
/// free ([`keeps_under_pressure`]); else down to a hot floor, all of them
/// gone only when commit is critical ([`spare_trim_to`]).
fn trim_spare_uploads() {
    let most = spare_trim_to(keeps_under_pressure(), crate::residency::critical_commit());
    for spare in &UPLOAD_SPARE {
        let freed = spare.lock().unwrap_or_else(|e| e.into_inner()).trim_to(most);
        drop(freed); // Release D3D12 objects outside the lock.
    }
}

/// The bytes spares of copy sources are trimmed to. With plenty of the PC's
/// memory free ([`keeps_under_pressure`]) the usual [`SPARE_MOST`]; with
/// memory short a hot floor, all gone only when commit is critical: on a
/// 16 GB PC the host's memory pressure never clears (recovering needs 5 GiB
/// free), and wiping the spares whole at 1 Hz made each second's first
/// copies wait for fresh allocations (#1520). Every input is a parameter,
/// so a test can replay it.
fn spare_trim_to(keeps: bool, critical: bool) -> u64 {
    if keeps {
        SPARE_MOST
    } else if critical {
        0
    } else {
        SPARE_FLOOR
    }
}

/// Whether spares are kept, down to [`SPARE_MOST`], under memory pressure:
/// with 8 GiB or more of the PC's memory free. The pressure is then the
/// commit limit's, not the memory's: with 64 GB and a system-managed page
/// file the commit headroom stays under 4 GiB while the title runs, with
/// 20 GB of memory free, and the spares freed every second were made again
/// at once (RTX 4090: 12,925 chunks, 13.5 GB and 7.7 s of waits in a
/// 5-minute session). With memory short they all go, as before: on a
/// 16 GB PC keeping them cost some 40 ms a frame of waits for flights
/// (PR #57).
fn keeps_under_pressure() -> bool {
    crate::residency::physical_free() >= 8 << 30
}

/// [`trim_spare_chunks`] for a hard flush (F7).
pub(crate) fn drop_spare_chunks() {
    trim_spare_chunks();
}

/// Drops spare scratch chunks kept idle when host memory is pressured (down
/// to [`spare_trim_to`]'s line, over both pools).
/// Returns the bytes freed; zero if the pools were already empty.
pub fn trim_spare_chunks() -> u64 {
    uav_pool::trim_uav_spare_pressure();
    let mut left = spare_trim_to(keeps_under_pressure(), crate::residency::critical_commit());
    let mut freed: Vec<(Chunk, u64)> = Vec::new();
    for pool in [&SPARE, &SPARE_SHARED] {
        let mut spare = pool.lock().unwrap_or_else(|e| e.into_inner());
        if left == 0 {
            spare.bytes = 0;
            spare.old = 0;
            freed.append(&mut spare.kept);
        } else {
            // The chunks given last are kept.
            while spare.bytes > left && !spare.kept.is_empty() {
                let (chunk, size) = spare.kept.remove(0);
                spare.bytes -= size;
                spare.old = spare.old.saturating_sub(1);
                freed.push((chunk, size));
            }
            left = left.saturating_sub(spare.bytes);
        }
    }
    if freed.is_empty() {
        return 0;
    }
    let count = freed.len() as u64;
    let bytes: u64 = freed.iter().map(|(_, s)| *s).sum();
    ALIVE[1].fetch_sub(count, Ordering::Relaxed);
    ALIVE[2].fetch_sub(bytes, Ordering::Relaxed);
    ALIVE[3].fetch_sub(count, Ordering::Relaxed);
    ALIVE[4].fetch_sub(bytes, Ordering::Relaxed);
    drop(freed);
    bytes
}

/// Every spare no list holds, at once: the scratch chunks and the pooled copy sources
/// ([`UPLOAD_SPARE`]), whatever [`keeps_under_pressure`] would keep. For an upload buffer
/// refused for want of memory ([`Host::upload_buffer`]): those spares are upload and shared
/// buffers in the same budget, the PC's memory the card may use, which can run out while the
/// PC still has memory free. The bytes freed.
fn free_all_spares() -> u64 {
    // Both scratch pools, each emptied under its own lock and freed after it.
    let mut chunks: Vec<(Chunk, u64)> = Vec::new();
    for pool in [&SPARE, &SPARE_SHARED] {
        let mut spare = pool.lock().unwrap_or_else(|e| e.into_inner());
        spare.bytes = 0;
        spare.old = 0;
        chunks.append(&mut spare.kept);
    }
    let count = chunks.len() as u64;
    let mut bytes: u64 = chunks.iter().map(|(_, s)| *s).sum();
    ALIVE[1].fetch_sub(count, Ordering::Relaxed);
    ALIVE[2].fetch_sub(bytes, Ordering::Relaxed);
    ALIVE[3].fetch_sub(count, Ordering::Relaxed);
    ALIVE[4].fetch_sub(bytes, Ordering::Relaxed);
    let mut uploads = Vec::new();
    for spare in &UPLOAD_SPARE {
        let mut spare = spare.lock().unwrap_or_else(|e| e.into_inner());
        bytes += spare.bytes;
        spare.bytes = 0;
        spare.old = 0;
        uploads.extend(std::mem::take(&mut spare.kept));
    }
    // Freed outside the locks.
    drop(chunks);
    drop(uploads);
    bytes
}

/// What `make` gives, and when it failed for want of memory (`E_OUTOFMEMORY`)
/// what it gives once more after `free` gave memory back; with the bytes
/// `free` gave back (0: not asked again).
fn make_or_free_and_retry<T>(
    make: impl Fn() -> windows::core::Result<T>,
    free: impl FnOnce() -> u64,
) -> (windows::core::Result<T>, u64) {
    match make() {
        Err(e) if e.code() == windows::Win32::Foundation::E_OUTOFMEMORY => match free() {
            0 => (Err(e), 0),
            freed => (make(), freed),
        },
        made => (made, 0),
    }
}

/// Whether a buffer of `size` bytes of the PC's memory the card may use is not
/// to be made: that memory is at its ceiling, 96 % of the budget the system
/// gives ([`crate::residency::shared_admit`]). The 4 % left is for the driver's
/// own allocations, the command lists first; what asked for the buffer waits
/// or is left out, as when the system refuses it. Before it is refused the
/// spares no list holds are freed ([`free_all_spares`]) and it is looked at
/// again, as they are buffers of the same memory. Warned once a second at most.
///
/// Called without a lock held that `free_all_spares` takes (`SPARE`,
/// `SPARE_SHARED`, `UPLOAD_SPARE`).
fn over_the_ceiling(size: u64) -> bool {
    if crate::residency::shared_admit(size) || (free_all_spares() != 0 && crate::residency::shared_admit(size)) {
        return false;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = coarse_ms();
    let before = LAST.load(Ordering::Relaxed);
    if (before == 0 || now >= before.saturating_add(1000))
        && LAST.compare_exchange(before, now.max(1), Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        let [budget, used, ..] = crate::residency::shared_figures();
        tracing::warn!(
            "the PC's memory the card may use is at its ceiling ({} of {} MB): a buffer of {} KiB is not made; what needs it waits or is left out",
            used >> 20,
            budget >> 20,
            size >> 10
        );
    }
    // Counted here, once per buffer refused: `shared_admit` is asked twice for one.
    crate::residency::shared_refused(size);
    true
}

/// Upload buffers made on the second try ([`make_or_free_and_retry`]).
static UPLOAD_RETRIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct CardShared {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// Batched piece-table variant ([`CARD_COMPARE_BATCH`]): collapses many
    /// scattered spans of one copy into a single dispatch.
    batch_root: ID3D12RootSignature,
    batch_pso: ID3D12PipelineState,
    /// Persistent upload ring of `[piece, out_at_bytes]` job entries read by
    /// [`CARD_COMPARE_BATCH`] (buffer, mapping, bytes). A plan writes only
    /// the entries it took ([`take_card_jobs`]).
    jobs: (ID3D12Resource, usize, u64),
    /// One dword per piece compared, odd where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
}

// SAFETY: D3D12 objects (free-threaded) and persistent readback mapping,
// published once via `OnceLock` and read-only afterward.
unsafe impl Send for CardShared {}
unsafe impl Sync for CardShared {}

static CARD_SHARED: OnceLock<CardShared> = OnceLock::new();

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    check: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    fetch: Prelude,
    /// Entries of [`CardShared::jobs`] taken by plans still in flight
    /// ([`take_card_jobs`]).
    jobs_taken: u32,
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    out: u32,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, guarded by
// `CARD_WORK`.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

/// Takes `n` entries of [`CardShared::jobs`] for the plan being made, or
/// `None` when fewer are left. The first a plan takes counts it as out
/// (`counted`, which the plan's compare then does not count again), so
/// that `Host::card_done` of another plan does not start the entries again
/// under it: the lock is not held while a plan records its lists.
fn take_card_jobs(n: u32, cap: u32, counted: &mut bool) -> Option<u32> {
    let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let work = work.as_mut()?;
    if n > cap.saturating_sub(work.jobs_taken) {
        return None;
    }
    if !*counted {
        work.out += 1;
        *counted = true;
    }
    let first = work.jobs_taken;
    work.jobs_taken += n;
    Some(first)
}

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, one group per 64 KiB piece (cut at multiples of
/// 64 KiB of title memory, as `Shadow::card_piece` cuts them): `differs`
/// gets a dword per piece, odd where a byte differs. The offsets are widened
/// to 16 bytes; buffers are multiples of 64 KiB, and a piece flagged for a
/// byte just outside the range costs a fetch that finds nothing.
///
/// A piece's 64 threads walk it side by side, each every 64th 16 bytes, and
/// one of them hashes their 64 hashes: 64 steps after one another. One thread
/// walked the piece before, 4,096 steps; the passes took 24.8 ms of a frame's
/// 82 on the card (capture replay1, 405 of them), most of it waiting for
/// those steps.
pub(crate) const CARD_COMPARE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint compare;  // 0: the hashes are stored; else compared with those stored (2: and then stored)
};
ByteAddressBuffer now : register(t0);
// 16 bytes per piece of the copy: the hash of its bytes when they were
// last sent up (or hashed whole, the first time).
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
groupshared uint4 parts[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint piece = first + id.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    uint at = lo + thread * 16u;
    // Eight loads at once: one after the other, each waits for memory.
    [loop]
    for (; at + 7168u < hi; at += 8192u) {
        uint4 v0 = now.Load4(at + 0u);
        uint4 v1 = now.Load4(at + 1024u);
        uint4 v2 = now.Load4(at + 2048u);
        uint4 v3 = now.Load4(at + 3072u);
        uint4 v4 = now.Load4(at + 4096u);
        uint4 v5 = now.Load4(at + 5120u);
        uint4 v6 = now.Load4(at + 6144u);
        uint4 v7 = now.Load4(at + 7168u);
        h = (h ^ v0) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v1) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v2) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v3) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v4) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v5) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v6) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v7) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    [loop]
    for (; at < hi; at += 1024u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    if (thread != 0u) return;
    h = parts[0];
    [loop]
    for (uint i = 1u; i < 64u; ++i) {
        h = (h ^ parts[i]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    if (compare != 0u) {
        // The flag, and above it 31 bits of the hash (`torn`).
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        differs.Store(out_at + id.x * 4u, (folded << 1u) | (any(h != hashes.Load4(piece * 16u)) ? 1u : 0u));
        // With the copy-back on its own thread: the next compare of the
        // piece finds what is written from here on.
        if (compare == 2u) hashes.Store4(piece * 16u, h);
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

/// The hash [`CARD_COMPARE`] gives of a piece with its flag.
#[cfg(test)]
pub(crate) fn piece_hash(bytes: &[u8]) -> u32 {
    torn::hash(bytes)
}

/// One pass of [`CARD_COMPARE`] over a span's pieces, into `differs` from
/// dword `at` on (`mode` as the shader's `compare`): a group per piece, in
/// parts a dispatch can hold.
///
/// # Safety
/// The list is open with the compare's root signature, pipeline and buffers
/// set, and the pieces lie in the buffer.
unsafe fn card_pass(list: &ID3D12GraphicsCommandList, span: &crate::shadow::CardSpan, size: u32, at: u32, mode: u32) {
    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0;
    while done < span.pieces {
        let n = (span.pieces - done).min(MOST);
        let constants = [span.first + done, span.skew, size, n, (at + done) * 4, mode];
        // SAFETY: the caller's.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.Dispatch(n, 1, 1);
        }
        done += n;
    }
}

/// Batched piece-table variant of [`CARD_COMPARE`]: instead of one `Dispatch`
/// per contiguous piece span, one dispatch processes an arbitrary list of
/// `(piece, out_at_bytes)` jobs for a `(copy, hashes, mode)` group. Produces
/// bit-identical hashes and `differs` dwords to [`CARD_COMPARE`].
pub(crate) const CARD_COMPARE_BATCH: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1)"
cbuffer Batch : register(b0) {
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint job_base; // byte offset of the first uint2(piece, out_at_bytes) job in `jobs`
    uint compare;  // 0: store hashes; 1: compare; 2: compare and store
};
ByteAddressBuffer now : register(t0);
ByteAddressBuffer jobs : register(t1);
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
groupshared uint4 parts[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint2 job = jobs.Load2(job_base + id.x * 8u);
    uint piece = job.x;
    uint out_at = job.y;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    uint at = lo + thread * 16u;
    [loop]
    for (; at + 7168u < hi; at += 8192u) {
        uint4 v0 = now.Load4(at + 0u);
        uint4 v1 = now.Load4(at + 1024u);
        uint4 v2 = now.Load4(at + 2048u);
        uint4 v3 = now.Load4(at + 3072u);
        uint4 v4 = now.Load4(at + 4096u);
        uint4 v5 = now.Load4(at + 5120u);
        uint4 v6 = now.Load4(at + 6144u);
        uint4 v7 = now.Load4(at + 7168u);
        h = (h ^ v0) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v1) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v2) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v3) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v4) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v5) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v6) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v7) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    [loop]
    for (; at < hi; at += 1024u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    if (thread != 0u) return;
    h = parts[0];
    [loop]
    for (uint i = 1u; i < 64u; ++i) {
        h = (h ^ parts[i]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    if (compare != 0u) {
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        differs.Store(out_at, (folded << 1u) | (any(h != hashes.Load4(piece * 16u)) ? 1u : 0u));
        if (compare == 2u) hashes.Store4(piece * 16u, h);
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

/// Whether multi-span rehash and compare passes on a carded copy are batched
/// through [`CARD_COMPARE_BATCH`] (`VICTORY_CARD_BATCH=0`: off, per-span
/// `card_pass` as before).
fn card_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BATCH").is_none_or(|v| v != "0"))
}

/// Dispatches `count` pre-written `[piece, out_at_bytes]` entries starting at
/// job index `first_job` via [`CARD_COMPARE_BATCH`]. Returns the number of
/// `Dispatch` calls emitted.
///
/// # Safety
/// The list is open with `batch_root`, `batch_pso`, `now`, `jobs`, `hashes`,
/// and `differs` bound, and all job entries lie within `now`, `hashes`, and
/// `differs`.
unsafe fn card_batch_pass(
    list: &ID3D12GraphicsCommandList,
    skew: u32,
    size: u32,
    first_job: u32,
    count: u32,
    mode: u32,
) -> u64 {
    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0u32;
    let mut dispatches = 0u64;
    while done < count {
        let n = (count - done).min(MOST);
        let constants = [skew, size, (first_job + done) * 8, mode];
        // SAFETY: the caller's.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            list.Dispatch(n, 1, 1);
        }
        done += n;
        dispatches += 1;
    }
    dispatches
}

/// Whether the pieces hashed again after ranges were sent up to a copy in
/// the card's memory are hashed in runs of pieces that touch, each piece
/// once (`VICTORY_CARD_REHASH_RUNS=1`; off by default), and not in a pass
/// per range sent up.
///
/// These passes are ours, they run on the card before every submission's
/// lists: a pass takes the time of one piece however few its pieces are.
/// Run 102 sent up 514 ranges a frame: 514 such passes. The same pieces are hashed either way;
/// a piece hashed when it need not be, or not hashed when it should, costs
/// a fetch that finds nothing and loses no shader write.
fn rehash_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_REHASH_RUNS").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether what shaders wrote to copies in the card's memory is merged
/// into title memory on several threads (`VICTORY_WIDE_MERGE=1`; off by
/// default). The pieces the card's compare found differing come down in
/// one fetch and were then merged one after the other on the thread that
/// settles: about 630 pieces and 40 MB a frame (run 104), each compared
/// with the copy's CPU side byte by byte and put into title memory through
/// the kernel. A piece is its own bytes of its copy and of title memory,
/// so eight threads take an eighth of them each. (Not with [`relay`], whose
/// landings do not come here: `crate::land` has threads of its own.)
fn wide_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_MERGE").is_some_and(|v| v == "1"))
}

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    declared: (usize, usize),
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
    /// Looked at by `crate::picked`, and not declared: what is found changed
    /// there was written through a view nobody declared. Not landed.
    picked: bool,
    /// Picked by [`lazy`]: compared and stored (mode 2), and what is found
    /// tells `lazy` which pieces were written lately.
    lazy: bool,
}

impl CardPlan {
    /// [`lazy`] is told which of its pieces the compare found written.
    fn lazy_found(&self, differs: &[u32]) {
        for r in self.ranges.iter().filter(|r| r.lazy && r.compared) {
            lazy::found(&r.shadow, &r.span, |p| differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)));
        }
    }

    /// `crate::picked` is told where what it looked at changed, by the
    /// compare's results.
    fn picked_found(&self, differs: &[u32]) {
        for r in self.ranges.iter().filter(|r| r.picked) {
            let changed = (0..r.span.pieces).find(|p| differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)));
            if let Some(p) = changed {
                crate::picked::found(&r.shadow, r.shadow.card_piece(&r.span, p).0);
            }
        }
    }

    /// Verification mode (`VICTORY_GPU_RO_CHECK=1`): warns if any compared
    /// 64 KiB piece that changed on the card overlaps a GPU-read-only region.
    fn check_gpu_ro(&self, differs: &[u32]) {
        if !crate::shadow::gpu_ro_check() {
            return;
        }
        static WARNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        for r in self.ranges.iter().filter(|r| !r.picked && r.compared) {
            let (base, shadow_len) = r.shadow.span();
            for p in 0..r.span.pieces {
                if !differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)) {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                let at = base + lo as u64;
                let len = (hi - lo) as u64;
                if crate::shadow::overlaps_gpu_readonly(at, len) {
                    let n = WARNED.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 16 || n.is_power_of_two() {
                        tracing::warn!(
                            hit = n,
                            piece = format_args!("{at:#x}..{:#x}", at + len),
                            declared = format_args!("{:#x}..{:#x}", r.declared.0, r.declared.1),
                            shadow = format_args!("{base:#x}+{shadow_len:#x}"),
                            "VICTORY_GPU_RO_CHECK: GPU compare saw changed bytes inside a GPU-read-only region"
                        );
                    }
                }
            }
        }
    }
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    ranges: Vec<CardRange>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// With [`relay`]: the number of the send to copies in the card's memory
    /// that the submission ran behind ([`QUEUE_ORDER`]).
    sent_as: u64,
    /// With [`upcheck`]: the look at what it sent up.
    looks: Option<upcheck::Looks>,
    /// With [`send`]: the memory its sends come from.
    sends: Option<send::Memory>,
    /// Per-shadow backups held until the GPU finishes a submission whose packed upload failed.
    _fallback_uploads: Vec<ID3D12Resource>,
    /// Held through completion of the DIRECT commands consuming the copy.
    upload_slot: Option<upq::Slot>,
}

/// Payload of [`Step::Run`]: either a typed `CopyMemoryToMemoryX` copy (which
/// joins and runs GPU-only under Vulkan bypass via `VkCmd::CopyBuffer`) or an
/// opaque CPU closure.
enum RunStep {
    CopyMem { dst: u64, src: u64, len: usize },
    Closure(Box<dyn Fn() + Send>),
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory, and how
    /// the card could bring the bytes instead.
    Fill(usize, usize, usize, Option<card_steps::FillTo>),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory (typed `CopyMem` or opaque `Closure`).
    Run(RunStep),
    /// Work that writes host memory only, and the title memory it reads
    /// (from, to; empty for none).
    Host(Box<dyn Fn() + Send>, (usize, usize)),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a `Copy` or `Run` intervenes.
    Texture(std::sync::Arc<crate::texture::Staging>),
    /// Reads a CPU-written linear movie plane into a per-list upload buffer.
    Plane((usize, usize), Box<dyn Fn() + Send>),
    /// A title buffer copy that the list does on the card ([`place`]): what
    /// is done on the CPU for it.
    Placed(place::Placed),
    /// The refreshes of every member of the set, as `Step::Refresh(shadow,
    /// at, len)` for each in member order would have been
    /// (`VICTORY_REFRESH_SET`, host/sets.rs).
    RefreshSet(std::sync::Arc<sets::CopySet>),
}

impl Step {
    /// The kind of step, for the census of a submission's steps
    /// ([`lean::census`]).
    fn kind(&self) -> lean::Kind {
        match self {
            Step::Copy(..) | Step::Run(RunStep::CopyMem { .. }) => lean::Kind::Copy,
            Step::Fill(..) => lean::Kind::Fill,
            Step::Refresh(..) => lean::Kind::Refresh,
            Step::RefreshSet(_) => lean::Kind::RefreshSet,
            Step::Run(RunStep::Closure(_)) => lean::Kind::Run,
            Step::Host(..) => lean::Kind::Host,
            Step::GpuWrite(..) => lean::Kind::GpuWrite,
            Step::Texture(_) => lean::Kind::Texture,
            Step::Plane(..) => lean::Kind::Plane,
            Step::Placed(_) => lean::Kind::Placed,
        }
    }
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    framegen_camera: crate::streamline::fsr::camera::Recording,
    /// Destination, source, bytes.
    copies: Vec<Step>,
    uploads: Vec<ID3D12Resource>,
    /// Copy sources from [`HostList::upload`]'s pool: the buffer, its size
    /// class, whether it is a shared buffer. Given back to the pool when the
    /// list is reset.
    pooled: Vec<(Chunk, u64, bool)>,
    /// Standalone upload footprints kept through this list's fence (movie planes).
    plane_uploads: Vec<(Chunk, u64)>,
    /// Title textures whose upload the list's prelude records if the check at
    /// submission finds it due (`crate::texture::prelude_uploads`).
    prelude_uploads: Vec<crate::texture::PreludeUpload>,
    /// Title textures whose staging buffer the list's prelude detiles on the
    /// card before the list copies from it (`crate::gpudetile`).
    detiles: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// The pipelines and root signatures [`HostList::bind_pipeline`] kept, by address.
    bound: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// With [`refresh_spans`]: per copy (by address), the place in `copies`
    /// of the `Step::Refresh` that its later refreshes are joined into,
    /// until title memory is written, shaders are given a range of the copy
    /// or the places move.
    open: ByCopy<usize>,
    /// Ranges declared written by shaders since the list last wrote title
    /// memory (host copy, address, bytes): declaring them again would
    /// change nothing.
    gpu_written: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Ranges declared written by shaders since the open batched clamp
    /// ([`HostList::batch_opened`]).
    batch_writes: Option<crate::indirect::batch::WriteLog>,
    /// Scratch memory [`HostList::fill_scratch`] fills since the list last
    /// wrote title memory (source, bytes): its host address.
    filled: std::collections::HashMap<(usize, usize), u64, std::hash::BuildHasherDefault<AddressHash>>,
    /// Scratch memory of constant views since the list last wrote title
    /// memory, with `VICTORY_CBV_ONCE=1` (source, bytes): the buffer, its
    /// GPU address, the CPU address of its fill, and whether more than one
    /// slot shows it ([`HostList::constants_held`]).
    constants: std::collections::HashMap<(usize, usize), (ID3D12Resource, u64, usize, bool), std::hash::BuildHasherDefault<AddressHash>>,
    /// Textures whose contents the list brings up to date.
    textures: std::collections::HashSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(crate::texback::ReadBack, usize, [usize; 3])>,
    /// Title textures of the kinds copied back ([`crate::texback`]) that
    /// the list's shaders write, copied when the list closes.
    back_wanted: Vec<crate::texback::Target>,
    /// Those copies, whose texels go to title memory once the list has run.
    texture_backs: Vec<crate::texback::Back>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    budget_zeroed: bool,
    /// The indirect scratch buffer (`HostList::indirect_args`, by its
    /// interface pointer) that a clamp in this recording left readable as
    /// indirect arguments; 0 if none. It stays readable until the next
    /// clamp into it ([`HostList::indirect_state`]).
    indirect_readable: usize,
    /// Ranges `[dst, dst + len)` written on the GPU by `Step::Placed` in
    /// this recording, in order, with the destination host copy.
    placed_written: Vec<(usize, usize, std::sync::Arc<crate::shadow::Shadow>)>,
    /// Current per-recording GPU buffer `(buffer, capacity, used)` for
    /// inline placed constant snapshots ([`place`]).
    placed_cbv: Option<(ID3D12Resource, u64, u64)>,
    /// Device-local buffers of `HostList::between` left in `COPY_SOURCE` until
    /// `HostList::close` returns them to `COMMON`.
    between_uavs: Vec<(ID3D12Resource, u64)>,
    /// Device-local scratch buffers already in `COMMON`, recycled on drop.
    retired_uavs: Vec<(ID3D12Resource, u64)>,
    /// True if any `Step::Run` without an explicit destination range was deferred.
    run_touches_heap_any: bool,
    /// Explicit `(step_idx, dst, len)` entries of `Step::Run` (`CopyMemoryToMemoryX`) steps so
    /// `submit_vulkan_bypass` and `run_deferred` match each step individually (never skipping or
    /// notifying unrelated `Step::Run` steps in mixed lists).
    run_dsts: Vec<(usize, usize, usize)>,
    /// Indices into `copies` of `Step::Host` steps that read `Staging` after `Step::Texture`
    /// and therefore require flushing `batch.due` before running.
    host_needs_textures: Vec<usize>,
}

impl Deferred {
    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }

    /// The steps recorded last write title memory: what was brought up to
    /// date before them is not any more.
    fn title_written(&mut self) {
        self.refreshed.clear();
        self.gpu_written.clear();
        self.filled.clear();
        // A refresh behind the write must see what it wrote: it is a step of
        // its own.
        self.open.clear();
        self.constants.clear();
    }
    /// Clears all recorded entries while preserving heap allocations for reuse.
    fn clear(&mut self) {
        give_chunks(std::mem::take(&mut self.plane_uploads));
        give_uploads(std::mem::take(&mut self.pooled));
        // As on drop: the list's device-local scratch buffers go back to
        // the pool (`uav_pool`).
        let mut uavs = std::mem::take(&mut self.retired_uavs);
        uavs.append(&mut self.between_uavs);
        uav_pool::retire_uavs(uavs);
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
        self.copies.clear();
        self.uploads.clear();
        self.prelude_uploads.clear();
        self.upload_bytes = 0;
        self.kept.clear();
        self.bound.clear();
        self.refreshed.clear();
        self.gpu_written.clear();
        self.filled.clear();
        self.constants.clear();
        self.batch_writes = None;
        self.open.clear();
        self.textures.clear();
        self.writes.clear();
        self.backs.clear();
        self.back_wanted.clear();
        self.texture_backs.clear();
        self.budget_zeroed = false;
        self.indirect_readable = 0;
        self.framegen_camera = Default::default();
        self.detiles.clear();
        self.placed_written.clear();
        self.placed_cbv = None;
        self.run_touches_heap_any = false;
        self.run_dsts.clear();
        self.host_needs_textures.clear();
    }

    /// Brings `[address, address + len)` of `shadow`'s host copy up to date
    /// when the list is submitted, once per range until title memory is
    /// written. With `spans` ([`refresh_spans`]) a refresh of a copy that
    /// already has one since the last title write widens that step to the
    /// span of both, instead of being a step of its own.
    ///
    /// Why the result is the same: between two refreshes of a copy in one
    /// list, with no title write and no range of the copy given to shaders
    /// between them, nothing brings that copy up to date (the flushes are at
    /// title writes, at a `Step::GpuWrite` of the copy and at the end), and
    /// what is pending of it is one range already, the span of all
    /// (`Batch::add`). `front_spans`, `written_spans`, `Batch::copy_spans` and
    /// `stale_under_flights` take the same span per copy; `Batch::add` finds
    /// the span inside `ahead` exactly when every range is. Where only some
    /// are, the span is refreshed where the plain steps would have left the
    /// ranges inside alone: the same title bytes, found again. What sees
    /// more: `card_steps::elsewhere` and `card_steps::copied_read` are given
    /// the span the flush really refreshes, so they may refuse more, never
    /// less; the diagnostics of host/upcheck.rs (`reads`, `order`) see spans
    /// and may warn more.
    fn refresh(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize, spans: bool) {
        let copy = std::sync::Arc::as_ptr(shadow) as usize;
        // The same range again would find the same bytes.
        if !self.refreshed.insert((copy, address, len)) {
            return;
        }
        if spans && let Some(&place) = self.open.get(&copy) {
            // The step noted must still be this copy's refresh; anything
            // else and the place is forgotten, the range a step of its own.
            if let Some(Step::Refresh(was, at, bytes)) = self.copies.get_mut(place)
                && std::sync::Arc::ptr_eq(was, shadow)
            {
                let from = (*at).min(address);
                let to = (*at + *bytes).max(address + len);
                (*at, *bytes) = (from, to - from);
                return;
            }
            self.open.remove(&copy);
        }
        self.copies.push(Step::Refresh(shadow.clone(), address, len));
        if spans {
            self.open.insert(copy, self.copies.len() - 1);
        }
    }

    /// Shaders write `[address, address + len)` of `shadow`'s host copy:
    /// declared once until title memory is written, or every time without
    /// `once` (`VICTORY_DECLARE_ONCE=0`).
    fn gpu_write(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize, once: bool) {
        let copy = std::sync::Arc::as_ptr(shadow) as usize;
        if self.gpu_written.insert((copy, address, len)) || !once {
            self.copies.push(Step::GpuWrite(shadow.clone(), address, len));
            // The copy is brought up to date here (`Batch::flush_one`), and
            // what is refreshed of it behind is around what the shaders
            // write: a later refresh of it is a step of its own. The other
            // copies' refreshes stay pending across it, as their spans do.
            self.open.remove(&copy);
        }
    }
}

/// Whether a list's refreshes of one copy between two title writes are one
/// step, of the span of them all (`VICTORY_REFRESH_SPANS=1`; off by
/// default), as `VICTORY_REFRESH_SET` (host/sets.rs) makes one step of a
/// copy set's.
///
/// A list pushed one `Step::Refresh` for every distinct range of a copy it
/// binds (some 23,000 to 26,500 a frame among 35,000 to 46,000 steps), and
/// every walk over a submission's steps (the copies' spans, the front
/// refreshes, `run_deferred`, the card's plan, the joins) went over each,
/// where all of them take one span per copy. How many refreshes one list
/// repeats of a copy no log says: the gain is at most the refreshes' share
/// of those walks, and the census of the steps (`steps run by run_deferred`)
/// with and without the switch gives the factor. See [`Deferred::refresh`]
/// for why the copies get the same bytes.
fn refresh_spans() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_REFRESH_SPANS"))
}

impl Drop for Deferred {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.plane_uploads));
        give_uploads(std::mem::take(&mut self.pooled));
        let mut uavs = std::mem::take(&mut self.retired_uavs);
        uavs.append(&mut self.between_uavs);
        uav_pool::retire_uavs(uavs);
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}

/// Whether a queue's submissions go to the card without a wait for each
/// (`VICTORY_LATE_WAIT=1` to `3`; stage 3 by default wherever the relay is on, which it is unless `VICTORY_RELAY=0`, [`late_stage`]; off in the timing run, which
/// waits for every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in run 86 a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// With the switch a queue's submission is sent and joins a line of
/// "flights" ([`Flight`]); the thread goes on to the next one while the
/// card runs. The flights are settled together ([`Host::settle`]: one wait
/// for the card, what their shaders wrote copied back once per byte, then
/// their bottom-of-pipe writes and the fence signals behind them, in
/// order) at the next point where the title, or our own preparing, can
/// observe what they do. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a present, a
///    read-back or map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, and the title wrote a page of it since it was last
///    copied ([`stale_under_flights`]): the refresh leaves such a range
///    alone until the flight's writes are back, as it always did within a
///    submission;
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the card has run every flight (a thread of ours waits for that:
///    [`late_helper`]), or the flights hold [`late_most`] host lists.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind that flight, which is the order the wait asks for.
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    late_stage() > 0
}

/// Whether flights may be in the air that a placed copy's order or reads
/// let a submission skip waiting for ([`late`] and `card_steps::placed_any`).
/// A CPU read of title memory is only exact after [`settle_for_fence`] then.
pub(crate) fn placed_in_flight() -> bool {
    late() && card_steps::placed_any()
}

/// `VICTORY_LATE_WAIT`: 0 (off), 1, or 2 ([`late_exact`]).
fn late_stage() -> u8 {
    static STAGE: OnceLock<u8> = OnceLock::new();
    *STAGE.get_or_init(|| {
        if std::env::var_os("VICTORY_GPU_TIMING").is_some() {
            return 0;
        }
        match std::env::var("VICTORY_LATE_WAIT").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            // The relay alone: on top of stage 3.
            Err(_) if crate::shadow::relay() => 3,
            _ => 0,
        }
    })
}

/// Stage 2 of [`late`] (`VICTORY_LATE_WAIT=2`): point 3 of its list is no
/// longer a point. Where the title wrote a page that lies in a range a
/// flight's shaders may write, the bytes the title changed are found (the
/// page as it is now against what the copy held when the flight was
/// prepared) and put into the copy, and only those: what the flight's
/// shaders write beside them stays (`Shadow::merge_under_writes`). The
/// flights are settled for it only where that cannot be done: memory that
/// is not write-watched, or a copy in the card's memory with more changed
/// runs than a submission should send up one by one.
///
/// In run 92 (stage 1) this point settled the flights five times a frame
/// of twelve, each time with the card's work still to wait for: 172 ms a
/// frame of waiting were left of 200.
///
/// What differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
fn late_exact() -> bool {
    late_stage() > 1
}

/// Stage 3 of [`late`] (`VICTORY_LATE_WAIT=3`: stage 2, and the present is
/// no longer a point where flights are settled). The copy to the back
/// buffer is sent as a flight of its own (`Host::execute_own`, a list of
/// its own for each present in the air) and the swap chain is told to
/// present behind it; the queue's call returns, and the card finishes the
/// frame while the title records the next one. What the title is told
/// about the frame (bottom-of-pipe writes, fences) is told when the card
/// has run it, by the settling thread.
///
/// What is left out with it: the look whether the presented frame is black
/// (diagnostics; it reads the frame back at once). A frame that is saved
/// or listed is presented the old way. Once every second and a half a
/// submission settles the flights all the same, for the sweep that lets
/// idle host objects go (it needs nothing in the air).
pub(crate) fn late_free_present() -> bool {
    late_stage() > 2
}

/// The sweep of [`late_free_present`] goes on with flights in the air
/// (`VICTORY_SWEEP_AHEAD=1`; off by default): no settle every second and a
/// half to make a moment with nothing in the air for it.
///
/// That settle stood the submitting thread until the card had run all it
/// was given.
///
/// Why it holds: each part of the sweep lets go only of what no list holds
/// (a list in the air keeps what it names until it is settled and reset)
/// and drops it by [`retire`], which waits for the submissions running.
/// With `VICTORY_UPCOPY_CHECK=1` the settle stays: its look needs the card
/// at rest.
fn sweep_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP_AHEAD").is_some_and(|v| v == "1"))
}

/// The relay's first stage (`VICTORY_RELAY=1`; the relay is on by default, at its second stage, [`relay_exact`]; it turns
/// [`late`] on at stage 3 unless `VICTORY_LATE_WAIT` says another stage,
/// and is off with it, in the timing run and with kept snapshots).
///
/// With [`late`] alone every settle does three things on the thread that
/// holds the submission lock: it waits for everything in the air, copies
/// back with the card standing, and only then goes on preparing. The frame
/// stays a relay: the card works about 242 ms of it and one thread
/// prepares, waits and copies back for about 220.
///
/// With the switch a thread of its own ([`relay_worker`]) lands flights as
/// soon as the card has run them, in the order they were sent and without
/// the submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. [`Host::settle`] no longer settles anything: it waits until
/// that thread has landed everything in the air, at the same points as
/// before (the list in [`late`]), so whoever can observe title memory, a
/// fence or a present still does so only after the flights before it are
/// merged.
///
/// What makes that safe is in `crate::shadow::relay` (ranges counted per
/// flight; a merge that never stores into memory the card may be writing;
/// sends to card copies numbered) and here: flights land in the order of
/// [`LINE`] by one thread, so a later flight's results never reach title
/// memory before an earlier flight's; the compare on the card stores the
/// hash it made, so each flight's compare flags exactly what changed since
/// the compare before it, however late the pieces are fetched; the fetch
/// goes to the queue under [`QUEUE_ORDER`], which says which sends of
/// title bytes the card had received when it ran.
pub(crate) fn relay() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| late_stage() > 0 && crate::shadow::relay())
}

/// The relay's second stage (`VICTORY_RELAY=2`): a submission that reads
/// title memory a flight's shaders may write (a title buffer copy, a fill
/// of upload memory, a texture) waits only until the flights that declared
/// that memory have landed, not for everything in the air; and at
/// [`late_most`] lists in the air it waits until there are fewer. At `1`
/// both wait for everything.
fn relay_exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Stage 2 unless `VICTORY_RELAY=1` asks for the first one (the default
    // since the walls of the first room were found drawn in every run with
    // this set and in fewer than half without it).
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_RELAY").is_none_or(|v| v == "2"))
}

/// Whether the pieces the relay fetches from the card's memory come over the
/// card's copy queue (`VICTORY_RELAY_COPY=1`) and not over the queue that
/// draws.
///
/// On the drawing queue a fetch runs behind whatever was sent meanwhile,
/// and with the relay that is most of a frame: the thread that lands flights
/// stood 48 ms of a 120 ms frame waiting for seven fetches of 94 MB in all,
/// a few milliseconds of copying, and everything that waits for a landing
/// (the title's fences, reads of memory flights may write) waited with it.
///
/// What changes: the fetch runs when its flights are done and beside later
/// submissions, so of the sends of title bytes it is only known to have run
/// behind those its own flights ran behind (`CardPlan::sent_as`). Bytes sent
/// later are left out of the merge (`Shadow::card_merge_relay`): they are
/// the title's, newer than what the flights wrote. A later flight's bytes
/// may be in what is fetched, as before.
fn relay_copy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RELAY_COPY").is_some_and(|v| v == "1"))
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`relay`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`relay`]): who waits for that looks
/// again.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`relay`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`relay`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Waits for landings given up with the line empty ([`relay_wait`]), since
/// the start.
static RELAY_IDLE_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Of the line's things in order (a flight: the value signalled on the
/// host's fence behind it; a write or a signal behind a flight: `None`):
/// how many, from the front, can be landed when the card has reached
/// `completed`: everything ahead of the first flight it has not run. A
/// later flight never lands before an earlier one, and what follows a
/// flight (its bottom-of-pipe writes, signals) never before the flight.
fn landable(line: &[Option<u64>], completed: u64) -> usize {
    line.iter().position(|f| f.is_some_and(|f| f > completed)).unwrap_or(line.len())
}

/// For one plan of copies in the card's memory, with [`relay`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range, in order: all
/// of them flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
#[cfg(test)]
fn flagged_pieces(flags: &[(usize, u32, bool)]) -> Vec<(usize, u32)> {
    let mut pieces: Vec<(usize, u32)> = flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect();
    pieces.sort_unstable();
    pieces.dedup();
    pieces
}

struct FlaggedSpan {
    copy: usize,
    id: u64,
    first: u32,
    pieces: u32,
    at: u32,
    compared: bool,
}

fn collect_flagged_range(
    out: &mut Vec<(usize, u32)>,
    span: FlaggedSpan,
    differs: &[u32],
    suspects: Option<&torn::Suspects>,
) {
    if !span.compared {
        out.extend((0..span.pieces).map(|p| (span.copy, span.first + p)));
        return;
    }
    let start = span.at as usize;
    let count = span.pieces as usize;
    if start + count <= differs.len() {
        let slice = &differs[start..start + count];
        match suspects.filter(|s| !s.is_empty()) {
            None => {
                for (p, &d) in slice.iter().enumerate() {
                    if torn::flagged(d) {
                        out.push((span.copy, span.first + p as u32));
                    }
                }
            }
            Some(s) => {
                for (p, &d) in slice.iter().enumerate() {
                    if s.wanted((span.id, span.first + p as u32), torn::flagged(d)) {
                        out.push((span.copy, span.first + p as u32));
                    }
                }
            }
        }
        return;
    }
    for p in 0..span.pieces {
        let flagged = differs.get((span.at + p) as usize).is_none_or(|&d| torn::flagged(d));
        let wanted = suspects.map_or(flagged, |s| s.wanted((span.id, span.first + p), flagged));
        if wanted {
            out.push((span.copy, span.first + p));
        }
    }
}

fn flagged_in_range(fetched: &[(usize, u32)], copy: usize, first: u32, pieces: u32) -> &[(usize, u32)] {
    if fetched.is_empty() || pieces == 0 {
        return &[];
    }
    let end = first.saturating_add(pieces);
    let lo = fetched.partition_point(|&(c, p)| c < copy || (c == copy && p < first));
    let mut hi = lo;
    while hi < fetched.len() && fetched[hi].0 == copy && fetched[hi].1 < end {
        hi += 1;
    }
    &fetched[lo..hi]
}

#[cfg(test)]
mod relay_tests {
    use super::{flagged_pieces, landable};

    /// Two flights and what follows each: nothing of the second lands
    /// before the card has run it, and nothing behind a flight lands
    /// before the flight.
    #[test]
    fn flights_land_in_the_order_they_were_sent() {
        // Flight (fence 5), its write, a signal, flight (fence 6), its write.
        let line = [Some(5), None, None, Some(6), None];
        assert_eq!(landable(&line, 4), 0);
        assert_eq!(landable(&line, 5), 3);
        assert_eq!(landable(&line, 6), 5);
        assert_eq!(landable(&line, u64::MAX), 5);
        // Signals with no flight ahead land at once; behind one they wait.
        assert_eq!(landable(&[None, None], 0), 2);
        assert_eq!(landable(&[None, Some(9), None], 8), 1);
        assert_eq!(landable(&[], 3), 0);
        // After the first three landed, the rest when its turn comes.
        assert_eq!(landable(&line[3..], 5), 0);
        assert_eq!(landable(&line[3..], 6), 2);
    }

    /// A piece flagged under one range of a plan is fetched under every
    /// range that holds a part of it; pieces of other copies are not.
    #[test]
    fn a_piece_flagged_under_one_range_is_fetched_under_all() {
        let (a, b) = (0x1000usize, 0x2000usize);
        // Copy a: piece 3 under two ranges, flagged under the first only;
        // piece 4 not flagged; copy b: piece 3 not flagged, piece 9 flagged.
        let flags = [(a, 3, true), (a, 4, false), (a, 3, false), (b, 3, false), (b, 9, true)];
        let fetch = flagged_pieces(&flags);
        assert!(fetch.contains(&(a, 3)));
        assert!(!fetch.contains(&(a, 4)));
        assert!(!fetch.contains(&(b, 3)));
        assert!(fetch.contains(&(b, 9)));
        assert_eq!(fetch.len(), 2);
    }

    #[test]
    fn collect_flagged_range_and_slice_lookup_match_flagged_pieces() {
        let (a, b) = (0x1000usize, 0x2000usize);
        let differs = [0u32, 1, 0, 3, 2, 1, 0];
        let mut collected = Vec::new();
        super::collect_flagged_range(
            &mut collected,
            super::FlaggedSpan { copy: a, id: 1, first: 10, pieces: 4, at: 0, compared: true },
            &differs,
            None,
        );
        super::collect_flagged_range(
            &mut collected,
            super::FlaggedSpan { copy: a, id: 1, first: 11, pieces: 3, at: 4, compared: true },
            &differs,
            None,
        );
        super::collect_flagged_range(
            &mut collected,
            super::FlaggedSpan { copy: b, id: 2, first: 0, pieces: 2, at: 99, compared: false },
            &differs,
            None,
        );
        collected.sort_unstable();
        collected.dedup();
        assert_eq!(collected, vec![(a, 11), (a, 12), (a, 13), (b, 0), (b, 1)]);
        assert_eq!(super::flagged_in_range(&collected, a, 10, 3), &[(a, 11), (a, 12)]);
        assert_eq!(super::flagged_in_range(&collected, a, 14, 5), &[]);
        assert_eq!(super::flagged_in_range(&collected, b, 0, 2), &[(b, 0), (b, 1)]);
    }
}

/// The most host lists in the air before the flights are settled
/// (`VICTORY_LATE_WAIT_LISTS`, 256; `=128` is the value before: with the
/// relay it stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, runs 158, 159 and 162;
/// 32 settled the flights three times a
/// frame in run 92 and 64 still 1.3-1.7 times in run 99, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before (run 45).
fn late_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_LATE_WAIT_LISTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256).max(1)
    })
}

/// Whether a submission with bottom-of-pipe writes may fly
/// (`VICTORY_LATE_WAIT_WRITES=0`: it is settled as soon as it is sent, so
/// the title is told at once, as before; for telling a title that polls
/// such a value from one that does not).
fn late_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LATE_WAIT_WRITES").is_none_or(|v| v != "0"))
}

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Its number among the submissions started.
    number: u64,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// What was taken off it to be done on the card.
    own: Option<card_steps::Taken>,
    /// Title-memory ranges written when its shader textures are copied back.
    texture_back_ranges: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Published ([`split_send`]): what the thread that sends it does.
    handoff: Option<Box<Handoff>>,
    /// With `VICTORY_IMAGE=1`: what the image holds until the submission has
    /// landed (not published: the prelude is recorded and executed already, or
    /// is left by the send thread, which records it).
    image: Option<Imaged>,
}

/// What the image holds for a flight: what its prelude and gather made, or
/// the place the send thread leaves it in once it has recorded them.
// A `Done` is far larger than a `Later`; boxing it would add an allocation per
// flight, so it stays inline (as `Late::Run` does with its flight).
#[allow(clippy::large_enum_variant)]
enum Imaged {
    Done(image::Done),
    Later(image::Later),
}

impl Imaged {
    /// Turns a `Later` in `slot` into its `Done`, or into nothing when the send
    /// thread recorded nothing. Called only once the flight's fence is
    /// reached: its job fills the place before it signals. A slot that is
    /// resolved already stays as it is, so a second call changes nothing.
    fn resolve(slot: &mut Option<Imaged>) {
        let Some(Imaged::Later(later)) = slot else {
            return;
        };
        let done = later.lock().unwrap_or_else(|e| e.into_inner()).take();
        *slot = done.map(Imaged::Done);
    }
}

/// Whether the descriptor slots a published submission's steps on the card
/// fill ([`card_steps::Slots`]) are written by [`sender`], not by the line's
/// thread (opt-in with `VICTORY_OFF_LINE=1`, and only with [`split_send`];
/// unset: written on the line's thread, exactly as before; `VICTORY_AB` can
/// switch it in diagnostics builds).
///
/// Ported from Biskwit/VIctory-reloaded (commit 821867c, "perf(host): the
/// card steps' slots and list closes off the line", GPL-3.0-or-later), where
/// it is on by default with the split. Only its slots half is here: its
/// other half closed host lists when they are reset instead of when one is
/// taken for a title's list, and this tree already leaves those lists open
/// for the title's next reset (`HostList::leave_open`). Its diagnostics
/// count of slot records (`VICTORY_SLOT_ORDER_COUNT`) is left out too.
///
/// Why: there the line's thread was 37 of a 39 ms frame (split-now-tl-3),
/// 1.9 ms of it these slots (11,000 a frame, 7 ms on all threads), while the
/// sender was idle 30 ms; frames came out about 1.7 ms shorter
/// (split-now-off2-1..3, i9-12900K + RTX 4090).
///
/// The slots, published: the sender writes them after the submission's
/// heaps' records and before its lists go to the queue, in the order
/// submissions were published, as the slots that wait for textures.
/// - Nothing of the preparing reads host heap slots (what a draw reads
///   through a table it made itself, when recorded), so the next
///   submission's preparing does not wait for them.
/// - Records the title copied before the submission are made first, and
///   the slot after them, as the card's fill comes after them on the
///   console. (Before, the line's thread wrote the slot first and the
///   records' round after it.) In Biskwit's cell, no slot such a step fills
///   had its title record changed at all (counted, split-now-cnt-1): the
///   order changed nothing there.
/// - The title writes such a slot again only once the submission ran (its
///   fence), so no later record of its is written over.
/// - A slot two submissions fill is written in their order: both by the
///   sender, or the later one by the line's thread once every published
///   one was sent ([`wait_sent`]).
pub(crate) fn off_line() -> bool {
    crate::asked_for!("VICTORY_OFF_LINE") && split_send()
}

/// Whether a submission's preparing and its sending are done by two threads
/// in a row (opt-in with `VICTORY_SUBMIT_SPLIT=1`; unset or anything else:
/// one thread does both, exactly as before): the line's thread prepares the
/// next submission while [`sender`] sends this one. Only with the relay's
/// second stage, its fetches on the copy queue and the sends taken at
/// preparing (`relay_exact`, `relay_copy` = `VICTORY_RELAY_COPY=1`,
/// `send::own`); without any of those the switch does nothing. The copy
/// queue must really be there ([`Host::relay_copying`]): if the card gave
/// none, the fetches go to the drawing queue, and one of those takes every
/// flight in the line as given to the queue already (`line().target`,
/// [`QUEUE_ORDER`]), which a published one is not until it is sent.
///
/// Ported from Biskwit/VIctory-reloaded (commit d5bd9d8, "perf(host): prepare
/// a submission while one is sent", GPL-3.0-or-later), where it is on by
/// default; here it is off until measured on more machines. It was also
/// carried, off by default, in Keel62155/VIctoryUnified.
///
/// One thread did both, 45 of a 47 ms frame (timeline split-tl-1), some 7 ms
/// of it after the submission was prepared: the lists that send to copies
/// in the card's memory and the compare, the wait for the heaps' records,
/// the slots that wait for textures, the lists' sending. Nothing of the next
/// submission's preparing needs those.
///
/// The line's thread prepares as before, takes what goes up to copies in the
/// card's memory (`card_take`, numbered in the queue's order) and puts the
/// placed copies' bytes into their references. Then it *publishes* the
/// submission under the submission lock: its fence value, and its flight,
/// bottom-of-pipe writes and declared ranges in [`LINE`]; the rest goes to
/// [`SENDS`]. The sender takes them in that order, records what was taken
/// (`card_record`), gives the flight its compare plan, waits for the heaps'
/// records, sends the lists and signals the fence value.
///
/// What the next submission's preparing may assume of a published one:
/// - It is in the air. Whatever asks what flights write (the line's ranges,
///   the copies done on the card, bottom-of-pipe writes, `writes_pending`)
///   sees it, so the next one waits for it to land where it would have, or
///   has the card read behind it. Such a wait ends: the relay lands it once
///   the card reached its fence, and the sender needs nothing the waiter
///   holds (below).
/// - Its CPU work is done: title memory its steps wrote, its declared ranges
///   and snapshots, its bytes for copies in the card's memory (taken, so the
///   next one's refreshes of those CPU sides do not reach it), its placed
///   copies' references.
/// - Not done: nothing of it is on the queue, its compare plan is not made
///   (only [`Host::relay_land`] reads it, once the card ran it), its slots
///   that wait for textures are not made, nor (with [`off_line`]) the slots
///   its steps on the card fill.
///
/// Order: no submission of ours goes to the queue ahead of a published one.
/// Every other one (waited for, the present's copy) first waits, under the
/// submission lock, until every one published was sent ([`wait_sent`]), and
/// gets a higher fence value. The relay's fetches go to the copy queue and
/// know their order from their plans' numbers, not from the drawing queue.
///
/// Locks: the sender never takes the submission lock nor waits for the
/// line's thread, only for landings of flights it sent (`card_results_low`)
/// and for the heaps' records' thread. So a holder of the submission lock
/// may wait for published flights to land (a title's thread at a blocking
/// fence wait, a submission that is waited for, the line's thread).
///
/// A published submission is sent or the host fails: the sender alone takes
/// from [`SENDS`] and does every one; a failed send or signal, a lost card or
/// a panic on it is [`fail`], as on the one thread before.
fn split_send() -> bool {
    // With `VICTORY_AB` naming it (diagnostics builds) it goes on and off
    // while the title runs; a submission sent here first waits for those
    // published ([`wait_sent`]).
    // The copy queue is asked for last: only a run with the switch on makes
    // it here, before the first submission is published, and the answer
    // stays (the thread that lands flights takes the same one).
    crate::asked_for!("VICTORY_SUBMIT_SPLIT")
        && relay_exact()
        && relay_copy()
        && send::own()
        && host_made().is_some_and(|host| host.relay_copying().is_some())
}

/// The two lists of a plan for copies in the card's memory, taken before the
/// plan takes anything else ([`Host::card_lists`]): the one that sends what
/// changed on the copies' CPU sides, and the one that compares what the
/// submission's shaders may write. A plan with both in hand cannot fail for want
/// of a list.
struct CardLists {
    sync: Prelude,
    check: Prelude,
}

/// What [`Host::submit`] took for copies in the card's memory, for
/// [`Host::card_record`].
struct CardTake {
    /// The plan's two lists, from the pools or made.
    lists: CardLists,
    declared: Vec<Declared>,
    looked: Vec<crate::picked::Range>,
    sent_as: u64,
    dirty: Vec<(std::sync::Arc<crate::shadow::Shadow>, std::sync::Arc<Vec<(usize, usize)>>)>,
    whole: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    own: Option<send::Own>,
}

/// A published submission ([`split_send`]), for [`sender`].
struct Handoff {
    /// Its number among the submissions started, and its fence value.
    number: u64,
    fence: u64,
    lists: Vec<Option<ID3D12CommandList>>,
    /// Where each run's lists begin in `lists`, and the runs at which
    /// another part begins.
    firsts: Vec<usize>,
    parts: Vec<usize>,
    take: Option<CardTake>,
    flown: bool,
    heaps: crate::descriptor::SyncedHeaps,
    /// The slots its steps on the card fill ([`off_line`]).
    slots: Option<card_steps::Slots>,
    /// With `VICTORY_IMAGE=1`: what the image took for it under the
    /// submission lock (the capture is enqueued); the sender records the
    /// prelude and the gather ([`image::record`]).
    image: Option<image::Take>,
}

// SAFETY: D3D12 objects are free-threaded; a handoff is touched by the
// thread that publishes it and then by the sender alone.
unsafe impl Send for Handoff {}

/// With [`split_send`]: the submissions published and not taken by [`sender`]
/// yet, oldest first; how many were published, and how many sent.
static SENDS: Mutex<(std::collections::VecDeque<Box<Handoff>>, u64, u64)> =
    Mutex::new((std::collections::VecDeque::new(), 0, 0));
static SENDS_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Since the last frame-rate line, of [`sender`]: submissions sent,
/// microseconds it worked, of them waiting for landings; microseconds other
/// submissions waited for it ([`wait_sent`]).
static SEND_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A submission is published ([`split_send`]): the sender sends it.
fn publish(handoff: Box<Handoff>) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        // (Not "victory-send": that is our send thread's, `send_thread`.)
        if let Err(e) = std::thread::Builder::new().name("victory-send-split".into()).spawn(sender) {
            fail(format_args!("no thread to send prepared submissions (VICTORY_SUBMIT_SPLIT): {e}"));
        }
        tracing::info!("submissions are sent by a thread of their own, the next one prepared meanwhile (VICTORY_SUBMIT_SPLIT)");
    });
    EVER_PUBLISHED.store(true, Ordering::Relaxed);
    let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
    sends.0.push_back(handoff);
    sends.1 += 1;
    drop(sends);
    SENDS_MOVED.notify_all();
}

/// Whether anything was ever published ([`publish`]); until then
/// [`wait_sent`] has nothing to wait for and does not take [`SENDS`], so a run
/// without `VICTORY_SUBMIT_SPLIT` never touches it.
static EVER_PUBLISHED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Waits until [`sender`] has sent every submission published so far.
fn wait_sent() {
    // (Set by the thread that publishes, under the submission lock, which
    // every caller of this holds: never missed by one that must wait.)
    if !EVER_PUBLISHED.load(Ordering::Relaxed) {
        return;
    }
    let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
    if sends.1 == sends.2 {
        return;
    }
    let waiting = std::time::Instant::now();
    let _waiting = crate::timeline::span("waiting for published submissions to be sent");
    while sends.1 != sends.2 {
        sends = SENDS_MOVED.wait(sends).unwrap_or_else(|e| e.into_inner());
    }
    SEND_STATS[3].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// The thread that sends published submissions ([`split_send`]), in order.
fn sender() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
    // SAFETY: this thread's own priority.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
    crate::cores::keep_on_fast_cores("victory-send-split");
    // It does work the line of the title's submissions waits for.
    crate::queue::no_drain_here();
    let Some(host) = host() else {
        return;
    };
    let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        loop {
            let handoff = {
                let mut sends = SENDS.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(handoff) = sends.0.pop_front() {
                        break handoff;
                    }
                    sends = SENDS_MOVED.wait(sends).unwrap_or_else(|e| e.into_inner());
                }
            };
            host.send_published(*handoff);
            SENDS.lock().unwrap_or_else(|e| e.into_inner()).2 += 1;
            SENDS_MOVED.notify_all();
        }
    }));
    if ended.is_err() {
        // Nothing published would ever be sent, nor land.
        fail(format_args!("the thread that sends prepared submissions panicked (VICTORY_SUBMIT_SPLIT)"));
    }
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
struct Flight {
    number: u64,
    /// The value signalled on the host's fence behind it.
    fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// The list of ours that ran ahead of them ([`card_steps`]).
    own: Option<card_steps::Taken>,
    texture_back_ranges: Vec<(usize, usize)>,
    /// With `VICTORY_IMAGE=1`: what the image holds until the flight lands
    /// ([`image::land`], [`image::done`]); resolved ([`Imaged::resolve`])
    /// before either.
    image: Option<Imaged>,
}

#[cfg(test)]
mod imaged_tests {
    use super::*;

    /// A `Later` gives its `Done` once however often it is resolved, and a
    /// `Later` nothing was left in gives nothing.
    #[test]
    fn a_later_resolved_twice_gives_its_done_once() {
        let later: image::Later = std::sync::Arc::new(std::sync::Mutex::new(Some(image::Done::empty())));
        let mut slot = Some(Imaged::Later(later.clone()));
        Imaged::resolve(&mut slot);
        assert!(matches!(slot, Some(Imaged::Done(_))));
        Imaged::resolve(&mut slot);
        assert!(matches!(slot, Some(Imaged::Done(_))));
        assert!(later.lock().unwrap().is_none(), "the place was emptied once");
        let mut empty = Some(Imaged::Later(later));
        Imaged::resolve(&mut empty);
        assert!(empty.is_none());
        Imaged::resolve(&mut empty);
        assert!(empty.is_none());
    }
}

/// One thing in the line of what waits for the card, in order.
// A flight is far larger than the other variants; boxing it would add an
// allocation per flight on the submission path, so it stays inline.
#[allow(clippy::large_enum_variant)]
enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what, bytes.
    Write(usize, crate::queue::Written, usize),
    /// A fence signalled behind the flights before it. The line holds a
    /// reference to the fence: the title may release it before the signal.
    Signal(crate::fence::FenceRef, u64),
}

struct Line {
    line: Vec<Late>,
    /// The title memory the flights' shaders and texture readbacks may write
    /// (address, end), in order and joined.
    written: Vec<(usize, usize)>,
    /// `written`, with big card copies' parts only where written lately
    /// ([`lazy::narrow`]; empty when that is off): what steps wait for.
    narrow: Vec<(usize, usize)>,
    /// Host lists in the flights.
    lists: usize,
    /// The value signalled on the host's fence behind the last flight.
    target: u64,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of settled flights, reset and given back outside the
    /// submission lock ([`land`]: a settle may run under a caller's own
    /// locks).
    landed: Vec<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`relay`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
    /// With [`card_steps`]: what the flights being landed write.
    landing: Vec<card_steps::Writer>,
    /// With [`relay`]: things of the line landed so far, and how many the
    /// landing under way took ([`settle_unlocked`]).
    landed_items: u64,
    taking: u64,
}

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

static LINE: Mutex<Line> = Mutex::new(Line {
    line: Vec::new(),
    written: Vec::new(),
    narrow: Vec::new(),
    lists: 0,
    target: 0,
    settling: false,
    poke: false,
    landed: Vec::new(),
    in_hand: Vec::new(),
    landing: Vec::new(),
    landed_items: 0,
    taking: 0,
});
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

impl Line {
    /// What steps of a submission wait for (or are done on the card for):
    /// `written`, or with [`lazy::narrow`] its narrowed form.
    fn blocking(&self) -> &Vec<(usize, usize)> {
        if lazy::narrow() { &self.narrow } else { &self.written }
    }

    /// A flight's declared writes and texture read-backs join `written` (and
    /// `narrow`).
    fn joined(&mut self, back: &[Declared], textures: &[(usize, usize)]) {
        join_ranges(&mut self.written, back.iter().flat_map(|(_, r)| r.iter().copied()).chain(textures.iter().copied()));
        if lazy::narrow() {
            let mut more: Vec<(usize, usize)> = textures.to_vec();
            for (shadow, ranges) in back {
                if lazy::on(shadow) {
                    for &(from, to) in ranges {
                        lazy::hot_within(shadow, from, to, &mut more);
                    }
                } else {
                    more.extend(ranges.iter().copied());
                }
            }
            join_ranges(&mut self.narrow, more);
        }
    }
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
pub(crate) const WHY_SYNC: usize = 2;
const WHY_CARD_DONE: usize = 3;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_RUN: usize = 7;
const WHY_MOST: usize = 8;
const WHY_WRITES: usize = 9;
const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..); flights settled;
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, a texture); page remaps that waited for
/// flights which may write the pages ([`land_before_remap`]); joined
/// submissions cut before a part that waits for flights ([`cut_waiting`]).
static LATE_STATS: [std::sync::atomic::AtomicU64; 20] = [const { std::sync::atomic::AtomicU64::new(0) }; 20];

/// `VICTORY_WAIT_SPLIT=1`: stats only, read once. Splits the waits for
/// landings over title memory read or changed by whether the card had
/// already run every flight when the wait began (what is left is the relay
/// thread landing them) or flights were still on the card (the wait is the
/// card finishing them).
fn wait_split() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_SPLIT").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, for [`wait_split`]: waits begun after the
/// card had run every flight; their microseconds; waits begun with flights
/// still on the card; their microseconds; the sum over waits of the flights
/// in the line when the wait began.
static WAIT_SPLIT: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// The kinds of read that make a submission wait for the card ([`READ_WAITED`]): the places
/// a `WHY_READ` settle can come from, in the order [`late_blocked`] tries them.
const READ_BUFFER_COPY: usize = 0;
const READ_COPY_PLACED: usize = 1;
const READ_FILL: usize = 2;
const READ_TEXTURE: usize = 3;
const READ_PLANE: usize = 4;
const READ_KINDS: [&str; 5] = [
    "a buffer copy's memory",
    "a buffer copy at its place",
    "a fill of upload memory",
    "a texture's memory",
    "a movie plane",
];

/// Since the last frame-rate line: microseconds of `title memory read` waits, by what was read.
///
/// `LATE_STATS[13..]` counts how often each kind blocks a submission —about once a frame —while the wait they cause
/// is 226-249 ms a frame, so the count says nothing about which kind owns the time. This does.
static READ_WAITED: [std::sync::atomic::AtomicU64; READ_KINDS.len()] =
    [const { std::sync::atomic::AtomicU64::new(0) }; READ_KINDS.len()];

thread_local! {
    /// Which kind of read the next `WHY_READ` settle is for; set by [`late_blocked`].
    static READ_KIND: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges.iter() {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    *ranges = out;
}

/// Whether anything is in the air.
fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures) and
/// runs steps of ours that may read or write it anywhere; what the
/// flights' shaders write is not there yet.
fn late_blocked(runs: &[&HostList]) -> Option<usize> {
    let (written, copies) = {
        let line = line();
        if line.blocking().is_empty() {
            return None;
        }
        (line.blocking().clone(), card_steps::copies(&line))
    };
    blocked_by(&written, runs, true).or_else(|| card_steps::copied_read(&copies, runs).then_some(WHY_READ))
}

/// Whether a small fill of upload memory, or copy of a title buffer, goes on without waiting for
/// flights when the title itself wrote the memory since they were given it
/// (`VICTORY_FILL_TITLE=1`; off by default).
///
/// The title's 174 MB heap is declared written as a whole (a root view has
/// no size), and the title keeps a ring of constants in it: one fill of 480
/// bytes a frame, at a new place each time, waited for every flight's
/// copy-back, some 30 ms of a 130 ms frame (run blame1: 38 of the 40 waits
/// named). The title writes those bytes just before the draw that reads
/// them, which takes the block's guard off ([`crate::watch::written_since_taken`]).
///
/// Or no shader's write went into that page in the last 600 frames
/// ([`crate::watch::landed_lately`]): the first alone left two thirds of
/// the wait, for constants at the end of a 64 KiB page that the title wrote
/// before the page was taken.
///
/// What can go wrong: a constant a flight's shader really writes, in a
/// block that the title (or an earlier flight's copy-back) also wrote, or
/// for the first time, is read as it was before that flight.
fn fill_is_titles(src: usize, len: usize) -> bool {
    const SMALL: usize = 64 << 10;
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var_os("VICTORY_FILL_TITLE").is_some_and(|v| v == "1"));
    on && len <= SMALL && (crate::watch::written_since_taken(src, len) || !crate::watch::landed_lately(src, len, 600))
}

/// Diagnostics: the waits for flights, by what waited, why it was not done
/// on the card ([`card_steps`]), its bytes, and the declared write it lies
/// in (start, bytes).
#[cfg(feature = "diagnostics")]
type Blamed = (&'static str, &'static str, usize, usize, usize);
/// How often and how long, and the address the last one read.
#[cfg(feature = "diagnostics")]
static BLAME: Mutex<Option<std::collections::HashMap<Blamed, (u64, u64, usize)>>> = Mutex::new(None);
/// What the wait that comes next is for, and why not on the card.
#[cfg(feature = "diagnostics")]
static BLAMED: Mutex<(Option<(Blamed, usize)>, &'static str)> = Mutex::new((None, ""));

/// Diagnostics: shader writes declared over a megabyte or more: the range
/// (from, to) and what declares it ([`wide_write`]): how often, and its
/// shaders.
#[cfg(feature = "diagnostics")]
static WIDE_WRITES: Mutex<Option<std::collections::HashMap<(usize, usize, usize), (u64, String)>>> = Mutex::new(None);

/// Diagnostics: a draw or dispatch declares that it writes `len` bytes at
/// `address`, through a root view of `pipeline`, a view in a table (0) or a
/// raw address (1).
#[cfg(feature = "diagnostics")]
pub(crate) fn wide_write(address: u64, len: u64, pipeline: usize) {
    if len < 1 << 20 {
        return;
    }
    let mut all = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let e = all
        .get_or_insert_with(Default::default)
        .entry((address as usize, (address + len) as usize, pipeline))
        .or_insert_with(|| {
            let shaders = match pipeline {
                0 => "a view in a table".into(),
                1 => "a raw address".into(),
                p => crate::pipeline::host_pipeline(p as crate::object::This).map_or_else(String::new, |p| {
                    p.stages.iter().map(|s| s.shader.hash.to_string()).collect::<Vec<_>>().join("+")
                }),
            };
            (0, shaders)
        });
    e.0 += 1;
}

#[cfg(feature = "diagnostics")]
fn blame(kind: &'static str, written: &[(usize, usize)], at: usize, len: usize) {
    let i = written.partition_point(|r| r.1 <= at);
    let (from, to) = written.get(i).copied().unwrap_or((0, 0));
    let mut blamed = BLAMED.lock().unwrap_or_else(|e| e.into_inner());
    let why = blamed.1;
    blamed.0 = Some(((kind, why, len, from, to - from), at));
}

/// Why [`card_steps`] left the submission to the wait that comes next.
#[cfg(feature = "diagnostics")]
fn refused(why: &'static str) {
    *BLAMED.lock().unwrap_or_else(|e| e.into_inner()) = (None, why);
}

/// The wait that comes next is for these ranges ([`stale_under_flights`]).
#[cfg(feature = "diagnostics")]
fn blame_stale(stale: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]) {
    if let Some((shadow, from, _)) = stale.first() {
        let (start, len) = shadow.span();
        let key = ("title memory changed under shader writes", crate::shadow::stale_why(), 0, start as usize, len as usize);
        BLAMED.lock().unwrap_or_else(|e| e.into_inner()).0 = Some((key, *from));
    }
}

/// The wait for what [`blame`] last named, or a wait of another reason than
/// title memory read, took `us`.
#[cfg(feature = "diagnostics")]
fn blamed(why: usize, us: u64) {
    let (named, refused) = std::mem::take(&mut *BLAMED.lock().unwrap_or_else(|e| e.into_inner()));
    let (key, at) = match (why, named) {
        (WHY_READ | WHY_STALE, Some(named)) => named,
        (WHY_READ, None) => (("a host copy of what a copy done on the card wrote", refused, 0, 0, 0), 0),
        _ => {
            let kind = match why {
                WHY_SYNC => "a synchronous submission, a present or the sweep",
                WHY_VALUE => "a memory value",
                WHY_STALE => "title memory changed under shader writes",
                WHY_RUN => "a step of ours",
                WHY_MOST => "lists in the air",
                WHY_FENCE => "a blocking fence wait",
                _ => "another reason",
            };
            ((kind, "", 0, 0, 0), 0)
        }
    };
    let mut all = BLAME.lock().unwrap_or_else(|e| e.into_inner());
    let e = all.get_or_insert_with(Default::default).entry(key).or_default();
    *e = (e.0 + 1, e.1 + us, at);
}

/// For the frame-rate line: the five that waited longest.
#[cfg(feature = "diagnostics")]
fn log_blame(frames: f64) {
    let all = BLAME.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let wide = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut all: Vec<_> = all.into_iter().collect();
    all.sort_unstable_by_key(|(_, (_, us, _))| std::cmp::Reverse(*us));
    for ((kind, why, len, from, size), (n, us, at)) in all.into_iter().take(5) {
        // The passes that declare it written, the ones that do so most.
        let mut passes: std::collections::BTreeMap<&str, u64> = std::collections::BTreeMap::new();
        for ((a, b, _), (n, shaders)) in &wide {
            if *a < at + len && at < *b {
                *passes.entry(shaders).or_default() += n;
            }
        }
        let mut passes: Vec<(&str, u64)> = passes.into_iter().collect();
        passes.sort_unstable_by_key(|p| std::cmp::Reverse(p.1));
        let passes: Vec<String> =
            passes.into_iter().take(5).map(|(shaders, n)| format!("{shaders} {:.1}x", n as f64 / frames)).collect();
        tracing::info!(
            "waited for flights, per frame: {:.1} ms in {:.2} waits for {kind} +{len:#x} (last at {at:#x}), in shader writes declared \
             over {from:#x}+{size:#x} (declared per frame over a megabyte or more there, by shader: {}){}{why}",
            us as f64 / 1e3 / frames,
            n as f64 / frames,
            passes.join(", "),
            match (why.is_empty(), kind) {
                (true, _) => "",
                (_, "title memory changed under shader writes") => "; not put in under them: ",
                _ => "; not done on the card: ",
            },
        );
    }
}

/// Whether flights that write `written` stop a read of `len` bytes at `src`.
fn read_blocked(written: &[(usize, usize)], src: usize, len: usize) -> bool {
    touches(written, src, src.saturating_add(len)) && !fill_is_titles(src, len)
}

/// Whether they stop a title buffer copy, and if so whether by its source.
fn copy_blocked(written: &[(usize, usize)], dst: usize, src: usize, len: usize) -> Option<bool> {
    let read = read_blocked(written, src, len);
    (read || touches(written, dst, dst.saturating_add(len))).then_some(read)
}

/// [`late_blocked`] against `written`, the title memory flights' shaders
/// may write (in order, joined); `count` whether the kind of read is
/// counted for the frame line.
fn blocked_by(written: &[(usize, usize)], runs: &[&HostList], count: bool) -> Option<usize> {
    blocked_with(written, runs, count, true)
}

/// [`blocked_by`], with fills of upload memory looked at or not.
fn blocked_with(written: &[(usize, usize)], runs: &[&HostList], count: bool, fills: bool) -> Option<usize> {
    let _walk = lean::walking(lean::Walk::BlockedBy);
    if written.is_empty() {
        return None;
    }
    // Destinations of copies at their place, if a step reads them.
    let mut placed: Vec<(usize, usize)> = Vec::new();
    let forwards = place::forwards(written, runs);
    for (n, list) in runs.iter().enumerate() {
        for (i, step) in list.deferred().copies.iter().enumerate() {
            match step {
                &Step::Copy(dst, src, len) => {
                    if let Some(_read) = copy_blocked(written, dst, src, len) {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            if _read {
                                blame("a buffer copy's source", written, src, len);
                            } else {
                                blame("a buffer copy's destination", written, dst, len);
                            }
                        }
                            READ_KIND.with(|k| k.set(READ_BUFFER_COPY));
                        return Some(WHY_READ);
                    }
                }
                &Step::Run(RunStep::CopyMem { dst, src, len }) => {
                    let (dst, src) = (dst as usize, src as usize);
                    if let Some(_read) = copy_blocked(written, dst, src, len) {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            if _read {
                                blame("a CopyMemoryToMemoryX source", written, src, len);
                            } else {
                                blame("a CopyMemoryToMemoryX destination", written, dst, len);
                            }
                        }
                        READ_KIND.with(|k| k.set(READ_BUFFER_COPY));
                        return Some(WHY_READ);
                    }
                }
                &Step::Fill(_, src, len, _) => {
                    if fills && read_blocked(written, src, len) && !place::forwarded(&forwards, n, i) {
                        if count {
                            LATE_STATS[16].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a fill of upload memory", written, src, len);
                        }
                            READ_KIND.with(|k| k.set(READ_FILL));
                        return Some(WHY_READ);
                    }
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    if touches(written, at, at + len) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a texture", written, at, len);
                        }
                            READ_KIND.with(|k| k.set(READ_TEXTURE));
                        return Some(WHY_READ);
                    }
                }
                &Step::Plane((at, len), _) => {
                    if touches(written, at, at.saturating_add(len)) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a movie plane", written, at, len);
                        }
                            READ_KIND.with(|k| k.set(READ_PLANE));
                        return Some(WHY_READ);
                    }
                }
                Step::Run(RunStep::Closure(_)) => return Some(WHY_RUN),
                Step::Placed(p) => match p.waits(written) {
                    place::Waits::No => {}
                    place::Waits::ForReaders => placed.push((p.dst, p.dst + p.len)),
                    place::Waits::Yes => {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a buffer copy at its place", written, p.src, p.len);
                        }
                            READ_KIND.with(|k| k.set(READ_COPY_PLACED));
                        return Some(WHY_READ);
                    }
                },
                Step::Refresh(..) | Step::RefreshSet(_) | Step::GpuWrite(..) | Step::Host(..) => {}
            }
        }
    }
    (!placed.is_empty() && place::read_by(runs, placed, &forwards)).then_some(WHY_READ)
}

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late.
fn stale_under_flights(runs: &[&HostList]) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    use std::sync::Arc;
    let _walk = lean::walking(lean::Walk::StaleUnderFlights);
    // A set that comes again adds nothing to the spans.
    let mut once = sets::Once::default();
    // Per copy, the span of what is refreshed (a flush brings that much
    // up to date at most).
    let mut spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    // Where each copy is in it, if shaders may be writing it (none begins to
    // while this runs): a frame has 20,000 refreshes of some 4,500 copies.
    let mut places: ByCopy<Option<usize>> = ByCopy::default();
    for list in runs {
        for step in &list.deferred().copies {
            for (shadow, address, len) in sets::refreshes(step, &mut once) {
                let place = places.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| {
                    shadow.writes_pending().then(|| {
                        spans.push((shadow.clone(), address, address + len));
                        spans.len() - 1
                    })
                });
                if let Some(i) = *place {
                    let s = &mut spans[i];
                    (s.1, s.2) = (s.1.min(address), s.2.max(address + len));
                }
            }
        }
    }
    stale_of(spans)
}

/// Of `spans` (a copy shaders may be writing, and the span of what a
/// submission refreshes of it), those [`stale_under_flights`] answers.
fn stale_of(
    mut spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    if late_exact() {
        // The title's bytes are put in beside the flights' writes; a
        // settle is still due where that could not be done. At most this
        // many changed runs go up to copies in the card's memory, each a
        // copy of its own there. With [`card_steps`] the pages of the
        // title's ring of constants come here too, which were waited for
        // before: hundreds of short runs each, at about 1.5 us a run.
        let mut runs_left = if card_steps::stage() > 0 { 4096 } else { 512 };
        spans.retain(|(shadow, from, to)| shadow.merge_under_writes(*from, *to - *from, &mut runs_left));
        return spans;
    }
    spans.retain(|(shadow, from, to)| shadow.stale_under_writes(*from, *to - *from));
    spans
}

/// How many parts of submissions, and lists, the line's thread gives to the
/// host as one (`VICTORY_JOIN_PARTS=<n>`; off by default, 1; `VICTORY_JOIN_LISTS`,
/// 48).
///
/// The idea is fxceless/victory-fork's, commit 39731795 (GPL-3.0-or-later, as
/// this): the title's lists wait for memory values, which cuts a frame into
/// some 29 parts, each prepared on its own: the write watch asked, the heaps'
/// records, the title's bytes under the flights' writes, a list that sends
/// what changed and one that compares. (Run submit-1, the dorm, 12 of 28 parts
/// joined, eight at most: the thread works 51.4 ms a frame instead of 54.8, the
/// frame is 0.6 to 3 ms shorter.) What differs here: the parts are taken
/// off one queue's entries of the line (`crate::queue`), still go to the queue
/// in calls of their own, and everything they refresh is brought up to date in
/// front of the first ([`refresh_front`], without which a later part's title
/// bytes under an earlier part's declared writes would go missing).
pub(crate) fn joins() -> (usize, usize) {
    if ahead_of_writes() { joins_asked() } else { (1, 1) }
}

fn joins_default_parts(env_parts: Option<usize>, vk_bypass: bool) -> usize {
    env_parts.unwrap_or(if vk_bypass { 16 } else { 1 }).max(1)
}

fn joins_asked() -> (usize, usize) {
    static MOST: OnceLock<(Option<usize>, usize)> = OnceLock::new();
    let of = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok());
    let (env_parts, lists) = *MOST.get_or_init(|| {
        (
            of("VICTORY_JOIN_PARTS").map(|n| n.max(1)),
            of("VICTORY_JOIN_LISTS").unwrap_or(96).max(1),
        )
    });
    let vk_bypass = vk_bypass_active();
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_JOIN_PARTS") {
        return (if on { if vk_bypass { 16 } else { 8 } } else { 1 }, lists);
    }
    (joins_default_parts(env_parts, vk_bypass), lists)
}

/// With flights in the air: before which part of joined submissions
/// ([`joins`]) they are cut, so that the parts ahead of the first one that
/// waits for flights go to the card without waiting
/// (`VICTORY_CUT_WAITING=1`; off by default).
///
/// The parts are joined while they wait in the line, without looking at
/// the flights, and are prepared as one: a part that reads what a flight
/// writes held back those in front of it too. In one run past the intro
/// the line waited three times a frame for fills of the title's ring of
/// constants, and the card stood behind the thread that lands and
/// prepares with nothing of ours queued. Cut, the parts in front run on
/// the card while the rest waits.
///
/// Only for the relay's exact wait ([`relay_exact`]), which waits for the
/// flights that write what is read and not for the parts just sent; a
/// settle for everything would wait for those as well.
fn cut_waiting(runs: &[&HostList], parts: &[usize]) -> Option<usize> {
    if parts.is_empty() || !cut_waiting_on() || !relay_exact() {
        return None;
    }
    let (written, copies) = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        (line.written.clone(), card_steps::copies(&line))
    };
    let why = |runs: &[&HostList]| blocked_by(&written, runs, false).or_else(|| card_steps::copied_read(&copies, runs).then_some(WHY_READ));
    let mut cut = 0;
    for &end in parts.iter().chain(std::iter::once(&runs.len())) {
        match why(&runs[cut..end]) {
            None => cut = end,
            Some(WHY_READ) => break,
            Some(_) => return None,
        }
    }
    // (Copies at their place are looked at across parts.)
    if cut == 0 || cut == runs.len() || why(&runs[..cut]).is_some() {
        return None;
    }
    LATE_STATS[19].fetch_add(1, Ordering::Relaxed);
    Some(cut)
}

fn cut_waiting_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_CUT_WAITING"))
}

/// With the image: whether a step of `runs` writes title memory on the CPU at
/// submission: a copy done there, work that may write anywhere, or a placed
/// copy into a host copy that is not imaged (into an imaged one the card makes
/// the bytes and the landing writes them, [`place::Placed::to_image`]). Such
/// a submission waits for the last capture to have read title memory first
/// ([`image::wait_issued`]).
fn writes_title_memory(runs: &[&HostList]) -> bool {
    runs.iter().any(|l| steps_write_title_memory(&l.deferred().copies))
}

/// [`writes_title_memory`] for one list's steps.
fn steps_write_title_memory(steps: &[Step]) -> bool {
    steps.iter().any(|s| match s {
        Step::Copy(..) | Step::Run(_) => true,
        Step::Placed(p) => !p.to_image(),
        _ => false,
    })
}

fn vk_keep_d3d12_submit() -> bool {
    static KEEP_D3D12: OnceLock<bool> = OnceLock::new();
    *KEEP_D3D12.get_or_init(|| crate::switch::on("VICTORY_VK_D3D12_SUBMIT"))
}

fn vk_bypass_active() -> bool {
    crate::vulkan_bridge::bypass_d3d12() && !vk_keep_d3d12_submit()
}

/// `VICTORY_VK_GPU_ONLY_BUF_COPY`: opt-in (`=1`) for extending GPU-only buffer
/// copies beyond strictly GPU-owned residency classes (`HeapFeed` / `AliasPool`)
/// to any single-buffer contiguous GPU-addressable destination.
fn vk_gpu_only_buf_copy() -> bool {
    static GPU_ONLY_BUF_COPY: OnceLock<bool> = OnceLock::new();
    *GPU_ONLY_BUF_COPY
        .get_or_init(|| std::env::var_os("VICTORY_VK_GPU_ONLY_BUF_COPY").is_some_and(|v| v == "1"))
}

/// Pure-read check whether `[dst, dst + len)` is backed by a **single contiguous**
/// GPU-addressable Vulkan buffer (`HeapFeed`, single-entry 5-class VRAM residency,
/// or contiguous same-`base_bda` pages stamped in `aux_memory_dir` within `buf_len`).
#[inline]
fn vk_dst_is_gpu_addressable(dst: usize, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if dst.checked_add(len).is_none() {
        return false;
    }
    if crate::vk_vram_residency::heapfeed_contains(dst, len)
        || crate::vk_vram_residency::is_resident(dst as u64, len as u64)
    {
        return true;
    }
    #[cfg(feature = "vulkan")]
    {
        let first_pg = dst >> 16;
        let last_pg = (dst + len - 1) >> 16;
        let needed = last_pg.saturating_sub(first_pg).saturating_add(1);
        if needed <= 4096 {
            let pages =
                crate::vulkan_bridge::vk_card_pages_readonly(dst as u64, len as u64, needed);
            if pages.len() != needed {
                return false;
            }
            let Some((ref r0, off0)) = pages[0] else {
                return false;
            };
            if r0.base_bda == 0 {
                return false;
            }
            let intra = (dst & 0xffff) as u64;
            let Some(end_off) = off0.checked_add(intra).and_then(|o| o.checked_add(len as u64))
            else {
                return false;
            };
            if end_off > r0.buf_len {
                return false;
            }
            return pages.iter().enumerate().all(|(i, p)| {
                matches!(
                    p,
                    Some((r, off))
                        if r.base_bda == r0.base_bda
                            && r.buf_len == r0.buf_len
                            && off0.checked_add((i as u64) << 16) == Some(*off)
                )
            });
        }
    }
    false
}

/// Whether `submit_vulkan_bypass` executes a `Step::Copy` / `Step::Placed` / `CopyMem`
/// purely on the Vulkan GPU (`VkCmd::CopyBuffer`) without CPU `copy_mapped`.
///
/// By default only strictly GPU-owned single-buffer residency classes (`HeapFeed`
/// / `AliasPool`) — or copies reading from `HeapFeed` into a single contiguous
/// GPU-addressable `dst` — skip CPU execution, preventing stale reads on CPU
/// readback/staging/mapped-shadow destinations. Setting
/// `VICTORY_VK_GPU_ONLY_BUF_COPY=1` opts into all single-buffer GPU-addressable
/// non-shader-heap, non-`CopyBack` destinations.
#[inline]
fn vk_copy_is_gpu_only(dst: usize, src: usize, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if dst.checked_add(len).is_none() || src.checked_add(len).is_none() {
        return false;
    }
    if crate::descriptor::in_shader_heap(dst, len) {
        return false;
    }
    if crate::vk_vram_residency::is_copyback_overlap(dst as u64, len as u64) {
        return false;
    }
    if crate::vk_vram_residency::is_gpu_owned_resident(dst as u64, len as u64) {
        return true;
    }
    (vk_gpu_only_buf_copy() || crate::vk_vram_residency::heapfeed_overlaps(src, len))
        && vk_dst_is_gpu_addressable(dst, len)
}

/// Vulkan-bypass implementation of [`joinable`].
///
/// Under `submit_vulkan_bypass`, GPU-only `Step::Copy` / `Step::Placed` /
/// `Step::CopyMem` execute strictly in command order on the single Vulkan queue
/// (`VkCmd::CopyBuffer`) without touching guest CPU memory during Phase-1 prep,
/// so consecutive parts containing them can join safely. CPU-executed copies
/// (`!copy_is_gpu_only`), opaque `Step::Run`, `ahead` readbacks
/// (`backs`/`texture_backs`), and any CPU-read step overlapping `ahead`'s
/// writes still split cleanly.
fn joinable_vk(
    ahead: &[&HostList],
    next: &[&HostList],
    copy_is_gpu_only: impl Fn(usize, usize, usize) -> bool,
) -> bool {
    if ahead.iter().any(|l| {
        let d = l.deferred();
        !d.backs.is_empty() || !d.texture_backs.is_empty()
    }) {
        JOIN_NO[1].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    if next.iter().any(|l| {
        l.deferred().copies.iter().any(|s| match s {
            Step::Run(RunStep::Closure(_)) => true,
            &Step::Run(RunStep::CopyMem { dst, src, len }) => {
                !copy_is_gpu_only(dst as usize, src as usize, len)
            }
            &Step::Copy(dst, src, len) => !copy_is_gpu_only(dst, src, len),
            Step::Placed(p) => !copy_is_gpu_only(p.dst, p.src, p.len),
            _ => false,
        })
    }) {
        JOIN_NO[0].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let mut cpu_raw: Vec<(usize, usize)> = Vec::new();
    for list in ahead {
        let deferred = list.deferred();
        cpu_raw.extend(deferred.writes.iter().map(|&(at, _, bytes)| (at, at + bytes)));
        cpu_raw.extend(
            deferred
                .backs
                .iter()
                .map(|&(_, at, [row, rows, pitch])| (at, at + rows.saturating_sub(1) * pitch + row)),
        );
        cpu_raw.extend(deferred.texture_backs.iter().map(crate::texback::Back::range));
    }
    let mut cpu_written = Vec::new();
    join_ranges(&mut cpu_written, cpu_raw);

    let mut all_raw: Vec<(usize, usize)> = declared_writes(ahead)
        .into_iter()
        .flat_map(|(_, ranges)| ranges)
        .collect();
    // GPU-only `Step::Copy` / `Step::CopyMem` / `Step::Placed` in `ahead` skip CPU Phase-1
    // execution and run on the GPU during `on_lists_submitted_parts`; include their destination
    // ranges in `all_written` so `next`'s Phase-1 CPU reads (`Texture`/`Plane`/`Host`) never run
    // before `ahead`'s GPU copy has executed.
    for list in ahead {
        for step in &list.deferred().copies {
            match step {
                &Step::Copy(dst, src, len) if len > 0 && copy_is_gpu_only(dst, src, len) => {
                    all_raw.push((dst, dst.saturating_add(len)));
                }
                &Step::Run(RunStep::CopyMem { dst, src, len })
                    if len > 0 && copy_is_gpu_only(dst as usize, src as usize, len) =>
                {
                    let d = dst as usize;
                    all_raw.push((d, d.saturating_add(len)));
                }
                Step::Placed(p) if p.len > 0 && copy_is_gpu_only(p.dst, p.src, p.len) => {
                    all_raw.push((p.dst, p.dst.saturating_add(p.len)));
                }
                _ => {}
            }
        }
    }
    all_raw.extend_from_slice(&cpu_written);
    let mut all_written = Vec::new();
    join_ranges(&mut all_written, all_raw);

    for list in next {
        for step in &list.deferred().copies {
            let blocked = match step {
                &Step::Copy(dst, src, len) => {
                    !cpu_written.is_empty() && copy_blocked(&cpu_written, dst, src, len).is_some()
                }
                &Step::Run(RunStep::CopyMem { dst, src, len }) => {
                    !cpu_written.is_empty()
                        && copy_blocked(&cpu_written, dst as usize, src as usize, len).is_some()
                }
                Step::Placed(p) => {
                    !cpu_written.is_empty()
                        && copy_blocked(&cpu_written, p.dst, p.src, p.len).is_some()
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    !all_written.is_empty() && touches(&all_written, at, at.saturating_add(len))
                }
                &Step::Plane((at, len), _) => {
                    !all_written.is_empty() && touches(&all_written, at, at.saturating_add(len))
                }
                &Step::Host(_, (from, to)) => {
                    from < to && !all_written.is_empty() && touches(&all_written, from, to)
                }
                &Step::Fill(_, src, len, _) => {
                    !cpu_written.is_empty() && touches(&cpu_written, src, src.saturating_add(len))
                }
                Step::Run(RunStep::Closure(_)) => true,
                Step::Refresh(..) | Step::RefreshSet(_) | Step::GpuWrite(..) => false,
            };
            if blocked {
                JOIN_NO[1].fetch_add(1, Ordering::Relaxed);
                return false;
            }
        }
    }
    true
}

/// Whether the part `next` can be prepared together with `ahead`, which goes
/// before it and has not been sent: nothing done on the CPU for it reads what
/// those give their shaders, write back or write when they are done, and it
/// changes no title memory that they read ([`Step::Copy`], [`Step::Run`]).
pub(crate) fn joinable<'a>(ahead: impl Iterator<Item = &'a HostList>, next: &[&HostList]) -> bool {
    let _walk = lean::walking(lean::Walk::Joinable);
    if vk_bypass_active() {
        let ahead: Vec<&HostList> = ahead.collect();
        return joinable_vk(&ahead, next, vk_copy_is_gpu_only);
    }
    if next.iter().any(|l| {
        l.deferred()
            .copies
            .iter()
            .any(|s| matches!(s, Step::Copy(..) | Step::Run(_)))
    }) {
        JOIN_NO[0].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let ahead: Vec<&HostList> = ahead.collect();
    let mut written: Vec<(usize, usize)> = declared_writes(&ahead).into_iter().flat_map(|(_, ranges)| ranges).collect();
    for list in &ahead {
        let deferred = list.deferred();
        written.extend(deferred.writes.iter().map(|&(at, _, bytes)| (at, at + bytes)));
        written.extend(deferred.backs.iter().map(|&(_, at, [row, rows, pitch])| (at, at + rows.saturating_sub(1) * pitch + row)));
        written.extend(deferred.texture_backs.iter().map(crate::texback::Back::range));
    }
    let mut joined = Vec::new();
    join_ranges(&mut joined, written);
    let free = blocked_by(&joined, next, false).is_none();
    if !free {
        JOIN_NO[1].fetch_add(1, Ordering::Relaxed);
    }
    free
}

/// Why [`joinable`] said no, since [`join_refusals`] last took them: [0] the
/// next part changes title memory on the CPU ([`Step::Copy`], [`Step::Run`]),
/// [1] something done on the CPU for it reads what those ahead write.
static JOIN_NO: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`JOIN_NO`], counted again from zero (for the line's join line).
pub(crate) fn join_refusals() -> [u64; 2] {
    [0, 1].map(|i| JOIN_NO[i].swap(0, Ordering::Relaxed))
}

/// Whether a bottom-of-pipe write of `list` meets `wait`.
pub(crate) fn will_meet(list: &HostList, wait: &crate::list::ValueWait) -> bool {
    let (address, bytes) = wait.place();
    // The last write there says.
    let deferred = list.deferred();
    let last = deferred.writes.iter().rev().find(|(at, _, n)| *at < address + bytes && address < *at + *n);
    matches!(last, Some((at, crate::queue::Written::Value(v), n)) if *at == address && *n >= bytes && wait.holds_for(*v))
}

/// Whether a submission sent ahead is cut before its first list that waits
/// for flights, and the lists in front of it go to the card at once
/// (`VICTORY_SEND_FREE_FIRST=1`; off by default).
///
/// The card stood 37 ms a frame with nothing of ours queued while the
/// submitting thread worked, in a play run of 2026-11-27 (game
/// 90-180 s, 222 ms frames): a submission that reads what the flights write
/// waits for them to land, the card runs dry, and its lists are prepared
/// after that with the card standing. Its first lists may read nothing the
/// flights write: those now run behind the flights while the thread waits
/// and prepares the rest.
fn send_free_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SEND_FREE_FIRST"))
}

/// Since the last frame-rate line ([`send_free_first`]): submissions cut,
/// the lists sent in front, and all the lists of those submissions.
static FREE_FIRST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// With [`send_free_first`]: before which of `runs` the submission is cut,
/// the first that flights in the air stop, if lists come before it that
/// they stop in no way (taken together, as a submission of their own).
fn free_cut(runs: &[&HostList]) -> Option<usize> {
    if !send_free_first() || runs.len() < 2 {
        return None;
    }
    let (written, copies) = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        (line.written.clone(), card_steps::copies(&line))
    };
    let cut = (0..runs.len()).find(|&n| blocked_by(&written, &runs[n..=n], false).is_some())?;
    let ahead = &runs[..cut];
    if cut == 0 || blocked_by(&written, ahead, false).is_some() || card_steps::copied_read(&copies, ahead) {
        return None;
    }
    FREE_FIRST[0].fetch_add(1, Ordering::Relaxed);
    FREE_FIRST[1].fetch_add(cut as u64, Ordering::Relaxed);
    FREE_FIRST[2].fetch_add(runs.len() as u64, Ordering::Relaxed);
    Some(cut)
}

/// Whether a submission's snapshots ([`crate::shadow::take_snapshots`]) are
/// taken on the kept threads while the submitting thread brings the copies
/// in the card's memory up to date, and waited for before anything writes
/// the copies again (`VICTORY_SNAP_BESIDE=1`; off by default: one after the
/// other on this thread). They touch other copies (no snapshots of copies
/// in the card's memory), and only read the copies' CPU sides.
fn snap_beside() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_SNAP_BESIDE"))
}

/// Lists and the order they run in.
type Run<T> = (Vec<T>, Vec<usize>);

/// `order`'s first `cut` places and the rest, each with the lists they name;
/// as it was if a list is named on both sides.
fn split<T>(lists: Vec<T>, order: Vec<usize>, cut: usize) -> Result<[Run<T>; 2], Run<T>> {
    let (first, second) = order.split_at(cut);
    if first.is_empty() || second.is_empty() || first.iter().any(|i| second.contains(i)) {
        return Err((lists, order));
    }
    let behind: Vec<bool> = (0..lists.len()).map(|i| second.contains(&i)).collect();
    let place = |i: usize| behind[..i].iter().filter(|&&b| b == behind[i]).count();
    let orders = [first, second].map(|half| half.iter().map(|&i| place(i)).collect::<Vec<_>>());
    let mut halves: [Vec<T>; 2] = [Vec::new(), Vec::new()];
    for (list, behind) in lists.into_iter().zip(&behind) {
        halves[usize::from(*behind)].push(list);
    }
    let [a, b] = halves;
    let [x, y] = orders;
    Ok([(a, x), (b, y)])
}

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: crate::object::This, value: u64) -> bool {
    if crate::vulkan_bridge::bypass_d3d12() {
        return crate::vulkan_bridge::defer_fence_signal(fence, value);
    }
    if !late() {
        return false;
    }
    let mut line = line();
    if line.line.is_empty() && !line.settling {
        return false;
    }
    line.line.push(Late::Signal(crate::fence::FenceRef::retain(fence), value));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind that
/// flight, which is the order the wait asks for. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again.
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> bool {
    if crate::vulkan_bridge::bypass_d3d12() {
        if let Some(met) = late_met_known(wait) {
            return met;
        }
        let (address, bytes) = wait.place();
        crate::vulkan_bridge::wait_for_value_write(address, bytes);
        return wait.met();
    }
    if let Some(met) = late_met_known(wait) {
        return met;
    }
    settle_now(WHY_VALUE);
    wait.met()
}

/// [`late_met`] without a wait for the card; `None`: it has to be waited for.
pub(crate) fn late_met_known(wait: &crate::list::ValueWait) -> Option<bool> {
    if crate::vulkan_bridge::bypass_d3d12() {
        return crate::vulkan_bridge::pending_write_meets(wait);
    }
    let (address, bytes) = wait.place();
    {
        let line = line();
        if line.line.is_empty() && line.in_hand.is_empty() {
            return Some(false);
        }
        let mut unsure = touches(&line.written, address, address + bytes);
        // (With the relay: first the writes of flights being landed.)
        let writes = line.in_hand.iter().map(|(at, what, n)| (at, what, n)).chain(line.line.iter().filter_map(|item| match item {
            Late::Write(at, what, n) => Some((at, what, n)),
            _ => None,
        }));
        for (at, what, n) in writes {
            if *at >= address + bytes || address >= *at + *n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                    // Apply the same predicate (and 32-bit guest mask) as for the word in guest memory.
                    if wait.holds_for(*v) {
                        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                        return Some(true);
                    }
                }
                _ => unsure = true,
            }
        }
        if !unsure {
            return Some(false);
        }
    }
    None
}

/// The number of the flight in the air whose bottom-of-pipe write meets
/// `wait` ([`late_met_known`]), for `two_queues`: the part behind the wait
/// goes to the card behind that flight, on the one queue; on a queue of its
/// own it would have to wait for it. `None`: memory meets it now, the
/// flight is being landed (the card has run it), or no flight's write does.
pub(crate) fn late_met_by(wait: &crate::list::ValueWait) -> Option<u64> {
    if !late() || wait.met() {
        return None;
    }
    let (address, bytes) = wait.place();
    let line = line();
    let mut flight = None;
    for item in &line.line {
        match item {
            Late::Run(f) => flight = Some(f.number),
            Late::Write(at, crate::queue::Written::Value(v), n) if *at == address && *n >= bytes && wait.holds_for(*v) => {
                return flight;
            }
            _ => {}
        }
    }
    None
}

/// Tiles were mapped on `queue`: counted for `two_queues` if it is the
/// host's direct queue.
pub(crate) fn tiles_mapped_on(queue: &ID3D12CommandQueue) {
    if two_queues::on() && host().is_some_and(|h| h.queue.as_raw() == queue.as_raw()) {
        two_queues::tiles_mapped();
    }
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    if relay() && settle_unlocked() {
        let mark = {
            let line = line();
            line.landed_items + line.taking + line.line.len() as u64
        };
        relay_wait(why, |line| line.landed_items >= mark);
        return;
    }
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    host.settle(&mut submitted, why);
}

/// `VICTORY_SETTLE_UNLOCKED=1` (off by default), with [`relay`]: a
/// [`settle_now`] waits until what was in the line when it was called has
/// landed, without the submission lock, so the submitting thread goes on
/// meanwhile. Under the lock it waited for the line to empty, and for the
/// submissions of other threads that held the lock first; the title cannot
/// count on those being done anyway, as nothing orders them before the
/// present or fence wait that settles.
fn settle_unlocked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SETTLE_UNLOCKED").is_some_and(|v| v == "1"))
}

/// Whether flights that may write pages land before the pages are remapped
/// ([`land_before_remap`]; `VICTORY_LAND_BEFORE_REMAP=0` leaves it out, as
/// before it was there: the remap is made at once and such a flight lands
/// behind it). On by default, as in the fork it comes from; not run in the
/// game here, so the switch is there to tell what it changes.
fn lands_before_remap() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_BEFORE_REMAP").is_none_or(|v| v != "0"))
}

/// Title memory `[address, address + len)` is about to show other physical
/// pages: a queue's page-mapping copy, which the console runs behind the
/// work sent before it. Flights in the air ([`late`]) whose shaders may
/// write that memory land first, so that what they wrote goes to the pages
/// it was written to; landed after the remap, it went to the pages mapped
/// in their place (another resource's, which the title shows at other
/// addresses too). `VICTORY_LAND_BEFORE_REMAP=0` turns it off
/// ([`lands_before_remap`]).
///
/// Ported from Steenax6/VIctory-NVID 20315a5. From a thread of the title's
/// that holds none of our locks, as [`settle_for_fence`] is called; never
/// from the thread that lands flights, which it waits for.
pub(crate) fn land_before_remap(address: u64, len: u64) {
    if !late() || len == 0 || !lands_before_remap() {
        return;
    }
    let (from, to) = (address as usize, address.saturating_add(len) as usize);
    let pending = {
        let line = line();
        line.settling || touches(&line.written, from, to)
    };
    if !pending {
        return;
    }
    LATE_STATS[18].fetch_add(1, Ordering::Relaxed);
    if relay() {
        // Only until the flights that may write there have landed (the
        // thread that lands them works `written` out anew from those still
        // in the air).
        relay_wait(WHY_SYNC, |line| !line.settling && !touches(&line.written, from, to));
    } else {
        settle_now(WHY_SYNC);
    }
}

/// [`settle_now`] at a present, and for a fence the title blocks on.
pub(crate) fn settle_for_present() {
    settle_now(WHY_SYNC);
}
pub(crate) fn settle_for_fence() {
    if crate::vulkan_bridge::bypass_d3d12() {
        crate::vulkan_bridge::wait_for_completions_reason(2);
        return;
    }
    settle_now(WHY_FENCE);
}

/// How often a blocking fence settle was asked for by the layer's own recording, by caller:
/// [0] a draw whose descriptor table found no free dynamic slots in a row
/// ([`settle_for_tables`]), [1] a bake that needs the flights landed ([`settle_for_bake`]). Both
/// are counted by the lines as "a blocking fence wait" ([`WHY_FENCE`]) with the title's own
/// fence waits; these tell the callers apart. Growing, read by `long_frame`.
pub(crate) static FENCE_BY: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`settle_for_fence`] for a draw that has no dynamic descriptor slots to use. On the thread
/// that records the draw.
pub(crate) fn settle_for_tables() {
    FENCE_BY[0].fetch_add(1, Ordering::Relaxed);
    if crate::vulkan_bridge::bypass_d3d12() {
        crate::vulkan_bridge::wait_for_completions_reason(3);
        return;
    }
    settle_for_fence();
}

/// [`settle_for_fence`] for a bake that reads what flights in the air may still write. On the
/// thread that records the bake.
pub(crate) fn settle_for_bake() {
    FENCE_BY[1].fetch_add(1, Ordering::Relaxed);
    if crate::vulkan_bridge::bypass_d3d12() {
        crate::vulkan_bridge::wait_for_completions_reason(4);
        return;
    }
    settle_for_fence();
}

/// Resets the host lists of settled flights and keeps them for reuse, as
/// a queue does for the lists it ran (`crate::list::recycle`).
fn land() {
    let landed: Vec<_> = {
        let mut line = line();
        let n = line.landed.len().saturating_sub(bury_lag() as usize);
        line.landed.drain(..n).collect()
    };
    for (lists, order) in landed {
        crate::list::recycle(lists, &order);
    }
}

#[cfg(test)]
#[test]
fn host_fence_completion_rejects_removed_device() {
    assert!(!fence_reached(u64::MAX, 1));
    assert!(!fence_reached(6, 7));
    assert!(fence_reached(7, 7));
    assert!(fence_reached(8, 7));
}

#[cfg(test)]
#[test]
fn a_lost_device_is_named_not_its_fence_value() {
    let lost = fence_short("relay", u64::MAX, 312_701);
    assert!(lost.starts_with("relay: the device was lost before fence value 312701"), "{lost}");
    assert!(!lost.contains("18446744073709551615"), "{lost}");
    assert_eq!(fence_short("relay", 6, 7), "relay: fence 6 did not reach 7");
}

/// Whether a fence's completed value shows `target` run. `u64::MAX` is not
/// a value the card reaches: it is what `GetCompletedValue` answers when the
/// device is gone.
fn fence_reached(completed: u64, target: u64) -> bool {
    completed != u64::MAX && completed >= target
}

/// What [`wait_host_fence`] says when `target` was not reached. A lost
/// device is named as such: its fences all read `u64::MAX`, and printed as
/// a value (`fence 18446744073709551615 did not reach 312701`) it read as
/// an underflow of ours (#972). Why it was lost, hung or reset, is not asked
/// here: [`fail`] adds the device's removal reason to the same line
/// (`; device removed: ... (0x887A0006)`).
fn fence_short(context: &str, completed: u64, target: u64) -> String {
    if completed == u64::MAX {
        format!("{context}: the device was lost before fence value {target} was reached (once it is, every fence reads u64::MAX)")
    } else {
        format!("{context}: fence {completed} did not reach {target}")
    }
}

/// Waits for `target` on `fence` and reports what went wrong instead of
/// carrying on: a failed wait used to fall through to the landing step with
/// nothing run, settling flights off an unsent fence value, and a lost
/// device (a completed value of `u64::MAX`) made every wait pass at once.
///
/// # Safety
///
/// `event` is the calling thread's own, never closed while it waits.
unsafe fn wait_host_fence(fence: &ID3D12Fence, target: u64, event: HANDLE, context: &str) {
    // SAFETY: the caller's fence and event, alive for the whole wait.
    if let Err(e) = unsafe { fence.SetEventOnCompletion(target, event) } {
        fail(format_args!(
            "{context}: SetEventOnCompletion({target}) failed: {e}"
        ));
    }
    let status = unsafe { WaitForSingleObject(event, INFINITE) };
    if status != WAIT_OBJECT_0 {
        fail(format_args!("{context}: fence wait failed: {status:?}"));
    }
    let completed = unsafe { fence.GetCompletedValue() };
    if !fence_reached(completed, target) {
        fail(format_args!("{}", fence_short(context, completed, target)));
    }
}

/// The thread that settles the flights once the card has run them all
/// ([`late`]): without it a bottom-of-pipe write would reach the title only
/// at the next call that settles, and a title thread that polls such a
/// value while the submitting thread waits for that thread would never
/// see it.
fn late_helper() {
    crate::cores::keep_on_fast_cores("victory-late-wait");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("no event for the thread that settles submissions sent ahead");
        return;
    };
    loop {
        let target = {
            let mut line = line();
            loop {
                if line.poke {
                    line.poke = false;
                    break None;
                }
                // (With the relay the flights are another thread's.)
                if !relay() && !line.line.is_empty() && !line.settling {
                    break Some(line.target);
                }
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(target) = target else {
            let mut helping = crate::timeline::span("helper: landed lists reset and given back");
            land();
            helping.next("helper: looking at what queues hold");
            crate::queue::release_held(false);
            continue;
        };
        // The card first, without the submission lock: the submitting
        // thread prepares and sends meanwhile.
        #[cfg(feature = "diagnostics")]
        let _card = crate::timeline::card_wait(Some(target));
        // SAFETY: our fence and event.
        unsafe { wait_host_fence(&host.fence, target, event, "late helper") };
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // Something newer went up meanwhile: the card is waited for
            // again, the submitting thread is not held up for it.
            if line().target != target {
                continue;
            }
            host.settle(&mut submitted, WHY_CARD_DONE);
        }
        land();
        crate::queue::release_held(false);
    }
}

/// Starts the threads of [`late`], once: the one that settles flights when
/// the card has run them and looks at what queues hold, and with [`relay`]
/// the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "no thread to settle submissions sent ahead: they are settled by the calls that follow");
        }
        tracing::info!(
            most = late_most(),
            writes = late_writes(),
            "submissions are sent to the card without a wait for each (VICTORY_LATE_WAIT=1)"
        );
        if relay() {
            // Without it nothing would ever land.
            if let Err(e) = std::thread::Builder::new().name("victory-relay".into()).spawn(relay_worker) {
                fail(format_args!("no thread to land submissions sent ahead (VICTORY_RELAY=1): {e}"));
            }
            tracing::info!(
                exact = relay_exact(),
                "what shaders wrote is copied back by a thread of its own, beside the submitting thread (VICTORY_RELAY=1)"
            );
        }
    });
}

/// With [`relay`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    // only for the two reasons the split is about, and only when asked for:
    // looked at while the line is still held, so the flights counted and the
    // fence read are the ones this wait is about.
    let split = (why == WHY_READ || why == WHY_STALE) && wait_split();
    let (flights, ran) = if split {
        let flights = line.line.iter().filter(|l| matches!(l, Late::Run(_))).count() as u64;
        // SAFETY: a plain query of our own fence.
        let ran = host().is_some_and(|h| unsafe { h.fence.GetCompletedValue() } >= line.target);
        (flights, ran)
    } else {
        (0, false)
    };
    let was_working = working(false);
    let waiting = std::time::Instant::now();
    let _waiting = crate::timeline::span(match why {
        WHY_SYNC => "waiting for landings: everything (a present, the sweep)",
        WHY_VALUE => "waiting for landings: a memory value",
        WHY_STALE => "waiting for landings: title memory changed under shader writes",
        WHY_READ => "waiting for landings: title memory read",
        WHY_MOST => "waiting for landings: lists in the air",
        WHY_FENCE => "waiting for landings: a blocking fence wait",
        _ => "waiting for landings: another reason",
    });
    while !done(&line) {
        // Nothing left to land: no landing would wake this again (a range
        // still pending that no flight in the line holds). The caller
        // falls back to its own settle.
        if line.line.is_empty() && !line.settling {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            RELAY_IDLE_WAITS.fetch_add(1, Ordering::Relaxed);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::warn!(why, "a wait for landings found the line empty and its wait not met; given up (counted in idle waits)");
            }
            break;
        }
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    if split {
        let at = if ran { 0 } else { 2 };
        WAIT_SPLIT[at].fetch_add(1, Ordering::Relaxed);
        WAIT_SPLIT[at + 1].fetch_add(us, Ordering::Relaxed);
        WAIT_SPLIT[4].fetch_add(flights, Ordering::Relaxed);
    }
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    if why == WHY_READ {
        let kind = READ_KIND.with(std::cell::Cell::take);
        if kind < READ_KINDS.len() {
            READ_WAITED[kind].fetch_add(us, Ordering::Relaxed);
        }
    } else {
        READ_KIND.with(|k| k.set(usize::MAX));
    }
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    blamed(why, us);
}

/// Fills of upload memory that wait only for flights, made beside the
/// submission (`VICTORY_TEAM_FAST=1`; off by default, and only with
/// [`relay_exact`] and [`relay_copy`]).
///
/// A submission whose only reads of memory flights may write are fills
/// waited on the submitting thread until those flights landed. Here the
/// submission is prepared without those fills and sent behind a wait on a
/// fence of ours; a thread of ours waits for the landings, makes the fills
/// and signals the fence. The card
/// still reads them only once made; the title's thread goes on. The
/// fetches that land flights go over the copy queue, not behind that wait.
///
/// What can go wrong: a fill takes the title's bytes as they are once the
/// flights landed, not as they were at the submission, so what the title
/// wrote there in between is read too (a view's constants a frame early).
mod beside {
    use super::*;
    use std::sync::atomic::AtomicU64;

    struct Job {
        fills: Vec<(usize, usize, usize)>,
        value: u64,
    }

    struct Beside {
        fence: ID3D12Fence,
        jobs: Mutex<std::sync::mpsc::Sender<Job>>,
        sent: AtomicU64,
    }

    struct Fence(ID3D12Fence);

    // SAFETY: D3D12 fences are free-threaded.
    unsafe impl Send for Beside {}
    // SAFETY: as above.
    unsafe impl Sync for Beside {}
    // SAFETY: as above.
    unsafe impl Send for Fence {}

    /// Jobs, fills, microseconds waited for landings.
    static STATS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

    fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| relay_exact() && relay_copy() && std::env::var_os("VICTORY_TEAM_FAST").is_some_and(|v| v == "1"))
    }

    fn get(device: &ID3D12Device) -> Option<&'static Beside> {
        static BESIDE: OnceLock<Option<Beside>> = OnceLock::new();
        BESIDE
            .get_or_init(|| {
                // SAFETY: plain object creation.
                let fence: ID3D12Fence = match unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) } {
                    Ok(fence) => fence,
                    Err(e) => {
                        tracing::warn!(error = %e, "no fence for fills beside submissions: they wait as before");
                        return None;
                    }
                };
                let (jobs, receiver) = std::sync::mpsc::channel::<Job>();
                let theirs = Fence(fence.clone());
                let spawned = std::thread::Builder::new().name("victory fills beside".into()).spawn(move || {
                    let fence = theirs;
                    for job in receiver {
                        made(&fence.0, job);
                    }
                });
                if let Err(e) = spawned {
                    tracing::warn!(error = %e, "no thread for fills beside submissions: they wait as before");
                    return None;
                }
                tracing::info!("fills of upload memory that wait for flights are made beside the submission (VICTORY_TEAM_FAST=1)");
                Some(Beside {
                    fence,
                    jobs: Mutex::new(jobs),
                    sent: AtomicU64::new(0),
                })
            })
            .as_ref()
    }

    fn made(fence: &ID3D12Fence, job: Job) {
        let waiting = std::time::Instant::now();
        let mut line = line();
        while job.fills.iter().any(|&(_, src, len)| read_blocked(&line.written, src, len)) {
            line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
        }
        drop(line);
        let us = waiting.elapsed().as_micros() as u64;
        for &(dst, src, len) in &job.fills {
            copy_mapped(dst as *mut u8, src as *const u8, len, false);
        }
        // SAFETY: our fence.
        if let Err(e) = unsafe { fence.Signal(job.value) } {
            fail(format_args!("fills made beside a submission could not be signalled ({e})"));
        }
        let jobs = STATS[0].fetch_add(1, Ordering::Relaxed) + 1;
        let fills = STATS[1].fetch_add(job.fills.len() as u64, Ordering::Relaxed) + job.fills.len() as u64;
        let waited = STATS[2].fetch_add(us, Ordering::Relaxed) + us;
        if jobs.is_power_of_two() || jobs.is_multiple_of(1000) {
            tracing::info!(
                submissions = jobs,
                fills,
                waited_ms = waited / 1000,
                last_ms = us / 1000,
                "fills made beside submissions"
            );
        }
    }

    /// The fill steps of `runs` (the list's address, the step) that only
    /// wait for flights, if nothing else read does; sorted.
    pub(super) fn steps(device: &ID3D12Device, runs: &[&HostList]) -> Option<Vec<(usize, usize)>> {
        if !on() || get(device).is_none() {
            return None;
        }
        let line = line();
        if card_steps::copied_read(&card_steps::copies(&line), runs) || blocked_with(&line.written, runs, false, false).is_some() {
            return None;
        }
        let mut steps = Vec::new();
        for list in runs {
            for (i, step) in list.deferred().copies.iter().enumerate() {
                if let &Step::Fill(_, src, len, _) = step
                    && read_blocked(&line.written, src, len)
                {
                    steps.push((std::ptr::from_ref::<HostList>(list) as usize, i));
                }
            }
        }
        drop(line);
        steps.sort_unstable();
        (!steps.is_empty()).then_some(steps)
    }

    pub(super) fn has(steps: &[(usize, usize)], list: &HostList, i: usize) -> bool {
        !steps.is_empty() && steps.binary_search(&(std::ptr::from_ref(list) as usize, i)).is_ok()
    }

    /// Hands the fills of `steps` to the thread; the fence and value the
    /// submission's queue waits for ahead of its lists (`send_thread::Job`).
    pub(super) fn send(device: &ID3D12Device, runs: &[&HostList], steps: &[(usize, usize)]) -> Option<(ID3D12Fence, u64)> {
        let beside = get(device)?;
        let mut fills = Vec::with_capacity(steps.len());
        for list in runs {
            for (i, step) in list.deferred().copies.iter().enumerate() {
                if let &Step::Fill(dst, src, len, _) = step
                    && has(steps, list, i)
                {
                    fills.push((dst, src, len));
                }
            }
        }
        let value = beside.sent.fetch_add(1, Ordering::Relaxed) + 1;
        let jobs = beside.jobs.lock().unwrap_or_else(|e| e.into_inner());
        if jobs.send(Job { fills, value }).is_err() {
            fail(format_args!("the thread that makes fills beside submissions is gone"));
        }
        drop(jobs);
        Some((beside.fence.clone(), value))
    }
}

/// As [`relay_wait`], for [`sender`], which does not hold the submission
/// lock: the wait alone. None of that thread's counts are touched, which are
/// the lock holder's and may be moving on its thread at this moment: whether
/// it works or stands ([`WORKING`], the card's clock), the settles and their
/// waits by reason ([`LATE_STATS`], `LATE_WAITED`), the frame line's wait for
/// the card (`SUBMISSION_US`), and what the lock holder last named as the
/// memory it waits for (`blamed`). The sender's wait has its own count
/// ([`SEND_STATS`]).
fn sender_wait(done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    let _waiting = crate::timeline::span("waiting for landings: lists in the air");
    while !done(&line) {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`relay`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
struct RelayFetch {
    list: Prelude,
    /// With [`relay_copy`]: the card's copy queue, which `list` is for.
    queue: Option<ID3D12CommandQueue>,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Buffer, mapping, bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
    /// Pieces caught while a later flight was writing them.
    suspects: torn::Suspects,
    /// What earlier fetches brought of flights not landed yet.
    had: crate::land::Had,
}

fn relay_timing() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var_os("VICTORY_RELAY_TIMING").is_some_and(|v| v == "1")
    });
    *ON
}

/// The thread that lands flights ([`relay`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists and looking at what queues hold are left to [`late_helper`].
fn relay_worker() {
    crate::cores::keep_on_fast_cores("victory-relay");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead (VICTORY_RELAY=1)"));
    };
    let mut fetch: Option<RelayFetch> = None;
    loop {
        let next = {
            let mut line = line();
            loop {
                if line.line.is_empty() {
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                let fences: Vec<Option<u64>> = line
                    .line
                    .iter()
                    .map(|l| match l {
                        Late::Run(flight) => Some(flight.fence),
                        _ => None,
                    })
                    .collect();
                // SAFETY: a plain query.
                let completed = unsafe { host.fence.GetCompletedValue() };
                let n = landable(&fences, completed);
                if n == 0 {
                    // The first thing is a flight the card has not run.
                    break Err(fences[0].unwrap_or(0));
                }
                line.settling = true;
                let items: Vec<Late> = line.line.drain(..n).collect();
                line.taking = n as u64;
                line.in_hand = items
                    .iter()
                    .filter_map(|l| match l {
                        Late::Write(at, what, bytes) => Some((*at, *what, *bytes)),
                        _ => None,
                    })
                    .collect();
                if card_steps::stage() > 0 {
                    line.landing = card_steps::writers(&items);
                }
                break Ok(items);
            }
        };
        match next {
            Ok(items) => host.relay_land(items, &mut fetch),
            Err(target) => {
                let waiting = std::time::Instant::now();
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(Some(target));
                // SAFETY: the host's fence and this thread's event.
                unsafe { wait_host_fence(&host.fence, target, event, "relay") };
                let fence_us = waiting.elapsed().as_micros() as u64;
                RELAY_STATS[2].fetch_add(fence_us, Ordering::Relaxed);
                if fence_us >= 5_000 && relay_timing() {
                    tracing::info!(target, fence_us, "slow relay fence wait");
                }
            }
        }
    }
}

/// [`relay`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards). In two steps:
/// what is to be looked through and what of it differs ([`RelayBack::look`],
/// which needs nothing that the fetch from the card's memory brings), and
/// the merge.
struct RelayBack {
    work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    found: Option<Vec<Vec<(usize, usize)>>>,
}

fn relay_hand_back(back: &[Declared]) -> RelayBack {
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        for &(from, to) in &spans {
            shadow.relay_compared(from, to - from);
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    RelayBack { work, found: None }
}

impl RelayBack {
    /// Looks the ranges through, once; its time counts as `stat`.
    fn look(&mut self, stat: usize) {
        if self.work.is_empty() || self.found.is_some() {
            return;
        }
        let scanning = std::time::Instant::now();
        // Looked through without a lock: a piece that changes meanwhile (a
        // later flight writing, the title's bytes going in) is found now or
        // by that flight's landing, and the merge looks again under the
        // lock.
        self.found = Some(crate::shadow::find_all(&self.work));
        crate::land::spent(stat, scanning);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    }

    /// What differs goes into title memory.
    fn merge(mut self) {
        use crate::land;
        self.look(land::stat::SCAN);
        let Some(found) = self.found else {
            return;
        };
        let merging = std::time::Instant::now();
        let mut written: Vec<u64> = Vec::new();
        if land::on() {
            // Pieces in the same block of title memory in one job, in order.
            let pieces: Vec<(usize, usize, usize)> =
                found.iter().enumerate().flat_map(|(i, found)| found.iter().map(move |&(at, n)| (i, at, n))).collect();
            let start = |i: usize| self.work[i].0.span().0 as usize;
            let mut order: Vec<usize> = (0..pieces.len()).collect();
            order.sort_by_key(|&p| (start(pieces[p].0) + pieces[p].1) / crate::land::BLOCK);
            let cut: Vec<(usize, usize)> = order.iter().map(|&p| (start(pieces[p].0) + pieces[p].1, pieces[p].2)).collect();
            let jobs = land::jobs(&cut);
            let put: Vec<std::sync::atomic::AtomicU64> = self.work.iter().map(|_| Default::default()).collect();
            land::each(jobs.len(), &|j| {
                let working = std::time::Instant::now();
                let mut notes = land::Notes::default();
                for &p in &order[jobs[j].clone()] {
                    let (i, at, n) = pieces[p];
                    put[i].fetch_add(self.work[i].0.land_back(at, n, &mut notes), Ordering::Relaxed);
                }
                notes.flush();
                land::spent(land::stat::BACK_ALL, working);
            });
            land::count(land::stat::JOBS, jobs.len() as u64);
            written.extend(put.iter().map(|p| p.load(Ordering::Relaxed)));
        } else {
            let (mut now, mut title) = (Vec::new(), Vec::new());
            for ((shadow, ..), found) in self.work.iter().zip(found) {
                let merge = |(at, n)| shadow.relay_merge(at, n, &mut now, &mut title) as u64;
                written.push(found.into_iter().map(merge).sum());
            }
        }
        land::spent(land::stat::BACK, merging);
        for ((_, from, to), written) in self.work.iter().zip(written) {
            COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written as usize);
            let _ = (from, to);
        }
    }
}

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one.
fn late_line(frames: f64) {
    if !late() {
        return;
    }
    let sends: Vec<f64> = SEND_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if sends[0] > 0.0 || split_send() {
        tracing::info!(
            "the thread that sends prepared submissions, per frame (VICTORY_SUBMIT_SPLIT): {:.1} sent, it worked {:.1} ms, \
             {:.1} of them waiting for landings; other submissions waited {:.1} ms for it",
            sends[0],
            sends[1] / 1000.0,
            sends[2] / 1000.0,
            sends[3] / 1000.0
        );
    }
    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles ({:.1} flights each time), {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1} (pages remapped under flights' writes {:.1}), the card had run them {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         a texture {:.1}), a step of ours {:.1}, {} lists in the air {:.1}, \
         bottom-of-pipe writes (VICTORY_LATE_WAIT_WRITES=0) {:.1}, a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        if s[1] > 0.0 { s[11] / s[1] } else { 0.0 },
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[18],
        s[WHY_CARD_DONE],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        s[WHY_RUN],
        late_most(),
        s[WHY_MOST],
        s[WHY_WRITES],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    if send_free_first() {
        let f: Vec<f64> = FREE_FIRST.iter().map(|f| f.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "submissions cut in front of their first list that waits for flights, per frame (VICTORY_SEND_FREE_FIRST=1): {:.1},              {:.1} lists sent in front of {:.1}",
            f[0],
            f[1],
            f[2]
        );
    }
    if cut_waiting_on() {
        tracing::info!("joined submissions cut before a part that waits for flights, per frame (VICTORY_CUT_WAITING=1): {:.1}", s[19]);
    }
    {
        let w: Vec<f64> = LATE_WAITED.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        tracing::info!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             the card had run them {:.1}, a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, a step of ours {:.1}, lists in the air {:.1}, bottom-of-pipe writes {:.1}, a blocking fence wait {:.1}, \
             a reason with no place of its own: {:.1} and {:.1} (a wait that landed outside the WHY_ places above; \
             they were counted in the total but never named until now)",
            w[WHY_SYNC],
            w[WHY_CARD_DONE],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_RUN],
            w[WHY_MOST],
            w[WHY_WRITES],
            w[WHY_FENCE],
            w[0],
            w[1],
        );
        let reads: Vec<f64> = READ_WAITED.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        let named: f64 = reads.iter().sum();
        tracing::info!(
            "of the title memory read wait, per frame, by what was read: {} ({} in all, against {:.1} ms for why read)",
            READ_KINDS
                .iter()
                .zip(&reads)
                .map(|(name, ms)| format!("{name} {ms:.1} ms"))
                .collect::<Vec<_>>()
                .join(", "),
            format!("{named:.1} ms"),
            w[WHY_READ],
        );
    }
    if wait_split() {
        let w: Vec<f64> = WAIT_SPLIT.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64).collect();
        let waits = w[0] + w[2];
        if waits > 0.0 {
            tracing::info!(
                "waits for landings over title memory read or changed, per frame (VICTORY_WAIT_SPLIT=1): {:.2} begun after the card had run every flight ({:.1} ms, the landing alone), {:.2} begun with flights still on the card ({:.1} ms), {:.1} flights in the line when a wait began (mean over waits)",
                w[0] / frames,
                w[1] / 1000.0 / frames,
                w[2] / frames,
                w[3] / 1000.0 / frames,
                w[4] / waits,
            );
        }
    }
    if relay() {
        let r: Vec<f64> = RELAY_STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "the relay per frame (VICTORY_RELAY=1): {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it); {}",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
            graveyard(frames),
        );
        let idle = RELAY_IDLE_WAITS.load(Ordering::Relaxed);
        if idle > 0 {
            tracing::info!("waits for landings given up with nothing left to land: {idle} since the start");
        }
        if send::own() {
            let private_mib = crate::shadow::PRIVATE_CPU_BYTES.load(Ordering::Relaxed) >> 20;
            if private_mib != 0 {
                tracing::info!(private_mib, "CPU mirrors in pageable process memory");
            }
            let t: Vec<f64> = send::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
            tracing::info!(
                "bytes of submissions' own sent up per frame (VICTORY_SEND_OWN): {:.1} MB in {:.0} runs, {:.0} words in scatters; {:.2} ms \
                 taking them out of the CPU sides",
                t[0] / (1 << 20) as f64,
                t[1],
                t[2],
                t[3] / 1000.0,
            );
        }
        let t: Vec<f64> = torn::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        if t[0] > 0.0 {
            tracing::info!(
                "fetched pieces checked per frame (VICTORY_FETCH_CHECK): {:.1}, of which {:.2} were not what their flight ended                  with (caught while a later flight was at them, or title bytes went up meanwhile); {:.2} were found whole when                  fetched again",
                t[0],
                t[1],
                t[2],
            );
        }
    }
    crate::land::log(frames);
    if place::on() {
        let t: Vec<f64> = place::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        let constants = place::CONSTANTS.swap(0, Ordering::Relaxed) as f64 / frames;
        tracing::info!(
            "title buffer copies at their place in the lists, per frame (VICTORY_COPIES_IN_PLACE): {:.1} of {:.1} KB, {:.1} of them out \
             of what shaders wrote; {:.2} copies into textures out of what shaders wrote; {:.1} constants read in place; {:.2} fills \
             that took a copy's bytes (VICTORY_FORWARD_PLACED={})",
            t[0],
            t[1] / 1024.0,
            t[2],
            t[3],
            constants,
            t[4],
            u8::from(place::forward_on()),
        );
    }
    place::log_narrow(frames);
    card_steps::log(frames);
    crate::barstat::log(frames);
    crate::port::log(frames);
    image::log(frames);
    crate::port_cbv::log(frames);
    crate::picked::log(frames);
    #[cfg(feature = "diagnostics")]
    log_blame(frames);
    #[cfg(feature = "diagnostics")]
    fill_wait::log(frames);
    if late_exact() {
        let [pages, runs, bytes, read, in_parts] = crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::info!(
            "title bytes put in under flights' shader writes per frame (VICTORY_LATE_WAIT=2): {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB, {:.2} MB of title memory read, {:.2} MB of it in parts written since the copy took them \
             (VICTORY_UNDER_PARTS)",
            bytes / (1 << 20) as f64,
            read / (1 << 20) as f64,
            in_parts / (1 << 20) as f64
        );
        // The frame-rate line's "putting the title's bytes under flights'
        // writes", split by the phases of each range's turn.
        let [asking, locks, comparing, noting] = crate::shadow::merged_times().map(|ns| ns as f64 / 1e6 / frames);
        tracing::info!(
            "of that, per frame, by the submitting thread's clock: {asking:.2} ms asking what was written and listing the pages, {locks:.2} ms waiting for the locks of the copies' references, {comparing:.2} ms comparing and putting in, {noting:.2} ms noting the changed runs"
        );
    }
}

pub(crate) mod aside;
mod frame_log;
mod long_frame;
pub(crate) mod awake;
#[cfg(test)]
mod bus;
mod card_steps;
mod grave;
#[cfg(feature = "diagnostics")]
mod fill_wait;
// Read only by the device-removed report, which the diagnostics feature builds; its own
// tests run in every build.
#[cfg(any(feature = "diagnostics", test))]
pub(crate) mod indirects;
mod font;
mod lean;
mod memory_sample;
pub(crate) mod short;
mod lazy;
pub(crate) mod gaps;
mod menu;
pub use menu::{settings_pad_capture, settings_pad_key};
mod panel;
pub(crate) mod place;
mod pacing;
mod present_watch;
pub(crate) mod stage_times;
mod recycle;

/// A buffer of at least `size` bytes for one recording of a list: taken
/// again from [`recycle`] (`VICTORY_BUFFER_POOL=1`) or made by `make`. Its
/// bytes may be another recording's: for callers that write all they read.
fn recycled(
    kind: recycle::Kind,
    size: u64,
    make: impl FnOnce(u64) -> Option<(ID3D12Resource, *mut u8)>,
) -> Option<(ID3D12Resource, *mut u8)> {
    let Some(class) = recycle::class(size).filter(|_| recycle::on()) else {
        return make(size);
    };
    if let Some(taken) = recycle::take(kind, class) {
        return Some(taken);
    }
    let (buffer, data) = make(class)?;
    recycle::keep(kind, class, &buffer, data);
    Some((buffer, data))
}
mod image;
mod send;
mod send_thread;
pub(crate) mod sets;
pub(crate) use send::{goes_as_words, own as own_sends, words_under};
pub(crate) mod call_stamps;
pub(crate) mod program_stamps;
#[cfg(feature = "diagnostics")]
pub(crate) mod spans;
mod torn;
#[cfg(feature = "diagnostics")]
mod traffic;
pub(crate) mod two_queues;
pub(crate) mod upcheck;
mod uav_pool;
mod upq;
#[cfg(feature = "diagnostics")]
mod stamps;
#[cfg(feature = "diagnostics")]
pub(crate) use stamps::{timeline_ready, timeline_restart, timeline_stamps};

#[cfg(test)]
mod late_tests {
    use super::{continues, join_ranges, touches};

    /// Copies join only when both ends continue and the whole does not
    /// overlap itself.
    #[test]
    fn copies_join_only_end_to_end_and_apart() {
        // (destination, source, bytes)
        assert!(continues((1000, 5000, 16), (1016, 5016, 32)));
        assert!(continues((5000, 1000, 16), (5016, 1016, 32)));
        // A gap, or only one side continues.
        assert!(!continues((1000, 5000, 16), (1020, 5016, 32)));
        assert!(!continues((1000, 5000, 16), (1016, 5020, 32)));
        assert!(!continues((1000, 5000, 16), (1000, 5000, 16)));
        // Together they would overlap: the second reads what the first wrote.
        assert!(!continues((1000, 1016, 16), (1016, 1032, 16)));
        assert!(!continues((1016, 1000, 16), (1032, 1016, 16)));
        // They touch without overlapping.
        assert!(continues((1000, 1032, 16), (1016, 1048, 16)));
        assert!(!continues((usize::MAX - 8, 0, 8), (0, 8, 8)));
    }

    /// Ranges are found by what they hold, not by where they start, and a
    /// range that only touches another's end does not touch it.
    #[test]
    fn ranges_touch_where_they_overlap() {
        let mut ranges = Vec::new();
        join_ranges(&mut ranges, [(40, 50), (10, 20), (20, 25), (45, 60), (7, 7)]);
        assert_eq!(ranges, [(10, 25), (40, 60)]);
        join_ranges(&mut ranges, [(25, 40)]);
        assert_eq!(ranges, [(10, 60)]);
        let ranges = [(10usize, 25usize), (40, 60), (100, 101)];
        for (from, to, hit) in [
            (0, 10, false),
            (0, 11, true),
            (24, 25, true),
            (25, 40, false),
            (25, 41, true),
            (59, 200, true),
            (60, 100, false),
            (100, 101, true),
            (101, 500, false),
            (30, 30, false),
            (50, 50, false),
        ] {
            assert_eq!(touches(&ranges, from, to), hit, "{from}..{to}");
        }
        assert!(!touches(&[], 0, usize::MAX));
    }
}

/// Whether a title buffer copy that continues the one recorded before it
/// in its list becomes one step with it (`VICTORY_JOIN_COPIES=1`; off by
/// default).
///
/// Each copy is done at submission through the kernel, which reports a
/// page that is not there instead of faulting (`copy_mapped`), tells the
/// write watch and the guards, and ends the refreshes gathered so far: a
/// call into the kernel for some 480 bytes, 14,042 times a frame in run 86
/// (6.8 MB; "moves 19 ms" with the refreshes' own reads). How many of them
/// continue the one before is counted either way and said on its own line
/// with the frame rate; the switch is worth that many kernel calls.
///
/// Joined, the same bytes move: [`continues`] joins only copies whose
/// ranges, taken together, do not overlap, and nothing is recorded between
/// two steps that follow each other. What differs: a page that is not
/// mapped now fails the joined copy as a whole (it then goes page by page,
/// zeros for what cannot be read, as a single copy does), where before
/// only the copy that held it did.
fn join_copies() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_COPIES").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line: title buffer copies recorded, and those
/// that continue the one before ([`join_copies`]).
static COPIES_JOINED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether the copy `next` (destination, source, bytes) goes on exactly
/// where `last` ended, source and destination both, and the two as one do
/// not overlap (source over destination): then one copy of both moves the
/// bytes the two would move in turn.
fn continues(last: (usize, usize, usize), next: (usize, usize, usize)) -> bool {
    let ((d, s, n), (dst, src, len)) = (last, next);
    let Some(all) = n.checked_add(len) else {
        return false;
    };
    d.checked_add(n) == Some(dst)
        && s.checked_add(n) == Some(src)
        && (d.checked_add(all).is_some_and(|end| end <= s) || s.checked_add(all).is_some_and(|end| end <= d))
}

/// See [`HostList::defer_gpu_write`].
fn declare_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DECLARE_ONCE").map_or(true, |v| v != "0"))
}

/// Whether constant views of the same bytes share a copy
/// ([`HostList::constants_held`], `VICTORY_CBV_ONCE=1`).
fn cbv_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_CBV_ONCE"))
}

#[derive(Default)]
struct DeclaredScratch {
    places: ByCopy<usize>,
    seen: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
}

thread_local! {
    /// Empty tables reused by consecutive collections on this thread.
    static SPARE_DECLARED: std::cell::Cell<Option<DeclaredScratch>> = const { std::cell::Cell::new(None) };
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// One list's lock at a time: a submission may name a list twice.
fn declared_writes(runs: &[&HostList]) -> Vec<Declared> {
    let mut back: Vec<Declared> = Vec::new();
    let mut scratch = SPARE_DECLARED.take().unwrap_or_default();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::GpuWrite(shadow, address, len) = step {
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                if !scratch.seen.insert((key, *address, *len)) {
                    continue;
                }
                let i = *scratch.places.entry(key).or_insert_with(|| {
                    back.push((shadow.clone(), Vec::new()));
                    back.len() - 1
                });
                back[i].1.push((*address, *address + *len));
            }
        }
    }
    scratch.places.clear();
    scratch.seen.clear();
    SPARE_DECLARED.set(Some(scratch));
    back
}

/// The walls trace (`VICTORY_WALLS_TRACE=1` or `2`; off by default): log
/// lines that say what the title's CPU was given while it decided whether
/// the camera is in a room. The values of the small read-backs
/// ([`read_backs`]), the frame's main pass by scissor rectangle with its
/// culling dispatches (`draw.rs`, `walls_census`), the shader-written
/// buffers merged into title memory (`shadow.rs`, `walls_merged`), host
/// copies found stale after their refresh (`shadow.rs`; only with
/// `VICTORY_REFRESH_CHECK=1` as well: it costs about 100 ms a frame), and, in the
/// runtime, the read requests that fail (with 2: every request).
pub(crate) fn walls_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WALLS_TRACE").is_some_and(|v| v == "1" || v == "2"))
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    // Textures shaders wrote that the title reads on the CPU
    // ([`crate::texback`]).
    for back in &list.deferred().texture_backs {
        crate::texback::land(back);
    }
    for (buffer, at, [row, rows, pitch]) in &list.deferred().backs {
        let stride = row.next_multiple_of(256);
        let needed = rows.saturating_sub(1) * stride + *row;
        if needed > buffer.capacity() as usize {
            continue;
        }
        let from = buffer.data();
        // SAFETY: a persistently mapped read-back buffer of ours, written by
        // the list that has run; the title's destination holds every row
        // (checked when the copy was recorded).
        unsafe {
            for line in 0..*rows {
                std::ptr::copy_nonoverlapping(from.add(line * stride), (*at as *mut u8).add(line * pitch), *row);
            }
            // The walls trace: what the title is handed (one row of at
            // most 24 values: its 5x1 and 1x1 float targets).
            if walls_trace() && *rows == 1 && *row <= 96 {
                let mut values = [0f32; 24];
                std::ptr::copy_nonoverlapping(from, values.as_mut_ptr().cast::<u8>(), *row & !3);
                tracing::info!(
                    frame = crate::frame::current(),
                    to = format_args!("{:#x}", *at),
                    bytes = *row,
                    values = ?&values[..*row / 4],
                    "walls trace: a read-back lands in title memory"
                );
            }
        }
    }
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
fn hand_back(back: &[Declared]) {
    if crate::shadow::wide_back() {
        // Every range first (the pieces that differ, found on several
        // threads), then the merges, in order, as below.
        let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
        for (shadow, declared) in back {
            if shadow.carded() {
                continue;
            }
            let mut sorted = declared.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
        }
        #[cfg(feature = "diagnostics")]
        let scanning = std::time::Instant::now();
        let found = crate::shadow::find_all(&work);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
        for ((shadow, from, to), found) in work.iter().zip(found) {
            let written = shadow.copy_back_with(*from, to - from, Some(found));
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written);
        }
        for (shadow, declared) in back {
            shadow.copy_back_done(declared);
        }
        return;
    }
    for (shadow, declared) in back {
        if shadow.carded() {
            // Done before (`Host::card_back`).
            shadow.copy_back_done(declared);
            continue;
        }
        // Each byte compared once: the world declares dozens of views
        // of its 174 MB heap that overlap almost entirely, and comparing
        // every one whole was gigabytes a frame (0.3-0.5 s) for the few
        // MB shaders wrote. Only ranges that overlap or touch are
        // joined: what lies between two was not given to shaders (the
        // snapshot does not hold it).
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        for (from, to) in spans {
            let written = shadow.copy_back(from, to - from);
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
        }
        shadow.copy_back_done(declared);
    }
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host depth bounds support");
            supported
        })
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list();
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list for a prelude.
    fn make_prelude(&self) -> Option<Prelude> {
        // When the system says it is out of memory (the PC's memory the card
        // may use can be full while the PC has plenty), the spares are
        // freed and it is asked once more.
        // SAFETY: plain object creation.
        let (made, _): (windows::core::Result<Prelude>, u64) = make_or_free_and_retry(
            || unsafe {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            },
            free_all_spares,
        );
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => {
                PRELUDES_ALIVE.fetch_add(1, Ordering::Relaxed);
                Some(prelude)
            }
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, "no host list for a prelude");
                None
            }
        }
    }

    fn make_list(&self) -> windows::core::Result<HostList> {
        // As in `make_prelude`: out of memory frees the spares and asks once more,
        // and the refusal is noted so the sweep and the pools hold back.
        let (made, _) = make_or_free_and_retry(
            // SAFETY: plain object creation.
            || unsafe {
                let allocator: ID3D12CommandAllocator = self
                    .device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &allocator,
                    None,
                )?;
                Ok((allocator, list))
            },
            free_all_spares,
        );
        let (allocator, list) = made.inspect_err(crate::residency::allocation_error)?;
        {
            let prelude = Mutex::new(None);
            if !lazy_prelude() {
                *prelude.lock().unwrap_or_else(|e| e.into_inner()) = self.make_prelude().map(|p| (p, now_ms()));
            }
            #[cfg(feature = "diagnostics")]
            let notes = std::sync::Arc::<Mutex<Vec<Note>>>::default();
            let pipelines = std::sync::Arc::<Mutex<std::collections::BTreeSet<String>>>::default();
            #[cfg(feature = "diagnostics")]
            let indirects = indirects::Shared::default();
            #[cfg(feature = "diagnostics")]
            if dred_on() || dred_light() {
                static NUMBER: AtomicU32 = AtomicU32::new(0);
                let number = NUMBER.fetch_add(1, Ordering::Relaxed);
                name(&list, || format!("victory host list {number}"));
                let mut all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                if number.is_multiple_of(256) {
                    all.retain(|_, l| l.0.strong_count() > 0);
                }
                all.insert(
                    number,
                    (
                        std::sync::Arc::downgrade(&notes),
                        std::sync::Arc::downgrade(&pipelines),
                        std::sync::Arc::downgrade(&indirects),
                    ),
                );
            }
            // The list is open and empty: its run is timed from here.
            let meter = crate::cardmeter::begin(&list, crate::cardmeter::Kind::Lists).raw();
            Ok(HostList {
                allocator: Mutex::new((allocator, now_ms())),
                list,
                deferred: Mutex::default(),
                scratch: Mutex::default(),
                shared_scratch: Mutex::new(Scratch::shared()),
                states: Mutex::default(),
                twins: Mutex::default(),
                alias_tracker: Mutex::default(),
                pending_discards: Mutex::default(),
                has_prelude_uploads: std::sync::atomic::AtomicBool::new(false),
                has_twins: std::sync::atomic::AtomicBool::new(false),
                prelude,
                pipelines,
                #[cfg(feature = "diagnostics")]
                indirects,
                budget: OnceLock::new(),
                card_budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                batch_args: Mutex::default(),
                coming: Mutex::default(),
                epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                title_calls: std::sync::atomic::AtomicU64::new(0),
                indirect_run: Mutex::default(),
                holding: std::sync::atomic::AtomicBool::new(false),
                has_placed: std::sync::atomic::AtomicBool::new(false),
                upscale: std::sync::atomic::AtomicU64::new(0),
                hudless: std::sync::atomic::AtomicU64::new(0),
                left_open: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
                mesh_bound: std::sync::atomic::AtomicBool::new(false),
                rests: std::sync::atomic::AtomicU64::new(0),
                _alive: Counted::new(),
                meter: AtomicU32::new(meter),
                pipeline_meter: AtomicU32::new(u32::MAX),
                program_run: Mutex::new(None),
                #[cfg(feature = "diagnostics")]
                notes,
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: a plain fence on our device.
                let fence = unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
                Some(CardClock {
                    fence,
                    state: Mutex::new((0, None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("victory-card-clock".into()).spawn(move || card_clock_watch(clock)) {
                tracing::warn!(error = %e, "no thread for the card's clock: the frame line's idle times stay 0");
            }
        });
        Some(clock)
    }

    /// Lists of ours just went to the queue: the clock's signal goes
    /// behind them, and an idle stretch of the card, if one was under way,
    /// ends here ([`CARD_CLOCK_US`]).
    fn card_sent(&self) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        // Invalidate an older observation even if the new signal fails. The watcher can
        // only open the next gap after observing this value with no later send.
        state.0 += 1;
        let target = state.0;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queue.Signal(&clock.fence, target) };
        if let Some((since, worked_then)) = state.1.take() {
            gaps::change(gaps::Change::Empty(false));
            crate::timeline::point("queue empty interval ends", target);
            CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made aside ([`made_aside`]) at the first ask.
    /// A copy goes to the card's memory only if it has: a buffer made before
    /// then keeps its copy in the PC's memory.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<Option<()>> = OnceLock::new();
        static ASKED: std::sync::Once = std::sync::Once::new();
        made_aside(&READY, &ASKED, "victory-card-compare", || match host()?.make_card_work() {
            Ok((shared, work)) => {
                let _ = CARD_SHARED.set(shared);
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                Some(())
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                None
            }
        })
        .is_some()
    }

    fn make_card_work(&self) -> windows::core::Result<(CardShared, CardWork)> {
        // The system's compiler, then DXC (Wine's builtin refuses it).
        let code = crate::hlsl::compile_for("card compare", CARD_COMPARE, "main", "cs_5_1")?;
        let batch_code = crate::hlsl::compile_for("card compare batch", CARD_COMPARE_BATCH, "main", "cs_5_1")?;
        let list = || self.make_prelude().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission. Twice that for `[piece, out_at_bytes]` batch jobs.
        const RESULTS: u64 = 1 << 20;
        const JOBS: u64 = RESULTS * 2;
        let (differs, data) = self.shared_buffer(RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        let (jobs, jobs_data) = self.upload_buffer_own(JOBS).ok_or_else(windows::core::Error::empty)?;
        name(&jobs, || "card compare batch jobs".into());
        // SAFETY: the blobs' own bytes; each root signature is inside its
        // shader.
        unsafe {
            let bytes = code.as_slice();
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            let batch_bytes = batch_code.as_slice();
            let batch_root: ID3D12RootSignature = self.device.CreateRootSignature(0, batch_bytes)?;
            let batch_pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&batch_root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: batch_bytes.as_ptr().cast(),
                    BytecodeLength: batch_bytes.len(),
                },
                ..Default::default()
            })?;
            #[cfg(feature = "diagnostics")]
            name(&pso, || crate::replay::play::COMPARE.into());
            #[cfg(feature = "diagnostics")]
            name(&batch_pso, || crate::replay::play::COMPARE_BATCH.into());
            Ok((
                CardShared {
                    root,
                    pso,
                    batch_root,
                    batch_pso,
                    jobs: (jobs, jobs_data as usize, JOBS),
                    differs: (differs, data as usize, RESULTS),
                },
                CardWork {
                    sync: vec![list()?],
                    check: vec![list()?],
                    fetch: list()?,
                    fetched: None,
                    jobs_taken: 0,
                    taken: 0,
                    out: 0,
                },
            ))
        }
    }

    /// The two lists a plan for copies in the card's memory needs, from the pools
    /// or made, taken before anything of the plan is: the plan then cannot end for
    /// want of a list, and the copies it takes are not lost to one. `None` at
    /// once without copies in the card's memory or before the card's work is made.
    ///
    /// When neither the pools nor the system give a list, `wait` is called (it
    /// lets the flights in the line land; what counts and says a wait is the caller's,
    /// as `wait` may be a no-op) and they are asked again: each list is
    /// in a pool, in a plan of a flight in the line, or in a take, and none is
    /// destroyed, so after the landings both pools hold at least one.
    ///
    /// Thread: the submitting thread, under the submission lock (the only one that
    /// takes from the pools; `Host::card_done` gives back from the landing thread).
    fn card_lists(&self, wait: &mut dyn FnMut()) -> Option<CardLists> {
        if !crate::shadow::cards() {
            return None;
        }
        // One lock for the first look and the first take: no card work (not made
        // yet) is `None` at once. (The lock is not held while a list is made: that
        // is a call into the driver.)
        let mut first = Some(match CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            Some(work) => (work.sync.pop(), work.check.pop()),
            None => return None,
        });
        let (sync, check) = short::reserve_pair(
            &mut || match first.take() {
                Some(taken) => taken,
                None => match CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    Some(work) => (work.sync.pop(), work.check.pop()),
                    None => (None, None),
                },
            },
            &mut || self.make_prelude(),
            wait,
            &mut |is_check, list| self.card_list_back(is_check, list),
        )?;
        Some(CardLists { sync, check })
    }

    /// A plan's list back to its pool ([`Host::card_lists`]).
    fn card_list_back(&self, is_check: bool, list: Prelude) {
        if let Some(work) = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            if is_check { work.check.push(list) } else { work.sync.push(list) }
        }
    }

    /// Both lists of a plan that did not need them, back to their pools.
    fn card_lists_back(&self, lists: CardLists) {
        let CardLists { sync, check } = lists;
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(work) = work.as_mut() {
            work.sync.push(sync);
            work.check.push(check);
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    /// `picked`: ranges that may be written too, and ranges to look at
    /// (`crate::picked`).
    fn card_before(
        &self,
        declared: &[Declared],
        picked: &crate::picked::Ranges,
        flown: bool,
        lists: Option<CardLists>,
    ) -> Option<CardPlan> {
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = relay().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let take = self.card_take(declared, picked, order.as_deref_mut(), lists)?;
        self.card_record(take, order, flown)
    }

    /// [`Host::card_before`]'s first half: what changed on the copies' CPU
    /// sides is taken, numbered with `order` (the order of the queue, which
    /// the caller holds), with its bytes as they are now ([`send`]); copies
    /// declared for the first time get the buffers of their hashes.
    fn card_take(
        &self,
        declared: &[Declared],
        picked: &crate::picked::Ranges,
        order: Option<&mut u64>,
        lists: Option<CardLists>,
    ) -> Option<CardTake> {
        use std::sync::Arc;
        // (Every way out below that makes no take gives the lists back.)
        if !crate::shadow::cards() {
            if let Some(lists) = lists {
                self.card_lists_back(lists);
            }
            return None;
        }
        // The ranges this submission's shaders may write, per copy.
        let declared: Vec<Declared> = declared.iter().filter(|(shadow, _)| shadow.carded()).cloned().collect();
        let declared = if crate::picked::lands() { crate::picked::with(declared, &picked.written) } else { declared };
        // (Of a copy with a declared range here, that says it.)
        let looked: Vec<crate::picked::Range> =
            picked.looked.iter().filter(|l| !declared.iter().any(|(s, _)| Arc::ptr_eq(s, &l.0))).cloned().collect();
        let sent_as = match order {
            Some(order) => {
                *order += 1;
                *order
            }
            None => 0,
        };
        let gathering = crate::timeline::span("copies in the card's memory: what changed");
        let began = std::time::Instant::now();
        let mut dirty = crate::shadow::card_dirty(sent_as);
        lean::card_part(lean::CardPart::Dirty, began);
        gathering.end();
        if declared.is_empty() && dirty.is_empty() && looked.is_empty() {
            if let Some(lists) = lists {
                self.card_lists_back(lists);
            }
            return None;
        }
        // (Not under CARD_WORK's lock, which the thread that sends holds while
        // it records: the work is made once, before any copy is the card's.)
        if !self.card_ready() {
            if let Some(lists) = lists {
                self.card_lists_back(lists);
            }
            return None;
        }
        // The lists, if the submission did not have them yet (the card's work is
        // first made during this one). Asked without waiting: a wait here is a wait
        // under the lock of the order of the queue. Without them the plan is not
        // made: what was taken goes up with the next submission, and this one goes
        // without its sync and compare.
        let Some(lists) = lists.or_else(|| self.card_lists(&mut || {})) else {
            for (shadow, ranges) in &dirty {
                for &(a, b) in ranges.iter() {
                    shadow.resend(a, b);
                }
            }
            short::COUNTS[1].fetch_add(1, Ordering::Relaxed);
            if short::said(1) {
                tracing::error!("no host list for the copies in the card's memory: this submission goes without its sync and compare; what changed goes up with the next");
            }
            return None;
        };
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for shadow in declared.iter().map(|d| &d.0).chain(looked.iter().map(|l| &l.0)) {
            if shadow.card_make_before(|size| {
                let before = self.uav_buffer(crate::shadow::card_hash_bytes(size))?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Arc::new(Vec::new())));
                }
            }
        }
        // The bytes as they are now, whatever later submissions put there.
        let taking = crate::timeline::span("copies in the card's memory: taken");
        let began = std::time::Instant::now();
        let own = if send::own() { send::take(self, &dirty) } else { None };
        lean::card_part(lean::CardPart::Take, began);
        taking.end();
        Some(CardTake {
            lists,
            declared,
            looked,
            sent_as,
            dirty,
            whole,
            own,
        })
    }

    /// [`Host::card_before`]'s second half: the list that sends what was
    /// taken goes to the queue (`order`, if held, is let go once it is
    /// there), and the compare of the declared ranges is recorded.
    fn card_record(&self, take: CardTake, order: Option<std::sync::MutexGuard<'_, u64>>, flown: bool) -> Option<CardPlan> {
        use std::sync::Arc;
        let CardTake {
            lists,
            declared,
            looked,
            sent_as,
            dirty,
            whole,
            own,
        } = take;
        let CardLists { sync, check } = lists;
        let Some(shared) = CARD_SHARED.get() else {
            self.card_lists_back(CardLists { sync, check });
            return None;
        };
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        let mut looks = None;
        let mut upload_slot = None;
        // Whether this plan is counted out yet (`take_card_jobs`).
        let mut out_counted = false;
        let mut fallback_uploads = Vec::new();
        if !dirty.is_empty() {
            let _recording = crate::timeline::span("copies in the card's memory: the list");
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    let recording = std::time::Instant::now();
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    let timed = crate::cardmeter::begin(list, crate::cardmeter::Kind::Sync);
                    if upcheck::on() {
                        looks = upcheck::record(self, list, &dirty);
                    }
                    // Every copy first, then one barrier call, then every
                    // pass: a wait between each copy and its pass had the
                    // card do them one after the other.
                    let mut sent = Vec::new();
                    let mut transitioned = Vec::new();
                    if let Some(own) = &own {
                        // Only the private snapshot is immutable for the entire
                        // asynchronous transfer. Keep shared staging on DIRECT.
                        if upq::on() && looks.is_none() {
                            let (source, used) = own.source();
                            if upq::wants(used) {
                                upload_slot = upq::send(self, &self.queue, source, used);
                                if upload_slot.is_none() && used != 0 {
                                    upq::fallback();
                                }
                            }
                        }
                        own.record(self, list, &dirty, |shadow| looks.as_ref().is_some_and(|l| l.hold(shadow)),
                            upload_slot.as_ref().and_then(upq::Slot::bounce));
                    }
                    for (shadow, ranges) in &dirty {
                        let Some((staging, before, _)) = shadow.card_sides() else {
                            continue;
                        };
                        if own.is_none() && !ranges.is_empty() {
                            if let Some(staging) = staging {
                                for &(a, b) in ranges.iter() {
                                    list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64);
                                }
                            } else {
                                let upload = self.snapshot_private_ranges(list, &shadow.buffer, shadow.card_data(), ranges);
                                fallback_uploads.push(upload);
                            }
                        }
                        let bytes: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
                        crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                        crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        traffic::moved(traffic::UP, shadow.span(), ranges.iter().copied());
                        if own.is_none() && before.is_some() && !ranges.is_empty() {
                            let raw = shadow.buffer.as_raw();
                            if !transitioned.contains(&raw) {
                                transitioned.push(raw);
                                sent.push(transition(
                                    &shadow.buffer,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                ));
                            }
                        }
                    }
                    if !sent.is_empty() {
                        crate::barstat::rb(list, &sent);
                    }
                    let mut bound_batch: Option<bool> = None;
                    let batch_enabled = card_batch();
                    let differs_gpu = shared.differs.0.GetGPUVirtualAddress();
                    let jobs_gpu = shared.jobs.0.GetGPUVirtualAddress();
                    let jobs_cap = (shared.jobs.2 / 8) as u32;
                    for (shadow, ranges) in &dirty {
                        let (Some(before_gpu), size) = (shadow.card_before_gpu(), shadow.card_hash_size()) else {
                            continue;
                        };
                        // No twin (it cost the card the copy's size again,
                        // 399 MB in run 75): `before` holds a 128-bit hash
                        // of each 64 KiB piece. The pieces just sent up are
                        // hashed again, all of them the first time; the
                        // compare after the lists hashes the declared
                        // pieces and flags those whose hash is another.
                        let joins = rehash_runs() || own.is_some();
                        let is_whole = whole.iter().any(|s| Arc::ptr_eq(s, shadow));
                        let runs: Vec<crate::shadow::CardSpan> = if is_whole {
                            vec![shadow.card_run(0, usize::MAX)]
                        } else if joins {
                            // (The same pieces in fewer passes, `rehash_runs`: a
                            // bitset of the pieces the ranges touch.)
                            shadow.card_piece_runs(ranges)
                        } else {
                            ranges.iter().map(|&(a, b)| shadow.card_run(a, b)).collect()
                        };
                        // Pending pieces keep their hashes (`lazy`).
                        let runs = if lazy::on(shadow) && !is_whole { lazy::hold_back(shadow, runs) } else { runs };
                        if runs.is_empty() {
                            continue;
                        }
                        let total_pieces_u64: u64 = runs.iter().map(|r| u64::from(r.pieces)).sum();
                        if total_pieces_u64 == 0 {
                            continue;
                        }
                        CARD_PASSES[1].fetch_add(total_pieces_u64, Ordering::Relaxed);
                        let batch_pieces = (batch_enabled && runs.len() > 1)
                            .then(|| u32::try_from(total_pieces_u64).ok())
                            .flatten()
                            .and_then(|t| Some((t, take_card_jobs(t, jobs_cap, &mut out_counted)?)));
                        if let Some((total_pieces, first_job)) = batch_pieces {
                            if bound_batch != Some(true) {
                                list.SetComputeRootSignature(&shared.batch_root);
                                list.SetPipelineState(&shared.batch_pso);
                                list.SetComputeRootShaderResourceView(2, jobs_gpu);
                                list.SetComputeRootUnorderedAccessView(4, differs_gpu);
                                bound_batch = Some(true);
                            }
                            list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                            list.SetComputeRootUnorderedAccessView(3, before_gpu);
                            let mut out = (shared.jobs.1 as *mut [u32; 2]).add(first_job as usize);
                            for run in &runs {
                                for p in 0..run.pieces {
                                    out.write([run.first + p, 0]);
                                    out = out.add(1);
                                }
                            }
                            let dispatches = card_batch_pass(list, runs[0].skew, size as u32, first_job, total_pieces, 0);
                            CARD_PASSES[0].fetch_add(dispatches, Ordering::Relaxed);
                        } else {
                            if bound_batch != Some(false) {
                                list.SetComputeRootSignature(&shared.root);
                                list.SetPipelineState(&shared.pso);
                                list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                                bound_batch = Some(false);
                            }
                            list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                            list.SetComputeRootUnorderedAccessView(2, before_gpu);
                            CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                            for run in runs {
                                card_pass(list, &run, size as u32, 0, 0);
                            }
                        }
                    }
                    crate::cardmeter::end(list, timed);
                    list.Close()?;
                    lean::card_part(lean::CardPart::RecordSync, recording);
                    // The previous submission's lists may still be on the way
                    // to the queue on the send thread (`VICTORY_SEND_THREAD`),
                    // and this list must come after them, as it always did:
                    // its bytes are newer than what they were prepared from.
                    // Nothing else puts lists on the host queue between
                    // submissions (the synchronous paths settle first, the
                    // relay's fetch runs after its flight's fence completed).
                    // This waits for the send thread only, and that thread
                    // never takes `QUEUE_ORDER` (its imaging job takes the
                    // locks named at [`send_thread::Job::run`], none of which
                    // is held here), so holding it here cannot deadlock.
                    send_thread::wait_idle();
                    let executing = std::time::Instant::now();
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    lean::card_part(lean::CardPart::ExecuteSync, executing);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
            }
            used.push((false, sync));
        } else {
            // Nothing went up: the list was not needed.
            self.card_list_back(false, sync);
        }
        drop(order);
        let mut plan = CardPlan {
            ranges: Vec::new(),
            check: None,
            _synced: dirty.into_iter().map(|(shadow, _)| shadow).collect(),
            lists: used,
            sent_as,
            looks,
            sends: own.map(send::Own::memory),
            _fallback_uploads: fallback_uploads,
            upload_slot,
        };
        // Each byte once, as the copy-back joins the declared ranges. Prepare
        // the merged spans outside `CARD_WORK` so the lock is held only to
        // reserve slots in `differs` and pop a pooled compare list.
        let mut prepared_ranges: Vec<(Arc<crate::shadow::Shadow>, usize, usize, crate::shadow::CardSpan, bool, bool, bool)> = Vec::new();
        for (shadow, ranges) in &declared {
            let mut sorted = ranges.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            let twin = shadow.card_has_before();
            let lazy_copy = twin && lazy::on(shadow);
            let start = shadow.span().0 as usize;
            for (from, to) in spans {
                let Some(span) = shadow.card_span(from, to) else {
                    continue;
                };
                if lazy_copy {
                    // Only what `lazy` picks; the rest is left pending.
                    for (i0, i1) in lazy::select(shadow, &span) {
                        let (lo, hi) = (shadow.card_piece(&span, i0).0, shadow.card_piece(&span, i1 - 1).1);
                        if lo >= hi {
                            continue;
                        }
                        let span = shadow.card_run(lo, hi);
                        prepared_ranges.push((shadow.clone(), start + lo, start + hi, span, true, false, true));
                    }
                    continue;
                }
                prepared_ranges.push((shadow.clone(), from, to, span, twin, false, false));
            }
        }
        // `lazy`: the pieces forced by a send and the sweep's next ones, of
        // the copies declared or sent up here.
        if lazy::min().is_some() {
            let mut copies: Vec<&Arc<crate::shadow::Shadow>> = Vec::new();
            for shadow in declared.iter().map(|d| &d.0).chain(plan._synced.iter()) {
                if lazy::on(shadow)
                    && shadow.card_sides().is_some_and(|(_, before, _)| before.is_some())
                    && !copies.iter().any(|s| Arc::ptr_eq(s, shadow))
                {
                    copies.push(shadow);
                }
            }
            for shadow in copies {
                let start = shadow.span().0 as usize;
                for span in lazy::sweep(shadow) {
                    let (from, to) = (start + span.from as usize, start + span.to as usize);
                    prepared_ranges.push((shadow.clone(), from, to, span, true, false, true));
                }
            }
        }
        for (shadow, from, len) in &looked {
            let twin = shadow.card_has_before();
            if twin && let Some(span) = shadow.card_span(*from, from + len) {
                prepared_ranges.push((shadow.clone(), *from, from + len, span, true, true, false));
            }
        }
        let check_wanted = {
            let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            let work = work.as_mut()?;
            let mut at = work.taken;
            let mut any_compared = false;
            for (shadow, from, to, span, twin, picked_range, lazy) in prepared_ranges {
                let fits = u64::from(at + span.pieces) * 4 <= shared.differs.2;
                if picked_range && !fits {
                    continue;
                }
                let compared = twin && fits;
                plan.ranges.push(CardRange {
                    shadow,
                    declared: (from, to),
                    span,
                    at,
                    compared,
                    picked: picked_range,
                    lazy,
                });
                if compared {
                    at += span.pieces;
                    any_compared = true;
                }
            }
            work.taken = at;
            if !out_counted {
                work.out += 1;
                out_counted = true;
            }
            any_compared
        };
        if check_wanted {
            let comparing = std::time::Instant::now();
            let (allocator, list) = &check;
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    let timed = crate::cardmeter::begin(list, crate::cardmeter::Kind::Check);
                    // What the submission's shaders wrote, first.
                    crate::barstat::rb(list, &[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    let differs_gpu = shared.differs.0.GetGPUVirtualAddress();
                    if card_batch() {
                        // Group compared ranges by `(buf_gpu, before_gpu, skew, size, mode)`
                        // for one batched dispatch per copy and mode.
                        #[derive(PartialEq, Eq)]
                        struct BatchKey {
                            buf_gpu: u64,
                            before_gpu: u64,
                            skew: u32,
                            size: u32,
                            mode: u32,
                        }
                        let mut groups: Vec<(BatchKey, u64, Vec<usize>)> = Vec::new();
                        for (idx, r) in plan.ranges.iter().enumerate() {
                            if !r.compared || r.span.pieces == 0 {
                                continue;
                            }
                            let (Some(before_gpu), size) = (r.shadow.card_before_gpu(), r.shadow.card_hash_size()) else {
                                continue;
                            };
                            // (What is only looked at keeps its hashes: what
                            // changed there is the next declared range's to land.)
                            // (`lazy`'s keep what they find: a piece left out
                            // keeps its old hashes, one compared takes new ones.)
                            let mode = if r.lazy || flown && !r.picked { 2 } else { 1 };
                            let key = BatchKey {
                                buf_gpu: r.shadow.buffer_gpu(),
                                before_gpu,
                                skew: r.span.skew,
                                size: size as u32,
                                mode,
                            };
                            if let Some((_, pieces, indices)) = groups.iter_mut().find(|(k, _, _)| *k == key) {
                                *pieces += u64::from(r.span.pieces);
                                indices.push(idx);
                            } else {
                                groups.push((key, u64::from(r.span.pieces), vec![idx]));
                            }
                        }
                        let jobs_gpu = shared.jobs.0.GetGPUVirtualAddress();
                        let jobs_cap = (shared.jobs.2 / 8) as u32;
                        let mut bound_batch: Option<bool> = None;
                        let mut last_bound = (0u64, 0u64);
                        for (key, total_pieces_u64, indices) in groups {
                            let batch_pieces = (indices.len() > 1)
                                .then(|| u32::try_from(total_pieces_u64).ok())
                                .flatten()
                                .and_then(|t| Some((t, take_card_jobs(t, jobs_cap, &mut out_counted)?)));
                            if let Some((total_pieces, first_job)) = batch_pieces {
                                if bound_batch != Some(true) {
                                    list.SetComputeRootSignature(&shared.batch_root);
                                    list.SetPipelineState(&shared.batch_pso);
                                    list.SetComputeRootShaderResourceView(2, jobs_gpu);
                                    list.SetComputeRootUnorderedAccessView(4, differs_gpu);
                                    bound_batch = Some(true);
                                    last_bound = (0, 0);
                                }
                                if last_bound != (key.buf_gpu, key.before_gpu) {
                                    list.SetComputeRootShaderResourceView(1, key.buf_gpu);
                                    list.SetComputeRootUnorderedAccessView(3, key.before_gpu);
                                    last_bound = (key.buf_gpu, key.before_gpu);
                                }
                                let mut out = (shared.jobs.1 as *mut [u32; 2]).add(first_job as usize);
                                for idx in indices {
                                    let r = &plan.ranges[idx];
                                    for p in 0..r.span.pieces {
                                        out.write([r.span.first + p, (r.at + p) * 4]);
                                        out = out.add(1);
                                    }
                                }
                                let dispatches =
                                    card_batch_pass(list, key.skew, key.size, first_job, total_pieces, key.mode);
                                CARD_PASSES[2].fetch_add(dispatches, Ordering::Relaxed);
                            } else {
                                if bound_batch != Some(false) {
                                    list.SetComputeRootSignature(&shared.root);
                                    list.SetPipelineState(&shared.pso);
                                    list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                                    bound_batch = Some(false);
                                    last_bound = (0, 0);
                                }
                                if last_bound != (key.buf_gpu, key.before_gpu) {
                                    list.SetComputeRootShaderResourceView(1, key.buf_gpu);
                                    list.SetComputeRootUnorderedAccessView(2, key.before_gpu);
                                    last_bound = (key.buf_gpu, key.before_gpu);
                                }
                                for idx in indices {
                                    let r = &plan.ranges[idx];
                                    card_pass(list, &r.span, key.size, r.at, key.mode);
                                    CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    } else {
                        list.SetComputeRootSignature(&shared.root);
                        list.SetPipelineState(&shared.pso);
                        list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                        let mut last_bound = (0u64, 0u64);
                        for r in plan.ranges.iter().filter(|r| r.compared) {
                            let (Some(before_gpu), size) = (r.shadow.card_before_gpu(), r.shadow.card_hash_size()) else {
                                continue;
                            };
                            let buf_gpu = r.shadow.buffer_gpu();
                            if last_bound != (buf_gpu, before_gpu) {
                                list.SetComputeRootShaderResourceView(1, buf_gpu);
                                list.SetComputeRootUnorderedAccessView(2, before_gpu);
                                last_bound = (buf_gpu, before_gpu);
                            }
                            // (`lazy`'s keep what they find: a piece left out
                            // keeps its old hashes, one compared takes new ones.)
                            let mode = if r.lazy || flown && !r.picked { 2 } else { 1 };
                            card_pass(list, &r.span, size as u32, r.at, mode);
                            CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    crate::cardmeter::end(list, timed);
                    list.Close()?;
                    list.cast()
                })()
            };
            lean::card_part(lean::CardPart::RecordCompare, comparing);
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        } else {
            // No range is compared: the list was not needed.
            self.card_list_back(true, check);
        }
        Some(plan)
    }

    /// Fallback when the packed upload cannot be allocated. Snapshot only the dirty
    /// bytes, so later CPU writes cannot change the source of an in-flight copy.
    ///
    /// # Safety
    /// The list is open, ranges are nonempty and within both buffers, and the
    /// caller keeps the destination and the returned upload alive through retirement.
    unsafe fn snapshot_private_ranges(&self, list: &ID3D12GraphicsCommandList, destination: &ID3D12Resource,
        source: *const u8, ranges: &[(usize, usize)]) -> ID3D12Resource {
        let bytes = ranges.iter().map(|&(a, b)| b - a).sum::<usize>();
        let (upload, mapped) = self.upload_buffer(bytes as u64).unwrap_or_else(|| {
            fail(format_args!("could not snapshot {bytes} dirty bytes from a private CPU mirror"))
        });
        let mut offset = 0;
        for &(a, b) in ranges {
            // SAFETY: the ranges are inside the mirror and the new mapping fits their sum.
            unsafe {
                std::ptr::copy_nonoverlapping(source.add(a), mapped.add(offset), b - a);
                list.CopyBufferRegion(destination, a as u64, &upload, offset as u64, (b - a) as u64);
            }
            offset += b - a;
        }
        upload
    }

    /// With [`relay`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    fn card_results_low(&self) -> bool {
        let Some(shared) = CARD_SHARED.get() else {
            return false;
        };
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > shared.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    fn card_done(&self, plan: CardPlan) {
        if let Some(slot) = plan.upload_slot {
            upq::give_back(slot);
        }
        if let Some(looks) = plan.looks {
            looks.read();
        }
        if let Some(memory) = plan.sends {
            send::give_back(memory);
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (check, list) in plan.lists {
            if check { work.check.push(list) } else { work.sync.push(list) }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !relay() || work.out == 0 {
            work.taken = 0;
            work.jobs_taken = 0;
        }
    }

    /// With [`relay_copy`]: the card's copy queue and the list that goes to
    /// it, for the fetches of [`Host::relay_card_back`]; `None` if they could
    /// not be made (said once), and the fetches go to the drawing queue.
    /// Made once, by whoever asks first: the thread that lands flights at
    /// its first fetch, as before, or [`split_send`] before anything is
    /// published, which must know that the fetches will not be on the
    /// drawing queue. Only the thread that lands flights uses the list.
    fn relay_copying(&self) -> Option<&(Prelude, ID3D12CommandQueue)> {
        self.relay_copying
            .get_or_init(|| {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<(Prelude, ID3D12CommandQueue)> {
                        let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                        let list: ID3D12GraphicsCommandList =
                            self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                        list.Close()?;
                        let queue: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                            Type: D3D12_COMMAND_LIST_TYPE_COPY,
                            Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                            ..Default::default()
                        })?;
                        Ok(((allocator, list), queue))
                    })()
                };
                made.inspect_err(|e| {
                    tracing::warn!(error = %e, "no copy queue: what shaders wrote to the card's memory is fetched on the drawing queue");
                })
                .ok()
            })
            .as_ref()
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self) -> Option<RelayFetch> {
        let copying = if relay_copy() { self.relay_copying() } else { None };
        let (list, queue) = match copying {
            Some((list, queue)) => (list.clone(), Some(queue.clone())),
            None => (self.make_prelude()?, None),
        };
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                queue,
                fence,
                event,
                sent: 0,
                buffer: None,
                suspects: torn::Suspects::default(),
                had: crate::land::Had::default(),
            })
        }
    }

    /// [`relay`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up. `plans` come with the value signalled behind
    /// their flight. `meanwhile` is called while the fetch is on its way, if
    /// there is one.
    fn relay_card_back(
        &self,
        plans: &[(&CardPlan, u64)],
        fetch: &mut Option<RelayFetch>,
        meanwhile: &mut dyn FnMut(),
        fetch_fence_time: Option<&mut Duration>,
    ) {
        use crate::land;
        let gathering = std::time::Instant::now();
        let differs = CARD_SHARED.get().map(|s| (s.differs.1, (s.differs.2 / 4) as usize));
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let (Some(fetch), Some(first)) = (fetch.as_mut(), plans.iter().map(|p| p.1).min()) {
            fetch.had.landing(first);
        }
        // SAFETY: the mapping of the results. The compares of these plans
        // have run, and their dwords are given to no other plan before these
        // are done with (`card_done`).
        let differs = differs.map(|(differs, dwords)| unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) });
        if let Some(differs) = differs {
            // Pieces caught while a later flight was at them (`torn`).
            let suspects = fetch.as_ref().map(|f| &f.suspects);
            let mut seen = std::collections::HashSet::new();
            let mut fetched: Vec<(usize, u32)> = Vec::new();
            for &(plan, behind) in plans {
                plan.picked_found(differs);
                plan.lazy_found(differs);
                plan.check_gpu_ro(differs);
                fetched.clear();
                for r in plan.ranges.iter().filter(|r| !r.picked) {
                    collect_flagged_range(
                        &mut fetched,
                        FlaggedSpan {
                            copy: std::sync::Arc::as_ptr(&r.shadow) as usize,
                            id: r.shadow.id(),
                            first: r.span.first,
                            pieces: r.span.pieces,
                            at: r.at,
                            compared: r.compared,
                        },
                        differs,
                        suspects,
                    );
                }
                fetched.sort_unstable();
                fetched.dedup();
                for r in plan.ranges.iter().filter(|r| !r.picked) {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    if upcheck::on() {
                        upcheck::declared(r.shadow.id(), r.span.from as usize, r.span.to as usize);
                    }
                    for &(_, piece) in flagged_in_range(&fetched, copy, r.span.first, r.span.pieces) {
                        let p = piece - r.span.first;
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && !seen.contains(&(copy, lo, hi)) {
                            let key = (r.shadow.id(), r.shadow.span().0 as usize + lo, hi - lo);
                            if fetch.as_ref().is_some_and(|f| f.had.holds(behind, key)) {
                                land::count(land::stat::HAD, 1);
                                land::count(land::stat::HAD_BYTES, (hi - lo) as u64);
                                if land::skip_on() {
                                    continue;
                                }
                            }
                            if land::leave::on() && land::leave::leaves(key.1, key.2) {
                                continue;
                            }
                            if upcheck::on() {
                                upcheck::fetched(r.shadow.id(), lo);
                            }
                            seen.insert((copy, lo, hi));
                            pieces.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                }
            }
        }
        if land::on() {
            // In the order they are landed, each byte of a copy once.
            let keys: Vec<land::Piece> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)).collect();
            total = 0;
            pieces = land::ordered(&keys)
                .into_iter()
                .map(|(i, title, len)| {
                    let shadow = &pieces[i].0;
                    let lo = title - shadow.span().0 as usize;
                    let at = total;
                    total += len as u64;
                    (shadow.clone(), lo, lo + len, at)
                })
                .collect();
        }
        land::spent(land::stat::GATHER, gathering);
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        // On the copy queue a later flight may be at a piece while it is
        // fetched: the pieces come down whole, to be hashed.
        let check = (torn::on() && fetch.as_ref().is_some_and(|f| f.queue.is_some()))
            .then(|| torn::Check::new(plans.iter().map(|p| p.0), differs.unwrap_or_default(), &mut pieces));
        if let Some(check) = &check {
            total = check.total;
        }
        #[cfg(feature = "diagnostics")]
        for (shadow, lo, hi, _) in &pieces {
            traffic::moved(traffic::FETCHED, shadow.span(), std::iter::once((*lo, *hi)));
        }
        // The sends these flights ran behind, all a fetch on the copy queue
        // is known to have run behind.
        let behind = plans.iter().map(|p| p.0.sent_as).max().unwrap_or(0);
        if pieces.is_empty() {
            // Nothing to fetch: every send so far is older than the next
            // fetch, if that goes to the queue the sends went to.
            let after = match fetch.as_ref().is_some_and(|f| f.queue.is_some()) {
                true => behind,
                false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory (VICTORY_RELAY=1)"));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            f.buffer = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            if !crate::fetchmem::on() {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes, VICTORY_RELAY=1)"));
            }
            // Not fatal: the pieces stay as they
            // were in title memory until a later fetch of them, and the sends
            // so far are older than that fetch, as when there is nothing to
            // fetch.
            crate::fetchmem::skipped("relay", total, pieces.len());
            let after = match f.queue.is_some() {
                true => behind,
                false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        let copy_queue = f.queue.clone();
        let waiting = std::time::Instant::now();
        // The flights the fetch runs behind: those in the line by now have
        // been given to the queue. On the copy queue, those landed here.
        // A flight enters the line when it is handed to the send thread, not
        // when that has put it on the queue, so on the host queue the target
        // is read first and the thread waited for after: every flight at or
        // below it was handed over before, and is on the queue by then. Read
        // the other way round, the fetch could claim to have run behind a
        // flight it overtook (and a landing would skip what that writes).
        let ahead = match copy_queue {
            Some(_) => 0,
            None => {
                let target = line().target;
                send_thread::wait_idle();
                target
            }
        };
        let wait_for_fetch = || {
            let waiting = fetch_fence_time.is_some().then(Instant::now);
            // SAFETY: this thread owns the event and armed it for this fetch.
            unsafe { WaitForSingleObject(event, INFINITE) };
            if let (Some(waiting), Some(elapsed)) = (waiting, fetch_fence_time) {
                *elapsed = waiting.elapsed();
            }
        };
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                for (shadow, lo, hi, at) in check.as_ref().map_or(&pieces, |c| &c.copies) {
                    list.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
                }
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                let _fetching = crate::timeline::span("landing: fetching pieces");
                if let Some(queue) = &copy_queue {
                    before_send(queue);
                    queue.ExecuteCommandLists(&lists);
                    queue.Signal(&fence, sent)?;
                    meanwhile();
                    fence.SetEventOnCompletion(sent, event)?;
                    #[cfg(feature = "diagnostics")]
                    let _card = crate::timeline::card_wait(None);
                    wait_for_fetch();
                    return Ok(behind);
                }
                // In the order of the queue: the sends of title bytes so
                // far are ahead of this fetch, every later one behind it.
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                before_send(&self.queue);
                self.queue.ExecuteCommandLists(&lists);
                let after = *order;
                drop(order);
                self.card_sent();
                self.queue.Signal(&fence, sent)?;
                meanwhile();
                fence.SetEventOnCompletion(sent, event)?;
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(None);
                wait_for_fetch();
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)")),
        };
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        let merging = std::time::Instant::now();
        let _merging = crate::timeline::span("landing: merging fetched pieces");
        let mut written = 0;
        if land::on() {
            let titles: Vec<(usize, usize)> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.span().0 as usize + lo, hi - lo)).collect();
            let jobs = land::jobs(&titles);
            let put = std::sync::atomic::AtomicU64::new(0);
            land::each(jobs.len(), &|j| {
                let working = std::time::Instant::now();
                if let Some(check) = &check {
                    for i in jobs[j].clone() {
                        // SAFETY: as below.
                        unsafe { check.look(i, data) };
                    }
                }
                let mut notes = land::Notes::default();
                for run in pieces[jobs[j].clone()].chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
                    let addressed: Vec<(usize, usize, usize)> =
                        run.iter().map(|(_, lo, hi, at)| (*lo, *hi, data + *at as usize)).collect();
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run, and the next waits
                    // for this call.
                    put.fetch_add(unsafe { run[0].0.land_card(&addressed, after, &mut notes) }, Ordering::Relaxed);
                }
                notes.flush();
                land::spent(land::stat::CARD_ALL, working);
            });
            land::count(land::stat::JOBS, jobs.len() as u64);
            written = put.into_inner();
        } else {
            let mut title = Vec::new();
            for (i, (shadow, lo, hi, at)) in pieces.iter().enumerate() {
                if let Some(check) = &check {
                    // SAFETY: as below.
                    unsafe { check.look(i, data) };
                }
                // SAFETY: the mapping of the fetched bytes, `total` of them;
                // the copy into it has run.
                let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
                let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
                shadow.walls_merged(gpu.len(), merged);
                written += merged as u64;
            }
        }
        land::spent(land::stat::CARD, merging);
        COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
        if let Some(f) = fetch.as_mut() {
            if let Some(check) = &check {
                check.done(&mut f.suspects);
            }
            f.had.fetched(
                ahead,
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)),
            );
        }
        // Sends up to `after` are of no use to any later merge.
        crate::shadow::relay_fetched(after);
    }

    /// [`relay`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    fn relay_land(&self, mut items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        let landing = std::time::Instant::now();
        let trace = relay_timing();
        let mut fetch_fence_time = Duration::ZERO;
        let item_count = items.len();
        let mut stage = crate::timeline::span("landing: what is to be looked through");
        {
            let mut flights: Vec<&mut Flight> = items
                .iter_mut()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = flights.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead (VICTORY_RELAY=1) of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                // relay_worker only hands over flights whose host fences
                // completed. Copy-back uses buffers owned by the flight;
                // its dynamic descriptor slots can already be reused.
                for flight in &mut flights {
                    for detached in &mut flight.lists {
                        detached.release_landed_slots();
                    }
                }
                let plans: Vec<(&CardPlan, u64)> = flights.iter().filter_map(|f| Some((f.card.as_ref()?, f.fence))).collect();
                // (Each byte once: the ranges are joined.)
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in flight.back.iter().filter(|(shadow, _)| !shadow.carded()) {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => all.extend_from_slice(ranges),
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                let mut hand_back = relay_hand_back(&back);
                stage.next("landing: copies in the card's memory");
                self.relay_card_back(
                    &plans,
                    fetch,
                    &mut || {
                        if crate::land::on() {
                            let _looking = crate::timeline::span("landing: looking through copies, beside the fetch");
                            hand_back.look(crate::land::stat::SCAN_BESIDE);
                        }
                    },
                    trace.then_some(&mut fetch_fence_time),
                );
                // With the image: the pairs the flights' gathers found are
                // fetched and written into title memory, flights in the line's
                // order, before any range is done with or anything is told.
                {
                    // Their fences are reached: a send thread's record is in its place.
                    for flight in flights.iter_mut() {
                        Imaged::resolve(&mut flight.image);
                    }
                    let mut dones: Vec<&mut image::Done> = flights
                        .iter_mut()
                        .filter_map(|f| match &mut f.image {
                            Some(Imaged::Done(done)) => Some(done),
                            _ => None,
                        })
                        .collect();
                    if !dones.is_empty() {
                        stage.next("landing: copies the image holds");
                        image::land(self, &mut dones);
                    }
                }
                stage.next("landing: copies in the PC's memory");
                hand_back.merge();
                stage.next("landing: ranges done with");
                let finishing = std::time::Instant::now();
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        shadow.copy_back_done(ranges);
                    }
                }
                crate::land::spent(crate::land::stat::DONE, finishing);
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // In the order given: what tells the title the card is done.
        stage.next("landing: read-backs, telling the title");
        let mut last = 0;
        let mut landed = Vec::new();
        let mut telling = std::time::Instant::now();
        let copy_back_time = trace.then(|| telling.duration_since(landing));
        for item in items {
            telling = match item {
                Late::Run(mut flight) => {
                    last = flight.number;
                    for &i in &flight.order {
                        read_backs(flight.lists[i].host());
                    }
                    if let Some(card) = flight.card {
                        self.card_done(card);
                    }
                    Imaged::resolve(&mut flight.image);
                    if let Some(Imaged::Done(done)) = flight.image {
                        image::done(done);
                    }
                    if let Some(own) = flight.own {
                        own.landed();
                    }
                    for detached in &mut flight.lists {
                        detached.release_tables();
                        detached.release_scratch();
                    }
                    landed.push((flight.lists, flight.order));
                    crate::land::spent(crate::land::stat::READ_BACKS, telling)
                }
                Late::Write(at, what, bytes) => {
                    what.write(at as *mut u8, bytes);
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
                Late::Signal(fence, value) => {
                    crate::fence::set(fence.as_this(), value);
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
            };
        }
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
        }
        let aside = bury_aside();
        // How long the burying took and when the line's update began and
        // ended, for the slow landing line below (the burying comes after
        // the update with the grave, before it without).
        let retire_time: std::cell::Cell<Option<Duration>> = std::cell::Cell::new(None);
        let line_began: std::cell::Cell<Option<Instant>> = std::cell::Cell::new(None);
        let line_ended: std::cell::Cell<Option<Instant>> = std::cell::Cell::new(None);
        let let_go = |last| {
            // (With the grave, after the waiters are woken: its own span.)
            let _burying = aside.then(|| crate::timeline::span("landing: what was let go, to the thread that drops it"));
            let burying = Instant::now();
            bury(last);
            crate::land::spent(crate::land::stat::BURY, burying);
            retire_time.set(Some(burying.elapsed()));
        };
        tell_and_bury(last, aside, let_go, || {
            stage.next("landing: the rest");
            self.log_messages();
            crate::land::spent(crate::land::stat::REST, telling);
            RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
            line_began.set(trace.then(Instant::now));
            {
                let mut line = line();
                let Line {
                    line: items,
                    written,
                    narrow,
                    lists,
                    settling,
                    poke,
                    landed: kept,
                    in_hand,
                    landing,
                    landed_items,
                    taking,
                    ..
                } = &mut *line;
                kept.extend(landed);
                *landed_items += std::mem::take(taking);
                in_hand.clear();
                landing.clear();
                // What is still in the air, from the flights that are.
                written.clear();
                narrow.clear();
                *lists = 0;
                let mut ranges = Vec::new();
                let mut narrowed = Vec::new();
                for item in items.iter() {
                    if let Late::Run(flight) = item {
                        *lists += flight.order.len().max(1);
                        ranges.extend(flight.back.iter().flat_map(|(_, r)| r.iter().copied()));
                        ranges.extend(flight.texture_back_ranges.iter().copied());
                        if lazy::narrow() {
                            narrowed.extend(flight.texture_back_ranges.iter().copied());
                            for (shadow, r) in &flight.back {
                                if lazy::on(shadow) {
                                    for &(from, to) in r {
                                        lazy::hot_within(shadow, from, to, &mut narrowed);
                                    }
                                } else {
                                    narrowed.extend(r.iter().copied());
                                }
                            }
                        }
                    }
                }
                join_ranges(written, ranges);
                join_ranges(narrow, narrowed);
                *settling = false;
                // The landed lists are reset, and what queues hold looked at,
                // by the helper thread (they take locks a waiter may hold).
                *poke = true;
            }
            LINE_MOVED.notify_all();
            LINE_LANDED.notify_all();
            line_ended.set(trace.then(Instant::now));
        });
        if let (Some(copy_back_time), Some(line_started), Some(line_ended)) =
            (copy_back_time, line_began.get(), line_ended.get())
        {
            let retire_time = retire_time.get().unwrap_or_default();
            let finished = Instant::now();
            let total = finished.duration_since(landing);
            if total >= Duration::from_millis(5) {
                tracing::info!(
                    items = item_count,
                    last_flight = last,
                    total_us = total.as_micros() as u64,
                    copy_back_cpu_us = copy_back_time.saturating_sub(fetch_fence_time).as_micros() as u64,
                    fetch_fence_us = fetch_fence_time.as_micros() as u64,
                    publish_us = total.saturating_sub(copy_back_time).as_micros() as u64,
                    retire_us = retire_time.as_micros() as u64,
                    line_update_us = line_ended.duration_since(line_started).as_micros() as u64,
                    "slow relay landing"
                );
            }
        }
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. `seen` holds
    /// the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let Some(shared) = CARD_SHARED.get() else {
            return;
        };
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(shared.differs.1 as *const u32, (shared.differs.2 / 4) as usize) };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        plan.picked_found(differs);
        plan.lazy_found(differs);
        plan.check_gpu_ro(differs);
        for (i, r) in plan.ranges.iter().enumerate().filter(|(_, r)| !r.picked) {
            for p in 0..r.span.pieces {
                if r.compared && !torn::flagged(differs[(r.at + p) as usize]) {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                let size = total.next_multiple_of(16 << 20);
                work.fetched = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((fetched, data, _)) = &work.fetched else {
                if !crate::fetchmem::on() {
                    fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
                }
                // Not fatal: nothing is merged, and
                // the pieces stay as they were in title memory until a later
                // fetch of them.
                crate::fetchmem::skipped("card back", total, pieces.len());
                return;
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    for &(i, lo, hi, at) in &pieces {
                        list.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                    }
                    list.Close()?;
                    before_send(&self.queue);
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    self.card_sent();
                    *submitted += 1;
                    self.queue.Signal(&self.fence, *submitted)?;
                    self.fence.SetEventOnCompletion(*submitted, self.event)?;
                    let was_working = working(false);
                    WaitForSingleObject(self.event, INFINITE);
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if wide_merge() && pieces.len() >= 8 {
                // The pieces are apart from one another (each its own bytes
                // of its copy and of title memory): several at a time.
                let fetched = *data;
                let counts: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
                    std::sync::Arc::new((0..plan.ranges.len()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect());
                let each = pieces.len().div_ceil(8);
                let jobs: Vec<Box<dyn FnOnce() + Send>> = pieces
                    .chunks(each)
                    .map(|chunk| {
                        let chunk: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64)> =
                            chunk.iter().map(|&(i, lo, hi, at)| (plan.ranges[i].shadow.clone(), i, lo, hi, at)).collect();
                        let counts = counts.clone();
                        Box::new(move || {
                            let mut title = Vec::new();
                            for (shadow, i, lo, hi, at) in chunk {
                                // SAFETY: the mapping of the fetched bytes;
                                // the copy into it has run, and the caller
                                // waits for this job.
                                let gpu = unsafe { std::slice::from_raw_parts((fetched + at as usize) as *const u8, hi - lo) };
                                let merged = shadow.card_merge(lo, gpu, &mut title);
                                shadow.walls_merged(gpu.len(), merged);
                                counts[i].fetch_add(merged, Ordering::Relaxed);
                            }
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
                for (written, count) in written.iter_mut().zip(counts.iter()) {
                    *written += count.load(Ordering::Relaxed);
                }
            } else {
                let mut title = Vec::new();
                for &(i, lo, hi, at) in &pieces {
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run.
                    let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                    let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                    plan.ranges[i].shadow.walls_merged(gpu.len(), merged);
                    written[i] += merged;
                }
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            let (from, to) = r.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }

    fn vk_bypass_submit(&self) -> bool {
        vk_bypass_active()
    }

    /// Native Vulkan-only submission fast path (`VICTORY_VK_BYPASS_D3D12=1`):
    /// runs only descriptor heap sync, deferred texture detiling/uploads, CPU-side
    /// guest copies/callbacks, native Vulkan command execution, and `WriteBufferImmediate`
    /// guest memory writes — skipping all D3D12 shadow refreshes, CPU snapshots,
    /// card hash-compare passes, copy-backs, and `ID3D12CommandQueue::ExecuteCommandLists`.
    fn submit_vulkan_bypass(&self, runs: &[&HostList], parts: &[usize]) {
        if coming_at_submit() {
            for list in runs {
                list.take_coming();
            }
        }
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        let _submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let prep_t0 = Instant::now();
        let ids: Vec<usize> = runs.iter().map(|r| r.vk_id()).collect();
        let has_vk_cmds = ids.iter().any(|&id| crate::vulkan_bridge::has_recorded_cmds(id));
        // Single reverse scan over `runs` to:
        // 1. Detect whether any step touches the shader descriptor heap (`runs_touch_heap`) so
        //    `begin_sync_heaps` defers past copies instead of running 2 serialized sync rounds.
        // 2. Detect any intra-list/intra-batch GPU->CPU RAW chain (including transitive copy
        //    chains where a later CPU-executed `Copy`/`CopyMem`/`Placed`/`Texture`/`Plane`/`Host`
        //    or opaque `RunStep::Closure` reads a GPU-only copy's `dst`), forcing those earlier
        //    copies onto CPU execution (`force_cpu_copies`) so Phase-1 CPU readers never consume
        //    unexecuted GPU writes.
        let mut runs_touch_heap = false;
        let mut future_cpu_reads: Vec<(usize, usize)> = Vec::new();
        let mut future_opaque = false;
        // Flat per-step GPU-only decision computed ONCE in reverse order and reversed into
        // forward `(list_idx, step_idx)` order to avoid TOCTOU races and redundant
        // `vk_copy_is_gpu_only` residency/mem_dir lookups during Phase-1 prep.
        let mut gpu_only_steps: Vec<bool> = Vec::new();
        let mut list_step_counts: Vec<usize> = vec![0; runs.len()];
        for (list_idx, list) in runs.iter().enumerate().rev() {
            let d = list.deferred();
            list_step_counts[list_idx] = d.copies.len();
            if d.run_touches_heap_any {
                runs_touch_heap = true;
            }
            for step in d.copies.iter().rev() {
                let mut is_gpu_only = false;
                match step {
                    &Step::Copy(dst, src, len) => {
                        if crate::descriptor::in_shader_heap(dst, len) {
                            runs_touch_heap = true;
                        }
                        let dst_end = dst.saturating_add(len);
                        let read_later = future_opaque
                            || (len > 0
                                && future_cpu_reads
                                    .iter()
                                    .any(|&(lo, hi)| dst < hi && lo < dst_end));
                        let base_gpu_only = vk_copy_is_gpu_only(dst, src, len);
                        is_gpu_only = base_gpu_only && !read_later;
                        if !is_gpu_only && len > 0 {
                            future_cpu_reads.push((src, src.saturating_add(len)));
                        }
                    }
                    &Step::Run(RunStep::CopyMem { dst, src, len }) => {
                        let (dst, src) = (dst as usize, src as usize);
                        if crate::descriptor::in_shader_heap(dst, len) {
                            runs_touch_heap = true;
                        }
                        let dst_end = dst.saturating_add(len);
                        let read_later = future_opaque
                            || (len > 0
                                && future_cpu_reads
                                    .iter()
                                    .any(|&(lo, hi)| dst < hi && lo < dst_end));
                        let base_gpu_only = vk_copy_is_gpu_only(dst, src, len);
                        is_gpu_only = base_gpu_only && !read_later;
                        if !is_gpu_only && len > 0 {
                            future_cpu_reads.push((src, src.saturating_add(len)));
                        }
                    }
                    Step::Placed(p) => {
                        if crate::descriptor::in_shader_heap(p.dst, p.len) {
                            runs_touch_heap = true;
                        }
                        let dst_end = p.dst.saturating_add(p.len);
                        let read_later = future_opaque
                            || (p.len > 0
                                && future_cpu_reads
                                    .iter()
                                    .any(|&(lo, hi)| p.dst < hi && lo < dst_end));
                        let base_gpu_only = vk_copy_is_gpu_only(p.dst, p.src, p.len);
                        is_gpu_only = base_gpu_only && !read_later;
                        if !is_gpu_only && p.len > 0 {
                            future_cpu_reads.push((p.src, p.src.saturating_add(p.len)));
                        }
                    }
                    Step::Run(RunStep::Closure(_)) => {
                        runs_touch_heap = true;
                        future_opaque = true;
                    }
                    Step::Texture(staging) => {
                        let (at, len) = staging.memory();
                        if len > 0 {
                            future_cpu_reads.push((at, at.saturating_add(len)));
                        }
                    }
                    &Step::Plane((at, len), _) => {
                        if len > 0 {
                            future_cpu_reads.push((at, at.saturating_add(len)));
                        }
                    }
                    &Step::Host(_, (from, to)) if from < to => {
                        future_cpu_reads.push((from, to));
                    }
                    _ => {}
                }
                gpu_only_steps.push(is_gpu_only);
            }
        }
        gpu_only_steps.reverse();
        let mut list_step_offsets: Vec<usize> = Vec::with_capacity(runs.len());
        let mut step_cursor = 0usize;
        for &count in &list_step_counts {
            list_step_offsets.push(step_cursor);
            step_cursor += count;
        }
        let step_is_gpu_only = |list_idx: usize, step_idx: usize| -> bool {
            list_step_offsets
                .get(list_idx)
                .and_then(|&off| gpu_only_steps.get(off + step_idx))
                .copied()
                .unwrap_or(false)
        };
        // Skip waking/stalling `victory-heap-sync` on empty upload-only lists (35–40×/frame)
        // OR when zero hooked/waited/unhooked heap slots are dirty (`sync_heaps_needed()`);
        // when real work is present, honor `heap_marks` only if `mark` is still ahead of
        // `sync_done()` so a stale mark can never skip syncing dirty shader heaps.
        let heaps_synced =
            if !runs_touch_heap && has_vk_cmds && crate::descriptor::sync_heaps_needed() {
                let mark = crate::heap_marks::needed();
                if mark != 0 {
                    Some(crate::descriptor::begin_sync_heaps_after(mark))
                } else {
                    Some(crate::descriptor::begin_sync_heaps())
                }
            } else {
                None
            };
        let mut batch = Batch::reused();
        let (mut copies_us, mut up_us, mut tx_us) = (0u64, 0u64, 0u64);
        let mut prep_touched_heap = false;
        // Batch `Step::Texture` and `prelude_uploads` across consecutive lists in `runs`
        // (flushing only on CPU-executed `Copy`/`CopyMem`/`Run`/`Placed` or texture-dependent
        // `Step::Host` boundaries) so all remaining synchronous texture refreshes run in ONE
        // parallel `batch.refresh_textures()`.
        let mut pending_prelude: Vec<usize> = Vec::new();
        let flush_textures_and_preludes = |batch: &mut Batch,
                                           pending_prelude: &mut Vec<usize>,
                                           tx_us: &mut u64,
                                           up_us: &mut u64| {
            if !batch.due.is_empty() {
                let t0 = Instant::now();
                batch.refresh_textures();
                *tx_us += t0.elapsed().as_micros() as u64;
            }
            if !pending_prelude.is_empty() {
                let t0 = Instant::now();
                for idx in pending_prelude.drain(..) {
                    for (upload, _) in runs[idx].prelude_uploads(batch) {
                        upload.upload_to_vulkan();
                    }
                }
                *up_us += t0.elapsed().as_micros() as u64;
            }
        };
        for (list_idx, list) in runs.iter().enumerate() {
            // Check whether this list contains any ordering boundary (`Copy`/`CopyMem`/`Run`/`Placed`
            // executing on CPU, or a texture-dependent `Step::Host`) while holding no other
            // `deferred()` lock: if so, flush prior lists' textures and `prelude_uploads` up front
            // so `pending_prelude` is empty before we hold `list.deferred()` (preventing
            // self-deadlock if the title submits the same list twice in one call).
            let has_boundary = !pending_prelude.is_empty() && {
                let deferred = list.deferred();
                !deferred.host_needs_textures.is_empty()
                    || deferred.copies.iter().enumerate().any(|(step_idx, step)| match step {
                        Step::Copy(..)
                        | Step::Run(RunStep::CopyMem { .. })
                        | Step::Placed(_) => !step_is_gpu_only(list_idx, step_idx),
                        Step::Run(RunStep::Closure(_)) => true,
                        _ => false,
                    })
            };
            if has_boundary {
                flush_textures_and_preludes(&mut batch, &mut pending_prelude, &mut tx_us, &mut up_us);
            }
            let cp_t0 = Instant::now();
            let flushed_before = tx_us + up_us;
            let deferred = list.deferred();
            let run_touches_heap = deferred.run_touches_heap_any
                || deferred
                    .run_dsts
                    .iter()
                    .any(|&(_, d, l)| crate::descriptor::in_shader_heap(d, l));
            for (step_idx, step) in deferred.copies.iter().enumerate() {
                match step {
                    &Step::Copy(dst, src, len) => {
                        // GPU-only buffer copies execute strictly in command order on the Vulkan
                        // queue (`VkCmd::CopyBuffer`), skipping redundant CPU `copy_mapped`,
                        // `watch::wrote`, and premature `refresh_textures_captured`.
                        if step_is_gpu_only(list_idx, step_idx) {
                            continue;
                        }
                        if batch.due_overlaps(dst, len) {
                            let t0 = Instant::now();
                            batch.refresh_textures_captured();
                            tx_us += t0.elapsed().as_micros() as u64;
                        }
                        if crate::descriptor::in_shader_heap(dst, len) {
                            prep_touched_heap = true;
                            if crate::heap_marks::on() {
                                crate::heap_marks::prep_wrote();
                            }
                        }
                        copy_mapped(dst as *mut u8, src as *const u8, len, true);
                        crate::watch::wrote(dst, len);
                        crate::vk_vram_residency::heapfeed_layer_wrote(dst, len);
                    }
                    &Step::Run(RunStep::CopyMem { dst, src, len }) => {
                        let (d, s) = (dst as usize, src as usize);
                        if step_is_gpu_only(list_idx, step_idx) {
                            continue;
                        }
                        if batch.due_overlaps(d, len) {
                            let t0 = Instant::now();
                            batch.refresh_textures_captured();
                            tx_us += t0.elapsed().as_micros() as u64;
                        }
                        if crate::descriptor::in_shader_heap(d, len) {
                            prep_touched_heap = true;
                            if crate::heap_marks::on() {
                                crate::heap_marks::prep_wrote();
                            }
                        }
                        if len > 0
                            && crate::texture::committed(s as *const u8, len)
                            && crate::texture::committed(d as *const u8, len)
                        {
                            // SAFETY: both ranges are committed title memory.
                            unsafe { std::ptr::copy(s as *const u8, d as *mut u8, len) };
                            crate::watch::wrote(d, len);
                            crate::vk_vram_residency::heapfeed_layer_wrote(d, len);
                        }
                    }
                    Step::Run(RunStep::Closure(work)) => {
                        let run_dst = deferred
                            .run_dsts
                            .iter()
                            .find(|&&(idx, _, _)| idx == step_idx)
                            .map(|&(_, d, l)| (d, l));
                        if let Some((d, l)) = run_dst
                            && !crate::descriptor::in_shader_heap(d, l)
                            && crate::vk_vram_residency::heapfeed_overlaps(d, l)
                        {
                            continue;
                        }
                        if !batch.due.is_empty() {
                            let t0 = Instant::now();
                            batch.refresh_textures_captured();
                            tx_us += t0.elapsed().as_micros() as u64;
                        }
                        let touches_heap = match run_dst {
                            Some((d, l)) => crate::descriptor::in_shader_heap(d, l),
                            None => run_touches_heap,
                        };
                        if touches_heap {
                            prep_touched_heap = true;
                            if crate::heap_marks::on() {
                                crate::heap_marks::prep_wrote();
                            }
                        }
                        work();
                        if let Some((d, l)) = run_dst {
                            crate::vk_vram_residency::heapfeed_layer_wrote(d, l);
                        }
                    }
                    Step::Host(work, _) => {
                        // Only flush `batch.due` before `Step::Host` steps that consume refreshed
                        // `Staging` buffers (e.g. non-prelude / bake texture uploads), avoiding
                        // batch fragmentation on `FLIPS` / `expand_rects` / `host_write_listed`.
                        if !batch.due.is_empty()
                            && deferred.host_needs_textures.contains(&step_idx)
                        {
                            let t0 = Instant::now();
                            batch.refresh_textures();
                            tx_us += t0.elapsed().as_micros() as u64;
                        }
                        work();
                    }
                    Step::Texture(staging) => {
                        if batch.texture_due(staging) {
                            batch.due.push(staging.clone());
                            if !wide_textures() {
                                let t0 = Instant::now();
                                batch.refresh_textures_captured();
                                tx_us += t0.elapsed().as_micros() as u64;
                            }
                        }
                    }
                    Step::Plane(_, fill) => {
                        fill();
                    }
                    Step::Placed(p) => {
                        if step_is_gpu_only(list_idx, step_idx) {
                            continue;
                        }
                        if batch.due_overlaps(p.dst, p.len) {
                            let t0 = Instant::now();
                            batch.refresh_textures_captured();
                            tx_us += t0.elapsed().as_micros() as u64;
                        }
                        if crate::descriptor::in_shader_heap(p.dst, p.len) {
                            prep_touched_heap = true;
                            if crate::heap_marks::on() {
                                crate::heap_marks::prep_wrote();
                            }
                        }
                        let _ = p.prepare(true, false);
                        crate::vk_vram_residency::heapfeed_layer_wrote(p.dst, p.len);
                    }
                    Step::Fill(..)
                    | Step::Refresh(..)
                    | Step::RefreshSet(_)
                    | Step::GpuWrite(..) => {}
                }
            }
            drop(deferred);
            let elapsed_cp = cp_t0.elapsed().as_micros() as u64;
            let flushed_during = (tx_us + up_us).saturating_sub(flushed_before);
            copies_us += elapsed_cp.saturating_sub(flushed_during);
            if list.has_prelude_uploads.load(Ordering::Relaxed) {
                pending_prelude.push(list_idx);
            }
        }
        flush_textures_and_preludes(&mut batch, &mut pending_prelude, &mut tx_us, &mut up_us);
        let (hs_us, mw_us) = if let Some(heaps_synced) = heaps_synced {
            let heaps_began = Instant::now();
            drop(heaps_synced);
            if prep_touched_heap {
                // Prep steps (`Copy`/`Placed` into shader heap or `Step::Run`) ran
                // after `heaps_synced` was begun; run a serialized post-prep round
                // synchronously before `make_waiting()` and `on_lists_submitted_parts`.
                drop(crate::descriptor::begin_sync_heaps());
            }
            let hs = heaps_began.elapsed().as_micros() as u64;
            if crate::heap_marks::on() {
                crate::heap_marks::heaps_waited(hs * 1000);
            }
            let mw_t0 = Instant::now();
            crate::descriptor::make_waiting();
            let mw = mw_t0.elapsed().as_micros() as u64;
            (hs, mw)
        } else if has_vk_cmds {
            let hs = if prep_touched_heap || crate::descriptor::sync_heaps_needed() {
                let heaps_began = Instant::now();
                drop(crate::descriptor::begin_sync_heaps());
                let hs = heaps_began.elapsed().as_micros() as u64;
                if crate::heap_marks::on() {
                    crate::heap_marks::heaps_waited(hs * 1000);
                }
                hs
            } else {
                0
            };
            let mw_t0 = Instant::now();
            crate::descriptor::make_waiting();
            (hs, mw_t0.elapsed().as_micros() as u64)
        } else if prep_touched_heap {
            let heaps_began = Instant::now();
            drop(crate::descriptor::begin_sync_heaps());
            let hs = heaps_began.elapsed().as_micros() as u64;
            if crate::heap_marks::on() {
                crate::heap_marks::heaps_waited(hs * 1000);
            }
            (hs, 0)
        } else {
            (0, 0)
        };
        crate::vulkan_bridge::add_submit_prep_us(prep_t0.elapsed().as_micros() as u64);
        crate::vulkan_bridge::add_submit_prep_split(
            copies_us,
            up_us,
            tx_us,
            hs_us,
            mw_us,
        );
        crate::vulkan_bridge::on_lists_submitted_parts(&ids, parts);
        let mut deferred_writes = Vec::new();
        for list in runs {
            deferred_writes.extend_from_slice(&list.deferred().writes);
        }
        crate::vulkan_bridge::defer_memory_writes(&deferred_writes);
        batch.give_back();
        crate::vulkan_bridge::defer_submission_finished(this_submission);
        drop(_submitted);
        if this_submission & 15 == 0 {
            bury(FINISHED.load(Ordering::Acquire));
        }
        static LAST_SWEEP_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let now = coarse_ms();
        let last = LAST_SWEEP_MS.load(Ordering::Relaxed);
        if now.saturating_sub(last) >= 1500
            && LAST_SWEEP_MS
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            sweep();
        }
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        // Behind what the title's queues were given before it.
        crate::queue::before_sync();
        if self.vk_bypass_submit() {
            self.submit_vulkan_bypass(runs, &[]);
            return;
        }
        let _ = self.submit(runs, &[], false, false);
    }

    /// Runs a closed internal upload-only host list synchronously without
    /// draining title queues (`queue::before_sync`), so it is deadlock-safe
    /// when invoked from `VICTORY_THIN=1` worker threads. Settles in-flight
    /// GPU work and waits for the upload list's fence before returning.
    pub(crate) fn execute_sync_internal(&self, list: &HostList) {
        if self.vk_bypass_submit() {
            self.submit_vulkan_bypass(&[list], &[]);
            // Explicit sync/bake lists may carry upload-only texture copies whose results
            // must be flushed immediately even with `VICTORY_VK_COALESCE_UP_FLUSHES=1`.
            crate::vulkan_bridge::flush_pending_uploads_fire_and_forget();
            return;
        }
        let _ = self.submit(&[list], &[], false, false);
    }

    /// Probe only (`upscaler-check --combined`, `VICTORY_CHECK_SR_ASYNC=1`):
    /// a closed list of raw barriers and SDK calls goes to the direct queue
    /// behind everything sent before it and is not waited for; `fence` is
    /// signalled with `value` once it has run. No host state tracking or
    /// settling applies: the caller keeps the list's resources alive and
    /// waits for `value` before resetting the list or releasing them. Later
    /// work on the same queue (the compositor's present) runs after it.
    pub(crate) fn execute_unwaited(&self, list: &HostList, fence: &ID3D12Fence, value: u64) -> windows::core::Result<()> {
        // One sender at a time, as for every other submission to this queue.
        let _order = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a closed list on our queue; the caller keeps it and what it names alive until `value`.
        unsafe {
            self.queue.ExecuteCommandLists(&[Some(list.list.cast()?)]);
            // Execution has already been submitted. Returning an error here
            // would let the caller release resources without a completion
            // marker. Use the host's fatal GPU path; do not unwind teardown.
            if let Err(e) = self.queue.Signal(fence, value) {
                fail(format_args!("combined SR: queue Signal({value}) failed after submission: {e}"));
            }
            Ok(())
        }
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>) {
        self.execute_parts(lists, order, &[]);
    }

    /// [`Host::execute_late`] of parts of submissions in one: another begins
    /// at each place of `order` in `parts` ([`joins`]).
    pub(crate) fn execute_parts(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        if self.vk_bypass_submit() {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit_vulkan_bypass(&runs, parts);
            crate::list::recycle_deferred(lists, order);
            return;
        }
        late_threads();
        if let Some(cut) = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            card_steps::cut_for(&runs).or_else(|| free_cut(&runs)).or_else(|| cut_waiting(&runs, parts))
        } {
            match split(lists, order, cut) {
                Ok([(lists, order), (more, behind)]) => {
                    let first: Vec<usize> = parts.iter().copied().filter(|&p| p < cut).collect();
                    let second: Vec<usize> = parts.iter().filter(|&&p| p > cut).map(|p| p - cut).collect();
                    self.execute_parts(lists, order, &first);
                    self.execute_parts(more, behind, &second);
                }
                Err((lists, order)) => self.send_late(lists, order, parts),
            }
            return;
        }
        self.send_late(lists, order, parts);
    }

    fn send_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        let apart = split_send() && !crate::vulkan_bridge::is_active();
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit(&runs, parts, true, apart)
        };
        let Some((mut submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return;
        };
        let after = std::time::Instant::now();
        let told = !sent.writes.is_empty();
        let sizes = crate::memory::asked_sizes(order.iter().map(|&i| lists[i].host()));
        let most = {
            let mut line = line();
            line.joined(&sent.back, &sent.texture_back_ranges);
            let Line { line: items, lists: flying, target, .. } = &mut *line;
            *flying += order.len();
            *target = *submitted;
            items.push(Late::Run(Flight {
                number: sent.number,
                fence: *target,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
                image: sent.image,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
            *flying >= late_most()
        };
        // Published: in the air from here on; the sender sends it.
        if let Some(handoff) = sent.handoff {
            publish(handoff);
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        if told && !late_writes() {
            self.settle(&mut submitted, WHY_WRITES);
        } else if sizes {
            self.settle(&mut submitted, WHY_READ);
        } else if most && relay_exact() {
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < late_most());
        } else if most {
            self.settle(&mut submitted, WHY_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        drop(submitted);
        // Published: the helper thread does it, poked by every landing
        // ([`late_helper`]), and this one goes on to the next submission.
        if !apart {
            let _landing = crate::timeline::span("landed lists reset and given back");
            land();
        }
        AFTER_SEND.fetch_add(after.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late_free_present`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    fn execute_own(&self, list: &HostList) -> u64 {
        late_threads();
        let Some((submitted, sent)) = self.submit(&[list], &[], true, false) else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            line.joined(&sent.back, &sent.texture_back_ranges);
            let Line { line: items, lists: flying, target, .. } = &mut *line;
            *flying += 1;
            *target = *submitted;
            items.push(Late::Run(Flight {
                number,
                fence: *target,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
                image: sent.image,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// [`sender`]: the rest of [`Host::submit`] for a published submission
    /// ([`split_send`]), without the submission lock.
    fn send_published(&self, mut h: Handoff) {
        let began = std::time::Instant::now();
        let split = Split::begin_sending();
        let mut stage = crate::timeline::span("sending: copies in the card's memory");
        // The compare's results start from the beginning only when no plan
        // is out: until every flight ahead of this one has landed (those
        // published behind it have no plan yet, and only this thread sends
        // them). Ahead of it is every flight with a lower fence value, and
        // each has been sent by now, so the wait ends: the values are given
        // under the submission lock in the order of publishing, this thread
        // sends the published ones in that order, and one sent under the
        // lock (the present's copy, a submission from before the split was
        // switched on) was on the queue before the lock was let go, which is
        // before this one was published (or, with `VICTORY_SEND_THREAD=1`,
        // handed to our send thread before it, which the sends below wait
        // for). Those hold plans too: left out,
        // their plans stayed out and the results never started again.
        if h.flown && self.card_results_low() {
            let waiting = std::time::Instant::now();
            sender_wait(|line| !line.settling && !line.line.iter().any(|l| matches!(l, Late::Run(f) if f.fence < h.fence)));
            SEND_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let card = h.take.take().and_then(|take| self.card_record(take, None, h.flown));
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            h.lists.push(Some(check));
        }
        // The plan goes with its flight before the card can reach it.
        if let Some(card) = card {
            let mut line = line();
            match line.line.iter_mut().find_map(|l| match l {
                Late::Run(f) if f.number == h.number => Some(f),
                _ => None,
            }) {
                Some(flight) => flight.card = Some(card),
                None => fail(format_args!("a published submission is not in the line (VICTORY_SUBMIT_SPLIT)")),
            }
        }
        // With the image: the prelude is recorded and executed here, behind the
        // list `card_record` sent and ahead of the submission's lists, and the
        // gather goes behind the compare. What it holds goes with the flight the
        // same way, before the card can reach the lists.
        if let Some(take) = h.image.take() {
            let (done, gather) = image::record(self, take, false);
            h.lists.extend(gather.map(Some));
            if let Some(done) = done {
                let mut line = line();
                match line.line.iter_mut().find_map(|l| match l {
                    Late::Run(f) if f.number == h.number => Some(f),
                    _ => None,
                }) {
                    Some(flight) => flight.image = Some(Imaged::Done(done)),
                    None => fail(format_args!("a published submission is not in the line (VICTORY_IMAGE)")),
                }
            }
        }
        split.part(4);
        stage.next("sending: waiting for the heaps' records");
        let heaps_began = std::time::Instant::now();
        drop(h.heaps);
        if crate::heap_marks::on() {
            crate::heap_marks::heaps_waited(heaps_began.elapsed().as_nanos() as u64);
        }
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        // The slots its steps on the card fill, after the records.
        if let Some(slots) = h.slots.take() {
            stage.next("sending: the slots steps on the card fill");
            slots.write();
        }
        split.part(15);
        stage.next("sending: the lists");
        // When it runs on the card, for the timeline.
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            h.lists.insert(0, Some(ahead));
            h.lists.push(Some(behind));
            h.firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        #[cfg(feature = "diagnostics")]
        if let Some([front, behind]) = self.span_lists(h.fence) {
            h.lists.insert(0, Some(front));
            h.lists.push(Some(behind));
            h.firsts.iter_mut().for_each(|first| *first += 1);
        }
        let cuts: Vec<usize> = h.parts.iter().filter_map(|&n| h.firsts.get(n).copied()).collect();
        // A submission not published (the present's copy through
        // `execute_own`, say) that took a lower fence value under the
        // submission lock may still be with our send thread
        // (`VICTORY_SEND_THREAD=1`), which hands over its job before that
        // lock is let go: its lists go on the queue first, so the fence
        // values complete in the order they were given. That thread takes
        // none of the queue-order, submission or line locks. A job that images
        // also takes the image's lists and pools, the landing's gather plan,
        // the host's buffer pools and spares and the residency barrier
        // ([`send_thread::Job::run`]); no caller of `wait_idle` holds any of
        // them (this one holds none), which is what keeps the wait from
        // closing a circle. (Without the switch nothing is outstanding and
        // this returns at once.)
        send_thread::wait_idle();
        // SAFETY: closed lists; the fence is ours, and its value was given
        // under the submission lock, in the order of this thread's sends.
        let signalled = unsafe {
            let mut from = 0;
            for to in cuts.into_iter().chain([h.lists.len()]) {
                self.queue.ExecuteCommandLists(&h.lists[from..to]);
                from = to;
            }
            self.queue.Signal(&self.fence, h.fence)
        };
        awake::sent(&self.device);
        #[cfg(feature = "diagnostics")]
        crate::timeline::sent(sending, h.fence, stamp, two_queues::title_kind() == Some(two_queues::COMPUTE));
        self.card_sent();
        if let Err(e) = signalled {
            fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
        }
        split.part(5);
        SEND_STATS[0].fetch_add(1, Ordering::Relaxed);
        SEND_STATS[1].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// Waits for the card to run every flight in the air ([`late`]) and
    /// does what they left to do, as [`Host::execute`] does for one
    /// submission after its wait: the pieces their shaders wrote in copies
    /// in the card's memory are fetched and merged (each once), the ranges
    /// they declared in the other copies are compared and copied back
    /// (each byte once, whichever flights declared it), and then, in the
    /// order they were given: their bottom-of-pipe writes and the fence
    /// signals behind them. `submitted` is the submission lock's value;
    /// `why` one of the `WHY_` places. Nothing happens if nothing flies.
    ///
    /// Everything in the air is settled, never the first flights alone:
    /// the merge writes the copies' CPU side, which a flight still on the
    /// card may be writing too.
    fn settle(&self, submitted: &mut u64, why: usize) {
        if !late() {
            return;
        }
        if relay() {
            // Nothing is settled here: the thread that lands flights does
            // it, in order, and this waits until nothing is in the air and
            // nothing is being landed. Every point that settled before
            // comes here, so each still sees title memory, fences and
            // bottom-of-pipe values as after a settle.
            relay_wait(why, |line| line.line.is_empty() && !line.settling);
            return;
        }
        let was_working = working(true);
        let _settling = crate::timeline::span("settling flights");
        let mut counted = false;
        loop {
            let items = {
                let mut line = line();
                if line.line.is_empty() {
                    line.settling = false;
                    break;
                }
                line.settling = true;
                line.written.clear();
                line.narrow.clear();
                line.lists = 0;
                std::mem::take(&mut line.line)
            };
            let flights = items.iter().filter(|i| matches!(i, Late::Run(_))).count();
            if !counted {
                counted = true;
                LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
                LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
            }
            LATE_STATS[11].fetch_add(flights as u64, Ordering::Relaxed);
            if flights > 0 {
                submitting(2, flights);
                let waiting = std::time::Instant::now();
                // SAFETY: the fence and event are ours, under the
                // submission lock; `submitted` is the last value signalled.
                unsafe {
                    match self.fence.SetEventOnCompletion(*submitted, self.event) {
                        Ok(()) => {
                            working(false);
                            #[cfg(feature = "diagnostics")]
                            let _card = crate::timeline::card_wait(Some(*submitted));
                            WaitForSingleObject(self.event, INFINITE);
                            stood(waiting);
                            working(true);
                        }
                        Err(e) => tracing::warn!(error = %e, "submissions sent ahead not waited for"),
                    }
                }
                let gpu = waiting.elapsed();
                LATE_STATS[12].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                LATE_WAITED[why.min(10)].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::copystat::card_waited(gpu.as_micros() as u64, || {
                    format!("{flights} submissions sent ahead, settled together")
                });
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = items
                        .iter()
                        .filter_map(|i| match i {
                            Late::Run(f) => Some(f),
                            _ => None,
                        })
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {flights} submissions sent ahead (VICTORY_LATE_WAIT=1) of {} lists{}{}",
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                submitting(3, flights);
                let copying = std::time::Instant::now();
                let mut seen = std::collections::HashSet::new();
                let mut back: Vec<Declared> = Vec::new();
                for item in &items {
                    let Late::Run(flight) = item else {
                        continue;
                    };
                    if let Some(card) = &flight.card {
                        self.card_back(card, submitted, &mut seen);
                    }
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                hand_back(&back);
                COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // In the order given: what tells the title the card is done.
            let mut last = 0;
            let mut landed = Vec::new();
            for item in items {
                match item {
                    Late::Run(mut flight) => {
                        last = flight.number;
                        for &i in &flight.order {
                            read_backs(flight.lists[i].host());
                        }
                        if let Some(card) = flight.card {
                            self.card_done(card);
                        }
                        for detached in &mut flight.lists {
                            detached.release_tables();
                            detached.release_scratch();
                        }
                        landed.push((flight.lists, flight.order));
                    }
                    Late::Write(at, what, bytes) => what.write(at as *mut u8, bytes),
                    Late::Signal(fence, value) => crate::fence::set(fence.as_this(), value),
                }
            }
            if last > 0 {
                FINISHED.store(last, Ordering::Release);
                bury(last);
            }
            line().landed.extend(landed);
        }
        if counted {
            self.log_messages();
            submitting(0, 0);
            // What was settled may be what a queue stands at, and the
            // caller may not be one that looks (a read-back, a present).
            if why != WHY_CARD_DONE {
                line().poke = true;
                LINE_MOVED.notify_one();
            }
        }
        working(was_working);
    }

    /// For a submission of `runs` that refreshes the ranges `stale` of host
    /// copies, which flights may be writing and the title wrote too
    /// ([`stale_under_flights`]): the flights land first. `ranges` are
    /// those of the submission's one asking, which is made again.
    ///
    /// With [`card_steps`] only the flights that declared them: a range of
    /// a copy nobody declared any more is refreshed like any other. What
    /// they landed is title memory written, so everything is asked and
    /// looked at again; what is left after three times waits as before.
    fn settle_stale(
        &self,
        submitted: &mut u64,
        runs: &[&HostList],
        mut stale: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        ranges: &[(usize, usize)],
    ) {
        if relay_exact() && card_steps::stage() > 0 {
            for _ in 0..3 {
                #[cfg(feature = "diagnostics")]
                blame_stale(&stale);
                relay_wait(WHY_STALE, |_| stale.iter().all(|(shadow, from, to)| !shadow.writes_pending_in(*from, *to)));
                crate::watch::ask_once(ranges);
                stale = stale_under_flights(runs);
                if stale.is_empty() {
                    return;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        blame_stale(&stale);
        self.settle(submitted, WHY_STALE);
        crate::watch::ask_once(ranges);
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent, and what is
    /// to be done once they have run comes back with the submission lock
    /// still held.
    ///
    /// `parts`: the lists of `runs` at which another part begins
    /// ([`joins`]): those go to the queue in calls of their own, one after the
    /// other, as they would have.
    ///
    /// `publish` ([`split_send`], with `late`): the submission is prepared and
    /// published, and the thread that sends submissions sends it
    /// (`Sent::handoff`); else it is sent here, after every one published.
    fn submit<'a>(
        &'a self,
        runs: &[&HostList],
        parts: &[usize],
        late: bool,
        publish: bool,
    ) -> Option<(std::sync::MutexGuard<'a, u64>, Sent)> {
        // With `VICTORY_COMING_AT_SUBMIT=1`, what the heap pass beside the
        // recording finds is waited for here, ahead of the submission lock,
        // and not at the list's close, where a recording thread waited for
        // it with the title's Close call held. Nothing reads a list's
        // refreshes before this (`joinable` and `will_meet` pass them over),
        // and its descriptors are only read once it runs.
        if coming_at_submit() {
            for list in runs {
                list.take_coming();
            }
        }
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut stage = crate::timeline::span("submit: the submission lock");
        let mut timing = (late && submission_timing()).then(|| SubmissionTiming::new(called, runs.len(), parts.len() + 1));
        let mut next = |name| {
            stage.next(name);
            if let Some(timing) = &mut timing {
                timing.next(name);
            }
        };
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // What goes to the queue from here goes behind what was published
        // (with `VICTORY_SUBMIT_SPLIT` unset nothing ever is, and this
        // returns at once).
        if !publish {
            wait_sent();
        }
        // What the copy sets of these lists are, before the card steps' list
        // is put in front (`VICTORY_REFRESH_SET`).
        sets::begin(runs, parts);
        // Upscalings these lists recorded, in submission order: the next
        // present tags the latest (frame generation).
        for run in runs {
            let id = run.take_upscale();
            if crate::streamline::fsr::ml_active() {
                let camera = std::mem::take(&mut run.deferred().framegen_camera);
                crate::streamline::submitted(id, Some(camera));
            } else if id != 0 {
                crate::streamline::submitted(id, None);
            }
            let id = run.take_hudless();
            if id != 0 {
                crate::streamline::hudless_submitted(id);
            }
        }
        let was_working = working(true);
        submitting(1, runs.len());
        // The round of the heaps' records asked for when the title submitted
        // these lists, if that is known (`crate::heap_marks`, 0: not).
        let heaps_mark = if late { crate::heap_marks::needed() } else { 0 };
        // Else with [`heap_sync_first`]: the heaps' records begun now, beside
        // the planning of steps done on the card and the look at flights.
        let first_heaps = (late && heaps_mark == 0 && heap_sync_first()).then(crate::descriptor::begin_sync_heaps);
        let ahead = Split::begin();
        SPLIT[11].fetch_add(called.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let mut batch = Batch::reused();
        // `VICTORY_ASK_FIRST`: the submission's one asking begun now, on a
        // thread of its own, beside the planning and the look at flights
        // below; it is waited for where it was made before.
        let asked_first = (late && crate::watch::first() && !upcheck::on()).then(|| {
            batch.copy_spans(runs);
            let ranges: Vec<(usize, usize)> = batch.spans.iter().filter(|s| s.0.asked_ahead()).map(|s| (s.1, s.2)).collect();
            SPLIT[8].fetch_add(ahead.so_far(), Ordering::Relaxed);
            let first = crate::watch::ask_first(ranges);
            ahead.part(0);
            first
        });
        // Whether flights were settled for the sweep meanwhile.
        let mut settled_for_sweep = false;
        next("submit: steps given to the card");
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        // Or the reads are done on the card, behind the flights.
        let mut own = if late { self.card_steps(runs, publish && off_line()) } else { None };
        ahead.part(12);
        next("submit: waiting for flights it reads from");
        let mut waited_for_flights = false;
        // Fills left to [`beside`].
        let mut put_beside: Vec<(usize, usize)> = Vec::new();
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if own.is_none()
            && let Some(why) = late_blocked(runs)
        {
            waited_for_flights = true;
            #[cfg(feature = "diagnostics")]
            let seen = if fill_wait::on() { fill_wait::before(&line().written.clone(), runs) } else { Vec::new() };
            if relay_exact()
                && why == WHY_READ
                && let Some(steps) = beside::steps(&self.device, runs)
            {
                put_beside = steps;
            } else if relay_exact() && why == WHY_READ {
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| {
                    blocked_by(line.blocking(), runs, false).is_none() && !card_steps::copied_read(&card_steps::copies(line), runs)
                });
            } else {
                self.settle(&mut submitted, why);
            }
            #[cfg(feature = "diagnostics")]
            fill_wait::after(seen);
        }
        ahead.part(13);
        // Descriptors the title copied into placed heaps directly, before
        // command lists that index those slots are submitted. (Begun first:
        // again after a wait for flights, whose landings wrote title memory,
        // as the round began here saw them; the first is not waited for.)
        // With a mark (`crate::heap_marks`): that round, unless the
        // submission waited for flights, whose landings came after it.
        let heaps_synced = match first_heaps {
            Some(first) if !waited_for_flights => {
                HEAP_SYNC_FIRST[0].fetch_add(1, Ordering::Relaxed);
                first
            }
            first => {
                if let Some(first) = first {
                    HEAP_SYNC_FIRST[1].fetch_add(1, Ordering::Relaxed);
                    std::mem::forget(first);
                }
                if heaps_mark != 0 && !waited_for_flights {
                    crate::descriptor::begin_sync_heaps_after(heaps_mark)
                } else {
                    crate::descriptor::begin_sync_heaps()
                }
            }
        };
        // That list runs first, and is one of the submission's from here on.
        let with: Vec<&HostList>;
        let runs = match &own {
            Some(own) => {
                with = std::iter::once(own.list()).chain(runs.iter().copied()).collect();
                &with[..]
            }
            None => runs,
        };
        let parts: Vec<usize> = parts.iter().map(|&n| n + usize::from(own.is_some())).collect();
        // The plan for two queues: the textures' states before the preludes
        // move them.
        let probe = two_queues::on().then(|| two_queues::probe(runs));
        next("submit: the sweep");
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if sweep_async() && !upcheck::on() {
            // On its own thread (`VICTORY_SWEEP_ASYNC`): what it lets go of
            // is retired, so it needs no moment with nothing in the air and
            // no settle here.
            let now = now_ms();
            let last = SWEPT.load(Ordering::Relaxed);
            if now > last + 1500 && now > last + self.sweep_every_ms().min(5000) {
                SWEPT.store(now, Ordering::Relaxed);
                sweep_wake();
            }
        } else if !behind {
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present()
            && now_ms() > SWEPT.load(Ordering::Relaxed) + self.sweep_every_ms()
            && sweep_ahead()
            && !upcheck::on()
        {
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present() && now_ms() > SWEPT.load(Ordering::Relaxed) + self.sweep_every_ms() {
            // With the present sent ahead nothing else brings a moment
            // with nothing in the air: one is made for the sweep.
            self.settle(&mut submitted, WHY_SYNC);
            settled_for_sweep = true;
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        let behind = late && flying();
        next("submit: gathering what to ask about");
        // The helpers awake from here to the end (`VICTORY_PASSES_HOT`,
        // `crate::shadow::passes_hot_us`): this submission's passes find
        // them so, the waking overlapping the asking below.
        let _hot = crate::shadow::hot();
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        ahead.part(14);
        #[cfg(feature = "diagnostics")]
        let lock = (started - called).as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        let split = Split::begin();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        // One write-watch asking for everything the submission refreshes
        // (`VICTORY_ASK_ONCE`): per copy, the span of its refreshed ranges.
        if crate::watch::once() {
            batch.copy_spans(runs);
            let Batch { spans, ranges, .. } = &mut batch;
            ranges.clear();
            ranges.extend(spans.iter().filter(|s| s.0.asked_ahead()).map(|s| (s.1, s.2)));
            SPLIT[8].fetch_add(split.so_far(), Ordering::Relaxed);
            next("submit: asking the write watch");
            match asked_first {
                // Begun beside the first steps: waited for here. Made again,
                // whole, if flights were waited for or settled since (what
                // they landed is title memory written); else only what it
                // does not hold is asked: the ranges of the list of steps
                // done on the card, which was made after it.
                Some(first) => {
                    first.wait();
                    ASKED_FIRST[0].fetch_add(1, Ordering::Relaxed);
                    if waited_for_flights || settled_for_sweep {
                        ASKED_FIRST[1].fetch_add(1, Ordering::Relaxed);
                        crate::watch::ask_once(&batch.ranges);
                    } else if crate::watch::ask_more(&batch.ranges) {
                        ASKED_FIRST[2].fetch_add(1, Ordering::Relaxed);
                    }
                }
                None => crate::watch::ask_once(&batch.ranges),
            }
            split.part(0);
            next("submit: title bytes under flights' writes");
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            if upcheck::on() {
                upcheck::order(runs);
                if behind {
                    upcheck::reads(runs);
                }
            }
            let stale = if behind { batch.stale_under_flights() } else { Vec::new() };
            if !stale.is_empty() {
                let settling = std::time::Instant::now();
                self.settle_stale(&mut submitted, runs, stale, &batch.ranges);
                settled += settling.elapsed();
            }
        } else if behind && !stale_under_flights(runs).is_empty() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_STALE);
            settled += settling.elapsed();
        }
        split.part(1);
        // The image reads `Batch::spans` for its plan below, which only the
        // asking above and `refresh_front` made: made here if neither did.
        if image::on() && batch.spans.is_empty() && !runs.is_empty() {
            batch.copy_spans(runs);
        }
        // What flights in the air may write.
        let air = line().written.clone();
        // With the image: before a step writes title memory itself (a copy done
        // on the CPU, a step that may write anywhere, a placed copy into a copy
        // that is not imaged) the last capture on the copy queue must have read
        // title memory, or it could read what the step writes. One or two such
        // steps a frame; a copy the card takes waits too, not worth telling apart.
        let title_writes = image::on() && writes_title_memory(runs);
        if title_writes {
            image::wait_issued();
        }
        // A submission whose steps store nothing into title memory plans beside
        // them: the plan is the same one (`image::plan_begin`), and the helpers
        // walk while this thread runs the steps. One that does plans in place below.
        let planning = if image::on() && !title_writes { image::plan_begin(&batch.spans) } else { None };
        next("submit: refreshes ahead of writes");
        if refresh_front() {
            batch.refresh_front(runs, &parts);
        } else if ahead_of_writes() {
            batch.refresh_ahead(runs, |list, i| own.as_ref().is_some_and(|own| own.takes(list, i)));
        }
        next("submit: the lists' steps");
        batch.forwards = place::forwards(&air, runs);
        for (n, list) in runs.iter().enumerate() {
            list.run_deferred(&mut batch, &air, n, |i| {
                own.as_ref().is_some_and(|own| own.takes(list, i)) || beside::has(&put_beside, list, i)
            });
            firsts.push(lists.len());
            // (None unless `VICTORY_PRELUDE_UPLOADS=1`.)
            let uploads = list.prelude_uploads(&mut batch);
            if let Some(prelude) = list.prelude(&uploads, this_submission) {
                lists.push(Some(prelude));
            }
            lists.push(list.list.cast().ok());
        }
        batch.fill();
        next("submit: the last refreshes");
        batch.flush(lean::Cause::End);
        // With the image: what the title wrote of the imaged copies this
        // submission reads, as runs (the pages are stamped as taken; the capture
        // follows below, once the declared ranges are known). Inside the
        // submission's asking, as the refreshes above were.
        let image_plan = match planning {
            Some(planning) => image::plan_join(planning),
            None if image::on() => image::plan(&batch.spans),
            None => Vec::new(),
        };
        // What by-address memory stored into its arenas and directory at
        // this submission's steps, after the refresh in front of them, goes
        // into the CPU side now, before the sends take it from there
        // (`VICTORY_MEMORY_LAND_SENT=1`; empty without it). Bytes go title
        // memory -> arena -> CPU side -> send memory -> card: no hop is
        // added, the next submission's refresh of these pages moves here.
        // Without refreshes in front the flush above did it already.
        let landed = crate::memory::landed();
        if refresh_front() {
            for (shadow, from, to) in landed {
                if crate::watch::light() && lean::polled(lean::Poll::Landed, &shadow, from, to - from) {
                    continue;
                }
                let started = std::time::Instant::now();
                let copied = shadow.update(from, to - from);
                PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
                crate::memory::landed_read(copied);
            }
        }
        crate::watch::ask_once_end();
        split.part(2);
        next("submit: snapshots");
        // The snapshots of the ranges shaders may write, if they were left
        // for now (`crate::shadow::wide_back`): the refreshes are done, the
        // lists have not gone to the card.
        // (With `VICTORY_SNAP_BESIDE=1` on the kept threads, while this one
        // goes on to the copies in the card's memory.)
        #[cfg(feature = "diagnostics")]
        let snapshots = std::time::Instant::now();
        let mut snapping = None;
        if snap_beside() {
            snapping = Some(crate::shadow::snapshots_beside());
        } else {
            crate::shadow::take_snapshots();
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
        // Waits for the snapshots; its time is counted with theirs.
        let snapped = |snapping: &mut Option<crate::shadow::Beside>| {
            if let Some(snapping) = snapping.take() {
                #[cfg(feature = "diagnostics")]
                let waiting = std::time::Instant::now();
                snapping.join();
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::SnapshotUs, waiting.elapsed().as_micros() as u64);
            }
        };
        split.part(3);
        next("submit: copies in the card's memory");
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late && relay();
        // (Published: the thread that sends it waits, for the flights it sent.)
        if flown && !publish && self.card_results_low() {
            snapped(&mut snapping);
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
        }
        // The two lists of the plan for the copies in the card's memory, before
        // anything of the plan is taken: with both in hand the plan cannot end for
        // want of a list. When the system has none to give, this waits as the block
        // above does, for the flights in the air to land and the spares to go, and
        // that gives the pools both back. Published submissions too: they take
        // from the pools here, under the lock, and the thread that sends only
        // records.
        let card_lists = self.card_lists(&mut || {
            short::COUNTS[0].fetch_add(1, Ordering::Relaxed);
            if short::said(0) {
                tracing::warn!("no host list for a plan for the copies in the card's memory: waiting for the flights in the air to land");
            }
            snapped(&mut snapping);
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
        });
        // What shaders may write through views they pick: last, so that no
        // refresh of this submission leaves it alone.
        let picked = crate::picked::declare(runs);
        for (shadow, at, len) in &picked.written {
            shadow.writing(*at, *len);
        }
        let declared = declared_writes(runs);
        // With the image the ranges of imaged copies go to its gather, and the
        // old path (hashes, compare, fetched pieces) gets the others: an imaged
        // copy has no hashes to compare. The flight's `back` keeps all of them.
        let image_declared: Vec<Declared> =
            if image::on() { declared.iter().filter(|(shadow, _)| shadow.imaged()).cloned().collect() } else { Vec::new() };
        let card_declared: Option<Vec<Declared>> =
            (!image_declared.is_empty()).then(|| declared.iter().filter(|(shadow, _)| !shadow.imaged()).cloned().collect());
        let for_card: &[Declared] = card_declared.as_deref().unwrap_or(&declared);
        // Published: what goes up is taken here, before the next
        // submission's steps and refreshes write the CPU sides ([`send`]);
        // the list that sends it is recorded by the thread that sends.
        let (card, take) = if publish {
            (None, self.card_take(for_card, &picked, Some(&mut *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner())), card_lists))
        } else {
            (self.card_before(for_card, &picked, flown, card_lists), None)
        };
        // With the image: twins, and the capture of the plan enqueued under the
        // gate (or the streams alone), under the submission lock, in
        // submission order.
        let image_take = if image::on() { image::take(self, image_plan, image_declared) } else { None };
        // (Before anything writes the copies again.)
        snapped(&mut snapping);
        if let Some(probe) = probe {
            let finished = FINISHED.load(Ordering::Acquire);
            let carded = card.is_some() || take.is_some();
            two_queues::place(probe, this_submission, carded, own.is_some(), runs.len(), finished);
        }
        // The sends are taken: from here on the references hold what the
        // copies in the lists put.
        for (shadow, at, bytes) in batch.placed.drain(..) {
            shadow.placed_copy(at, &bytes);
        }
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            lists.push(Some(check));
        }
        // With the image: published, the sender records the prelude and the
        // gather ([`Host::send_published`]); sent late to the send thread, that
        // thread does ([`send_thread::Job::run`]) and leaves what it holds in
        // the flight's `Later`; else here: the prelude is executed now, ahead
        // of the lists, and the gather goes behind the compare.
        let mut image_for_job = None;
        let (image_take, image_done) = if publish {
            (image_take, None)
        } else if late && send_thread::on() {
            let later = image::Later::default();
            let held = image_take.is_some().then(|| Imaged::Later(later.clone()));
            image_for_job = image_take.map(|take| (take, later));
            (None, held)
        } else {
            match image_take.map(|take| image::record(self, take, false)) {
                Some((done, gather)) => {
                    lists.extend(gather.map(Some));
                    (None, done.map(Imaged::Done))
                }
                None => (None, None),
            }
        };
        split.part(4);
        if publish {
            // Its fence value now, under the lock: what is sent later, by
            // any thread, signals a higher one.
            *submitted += 1;
            let back = crate::picked::with(declared, &picked.written);
            let mut texture_back_ranges = Vec::new();
            for list in runs {
                texture_back_ranges.extend(list.deferred().texture_backs.iter().map(crate::texback::Back::range));
            }
            let writes = runs.iter().flat_map(|l| l.deferred().writes.clone()).collect();
            SUBMISSION_US[0].fetch_add(started.elapsed().saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let handoff = Handoff {
                number: this_submission,
                fence: *submitted,
                lists,
                firsts,
                parts,
                take,
                flown,
                heaps: heaps_synced,
                slots: own.as_mut().and_then(card_steps::Taken::slots),
                image: image_take,
            };
            let sent = Sent {
                number: this_submission,
                card: None,
                back,
                own,
                texture_back_ranges,
                writes,
                handoff: Some(Box::new(handoff)),
                image: None,
            };
            batch.give_back();
            working(was_working);
            return Some((submitted, sent));
        }
        next("submit: waiting for the heaps' records");
        let heaps_began = std::time::Instant::now();
        drop(heaps_synced);
        if crate::heap_marks::on() {
            crate::heap_marks::heaps_waited(heaps_began.elapsed().as_nanos() as u64);
        }
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        split.part(15);
        let prepared = std::time::Instant::now();
        next("submit: sending");
        // Lists pushed behind the title's that the image's gather must come before
        // (the timeline's closing stamps): `Job::run` puts the gather ahead of them.
        #[cfg(feature = "diagnostics")]
        let mut trailing = 0usize;
        #[cfg(not(feature = "diagnostics"))]
        let trailing = 0usize;
        // When it runs on the card, for the timeline.
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            lists.insert(0, Some(ahead));
            lists.push(Some(behind));
            trailing += 1;
            firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        // Run native Vulkan submission AFTER heap descriptor sync (`begin_sync_heaps`),
        // deferred texture detiling (`defer_texture` + `defer_host`), and prelude uploads
        // (`prelude_uploads` -> `PreludeUpload::record`) so all descriptors and streamed
        // textures for this submission are up to date before Vulkan executes the batch.
        if crate::vulkan_bridge::is_active() {
            let ids: Vec<usize> = runs.iter().map(|r| r.vk_id()).collect();
            crate::vulkan_bridge::on_lists_submitted_parts(&ids, &parts);
        }
        if late {
            *submitted += 1;
            #[cfg(feature = "diagnostics")]
            if let Some([front, behind]) = self.span_lists(*submitted) {
                lists.insert(0, Some(front));
                lists.push(Some(behind));
                trailing += 1;
                firsts.iter_mut().for_each(|first| *first += 1);
            }
            let cuts: Vec<usize> = parts.iter().filter_map(|&n| firsts.get(n).copied()).collect();
            // The lists go to the queue, and the fence is signalled behind
            // them, in `Job::run` (the same calls in the same order as they
            // were made here). With `VICTORY_SEND_THREAD=1` the send thread
            // does it while this one goes on to the flight's bookkeeping. The
            // flight still goes into the line from `send_late` and
            // `execute_own` after this returns, with the submission lock
            // held, so it is in the line before the next submission looks;
            // its fence value is not completed until the send thread has
            // signalled it, and every wait goes by completion.
            let fence = *submitted;
            // Fills done on threads of their own, which the lists stand
            // behind: on learned pages when the card gets here
            // ([`card_steps::put_off`], `VICTORY_LATE_FILLS=1`), and those
            // made beside the submission ([`beside`], `VICTORY_TEAM_FAST=1`).
            let mut waits: Vec<(ID3D12Fence, u64)> = Vec::new();
            if let Some(fills) = own.as_ref().map(|own| own.put_off()).filter(|fills| !fills.is_empty())
                && let Some(wait) = card_steps::put_off::send(&self.device, &self.fence, *submitted - 1, fills)
            {
                waits.push(wait);
            }
            if !put_beside.is_empty()
                && let Some(wait) = beside::send(&self.device, runs, &put_beside)
            {
                waits.push(wait);
            }
            let job = send_thread::Job::new(lists, cuts, fence, card.as_ref().map_or(0, |c| c.sent_as)).waiting(waits);
            let job = match image_for_job {
                Some((take, later)) => job.imaging(take, later, trailing),
                None => job,
            };
            #[cfg(feature = "diagnostics")]
            let job = job.timed(sending, stamp, two_queues::title_kind() == Some(two_queues::COMPUTE));
            let signalled = if send_thread::on() {
                match send_thread::hand_over(job) {
                    Ok(()) => Ok(()),
                    // The thread is gone: sent here, as without it.
                    Err(mut job) => job.run(self),
                }
            } else {
                let mut job = job;
                job.run(self)
            };
            next("submit: noting what is in the air");
            if let Err(e) = signalled {
                fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
            }
            split.part(5);
            let back = crate::picked::with(declared, &picked.written);
            let mut texture_back_ranges = Vec::new();
            for list in runs {
                texture_back_ranges.extend(list.deferred().texture_backs.iter().map(crate::texback::Back::range));
            }
            let writes = runs.iter().flat_map(|l| l.deferred().writes.clone()).collect();
            SUBMISSION_US[0].fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let sent = Sent {
                number: this_submission,
                card,
                back,
                own,
                texture_back_ranges,
                writes,
                handoff: None,
                image: image_done,
            };
            batch.give_back();
            working(was_working);
            return Some((submitted, sent));
        }
        // Diagnostics: each list on its own, timed (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if self::timing() {
            firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .map(|(&a, &b)| &lists[a..b])
                .collect()
        } else {
            vec![&lists[..]]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [&lists[..]];
        submitting(2, runs.len());
        for (i, group) in groups.iter().enumerate() {
            *submitted += 1;
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                before_send(&self.queue);
                self.queue.ExecuteCommandLists(group);
                self.card_sent();
                let waited = self
                    .queue
                    .Signal(&self.fence, *submitted)
                    .and_then(|()| self.fence.SetEventOnCompletion(*submitted, self.event));
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent(sending, *submitted, stamp, two_queues::title_kind() == Some(two_queues::COMPUTE));
                match waited {
                    Ok(()) => {
                        working(false);
                        #[cfg(feature = "diagnostics")]
                        let _card = crate::timeline::card_wait(Some(*submitted));
                        WaitForSingleObject(self.event, INFINITE);
                        stood(started);
                        working(true);
                    }
                    Err(e) => tracing::warn!(error = %e, "host submission not waited for"),
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if self::timing() {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                for (ms, op) in runs[i].slowest(frequency, usize::MAX) {
                    crate::copystat::command_took(&op, ms);
                }
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if self::timing() && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::warn!(ms = started.elapsed().as_millis(), commands, "slow host list");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (i, started);
        }
        let _ = &firsts;
        FINISHED.store(this_submission, Ordering::Release);
        bury(this_submission);
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "slow host submission");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        next("submit: copying back");
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        // With the image: the pairs its gather found go into title memory
        // before the ranges are done with ([`hand_back`]) and the title is told.
        // (Waited for: nothing was left to a send thread, so this is a `Done`.)
        let mut image_done = match image_done {
            Some(Imaged::Done(done)) => Some(done),
            _ => None,
        };
        if let Some(done) = image_done.as_mut() {
            image::land(self, &mut [done]);
        }
        let back = crate::picked::with(declared, &picked.written);
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        if let Some(done) = image_done {
            image::done(done);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        batch.give_back();
        working(was_working);
        None
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
                #[cfg(feature = "diagnostics")]
                text.push_str(&crate::book::at_loss(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            if dred_faults() {
                return text;
            }
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    let named = [
                        (!p.pCommandListDebugNameW.is_null()).then(|| p.pCommandListDebugNameW.to_string().unwrap_or_default()),
                        (!p.pCommandListDebugNameA.is_null()).then(|| {
                            std::ffi::CStr::from_ptr(p.pCommandListDebugNameA.cast()).to_string_lossy().into_owned()
                        }),
                    ]
                    .into_iter()
                    .flatten()
                    .next()
                    .unwrap_or_default();
                    text.push_str(&format!(" of \"{named}\""));
                    // Not one of the caller's: by the name.
                    #[cfg(feature = "diagnostics")]
                    let by_name = list_number(&named).and_then(|n| {
                        let all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                        all.get(&n).map(|(notes, pipelines, _)| (notes.upgrade(), pipelines.upgrade()))
                    });
                    #[cfg(feature = "diagnostics")]
                    let indirects = run.map(|r| r.indirects.clone()).or_else(|| {
                        let n = list_number(&named)?;
                        LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner()).get(&n)?.2.upgrade()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    #[allow(clippy::type_complexity)]
                    let by_name: Option<(Option<()>, Option<std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>>)> = None;
                    #[cfg(feature = "diagnostics")]
                    let noted = run.map(|r| r.notes.clone()).or_else(|| by_name.as_ref().and_then(|b| b.0.clone()));
                    let bound = run.map(|r| r.pipelines.clone()).or_else(|| by_name.as_ref().and_then(|b| b.1.clone()));
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = noted.map_or_else(Vec::new, |notes| {
                        let notes = notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(indirects) = indirects {
                        text.push_str(&indirects_around(history, done as usize, &indirects));
                    }
                    // (Without markers a list that stopped midway says what
                    // it may have been at only by what it binds.)
                    if (done == 0 || markers.is_empty())
                        && let Some(bound) = bound
                    {
                        let pipelines = bound.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Ticks a second of the queue's timestamps; 0 if it has none
    /// (`crate::cardmeter`).
    pub(crate) fn timestamp_frequency(&self) -> u64 {
        // SAFETY: a plain query.
        unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(0)
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// A host render target view of `resource`, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        if let (Some(r), Some(d)) = (resource, desc) {
            // SAFETY: a live resource.
            let own = unsafe { r.GetDesc() }.Format.0 as u32;
            crate::resource::note_cast("render target", own, d.Format.0 as u32);
        }
        // SAFETY: a slot of our heap and a live resource, or none with a
        // description (a typed null view).
        unsafe {
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: self.rtv_start + (slot * self.rtv_size) as usize,
            };
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: self.dsv_start + (slot * self.dsv_size) as usize,
            };
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// 1-descriptor shader-visible CBV/SRV/UAV fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_view_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_view
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible heap + null SRV initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV::default(),
                        },
                    };
                    self.device.CreateShaderResourceView(
                        None,
                        Some(&desc),
                        heap.GetCPUDescriptorHandleForHeapStart(),
                    );
                    Some(heap)
                }
            })
            .as_ref()
    }

    /// 1-descriptor shader-visible Sampler fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_sampler_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_sampler
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible sampler heap initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SAMPLER_DESC {
                        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        MaxLOD: f32::MAX,
                        ..Default::default()
                    };
                    self.device
                        .CreateSampler(&desc, heap.GetCPUDescriptorHandleForHeapStart());
                    Some(heap)
                }
            })
            .as_ref()
    }
}

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() && !gpu_times() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (ticks as f64 * 1e3 / frequency.max(1) as f64, notes[i].0.chars().take(300).collect())
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    /// Every noted command's time on the card to the sums by pipeline, once
    /// the list's last submission ran (`VICTORY_GPU_TIMES`). Of a list sent
    /// twice since its reset only the last run counts, and a list closed
    /// and never sent counts nothing: its first and last stamps are zeroed
    /// once read.
    #[cfg(feature = "diagnostics")]
    fn times_taken(&self) {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let count = notes.len().min(STAMPS as usize - 1);
        let (Some((_, back)), Some(host), 1..) = (self.stamps(), host(), count) else {
            return;
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into; the
        // card writes it again only after the next close.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return;
            }
            let mapped = std::slice::from_raw_parts_mut(data.cast::<u64>(), count + 1);
            let stamps = mapped.to_vec();
            (mapped[0], mapped[count]) = (0, 0);
            back.Unmap(0, Some(&range));
            stamps
        };
        if stamps[0] == 0 || stamps[count] == 0 {
            return;
        }
        // SAFETY: a plain query.
        let frequency = unsafe { host.queue.GetTimestampFrequency() }.unwrap_or(1).max(1);
        for (i, (op, _)) in notes.iter().take(count).enumerate() {
            let ticks = stamps[i + 1].saturating_sub(stamps[i]);
            crate::copystat::command_took(op, ticks as f64 * 1e3 / frequency as f64);
        }
    }

    pub(crate) fn close(&self) {
        let _closing = crate::timeline::span("closing a host list");
        self.left_open[0].store(0, Ordering::Release);
        self.flush_indirect();
        if crate::vulkan_bridge::bypass_d3d12() {
            self.card_budget_out();
            if !coming_at_submit() {
                self.take_coming();
            }
            return;
        }
        // The run of draws open here ends with the title's last draw (and
        // the executions held back, just recorded), not with what we record
        // below to close the list.
        if program_stamps::on() {
            program_stamps::end_run(self);
        }
        self.leave_mesh();
        self.twins_to_depth(false);
        self.textures_back();
        let scratch = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some((scratch, _)) = scratch {
            if close_lean() >= 2 {
                self.deferred().indirect_readable = 0;
            } else {
                self.indirect_common(&scratch);
            }
        }
        self.batches_common();
        self.between_common();
        self.card_budget_out();
        if !coming_at_submit() {
            self.take_coming();
        }
        crate::cardmeter::end(&self.list, crate::cardmeter::Span::from_raw(self.pipeline_meter.swap(u32::MAX, Ordering::Relaxed)));
        crate::cardmeter::end_named(
            &self.list,
            crate::cardmeter::Span::from_raw(self.meter.swap(u32::MAX, Ordering::Relaxed)),
            &self.pipelines.lock().unwrap_or_else(|e| e.into_inner()),
        );
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
    }

    /// `work` finds, on a thread of ours, refreshes that belong at this
    /// place among the list's steps; they are there when the list is closed.
    pub(crate) fn refreshes_coming(&self, work: impl FnOnce() -> Vec<aside::Refresh> + Send + 'static) {
        self.take_coming();
        let at = self.deferred().copies.len();
        let coming = aside::begin(work);
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = Some((at, coming));
    }

    /// The refreshes that were still to come are put among the steps: at the
    /// list's close, or when it is submitted with `VICTORY_COMING_AT_SUBMIT=1`.
    fn take_coming(&self) {
        let Some((at, coming)) = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let found = coming.wait();
        let mut deferred = self.deferred();
        let at = at.min(deferred.copies.len());
        deferred
            .copies
            .splice(at..at, found.into_iter().map(|(shadow, from, to)| Step::Refresh(shadow, from as usize, (to - from) as usize)));
        // The steps behind `at` moved: the places noted for joining are
        // not theirs any more ([`refresh_spans`]).
        deferred.open.clear();
    }

    /// A new host list for one of the title's lists (`crate::list::detach`),
    /// open and empty as it was made or reset: left so, for the title's next
    /// call on its list, a reset, which then has nothing to undo
    /// ([`fresh_open`]); or closed now, as before.
    ///
    /// Each of the title's lists got a new host list at every submission,
    /// closed at once on the submitting thread (an empty list's close, some
    /// 5 us in the driver, 200 a frame) and reset again by the title's reset
    /// (allocator and list) after the reset that made it ready for reuse.
    pub(crate) fn leave_open(&self) {
        if !fresh_open() {
            self.close();
            return;
        }
        // (The marks first: a reset that sees the list left open sees them.)
        self.left_open[1].store(self.epoch() + 1, Ordering::Relaxed);
        self.left_open[0].store(self.title_calls() + 1, Ordering::Release);
        FRESH_OPEN[0].fetch_add(1, Ordering::Relaxed);
    }

    /// A host list taken from one of the title's lists to run
    /// (`crate::list::detach`): closed first if it was left open
    /// ([`HostList::leave_open`]), as it is when the title submits its list
    /// again without a reset.
    pub(crate) fn close_if_left_open(&self) {
        if self.left_open[0].load(Ordering::Acquire) != 0 {
            FRESH_OPEN[2].fetch_add(1, Ordering::Relaxed);
            self.close();
        }
    }

    /// Whether the marks [`HostList::leave_open`] put (`calls`, `epoch`, as
    /// stored: both one past the value they stand for, 0 for none) still
    /// stand for the list's title calls and epoch now.
    fn open_marks_match(&self, calls: u64, epoch: u64) -> bool {
        calls != 0 && calls == self.title_calls() + 1 && epoch == self.epoch() + 1
    }

    /// The title's reset of this list, counted as a title call
    /// ([`HostList::title_call`]) unless it finds nothing to undo: no
    /// indirect execution held back, and the list still as
    /// [`HostList::leave_open`] left it. Counting that reset would show the
    /// list as recorded into, and [`HostList::reset`] would then close and
    /// reset a list that is empty (`VICTORY_FRESH_OPEN=0` is the way back).
    pub(crate) fn title_reset_call(&self) {
        let calls = self.left_open[0].load(Ordering::Acquire);
        let epoch = self.left_open[1].load(Ordering::Relaxed);
        if !self.holding.load(Ordering::Relaxed) && self.open_marks_match(calls, epoch) {
            return;
        }
        self.title_call();
    }

    /// How many resets found their list left open and untouched, and kept
    /// it open (`FRESH_OPEN`), for tests that run alone in a process.
    #[cfg(test)]
    pub(crate) fn reused_open_lists() -> u64 {
        FRESH_OPEN[1].load(Ordering::Relaxed)
    }

    /// An indirect execution is about to be recorded into the list. It is
    /// not a title call (it may join the one held back), so the open marks
    /// of [`HostList::leave_open`] are dropped here: the list is no longer
    /// one the title's reset may leave alone.
    pub(crate) fn indirect_on_replacement(&self) {
        self.left_open[1].store(0, Ordering::Relaxed);
    }

    /// Whether the list is as [`HostList::leave_open`] left it: nothing was
    /// recorded into it since, as far as its title calls and its epoch say.
    /// It is no longer marked so; one left open that something was recorded
    /// into is closed here, for the reset that follows.
    fn still_left_open(&self) -> bool {
        let calls = self.left_open[0].swap(0, Ordering::AcqRel);
        let epoch = self.left_open[1].swap(0, Ordering::Relaxed);
        if calls == 0 {
            return false;
        }
        if self.open_marks_match(calls, epoch) {
            return true;
        }
        FRESH_OPEN[2].fetch_add(1, Ordering::Relaxed);
        // SAFETY: our list, open; what went into it goes with the reset.
        let _ = unsafe { self.list.Close() };
        false
    }

    /// Its prelude to [`PRELUDES`] (or gone, past [`PRELUDES_KEPT`]). Only
    /// after the list's last submission finished.
    pub(crate) fn give_prelude(&self) {
        if !prelude_pool() {
            return;
        }
        let Some(prelude) = self.prelude.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let mut kept = PRELUDES.lock().unwrap_or_else(|e| e.into_inner());
        if kept.len() < PRELUDES_KEPT {
            kept.push(prelude);
        } else {
            drop(kept);
            drop(prelude);
            PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// Returns this list's read-back buffers straight to the pool. Call only
    /// after every submission of the list has finished on the card (or if the
    /// list was never submitted).
    pub(crate) fn recycle_read_backs(&self) {
        let (backs, texture_backs) = {
            let mut deferred = self.deferred();
            (
                std::mem::take(&mut deferred.backs),
                std::mem::take(&mut deferred.texture_backs),
            )
        };
        for (buffer, _, _) in backs {
            buffer.recycle();
        }
        for back in texture_backs {
            back.recycle();
        }
    }

    /// Its submission has landed: the card read its scratch chunks for the
    /// last time, so the next lists may take them now ([`spare_what_fits`])
    /// rather than at its reset, after the bury lag (16 or 64 submissions,
    /// [`bury_lag`]). Only with shared chunks ([`scratch_pool`]);
    /// `VICTORY_SCRATCH_AT_LANDING=0`: at the reset, as before.
    pub(crate) fn release_scratch(&self) {
        if !scratch_pool() || !scratch_at_landing() {
            return;
        }
        for scratch in [&self.scratch, &self.shared_scratch] {
            let mut s = scratch.lock().unwrap_or_else(|e| e.into_inner());
            (s.current, s.used) = (0, 0);
            let chunks = std::mem::take(&mut s.chunks);
            if chunks.is_empty() {
                continue;
            }
            s.chunks = spare_what_fits(chunks, s.shared);
        }
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    /// Stable identity for this host command list across moves into submission queues.
    pub(crate) fn vk_id(&self) -> usize {
        self.list.as_raw() as usize
    }

    pub(crate) fn reset(&self) {
        crate::vulkan_bridge::on_list_reset(self.vk_id());
        // Before the epoch moves on below.
        let left_open = self.still_left_open();
        self.changed_something();
        self.holding.store(false, Ordering::Relaxed);
        self.has_placed.store(false, Ordering::Relaxed);
        self.mesh_bound.store(false, Ordering::Relaxed);
        *self.indirect_run.lock().unwrap_or_else(|e| e.into_inner()) = None;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let _resetting = crate::timeline::span("resetting a host list");
        self._alive.used();
        self.upscale.store(0, Ordering::Relaxed);
        self.hudless.store(0, Ordering::Relaxed);
        // A list closed and never submitted: the pass may still be writing
        // its descriptors.
        if let Some((_, coming)) = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take() {
            coming.wait();
        }
        self.recycle_read_backs();
        self.deferred().clear();
        self.batch_args.lock().unwrap_or_else(|e| e.into_inner()).1 = 0;
        self.states.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.alias_tracker.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.pending_discards.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.has_prelude_uploads.store(false, Ordering::Relaxed);
        self.has_twins.store(false, Ordering::Relaxed);
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
        if program_stamps::on() {
            program_stamps::list_reset(self);
        }
        #[cfg(feature = "diagnostics")]
        self.indirects.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        if gpu_times() && !timing() {
            self.times_taken();
        }
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        for scratch in [&self.scratch, &self.shared_scratch] {
            let (chunks, shared) = {
                let mut s = scratch.lock().unwrap_or_else(|e| e.into_inner());
                (s.current, s.used) = (0, 0);
                // Every submission of the list has run: nothing reads its
                // scratch memory any more, and the next list to ask takes it.
                let chunks = if scratch_pool() {
                    std::mem::take(&mut s.chunks)
                } else {
                    Vec::new()
                };
                (chunks, s.shared)
            };
            give_chunks_to(chunks, shared);
        }
        // Nor reads the scratch buffers of its batched clamps, which its
        // last recording left in the common state (`batches_common`): the
        // next list to batch takes them. A list kept its own for good, those
        // of its busiest recording: with some 1,500 lists alive that was
        // 12,719 buffers, 3.2 GB of the card by the system's count (256 KiB
        // each), in eight minutes of play on a 16 GB card (2026-11-27,
        // `VICTORY_INDIRECT_BATCH=1`), past its budget and 200 ms a frame on
        // the card from there. (Letting a list's own go after 128 recordings
        // without use still had the card 1.5 GB over its budget for a minute
        // where every list was busy in turn.)
        {
            let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
            args.1 = 0;
            let mut given = std::mem::take(&mut args.0);
            drop(args);
            let mut spares = BATCH_SPARES.lock().unwrap_or_else(|e| e.into_inner());
            let room = BATCH_SPARES_KEPT.saturating_sub(spares.len());
            let gone = given.split_off(room.min(given.len()));
            spares.append(&mut given);
            drop(spares);
            gone.into_iter().for_each(retire_resource);
        }
        // Nor runs its prelude: the next submission to need one takes it.
        self.give_prelude();
        // Open and empty since it was made or last reset: the allocator holds
        // nothing, the list nothing recorded (`HostList::leave_open`).
        if !crate::vulkan_bridge::bypass_d3d12() {
            if left_open {
                FRESH_OPEN[1].fetch_add(1, Ordering::Relaxed);
            } else {
                // (`VICTORY_ALLOCATOR_TRIM=1`: an old allocator is taken anew
                // here, where it holds nothing that runs; memory stack by
                // skornuta, skornuta/victory-memory-stack 57fb136, GPL-3.0.)
                let mut allocator = self.allocator.lock().unwrap_or_else(|e| e.into_inner());
                let (allocator, made) = &mut *allocator;
                let fresh = allocator_refresh(allocator, made, &ALLOCATOR_TRIMS[0]);
                // SAFETY: the list is not executing; a fresh allocator is new
                // and empty.
                if !fresh && let Err(e) = unsafe { allocator.Reset() } {
                    fail(format_args!("{}", reset_error("allocator", &e)));
                }
                // A reset refused for want of memory is asked again once the spares are
                // freed; only a second refusal ends the run.
                let (reset, freed) = make_or_free_and_retry(
                    // SAFETY: the list is not executing and its allocator is ready.
                    || unsafe { self.list.Reset(&*allocator, None) },
                    free_all_spares,
                );
                match reset {
                    Err(e) => fail(format_args!("{}", reset_error("list", &e))),
                    Ok(()) if freed != 0 => {
                        short::COUNTS[5].fetch_add(1, Ordering::Relaxed);
                    }
                    Ok(()) => {}
                }
            }
            // The list is open and empty. One left open was begun when it was reset
            // before (the commands of that reset are still in it); any other has
            // lost the timestamp it was begun with.
            if !left_open || self.meter.load(Ordering::Relaxed) == u32::MAX {
                self.meter
                    .store(crate::cardmeter::begin(&self.list, crate::cardmeter::Kind::Lists).raw(), Ordering::Relaxed);
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    /// Something changed in this list that bringing a draw's textures and
    /// buffers up to date depends on: a texture's state, a twin, what was
    /// refreshed.
    pub(crate) fn changed_something(&self) {
        self.epoch.store(next_epoch(), Ordering::Relaxed);
    }

    /// See [`HostList::changed_something`].
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// A title call that may record into the list (all but indirect
    /// executions and calls that only change what the next draw or dispatch
    /// binds, `crate::list`): the indirect execution held back, if one is,
    /// is recorded first ([`crate::indirect::merge`]).
    pub(crate) fn title_call(&self) {
        self.title_call_keeping_mesh();
        self.leave_mesh();
    }

    /// As [`HostList::title_call`], for a call that records no work of its
    /// own past a bound mesh pipeline (a mesh dispatch, state that goes
    /// straight onto the list): the mesh pipeline stays bound.
    pub(crate) fn title_call_keeping_mesh(&self) {
        self.title_calls.fetch_add(1, Ordering::Relaxed);
        self.flush_indirect();
    }

    /// A mesh pipeline was just bound on the list.
    pub(crate) fn mesh_bound(&self) {
        crate::mesh_rest::note_mesh_bind();
        if crate::mesh_rest::mode() != crate::mesh_rest::Mode::Off {
            self.mesh_bound.store(true, Ordering::Relaxed);
        }
    }

    /// If a mesh pipeline is bound, the rest pipeline in its place
    /// ([`crate::mesh_rest`]): before anything else is recorded. An indirect
    /// execution held back is recorded first, with the pipeline it was
    /// bound with, and the list's run is no longer one the next execution
    /// joins without binding again ([`crate::indirect::merge`]).
    pub(crate) fn leave_mesh(&self) {
        if !self.mesh_bound.swap(false, Ordering::Relaxed) {
            return;
        }
        self.flush_indirect();
        if let Some((run, _)) = self.indirect_run().as_mut() {
            run.settled = false;
        }
        if crate::mesh_rest::record(&self.list) {
            self.rests.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The times the rest pipeline took a mesh pipeline's place in the list.
    pub(crate) fn rests(&self) -> u64 {
        self.rests.load(Ordering::Relaxed)
    }

    /// The title calls recorded into the list so far.
    pub(crate) fn title_calls(&self) -> u64 {
        self.title_calls.load(Ordering::Relaxed)
    }

    /// Records the indirect execution held back, if one is: before
    /// anything else is recorded into the list.
    pub(crate) fn flush_indirect(&self) {
        if self.holding.load(Ordering::Relaxed) {
            self.record_held(&mut self.indirect_run());
        }
    }

    /// As [`HostList::flush_indirect`], with the list's run in hand.
    pub(crate) fn record_held(
        &self,
        run: &mut Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>,
    ) {
        if let Some((run, held)) = run.as_mut()
            && let Some(held) = held.take()
        {
            self.holding.store(false, Ordering::Relaxed);
            held.record(&self.list, run);
        }
    }

    /// The list's run of indirect executions ([`crate::indirect::merge`]).
    pub(crate) fn indirect_run(
        &self,
    ) -> std::sync::MutexGuard<'_, Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>> {
        self.indirect_run.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The list's run holds its execution back from here on.
    pub(crate) fn hold_indirect(&self) {
        self.holding.store(true, Ordering::Relaxed);
    }

    /// Whether any deferred steps or texture state transitions have been
    /// recorded into this list since creation or its last [`HostList::reset`].
    pub(crate) fn has_recorded_work(&self) -> bool {
        !self.deferred().copies.is_empty()
            || !self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            || crate::vulkan_bridge::has_recorded_cmds(self.vk_id())
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        let copy = crate::resource::host_copy(resource)?;
        // SAFETY: as in `crate::resource::host_resource`; the list's states
        // hold the copy from here on.
        let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
        let aliased = copy.aliased_rt.is_some().then(|| copy.clone());
        let wanted = legal_for(copy.flags(), wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let out = match states.entry(std::sync::Arc::as_ptr(&copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy));
                self.changed_something();
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                if before != wanted {
                    self.changed_something();
                }
                (before != wanted).then_some((texture, before))
            }
        };
        drop(states);
        // Track physical-page ownership for aliased transient RTs so an
        // intra-list aliasing barrier is emitted only when a write takes over
        // pages previously touched by a different aliased resource in this list.
        // The new owner's pages still hold the old owner's compression
        // metadata, so the barrier is followed by a discard once the caller
        // has recorded the move to the wanted state
        // ([`HostList::record_discards`]).
        if let Some(copy) = aliased
            && let Some(ref fp) = copy.aliased_rt
            && self
                .alias_tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record_touch(copy.serial, &copy, fp, wanted)
        {
            let barrier = crate::alias_rt::aliasing_barrier(texture);
            // SAFETY: open command list and live aliased reserved texture.
            unsafe { self.list.ResourceBarrier(&[barrier]) };
            self.pending_discards.lock().unwrap_or_else(|e| e.into_inner()).push((copy, wanted));
        }
        out
    }

    /// Records the discards [`HostList::transition`] queued, for the
    /// textures its caller has just moved to their wanted state: call it
    /// right after recording the barrier `transition` asked for.
    pub(crate) fn record_discards(&self) {
        let queued = std::mem::take(&mut *self.pending_discards.lock().unwrap_or_else(|e| e.into_inner()));
        for (copy, wanted) in queued {
            // SAFETY: an open list and a live texture, now in `wanted`.
            unsafe { crate::alias_rt::record_discard(&self.list, &copy.texture, copy.flags(), wanted) };
        }
    }

    /// Whether title texture `resource`'s host copy is in this list at
    /// `wanted` (a host state, made legal for the copy as in
    /// [`HostList::transition`]): false if it has no host copy or the list
    /// has not used it. For the check of draws that leave their targets as
    /// they are (`VICTORY_TARGETS_ONCE`, `crate::draw`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn holds_state(&self, resource: crate::object::This, wanted: u32) -> bool {
        let Some(copy) = crate::resource::made_copy(resource) else {
            return false;
        };
        let wanted = legal_for(copy.flags(), wanted);
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        states
            .get(&(std::sync::Arc::as_ptr(&copy) as usize))
            .is_some_and(|&(_, now, _)| now == wanted)
    }

    /// Moves host texture `copy` to `wanted` (a host state) in this list,
    /// as [`HostList::transition`] does a title resource's host copy, and
    /// records the barrier: for textures that are not a title resource's
    /// host copy (colour twins) and for the copies between the two.
    fn settle(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let wanted = legal_for(copy.flags(), wanted);
        self.changed_something();
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let before = match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy.clone()));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                (before != wanted).then_some(before)
            }
        };
        drop(states);
        if let Some(before) = before {
            let barrier = transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { crate::barstat::rb(&self.list, &[barrier]) };
        }
    }

    /// A use of title texture `resource` about to be recorded, if it is a
    /// depth texture with a colour twin (false if it is not): of the twin
    /// (`colour`: unordered access) or of the depth texture (depth target,
    /// clear, shader read, copy, resolve), writing it or only reading. The
    /// side used is first brought up to date: by a copy recorded here if
    /// this list wrote the other side since, by the list's prelude if the
    /// list uses the side as it finds it. The twin is left in the
    /// unordered access state; the caller moves the depth texture to the
    /// state its use needs, as for any texture. A twin still ahead when the
    /// list closes is copied then (`twins_to_depth`).
    /// shortcut: every depth target bound for a draw counts as written
    /// (also when the draw only tests), and every unordered access view a
    /// shader names as written; views a shader picks from the heap by a
    /// computed index are not seen here at all.
    pub(crate) fn twin_use(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        // Asked for every texture a draw reads: most have no twin. For non-UAV
        // depth draws, skip lazy twin allocation if no UAV has ever needed one.
        if !colour && !crate::resource::has_twin(resource) {
            return false;
        }
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        let side = usize::from(colour);
        self.has_twins.store(true, Ordering::Relaxed);
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let u = twins
            .entry(std::sync::Arc::as_ptr(&twin) as usize)
            .or_insert_with(|| TwinUse {
                depth: depth.clone(),
                twin: twin.clone(),
                needs: [false; 2],
                behind: [None; 2],
                writing: false,
                late: false,
            });
        let was = (u.needs, u.behind, u.writing);
        let copy = match u.behind[side] {
            Some(behind) => behind,
            None => {
                u.needs[side] = true;
                false
            }
        };
        u.behind[side] = Some(false);
        match (write, colour) {
            // Shaders write the twin when the draw or dispatch runs: what
            // the same one reads of the depth texture is prepared before
            // (`twins_written`).
            (true, true) => u.writing = true,
            (true, false) => u.behind[1] = Some(true),
            (false, _) => {}
        }
        if was != (u.needs, u.behind, u.writing) || copy || colour {
            self.changed_something();
        }
        // shortcut: the depth plane's twin is not drawn into the plane
        // here: the pass sets a pipeline and a target of ours, which a list
        // still recording the title's commands cannot take. This use sees
        // the plane as it was; the pass runs when the list closes
        // (`twins_to_depth`). Counted.
        if copy && !colour && twin.plane.is_some() {
            u.late = true;
            crate::resource::PLANES[2].fetch_add(1, Ordering::Relaxed);
        }
        drop(twins);
        if copy {
            self.twin_copy(&depth, &twin, colour);
        } else if colour {
            self.settle(&twin.colour, UNORDERED_ACCESS);
        }
        // The depth plane's twin is written through unordered access too.
        if colour && let Some(plane) = &twin.plane {
            self.settle(plane, UNORDERED_ACCESS);
        }
        true
    }

    /// Updates the depth plane and returns its twin to unordered access.
    fn pass_plane(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let Some(plane) = &twin.plane else { return };
        self.settle(depth, DEPTH_WRITE);
        self.settle(plane, PIXEL_SHADER_RESOURCE);
        record_plane_pass(&self.list, &depth.texture, &plane.texture, &twin.plane_views);
        self.settle(plane, UNORDERED_ACCESS);
    }

    /// Records the copy of a depth texture into its colour twin (`colour`)
    /// or of the twin into the depth texture, with the moves to the copy
    /// states. The twin is left in the unordered access state.
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        colour: bool,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let (from, to) = if colour {
            (depth, &twin.colour)
        } else {
            (&twin.colour, depth)
        };
        self.settle(from, COPY_SOURCE);
        self.settle(to, COPY_DEST);
        record_twin_copy(&self.list, &depth.texture, twin, colour);
        self.settle(&twin.colour, UNORDERED_ACCESS);
    }

    /// Publishes dirty twins to their depth textures for same-list or later reads.
    /// Closing a list also covers readers that index descriptors dynamically.
    fn twins_to_depth(&self, depth_planes_only: bool) {
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let written: Vec<_> = twins
            .values_mut()
            .filter(|u| (!depth_planes_only || u.twin.plane.is_some()) && (u.behind[0] == Some(true) || u.late))
            .map(|u| {
                // Not copied again if the list copied since the last write
                // and only the depth plane's pass is left.
                let copy = u.behind[0] == Some(true);
                u.behind[0] = Some(false);
                u.late = false;
                (u.depth.clone(), u.twin.clone(), copy)
            })
            .collect();
        drop(twins);
        for (depth, twin, copy) in &written {
            if *copy {
                self.twin_copy(depth, twin, false);
            }
            self.pass_plane(depth, twin);
            self.settle(depth, SHADER_RESOURCE);
        }
    }

    /// A draw or dispatch being prepared writes title texture `resource`
    /// through unordered access: if it is of a kind copied back
    /// ([`crate::texback`]), the list copies it when it closes.
    pub(crate) fn texture_written(&self, resource: crate::object::This) {
        if !crate::texback::wanted(resource) {
            return;
        }
        let mut deferred = self.deferred();
        // A target whose ticket went stale (the title reused or remapped the
        // memory it tiles into) must be re-registered, or the read-back
        // would be dropped as one of memory the texture no longer holds.
        let existing = deferred
            .back_wanted
            .iter_mut()
            .find(|target| target.owner() == resource as usize);
        match existing {
            Some(entry) if !entry.fresh() => {
                if let Some(target) = crate::texback::Target::new(resource) {
                    *entry = target;
                }
            }
            None => deferred.back_wanted.extend(crate::texback::Target::new(resource)),
            Some(_) => {}
        }
    }

    /// Before the list closes: the textures its shaders wrote that are copied
    /// back go into read-back buffers ([`crate::texback::record`]).
    fn textures_back(&self) {
        const COPY_SOURCE: u32 = 0x800;
        let wanted = std::mem::take(&mut self.deferred().back_wanted);
        for target in wanted {
            // After deduplication: a layout the CPU tiler cannot address would
            // be discarded where it lands, so its copy is not recorded.
            if !target.can_land() {
                continue;
            }
            self.settle(&target.copy, COPY_SOURCE);
            if let Some(back) = crate::texback::record(&self.list, target) {
                self.deferred().texture_backs.push(back);
            }
        }
    }

    /// Publish depth-plane changes before a later command in this list reads them.
    /// Returns true when the depth pass changed the list's bindings.
    pub(crate) fn twins_written(&self) -> bool {
        if !self.has_twins.load(Ordering::Relaxed) {
            return false;
        }
        let mut depth_planes = false;
        {
            let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
            for u in twins.values_mut().filter(|u| u.writing) {
                u.writing = false;
                u.behind[0] = Some(true);
                depth_planes |= u.twin.plane.is_some();
                self.changed_something();
            }
        }
        if depth_planes {
            self.flush_indirect();
            if let Some((run, _)) = self.indirect_run().as_mut() {
                run.settled = false;
            }
            self.twins_to_depth(true);
        }
        depth_planes
    }

    /// For tests: whether the list's read-back wants a *fresh* target for
    /// `resource` — one whose ticket has not gone stale. A stale target is
    /// one the title's memory reuse invalidated, which the list must
    /// re-register on the next write of `resource`.
    #[cfg(test)]
    pub(crate) fn back_wanted_fresh(&self, resource: crate::object::This) -> bool {
        self.deferred()
            .back_wanted
            .iter()
            .any(|t| t.owner() == resource as usize && t.fresh())
    }

    /// For tests: how many texture read-backs the list recorded at its close.
    #[cfg(test)]
    pub(crate) fn texture_back_count(&self) -> usize {
        self.deferred().texture_backs.len()
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with. For depth textures with a
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind. Title
    /// textures whose upload is decided at submission (`uploads`,
    /// `crate::texture::prelude_uploads`) are copied into their host copies
    /// here, right before the list runs (Belobug/VIctory-Belobug-AMD
    /// 5d6bd84).
    fn prelude(&self, uploads: &[(crate::texture::PreludeUpload, bool)], submission: u64) -> Option<ID3D12CommandList> {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let detiles = self.deferred().detiles.clone();
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        if twins.is_empty() && uploads.is_empty() && states.is_empty() && detiles.is_empty() {
            return None;
        }
        // The copies (depth texture, twin, whether into the twin); the
        // sides are then as this list leaves them.
        let mut syncs = Vec::new();
        for u in twins.values() {
            let real = u.twin.behind.load(Ordering::Relaxed);
            let mut behind = [real & 1 != 0, real & 2 != 0];
            for side in [0, 1] {
                if u.needs[side] && behind[side] {
                    syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                    behind = [false; 2];
                }
            }
            let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
            let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
            u.twin.behind.store(left, Ordering::Relaxed);
        }
        drop(twins);
        // A copy runs with its textures in the copy states: each moves
        // there from its real state, and from there to the state the list
        // starts with (back to its real state if the list does not use it).
        let mut to_copy = Vec::new();
        let mut barriers = Vec::new();
        let mut copying = std::collections::HashMap::new();
        for (depth, twin, colour) in &syncs {
            let (from, to) = if *colour {
                (depth, &twin.colour)
            } else {
                (&twin.colour, depth)
            };
            for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                let key = std::sync::Arc::as_ptr(texture) as usize;
                let real = texture.state.load(Ordering::Relaxed);
                copying.insert(key, state);
                if real != state {
                    to_copy.push(transition(
                        &texture.texture,
                        host_state(real),
                        host_state(state),
                    ));
                    if !states.contains_key(&key) {
                        barriers.push(transition(
                            &texture.texture,
                            host_state(state),
                            host_state(real),
                        ));
                    }
                }
            }
        }
        // The uploads decided at submission: each host copy to the copy
        // destination state, and from there to the state the list starts
        // with (back to its real state if the list does not use it).
        let mut aliasing = Vec::new();
        for (upload, first_upload) in uploads {
            let copy = &upload.copy;
            let key = std::sync::Arc::as_ptr(copy) as usize;
            // A texture cut from a block may lie where another did: what the
            // card holds of that one is done with before the first upload
            // into this one.
            if *first_upload && crate::pool::is_pooled(&copy.texture) {
                aliasing.push(D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                            pResourceBefore: std::mem::ManuallyDrop::new(None),
                            // SAFETY: a borrowed pointer the barrier never releases.
                            pResourceAfter: unsafe { std::mem::transmute_copy(&copy.texture) },
                        }),
                    },
                });
            }
            let real = copying.get(&key).copied().unwrap_or_else(|| copy.state.load(Ordering::Relaxed));
            if real != COPY_DEST {
                to_copy.push(transition(&copy.texture, host_state(real), host_state(COPY_DEST)));
                if !states.contains_key(&key) {
                    barriers.push(transition(&copy.texture, host_state(COPY_DEST), host_state(real)));
                }
            }
            copying.insert(key, COPY_DEST);
        }
        let aliased_prelude = {
            let tracker = self.alias_tracker.lock().unwrap_or_else(|e| e.into_inner());
            crate::alias_rt::resolve_prelude(&tracker)
        };
        for (copy, _) in &aliased_prelude {
            aliasing.push(crate::alias_rt::aliasing_barrier(&copy.texture));
        }
        barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
            let real = copy.state.swap(*last, Ordering::Relaxed);
            let real = if copying.is_empty() { real } else { copying.get(key).copied().unwrap_or(real) };
            (real != *first)
                .then(|| transition(&copy.texture, host_state(real), host_state(*first)))
        }));
        if barriers.is_empty() && syncs.is_empty() && uploads.is_empty() && detiles.is_empty() && aliasing.is_empty() {
            return None;
        }
        let mut held = self.prelude.lock().unwrap_or_else(|e| e.into_inner());
        if held.is_none() {
            // A list that cannot be made is waited for: the flights in the line land and
            // the spares are freed, which gives back the memory the system refused, and it
            // is asked again, six times in all (5, 10, 20, 40 and 80 ms between).
            let (made, waits) = short::asked_again(
                6,
                &mut || {
                    let kept = if prelude_pool() { PRELUDES.lock().unwrap_or_else(|e| e.into_inner()).pop() } else { None };
                    kept.or_else(|| host().and_then(|h| h.make_prelude()).map(|p| (p, now_ms())))
                },
                &mut |n| {
                    free_all_spares();
                    if relay() {
                        relay_wait(WHY_MOST, |line| line.line.is_empty() && !line.settling);
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5 << n));
                },
            );
            *held = made;
            if waits > 0 && held.is_some() {
                short::COUNTS[2].fetch_add(1, Ordering::Relaxed);
                if short::said(2) {
                    tracing::warn!(waits, "a state prelude had to wait for a host list: the PC's memory the card may use was full");
                }
            }
        }
        let Some(((allocator, list), made)) = held.as_mut() else {
            let mut text = String::from("no host list for a state prelude after waiting for one six times");
            out_of_memory_figures(&mut text);
            fail(format_args!("{text}"));
        };
        // (`VICTORY_ALLOCATOR_TRIM=1`: an old allocator is taken anew here,
        // before the prelude records again; memory stack by skornuta,
        // skornuta/victory-memory-stack 57fb136, GPL-3.0.)
        let fresh = allocator_refresh(allocator, made, &ALLOCATOR_TRIMS[1]);
        let (allocator, list) = (&*allocator, &*list);
        // SAFETY: the prelude is not executing (every submission is waited
        // for); the textures are live. A fresh allocator is new and empty.
        let recorded = unsafe {
            (if fresh { Ok(()) } else { allocator.Reset() }).and_then(|()| {
                list.Reset(allocator, None)?;
                if !aliasing.is_empty() {
                    crate::barstat::rb(list, &aliasing);
                }
                if !to_copy.is_empty() {
                    crate::barstat::rb(list, &to_copy);
                }
                for (depth, twin, colour) in &syncs {
                    record_twin_copy(list, &depth.texture, twin, *colour);
                }
                // Buffers only: detile before any prelude texture copy reads them.
                for (upload, _) in uploads {
                    upload.staging().record_detile(list, submission);
                }
                for (upload, _) in uploads {
                    upload.record(list);
                }
                if !barriers.is_empty() {
                    crate::barstat::rb(list, &barriers);
                }
                // Each aliased texture whose first write took over pages is in
                // that state now, if the barriers above brought it to the
                // state of its first use (a copy to a twin may have used it
                // first): it is discarded, so the card drops what the pages'
                // previous owner left in the compression metadata.
                // (One an upload just filled is left alone.)
                for (copy, first) in &aliased_prelude {
                    let key = std::sync::Arc::as_ptr(copy) as usize;
                    if !copying.contains_key(&key) && states.get(&key).is_some_and(|s| s.0 == *first) {
                        crate::alias_rt::record_discard(list, &copy.texture, copy.flags(), *first);
                    }
                }
                // Buffers only: the textures' states above are not touched.
                for staging in &detiles {
                    staging.record_detile(list, submission);
                }
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        list.cast().ok()
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        // A timing run stamps and keeps the texts without the markers, so
        // the sums by pipeline need no device-removed data.
        let dred = dred_on();
        if !dred && !timing() && !gpu_times() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            if dred {
                let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
                const UNICODE: u32 = 0;
                // SAFETY: an open list; the marker is copied when recorded.
                unsafe {
                    self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
                };
            }
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.texture_backs.is_empty())
            {
                return false;
            }
        }
        self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Notes an indirect execution, while device-removed data is kept
    /// ([`indirects`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn ran_indirect(&self, pipeline: usize, name: &str, kind: u32, count: u32, user: &[u32]) {
        if dred_on() || dred_light() {
            self.indirects.lock().unwrap_or_else(|e| e.into_inner()).note(pipeline, name, kind, count, user);
        }
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        {
            let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
            if !pipelines.contains(name) {
                pipelines.insert(name.to_owned());
            }
        }
        if crate::cardmeter::pipelines() {
            // The pipeline before it ends here on the card's clock.
            crate::cardmeter::end(&self.list, crate::cardmeter::Span::from_raw(self.pipeline_meter.swap(u32::MAX, Ordering::Relaxed)));
            self.pipeline_meter.store(crate::cardmeter::begin_named(&self.list, name).raw(), Ordering::Relaxed);
        }
    }

    /// The list binds a pipeline: it and its root signature are kept until
    /// the list is reset (the first time only; a kept object's address names no
    /// other), and its name noted with a card-meter span on every bind.
    pub(crate) fn bind_pipeline(&self, name: &str, pso: &ID3D12PipelineState, root: &ID3D12RootSignature) {
        {
            let mut deferred = self.deferred();
            if deferred.bound.insert(pso.as_raw() as usize) {
                deferred.kept.push(pso.clone().into());
                if deferred.bound.insert(root.as_raw() as usize) {
                    deferred.kept.push(root.clone().into());
                }
            }
        }
        // Kept or already kept, the bind itself opens the card-meter span, so
        // a pipeline bound again later in the list is timed under its own name.
        self.used_pipeline(name);
    }

    #[cfg(test)]
    pub(crate) fn kept_len(&self) -> usize {
        self.deferred().kept.len()
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        let copy_dst = dst as usize;
        deferred.placed_written.retain(|(a, b, _)| *b <= copy_dst || *a >= copy_dst.saturating_add(len));
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                return;
            }
        }
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.title_written();
        self.changed_something();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, None));
    }

    /// The host address of `len` bytes of scratch memory that hold the title
    /// memory at `src` as of the list's submission: one fill for every ask
    /// until the list next writes title memory.
    pub(crate) fn fill_scratch(&self, src: *const u8, len: u64) -> Option<u64> {
        let key = (src as usize, len as usize);
        let known = self.deferred().filled.get(&key).copied();
        if known.is_some() {
            return known;
        }
        if card_steps::stage() > 0
            && scratch_shared()
            && let Some(gpu) = self.fill_scratch_shared(key, src, len)
        {
            return Some(gpu);
        }
        let (gpu, to) = self.scratch(len)?;
        self.defer_fill(to, src, len as usize);
        self.deferred().filled.insert(key, gpu);
        Some(gpu)
    }

    fn fill_scratch_shared(&self, key: (usize, usize), src: *const u8, len: u64) -> Option<u64> {
        let (buffer, gpu, at, to) = self.scratch_alloc_from(&self.shared_scratch, len, true)?;
        let fill = card_steps::FillTo::Buffer(buffer.expect("need_buffer"), at);
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Fill(to as usize, src as usize, len as usize, Some(fill)));
        deferred.filled.insert(key, gpu);
        Some(gpu)
    }

    /// Scratch memory that holds the `len` bytes of title memory at `src` as
    /// of the list's submission, for the constant view in `slot` (a title
    /// heap's address, and the slot): the buffer and the GPU address.
    /// `VICTORY_CBV_ONCE=1`: the constant views of the same bytes share one
    /// copy until the list next writes title memory. Without it every view
    /// has a copy of its own, even when many views point at the same bytes.
    /// A shared copy
    /// is filled on the CPU, not by the card ([`card_steps`]), which makes
    /// a slot show its own copy.
    pub(crate) fn constants_held(&self, src: *const u8, len: u64, slot: (usize, u32)) -> Option<(ID3D12Resource, u64)> {
        let key = (src as usize, len as usize);
        if cbv_once() {
            let mut deferred = self.deferred();
            if let Some((buffer, gpu, to, shared)) = deferred.constants.get(&key).cloned() {
                // Its fill, one of the last steps: no longer the card's.
                let left = shared
                    || deferred.copies.iter_mut().rev().take(256).any(|step| match step {
                        Step::Fill(dst, _, _, fill_to) if *dst == to => {
                            *fill_to = None;
                            true
                        }
                        _ => false,
                    });
                if left {
                    if !shared && let Some(known) = deferred.constants.get_mut(&key) {
                        known.3 = true;
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::CbvShared, 1);
                    return Some((buffer, gpu));
                }
            }
        }
        let (buffer, gpu, to) = self.scratch_held(len)?;
        self.defer_constants(to, src, len as usize, slot);
        if cbv_once() {
            self.deferred().constants.insert(key, (buffer.clone(), gpu, to as usize, false));
        }
        Some((buffer, gpu))
    }

    /// As [`HostList::defer_fill`], for upload memory that only `slot` (a
    /// title heap's address, and the slot) shows.
    fn defer_constants(&self, dst: *mut u8, src: *const u8, len: usize, slot: (usize, u32)) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, Some(card_steps::FillTo::Slot(slot.0, slot.1))));
    }

    /// As [`HostList::defer_fill`], for the beginning of a buffer
    /// [`HostList::upload`] made.
    pub(crate) fn defer_fill_buffer(&self, buffer: &ID3D12Resource, dst: *mut u8, src: *const u8, len: usize) {
        let to = (card_steps::stage() > 1).then(|| card_steps::FillTo::Buffer(buffer.clone(), 0));
        self.deferred().copies.push(Step::Fill(dst as usize, src as usize, len, to));
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        // (With `VICTORY_REFRESH_SPANS=1` joined into the copy's refresh
        // since the last title write: [`Deferred::refresh`].)
        self.deferred().refresh(shadow, address, len, refresh_spans());
    }

    /// Brings every member of `set` up to date when the list is submitted
    /// ([`Step::RefreshSet`], `VICTORY_REFRESH_SET`). Not noted in
    /// `Deferred::refreshed`: the set is pushed once per list and count of
    /// copies, and a plain refresh of one of its ranges that someone else
    /// pushes only repeats what the set does, which a refresh tolerates.
    pub(crate) fn defer_refresh_set(&self, set: &std::sync::Arc<sets::CopySet>) {
        if set.members().is_empty() {
            return;
        }
        self.deferred().copies.push(Step::RefreshSet(set.clone()));
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    /// Declared once until the list next writes title memory (but with
    /// `VICTORY_DECLARE_ONCE=0`): the dispatches of a frame declared the
    /// same ranges thousands of times, each a step of its own.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        image_twins_ahead(shadow);
        // (Where the copy's refreshes stop being joined too:
        // [`Deferred::gpu_write`].)
        self.deferred().gpu_write(shadow, address, len, declare_once());
    }

    /// A batched clamp was recorded: what shaders are declared to write
    /// from here on is noted for [`HostList::batch_written`]
    /// (`VICTORY_INDIRECT_BATCH=3`).
    pub(crate) fn batch_opened(&self) {
        self.deferred().batch_writes = Some(crate::indirect::batch::WriteLog::default());
    }

    /// Shaders of the list write `len` bytes from title `address` on, in
    /// memory no step is deferred for (title memory itself).
    pub(crate) fn note_batch_write(&self, address: u64, len: u64) {
        if let Some(log) = &mut self.deferred().batch_writes {
            log.note(address, len);
        }
    }

    /// Whether shaders may have written any of `len` bytes from title
    /// `address` on since the last batched clamp (true if none was noted).
    pub(crate) fn batch_written(&self, address: u64, len: u64) -> bool {
        self.deferred().batch_writes.as_ref().is_none_or(|log| log.touches(address, len))
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: crate::texback::ReadBack, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
    }

    #[cfg(test)]
    pub(crate) fn defer_texture_back(&self, back: crate::texback::Back) {
        self.deferred().texture_backs.push(back);
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// A mapped upload buffer of at least `size` bytes, alive until the list
    /// is reset: from a pool by size class ([`UPLOAD_SPARE`]), so that it may
    /// hold what an earlier list wrote. Callers write or zero the bytes they
    /// use and copy by offset, never the whole buffer.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // With [`card_steps`] the card may be the one that fills it.
        let shared = card_steps::stage() > 1;
        if upload_pool_most() > 0 {
            let class = size.max(64 << 10).next_power_of_two();
            let chunk = match take_upload(shared, class) {
                Some(chunk) => chunk,
                None => {
                    let (buffer, data) = if shared { host.shared_buffer(class)? } else { host.upload_buffer(class)? };
                    name(&buffer, || format!("list upload, pooled {class:#x}"));
                    {
                        // SAFETY: a live buffer.
                        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                        Chunk { buffer, data: data as usize, gpu, wb: false }
                    }
                }
            };
            let out = (chunk.buffer.clone(), chunk.data as *mut u8);
            self.deferred().pooled.push((chunk, class, shared));
            return Some(out);
        }
        // (Every caller writes all `size` bytes: one taken again may be.)
        let (buffer, data) = if shared {
            recycled(recycle::Kind::Shared, size, |size| host.shared_buffer(size))?
        } else {
            recycled(recycle::Kind::Upload, size, |size| host.upload_buffer(size))?
        };
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of scratch memory (256-byte aligned; CPU write-back `L0`
    /// when `VICTORY_SCRATCH_WB=1`, otherwise write-combined upload memory)
    /// alive until the list is reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let (_, gpu, _, data) = self.scratch_alloc(len, false)?;
        Some((gpu, data))
    }

    /// [`HostList::scratch`] and the buffer it lies in, for a descriptor
    /// slot to hold: the slot outlives the list's use of it.
    pub(crate) fn scratch_held(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let (buffer, gpu, _, data) = self.scratch_alloc(len, true)?;
        Some((buffer.expect("need_buffer"), gpu, data))
    }

    /// [`HostList::scratch`]: the buffer, the offset in it and the CPU
    /// pointer.
    fn scratch_at(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let (buffer, _, at, data) = self.scratch_alloc(len, true)?;
        Some((buffer.expect("need_buffer"), at, data))
    }

    /// [`HostList::scratch`]: optional cloned buffer (only when `need_buffer`),
    /// GPU virtual address, byte offset in the buffer, and CPU pointer.
    fn scratch_alloc(&self, len: u64, need_buffer: bool) -> Option<(Option<ID3D12Resource>, u64, u64, *mut u8)> {
        self.scratch_alloc_from(&self.scratch, len, need_buffer)
    }

    fn scratch_alloc_from(
        &self,
        scratch: &Mutex<Scratch>,
        len: u64,
        need_buffer: bool,
    ) -> Option<(Option<ID3D12Resource>, u64, u64, *mut u8)> {
        let host = host()?;
        let mut s = scratch.lock().unwrap_or_else(|e| e.into_inner());
        let shared = s.shared;
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            drop(s);
            // One-shot streaming allocation (>4 MiB): stay write-combined for upload scratch to avoid L3 eviction.
            let (buffer, data) = if shared { host.shared_buffer(len)? } else { host.upload_buffer(len)? };
            name(&buffer, || format!("list {}scratch {len:#x}", if shared { "shared " } else { "" }));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let out_buf = need_buffer.then(|| buffer.clone());
            self.deferred().hold_upload(buffer, len);
            return Some((out_buf, gpu, 0, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let (chunk, size) = take_chunk_kind(host, size, !shared && scratch_wb(host), shared)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let chunk = &s.chunks[s.current].0;
        let at = s.used;
        let gpu = chunk.gpu + at;
        let ptr = (chunk.data + at as usize) as *mut u8;
        let out_buf = need_buffer.then(|| chunk.buffer.clone());
        s.used += len;
        Some((out_buf, gpu, at, ptr))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        [&self.scratch, &self.shared_scratch]
            .into_iter()
            .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()).chunks.iter().map(|c| c.1).sum::<u64>())
            .sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        // (`VICTORY_BUDGET_PACK=1`: a slot of a shared buffer; memory stack by skornuta,
        // skornuta/victory-memory-stack 57fb136, GPL-3.0.)
        // The card's copy first: whether the mapped words may be a slot of
        // a shared buffer depends on the list having it ([`budget_packs`]).
        // So a list whose mapped budget cannot be made has made its card
        // buffer all the same (once: it is kept); before, it made neither.
        let card = self.card_budget.get_or_init(|| self.make_card_budget()).as_ref();
        let pack = budget_packs(card.is_some(), card_budget());
        let budget = self.budget.get_or_init(|| Budget::new(pack)).as_ref()?;
        let (buffer, offset) = budget.place();
        let data = budget.data();
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all; the records refused, the
            // largest cost; with the card's copy, as
            // the list's end copied them here): taken, then zeroed.
            let notes = Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                let (refused, biggest) = (words.add(3).read_volatile(), words.add(4).read_volatile());
                BUDGET_NOTES[0].fetch_add(u64::from(refused), Ordering::Relaxed);
                BUDGET_NOTES[1].fetch_max(u64::from(biggest), Ordering::Relaxed);
                for k in 0..5 {
                    words.add(k).write_volatile(0);
                }
            });
            deferred.copies.push(Step::Host(notes, (0, 0)));
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(card);
            }
        }
        // SAFETY: a live buffer; a packed budget lies `offset` into its own.
        Some(unsafe { card.map_or_else(|| buffer.GetGPUVirtualAddress() + offset, |card| card.GetGPUVirtualAddress()) })
    }

    /// The budget's words in the card's own memory ([`card_budget`]), if
    /// the list can zero them itself (`WriteBufferImmediate`).
    fn make_card_budget(&self) -> Option<ID3D12Resource> {
        if !card_budget() {
            return None;
        }
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let buffer = uav_pool::take_uav(host()?, uav_pool::CARD_BUDGET_BYTES)?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    fn zero_card_budget(&self, card: &ID3D12Resource) {
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        let zeros = [0u64, 4, 8, 12, 16].map(|offset| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at + offset,
            Value: 0,
        });
        // SAFETY: an open list; the buffer is the list's own and in the
        // common state at the start of every recording.
        unsafe {
            crate::barstat::rb(&self.list, &[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            crate::barstat::rb(&self.list, &[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: its notes on mesh records go to the mapped words
    /// (read at the next submission), and it goes back to common.
    fn card_budget_out(&self) {
        if !self.deferred().budget_zeroed || close_lean() >= 1 {
            return;
        }
        let (Some(Some(card)), Some(Some(budget))) =
            (self.card_budget.get(), self.budget.get())
        else {
            return;
        };
        let (mapped, offset) = budget.place();
        // SAFETY: an open list; both buffers are the list's own. The
        // mapped one is promoted from common to the copy destination.
        unsafe {
            crate::barstat::rb(&self.list, &[transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            self.list.CopyBufferRegion(mapped, offset + 4, card, 4, 16);
            crate::barstat::rb(&self.list, &[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(crate::ahead::SIZE);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = uav_pool::uav_bucket_size(prev.saturating_mul(2).max(needed));
        let buffer = uav_pool::take_uav(host()?, alloc)?;
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, old_cap)) = old {
            // It ends the list common, as every scratch buffer does.
            self.indirect_common(&old_buf);
            self.deferred().retired_uavs.push((old_buf, old_cap));
        }
        Some(buffer)
    }

    /// Where the next batch of clamped records goes: a device-local buffer
    /// the list keeps from recording to recording, the batch's place in it
    /// and the state the buffer is in. Every batch of a recording has a place
    /// of its own: the executions before it may still read theirs.
    pub(crate) fn batch_place(&self) -> Option<(ID3D12Resource, u32, D3D12_RESOURCE_STATES)> {
        use crate::indirect::batch::{JOBS, SLOT};
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let (buffer, i) = ((args.1 / BATCHES) as usize, args.1 % BATCHES);
        if buffer == args.0.len() {
            // One a list that has run gave back ([`HostList::reset`]), else a
            // new one.
            let spare = BATCH_SPARES.lock().unwrap_or_else(|e| e.into_inner()).pop();
            let made = match spare {
                Some(spare) => spare,
                None => {
                    let size = uav_pool::BATCH_ARGS_BYTES;
                    let made = uav_pool::take_uav(host()?, size)?;
                    name(&made, || format!("indirect batches {size:#x}"));
                    made
                }
            };
            args.0.push(made);
        }
        args.1 += 1;
        // (Its first batch finds it as the recording before left it:
        // `batches_common`.)
        let state = if i == 0 { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT };
        Some((args.0[buffer].clone(), i * JOBS * SLOT, state))
    }

    /// Before the list closes: the buffers of `HostList::between` go back to
    /// the common state, so repeated submissions and pool reuse find them so.
    fn between_common(&self) {
        let between = std::mem::take(&mut self.deferred().between_uavs);
        if between.is_empty() {
            return;
        }
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = between
            .iter()
            .map(|(b, _)| transition(b, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON))
            .collect();
        // SAFETY: an open list and live buffers this recording left in
        // `COPY_SOURCE`.
        unsafe { self.list.ResourceBarrier(&barriers) };
        self.deferred().retired_uavs.extend(between);
    }

    /// Before the list closes: the scratch buffers of the batched clamps go
    /// back to the common state, where the next recording expects them.
    fn batches_common(&self) {
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let used = std::mem::take(&mut args.1).div_ceil(BATCHES) as usize;
        if close_lean() >= 2 {
            return;
        }
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = args.0[..used]
            .iter()
            .map(|b| transition(b, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON))
            .collect();
        if !barriers.is_empty() {
            // SAFETY: an open list and live buffers this recording left in
            // `INDIRECT_ARGUMENT`.
            unsafe { crate::barstat::rb(&self.list, &barriers) };
        }
    }

    /// Moves `scratch` back to the common state if a clamp left it readable
    /// as indirect arguments ([`HostList::indirect_readable`]): where the
    /// list's first clamp expects it. Done before the list closes and before
    /// a bigger scratch buffer replaces it: one barrier per list (where
    /// there was one per indirect execution), and the list ends as it
    /// begins however it is submitted.
    fn indirect_common(&self, scratch: &ID3D12Resource) {
        {
            let mut deferred = self.deferred();
            if deferred.indirect_readable != scratch.as_raw() as usize {
                return;
            }
            deferred.indirect_readable = 0;
        }
        let barrier = transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: an open list and a live buffer this recording left in
        // `INDIRECT_ARGUMENT`.
        unsafe { crate::barstat::rb(&self.list, &[barrier]) };
    }

    /// The state the list's indirect scratch buffer `scratch` is in at this
    /// point of the recording: indirect arguments if a clamp in this
    /// recording left it so ([`HostList::indirect_readable`]), otherwise
    /// common: the state a buffer is made in, and the one a recording
    /// leaves it in when it closes or replaces it ([`HostList::indirect_common`]).
    pub(crate) fn indirect_state(&self, scratch: &ID3D12Resource) -> D3D12_RESOURCE_STATES {
        if self.deferred().indirect_readable == scratch.as_raw() as usize {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        }
    }

    /// A clamp recorded in this list left `scratch` readable as indirect
    /// arguments. It stays so for every execution that reads it, until the
    /// next clamp moves it back to unordered access.
    pub(crate) fn indirect_readable(&self, scratch: &ID3D12Resource) {
        self.deferred().indirect_readable = scratch.as_raw() as usize;
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Whether `key` was asked about ([`HostList::first_use`]) since the
    /// reset.
    pub(crate) fn used(&self, key: usize) -> bool {
        self.deferred().textures.contains(&key)
    }

    /// Record the velocity-pass camera in this list's command order.
    pub(crate) fn record_framegen_camera(
        &self,
        record: impl FnOnce(&mut crate::streamline::fsr::camera::Recording),
    ) {
        record(&mut self.deferred().framegen_camera);
    }

    /// The list recorded upscaling `id` (`crate::streamline`).
    pub(crate) fn mark_upscale(&self, id: u64) {
        if crate::streamline::fsr::ml_active() {
            self.record_framegen_camera(|camera| camera.mark_upscale());
        }
        self.upscale.store(id, Ordering::Relaxed);
    }

    /// The upscaling the list recorded, taken (0 for none).
    pub(crate) fn take_upscale(&self) -> u64 {
        self.upscale.swap(0, Ordering::Relaxed)
    }

    /// The list recorded copy `id` of the colour without the interface
    /// (`crate::streamline`, frame generation).
    pub(crate) fn mark_hudless(&self, id: u64) {
        self.hudless.store(id, Ordering::Relaxed);
    }

    /// The copy the list recorded (0 for none).
    pub(crate) fn hudless(&self) -> u64 {
        self.hudless.load(Ordering::Relaxed)
    }

    /// As [`HostList::hudless`], taken.
    pub(crate) fn take_hudless(&self) -> u64 {
        self.hudless.swap(0, Ordering::Relaxed)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    #[allow(dead_code)]
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(RunStep::Closure(Box::new(work))));
        deferred.run_touches_heap_any = true;
        deferred.title_written();
        drop(deferred);
        self.changed_something();
    }

    /// Defers a typed `CopyMemoryToMemoryX(dst, src, len)` step so Vulkan bypass
    /// can execute GPU-only copies in command order and join across submits.
    pub(crate) fn defer_copy_memory(&self, dst: u64, src: u64, len: usize) {
        if len == 0
            || (dst as usize).checked_add(len).is_none()
            || (src as usize).checked_add(len).is_none()
        {
            return;
        }
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(RunStep::CopyMem { dst, src, len }));
        deferred.title_written();
        drop(deferred);
        self.changed_something();
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (0, 0)));
    }

    /// As [`HostList::defer_host`], marking this step as consuming refreshed `Staging`
    /// buffers so `submit_vulkan_bypass` flushes `batch.due` before running it.
    pub(crate) fn defer_host_after_textures(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        let idx = deferred.copies.len();
        deferred.copies.push(Step::Host(Box::new(work), (0, 0)));
        deferred.host_needs_textures.push(idx);
    }

    /// As [`HostList::defer_host`], for work that reads `len` bytes of title
    /// memory at `from`.
    pub(crate) fn defer_host_read(&self, from: usize, len: usize, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (from, from + len)));
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted, keeping it alive until the list is reset.
    pub(crate) fn defer_texture(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().copies.push(Step::Texture(staging));
    }

    /// The list's copies of a title texture read what the card detiles
    /// from its staging buffer (`crate::gpudetile`): the list's prelude
    /// records the detiling at submission.
    pub(crate) fn detile_first(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().detiles.push(staging);
    }

    /// [`HostList::defer_texture`] of a texture whose upload the list's
    /// prelude records if the check finds it due
    /// (`crate::texture::prelude_uploads`; [`HostList::prelude_uploads`]).
    pub(crate) fn defer_prelude_upload(&self, upload: crate::texture::PreludeUpload) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Texture(upload.staging()));
        deferred.prelude_uploads.push(upload);
        self.has_prelude_uploads.store(true, Ordering::Relaxed);
    }

    /// At submission, after the list's steps: the textures whose upload its
    /// prelude records, each with whether it is the first upload into its
    /// host copy. Their staging buffers are refreshed first (those the
    /// submission's steps left pending). Ported from
    /// Belobug/VIctory-Belobug-AMD 5d6bd84.
    fn prelude_uploads(&self, batch: &mut Batch) -> Vec<(crate::texture::PreludeUpload, bool)> {
        if !self.has_prelude_uploads.load(Ordering::Relaxed) {
            return Vec::new();
        }
        let waiting = self.deferred().prelude_uploads.clone();
        if waiting.is_empty() {
            return Vec::new();
        }
        if !batch.due.is_empty() {
            batch.refresh_textures();
        }
        waiting
            .into_iter()
            .filter_map(|upload| upload.finish_refresh().map(|first| (upload, first)))
            .collect()
    }

    /// A copy source owned exclusively by this list until reset after its
    /// last execution. A different list can prepare its movie plane concurrently.
    pub(crate) fn plane_upload(
        &self,
        size: u64,
        read: (usize, usize),
        fill: impl Fn(usize) + Send + 'static,
    ) -> Option<ID3D12Resource> {
        let (chunk, size) = take_chunk(host()?, size, false)?;
        // Hold frame generation off for the presents that show this movie
        // plane; generated frames interpolate the still letterbox edges.
        // Ordinary one-byte UI textures can match Bink's exact `R8_UNORM`
        // luma shape too, so only an open Bink movie may turn this upload into
        // a movie sign; the dedicated upload buffer stays as it was.
        crate::streamline::note_plane_upload();
        let source = chunk.buffer.clone();
        let destination = chunk.data;
        let mut deferred = self.deferred();
        deferred.plane_uploads.push((chunk, size));
        deferred.copies.push(Step::Plane(read, Box::new(move || fill(destination))));
        Some(source)
    }

    /// Pure-Vulkan bypass movie-plane upload: queues the submission-time fill without
    /// allocating an unused ~24 MiB/frame D3D12 upload heap chunk.
    pub(crate) fn plane_upload_vk(&self, read: (usize, usize), fill: impl Fn() + Send + 'static) {
        crate::streamline::note_plane_upload();
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Plane(read, Box::new(fill)));
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges). Copies and fills that
    /// `taken` names (by their place) are left out: they are done on the
    /// card ([`card_steps`]). `n`: the list's place in the submission.
    fn run_deferred(&self, batch: &mut Batch, air: &[(usize, usize)], n: usize, taken: impl Fn(usize) -> bool) {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        // Includes the steps' own work.
        let _walk = lean::walking(lean::Walk::RunDeferred);
        // How many steps of each kind the list has, counted once at the end.
        let mut kinds = [0u64; lean::KINDS];
        // The time and the bytes of the copies and fills, some 13,000 a
        // frame between 20,000 refreshes: summed here and added once.
        let (mut us, mut bytes) = (std::time::Duration::ZERO, 0u64);
        #[cfg(feature = "diagnostics")]
        let (mut copies, mut refreshes, mut refreshed) = (0u64, 0u64, 0u64);
        let deferred = self.deferred();
        for (i, step) in deferred.copies.iter().enumerate() {
            kinds[step.kind() as usize] += 1;
            if matches!(step, Step::Copy(..) | Step::Fill(..)) && taken(i) {
                continue;
            }
            let (started, copied) = match step {
                &Step::Copy(dst, src, len) => {
                    let started = std::time::Instant::now();
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    batch.fill();
                    // The pages the copy will write: what a refresh kept
                    // ahead of it keeps if they are not among them.
                    let over = lean::title_write_range().then(|| crate::watch::written_ranges(dst, len));
                    batch.title_written(lean::Cause::Copy, over.as_deref());
                    // Into a heap's records: the rounds asked for earlier
                    // did not see it (`crate::heap_marks`).
                    if crate::heap_marks::on() && crate::descriptor::in_shader_heap(dst, len) {
                        crate::heap_marks::prep_wrote();
                    }
                    crate::port::copied(dst, src, len);
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    crate::vk_vram_residency::heapfeed_layer_wrote(dst, len);
                    batch.kept_checked();
                    // What the card holds there may be another value although
                    // ours did not change.
                    if send::own() {
                        crate::shadow::send_copied(dst, len);
                    }
                    (started, len)
                }
                &Step::Fill(dst, src, len, _) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    crate::port::filled(src, len);
                    if let Some(f) = batch.forwards.iter().find(|f| f.fill == (n, i))
                        && let Some((_, from)) = batch.forwarded.iter().find(|k| k.0 == f.copy)
                    {
                        let started = std::time::Instant::now();
                        // SAFETY: the fill's upload memory, `len` bytes; its
                        // bytes lie inside the copy's.
                        unsafe { std::ptr::copy_nonoverlapping(from[f.at..f.at + len].as_ptr(), dst as *mut u8, len) };
                        place::STATS[4].fetch_add(1, Ordering::Relaxed);
                        (started, len)
                    } else if wide_fills() {
                        batch.fills.push((dst, src, len));
                        bytes += len as u64;
                        continue;
                    } else {
                        let started = std::time::Instant::now();
                        copy_mapped(dst as *mut u8, src as *const u8, len, false);
                        (started, len)
                    }
                }
                Step::Placed(p) => {
                    let started = std::time::Instant::now();
                    if crate::heap_marks::on() && crate::descriptor::in_shader_heap(p.dst, p.len) {
                        crate::heap_marks::prep_wrote();
                    }
                    // Into an imaged copy nothing is written to title memory here: the
                    // card makes the bytes and the gather brings them back.
                    let free = !p.to_image() && !touches(air, p.src, p.src + p.len) && !touches(air, p.dst, p.dst + p.len);
                    batch.fill();
                    if free {
                        let over = lean::title_write_range().then(|| crate::watch::written_ranges(p.dst, p.len));
                        batch.title_written(lean::Cause::Placed, over.as_deref());
                    }
                    let kept = batch.forwards.iter().any(|f| f.copy == (n, i));
                    match p.prepare(free, kept) {
                        Some((bytes, true)) => {
                            if kept {
                                batch.forwarded.push(((n, i), bytes.clone()));
                            }
                            batch.placed.push((p.shadow.clone(), p.dst, bytes));
                        }
                        Some((bytes, false)) if kept => batch.forwarded.push(((n, i), bytes)),
                        _ => {}
                    }
                    if free {
                        crate::vk_vram_residency::heapfeed_layer_wrote(p.dst, p.len);
                        batch.kept_checked();
                    }
                    (started, p.len)
                }
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        refreshes += 1;
                        refreshed += *len as u64;
                    }
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::RefreshSet(set) => {
                    batch.add_set(set);
                    continue;
                }
                &Step::Run(RunStep::CopyMem { dst, src, len }) => {
                    let (d, s) = (dst as usize, src as usize);
                    let started = std::time::Instant::now();
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    batch.fill();
                    let over = lean::title_write_range().then(|| crate::watch::written_ranges(d, len));
                    batch.title_written(lean::Cause::Copy, over.as_deref());
                    if crate::heap_marks::on() && crate::descriptor::in_shader_heap(d, len) {
                        crate::heap_marks::prep_wrote();
                    }
                    if len > 0
                        && crate::texture::committed(s as *const u8, len)
                        && crate::texture::committed(d as *const u8, len)
                    {
                        // SAFETY: both ranges are committed title memory.
                        unsafe { std::ptr::copy(s as *const u8, d as *mut u8, len) };
                        crate::watch::wrote(d, len);
                        crate::vk_vram_residency::heapfeed_layer_wrote(d, len);
                    }
                    batch.kept_checked();
                    if send::own() {
                        crate::shadow::send_copied(d, len);
                    }
                    (started, len)
                }
                Step::Run(RunStep::Closure(work)) | Step::Host(work, _) => {
                    batch.fill();
                    #[cfg(feature = "diagnostics")]
                    let started = std::time::Instant::now();
                    if matches!(step, Step::Run(_)) {
                        batch.title_written(lean::Cause::Run, None);
                        // (It may write anywhere, a heap's records too.)
                        if crate::heap_marks::on() {
                            crate::heap_marks::prep_wrote();
                        }
                    }
                    let _step = crate::timeline::span("a step of ours");
                    // (Counted for the lists' steps line: the part of them
                    // that is neither refreshes nor copies, which was one
                    // number with the walk over the steps.)
                    let ours = lean::counting().then(std::time::Instant::now);
                    work();
                    if let Some(ours) = ours {
                        lean::ours(ours.elapsed());
                    }
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if matches!(step, Step::Run(_)) {
                        if let Some(&(_, d, l)) =
                            deferred.run_dsts.iter().find(|&&(idx, _, _)| idx == i)
                        {
                            crate::vk_vram_residency::heapfeed_layer_wrote(d, l);
                        }
                        crate::watch::ask_once_end();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    batch.flush_one(shadow);
                    // With [`lean::declare_across`]: a range an earlier list
                    // of this submission declared to the copy is not
                    // declared again, unless title memory was written since.
                    let repeat = lean::declare_across() && !batch.declared.first(std::sync::Arc::as_ptr(shadow) as usize, *address, *len);
                    if lean::declare_across() {
                        lean::declared(repeat);
                    }
                    #[cfg(feature = "diagnostics")]
                    let snapshot = std::time::Instant::now();
                    if !repeat {
                        shadow.writing(*address, *len);
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::Texture(staging) => {
                    if batch.texture_due(staging) {
                        batch.due.push(staging.clone());
                        if !wide_textures() {
                            batch.refresh_textures();
                        }
                    }
                    continue;
                }
                Step::Plane((_, len), fill) => {
                    let started = std::time::Instant::now();
                    fill();
                    PREPARING[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                    PREPARING[3].fetch_add(*len as u64, Ordering::Relaxed);
                    continue;
                }
            };
            us += started.elapsed();
            bytes += copied as u64;
        }
        lean::census(&kinds);
        PREPARING[0].fetch_add(us.as_micros() as u64, Ordering::Relaxed);
        PREPARING[1].fetch_add(bytes, Ordering::Relaxed);
        crate::cores::log::note(crate::cores::log::COPIES, us.as_micros() as u64);
        SPLIT[7].fetch_add(us.as_nanos() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            add(C::Copies, copies);
            add(C::CopyBytes, bytes);
            add(C::Refreshes, refreshes);
            add(C::RefreshBytes, refreshed);
        }
    }
}

/// The numbers of [`HostList::epoch`].
fn next_epoch() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A table by a copy's address.
pub(crate) type ByCopy<T> = std::collections::HashMap<usize, T, std::hash::BuildHasherDefault<AddressHash>>;

/// A hash for addresses of ours: the bits that tell them apart, spread. The
/// tables it serves are asked 40,000 times a frame, and hold no one's keys
/// but our own.
#[derive(Default)]
pub(crate) struct AddressHash(u64);

impl std::hash::Hasher for AddressHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_usize(usize::from(b));
        }
    }
    fn write_usize(&mut self, n: usize) {
        let h = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
    fn write_u64(&mut self, n: u64) {
        self.write_usize(n as usize);
    }
    fn write_u32(&mut self, n: u32) {
        self.write_usize(n as usize);
    }
}

/// Since the last frame-rate line, nanoseconds of the submitting thread's
/// preparing: the write-watch asking for a submission; the title's bytes put
/// in under flights' writes; the lists' steps, the refreshes among them; the
/// snapshots; what goes to copies in the card's memory; the lists sent; and
/// of the steps: the refreshes, and the copies and fills (those with the
/// refreshes a copy of title memory flushes). Of the asking, which ranges it
/// is of. Of the refreshes, those before ranges are given to shaders, one
/// copy at a time: nanoseconds, and how many. Ahead of all that: the wait for
/// the submission lock, the steps done on the card planned ([`card_steps`]),
/// the flights waited for, the heaps' records and what is swept; and, at the
/// end, the wait for the heaps' records. In every build: some forty clock
/// reads a submission, for the frame line's split of the submitting thread
/// ([`submit_split_line`]).
static SPLIT: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];

/// [`SPLIT`]'s parts of a published submission done by the thread that sends
/// it ([`Host::send_published`]), apart from the submitting thread's: what
/// goes up to copies in the card's memory recorded (4), the wait for the
/// heaps' records with the slots after it (15), the lists sent (5).
static SEND_SPLIT: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];

/// Since the last frame-rate line: flushes of refreshes, their refreshes,
/// those known to copy nothing, and those done on several threads.
static FLUSHES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, nanoseconds of the submitting thread
/// around its submissions ([`Host::send_late`]): after one is sent, its
/// flight noted in the line, what settled meanwhile and the landed lists
/// reset and given back.
static AFTER_SEND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a submission sent ahead begins the round of the heaps' records
/// (`crate::descriptor::begin_sync_heaps`) as soon as it holds the
/// submission lock, before the steps done on the card are planned and
/// flights are looked at (`VICTORY_HEAP_SYNC_FIRST=1`; off by default: after
/// them, as before).
///
/// The submitting thread waited for those rounds at the end of its
/// preparing, 2.7-5.8 ms a frame in the release run 233354 ("ms waited for"
/// on the heaps' records line, 5% of its samples in profile-y-prof60), while
/// the planning ahead of the round's start took 2-4 ms a frame. What
/// changes: the round reads the heaps' pages earlier, by that planning's
/// time. A record the title writes for this submission after submitting it
/// (which the console's card could miss as well) is left to the next round;
/// a submission that waited for flights to land begins another round after
/// the wait, as the round began there saw what they landed.
fn heap_sync_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_HEAP_SYNC_FIRST"))
}

/// Since the last frame line, with [`heap_sync_first`]: submissions whose
/// round of the heaps' records was begun first, and those that began
/// another after a wait for flights.
static HEAP_SYNC_FIRST: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the last frame line, with `VICTORY_ASK_FIRST` (`crate::watch::first`):
/// submissions whose asking was begun beside their first steps; those that
/// made it again after flights were waited for or settled; and those that
/// asked for more where it was made before.
static ASKED_FIRST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub(crate) fn submission_timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMISSION_TIMING").is_some_and(|v| v == "1"))
}

/// Wall times in microseconds for the existing submission phases. Keep
/// only phases of at least 1 ms and report submissions of at least 10 ms.
struct SubmissionTiming {
    start: Instant,
    phase_start: Instant,
    phase: &'static str,
    lists: usize,
    parts: usize,
    phases: Vec<(&'static str, u64)>,
}

impl SubmissionTiming {
    fn new(start: Instant, lists: usize, parts: usize) -> Self {
        Self { start, phase_start: start, phase: "submit: the submission lock", lists, parts, phases: Vec::new() }
    }

    fn next(&mut self, phase: &'static str) {
        let now = Instant::now();
        let us = now.duration_since(self.phase_start).as_micros() as u64;
        if us >= 1_000 {
            self.phases.push((self.phase, us));
        }
        self.phase = phase;
        self.phase_start = now;
    }
}

impl Drop for SubmissionTiming {
    fn drop(&mut self) {
        let total_us = self.start.elapsed().as_micros() as u64;
        if total_us >= 10_000 {
            self.next("");
            tracing::info!(lists = self.lists, parts = self.parts, total_us, phases_us = ?self.phases, "slow host submission");
        }
    }
}

/// Counts into [`SPLIT`], or [`SEND_SPLIT`].
struct Split(std::cell::Cell<std::time::Instant>, &'static [std::sync::atomic::AtomicU64; 16]);

impl Split {
    fn begin() -> Split {
        Split(std::cell::Cell::new(std::time::Instant::now()), &SPLIT)
    }

    /// On the thread that sends published submissions.
    fn begin_sending() -> Split {
        Split(std::cell::Cell::new(std::time::Instant::now()), &SEND_SPLIT)
    }

    /// Nanoseconds since the last part.
    fn so_far(&self) -> u64 {
        self.0.get().elapsed().as_nanos() as u64
    }

    /// What came since the last part was part `i`.
    fn part(&self, i: usize) {
        let now = std::time::Instant::now();
        self.1[i].fetch_add((now - self.0.replace(now)).as_nanos() as u64, Ordering::Relaxed);
    }
}

/// The split of the submitting thread's work, per frame, for the frame-rate
/// line, in every build: what its submissions spent where (the parts add up
/// to the first number; refreshes and copies are inside the lists' steps),
/// and its time after each sending.
fn submit_split_line(frames: f64) {
    let ms: [f64; 16] = std::array::from_fn(|i| SPLIT[i].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
    let f: [f64; 4] = std::array::from_fn(|i| FLUSHES[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let after = AFTER_SEND.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
    let all: f64 = [0, 1, 2, 3, 4, 5, 11, 12, 13, 14, 15].iter().map(|&i| ms[i]).sum();
    if all + after <= 0.0 {
        return;
    }
    tracing::info!(
        "preparing per frame, the submitting thread: {all:.1} ms in its submissions: {:.1} asking the write watch ({:.1} of them \
         finding what to ask), {:.1} putting the title's bytes under flights' writes, {:.1} in the lists' steps (refreshes {:.1} \
         in {:.0} flushes of {:.0}, {:.0} of them known to copy nothing, {:.0} on several threads, {:.1} one at a time in {:.0} \
         before shader writes; copies and fills {:.1}, the refreshes before copies among them), {:.1} snapshots, {:.1} for copies \
         in the card's memory, {:.1} sending the lists (VICTORY_LIGHT_REFRESH is {}); ahead of these {:.1} waiting for the \
         submission lock, {:.1} planning steps done on the card, {:.1} waiting for flights, {:.1} the heaps' records and what is \
         swept; at the end {:.1} waiting for the heaps' records; after the sending {after:.1} (the flight noted, landed lists \
         reset and given back)",
        ms[0],
        ms[8],
        ms[1],
        ms[2],
        ms[6],
        f[0],
        f[1],
        f[2],
        f[3],
        ms[9],
        ms[10] * 1e6,
        ms[7],
        ms[3],
        ms[4],
        ms[5],
        if crate::watch::light() { "on" } else { "off" },
        ms[11],
        ms[12],
        ms[13],
        ms[14],
        ms[15],
    );
    lean::line(frames);
    crate::shadow::refresh_split_line(frames);
    lean::walks_line(frames);
    sets::line(frames);
    send_thread::line(frames);
    crate::watch::ask_line(frames);
    crate::watch::guard_line(frames);
    crate::shadow::wide_line(frames);
    let [begun, made_again, more] = [0, 1, 2].map(|i| ASKED_FIRST[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if begun > 0.0 {
        tracing::info!(
            "the submissions' asking begun beside their first steps, per frame (VICTORY_ASK_FIRST=1): {begun:.1}, {made_again:.1} \
             made again after flights were waited for, {more:.1} asked for more where it was made before"
        );
    }
    let sent: Vec<f64> = SEND_SPLIT.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames).collect();
    if sent.iter().any(|&ms| ms > 0.0) {
        tracing::info!(
            "the sending thread's part of the preparing per frame (VICTORY_SUBMIT_SPLIT): {:.1} ms recording what goes up to copies in \
             the card's memory, {:.1} ms until the heaps' records were made (and the slots after them), {:.1} ms putting the lists on \
             the queue",
            sent[4],
            sent[15],
            sent[5],
        );
    }
    let [first, again] = [0, 1].map(|i| HEAP_SYNC_FIRST[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if first + again > 0.0 {
        tracing::info!(
            "the heaps' records begun as a submission took the lock, per frame (VICTORY_HEAP_SYNC_FIRST=1): {first:.1}, and \
             {again:.1} begun again after a wait for flights"
        );
    }
    // The title's view and sampler writes into shader-visible heaps, on its
    // own recording threads: those past the host heap's publishing take no
    // lock, the rest wait in the heap's list to be replayed. The first is
    // added by each thread 1024 at a time, so it is approximate.
    let [straight, waited] =
        [0, 1].map(|i| crate::descriptor::MIRRORED[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if straight + waited > 0.0 {
        tracing::info!(
            "descriptor writes mirrored to shader-visible heaps, per frame, on the title's threads: about {straight:.0} straight to \
             the published host heap with no lock, {waited:.0} under the lock of the heap's waiting list"
        );
    }
}

/// More of the preparing, per frame, for the frame-rate line (diagnostics).
#[cfg(feature = "diagnostics")]
fn split_line(frames: f64) {
    let e: Vec<f64> = crate::watch::early_asks().iter().map(|&n| n as f64 / frames).collect();
    let a: Vec<f64> = crate::watch::asks().iter().map(|&n| n as f64 / frames).collect();
    let h: Vec<f64> = crate::draw::HEAP_SPLIT.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames).collect();
    let s: Vec<f64> = crate::shadow::send_stats().iter().map(|&n| n as f64 / frames).collect();
    if e[0] > 0.0 {
        tracing::info!(
            "asked early by a thread of its own per frame: {:.0} pieces of 2 MiB, {:.1} ms (VICTORY_ASK_EARLY)",
            e[0],
            e[1] / 1e3
        );
    }
    tracing::info!(
        "asking about title memory per frame, all threads: {:.0} kernel askings over {:.0} MB ({:.1} ms, {:.0} pages of 4 KiB found \
         written, {:.0} askings refused); {:.0} questions about holes; view ranges: {:.0} answered by their \
         bits, {:.0} by the guards whole, {:.0} block by block; {:.0} blocks made read-only, {:.0} opened by ourselves; {:.1} ms \
         waiting for the guards, {:.1} ms changing protections; pages taken for the card: {:.1} MB compared, {:.1} MB of them \
         as they were, {:.1} MB to go up in {:.0} runs (VICTORY_SEND_CHANGED)",
        a[0],
        a[1] / 1024.0,
        a[11] / 1e6,
        a[12],
        a[10],
        a[9],
        a[2],
        a[3],
        a[4],
        a[5],
        a[6],
        a[7] / 1e6,
        a[8] / 1e6,
        s[0] / 1048576.0,
        s[1] / 1048576.0,
        s[2] / 1048576.0,
        s[3],
    );
    tracing::info!(
        "the pass over the heap's views per frame: {:.1} ms looking at slots, {:.1} their copies' spans and refreshes, {:.1} textures; the \
         first two beside the recording (VICTORY_HEAP_PASS_ASIDE), {:.1} ms waited for at the lists' close (or submission)",
        h[0],
        h[1],
        h[2],
        aside::WAITED.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames,
    );
}

/// Whether the heap pass beside a list's recording is waited for at its
/// submission instead of its close (`VICTORY_COMING_AT_SUBMIT=1`; off by
/// default).
fn coming_at_submit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMING_AT_SUBMIT").is_some_and(|v| v == "1"))
}

/// Whether a submission's refreshes of host copies run on several threads,
/// a copy to a thread (`VICTORY_WIDE_REFRESH=0` disables it; `=1` forces it).
///
/// A submission brings some sixty copies up to date, one after the other
/// on the submitting thread: for each, the pages the title wrote are asked
/// for and read through the kernel into the copy. That is the frame line's
/// "copies", 45-50 ms a frame, and the copies have nothing to do with one
/// another: each refresh writes its own copy and its own notes, and reads
/// title memory. With the switch the copies of a flush (four or more) are
/// spread over the threads kept for the snapshots (`crate::shadow::wide`).
/// The write-watch journal and the guards are behind their own locks, as
/// they are for the title's threads.
fn wide_refresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wide_refresh_enabled(
            std::env::var("VICTORY_WIDE_REFRESH").ok().as_deref(),
            std::thread::available_parallelism().ok().map(|n| n.get()),
        )
    })
}

fn wide_refresh_enabled(setting: Option<&str>, logical_cpus: Option<usize>) -> bool {
    match setting {
        Some("1") => true,
        Some("0") => false,
        _ => logical_cpus.is_some_and(|n| n >= 4),
    }
}

#[cfg(test)]
mod wide_refresh_tests {
    use super::wide_refresh_enabled;

    #[test]
    fn parallel_refresh_is_default_on_multicore_and_can_be_overridden() {
        assert!(wide_refresh_enabled(None, Some(4)));
        assert!(wide_refresh_enabled(None, Some(16)));
        assert!(!wide_refresh_enabled(None, Some(2)));
        assert!(!wide_refresh_enabled(None, None));
        assert!(wide_refresh_enabled(Some("1"), Some(1)));
        assert!(!wide_refresh_enabled(Some("0"), Some(16)));
        assert!(wide_refresh_enabled(Some("auto"), Some(4)));
    }
}

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
struct Batch {
    refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    index: ByCopy<usize>,
    /// Staging buffers (by address) refreshed since the last title write,
    /// or due to be.
    textures: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Those due ([`Batch::refresh_textures`]).
    due: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// What copies at their place in the submission's lists put into title
    /// memory ([`place`]): the host copy, the title address, the bytes.
    placed: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, Vec<u8>)>,
    /// Fills not done yet (destination, source, bytes): [`wide_fills`].
    fills: Vec<(usize, usize, usize)>,
    /// Fills that take a copy's bytes ([`place::forwards`]), and the bytes
    /// of those copies, by their place.
    forwards: Vec<place::Forward>,
    /// The bytes of the copies those fills take, by the copy's place
    /// (upstream's `kept`, renamed beside the range check's own).
    forwarded: Vec<((usize, usize), Vec<u8>)>,
    /// Copies (by address) brought up to date ahead of the steps, and the
    /// range (from, to) ([`Batch::refresh_ahead`]).
    ahead: ByCopy<(usize, usize)>,
    /// `ahead` holds everything the submission refreshes
    /// ([`Batch::refresh_front`]).
    front: bool,
    /// Per copy the submission refreshes, the span of all its refreshes, in
    /// the order the copies first come ([`Batch::copy_spans`]); where each
    /// copy (by address) is in it.
    spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    spans_at: ByCopy<usize>,
    /// Room for the submission's one asking's ranges, and for
    /// [`Batch::refresh_front`]'s walk over the steps.
    ranges: Vec<(usize, usize)>,
    touches: Vec<Touch>,
    /// Ranges shaders write, declared to their copies since the submission
    /// last wrote title memory ([`lean::declare_across`]).
    declared: lean::Declared,
    /// What the submission has done of each copy set, and what happened to
    /// its copies since (`VICTORY_REFRESH_SET`, host/sets.rs).
    sets: sets::Seen,
    /// With `VICTORY_TITLE_WRITE_RANGE_CHECK=1`: the refreshes a title write
    /// left standing in `ahead` (copy, from, to), and whether each had
    /// nothing new before the write ([`Batch::kept_checked`]).
    kept: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, bool)>,
    /// The check above found a refresh that a title write should have
    /// dropped: for the rest of the submission every title write clears
    /// everything, as before.
    range_off: bool,
}

thread_local! {
    /// The last submission's [`Batch`] on this thread, emptied, with the
    /// room its tables and lists grew to: some 28 submissions a frame
    /// each made them anew, grown from nothing (hash tables rehashed as
    /// they grew, about 2% of the submitting thread in profile-y-prof60).
    static SPARE_BATCH: std::cell::Cell<Option<Batch>> = const { std::cell::Cell::new(None) };
}

/// Whether the refreshes that go straight to the kept threads are handed out
/// longest first (`VICTORY_REFRESH_BIG_FIRST=0`: in address order, as before).
fn big_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_BIG_FIRST").is_none_or(|v| v != "0"))
}

/// Sorts `spans` (copy, from, to) by length, the longest first; spans of the
/// same length keep their order. The join then does not wait for one long
/// span that was taken last.
fn longest_first<T>(spans: &mut [(T, usize, usize)]) {
    spans.sort_by_key(|&(_, from, to)| std::cmp::Reverse(to.saturating_sub(from)));
}

/// Whether the copies that a submission's shaders write are brought up to
/// date together, on several threads, ahead of its steps
/// (`VICTORY_REFRESH_AHEAD=0`: each before the step that gives it to them).
///
/// 580 copies a frame, one after the other on the submitting thread, 3.4 to
/// 6.5 ms (session play-1125-0203).
fn ahead_of_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_AHEAD").is_none_or(|v| v != "0") && wide_refresh() && crate::watch::light())
}

/// Whether everything a submission refreshes is brought up to date in one go,
/// on several threads, ahead of its steps (`VICTORY_REFRESH_FRONT=1`, and with
/// `VICTORY_JOIN_PARTS`, which needs it; else in groups where the steps ask
/// for it). Measured on its own at nothing (run submit-1: refreshes 17.1 ms a
/// frame without, 18.3 with).
///
/// A submission's refreshes were done in up to five groups one after the other
/// (the copies its shaders write, those between its steps, what is left),
/// each ending with the threads waiting for the last copy; and the submitting
/// thread went over all the steps once for each question it has (what to ask
/// about, what flights may write too, what shaders write). A refresh may come
/// earlier than its step: the title's bytes are the same until a step writes
/// title memory, and behind such a step everything is asked for again, as it
/// was.
fn refresh_front() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    ahead_of_writes() && (joins_asked().0 > 1 || *ON.get_or_init(|| crate::switch::on("VICTORY_REFRESH_FRONT")))
}

/// Per copy what is refreshed in front of a submission's steps, as
/// [`written_spans`]'s but of all copies, up to the copy's first write by
/// shaders in each part of the submission (`Touch::Part`: another begins).
/// What a part refreshes of a copy it has given to its shaders stays where it
/// stands: around what they write. What a later part refreshes is the
/// title's bytes of before either.
fn front_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    front_spans_into(steps, &mut at, &mut spans, &mut given);
    spans
}

fn front_spans_into(
    steps: impl Iterator<Item = Touch>,
    at: &mut ByCopy<usize>,
    spans: &mut Vec<(usize, usize, usize)>,
    given: &mut Vec<u32>,
) {
    at.clear();
    spans.clear();
    given.clear();
    let (mut part, mut last) = (1, usize::MAX);
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                // (Most come several times on end.)
                let i = if spans.get(last).is_some_and(|s| s.0 == copy) {
                    last
                } else {
                    *at.entry(copy).or_insert_with(|| {
                        spans.push((copy, usize::MAX, 0));
                        given.push(0);
                        spans.len() - 1
                    })
                };
                last = i;
                if given[i] != part {
                    let span = &mut spans[i];
                    (span.1, span.2) = (span.1.min(from), span.2.max(to));
                }
            }
            Touch::Write(copy) => {
                let i = *at.entry(copy).or_insert_with(|| {
                    spans.push((copy, usize::MAX, 0));
                    given.push(0);
                    spans.len() - 1
                });
                given[i] = part;
            }
            Touch::Part => part += 1,
            #[cfg(test)]
            Touch::Title => {}
            Touch::Nothing => {}
        }
    }
    spans.retain(|s| s.1 < s.2);
}

/// What a step is to the copies' refreshes, for [`written_spans`].
enum Touch {
    /// A refresh of a copy (by address), from, to.
    Refresh(usize, usize, usize),
    /// The copy is given to shaders.
    Write(usize),
    /// Title memory is written. Only the tests give it: the walks that
    /// record touches (`refresh_ahead`) stop at such a step themselves.
    #[cfg(test)]
    Title,
    Nothing,
    /// Another part of the submission begins.
    Part,
}

/// Of `steps`, up to the first that writes title memory: the copies given to
/// shaders, each with the range its refreshes before that cover.
fn written_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    // (From, to, given to shaders.)
    let mut spans: ByCopy<(usize, usize, bool)> = ByCopy::default();
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                let span = spans.entry(copy).or_insert((from, to, false));
                if !span.2 {
                    (span.0, span.1) = (span.0.min(from), span.1.max(to));
                }
            }
            // (Not refreshed before: nothing of it is due.)
            Touch::Write(copy) => {
                if let Some(span) = spans.get_mut(&copy) {
                    span.2 = true;
                }
            }
            #[cfg(test)]
            Touch::Title => break,
            Touch::Nothing | Touch::Part => {}
        }
    }
    spans.into_iter().filter(|(_, s)| s.2).map(|(copy, (from, to, _))| (copy, from, to)).collect()
}

#[cfg(test)]
mod keep_tests {
    use super::{ByCopy, keep_outside};

    /// Three entries (by number): 100..200, 300..400 and 500..600.
    fn entries() -> ByCopy<(usize, usize)> {
        [(1, (100, 200)), (2, (300, 400)), (3, (500, 600))].into_iter().collect()
    }

    #[test]
    fn entries_clear_of_the_ranges_are_kept_and_the_rest_dropped() {
        let mut ahead = entries();
        // Inside the second, across the end of the third's start.
        let dropped = keep_outside(&mut ahead, &[(350, 360), (450, 520)]);
        assert_eq!(dropped, 2);
        assert_eq!(ahead.keys().copied().collect::<Vec<_>>(), [1]);
    }

    #[test]
    fn an_entry_that_only_touches_a_ranges_end_is_kept() {
        let mut ahead = entries();
        // Ends where the first begins; begins where the first ends.
        assert_eq!(keep_outside(&mut ahead, &[(50, 100), (200, 250)]), 0);
        assert_eq!(ahead.len(), 3);
    }

    #[test]
    fn a_range_over_everything_drops_everything() {
        let mut ahead = entries();
        assert_eq!(keep_outside(&mut ahead, &[(0, 1000)]), 3);
        assert!(ahead.is_empty());
    }

    #[test]
    fn no_ranges_drop_nothing() {
        let mut ahead = entries();
        assert_eq!(keep_outside(&mut ahead, &[]), 0);
        assert_eq!(ahead.len(), 3);
    }
}

#[cfg(test)]
mod written_spans_tests {
    use super::{Touch, front_spans, split, written_spans};

    #[test]
    fn everything_is_refreshed_in_front_but_what_a_part_gave_its_shaders() {
        use Touch::{Nothing, Part, Refresh, Title, Write};
        let found = front_spans(
            [
                Refresh(1, 10, 20),
                Refresh(1, 12, 25),
                Refresh(2, 0, 5),
                Nothing,
                Write(1),
                // (Around what the part's own shaders write.)
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Title,
                Refresh(4, 7, 9),
                Part,
                // The next part's bytes under the first one's writes.
                Refresh(1, 30, 40),
                Write(4),
                Refresh(4, 0, 9),
            ]
            .into_iter(),
        );
        assert_eq!(found, [(1, 10, 40), (2, 0, 5), (4, 7, 9)]);
    }

    #[test]
    fn a_submission_is_cut_between_its_lists() {
        // Lists c and e are in neither half's order: they go with the first.
        let Ok([first, second]) = split(vec!['a', 'b', 'c', 'd', 'e'], vec![1, 3, 0], 1) else {
            panic!("no list is named twice");
        };
        let run = |(lists, order): &(Vec<char>, Vec<usize>)| order.iter().map(|&i| lists[i]).collect::<String>();
        assert_eq!((run(&first), run(&second)), ("b".into(), "da".into()));
        assert_eq!(first.0.len() + second.0.len(), 5);
        assert!(split(vec!['a', 'b'], vec![0, 1, 0], 2).is_err());
        assert!(split(vec!['a', 'b'], vec![0, 1], 0).is_err());
    }

    #[test]
    fn what_is_written_is_refreshed_ahead_up_to_its_write_and_to_title_writes() {
        use Touch::{Nothing, Refresh, Title, Write};
        let mut found = written_spans(
            [
                Refresh(1, 10, 20),
                Refresh(2, 0, 5),
                Nothing,
                Refresh(1, 30, 40),
                Write(1),
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Refresh(4, 7, 9),
                Write(4),
                Title,
                Write(2),
            ]
            .into_iter(),
        );
        found.sort_unstable();
        assert_eq!(found, [(1, 10, 40), (4, 7, 9)]);
    }
}

#[cfg(test)]
mod refresh_spans_tests {
    use super::{Deferred, Step, Touch, front_spans, written_spans};
    use crate::shadow::Shadow;
    use std::sync::Arc;

    /// What a list records, as the tests write it.
    #[derive(Clone, Copy)]
    enum Rec {
        /// A refresh of copy number `.0`, at, bytes.
        Refresh(usize, usize, usize),
        /// Shaders write copy number `.0`, at, bytes.
        Write(usize, usize, usize),
        /// A title buffer copy, as `HostList::defer_copy` records one.
        Title,
    }

    /// Three copies with no host buffer behind them, of title memory that
    /// does not overlap.
    fn copies() -> Vec<Arc<Shadow>> {
        (0..3).map(|i| Shadow::unbacked(0x10_0000 * (i + 1), std::ptr::null_mut(), 0x1_0000, false)).collect()
    }

    /// The steps a list records for `recs`, its refreshes joined if `spans`.
    fn record(copies: &[Arc<Shadow>], recs: &[Rec], spans: bool) -> Deferred {
        let mut deferred = Deferred::default();
        for &rec in recs {
            match rec {
                Rec::Refresh(c, at, len) => deferred.refresh(&copies[c], at, len, spans),
                Rec::Write(c, at, len) => deferred.gpu_write(&copies[c], at, len, true),
                Rec::Title => {
                    deferred.copies.push(Step::Copy(0, 0, 0));
                    deferred.title_written();
                }
            }
        }
        deferred
    }

    /// The refreshes among the steps, as (copy number, from, to).
    fn refreshes(copies: &[Arc<Shadow>], deferred: &Deferred) -> Vec<(usize, usize, usize)> {
        deferred
            .copies
            .iter()
            .filter_map(|step| match step {
                Step::Refresh(shadow, at, len) => {
                    Some((copies.iter().position(|c| Arc::ptr_eq(c, shadow))?, *at, *at + *len))
                }
                _ => None,
            })
            .collect()
    }

    /// The steps as the walks over a submission see them.
    fn touches(deferred: &Deferred) -> Vec<Touch> {
        deferred
            .copies
            .iter()
            .map(|step| match step {
                Step::Refresh(shadow, at, len) => Touch::Refresh(Arc::as_ptr(shadow) as usize, *at, *at + *len),
                Step::GpuWrite(shadow, ..) => Touch::Write(Arc::as_ptr(shadow) as usize),
                Step::Copy(..) | Step::Run(_) | Step::Placed(_) => Touch::Title,
                _ => Touch::Nothing,
            })
            .collect()
    }

    #[test]
    fn refreshes_of_one_copy_are_one_step_of_their_span() {
        let copies = copies();
        let recs = [Rec::Refresh(0, 0x100, 0x10), Rec::Refresh(0, 0x40, 0x20), Rec::Refresh(0, 0x300, 0x8)];
        let joined = record(&copies, &recs, true);
        assert_eq!(refreshes(&copies, &joined), [(0, 0x40, 0x308)]);
        assert_eq!(joined.copies.len(), 1);
        // Without the switch: a step for each range, as before.
        let plain = record(&copies, &recs, false);
        assert_eq!(refreshes(&copies, &plain), [(0, 0x100, 0x110), (0, 0x40, 0x60), (0, 0x300, 0x308)]);
    }

    #[test]
    fn a_title_write_ends_the_join() {
        let copies = copies();
        let recs = [Rec::Refresh(0, 0x100, 0x10), Rec::Title, Rec::Refresh(0, 0x200, 0x10), Rec::Refresh(0, 0x180, 0x10)];
        let joined = record(&copies, &recs, true);
        assert_eq!(refreshes(&copies, &joined), [(0, 0x100, 0x110), (0, 0x180, 0x210)]);
    }

    #[test]
    fn shaders_writing_the_copy_end_its_join_and_only_its() {
        let copies = copies();
        let recs = [
            Rec::Refresh(0, 0x100, 0x10),
            Rec::Refresh(1, 0x100, 0x10),
            Rec::Write(0, 0x0, 0x40),
            Rec::Refresh(0, 0x200, 0x10),
            Rec::Refresh(1, 0x200, 0x10),
        ];
        let joined = record(&copies, &recs, true);
        // Copy 0 refreshed again behind its write is a step of its own; copy
        // 1, which the shaders do not write, stays one step.
        assert_eq!(refreshes(&copies, &joined), [(0, 0x100, 0x110), (1, 0x100, 0x210), (0, 0x200, 0x210)]);
        // A write declared again pushes no step and ends nothing.
        let again = record(&copies, &[Rec::Write(0, 0x0, 0x40), Rec::Refresh(0, 0x80, 0x8), Rec::Write(0, 0x0, 0x40), Rec::Refresh(0, 0x90, 0x8)], true);
        assert_eq!(refreshes(&copies, &again), [(0, 0x80, 0x98)]);
    }

    #[test]
    fn a_range_asked_again_adds_nothing() {
        let copies = copies();
        let recs = [Rec::Refresh(2, 0x100, 0x10), Rec::Refresh(2, 0x100, 0x10), Rec::Refresh(2, 0x100, 0x10)];
        for spans in [false, true] {
            let deferred = record(&copies, &recs, spans);
            assert_eq!(refreshes(&copies, &deferred), [(2, 0x100, 0x110)], "spans {spans}");
        }
    }

    #[test]
    fn the_walks_find_the_same_spans_joined_or_not() {
        let copies = copies();
        let recs = [
            Rec::Refresh(0, 0x100, 0x10),
            Rec::Refresh(1, 0x0, 0x8),
            Rec::Refresh(0, 0x20, 0x10),
            Rec::Write(1, 0x0, 0x8),
            Rec::Refresh(1, 0x40, 0x8),
            Rec::Refresh(0, 0x400, 0x4),
            Rec::Refresh(2, 0x10, 0x10),
            Rec::Write(0, 0x100, 0x10),
            Rec::Refresh(0, 0x800, 0x10),
            Rec::Refresh(2, 0x90, 0x10),
            Rec::Title,
            Rec::Refresh(2, 0x1000, 0x10),
            Rec::Refresh(1, 0x10, 0x8),
            Rec::Write(2, 0x1000, 0x10),
            Rec::Refresh(1, 0x20, 0x8),
        ];
        let joined = record(&copies, &recs, true);
        let plain = record(&copies, &recs, false);
        assert!(joined.copies.len() < plain.copies.len(), "something was joined");
        let mut spans = [&joined, &plain].map(|d| written_spans(touches(d).into_iter()));
        for s in &mut spans {
            s.sort_unstable();
        }
        assert_eq!(spans[0], spans[1], "written_spans");
        assert_eq!(front_spans(touches(&joined).into_iter()), front_spans(touches(&plain).into_iter()), "front_spans");
    }
}

/// Drops the entries of `ahead` whose range overlaps one of `ranges` (a title
/// write's pages), and says how many it dropped: the others are still as
/// they were refreshed.
fn keep_outside(ahead: &mut ByCopy<(usize, usize)>, ranges: &[(usize, usize)]) -> usize {
    let before = ahead.len();
    if ranges.is_empty() {
        return 0;
    }
    ahead.retain(|_, &mut (from, to)| !ranges.iter().any(|&(a, b)| from < b && a < to));
    before - ahead.len()
}

/// Whether the fills of a submission's upload memory are done together on
/// several threads (`VICTORY_WIDE_FILLS=0`: one after the other, where the
/// lists name them).
///
/// They are 7,000 to 12,000 a frame, some 500 bytes each, 5 ms of the
/// submitting thread. Each reads title memory and writes memory of its own
/// that the card alone reads, when the lists run; they are done before the
/// next step that writes title memory or runs code of ours, and before the
/// submission goes on from its steps.
fn wide_fills() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_FILLS").is_none_or(|v| v != "0") && wide_refresh())
}

/// Whether a submission's textures are brought up to date on several
/// threads (`VICTORY_WIDE_TEXTURES=0`: one after the other, where the lists
/// name them, as before).
///
/// They are read, hashed and, if they changed, detiled into their staging
/// buffers: 5 ms a frame of the submitting thread, for some 16 MB. Each has
/// its own buffer, notes and lock, and is refreshed by the title's own
/// threads as it is. They are done before the next step that writes title
/// memory, as the copies' refreshes are, and before the lists go to the
/// card. What is new: the note of a list that its upload takes what the
/// buffer then holds (`texture.rs`, `dirty`) may come ahead of the refresh
/// an earlier list of the submission asked for, not behind it. The texture
/// is then uploaded by a later list too, once more than needed.
fn wide_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_TEXTURES").is_none_or(|v| v != "0") && wide_refresh())
}

impl Batch {
    /// This thread's last one, emptied ([`SPARE_BATCH`]), or a new one.
    fn reused() -> Batch {
        SPARE_BATCH.take().unwrap_or_default()
    }

    /// Emptied (the room kept) for the thread's next submission.
    fn give_back(mut self) {
        self.refreshes.clear();
        self.index.clear();
        self.textures.clear();
        self.due.clear();
        self.placed.clear();
        self.forwards.clear();
        self.forwarded.clear();
        self.fills.clear();
        self.ahead.clear();
        self.front = false;
        self.spans.clear();
        self.spans_at.clear();
        self.ranges.clear();
        self.touches.clear();
        self.declared.clear();
        self.sets.clear();
        self.kept.clear();
        self.range_off = false;
        SPARE_BATCH.set(Some(self));
    }

    /// Per copy that `runs` refresh, the span of all its refreshes, into
    /// [`Batch::spans`]: the submission's one asking asks about those
    /// ([`crate::watch::ask_once`]), and behind flights those of copies
    /// shaders may be writing are looked at ([`Batch::stale_under_flights`]).
    /// One walk over the steps for both, where there were two, each with a
    /// table of its own.
    fn copy_spans(&mut self, runs: &[&HostList]) {
        let _walk = lean::walking(lean::Walk::CopySpans);
        self.spans.clear();
        self.spans_at.clear();
        // A set that comes again adds nothing to the spans.
        let mut once = sets::Once::default();
        // (Most come several times on end.)
        let mut last = (0, 0);
        for list in runs {
            for step in &list.deferred().copies {
                for (shadow, address, len) in sets::refreshes(step, &mut once) {
                    let (from, to) = (address, address + len);
                    let key = std::sync::Arc::as_ptr(shadow) as usize;
                    let at = if last.0 == key && key != 0 {
                        last.1
                    } else {
                        match self.spans_at.entry(key) {
                            std::collections::hash_map::Entry::Occupied(at) => *at.get(),
                            std::collections::hash_map::Entry::Vacant(place) => {
                                place.insert(self.spans.len());
                                self.spans.push((shadow.clone(), from, to));
                                self.spans.len() - 1
                            }
                        }
                    };
                    last = (key, at);
                    let span = &mut self.spans[at];
                    (span.1, span.2) = (span.1.min(from), span.2.max(to));
                }
            }
        }
    }

    /// [`stale_under_flights`] of the submission's refreshes, from
    /// [`Batch::copy_spans`]: the copies shaders may be writing now, in the
    /// order they first come, with the span of all their refreshes.
    fn stale_under_flights(&self) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
        // (An imaged copy's title bytes under flights' writes are merged by
        // dword in its capture's prelude, not put in on the CPU.)
        stale_of(self.spans.iter().filter(|s| s.0.writes_pending() && !s.0.imaged()).cloned().collect())
    }

    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        // An imaged copy is brought up to date by the image's capture, from the
        // plan over `spans` ([`image::plan`]): no old refresh reaches it.
        if shadow.imaged() {
            return;
        }
        let end = address + len;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if self.ahead.get(&key).is_some_and(|&(from, to)| from <= address && end <= to) {
            return;
        }
        match self.index.get(&key) {
            Some(&at) => {
                let r = &mut self.refreshes[at];
                (r.1, r.2) = (r.1.min(address), r.2.max(end));
            }
            None => {
                self.index.insert(key, self.refreshes.len());
                self.refreshes.push((shadow.clone(), address, end));
            }
        }
    }

    /// The members of `set` that are due again in this submission
    /// ([`sets::Seen::due`]) are added, as the refreshes of each would have
    /// been. With `VICTORY_REFRESH_SET_CHECK=1` every member left out is
    /// also looked at: one that would still copy something means the set
    /// left out what the plain refreshes would have done; it is added after
    /// all, and counted.
    fn add_set(&mut self, set: &std::sync::Arc<sets::CopySet>) {
        let due = self.sets.due(set);
        let members = set.members();
        if sets::check() && !sets::naive() {
            let mut done = vec![false; members.len()];
            for &i in &due {
                if let Some(d) = done.get_mut(i) {
                    *d = true;
                }
            }
            for (i, m) in members.iter().enumerate() {
                if !done[i] && self.would_copy(m) {
                    sets::mismatch("a refresh set left out a member that was not done");
                    self.add(&m.shadow, m.at, m.len);
                }
            }
        }
        for i in due {
            let Some(m) = members.get(i) else {
                continue;
            };
            self.add(&m.shadow, m.at, m.len);
        }
    }

    /// Whether the submission already brings the member's range up to date:
    /// `ahead` holds a range around it, or a pending refresh does.
    fn covered(&self, m: &sets::Member) -> bool {
        let key = std::sync::Arc::as_ptr(&m.shadow) as usize;
        let end = m.at + m.len;
        if self.ahead.get(&key).is_some_and(|&(from, to)| from <= m.at && end <= to) {
            return true;
        }
        self.index.get(&key).is_some_and(|&at| self.refreshes.get(at).is_some_and(|r| r.1 <= m.at && end <= r.2))
    }

    /// Whether adding the member again would find something to copy, which
    /// is what the plain refresh of it would have found. A copy that is not
    /// write-watched copies whole every time, and one under shaders' writes
    /// is refreshed around them: neither is judged here.
    fn would_copy(&self, m: &sets::Member) -> bool {
        !m.shadow.unwatched()
            && !m.shadow.writes_pending_in(m.at, m.at + m.len)
            && !self.covered(m)
            && !m.shadow.nothing_new(m.at, m.len)
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        // From here on it is refreshed around what the shaders write. (What
        // is in front of all the steps was, up to here.)
        if !self.front {
            self.ahead.remove(&(std::sync::Arc::as_ptr(shadow) as usize));
        }
        // What the shaders write makes every later occurrence of a set add
        // this copy again, as the plain refreshes did, and anything that
        // overlaps it.
        let (s, l) = shadow.span();
        self.sets.dropped(s as usize, (s + l) as usize);
        if self.refreshes.is_empty() {
            return;
        }
        let Some(at) = self.index.remove(&(std::sync::Arc::as_ptr(shadow) as usize)) else {
            return;
        };
        let (shadow, from, to) = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
        }
        let started = std::time::Instant::now();
        if !(crate::watch::light() && lean::polled(lean::Poll::One, &shadow, from, to - from)) {
            Self::update(&shadow, from, to);
        }
        let ns = started.elapsed().as_nanos() as u64;
        SPLIT[6].fetch_add(ns, Ordering::Relaxed);
        SPLIT[9].fetch_add(ns, Ordering::Relaxed);
        SPLIT[10].fetch_add(1, Ordering::Relaxed);
    }

    /// Brings `[from, to)` of a copy up to date, timed.
    fn update(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        let started = std::time::Instant::now();
        let _one = crate::timeline::span("a copy's refresh");
        let copied = shadow.update(from, to - from);
        // `VICTORY_IMAGE=check`: what the image would take of these bytes.
        if crate::shadow::image_mode() == crate::shadow::ImageMode::Check {
            image::census(shadow, from, to, copied);
        }
        let us = started.elapsed().as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, us, 0);
        PREPARING[0].fetch_add(us, Ordering::Relaxed);
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        crate::cores::log::note(crate::cores::log::COPIES, us);
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed).
    fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        self.textures.insert(std::sync::Arc::as_ptr(staging) as *const () as usize)
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first, and textures are checked again after it.
    ///
    /// The title bytes of an entry of `ahead` are as refreshed while no write
    /// of ours touches their pages, so with `VICTORY_TITLE_WRITE_RANGE` a write
    /// that says what it writes (`over`) drops only the entries that overlap
    /// it. A `Step::Run` may write anywhere and passes `None`: everything goes.
    fn title_written(&mut self, by: lean::Cause, over: Option<&[(usize, usize)]>) {
        self.flush(by);
        match over {
            Some(ranges) if lean::title_write_range() && !self.range_off => {
                let dropped = keep_outside(&mut self.ahead, ranges);
                lean::retained(self.ahead.len(), dropped);
                if lean::title_write_check() {
                    // Remember what stays, and whether it had nothing new:
                    // after the write ([`Batch::kept_checked`]) it must still
                    // have none.
                    self.kept.clear();
                    for (&key, &(from, to)) in &self.ahead {
                        if let Some(&at) = self.spans_at.get(&key)
                            && let Some(s) = self.spans.get(at)
                        {
                            let before = s.0.nothing_new(from, to - from);
                            self.kept.push((s.0.clone(), from, to, before));
                        }
                    }
                }
                // What the write touches is not as the sets left it.
                for &(a, b) in ranges {
                    self.sets.dropped(a, b);
                }
            }
            _ => {
                self.ahead.clear();
                self.sets.dropped_all();
            }
        }
        self.textures.clear();
        self.declared.clear();
    }

    /// After the title write that [`Batch::title_written`] noted what it kept
    /// for (`VICTORY_TITLE_WRITE_RANGE_CHECK=1`): a refresh that had nothing
    /// new before it and has some now was written to by the write, so keeping
    /// it was wrong. It is dropped, and every later title write of this
    /// submission clears everything, as before.
    fn kept_checked(&mut self) {
        if !lean::title_write_check() {
            return;
        }
        for (shadow, from, to, before) in self.kept.drain(..) {
            // (Plain `nothing_new`, so the counters stay the walks'.)
            if !before || shadow.nothing_new(from, to - from) {
                continue;
            }
            lean::retained_violation();
            static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(
                    "a refresh of copy {} over {from:#x}..{to:#x} was kept by a title write and the write then noted pages of it (VICTORY_TITLE_WRITE_RANGE_CHECK=1, {n} so far); the old clear is used for the rest of the submission",
                    shadow.id()
                );
            }
            self.ahead.remove(&(std::sync::Arc::as_ptr(&shadow) as usize));
            self.sets.dropped(from, to);
            self.range_off = true;
        }
    }

    /// Before the steps of `runs` ([`refresh_front`]), a new part of the
    /// submission beginning at each of `parts`.
    fn refresh_front(&mut self, runs: &[&HostList], parts: &[usize]) {
        // The copies refreshed, by address: as the submission's one asking
        // found them, or found here.
        if self.spans.is_empty() {
            self.copy_spans(runs);
        }
        // The walk over the steps is timed ([`lean::walking`]); the guard goes
        // before the flush is counted.
        let (due, found) = {
            let _walk = lean::walking(lean::Walk::RefreshFront);
            let mut due = Vec::new();
            self.touches.clear();
            // A set already taken in the same part adds nothing new to the
            // spans; a new part takes it again, because what a part refreshes
            // of a copy given to shaders in an earlier part widens its span.
            let mut once = sets::Once::default();
            for (n, list) in runs.iter().enumerate() {
                if parts.contains(&n) {
                    self.touches.push(Touch::Part);
                    once.clear();
                }
                for step in &list.deferred().copies {
                    match step {
                        Step::Refresh(..) | Step::RefreshSet(_) => {
                            for (shadow, at, len) in sets::refreshes(step, &mut once) {
                                self.touches.push(Touch::Refresh(std::sync::Arc::as_ptr(shadow) as usize, at, at + len));
                            }
                        }
                        Step::GpuWrite(shadow, ..) => self.touches.push(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
                        Step::Texture(staging) if wide_textures() => {
                            if self.texture_due(staging) {
                                due.push(staging.clone());
                            }
                        }
                        _ => {}
                    }
                }
            }
            let found = front_spans(self.touches.drain(..));
            (due, found)
        };
        // (An imaged copy is left out: the image captures it, [`image::plan`].)
        let spans: Vec<_> = found
            .into_iter()
            .filter_map(|(key, from, to)| Some((self.spans.get(*self.spans_at.get(&key)?)?.0.clone(), from, to)))
            .filter(|(shadow, ..)| !shadow.imaged())
            .collect();
        self.front = true;
        for (shadow, from, to) in &spans {
            self.ahead.insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        FLUSHES[0].fetch_add(1, Ordering::Relaxed);
        FLUSHES[1].fetch_add(spans.len() as u64, Ordering::Relaxed);
        lean::flushed(lean::Cause::Front, spans.len());
        let _flush = crate::timeline::span("refreshes of copies");
        let started = std::time::Instant::now();
        let before = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed));
        // Those known to copy nothing are said so here, unless they are very
        // many: then beside the others.
        const FEW: usize = 256;
        let mut spans = spans;
        let many = spans.len() > FEW;
        if !many {
            let all = spans.len();
            spans.retain(|(shadow, from, to)| !lean::polled(lean::Poll::Front, shadow, *from, *to - *from));
            FLUSHES[2].fetch_add((all - spans.len()) as u64, Ordering::Relaxed);
        }
        let ahead = spans.len() > 1;
        if ahead {
            let ranges: Vec<(usize, usize)> = spans.iter().filter(|r| r.0.asked_ahead()).map(|r| (r.1, r.2)).collect();
            crate::watch::ask_ahead(&ranges);
        }
        FLUSHES[3].fetch_add(spans.len() as u64, Ordering::Relaxed);
        // A few copies, and no texture or only small ones (the latter with
        // VICTORY_REFRESH_PROBE_TEXTURES): tried here first ([`lean::spread`]).
        // taken before the closure moves `due`.
        let small = !many && (due.is_empty() || lean::textures_small(&due, spans.len()));
        // What goes straight to the threads goes longest first. Not the
        // flushes tried here first: there the short ones first let this thread
        // finish more of them within the probe.
        if !small && big_first() {
            longest_first(&mut spans);
        }
        lean::spread(spans.len() + due.len(), small, move |i| {
            // The textures first: they are the longer pieces.
            let Some(i) = i.checked_sub(due.len()) else {
                due[i].refresh();
                return;
            };
            let (shadow, from, to) = &spans[i];
            if many && lean::polled(lean::Poll::Front, shadow, *from, *to - *from) {
                FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                return;
            }
            Self::update(shadow, *from, *to);
        });
        if ahead {
            crate::watch::ask_ahead_done();
        }
        // The time counted is the time it took, not the threads' sum.
        let took = started.elapsed().as_micros() as u64;
        let summed = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed)).iter().zip(before).map(|(now, was)| now.saturating_sub(was)).collect::<Vec<_>>();
        // The threads' sums are taken out of the line below; the release
        // line keeps them beside the thread's clock.
        lean::front_threads(summed[0], summed[1], took);
        PREPARING[2].fetch_sub(summed[1], Ordering::Relaxed);
        PREPARING[0].fetch_sub(summed[0], Ordering::Relaxed);
        PREPARING[0].fetch_add(took, Ordering::Relaxed);
        SPLIT[6].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Before the steps of `runs` ([`ahead_of_writes`]); copies and fills
    /// that `taken` names are not done on the CPU.
    fn refresh_ahead(&mut self, runs: &[&HostList], taken: impl Fn(&HostList, usize) -> bool) {
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
        let mut touches = Vec::new();
        let due: Vec<_> = {
            let _walk = lean::walking(lean::Walk::RefreshAhead);
            // A set that comes again adds no touch.
            let mut once = sets::Once::default();
            'steps: for list in runs {
                for (i, step) in list.deferred().copies.iter().enumerate() {
                    match step {
                        Step::Refresh(..) | Step::RefreshSet(_) => {
                            for (shadow, at, len) in sets::refreshes(step, &mut once) {
                                let key = std::sync::Arc::as_ptr(shadow) as usize;
                                copies.entry(key).or_insert_with(|| shadow.clone());
                                touches.push(Touch::Refresh(key, at, at + len));
                            }
                        }
                        Step::GpuWrite(shadow, ..) => touches.push(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
                        Step::Copy(..) if taken(list, i) => touches.push(Touch::Nothing),
                        Step::Copy(..) | Step::Run(_) | Step::Placed(_) => break 'steps,
                        _ => touches.push(Touch::Nothing),
                    }
                }
            }
            written_spans(touches.into_iter())
                .into_iter()
                .filter_map(|(key, from, to)| Some((copies.get(&key)?.clone(), from, to)))
                // (An imaged copy is left out: the image captures it, [`image::plan`].)
                .filter(|(shadow, ..)| !shadow.imaged())
                .collect()
        };
        for (shadow, from, to) in &due {
            self.ahead.insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        let started = std::time::Instant::now();
        let before = PREPARING[0].load(Ordering::Relaxed);
        let small = due.len() <= 256;
        lean::spread(due.len(), small, move |i| {
            let (shadow, from, to) = &due[i];
            if !lean::polled(lean::Poll::Ahead, shadow, *from, *to - *from) {
                Self::update(shadow, *from, *to);
            }
        });
        // The time counted is the time it took, not the threads' sum.
        let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        let ns = started.elapsed().as_nanos() as u64;
        SPLIT[6].fetch_add(ns, Ordering::Relaxed);
        SPLIT[9].fetch_add(ns, Ordering::Relaxed);
    }

    /// The fills noted are done.
    fn fill(&mut self) {
        // Below this many the threads cost more than they save.
        const FEW: usize = 96;
        const PART: usize = 64;
        if self.fills.is_empty() {
            return;
        }
        let started = std::time::Instant::now();
        if self.fills.len() < FEW {
            for (dst, src, len) in self.fills.drain(..) {
                copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
        } else {
            crate::shadow::wide_each_scoped(self.fills.len(), PART, &|lo, hi| {
                for &(dst, src, len) in &self.fills[lo..hi] {
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                }
            });
            self.fills.clear();
        }
        let took = started.elapsed();
        PREPARING[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
        SPLIT[7].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    }

    /// Whether `[dst, dst + len)` — or any XMem virtual-address alias backing the
    /// same physical pages (`inplace::shown_elsewhere`) — overlaps any queued due
    /// texture's `[memory, memory + read)`.
    fn due_overlaps(&self, dst: usize, len: usize) -> bool {
        if self.due.is_empty() || len == 0 {
            return false;
        }
        let end = dst.saturating_add(len);
        let overlaps_range = |lo: usize, hi: usize| {
            self.due.iter().any(|staging| {
                let (at, read) = staging.memory();
                read > 0 && lo < at.saturating_add(read) && hi > at
            })
        };
        if overlaps_range(dst, end) {
            return true;
        }
        for (_, aliases) in crate::inplace::shown_elsewhere(dst, end) {
            for alias_page in aliases {
                if overlaps_range(alias_page, alias_page.saturating_add(crate::watch::PAGE)) {
                    return true;
                }
            }
        }
        false
    }

    /// Flushes `self.due` synchronously into CPU staging (`VK_DETILE_CPU_CAPTURED`)
    /// so a subsequent same-list CPU overwrite (`Step::Copy`/`Step::Placed`/`Step::Run`)
    /// cannot clobber guest RAM before `prelude_uploads` calls `upload_to_vulkan`.
    fn refresh_textures_captured(&mut self) {
        self.refresh_textures_impl(true);
    }

    /// The textures due are brought up to date.
    fn refresh_textures(&mut self) {
        self.refresh_textures_impl(false);
    }

    fn refresh_textures_impl(&mut self, capture_cpu: bool) {
        const INLINE_MAX: usize = 8;
        const CHUNK_SIZE: usize = 8;
        if self.due.is_empty() {
            return;
        }
        // Coalesce remaining non-guarded `!once` texture ranges into one write-watch query
        // so `Staging::refresh_locked` avoids per-texture `GetWriteWatch` syscalls.
        let mut asked_ahead = false;
        if self.due.len() >= 2 {
            let ask_ranges: Vec<(usize, usize)> = self
                .due
                .iter()
                .filter_map(|staging| staging.ask_ahead_range())
                .collect();
            if ask_ranges.len() >= 2 {
                crate::watch::ask_ahead(&ask_ranges);
                asked_ahead = true;
            }
        }
        let run_one = |staging: &crate::texture::Staging| {
            if capture_cpu {
                staging.refresh_captured();
            } else {
                staging.refresh();
            }
        };
        // Run small batches (<= 8 textures) inline without waking `wide_each_scoped` worker
        // threads, and skip waking workers on larger batches when `< 2` textures fail a fast
        // clean check (hoisting `frame` and `written_max_w` once per batch; always capture
        // when `capture_cpu` is true).
        let run_inline = self.due.len() <= INLINE_MAX
            || !wide_textures()
            || (!capture_cpu && {
                let frame = crate::frame::current();
                let max_w = crate::watch::written_max_w();
                self.due
                    .iter()
                    .filter(|staging| !staging.fast_clean_with(frame, max_w))
                    .take(2)
                    .count()
                    < 2
            });
        if run_inline {
            for staging in self.due.drain(..) {
                run_one(&staging);
            }
            if asked_ahead {
                crate::watch::ask_ahead_done();
            }
            return;
        }
        let _textures = crate::timeline::span("textures brought up to date");
        // The time counted is the time it took, not the threads' sum.
        let started = std::time::Instant::now();
        let before = PREPARING[2].load(Ordering::Relaxed);
        crate::shadow::wide_each_scoped(self.due.len(), CHUNK_SIZE, &|lo, hi| {
            for staging in &self.due[lo..hi] {
                run_one(staging);
            }
        });
        self.due.clear();
        if asked_ahead {
            crate::watch::ask_ahead_done();
        }
        let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[2].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
    }

    fn flush(&mut self, by: lean::Cause) {
        self.refresh_textures();
        self.index.clear();
        if self.refreshes.is_empty() {
            return;
        }
        let (began, all) = (std::time::Instant::now(), self.refreshes.len());
        let _flush = crate::timeline::span("refreshes of copies");
        self.flush_all();
        SPLIT[6].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        FLUSHES[0].fetch_add(1, Ordering::Relaxed);
        FLUSHES[1].fetch_add(all as u64, Ordering::Relaxed);
        lean::flushed(by, all);
    }

    fn flush_all(&mut self) {
        // Most of a flush's copies are as they were: they are told so here,
        // from what the submission's asking found, before anything is asked
        // and any thread woken. (Thousands of them, the heap's buffer views
        // once a frame: on the threads, below.)
        const FEW: usize = 256;
        let light = crate::watch::light();
        if light && self.refreshes.len() <= FEW {
            let started = std::time::Instant::now();
            let all = self.refreshes.len();
            self.refreshes.retain(|(shadow, from, to)| !lean::polled(lean::Poll::Barrier, shadow, *from, *to - *from));
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            FLUSHES[2].fetch_add((all - self.refreshes.len()) as u64, Ordering::Relaxed);
        }
        // One write-watch asking for the copies that lie close together,
        // not one per copy.
        let ahead = self.refreshes.len() > 1;
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| r.0.asked_ahead())
                .map(|r| (r.1, r.2))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        if wide_refresh() && self.refreshes.len() >= 4 {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            let started = std::time::Instant::now();
            let before = PREPARING[0].load(Ordering::Relaxed);
            FLUSHES[3].fetch_add(self.refreshes.len() as u64, Ordering::Relaxed);
            if light {
                // A number to a free thread, not a job to each copy.
                let refreshes = std::mem::take(&mut self.refreshes);
                // Up to FEW copies (the retain above has run): tried here
                // first ([`lean::spread`]); the heap's thousands are not.
                lean::spread(refreshes.len(), refreshes.len() <= FEW, move |i| {
                    let (shadow, from, to) = &refreshes[i];
                    if refreshes.len() > FEW && lean::polled(lean::Poll::Barrier, shadow, *from, *to - *from) {
                        FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    Self::update(shadow, *from, *to);
                });
            } else {
                let jobs: Vec<Box<dyn FnOnce() + Send>> = self
                    .refreshes
                    .drain(..)
                    .map(|(shadow, from, to)| Box::new(move || Self::update(&shadow, from, to)) as Box<dyn FnOnce() + Send>)
                    .collect();
                crate::shadow::wide_run(jobs);
            }
            let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
            PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        } else {
            for (shadow, from, to) in self.refreshes.drain(..) {
                Self::update(&shadow, from, to);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            return;
        }
        2 => return,
        _ => {}
    }
    if len == 0 {
        return;
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (run 60: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // `VICTORY_COPY_ASK=1` asks first, as before.
    static ASK: OnceLock<bool> = OnceLock::new();
    let ask_first = title_dst
        && *ASK.get_or_init(|| std::env::var_os("VICTORY_COPY_ASK").is_some_and(|v| v == "1"));
    if ask_first && !crate::texture::committed(dst, len) {
        return;
    }
    if title_dst {
        // The kernel writes the destination: it must not be guarded, and it
        // must be a mapping of the host's.
        crate::watch::materialize(dst as usize, len);
        crate::watch::writing(dst as usize, len);
    }
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    let since = crate::watch::changes();
    // (A title destination that is away only while the runtime changes a
    // mapping beside it is written when that is done.)
    let whole = read(src, dst, len) || title_dst && crate::watch::again_after_change(since, || read(src, dst, len));
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    if whole {
        return;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !ask_first && !crate::texture::committed(dst, len) {
        crate::watch::lost("a copy of the title's", dst as usize, len);
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::SparseUs, sparse.elapsed().as_micros() as u64);
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        // A view in the runtime's books alone (`VICTORY_SOFT_VIEWS`) is a
        // placeholder to the host, which would have it read as zeros: its
        // bytes come from the pages, and the host is asked only about what
        // lies before the next such view.
        let mut plain = remaining;
        if let Some(soft) = crate::watch::soft() {
            let (from_pages, n) = (soft.read)(at as usize, to, remaining);
            if from_pages && n != 0 {
                offset += n;
                continue;
            }
            if n != 0 {
                plain = n;
            }
        }
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
        let n = (info.BaseAddress as usize).saturating_add(info.RegionSize)
            .saturating_sub(at as usize).min(plain);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining);
            break;
        }
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n) {
            // A mapping may change between query and read.
            read_pieces(at, to, n);
        }
        offset += n;
    }
}

fn read_pieces(src: *const u8, dst: *mut u8, len: usize) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read(at as *const u8, to, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read(at as *const u8, to, n) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    zero(to, n);
                }
            });
        }
    });
}

/// Zeros at `to`, in one 4 KiB page or two. It may be title memory (the
/// destination of a title's copy), which can go between the question whether
/// it is there and this.
fn zero(to: *mut u8, n: usize) {
    static ZEROS: [u8; 4096] = [0; 4096];
    if n <= ZEROS.len() && crate::safecopy::on() {
        // SAFETY: a destination that is not there fails the copy.
        if !unsafe { crate::safecopy::copy(to, ZEROS.as_ptr(), n) } {
            crate::watch::lost("zeros", to as usize, n);
        }
        return;
    }
    // SAFETY: inside the destination, which is mapped.
    unsafe { to.write_bytes(0, n) };
}

/// Whether we run under Wine (`ntdll.dll` exports `wine_get_version`).
#[cfg_attr(test, allow(dead_code))]
pub(crate) fn on_wine() -> bool {
    static WINE: OnceLock<bool> = OnceLock::new();
    *WINE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    })
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Reads what is there of the `dst.len()` bytes of title memory at `src`,
/// zeros for the rest; returns how many bytes were there. Safe while the
/// runtime remaps title memory (the kernel, or a copy that takes the fault,
/// reads). What the runtime's record says is mapped is read in one go each,
/// and by pieces where that fails; memory it has no record of by pieces.
pub(crate) fn read_there(src: *const u8, dst: &mut [u8]) -> usize {
    dst.fill(0);
    let (start, len) = (src as usize, dst.len());
    let mut got = 0;
    let mut runs = crate::inplace::shown_runs(start, len);
    if runs.is_empty() {
        runs.push((start, len));
    }
    for (at, n) in runs {
        let piece = &mut dst[at - start..at - start + n];
        if read_into(at as *const u8, piece) {
            got += n;
            continue;
        }
        // (What failed may have written its first pages.)
        piece.fill(0);
        for_pieces(at, n, 64 << 10, |from, n| {
            let piece = &mut dst[from - start..from - start + n];
            if read_into(from as *const u8, piece) {
                got += n;
                return;
            }
            piece.fill(0);
            for_pieces(from, n, 4 << 10, |from, n| {
                let piece = &mut dst[from - start..from - start + n];
                if read_into(from as *const u8, piece) {
                    got += n;
                } else {
                    piece.fill(0);
                }
            });
        });
    }
    got
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    // Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`) are
    // read from their pages, and stay as they are: no view of the host's is
    // made for our reading. What lies between them is read as before.
    if let Some(soft) = crate::watch::soft() {
        let mut done = 0;
        while done < len {
            let (at, to) = (src.wrapping_add(done), dst.wrapping_add(done));
            let (mut from_pages, mut n) = (soft.read)(at as usize, to, len - done);
            if !from_pages && n != 0 && !read_plain(at, to, n) {
                // (Mapped so between the question and the read: once more.)
                (from_pages, n) = (soft.read)(at as usize, to, len - done);
                if !from_pages {
                    return false;
                }
            }
            if n == 0 {
                return false;
            }
            done += n;
        }
        return true;
    }
    // (The kernel's read does not fault into the handler that makes lazily
    // mapped title memory real.)
    crate::watch::materialize(src as usize, len);
    read_plain(src, dst, len)
}

/// [`read`] of memory the host has mapped, or has not.
fn read_plain(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if crate::safecopy::on() {
        // SAFETY: the destination is mapped writable memory of `len` bytes;
        // a source page that is not there fails the copy.
        return unsafe { crate::safecopy::copy(dst, src, len) };
    }
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether title memory is written with the kernel's own call
/// (`NtWriteVirtualMemory`) and not `WriteProcessMemory`, which first asks
/// what the pages are (as `VirtualQuery` does: about 2 ms a call in the
/// title's big pools, see [`copy_mapped`]): putting back what shaders wrote
/// cost 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their size
/// (run 24). On by default; `VICTORY_DIRECT_WRITES=0` writes as before.
fn direct_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DIRECT_WRITES").is_none_or(|v| v != "0"))
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    crate::watch::materialize(dst as usize, len);
    let direct = direct_writes();
    let since = crate::watch::changes();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        if crate::safecopy::on() {
            // SAFETY: the source is ours; a destination page that is not
            // there, or not writable, fails the copy.
            return unsafe { crate::safecopy::copy(at as *mut u8, from, n) };
        }
        let mut done = 0;
        if direct {
            // SAFETY: as below; the kernel checks the destination and
            // writes nothing it cannot (the caller opened its guards:
            // `crate::watch::writing`).
            return unsafe {
                NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0
            };
        }
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination.
        unsafe { WriteProcessMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) != 0 }
    };
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                if write(at, n) {
                    return;
                }
                // The kernel's write (`VICTORY_SAFE_COPY=0`) fails where a
                // refresh guarded the block again since the caller opened
                // it; and any where the runtime was changing a mapping.
                crate::watch::writing(at, n);
                if !write(at, n) && !crate::watch::again_after_change(since, || write(at, n)) {
                    crate::watch::lost("a host copy's bytes", at, n);
                }
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

impl Host {
    /// The queue everything of ours runs on, for a call that must go to it
    /// in order with the lists (`crate::tiles`: a texture's levels are
    /// given memory ahead of the list that uploads them).
    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    /// A pooled, persistently mapped read-back buffer of at least `size`
    /// bytes (`crate::texback::ReadBack`).
    pub(crate) fn read_back(&self, size: u64) -> Option<crate::texback::ReadBack> {
        crate::texback::take_read_back(self, size)
    }

    /// A buffer in the upload heap, mapped for writing.
    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need. One made before is given again when
    /// nobody else holds it: every holder keeps its buffer until the list
    /// that copies into it has run (`defer_read_back`, `texback::Back`), so
    /// a buffer only the pool holds is not in use. A capture showed about two
    /// CreateCommittedResource calls a frame here.
    /// Behind `VICTORY_READ_BACK_POOL=1`; off, a new buffer each time, as
    /// before.
    ///
    /// Buffers up to 16 MiB were kept, 32 at most, never let go: in an
    /// open world run 12 a frame were still made against 6 given
    /// again, and the textures-read-back step of the lists' close was slow
    /// for it. Now buffers up to
    /// `LARGEST` are kept, up to `KEPT_BYTES` in all, and one nobody holds
    /// makes room for a new size when the pool is full.
    pub(crate) fn read_back_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        /// Buffers up to this size are kept: up to 16 MiB rounded up to a
        /// power of two from 64 KiB, larger ones to a multiple of 8 MiB.
        const LARGEST: u64 = 256 << 20;
        const KEPT: usize = 48;
        const KEPT_BYTES: u64 = 1 << 30;
        static POOL: Mutex<Vec<(u64, ID3D12Resource)>> = Mutex::new(Vec::new());
        static ON: OnceLock<bool> = OnceLock::new();
        // SAFETY: a live buffer of the pool's; the count before the
        // reference taken here tells whether anyone else holds it, and only
        // the pool hands it out, under its lock.
        let idle = |buffer: &ID3D12Resource| unsafe {
            let vtable = Interface::vtable(buffer);
            let count = (vtable.base__.base__.base__.base__.AddRef)(buffer.as_raw());
            (vtable.base__.base__.base__.base__.Release)(buffer.as_raw());
            count == 2
        };
        let pooled = size <= LARGEST && *ON.get_or_init(|| std::env::var_os("VICTORY_READ_BACK_POOL").is_some_and(|v| v == "1"));
        let size = match size {
            _ if !pooled => size,
            0..=0x100_0000 => size.max(64 << 10).next_power_of_two(),
            _ => size.next_multiple_of(8 << 20),
        };
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pooled
            && let Some((_, buffer)) = pool.iter().find(|(kept, buffer)| *kept == size && idle(buffer))
        {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::ReadBacksReused, 1);
            return Some(buffer.clone());
        }
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::ReadBacksMade, 1);
            crate::copystat::add(crate::copystat::C::ReadBacksMadeBytes, size);
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let create = |buffer: &mut Option<ID3D12Resource>| {
            // SAFETY: plain creation of a read-back buffer.
            unsafe {
                self.device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    buffer,
                )
            }
        };
        let mut made = create(&mut buffer);
        if made.is_err() && crate::fetchmem::on() {
            // A small buffer must not cost the title its life: one more try after a moment, while the card
            // retires what it holds; the caller goes on without a read back.
            std::thread::sleep(std::time::Duration::from_millis(5));
            buffer = None;
            made = create(&mut buffer);
        }
        match made {
            Ok(()) => {
                if pooled && let Some(buffer) = &buffer {
                    let full = |pool: &Vec<(u64, ID3D12Resource)>| {
                        pool.len() >= KEPT || pool.iter().map(|(kept, _)| kept).sum::<u64>() + size > KEPT_BYTES
                    };
                    while full(&pool) {
                        let Some(i) = pool.iter().position(|(_, b)| idle(b)) else {
                            break;
                        };
                        pool.swap_remove(i);
                    }
                    if !full(&pool) {
                        pool.push((size, buffer.clone()));
                    }
                }
                buffer
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "no read-back buffer");
                None
            }
        }
    }

    /// A committed upload buffer of `size` bytes, mapped.
    ///
    /// Refused for want of memory (`0x8007000E`), it is asked again once after every spare no
    /// list holds is freed ([`free_all_spares`]): the scratch chunks and the pooled copy
    /// sources are buffers in the same budget, and while a sweep frees them only once the
    /// PC's own memory is short, and keeps some when plenty of it is free, that budget can
    /// run out first. With 15.7 GB of RAM, 368 buffers of 256 KiB were refused in 4 s at
    /// world load and the run ended there (#944).
    pub(crate) fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // (cut from a block, if it is small enough: `crate::pool::cpu_buffer`)
        if let Some(cut) = crate::pool::cpu_buffer(&self.device, crate::pool::CpuBuffer::Upload, size) {
            return Some(cut);
        }
        self.upload_buffer_own(size)
    }

    /// [`Host::upload_buffer`] as an allocation of its own.
    pub(crate) fn upload_buffer_own(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        if over_the_ceiling(size) {
            return None;
        }
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        let (made, freed) = make_or_free_and_retry(|| self.make_upload_buffer(size), free_all_spares);
        if freed > 0 && made.is_ok() {
            let times = UPLOAD_RETRIED.fetch_add(1, Ordering::Relaxed) + 1;
            if times.is_power_of_two() {
                tracing::warn!(
                    size,
                    freed_mb = freed >> 20,
                    times,
                    "an upload buffer refused for want of memory (0x8007000E) was made once the spares were freed"
                );
            }
        }
        match made {
            Ok(made) => Some(made),
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no upload buffer");
                None
            }
        }
    }

    /// [`Host::upload_buffer`]'s one try.
    fn make_upload_buffer(&self, size: u64) -> windows::core::Result<(ID3D12Resource, *mut u8)> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    buffer_not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    buffer_resident(&self.device, b)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::book::made(b, || "an upload buffer".into());
        }
        made?;
        Ok((buffer.ok_or_else(windows::core::Error::empty)?, data.cast()))
    }

    /// Whether this device is a discrete NVIDIA adapter (`0x10DE`, non-UMA).
    fn discrete_nvidia(&self) -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let Some(adapter) = self.adapter.as_ref() else {
                return false;
            };
            // SAFETY: plain DXGI adapter query.
            let nvidia = unsafe { adapter.GetDesc1() }.is_ok_and(|d| d.VendorId == 0x10DE);
            if !nvidia {
                return false;
            }
            let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE::default();
            // SAFETY: writes `arch` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_ARCHITECTURE,
                        (&raw mut arch).cast(),
                        size_of_val(&arch) as u32,
                    )
                    .is_ok()
            };
            let discrete = ok && !arch.UMA.as_bool();
            tracing::info!(discrete, "write-back scratch default");
            discrete
        })
    }

    /// CPU-cached (`WRITE_BACK`, `L0`) GPU buffer in `COMMON` state; returns
    /// the raw error so [`Host::upload_buffer_maybe_wb`] can fall back cleanly.
    pub(crate) fn writeback_upload_buffer(&self, size: u64) -> windows::core::Result<(ID3D12Resource, *mut u8)> {
        // Above the ceiling it is refused as the system would refuse it.
        if over_the_ceiling(size) {
            return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_OUTOFMEMORY));
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU write-back L0 buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    buffer_not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    buffer_resident(&self.device, b)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::book::made(b, || "a write-back upload buffer".into());
        }
        match made {
            Ok(()) => {
                MADE[0].fetch_add(1, Ordering::Relaxed);
                MADE[1].fetch_add(size, Ordering::Relaxed);
                Ok((buffer.ok_or_else(windows::core::Error::empty)?, data.cast()))
            }
            Err(e) => {
                tracing::debug!(error = %e, size, "write-back upload buffer failed; falling back to upload heap");
                Err(e)
            }
        }
    }

    /// Allocates a write-back `L0` buffer when `wb` is requested and supported,
    /// otherwise falls back to [`Host::upload_buffer`]. Returns `(buffer, ptr, is_wb)`.
    pub(crate) fn upload_buffer_maybe_wb(&self, size: u64, wb: bool) -> Option<(ID3D12Resource, *mut u8, bool)> {
        use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL};
        static WB_OK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
        if wb && WB_OK.load(Ordering::Relaxed) {
            match self.writeback_upload_buffer(size) {
                Ok((buffer, data)) => return Some((buffer, data, true)),
                Err(e) if matches!(e.code(), E_INVALIDARG | E_NOTIMPL | DXGI_ERROR_UNSUPPORTED) => {
                    tracing::warn!(error = %e, "write-back upload memory unsupported; using upload heap");
                    WB_OK.store(false, Ordering::Relaxed);
                }
                Err(_) => {}
            }
        }
        let (buffer, data) = self.upload_buffer(size)?;
        Some((buffer, data, false))
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
pub(crate) fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

/// The number of back buffers in the swap chain.
///
/// 8 buffers prevent buffer starvation in DXGI flip-discard mode when
/// multi-frame generation (up to 6X) presents multiple synthesized frames per
/// engine frame.
pub const BUFFERS: u32 = 8;

/// The swap chain and whether making or resizing it may be tried now: a
/// desktop can become presentable again, and DXGI calls during an outage
/// are throttled to one a second.
#[derive(Default)]
struct Presentation {
    presenter: Option<Presenter>,
    retry: SwapChainRetry,
}

#[derive(Default)]
struct SwapChainRetry {
    next_attempt: Option<Instant>,
}

impl SwapChainRetry {
    /// `Some(result)` when the call may be made now (a failed call waits a
    /// second before the next), `None` while it may not.
    fn attempt<T, E>(
        &mut self,
        now: Instant,
        operation: impl FnOnce() -> Result<T, E>,
    ) -> Option<Result<T, E>> {
        if self.next_attempt.is_some_and(|next| now < next) {
            return None;
        }
        let result = operation();
        self.next_attempt = result.is_err().then(|| now + Duration::from_secs(1));
        Some(result)
    }
}

/// Chains made again for the title's window (`VICTORY_PRESENT_REBIND=1`) this run.
static REBINDS: AtomicU32 = AtomicU32::new(0);

struct Presenter {
    swap_chain: IDXGISwapChain3,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    /// With presents sent ahead ([`late_free_present`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    ahead: Vec<(HostList, u64)>,
    hwnd: HWND,
    meter: Meter,
    composer: Option<crate::compose::Composer>,
    /// The numbers panel (F3), in every build.
    panel: panel::Panel,
    /// What the card does for frame generation, for the first seconds.
    notice: panel::Notice,
    advisor: panel::Advisor,
    /// The F1 settings menu.
    menu: menu::Menu,
    /// The stage times in the top left corner (`VICTORY_STAGE_TIMES`, F1).
    stages: stage_times::Readout,
    /// With `VICTORY_HDR`: the display the window is on, followed so the
    /// output leaves HDR10 when that display does (`hdr::Follow`).
    follow: crate::hdr::Follow,
    /// With `VICTORY_HDR` and frame generation: the scene without the
    /// interface converted as the back buffer is ([`ConvertedHudless`]).
    converted_hudless: ConvertedHudless,
    /// The swap chain lets a frame be shown at once ([`tearing`]): its flags, kept for
    /// ResizeBuffers, which may not change them.
    tearing: bool,
    /// Presents ask for that; off for the rest of the run once one such present is refused.
    presents_tearing: bool,
    /// A refused present was logged.
    present_refused: bool,
    /// What the present watch keeps for this chain (`present_watch`).
    watch: present_watch::Watch,
}

/// Whether the swap chain lets a frame be shown as soon as it is presented, not at the screen's
/// next refresh (`DXGI_FEATURE_PRESENT_ALLOW_TEARING`; `VICTORY_TEARING=0`: not). Without it a
/// window in front, which Windows then shows without its compositor ("independent flip"), had
/// each frame wait for a refresh with two buffers: frame times rounded up to whole refreshes,
/// about 2 fps fewer than the same window behind another (2026-11-28). On a G-SYNC or FreeSync
/// screen nothing tears; on others a frame may.
///
/// Asked for here (`VICTORY_TEARING=1`), not by default: the Streamline frame
/// generation, HDR10 and FSR 3 chains of this fork are yet to be run with it.
fn tearing(factory: &IDXGIFactory2) -> bool {
    if !std::env::var("VICTORY_TEARING").is_ok_and(|v| v.trim() == "1") {
        return false;
    }
    let Ok(factory) = factory.cast::<IDXGIFactory5>() else { return false };
    let mut allowed = windows::core::BOOL(0);
    // SAFETY: a BOOL-sized answer for this feature.
    let asked = unsafe {
        factory.CheckFeatureSupport(
            DXGI_FEATURE_PRESENT_ALLOW_TEARING,
            (&raw mut allowed).cast(),
            size_of_val(&allowed) as u32,
        )
    };
    asked.is_ok() && allowed.as_bool()
}

/// The swap chain's flags for [`tearing`].
fn chain_flags(tearing: bool) -> DXGI_SWAP_CHAIN_FLAG {
    if tearing { DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING } else { DXGI_SWAP_CHAIN_FLAG(0) }
}

/// When the HDR output converts the frame (`VICTORY_HDR`: an interface plane,
/// an SDR picture at paper white, the way down to SDR) the title's planes are
/// in another colour space than the back buffer, and frame generation, which
/// compares its colour without the interface with the back buffer pixel by
/// pixel, cannot be given them. This is that colour made right: the scene
/// without the interface (the scene plane on Series S, the copy taken in
/// front of the interface composite on Series X) put through the very same
/// conversion, with no interface plane, into a texture of the back buffer's
/// size and format. Made only while frame generation runs on the chain.
#[derive(Default)]
struct ConvertedHudless {
    /// A composer of its own: its descriptor slots are not the frame's
    /// composite's, which the same list still reads when it runs.
    composer: Option<crate::compose::Composer>,
    /// One texture for each back buffer, in the pixel shader resource state
    /// between frames. The one of a back buffer is written again only when
    /// that back buffer comes round again, after the present that read it.
    textures: Vec<ID3D12Resource>,
    /// The (width, height, format) the composer and textures are made for.
    made_for: Option<(u32, u32, DXGI_FORMAT)>,
}

impl ConvertedHudless {
    /// The state the textures are tagged in and left in.
    const STATE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;

    /// Records into `list` the scene `source` (in the pixel shader resource
    /// state, sampled as the given format) converted by `compose` with no
    /// interface plane, into the texture of back buffer `index`, and returns
    /// that texture (left in [`Self::STATE`]). `None` when the composer or a
    /// texture cannot be made (said once): the frame then goes without a
    /// colour without the interface, as before.
    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        host: &Host,
        slot: usize,
        list: &ID3D12GraphicsCommandList,
        index: u32,
        source: (&ID3D12Resource, DXGI_FORMAT),
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
        compose: crate::hdr::Compose,
    ) -> Option<ID3D12Resource> {
        if width == 0 || height == 0 {
            return None;
        }
        // Another size or format: what is in the air is waited for before
        // the old textures go (the buffers were made again just before).
        if self.made_for != Some((width, height, format)) {
            if self.made_for.is_some() {
                settle_now(WHY_SYNC);
            }
            self.composer = None;
            self.textures.clear();
            self.made_for = Some((width, height, format));
        }
        if self.composer.is_none() {
            match crate::compose::Composer::new(host, format) {
                Ok(c) => self.composer = Some(c),
                Err(e) => {
                    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !WARNED.swap(true, Ordering::Relaxed) {
                        tracing::warn!(error = %e, "HDR output: no composer for frame generation's colour without the interface; none is given");
                    }
                    return None;
                }
            }
        }
        while self.textures.len() < BUFFERS as usize {
            match render_texture(&host.device, (width, height), format, Self::STATE) {
                Ok(t) => self.textures.push(t),
                Err(e) => {
                    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !WARNED.swap(true, Ordering::Relaxed) {
                        tracing::warn!(error = %e, width, height, format = format.0, "HDR output: no texture for frame generation's colour without the interface; none is given");
                    }
                    return None;
                }
            }
            if self.textures.len() == BUFFERS as usize {
                tracing::info!(
                    width,
                    height,
                    format = format.0,
                    "HDR output: frame generation's colour without the interface is the scene converted as the back buffer is"
                );
            }
        }
        let target = self.textures.get(index as usize % self.textures.len())?.clone();
        let composer = self.composer.as_mut()?;
        // SAFETY: an open list; our texture, live, in its resting state.
        unsafe {
            list.ResourceBarrier(&[transition(&target, Self::STATE, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
        }
        let recorded = composer.record(
            host,
            slot,
            list,
            (source.0, source.1, crate::compose::Placement::WHOLE),
            None,
            &target,
            (width, height),
            Some(crate::hdr::Compose { over_on: false, ..compose }),
        );
        // SAFETY: as above; back to its resting state whatever was recorded.
        unsafe {
            list.ResourceBarrier(&[transition(&target, D3D12_RESOURCE_STATE_RENDER_TARGET, Self::STATE)]);
        }
        if let Err(e) = recorded {
            static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(error = %e, "HDR output: frame generation's colour without the interface was not converted; none is given");
            }
            return None;
        }
        Some(target)
    }
}

/// A plain 2D texture of `size` and `format` that can be drawn into, made in
/// `state`.
fn render_texture(
    device: &ID3D12Device,
    (width, height): (u32, u32),
    format: DXGI_FORMAT,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; the out pointer is ours.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)? };
    made.ok_or_else(windows::core::Error::empty)
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
/// The frame rate the meter last counted, in tenths of a frame a second (0: none yet): for the
/// line at the top of the picture (`menu.rs`).
pub(crate) static METER_FPS_TENTHS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Logs how even the frames since the last line were: the median, the 95th
/// and 99th percentile and the longest interval between presents, and how
/// many took over 50 and over 100 ms (a frame rate of 30 with every frame
/// at 33 ms plays smoothly; one with frames of 20 and 80 ms stutters).
fn frame_times_line(intervals: &mut Vec<f32>) {
    if intervals.is_empty() {
        return;
    }
    intervals.sort_unstable_by(f32::total_cmp);
    let at = |q: f32| intervals[((intervals.len() - 1) as f32 * q).round() as usize];
    let over = |ms: f32| intervals.iter().filter(|&&t| t > ms).count();
    tracing::info!(
        target: "victory_gpu::frame_times",
        "frame times: {} frames, median {:.1} ms, p95 {:.1}, p99 {:.1}, longest {:.1}; {} over 50 ms, {} over 100 ms",
        intervals.len(),
        at(0.5),
        at(0.95),
        at(0.99),
        intervals[intervals.len() - 1],
        over(50.0),
        over(100.0)
    );
    intervals.clear();
}

struct Meter {
    frame_log: Option<frame_log::FrameLog>,
    /// The line for a frame much longer than its neighbours ([`long_frame`]).
    long: long_frame::LongFrames,
    since: std::time::Instant,
    frames: u32,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
    /// Every presented frame's length since the last long `frame times` line (diagnostics: for
    /// the percentiles of `scripts\bench.ps1`), taken from [`Meter::intervals`].
    #[cfg(feature = "diagnostics")]
    each: FrameTimes,
    drawn: u64,
    logged: std::time::Instant,
    /// Presents counted over the same reporting window as failed table binds.
    table_slot_frames: u64,
    /// The last present counted, and the intervals between presents since
    /// the last frame-rate line, in ms: what the average hides (stutter).
    last: std::time::Instant,
    seen_present: bool,
    window: u64,
    budget: pacing::Window,
    samples: Option<Vec<u128>>,
    intervals: Vec<f32>,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
}

/// The length of each presented frame, in tenths of a millisecond (diagnostics builds):
/// the 5-second line has one second's average, the percentiles need every frame. Frames
/// the title presents, so with frame generation these are the rendered ones. Filled from the
/// intervals the meter measures for [`frame_times_line`], not by a clock of its own.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct FrameTimes {
    since: Option<std::time::Instant>,
    each: Vec<u32>,
    /// Frames past [`FrameTimes::MAX`], not kept.
    lost: u64,
}

#[cfg(feature = "diagnostics")]
impl FrameTimes {
    const MAX: usize = 50_000;

    /// The intervals between presents the meter measured (milliseconds), taken before it
    /// sorts and clears them.
    fn add(&mut self, intervals: &[f32]) {
        self.since.get_or_insert_with(std::time::Instant::now);
        for ms in intervals {
            if self.each.len() < Self::MAX {
                // (rounded up to a tenth, as the line says)
                let tenths = (ms * 10.0).ceil().max(0.0);
                self.each.push(tenths as u32);
            } else {
                self.lost += 1;
            }
        }
    }

    /// The `frame times` line of the frames since the last one, and starts again. Read by
    /// `scripts\bench.ps1`: `each (0.1 ms): <lengths in tenths of a millisecond>`.
    fn line(&mut self) {
        let each = std::mem::take(&mut self.each);
        let started = self.since.replace(std::time::Instant::now());
        let seconds = started.map_or(0.0, |s| s.elapsed().as_secs_f64());
        let lost = std::mem::take(&mut self.lost);
        if each.is_empty() {
            return;
        }
        let mut sorted = each.clone();
        sorted.sort_unstable();
        let tenth = |i: usize| f64::from(sorted[i]) / 10.0;
        let list: Vec<String> = each.iter().map(u32::to_string).collect();
        tracing::info!(
            target: "victory_gpu::framelog",
            "frame times: {} frames in {seconds:.1} s ({lost} not kept): shortest {:.1} ms, median {:.1}, longest {:.1}; each (0.1 ms): {}",
            each.len(),
            tenth(0),
            tenth(sorted.len() / 2),
            tenth(sorted.len() - 1),
            list.join(" ")
        );
    }
}

impl Drop for Meter {
    fn drop(&mut self) { self.report_budget(); }
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        let drawn = crate::draw::drawn();
        Meter {
            frame_log: frame_log::FrameLog::open(now, drawn),
            long: long_frame::LongFrames::new(),
            since: now,
            frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            #[cfg(feature = "diagnostics")]
            each: FrameTimes::default(),
            drawn: crate::draw::drawn(),
            logged: now,
            table_slot_frames: 0,
            last: now,
            seen_present: false,
            window: 0,
            budget: pacing::Window::default(),
            samples: std::env::var_os("VICTORY_FRAME_SAMPLES").filter(|v| v == "1").map(|_| Vec::new()),
            intervals: Vec::with_capacity(512),
            caption: None,
        }
    }

    fn report_budget(&mut self) {
        let w = std::mem::take(&mut self.budget);
        if w.attempts == 0 { return; }
        self.window += 1;
        let window = self.window;
        tracing::info!("present budget: window={window} intervals={} elapsed_ns={} over_60hz={} over_30hz={} attempts={} refused_attempts={} retried={} accepted={} status={} failed={}",
            w.intervals, w.elapsed_ns, w.over_60hz, w.over_30hz, w.attempts, w.refused_attempts,
            w.retried, w.accepted, w.status, w.failed);
        if let Some(samples) = &mut self.samples {
            tracing::info!("present intervals ns: window={window} {samples:?}");
            samples.clear();
        }
    }

    /// Whether the next frame counted makes the frame-rate line.
    fn line_due(&self) -> bool {
        self.since.elapsed() >= std::time::Duration::from_secs(1)
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND, first: i32, retry: Option<i32>) {
        crate::pipeline::presented();
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        // Launch time as the player sees it: from the process's creation,
        // which is before anything of ours runs.
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            use windows_sys::Win32::Foundation::FILETIME;
            use windows_sys::Win32::System::SystemInformation::GetSystemTimeAsFileTime;
            use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
            let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
            let (mut created, mut exited, mut kernel, mut user, mut now) = (zero, zero, zero, zero, zero);
            // SAFETY: our own process and valid out pointers.
            let ok = unsafe {
                GetSystemTimeAsFileTime(&mut now);
                GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user)
            } != 0;
            let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
            if ok {
                let ms = ticks(now).saturating_sub(ticks(created)) / 10_000;
                tracing::info!(ms, "first frame presented");
            }
        });
        self.frames += 1;
        self.table_slot_frames += 1;
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        let now = std::time::Instant::now();
        if let Some(log) = &mut self.frame_log
            && let Err(error) = log.present(now, crate::draw::drawn())
        {
            tracing::warn!(%error, "stopped writing frame CSV");
            self.frame_log = None;
        }
        let elapsed_frame = now - self.last;
        let interval = self.seen_present.then_some(elapsed_frame);
        self.seen_present = true;
        self.budget.observe(interval, first, retry);
        if let (Some(dt), Some(samples)) = (interval, &mut self.samples) {
            samples.push(dt.as_nanos());
        }
        self.intervals.push(elapsed_frame.as_secs_f32() * 1000.0);
        crate::hot::presented(elapsed_frame.as_secs_f32() * 1000.0);
        // The counters of the frame that ended, before the frame-rate line below empties any.
        if interval.is_some() {
            // (the pacing's share for the coming frame first: the long-frame line says what its
            // passes did in this one)
            crate::stream_pace::present(elapsed_frame.as_secs_f64() * 1000.0);
            self.long.present(elapsed_frame.as_secs_f64() * 1000.0);
        }
        self.last = now;
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        #[cfg(feature = "diagnostics")]
        self.each.add(&self.intervals);
        frame_times_line(&mut self.intervals);
        self.report_budget();
        static TRACE_MEMORY: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::env::var_os("VICTORY_MEMORY_TRACE").is_some_and(|v| v == "1")
        });
        if *TRACE_MEMORY {
            let (resident, committed) = panel::process_memory();
            tracing::info!(
                process_resident_mib = resident >> 20,
                process_commit_mib = committed >> 20,
                physical_free_mib = crate::residency::physical_free() >> 20,
                "frame memory sample"
            );
            if let Some(host) = host() {
                host.log_video_memory("with the frame memory sample");
            }
        }
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        METER_FPS_TENTHS.store((fps * 10.0).round() as u32, Ordering::Relaxed);
        // the lines under the frame rate (directstorage rate and queue,
        // textures due, uploads in flight) are taken in this same window, so
        // the overlay's text changes at most once a second and its box is not
        // repainted every frame (`crate::loading`).
        crate::loading::sample(elapsed.as_secs_f64());
        let draws = (drawn - self.drawn) as f64 / frames;
        crate::METER_DRAWS.store(draws.round() as u32, Ordering::Relaxed);
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        // The counters this line empties go back to 0 from here: the stage times, which took
        // theirs at this present just before, count from 0 at the next.
        stage_times::line_passed();
        // Of a frame, ms preparing submissions and ms waiting for the GPU.
        let [cpu, gpu] = [0, 1].map(|i| {
            SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
        });
        let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
            let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
            PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / frames
        });
        let [back_ms, back_mb] = [0, 1].map(|i| {
            COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames
        });
        let dropped = crate::draw::take_dropped() as f64 / frames;
        let indirect = crate::list::take_indirect() as f64 / frames;
        let left_out = crate::pipeline::take_left_out() as f64 / frames;
        let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
        let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
        let refused = BUDGET_NOTES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        let biggest = BUDGET_NOTES[1].swap(0, Ordering::Relaxed);
        tracing::info!(
            "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame; {refused:.2} indirect records a frame ran empty for want of their list's budget (2^27), the largest cost of one {biggest} (0: under 2^22)"
        );
        crate::indirect::merge::line(frames);
        upq::line(frames);
        crate::shadow::exact_line(frames);
        crate::descriptor::sync_line(frames);
        crate::descriptor::host::log_dynamic(frames);
        crate::stream_pace::line(frames);
        crate::device::log_pieces();
        late_line(frames);
        crate::queue::behind_line(frames);
        crate::frame_bound::line(frames);
        crate::streamline::line(frames);
        crate::resource::slot_evict_line();
        card_clock_line(frames, ms);
        crate::cardmeter::line(frames);
        // (Every ten seconds of these, with `VICTORY_PROGRAM_STATS`.)
        program_stamps::line();
        crate::ours::line();
        two_queues::line(frames);
        #[cfg(feature = "diagnostics")]
        spans::line(frames);
        crate::shadow::back_line(frames);
        submit_split_line(frames);
        // The lines above put the counters the long-frame line reads back to 0.
        self.long.emptied();
        fresh_open_line(frames);
        crate::mesh_rest::line(frames);
        crate::heap_marks::line(frames);
        #[cfg(feature = "diagnostics")]
        split_line(frames);
        {
            let [passes, pieces, compares] = [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
            let wc_left = crate::shadow::WC_LEFT.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
            let gpu_ro_left = crate::shadow::GPU_RO_LEFT.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
            if passes + compares + wc_left + gpu_ro_left > 0.0 {
                tracing::info!(
                    "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                     ranges were sent up (VICTORY_CARD_REHASH_RUNS=1 joins them: now {}), {compares:.0} compare passes; \
                     {wc_left:.1} MB declared written in write-combined memory left on the card (VICTORY_WC_NO_BACK); \
                     {gpu_ro_left:.1} MB declared written in GPU-read-only memory clipped (VICTORY_GPU_RO_SKIP)",
                    if rehash_runs() { "on" } else { "off" }
                );
            }
        }
        {
            let [own, asking, still, all] =
                [0, 1, 2, 3].map(|i| crate::texture::REFRESH_WAITS[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
            if all >= 1.0 {
                tracing::info!(
                    "texture refreshes per frame, all threads: {all:.1} ms, of them {own:.1} ms waiting for a texture another thread \
                     is refreshing, {asking:.1} ms asking the write watch and the guards, {still:.1} ms waiting for title memory to \
                     hold still (the runtime remapping it); the rest is reading, hashing and detiling"
                );
            }
            crate::texture::look_once_line(frames);
            crate::texture::ahead::read_ahead_line(frames);
            let [cpu_us, cpu_bytes, cpu_textures] =
                [0, 1, 2].map(|i| crate::texture::DETILED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            let [card_textures, card_dispatches, card_bytes, card_us, card_made, card_refused] =
                std::array::from_fn::<f64, 6, _>(|i| crate::gpudetile::STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
            let modes: Vec<String> = crate::texture::BY_MODE
                .iter()
                .enumerate()
                .filter_map(|(mode, bytes)| {
                    let mb = bytes.swap(0, Ordering::Relaxed) as f64 / frames / 1e6;
                    (mb >= 0.05).then(|| format!("{} {mb:.1}", victory_formats::texture::Swizzle(mode as u32).name()))
                })
                .collect();
            if cpu_bytes + card_bytes > 0.0 {
                tracing::info!(
                    "texture detiling per frame: on the PC {:.2} ms for {:.1} MB ({cpu_textures:.1} textures); on the card \
                     (VICTORY_GPU_DETILE={}) {card_textures:.1} textures in {card_dispatches:.0} dispatches, the PC copying \
                     {:.1} MB as laid out in {:.2} ms, {card_made:.1} stagings made for the card, {card_refused:.1} refused; \
                     MB by swizzle mode: {}",
                    cpu_us / 1e3,
                    cpu_bytes / 1e6,
                    std::env::var("VICTORY_GPU_DETILE").unwrap_or_else(|_| "0".into()),
                    card_bytes / 1e6,
                    card_us / 1e3,
                    modes.join(", ")
                );
            }
            let [through, left, filled, short] =
                [0, 1, 2, 3].map(|i| crate::texture::UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if through + left + filled > 0.0 {
                tracing::info!(
                    "texture refreshes that did not wait for title memory to hold still, per frame (VICTORY_TEXTURE_NO_WAIT=1): \
                     {through:.1} read through the kernel, {left:.1} left for the next refresh (a page was not there), \
                     {filled:.1} first fillings from the pages there (VICTORY_TEXTURE_FILL=0: left empty), {short:.1} of them \
                     with less than was mapped (looked at again)"
                );
            }
            let [read, waited] =
                [0, 1].map(|i| crate::texture::EXACT_UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if read + waited > 0.0 {
                tracing::info!(
                    "exact texture refreshes (uploads before a bake) that found title memory being remapped, per frame: \
                     {read:.1} read whole through the kernel without waiting, {waited:.1} waited (a page was not there) \
                     (VICTORY_EXACT_NO_WAIT=0: all wait)"
                );
            }
        }
        {
            let [copies, joined] = [0, 1].map(|i| COPIES_JOINED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if copies > 0.0 {
                tracing::info!(
                    "title buffer copies recorded per frame: {copies:.0}, of them {joined:.0} continue the one before \
                     (VICTORY_JOIN_COPIES=1 makes those one copy with it: now {})",
                    if join_copies() { "on" } else { "off" }
                );
            }
        }
        // Passes over the heap's buffer views for shaders that pick them by index.
        let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
        let picked_ms =
            crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
        // Copies between depth textures and their colour twins, each way.
        let [twin_to_depth, twin_to_colour] =
            [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        // Depth planes drawn from their twins.
        let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        // Copies in the card's memory (`crate::shadow::cards`).
        let card = crate::shadow::card_stats();
        #[cfg(feature = "diagnostics")]
        let slow = crate::watch::slow_asks();
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        if self.logged.elapsed() >= std::time::Duration::from_secs(5) {
            self.logged = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            self.each.line();
            crate::procmem::line();
            let table_slot_drops = crate::draw::take_table_slot_drops();
            let table_slot_frames = std::mem::take(&mut self.table_slot_frames);
            let table_slot_drops_per_frame = table_slot_drops as f64 / table_slot_frames as f64;
            tracing::info!(
                "placed texture views: {} writes of another view of the texture a slot showed (it kept the old view until the new was made)",
                crate::descriptor::host::KEPT_VIEWS.load(Ordering::Relaxed)
            );
            crate::tiles::status();
            {
                let [queued, due, away, partly, oldest, again] =
                    [0, 1, 2, 3, 4, 5].map(|i| crate::draw::HEAP_TEXTURES_QUEUE[i].load(Ordering::Relaxed));
                let [same, parts, tails] =
                    [0, 1, 2].map(|i| crate::draw::HEAP_TEXTURES_PARTLY[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures picked by index, the queue: {queued} slots, {due} of them due (the oldest not uploaded yet written \
                     {oldest} frames ago), {away} waiting for their memory, {partly} uploaded in part, {again} uploaded whole and \
                     waiting to be looked at again; since the start: {} slots found uploaded already by \
                     the draws that read them through tables, {} writes of tables' slots (due some frames later), {} slots taken out \
                     as read through a table, {parts} uploads of textures not all mapped ({tails} of them without their first page), \
                     {same} looks that found no more mapped; {} slots made stale by a newer view of other memory there, \
                     {} ranges of memory mapped, unmapped or written under texture views ({} evicted from history), {} slots made due by them, \
                     {} made slots found unmapped and made null",
                    crate::draw::HEAP_TEXTURES_TABLED.load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[0].load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[0].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[2].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[3].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[4].load(Ordering::Relaxed)
                );
                // What the queue's room test (`crate::resource::room`) weighs.
                if let Some([budget, used, blocks, buffers, targets, line, effective, filled]) =
                    crate::resource::room_terms(host().and_then(|h| h.video_memory()))
                {
                    let weighed = used.saturating_sub(blocks) + buffers + targets;
                    tracing::info!(
                        "the texture queue's room: {used} MB in use - {blocks} MB free in texture blocks + {buffers} MB kept for \
                         card copies of title buffers + {targets} MB kept for render targets = {weighed} MB against a line of \
                         {line} MB ({:.1} % of a budget of {budget} MB; {effective} MB after face headroom, {filled} MB in texture \
                         copies): {}",
                        line as f64 * 100.0 / budget.max(1) as f64,
                        if weighed < effective { "room" } else { "no room, new textures wait" }
                    );
                }
                let first_full = crate::draw::HEAP_TEXTURES_FIRST_FULL.swap(0, Ordering::Relaxed);
                let [allow, explicit, no_memory, allowance_off, filled, whole] =
                    crate::resource::first_upload_reasons();
                tracing::info!(
                    "first host textures admitted just over the room line in the last 5 seconds: {first_full}; \
                     first-upload room decisions: {allow} allowed, {explicit} refused by an explicit byte limit, {no_memory} without memory info, \
                     {allowance_off} with the allowance off, {filled} at the texture-copy ceiling, {whole} at the whole-card budget"
                );
                let [looks, mapped, same, staged, all, made, views] =
                    [0, 1, 2, 3, 4, 5, 6].map(|i| crate::draw::HEAP_TEXTURE_NANOS[i].swap(0, Ordering::Relaxed) / 1_000_000);
                let rest = all.saturating_sub(looks + mapped + same + staged + made + views);
                let parts = crate::draw::HEAP_TEXTURE_REST.each_ref().map(|n| n.swap(0, Ordering::Relaxed) / 1_000_000);
                let waits = crate::descriptor::LOCK_WAITS.each_ref().map(|n| n.swap(0, Ordering::Relaxed) / 1_000_000);
                let passes = crate::draw::HEAP_TEXTURE_PASSES.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                let slots = crate::draw::HEAP_TEXTURE_SLOTS.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                if all > 0 {
                    tracing::info!(
                        "the pass over textures picked by index, in the last 5 seconds: {all} ms in all, of them {looks} ms looking \
                         again at slots uploaded whole, {mapped} ms asking what of a texture's memory is mapped, {same} ms asking \
                         whether a host copy holds what memory holds, {made} ms making host copies (creation and residency), \
                         {views} ms making the slots' views, {staged} ms staging uploads, {} ms the rest; uploaded since the start: \
                         {} textures, {} MB",
                        all.saturating_sub(looks + mapped + same + staged + made + views),
                        crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                        crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20
                    );
                }
                crate::texture::staging_zeros_line();
                let served = crate::descriptor::host::SERVED.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                if served[0] + served[3] > 0 {
                    tracing::info!(
                        "textures picked by index served for the first time in the last 5 seconds: {} at their first look, \
                         {:.1} frames after they were due ({} at most: the pass's own lateness), {} after their memory was \
                         found not there, {:.1} frames after their write ({} at most)",
                        served[0],
                        served[1] as f64 / served[0].max(1) as f64,
                        served[2],
                        served[3],
                        served[4] as f64 / served[3].max(1) as f64,
                        served[5]
                    );
                }
                if all > 0 || parts[7] > 0 {
                    let [queue, records, prints, ahead, shown, whole, checks, before] = parts;
                    let [n_frame, n_early, n_bake, t_frame, t_early, t_bake, at_time, at_bytes] = passes;
                    tracing::info!(
                        "the pass over textures picked by index, its rest in the last 5 seconds: {queue} ms telling the queue \
                         what came of each slot, {records} ms reading the slots' records, {prints} ms fingerprints after uploads \
                         and looks that found the host copy the same, {ahead} ms handing first uploads to the copy queue ahead, \
                         {shown} ms slots shown after their upload, flipped or made at once, {whole} ms asking whether a staged \
                         texture's memory is all there, {checks} ms other checks, {} ms not told apart; waited for locks: the \
                         queue's {} ms by the pass ({} ms by other threads), the views' {} ms by the pass ({} ms by other threads); \
                         {before} ms before the passes' loops (not in the line above); passes: {n_frame} the frame's ({} ms), \
                         {n_early} early ({} ms), {n_bake} before bakes ({} ms), {at_time} stopped at their time, {at_bytes} at their \
                         bytes; slots taken {}: {} looked at again and unchanged, {} memory not there, {} no more of it there, \
                         {} nothing to bring up to date, {} held back for room, {} the same as their host copy, {} uploaded \
                         ahead, {} uploaded in the pass's list, {} read through tables",
                        rest.saturating_sub(queue + records + prints + ahead + shown + whole + checks),
                        waits[0],
                        waits[1],
                        waits[2],
                        waits[3],
                        t_frame / 1_000_000,
                        t_early / 1_000_000,
                        t_bake / 1_000_000,
                        slots[0],
                        slots[1],
                        slots[2],
                        slots[3],
                        slots[4],
                        slots[5],
                        slots[6],
                        slots[7],
                        slots[8],
                        slots[9],
                    );
                }
                let shown = crate::draw::HEAP_TEXTURE_SHOWN.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                let nothing = crate::draw::HEAP_TEXTURE_NOTHING.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                let ahead_of = crate::draw::HEAP_TEXTURE_BEFORE.each_ref().map(|n| n.swap(0, Ordering::Relaxed) / 1_000_000);
                if all > 0 || parts[7] > 0 {
                    let [made_ns, after_ns, flipped_ns, made, after, flipped] = shown;
                    let [due_by_memory, remade, due_list] = ahead_of;
                    tracing::info!(
                        "the pass over textures picked by index, its parts in the last 5 seconds: slots shown: {} ms made at \
                         once ({made}), {} ms shown after their upload ({after}), {} ms flipped ({flipped}); nothing to bring \
                         up to date: {} views of textures the host writes, {} without a texture, {} the host's own texture, {} of \
                         them made at once; before the loops: {due_by_memory} ms making slots due, {remade} ms views made again \
                         and slots flipped, {due_list} ms taking the slots due, {} ms the rest",
                        made_ns / 1_000_000,
                        after_ns / 1_000_000,
                        flipped_ns / 1_000_000,
                        nothing[0],
                        nothing[1],
                        nothing[2],
                        nothing[3],
                        parts[7].saturating_sub(due_by_memory + remade + due_list),
                    );
                }
                if crate::descriptor::host::show_new_later() {
                    tracing::info!(
                        "slots of textures made while lists sent before them ran, shown once those had run \
                         (VICTORY_SHOW_NEW_LATER=1), since the start: {}",
                        crate::descriptor::host::NEW_LATER.load(Ordering::Relaxed)
                    );
                }
                // The queue's lock by place (`crate::descriptor::queue_site`).
                let lock = crate::descriptor::QUEUE_LOCK.each_ref().map(|row| row.each_ref().map(|n| n.swap(0, Ordering::Relaxed)));
                let [taken, waited, held, skipped] = lock;
                if taken.iter().sum::<u64>() + skipped.iter().sum::<u64>() > 0 {
                    let ms = |ns: u64| ns / 1_000_000;
                    tracing::info!(
                        "the texture queue's lock in the last 5 seconds: taken {} times ({} by the pass asking of or telling of a \
                         slot, {} taking the slots due, {} making slots due, {} noting a slot's record, {} by table reads, {} for \
                         stale views, {} else); waited for {} ms ({}, {}, {}, {}, {}, {}, {} ms by the same places); held {} ms \
                         taking the slots due, {} ms making slots due, {} ms for stale views; not taken {} times, as nothing would \
                         have changed ({} noting a slot's record, {} by table reads, {} for stale views); since the start, {} slots \
                         taken out by a table read after the first of their frame (VICTORY_TABLED_REREAD=1), {} records of textures \
                         the host writes left out of the queue (VICTORY_QUEUE_HOST_TEXTURES=0)",
                        taken.iter().sum::<u64>(),
                        taken[0],
                        taken[1],
                        taken[2],
                        taken[3],
                        taken[4],
                        taken[5],
                        taken[6],
                        ms(waited.iter().sum::<u64>()),
                        ms(waited[0]),
                        ms(waited[1]),
                        ms(waited[2]),
                        ms(waited[3]),
                        ms(waited[4]),
                        ms(waited[5]),
                        ms(waited[6]),
                        ms(held[1]),
                        ms(held[2]),
                        ms(held[5]),
                        skipped.iter().sum::<u64>(),
                        skipped[3],
                        skipped[4],
                        skipped[5],
                        crate::descriptor::host::TABLED_WRITES[2].load(Ordering::Relaxed),
                        crate::descriptor::host::HOST_TEXTURES_LEFT_OUT.load(Ordering::Relaxed),
                    );
                }
            }
            if crate::resource::held_only() {
                let [copies, bytes, grown, whole] = [0, 1, 2, 3].map(|i| crate::resource::HELD[i].load(Ordering::Relaxed));
                let [flipped, missed] = [0, 1].map(|i| crate::descriptor::host::FLIPPED[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures from the first level viewed (VICTORY_HELD_LEVELS=0: whole), since the start: {copies} host copies of the \
                     levels viewed alone ({} MB on the card, {} MB of title memory whole), {grown} replaced by one with more levels, \
                     {flipped} slots made from their new view after its upload had run ({missed} written again first); {} uploads left \
                     out as the host copy held those bytes (VICTORY_TEXTURE_SAME=0: made); {} MB of texture blocks free; \
                     {} looks for textures to let go, {:.2} ms each, the longest {:.1}",
                    bytes >> 20,
                    whole >> 20,
                    crate::draw::HEAP_TEXTURES_SAME.load(Ordering::Relaxed),
                    crate::pool::texture_room() >> 20,
                    crate::resource::SWEPT_US[0].load(Ordering::Relaxed),
                    crate::resource::SWEPT_US[1].load(Ordering::Relaxed) as f64
                        / 1e3
                        / crate::resource::SWEPT_US[0].load(Ordering::Relaxed).max(1) as f64,
                    crate::resource::SWEPT_US[2].load(Ordering::Relaxed) as f64 / 1e3
                );
            }
            // `SLOT_EVICT` and `SLOT_STATE` were counted but never said: whether
            // the memory stack's eviction frees anything on a small card was not
            // to be seen.
            if crate::resource::slot_evict_on() {
                let e = crate::resource::SLOT_EVICT.each_ref().map(|a| a.load(Ordering::Relaxed));
                let s = crate::resource::SLOT_STATE.each_ref().map(|a| a.load(Ordering::Relaxed));
                tracing::info!(
                    "textures let go with their slots under pressure (VICTORY_SLOT_EVICT), since the start: {} textures ({} MB), \
                     {} slots put back to waiting, {} made again ({} of them within 2 s, away {:.1} s on average), {} given up \
                     as a draw used them meanwhile; the last look: {}, of {} idle-looking textures {} kept as a table showed \
                     them lately and {} not to be taken (a slot shaders pick by index shows them)",
                    e[0],
                    e[1] >> 20,
                    e[2],
                    e[3],
                    e[4],
                    e[5] as f64 / 10.0 / e[3].max(1) as f64,
                    e[6],
                    if s[0] != 0 { "evicting" } else { "not evicting" },
                    s[3],
                    s[1],
                    s[2]
                );
            }
            {
                let mode = crate::watch::page_writes();
                let [writes, bytes, guarded, plain] = [0, 1, 2, 3].map(|i| crate::watch::WRITTEN[i].load(Ordering::Relaxed));
                let [kept, dropped, slots, uploaded] =
                    [0, 1, 2, 3].map(|i| crate::descriptor::host::PAGE_WRITES[i].load(Ordering::Relaxed));
                tracing::info!(
                    "writes behind the guards, since the start: {writes} DirectStorage writes into physical pages at addresses the                      title had mapped ({} MB); {guarded} guarded 64 KiB blocks of host copies lay under them ({}); {plain} reads to                      plain addresses finished ({}); {kept} ranges under texture views kept for the texture pass ({dropped} dropped);                      {slots} slots of placed textures held their bytes, {uploaded} of them uploaded before the write ({})                      (VICTORY_PAGE_WRITES: unset or guards opens the guarded blocks, 0 counts only, 1, slots, all)",
                    bytes >> 20,
                    if mode & 1 != 0 { "opened, taken again" } else { "left as they were" },
                    if mode & 4 != 0 { "told as well" } else { "counted only" },
                    if mode & 2 != 0 { "made due again" } else { "left as they were" }
                );
            }
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                slow[0] as f64 / frames,
                slow[1] as f64 / 1e3 / frames,
                slow[2] as f64 / 1e3
            );
            if crate::shadow::cards() {
                let per_frame = |i: usize| card[i] as f64 / frames;
                tracing::info!(
                    "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                     {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                     ({:.1} MB) with {:.1} more waits for the card ({:.1} ms); title buffer copies done on the CPU \
                     looked for among them {:.1} times ({:.2} ms), {:.1} copies found (VICTORY_SEND_COPIED_FIND)",
                    card[7],
                    card[8] >> 20,
                    card[9] >> 20,
                    per_frame(0) / 1e6,
                    per_frame(1),
                    per_frame(2),
                    per_frame(3),
                    per_frame(4) / 1e6,
                    per_frame(5),
                    per_frame(6) / 1e3,
                    per_frame(10),
                    per_frame(11) / 1e6,
                    per_frame(12)
                );
            }
            let [raw_srv, raw_uav] = crate::descriptor::host::raw_view_counts();
            tracing::info!(
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                 dropped {dropped:.0} without a host pipeline ({making} being made) and \
                 {indirect:.0} indirect ({left_out:.0} of all these left out on purpose); heap buffers {picked:.1} passes {picked_ms:.1} ms;                  texture slots written so far: {placed} placed, {objects} of objects; \
                 textures picked by index: {picked_textures} uploaded so far ({picked_mb} MB), \
                 {picked_waiting} waiting, {picked_away} passed over unmapped,                  {held_skip} held on a full card without a walk of their pages; depth textures with                  unordered access: {du0} made, bound as depth {du1}x, cleared as depth {du2}x,                  unordered views refused {du3}x; buffer views left null as the host would refuse them: {refused}; \
                 raw view clamp (past end, shortened, sub-dword, unaligned) since start: SRV {raw_srv:?}, UAV {raw_uav:?}; \
                 binds dropped for lack of contiguous slots for fresh descriptor tables: {table_slot_drops_per_frame:.2}/frame \
                 ({table_slot_drops} direct and indirect in this interval)",
                picked_textures = crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                picked_mb = crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20,
                picked_waiting = crate::draw::HEAP_TEXTURES_WAITING.load(Ordering::Relaxed),
                picked_away = crate::draw::HEAP_TEXTURES_AWAY.load(Ordering::Relaxed),
                held_skip = crate::draw::HEAP_TEXTURES_HELD_SKIP.load(Ordering::Relaxed),
                du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
                refused = format!(
                    "{} ({} copies made of views off their buffer's elements); depth twins: {} alive, {} depth textures left without one; twin copies per frame: {twin_to_depth:.1} into depth textures, {twin_to_colour:.1} into twins; depth planes: {planes:.1} drawn from their twins per frame, {} times not given back to a twin, {} times used before the pass",
                    crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
                    crate::shadow::OWN_MADE.load(Ordering::Relaxed),
                    crate::resource::TWINS[0].load(Ordering::Relaxed),
                    crate::resource::TWINS[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[2].load(Ordering::Relaxed)
                ),
                making = crate::pipeline::making(),
                placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed)
            );
            let (defrag_dispatches, defrag_groups, defrag_indirect) = crate::draw::defrag_counts();
            if defrag_dispatches > 0 || defrag_indirect > 0 {
                tracing::info!(
                    dispatches = defrag_dispatches,
                    groups = defrag_groups,
                    indirect = defrag_indirect,
                    sites = victory_shader::emit::defrag_meet_sites(),
                    lds_reads = victory_shader::emit::defrag_lds_sites().0,
                    lds_writes = victory_shader::emit::defrag_lds_sites().1,
                    "CS_DefragHeap_ComputeRelocations since start"
                );
            }
            #[cfg(feature = "diagnostics")]
            {
                let put = [0, 1, 2, 3].map(|i| crate::shadow::PUT[i].swap(0, Ordering::Relaxed) as f64 / frames);
                tracing::info!(
                    "what shaders wrote put into title memory per frame (VICTORY_EXACT_BACK): {:.0} pieces in {:.0} writes, {:.1} MB; {:.0} pieces joined over gaps",
                    put[0],
                    put[1],
                    put[2] / 1e6,
                    put[3]
                );
                traffic::line(self.copy_stats_frames as f64);
                crate::copystat::log(std::mem::take(&mut self.copy_stats_frames) as f64);
                for (why, n) in drops.iter().take(40) {
                    tracing::info!(
                        "dropped {:.1}/frame without a host pipeline: {why}",
                        *n as f64 / frames
                    );
                }
            }
        }
        if self.caption.is_none() {
            // The window's own text, read without a message.
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(caption) = &self.caption else { return };
        // With frame generation showing more frames than are rendered, both rates.
        let text = match crate::streamline::shown_per_frame() {
            1 => format!(" | VIctory-NVIDIA {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame"),
            per => format!(" | VIctory-NVIDIA {fps:.0} fps (frame gen {:.0} fps) {ms:.1} ms/frame {draws:.0} draws/frame", fps * f64::from(per)),
        };
        let mut text: Vec<u16> = caption.iter().copied().chain(text.encode_utf16()).collect();
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

impl Host {
    /// Shows `texture`, which is in `state` (a host state) and stays in it,
    /// as frame `frame` (saved if captures are on). `None` if nothing was
    /// shown; else, in diagnostics builds, whether the frame was black.
    #[allow(dead_code)]
    pub(crate) fn present(&self, texture: &ID3D12Resource, state: u32, frame: u64) -> Option<bool> {
        self.present_planes(texture, state, None, frame, false)
    }

    /// Shows `texture`, optionally alpha-compositing a second `overlay` plane
    /// over it (Series S two-plane presentation), and returns them to their states.
    /// The planes' colour spaces are not known on this way in
    /// ([`Host::present_planes_with`] takes them).
    /// `video` is the movie class decided at the title's Present; it
    /// travels through composer fallbacks and frame generation unchanged.
    pub(crate) fn present_planes(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        overlay: Option<(&ID3D12Resource, u32)>,
        frame: u64,
        video: bool,
    ) -> Option<bool> {
        self.present_placed(texture, state, overlay, [crate::compose::Placement::WHOLE; 2], [crate::hdr::UNKNOWN_SPACE; 2], frame, video)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn present_vulkan_native(
        &self,
        res_id: usize,
        overlay_res_id: usize,
        base_rect: [f32; 4],
        over_rect: [f32; 4],
        width: u32,
        height: u32,
        frame: u64,
    ) -> bool {
        static NATIVE_HWND: OnceLock<Option<(isize, bool)>> = OnceLock::new();
        let Some((hwnd_raw, own_window)) = *NATIVE_HWND.get_or_init(|| {
            if let Some((hwnd, how)) = title_window() {
                tracing::info!(
                    hwnd = format_args!("{:#x}", hwnd.0 as usize),
                    how = ?how,
                    "[victory-vulkan] native VulkanSwapchain targeting title window"
                );
                Some((hwnd.0 as isize, false))
            } else {
                make_window(width.max(64), height.max(64))
                    .ok()
                    .map(|h| (h.0 as isize, true))
            }
        }) else {
            return false;
        };
        if own_window {
            let mut msg = MSG::default();
            // SAFETY: pumping messages for the window owned by this thread.
            unsafe {
                while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                    let _ = TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
        }
        crate::vulkan_bridge::present_native_frame(
            hwnd_raw as *mut std::ffi::c_void,
            width,
            height,
            res_id,
            overlay_res_id,
            base_rect,
            over_rect,
            frame,
        )
    }

    /// [`Host::present_planes`] with each plane's source rectangle and place
    /// on the screen (`placement`: the base plane's, the overlay's). A base
    /// plane shown whole with no overlay is copied as it is; anything else
    /// is drawn by the composer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn present_placed(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        overlay: Option<(&ID3D12Resource, u32)>,
        placement: [crate::compose::Placement; 2],
        spaces: [u32; 2],
        frame: u64,
        video: bool,
    ) -> Option<bool> {
        crate::vulkan_bridge::on_frame_presented(frame);
        self.present_planes_at(texture, state, overlay, placement, spaces, frame, video)
    }

    /// [`Host::present_planes`] with the colour space the title gave each
    /// plane (`spaces`: the console's value for the base plane and the
    /// overlay, or `hdr::UNKNOWN_SPACE`). They only matter with `VICTORY_HDR`:
    /// then the swap chain is HDR10 and every plane but a single one that is
    /// already PQ goes through the composer. How a plane is read follows the
    /// word the title states for it, and for a plane without one what the
    /// title was told about HDR (`hdr::title`, `hdr::plane_space`). Saved
    /// frames are written in that mode too: this call tells `capture`
    /// whether what it read back is PQ (a frame composed for the HDR10
    /// output, or the title's own plane read as PQ), and `capture` brings
    /// 10-bit frames to 8-bit by it; the black-frame probe reads 10-bit
    /// planes by the same word.
    ///
    /// Whether the swap chain is HDR10 is its own answer (`hdr::output_hdr10`,
    /// `hdr::set_swap_chain`), not what was meant at start. When it is not
    /// and the title, told HDR, presents an HDR plane, the composer converts
    /// the picture down into an 8-bit chain. When the chain answers otherwise
    /// than this call decided, the call starts over once from the answer.
    pub(crate) fn present_planes_with(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        overlay: Option<(&ID3D12Resource, u32)>,
        spaces: [u32; 2],
        frame: u64,
        video: bool,
    ) -> Option<bool> {
        self.present_placed(texture, state, overlay, [crate::compose::Placement::WHOLE; 2], spaces, frame, video)
    }

    /// [`Host::present_placed`]'s work: the planes placed, in their colour
    /// spaces ([`Host::present_planes_with`] says how those are read).
    #[allow(clippy::too_many_arguments)]
    fn present_planes_at(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        overlay: Option<(&ID3D12Resource, u32)>,
        placement: [crate::compose::Placement; 2],
        spaces: [u32; 2],
        frame: u64,
        video: bool,
    ) -> Option<bool> {
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        // SAFETY: a live overlay resource.
        let over_desc = overlay.map(|(over, _)| unsafe { over.GetDesc() });
        let planes = overlay.and_then(|(over, over_state)| {
            Some((
                over,
                D3D12_RESOURCE_STATES(over_state as i32),
                crate::compose::view(&desc)?,
                crate::compose::view(over_desc.as_ref()?)?,
            ))
        });
        let over_format = over_desc.as_ref().map_or(desc.Format, |d| d.Format);
        // decided before the log line below, so that line can say how each
        // plane was read as well as what the title stated for it
        let told_hdr = crate::hdr::title().is_some();
        let base_space = crate::hdr::plane_space(spaces[0], desc.Format, told_hdr);
        let over_space = crate::hdr::plane_space(spaces[1], over_format, told_hdr);
        if crate::hdr::asked() {
            crate::hdr::note_planes(
                1 + overlay.is_some() as u32,
                spaces,
                [desc.Format, over_format],
                [base_space, over_space],
            );
        }
        // The title's own layout is noted above; the swapped call notes the
        // swapped layout as its own entry. The title, told HDR, presents its SDR
        // interface first and its HDR10 scene second; the scene goes to the
        // bottom. The call starts over once with the planes (and their places and
        // words) swapped, and the swapped order is never swapped again. The swap
        // chain then takes the scene plane's size, so the interface is resampled
        // to it.
        if let Some((over, over_state)) = overlay {
            if told_hdr && crate::hdr::scene_second(base_space, over_space) {
                static SAID: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    tracing::info!(
                        first_space = spaces[0],
                        second_space = spaces[1],
                        first_format = desc.Format.0,
                        second_format = over_format.0,
                        "HDR: the title presents its SDR interface first and its HDR scene second; the scene goes to the bottom"
                    );
                }
                return self.present_planes_at(
                    over,
                    over_state,
                    Some((texture, state)),
                    [placement[1], placement[0]],
                    [spaces[1], spaces[0]],
                    frame,
                    video,
                );
            }
        }
        // HDR output (`VICTORY_HDR`, off by default), decided for each present
        // from the one live fact, whether the swap chain is HDR10:
        // - it is: the swap chain is R10G10B10A2 whatever the planes are, and
        //   anything that is not a single plane already in PQ is converted by
        //   the composer;
        // - it is not, though the title was told HDR and presents an HDR
        //   plane (the chain refused HDR10, or `VICTORY_HDR_OUTPUT=sdr`): the
        //   composer converts the picture down into an 8-bit chain, so PQ
        //   codes are never shown as SDR;
        // - anything else is a run without HDR, every path of it untouched.
        let hdr_plane = |space| matches!(space, crate::hdr::Space::Pq2020 | crate::hdr::Space::Linear709);
        let out = if crate::hdr::output_hdr10() {
            Some(crate::hdr::Out::Pq)
        } else if told_hdr && (hdr_plane(base_space) || (overlay.is_some() && hdr_plane(over_space))) {
            Some(crate::hdr::Out::Sdr)
        } else {
            None
        };
        // what this call wants the swap chain to be; the chain may answer otherwise below
        let want_hdr10 = out == Some(crate::hdr::Out::Pq);
        let hdr_compose = match out {
            Some(crate::hdr::Out::Pq) => !(overlay.is_none() && crate::hdr::passthrough(base_space, desc.Format)),
            Some(crate::hdr::Out::Sdr) => true,
            None => false,
        };
        // The base plane's view when it is converted alone (no overlay).
        // (also when only the overlay's view failed: the title's frame still shows)
        // Upstream's too: a base plane shown in part or placed elsewhere
        // (`placement`), or one the swap chain cannot take as it is (a
        // sampleable R11G11B10_FLOAT or R9G9B9E5).
        let alone = hdr_compose || !placement[0].is_whole(desc.Width, desc.Height) || swap_format(desc.Format).is_none();
        let single = if alone && planes.is_none() {
            crate::compose::view(&desc)
        } else {
            None
        };
        if hdr_compose && planes.is_none() && single.is_none() {
            // a plain copy of an unrelated format into the HDR10 buffer would be invalid
            // (and on the way down a plain copy would show the title's HDR codes as SDR)
            static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    format = desc.Format.0,
                    overlay_format = over_format.0,
                    out = ?out,
                    "HDR10 output cannot convert these planes; nothing shown"
                );
            }
            return None;
        }
        // (overlay if any, base view, overlay view): what the composer is given.
        let compose_in = match planes {
            Some((over, over_state, base_fmt, over_fmt)) => Some((Some((over, over_state)), base_fmt, over_fmt)),
            None => single.map(|base_fmt| (None, base_fmt, base_fmt)),
        };
        let format = if want_hdr10 {
            DXGI_FORMAT_R10G10B10A2_UNORM
        } else if out.is_some() || planes.is_some() {
            // (the way down from HDR writes 8-bit as two blended planes do)
            DXGI_FORMAT_R8G8B8A8_UNORM
        } else if single.is_some() {
            // The scene's own format; half floats for one the chain cannot take.
            swap_format(desc.Format).unwrap_or(DXGI_FORMAT_R16G16B16A16_FLOAT)
        } else {
            let Some(format) = swap_format(desc.Format) else {
                tracing::warn!(format = desc.Format.0, "cannot present this format");
                return None;
            };
            format
        };
        let (width, height) = (desc.Width as u32, desc.Height);
        let mut presentation = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        let Presentation { presenter, retry } = &mut *presentation;
        // `VICTORY_PRESENT_REBIND=1` (off by default, read once): a chain that stands on a window
        // that is not the title's, while the title's is shown, at two looks of the present watch
        // one second apart, is let go and made again for the title's window by the code below
        // (at most twice a run, never a FidelityFX chain). A second chain through Streamline's
        // proxy in one run has not been run in this fork: if the proxy refuses it, frame
        // generation is off for the rest of the run, as at a first chain it refuses.
        // Presents sent ahead hold back buffers, and frame generation is off as before ResizeBuffers.
        let mut rebinding = None;
        if crate::asked_for!("VICTORY_PRESENT_REBIND")
            && REBINDS.load(Ordering::Relaxed) < 2
            && presenter.as_mut().is_some_and(|p| p.watch.rebind_due())
        {
            settle_now(WHY_SYNC);
            crate::streamline::resizing();
            crate::streamline::fsr::resizing();
            if let Some(old) = presenter.take() {
                let (hwnd, class, ours) = old.watch.chain_window();
                rebinding = Some((hwnd, class));
                drop(old);
                // the window the layer made for itself has nothing to show any more
                if ours {
                    // SAFETY: a plain call on a window handle; it answers for one that is gone.
                    let _ = unsafe { ShowWindowAsync(HWND(hwnd as *mut _), SW_HIDE) };
                }
            }
        }
        if presenter.is_none() {
            *presenter = match retry.attempt(Instant::now(), || self.presenter(width, height, format, want_hdr10))? {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, width, height, format = format.0, "no swap chain");
                    return None;
                }
            };
            if let (Some((old, class)), Some(p)) = (rebinding, presenter.as_ref()) {
                let n = REBINDS.fetch_add(1, Ordering::Relaxed) + 1;
                tracing::info!(
                    "present watch: the swap chain is made again for the title's window {new:#x}, was on {old:#x} class={class} (VICTORY_PRESENT_REBIND=1), {n} of 2",
                    new = p.hwnd.0 as usize
                );
            }
            // The swap chain has the last word. When the new chain refused
            // HDR10 (latched for the run, so this happens once), the frame is
            // decided again from its answer and goes down the SDR way: PQ is
            // never written into a chain that is shown as SDR. The same when
            // the first look at the window's display changed the output
            // (`hdr::Follow`: the window is on another display than the
            // start's probe read).
            if crate::hdr::asked() && crate::hdr::output_hdr10() != want_hdr10 {
                drop(presentation);
                return self.present_placed(texture, state, overlay, placement, spaces, frame, video);
            }
        }
        let state_u32 = state;
        let p = presenter.as_mut()?;
        // HDR output follows the display the window is on (`hdr::Follow`):
        // a counter on most presents, a look at the window's monitor on
        // every 32nd. When the output must change (Windows HDR switched for
        // that display, the window moved), it is set (out of HDR10 at once,
        // while the buffers are still what they were; into it at once only
        // on 10-bit buffers) and the frame is decided again from it, so a
        // change of format goes through the change of buffers below.
        if crate::hdr::asked()
            && let Some(hdr10) = p.follow.check(p.hwnd)
        {
            // presents sent ahead run before the colour space changes under them
            settle_now(WHY_SYNC);
            crate::hdr::follow_output(&p.swap_chain, p.format, hdr10);
            drop(presentation);
            return self.present_placed(texture, state_u32, overlay, placement, spaces, frame, video);
        }
        if compose_in.is_some() && p.composer.as_ref().is_none_or(|c| c.format() != format) {
            let made = if composer_aside_on() {
                let Some(made) = composer_aside(format) else {
                    drop(presentation);
                    return self.present_planes(texture, state_u32, None, frame, video);
                };
                made
            } else {
                crate::compose::Composer::new(self, format).map_err(|e| e.to_string())
            };
            match made {
                Ok(c) => p.composer = Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "two-plane composer not made; showing base plane only");
                    // The mutex goes back first: the fallback present locks it again.
                    drop(presentation);
                    // a lone plane that must be converted has no plainer way to be shown
                    if overlay.is_none() {
                        return None;
                    }
                    return self.present_placed(texture, state_u32, None, [crate::compose::Placement::WHOLE; 2], spaces, frame, video);
                }
            }
        }
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            settle_now(WHY_SYNC);
            // Out of HDR10 before the buffers change: G2084 is not a colour
            // space for an 8-bit buffer, and what ResizeBuffers does with it
            // then is not documented. Only a chain that was put in HDR10 is
            // touched (`hdr::set_swap_chain`). One that will not leave is
            // still HDR10, and the frame is decided again as PQ.
            if crate::hdr::asked() && !want_hdr10 && crate::hdr::set_swap_chain(&p.swap_chain, false) {
                drop(presentation);
                return self.present_placed(texture, state_u32, overlay, placement, spaces, frame, video);
            }
            crate::streamline::resizing();
            crate::streamline::fsr::resizing();
            let resized = retry.attempt(Instant::now(), || {
                // SAFETY: no back buffer is held; every submission was waited for.
                unsafe {
                    p.swap_chain
                        .ResizeBuffers(BUFFERS, width, height, format, chain_flags(p.tearing))
                }
            })?;
            match resized {
                Ok(()) => {
                    if p.format != format {
                        p.composer = None;
                    }
                    (p.width, p.height, p.format) = (width, height, format);
                    p.watch.resized();
                    // a format change may reset the colour space on some drivers (a guess); setting it again is cheap.
                    // into HDR10 only after the buffers are 10-bit, as on the way out it is before they are 8-bit
                    let hdr10 = want_hdr10 && crate::hdr::set_swap_chain(&p.swap_chain, true);
                    tracing::info!(
                        width,
                        height,
                        format = format.0,
                        frame,
                        "the swap chain's buffers were made again for another size or format"
                    );
                    self.log_video_memory("right after the swap chain's buffers were made again");
                    // refused on buffers made again (as at the making of the chain above): decided again, as SDR
                    if hdr10 != want_hdr10 {
                        drop(presentation);
                        return self.present_placed(texture, state_u32, overlay, placement, spaces, frame, video);
                    }
                }
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain not resized");
                    return None;
                }
            }
        }
        if compose_in.is_some() && p.composer.is_none() {
            match crate::compose::Composer::new(self, format) {
                Ok(c) => p.composer = Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "two-plane composer not made after resize; showing base plane only");
                    // The mutex goes back first: the fallback present locks it again.
                    drop(presentation);
                    if overlay.is_none() {
                        return None;
                    }
                    return self.present_placed(texture, state_u32, None, [crate::compose::Placement::WHOLE; 2], spaces, frame, video);
                }
            }
        }
        let state = D3D12_RESOURCE_STATES(state_u32 as i32);
        // SAFETY: our swap chain, list and live source texture(s).
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Sent ahead ([`late_free_present`]) unless the frame is to be
            // read back at once (a saved or listed frame): then a list of
            // its own, one whose last flight has finished or a new one.
            #[cfg(feature = "diagnostics")]
            let read_now = (crate::capture::wanted(frame) && !crate::capture::ahead()) || crate::capture::listed(frame);
            #[cfg(not(feature = "diagnostics"))]
            let read_now = false;
            #[cfg(test)]
            let read_now = read_now || present_seen::wanted();
            // A screenshot the title asked for (`crate::screenshot`) is read
            // back at once too.
            let shot = crate::screenshot::take();
            let read_now = read_now || shot.is_some();
            let slot = if late_free_present() && !read_now {
                let finished = FINISHED.load(Ordering::Acquire);
                p.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                    let list = self.new_list().ok()?;
                    list.close();
                    p.ahead.push((list, 0));
                    Some(p.ahead.len() - 1)
                })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            copy.keep(texture);
            let list = &copy.list;
            // One bit for each way the picture is put together that has been
            // said, so a run that changes its way (the intro's SDR plane, then
            // the title's HDR one) says each once. One load a frame after that.
            static SAID_OUTPUT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
            let first_time = |bit: u8| {
                SAID_OUTPUT.load(Ordering::Relaxed) & bit == 0 && SAID_OUTPUT.fetch_or(bit, Ordering::Relaxed) & bit == 0
            };
            // With the HDR output converting this frame and frame generation
            // on the chain: the scene without the interface, converted as the
            // back buffer is (`ConvertedHudless`), recorded with the composite.
            let mut converted_hudless: Option<ID3D12Resource> = None;
            let composed = if let Some((over_in, base_fmt, over_fmt)) = compose_in {
                if let Some((over, _)) = over_in {
                    copy.keep(over);
                }
                if let Some(composer) = p.composer.as_mut() {
                    let mut pre = Vec::with_capacity(3);
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        pre.push(transition(texture, state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE));
                    }
                    if let Some((over, over_state)) = over_in {
                        if over_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                            pre.push(transition(over, over_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE));
                        }
                    }
                    pre.push(transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET));
                    crate::barstat::rb(list, &pre);
                    let compose_slot = slot.map_or(0, |i| i + 1);
                    if let Err(err) = composer.record(
                        self,
                        compose_slot,
                        list,
                        (texture, base_fmt, placement[0]),
                        over_in.map(|(over, _)| (over, over_fmt, placement[1])),
                        &back,
                        (width, height),
                        out.map(|out| crate::hdr::Compose {
                            base: base_space,
                            over: over_space,
                            over_on: over_in.is_some(),
                            paper_nits: crate::hdr::paper_white_nits(),
                            out,
                        }),
                    ) {
                        copy.close();
                        drop(back);
                        // The mutex goes back first: the fallback present locks it again.
                        drop(presentation);
                        tracing::warn!(%err, "could not record display composite; presenting the base plane");
                        if overlay.is_none() {
                            return None;
                        }
                        return self.present_placed(texture, state_u32, None, [crate::compose::Placement::WHOLE; 2], spaces, frame, video);
                    }
                    let (bit, line) = match (out, over_in.is_some()) {
                        (Some(crate::hdr::Out::Sdr), _) => {
                            (4, "display output: converting the title's HDR picture to SDR (the output is not HDR10)")
                        }
                        (Some(crate::hdr::Out::Pq), false) => (1, "display output: converting one plane to HDR10"),
                        _ => (2, "display output: compositing two planes (overlay active)"),
                    };
                    if first_time(bit) {
                        tracing::info!(
                            frame,
                            width,
                            height,
                            hdr = want_hdr10,
                            out = ?out,
                            base_format = base_fmt.0,
                            overlay_format = over_fmt.0,
                            ?placement,
                            "{line}"
                        );
                    }
                    // Frame generation's colour without the interface, in the
                    // back buffer's colour space: the same conversion, no
                    // interface plane. Series S: the scene plane, still in
                    // the pixel shader resource state here. Series X: the
                    // copy taken in front of the interface composite (a
                    // copy's destination between frames), when one is asked
                    // for and was taken. Only while frame generation is on
                    // (F1 can switch it off with the chain still ready): the
                    // presents give it to frame generation only then, and it
                    // is a second full-size composite each frame.
                    if hdr_compose
                        && crate::streamline::framegen_live()
                        && let Some(compose) = out.map(|out| crate::hdr::Compose {
                            base: base_space,
                            over: over_space,
                            over_on: false,
                            paper_nits: crate::hdr::paper_white_nits(),
                            out,
                        })
                    {
                        // (the value the presents read below for this same frame)
                        let framegen_on = crate::streamline::framegen_wanted() != 0;
                        // (`index`: the back buffer this frame is composed into)
                        converted_hudless = if over_in.is_some() && framegen_on {
                            p.converted_hudless.record(
                                self,
                                compose_slot,
                                list,
                                index,
                                (texture, base_fmt),
                                (width, height),
                                format,
                                compose,
                            )
                        } else if crate::streamline::hudless_wanted()
                            && let Some(scene) = crate::streamline::hudless_for(texture)
                            // (taken off the list even while frame generation is
                            // off, as the presents do without HDR, so the first
                            // frame with it on never gets an older copy)
                            && framegen_on
                        {
                            // The copy is made in the swap chain's family of the
                            // presented format (`swap_format`), which folds _SRGB
                            // into plain UNORM and the 16-bit UNORM/UINT/SNORM
                            // planes into half floats. `compose` holds the space
                            // the plane's own view gives (an _SRGB view is read
                            // already linear), so the copy is only converted when
                            // its view is that same view; otherwise its bits would
                            // be decoded in a space they are not in and frame
                            // generation would take the whole picture for interface.
                            let view = crate::compose::view(&scene.GetDesc()).filter(|&view| {
                                let same = view == base_fmt;
                                if !same {
                                    static WARNED: std::sync::atomic::AtomicBool =
                                        std::sync::atomic::AtomicBool::new(false);
                                    if !WARNED.swap(true, Ordering::Relaxed) {
                                        tracing::warn!(
                                            plane_view = base_fmt.0,
                                            copy_view = view.0,
                                            "HDR: the copy without the interface is not in the plane's view format; frame generation is given no colour without the interface"
                                        );
                                    }
                                }
                                same
                            });
                            view.and_then(|view| {
                                copy.keep(&scene);
                                list.ResourceBarrier(&[transition(
                                    &scene,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                                )]);
                                let made = p.converted_hudless.record(
                                    self,
                                    compose_slot,
                                    list,
                                    index,
                                    (&scene, view),
                                    (width, height),
                                    format,
                                    compose,
                                );
                                list.ResourceBarrier(&[transition(
                                    &scene,
                                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                )]);
                                made
                            })
                        } else {
                            None
                        };
                        if let Some(made) = &converted_hudless {
                            copy.keep(made);
                        }
                    }
                    let mut post = Vec::with_capacity(3);
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        post.push(transition(texture, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, state));
                    }
                    if let Some((over, over_state)) = over_in {
                        if over_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                            post.push(transition(over, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, over_state));
                        }
                    }
                    post.push(transition(
                        &back,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ));
                    crate::barstat::rb(list, &post);
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !composed {
                let mut pre = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    pre.push(transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE));
                }
                pre.push(transition(
                    &back,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ));
                crate::barstat::rb(list, &pre);
                list.CopyResource(&back, texture);
                // an HDR10 chain and nothing converted: the one plane is PQ in a 10-bit format already
                if want_hdr10 && !hdr_compose && first_time(8) {
                    tracing::info!(
                        frame,
                        width,
                        height,
                        format = desc.Format.0,
                        "display output: the title's HDR10 plane is copied untouched"
                    );
                }
            }
            // What a read back holds, for `capture`: the back buffer of a
            // frame composed for the HDR10 output is PQ; otherwise the
            // title's own plane is read, PQ when it was read as PQ above.
            #[cfg(feature = "diagnostics")]
            let base_pq = base_space == crate::hdr::Space::Pq2020;
            #[cfg(feature = "diagnostics")]
            let capture_pq = if composed { out == Some(crate::hdr::Out::Pq) } else { base_pq };
            // (`read_now`: asked once per frame; a `now` file landing between two asks
            // must not send a read-back of a list that was sent ahead.)
            #[cfg(feature = "diagnostics")]
            let capture = read_now
                .then(|| {
                    if composed {
                        crate::barstat::rb(&list, &[transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        )]);
                        let res = crate::capture::read_back(&self.device, list, &back);
                        crate::barstat::rb(&list, &[transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )]);
                        res
                    } else {
                        crate::capture::read_back(&self.device, list, texture)
                    }
                })
                .flatten();
            // The black-frame probe reads the title's base plane. A frame the
            // composer converted alone (the HDR output, no overlay) is probed
            // too: the plane went back to its own state after the composite,
            // so it is put in the copy-source state for the probe and back.
            // Two planes blended stay unprobed, as does a present sent ahead.
            // What is shown: the composed back buffer, or the texture just
            // copied into it whole.
            let shot = shot.and_then(|path| {
                let read = if composed {
                    list.ResourceBarrier(&[transition(
                        &back,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    let read = crate::screenshot::read_back(&self.device, list, &back, 0);
                    list.ResourceBarrier(&[transition(
                        &back,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                    read
                } else {
                    crate::screenshot::read_back(&self.device, list, texture, 0)
                };
                if read.is_none() {
                    tracing::warn!("screenshot not taken: no read-back buffer");
                }
                read.map(|(buffer, footprint)| (path, buffer, footprint))
            });
            #[cfg(feature = "diagnostics")]
            let probe = if slot.is_some() || (composed && overlay.is_some()) {
                None
            } else if composed {
                let moved = state != D3D12_RESOURCE_STATE_COPY_SOURCE;
                if moved {
                    list.ResourceBarrier(&[transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                }
                let probed = crate::capture::probe(&self.device, list, texture);
                if moved {
                    list.ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state)]);
                }
                probed
            } else {
                crate::capture::probe(&self.device, list, texture)
            };
            #[cfg(feature = "diagnostics")]
            let watched = if composed {
                None
            } else {
                crate::popwatch::take(&self.device, list, texture)
            };
            #[cfg(test)]
            present_seen::read(&self.device, list, &back);
            // The picture check (`present_watch`) reads its grid of pixels before our panel,
            // notice, advisor and menu go in: their opaque boxes would hide the title's frame.
            p.watch.sample_grid(self, copy, &back, (width, height), format, frame);
            p.panel.draw(self, copy, &back, (width, height), format);
            p.notice.draw(self, copy, &back, (width, height), format);
            p.advisor.draw(self, copy, &back, (width, height), format, p.notice.showing());
            let counter = p.menu.draw(self, copy, &back, (width, height), format);
            // The counter's row of the same check, after the menu drew it.
            p.watch.sample_row(copy, &back, (width, height), format, counter);
            // After the menu: it says how high the frame-rate line in the corner is.
            p.stages.draw(self, copy, &back, (width, height), format);
            #[cfg(not(feature = "diagnostics"))]
            let _ = frame;
            if composed {
                crate::barstat::rb(list, &[transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                )]);
            } else {
                let mut post = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    post.push(transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state));
                }
                post.push(transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                ));
                crate::barstat::rb(list, &post);
            }
            // The back buffer holds what the composer made of the title's
            // planes for the HDR output (converted, or blended in PQ, or
            // brought down to SDR): neither plane is in the back buffer's
            // colour space then. Known before the list closes, so that both
            // kinds of frame generation leave out the colour without the
            // interface on such a frame.
            let hdr_blend = composed && hdr_compose;
            // Sampled-slot bitmask readback + GPU clear (once every SWEEP_EVERY frames).
            let sampled_copied = crate::sampled::on_present(self, list, frame);
            // FSR 3 frame generation: this frame's prepare dispatch, last in
            // the list before the Present (its own descriptor heaps). `video`
            // is the class decided at this title present, not one sampled
            // again here or by the async present worker.
            crate::streamline::fsr::before_present(
                &self.device,
                &p.swap_chain,
                list,
                [width, height],
                format,
                (texture, state_u32),
                composed && overlay.is_some(),
                hdr_blend,
                converted_hudless
                    .as_ref()
                    .map(|t| (t, ConvertedHudless::STATE.0 as u32)),
                video,
            );
            copy.close();
            let flown = match slot {
                Some(i) => {
                    let flown = self.execute_own(copy);
                    p.ahead[i].1 = flown;
                    flown
                }
                None => {
                    self.execute(&[copy]);
                    0
                }
            };
            if sampled_copied {
                crate::sampled::sent(flown, frame);
            }
            #[cfg(feature = "diagnostics")]
            if let Some(taken) = watched {
                crate::popwatch::sent(taken, flown, frame);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = flown;
            p.watch.sent(flown);
            // The list was run and waited for (`read_now`): the rows are there.
            if let Some((path, buffer, footprint)) = shot {
                crate::screenshot::save(path, &buffer, &footprint);
            }
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = capture {
                if slot.is_some() {
                    crate::capture::save_after(frame, buffer, footprint, flown, capture_pq);
                } else {
                    crate::capture::save_read_back(frame, &buffer, &footprint, capture_pq);
                }
            }
            #[cfg(feature = "diagnostics")]
            crate::replay::record::present(texture, state);
            let mut showing = crate::timeline::span("the host's Present");
            // Frame generation: the frame's markers, constants and tags.
            // Planes we converted or blended are not in the back buffer's
            // colour space, so they must not be tagged (the guide wants the
            // hudless and interface tags in the same space as the back buffer).
            // (the same holds on the way down: the back buffer is SDR and the
            // title's planes are HDR.) `hdr_blend` was decided above, before
            // FidelityFX's configuration went into the list. (Said once frame
            // generation is on, when the chain has it: while F1 has it off
            // nothing is converted for it, and the line would say so for good.)
            if hdr_blend && !(crate::streamline::framegen_live() && crate::streamline::framegen_wanted() == 0) {
                static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    tracing::info!(
                        "{}",
                        match (want_hdr10, converted_hudless.is_some()) {
                            (true, true) => "HDR10 output converts or blends the planes: frame generation is given the scene without the interface converted the same way",
                            (false, true) => "the SDR output converts the title's HDR planes: frame generation is given the scene without the interface converted the same way",
                            (true, false) => "HDR10 output converts or blends the planes: frame generation reads the composed frame, without the interface tagged",
                            (false, false) => "the SDR output converts the title's HDR planes: frame generation reads the composed frame, without the interface tagged",
                        }
                    );
                }
            }
            let presenting = crate::streamline::present_begins(
                frame,
                crate::streamline::Planes {
                    base: (texture, state_u32),
                    overlay: overlay.filter(|_| composed && !hdr_blend),
                    size: [width, height],
                    // what the swap chain's buffers are made as (24, R10G10B10A2, for HDR10)
                    back_format: format,
                    hdr_blend,
                    converted_hudless: converted_hudless
                        .as_ref()
                        .map(|t| (t, ConvertedHudless::STATE.0 as u32)),
                },
                video,
            );
            // The copy into the back buffer went to the send thread
            // (`VICTORY_SEND_THREAD=1`): Present puts work on the same queue,
            // so it waits until that copy is on the queue. Otherwise the
            // present goes first and the copy then writes a buffer the
            // compositor already holds, and the device is removed
            // (0x887A002B). Streamline's frame generation proxy hid this by
            // presenting on its own queue; DLSS alone or no DLSS did not.
            send_thread::wait_idle();
            crate::frame_bound::send_idle();
            let called = crate::streamline::present_called(&presenting);
            let shown = p.swap_chain.Present(0, if p.presents_tearing { DXGI_PRESENT_ALLOW_TEARING } else { DXGI_PRESENT(0) });
            let mut retry = None;
            if shown.is_err() && p.presents_tearing {
                // A white window on an RTX 5070 at 1440p (2026-11-28): presents that may tear
                // were not shown. The rest of the run presents at the next refresh.
                tracing::warn!(code = %shown, frame, "a present shown at once was refused; presenting at the next refresh for the rest of the run");
                p.presents_tearing = false;
                retry = Some(p.swap_chain.Present(0, DXGI_PRESENT(0)).0);
            } else if shown.is_err() && !p.present_refused {
                p.present_refused = true;
                tracing::warn!(code = %shown, frame, "a present was refused (logged once)");
            }
            crate::streamline::present_returned(called);
            crate::streamline::present_ends(presenting);
            crate::streamline::fsr::presented(&p.swap_chain, frame);
            showing.next("the frame meter");
            let second = p.meter.line_due();
            p.panel.frame(second);
            p.watch.presented(shown.0, retry, frame);
            p.watch.frame(&p.swap_chain, frame, second);
            p.advisor.frame();
            p.menu.frame();
            // Pull this frame's card batch into the totals first (presenting thread, as the
            // meter did): the readout below then sees it before the line can swap it out.
            crate::cardmeter::collect();
            // Before the meter: its frame-rate line may empty the counters read here.
            p.stages.frame();
            p.meter.frame(p.hwnd, shown.0, retry);
            showing.end();
            #[cfg(feature = "diagnostics")]
            let black = probe.is_some_and(|(b, probed)| crate::capture::black(&b, probed, base_pq));
            crate::sampled::wake_pending();
            #[cfg(feature = "diagnostics")]
            return Some(black);
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    /// Lets the swap chain and what presents with it go, once everything
    /// sent has run (`victory upscaler-check`: before Streamline is shut
    /// down; nothing presents afterwards).
    pub(crate) fn drop_presenter(&self) {
        if crate::vulkan_bridge::bypass_d3d12() {
            crate::vulkan_bridge::wait_for_completions();
        }
        settle_now(WHY_SYNC);
        *self.presenter.lock().unwrap_or_else(|e| e.into_inner()) = Presentation::default();
    }

    /// DXGI's own present counters for the live swap chain (`victory
    /// upscaler-check --validate-framegen`): `GetLastPresentCount`, and
    /// `GetFrameStatistics`' present and refresh counts when DXGI has them.
    /// Through Streamline's proxy these are the native swap chain's, so they
    /// include presents frame generation made, unlike the SDK's own count.
    pub(crate) fn present_counts(&self) -> Option<(u32, Option<(u32, u32)>)> {
        let presentation = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        let p = presentation.presenter.as_ref()?;
        // SAFETY: plain queries on our live swap chain.
        unsafe {
            let last = p.swap_chain.GetLastPresentCount().ok()?;
            let mut stats = DXGI_FRAME_STATISTICS::default();
            let frame = p.swap_chain.GetFrameStatistics(&mut stats).ok().map(|()| (stats.PresentCount, stats.PresentRefreshCount));
            Some((last, frame))
        }
    }

    /// Whether the window we present to is the foreground window. DLSS
    /// Frame Generation makes no frames while it is not ("DLSS-G disabled:
    /// window not focused" in Streamline's log), with status 0.
    pub(crate) fn present_window_focused(&self) -> Option<bool> {
        let presentation = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        let hwnd = presentation.presenter.as_ref()?.hwnd;
        // SAFETY: a plain query.
        Some(unsafe { GetForegroundWindow() } == hwnd)
    }

    /// The foreground window's process id and class, and ours, for the FG
    /// probe's report of where focus went.
    pub(crate) fn foreground_owner(&self) -> String {
        let ours = self.presenter.lock().unwrap_or_else(|e| e.into_inner()).presenter.as_ref().map(|p| p.hwnd);
        // SAFETY: plain queries; the buffer outlives the call.
        unsafe {
            let front = GetForegroundWindow();
            let mut pid = 0;
            GetWindowThreadProcessId(front, Some(&mut pid));
            let mut class = [0u16; 128];
            let n = GetClassNameW(front, &mut class).max(0) as usize;
            format!(
                "foreground={front:?} pid={pid} class={} ours={ours:?} our_pid={}",
                String::from_utf16_lossy(&class[..n]),
                std::process::id()
            )
        }
    }

    /// Brings the window we present to to the foreground (`victory
    /// upscaler-check --validate-framegen` only). Windows grants this only
    /// to a process allowed the foreground (started from the foreground
    /// window, or after the user's input); otherwise the taskbar button
    /// flashes and the user clicks the window. Says whether it is in front.
    pub(crate) fn focus_present_window(&self) -> Option<bool> {
        let hwnd = self.presenter.lock().unwrap_or_else(|e| e.into_inner()).presenter.as_ref()?.hwnd;
        // SAFETY: plain calls on our own live window.
        unsafe {
            if IsIconic(hwnd).as_bool() {
                let _ = ShowWindow(hwnd, SW_RESTORE);
            }
            let _ = SetForegroundWindow(hwnd);
            Some(GetForegroundWindow() == hwnd)
        }
    }

    /// Makes the window's swap chain. `hdr10` is whether the caller wants it
    /// in HDR10; whether it is afterwards is the chain's answer, which the
    /// caller reads from `hdr::output_hdr10`.
    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
        hdr10: bool,
    ) -> windows::core::Result<Presenter> {
        let (hwnd, picked) = match title_window() {
            Some((hwnd, how)) => (hwnd, Some(how)),
            None => (window(width, height)?, None),
        };
        self.log_video_memory("right before the swap chain is made");
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let tearing = tearing(&factory);
            tracing::info!(tearing, "swap chain: frames shown as soon as presented (VICTORY_TEARING=0: at the next refresh)");
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: chain_flags(tearing).0 as u32,
                ..Default::default()
            };
            // FSR 3 frame generation (where DLSS Frame Generation does not
            // run): FidelityFX's frame interpolation swap chain.
            let fsr = crate::streamline::fsr::swap_chain(&factory, &self.device, &self.queue, hwnd, &desc);
            // With frame generation, through Streamline's factory proxy and
            // on its queue proxy: the swap chain is its proxy.
            let proxied = if fsr.is_some() { None } else { crate::streamline::swap_chain_factory(&factory) }.map(|(proxy, queue)| {
                proxy
                    .CreateSwapChainForHwnd(&queue, hwnd, &desc, None, None)
                    .and_then(|s| s.cast::<IDXGISwapChain3>())
            });
            // (whether the chain below is Streamline's proxy, which takes Alt+Enter off itself)
            let streamline_chain = matches!(proxied, Some(Ok(_)));
            // (what the watch calls the chain)
            let chain_kind = if fsr.is_some() {
                "FidelityFX"
            } else if streamline_chain {
                "Streamline proxy"
            } else {
                "plain"
            };
            let swap_chain = if let Some(swap_chain) = fsr { swap_chain } else { match proxied {
                Some(Ok(swap_chain)) => {
                    crate::streamline::swap_chain_made(true, None);
                    swap_chain
                }
                Some(Err(e)) => {
                    crate::streamline::swap_chain_made(false, Some(&e));
                    factory.CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?.cast::<IDXGISwapChain3>()?
                }
                // (`VICTORY_STREAMLINE_PRESENT=1`, DLSS without frame
                // generation: Streamline's proxy of it, for its present hook.)
                None => crate::streamline::present_hooked(
                    factory.CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?.cast::<IDXGISwapChain3>()?,
                ),
            } };
            no_alt_enter(&swap_chain, hwnd);
            // Full screen here is a borderless window, which is also the mode
            // HDR10 is right in on a flip-model chain; exclusive full screen is
            // never entered. With the HDR output asked for (`VICTORY_HDR`),
            // DXGI's own Alt+Enter would enter it on the plain and FidelityFX
            // chains too, with no change of buffers after it, so it is not
            // taken for this window on those either (the Streamline chain's
            // arm above does the same for its own reason). Without the switch
            // those chains keep DXGI's Alt+Enter as they always had it.
            if !streamline_chain
                && crate::hdr::asked()
                && let Ok(parent) = swap_chain.GetParent::<IDXGIFactory1>()
            {
                let _ = parent.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
            }
            // HDR output (`VICTORY_HDR`): colour space and metadata for the
            // chain just made when HDR10 is wanted; when it is not, the call
            // only notes that this chain is SDR (a new chain is never touched
            // on the way out). Its answer is the output's state from here on.
            let mut follow = crate::hdr::Follow::new();
            if crate::hdr::asked() {
                crate::hdr::set_swap_chain(&swap_chain, hdr10);
                // The first look at the display the window is on, before the
                // notice says what the output is: the start's probe read the
                // (0,0) display before this window existed. A change is set
                // here as in a present, and the caller then decides its frame
                // again from it (as after a refusal).
                if let Some(hdr10) = follow.check(hwnd) {
                    crate::hdr::follow_output(&swap_chain, format, hdr10);
                }
            }
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(width, height, format = format.0, "presenting to a window");
            crate::vulkan_bridge::on_window_ready(hwnd.0, width, height);
            self.log_video_memory("right after the swap chain is made");
            let watch = present_watch::Watch::new(&swap_chain, hwnd, picked, chain_kind);
            Ok(Presenter {
                swap_chain,
                width,
                height,
                format,
                copy,
                ahead: Vec::new(),
                hwnd,
                meter: Meter::new(),
                composer: None,
                panel: panel::Panel::new(),
                notice: panel::Notice::new(),
                advisor: panel::Advisor::new(),
                menu: menu::Menu::new(),
                stages: stage_times::Readout::new(),
                follow,
                converted_hudless: ConvertedHudless::default(),
                tearing,
                presents_tearing: tearing,
                present_refused: false,
                watch,
            })
        }
    }
}

/// The system's own Alt+Enter (a switch to exclusive full screen) is not
/// taken for `hwnd`, whichever way its swap chain was made: it hangs the
/// FidelityFX frame interpolation swap chain, and Streamline wants frame
/// generation off across a windowed/full-screen change (guide, 12.0). Our
/// window procedure turns Alt+Enter into borderless full screen instead.
/// `MakeWindowAssociation` goes to the factory that made the swap chain
/// (its parent), after the swap chain exists.
fn no_alt_enter(swap_chain: &IDXGISwapChain3, hwnd: HWND) {
    // SAFETY: the live swap chain's own parent factory.
    unsafe {
        match swap_chain.GetParent::<IDXGIFactory1>() {
            Ok(parent) => {
                if let Err(e) = parent.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER) {
                    tracing::warn!(error = %e, "MakeWindowAssociation(NO_ALT_ENTER) failed");
                }
            }
            Err(e) => tracing::warn!(error = %e, "swap chain has no parent factory; Alt+Enter not taken from DXGI"),
        }
    }
}

/// The property our hook of the title's window procedure puts on the
/// windows the title makes (`TITLE_PROC` in `victory_hle::modules::lifecycle`).
const TITLE_HOOK: PCWSTR = w!("victory.wndproc");

/// A top-level window of this process, as [`title_window`] finds it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Candidate {
    hwnd: usize,
    /// Carries [`TITLE_HOOK`]: a window the title made.
    hooked: bool,
    visible: bool,
    /// Its client area is not empty.
    sized: bool,
    /// Its client area is at least 320 by 200, the size lifecycle's `fit` takes for the title's own window.
    main: bool,
    /// A console's window (`PseudoConsoleWindow`, `ConsoleWindowClass`) or lifecycle's backdrop
    /// (`VictoryBackdrop`): never a window to present to. Their names are repeated in
    /// [`FOREIGN_CLASSES`] as `TITLE_HOOK` repeats `TITLE_PROC` (victory-gpu cannot name victory-hle).
    foreign: bool,
}

/// How [`pick_title_window`] came to its window, for the log.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Picked {
    /// A window the title made, shown.
    Titles,
    /// A window the title made that is not shown yet (the hook marks it inside its creation, a
    /// moment before the title shows it: a present in that gap must not take another window).
    TitlesNotShown,
    /// No window of the title's: the first visible one with a client area that is no console's or backdrop.
    FirstSized,
}

/// Which of `candidates` (in z-order, topmost first) is the title's: the one our hook marked and
/// that is shown, else one marked that is large enough to be the title's own and not shown yet,
/// else the first visible one with a client area that no console or backdrop owns. Pure, for testing.
fn pick_title_window(candidates: &[Candidate]) -> Option<(usize, Picked)> {
    let first = |want: &dyn Fn(&Candidate) -> bool| candidates.iter().find(|c| want(c)).map(|c| c.hwnd);
    first(&|c| c.hooked && c.visible)
        .map(|h| (h, Picked::Titles))
        .or_else(|| first(&|c| c.hooked && c.main).map(|h| (h, Picked::TitlesNotShown)))
        .or_else(|| first(&|c| c.visible && c.sized && !c.foreign).map(|h| (h, Picked::FirstSized)))
}

/// The class names of the windows that are never the title's ([`Candidate::foreign`]).
const FOREIGN_CLASSES: [&str; 3] = ["PseudoConsoleWindow", "ConsoleWindowClass", "VictoryBackdrop"];

/// A top-level window of this process: the one the title made, if it made one. Not simply the
/// first visible one: started under a pseudoconsole (from Windows Terminal, or by a process that
/// has one), this process also owns a visible `PseudoConsoleWindow` of 0x0 pixels. When that one
/// was above the title's window in z-order, the swap chain was made for it, and the title's
/// window stayed white with no frame ever shown. Visibility is no part of being the title's: the
/// hook marks the window inside its creation, before the title shows it.
fn title_window() -> Option<(HWND, Picked)> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId() {
                let mut area = RECT::default();
                let (width, height) = if GetClientRect(hwnd, &mut area).is_ok() {
                    (area.right - area.left, area.bottom - area.top)
                } else {
                    (0, 0)
                };
                let hooked = !GetPropW(hwnd, TITLE_HOOK).0.is_null();
                let mut class = [0u16; 64];
                let length = GetClassNameW(hwnd, &mut class).max(0) as usize;
                let class = String::from_utf16_lossy(&class[..length.min(class.len())]);
                (*(found.0 as *mut Vec<Candidate>)).push(Candidate {
                    hwnd: hwnd.0 as usize,
                    hooked,
                    visible: IsWindowVisible(hwnd).as_bool(),
                    sized: width > 0 && height > 0,
                    main: width >= 320 && height >= 200,
                    foreign: FOREIGN_CLASSES.contains(&class.as_str()),
                });
            }
        }
        true.into()
    }
    let mut found: Vec<Candidate> = Vec::new();
    // SAFETY: the callback only adds to `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    let picked = pick_title_window(&found);
    if !found.iter().any(|c| c.hooked) {
        tracing::info!(
            windows = found.len(),
            "no window of the title's among ours: presenting to the first with a client area, if any"
        );
    }
    picked.map(|(hwnd, how)| (HWND(hwnd as *mut _), how))
}

/// Tests: what a present put into the back buffer, read back before the
/// panel, notice and menu are drawn over it.
#[cfg(test)]
mod present_seen {
    use super::*;

    type Seen = Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>;

    thread_local! {
        /// `Some` while a test's present is to be read back.
        static SEEN: std::cell::RefCell<Option<Seen>> = const { std::cell::RefCell::new(None) };
    }

    pub(super) fn wanted() -> bool {
        SEEN.with_borrow(Option::is_some)
    }

    /// Records a copy of `back` (in the copy-dest state, and left in it)
    /// into a readback buffer, if a test asked for one.
    pub(super) fn read(device: &ID3D12Device, list: &ID3D12GraphicsCommandList, back: &ID3D12Resource) {
        if !wanted() {
            return;
        }
        // SAFETY: an open list; our live back buffer in the copy-dest state;
        // outputs for its one subresource.
        let seen = unsafe {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut total = 0;
            device.GetCopyableFootprints(&back.GetDesc(), 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total));
            let mut buffer: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_READBACK,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: total,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut buffer,
                )
                .ok()
                .and(buffer)
                .map(|buffer| {
                    list.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    list.CopyTextureRegion(
                        &D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&buffer),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                        },
                        0,
                        0,
                        0,
                        &D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(back),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                        },
                        None,
                    );
                    list.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
                    (buffer, footprint)
                })
        };
        SEEN.set(Some(seen));
    }

    /// [`Host::present`], and the back buffer as the present left it.
    pub(super) fn present(host: &Host, texture: &ID3D12Resource, state: u32, frame: u64) -> (Option<bool>, Seen) {
        SEEN.set(Some(None));
        let shown = host.present(texture, state, frame);
        (shown, SEEN.take().flatten())
    }
}

#[cfg(test)]
mod packed_present_tests {
    use super::*;

    /// A single plane in a sampleable packed RGB format no swap chain has
    /// (R11G11B10_FLOAT, R9G9B9E5_SHAREDEXP) is shown, beside an RGBA8
    /// control, across swap chain format changes. Every channel and
    /// quadrant is checked, values above one included.
    #[test]
    fn packed_float_single_planes_are_presented() {
        let Some(host) = host() else {
            eprintln!("skipping packed-float present: no D3D12 device");
            return;
        };
        // SAFETY: plain adapter queries.
        let on_warp = unsafe {
            let own = host.device.GetAdapterLuid();
            warp_adapter()
                .and_then(|a| a.GetDesc())
                .is_ok_and(|d| (d.AdapterLuid.LowPart, d.AdapterLuid.HighPart) == (own.LowPart, own.HighPart))
        };
        eprintln!("host device on {}", if on_warp { "WARP" } else { "a hardware adapter" });
        const SIDE: u32 = 32;
        const BLACK: u32 = 0;
        const RGB9E5_EXPONENT: u32 = 18 << 27;
        // Four quadrants: (0.5, 2, 4), (4, 0.5, 2), (2, 4, 0.5), and black.
        // R11G11B10 has a five-bit exponent biased by 15; its 11-bit
        // channels have six fraction bits and its 10-bit channel five.
        let r11 = |r: u32, g: u32, b: u32| (r << 6) | (g << 17) | (b << 27);
        let rgb9e5 = |r: u32, g: u32, b: u32| r | (g << 9) | (b << 18) | RGB9E5_EXPONENT;
        // The FP16 swap chain's halves, alpha one.
        let expected: [[u16; 4]; 4] = [
            [0x3800, 0x4000, 0x4400, 0x3c00],
            [0x4400, 0x3800, 0x4000, 0x3c00],
            [0x4000, 0x4400, 0x3800, 0x3c00],
            [0x0000, 0x0000, 0x0000, 0x3c00],
        ];
        let quadrant = |x, y| usize::from(x >= SIDE / 2) + 2 * usize::from(y >= SIDE / 2);
        let list = host.new_list().unwrap();
        let upload = |format, quadrants: [u32; 4]| {
            let pitch = D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
            let (upload, data) = host.upload_buffer(u64::from(pitch * SIDE)).unwrap();
            let mut texture: Option<ID3D12Resource> = None;
            // SAFETY: a mapped upload buffer of pitch * SIDE bytes; a valid
            // single-mip texture; an open list; live resources.
            unsafe {
                for y in 0..SIDE {
                    for x in 0..SIDE {
                        data.add((y * pitch + x * 4) as usize)
                            .cast::<u32>()
                            .write_unaligned(quadrants[quadrant(x, y)]);
                    }
                }
                host.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: u64::from(SIDE),
                            Height: SIDE,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: format,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            // Shader-resource use is allowed (no DENY flag).
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut texture,
                    )
                    .unwrap();
                let texture = texture.unwrap();
                list.list.CopyTextureRegion(
                    &D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                    },
                    0,
                    0,
                    0,
                    &D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&upload),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: 0,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                    Format: format,
                                    Width: SIDE,
                                    Height: SIDE,
                                    Depth: 1,
                                    RowPitch: pitch,
                                },
                            },
                        },
                    },
                    None,
                );
                (texture, upload)
            }
        };
        let (rgba8, rgba8_upload) = upload(DXGI_FORMAT_R8G8B8A8_UNORM, [0xff00_00ff; 4]);
        let (r11g11b10, r11_upload) = upload(
            DXGI_FORMAT_R11G11B10_FLOAT,
            [r11(14, 16, 17), r11(17, 14, 16), r11(16, 17, 14), BLACK],
        );
        let (rgb9e5_plane, rgb9e5_upload) = upload(
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            [rgb9e5(32, 128, 256), rgb9e5(256, 32, 128), rgb9e5(128, 256, 32), BLACK],
        );
        list.close();
        host.execute(&[&list]);
        drop((rgba8_upload, r11_upload, rgb9e5_upload));

        let state = D3D12_RESOURCE_STATE_COPY_DEST.0 as u32;
        let mut checked = 0;
        for (frame, (name, texture, output_format)) in [
            ("R8G8B8A8_UNORM", &rgba8, DXGI_FORMAT_R8G8B8A8_UNORM),
            ("R11G11B10_FLOAT", &r11g11b10, DXGI_FORMAT_R16G16B16A16_FLOAT),
            ("R9G9B9E5_SHAREDEXP", &rgb9e5_plane, DXGI_FORMAT_R16G16B16A16_FLOAT),
            ("R8G8B8A8_UNORM", &rgba8, DXGI_FORMAT_R8G8B8A8_UNORM),
            ("R9G9B9E5_SHAREDEXP", &rgb9e5_plane, DXGI_FORMAT_R16G16B16A16_FLOAT),
        ]
        .into_iter()
        .enumerate()
        {
            let (shown, seen) = present_seen::present(host, texture, state, 100 + frame as u64);
            eprintln!("frame {frame} ({name}): presented {shown:?}, read back {}", seen.is_some());
            assert!(shown.is_some(), "frame {frame} ({name}) was not presented");
            let (buffer, footprint) =
                seen.unwrap_or_else(|| panic!("frame {frame} ({name}): nothing reached the back buffer"));
            let layout = footprint.Footprint;
            assert_eq!(
                (layout.Width, layout.Height, layout.Format),
                (SIDE, SIDE, output_format),
                "frame {frame} ({name}): the back buffer's size and format"
            );
            let mut pixels = Vec::with_capacity((SIDE * SIDE) as usize);
            let mut mapped = std::ptr::null_mut();
            // SAFETY: the present's list has run; the footprint gives the row
            // pitch and offset of the RGBA8 or RGBA16F image in the buffer.
            unsafe {
                buffer.Map(0, None, Some(&mut mapped)).unwrap();
                let start = mapped.cast::<u8>().add(footprint.Offset as usize);
                for y in 0..SIDE {
                    let row = start.add((y * layout.RowPitch) as usize);
                    for x in 0..SIDE as usize {
                        pixels.push(if output_format == DXGI_FORMAT_R16G16B16A16_FLOAT {
                            row.cast::<[u16; 4]>().add(x).read_unaligned()
                        } else {
                            row.cast::<[u8; 4]>().add(x).read().map(u16::from)
                        });
                    }
                }
                buffer.Unmap(0, None);
            }
            for (i, pixel) in pixels.into_iter().enumerate() {
                let (x, y) = (i as u32 % SIDE, i as u32 / SIDE);
                let reference = if output_format == DXGI_FORMAT_R16G16B16A16_FLOAT {
                    expected[quadrant(x, y)]
                } else {
                    [255, 0, 0, 255]
                };
                assert_eq!(pixel, reference, "frame {frame} ({name}) at ({x}, {y})");
                checked += 1;
            }
        }
        eprintln!("checked {checked} RGBA8 or FP16 pixels across five swap chain frames");
    }
}

#[cfg(test)]
mod title_window_tests {
    use super::{Candidate, Picked, pick_title_window};

    /// A shown window of ours: `hooked` is the title's, `sized` has a client area (a large one).
    fn window(hwnd: usize, hooked: bool, sized: bool) -> Candidate {
        Candidate { hwnd, hooked, visible: true, sized, main: sized, foreign: false }
    }

    /// A window of the title's that is made but not shown yet.
    fn hidden(hwnd: usize, main: bool) -> Candidate {
        Candidate { hwnd, hooked: true, visible: false, sized: main, main, foreign: false }
    }

    /// A console's window or the backdrop: shown, never a window to present to.
    fn foreign(hwnd: usize, sized: bool) -> Candidate {
        Candidate { hwnd, hooked: false, visible: true, sized, main: sized, foreign: true }
    }

    fn pick(found: &[Candidate]) -> Option<usize> {
        pick_title_window(found).map(|(hwnd, _)| hwnd)
    }

    /// A pseudoconsole's 0x0 window above the title's in z-order.
    #[test]
    fn the_titles_window_wins_over_a_pseudo_console_above_it() {
        let found = [window(1, false, false), window(2, true, true)];
        assert_eq!(pick_title_window(&found), Some((2, Picked::Titles)));
    }

    #[test]
    fn the_titles_window_counts_even_while_its_client_area_is_empty() {
        let found = [window(1, false, true), window(2, true, false)];
        assert_eq!(pick(&found), Some(2));
    }

    #[test]
    fn without_one_of_the_titles_the_first_with_a_client_area() {
        let found = [window(1, false, false), window(2, false, true), window(3, false, true)];
        assert_eq!(pick_title_window(&found), Some((2, Picked::FirstSized)));
    }

    #[test]
    fn a_pseudo_console_alone_is_no_window_to_present_to() {
        assert_eq!(pick(&[window(1, false, false)]), None);
        assert_eq!(pick(&[]), None);
    }

    /// The hook marks the window inside its creation, a moment before the title shows it.
    #[test]
    fn a_marked_window_not_shown_yet_wins_over_a_visible_backdrop() {
        let found = [foreign(1, true), hidden(2, true)];
        assert_eq!(pick_title_window(&found), Some((2, Picked::TitlesNotShown)));
        // and over any other window of ours with a client area
        let found = [window(1, false, true), hidden(2, true)];
        assert_eq!(pick_title_window(&found), Some((2, Picked::TitlesNotShown)));
    }

    #[test]
    fn a_marked_window_not_shown_and_empty_does_not_win() {
        assert_eq!(pick(&[hidden(1, false)]), None);
        // the fallback then takes a real window of ours, not the console's
        let found = [hidden(1, false), foreign(2, false), window(3, false, true)];
        assert_eq!(pick_title_window(&found), Some((3, Picked::FirstSized)));
    }

    #[test]
    fn a_console_window_and_a_backdrop_are_never_the_fallback() {
        assert_eq!(pick(&[foreign(1, true)]), None);
        assert_eq!(pick(&[foreign(1, true), foreign(2, true)]), None);
        let found = [foreign(1, true), window(2, false, true)];
        assert_eq!(pick(&found), Some(2));
    }

    /// A pseudoconsole above the title's window loses whether the title's is shown or not.
    #[test]
    fn a_pseudo_console_above_the_titles_window_loses_shown_or_hidden() {
        let console = foreign(1, false);
        assert_eq!(pick_title_window(&[console, window(2, true, true)]), Some((2, Picked::Titles)));
        assert_eq!(pick_title_window(&[console, hidden(2, true)]), Some((2, Picked::TitlesNotShown)));
    }
}

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    /// How long between sweeps made behind flights ([`late_free_present`]).
    /// Each settles everything in the air first, and that frame took 36 to
    /// 82 ms instead of ~31 on an RTX 5070 Ti: at every 1.5 s, the 0.7
    /// frames a second over 50 ms that made the prison stutter; without
    /// sweeps, none. So while memory is not pressed they come every
    /// `VICTORY_SWEEP_EVERY_MS` (15,000 by default; 1,500 as before), and
    /// every 1.5 s while it is: the PC's memory under the residency
    /// thresholds ([`crate::residency::pressured`]) or the card's use (less
    /// the texture pool's free part) at the line textures are made up to
    /// ([`crate::resource::room_line`]): textures are held back for room
    /// then, and the sweep is what lets idle ones go (at 97% of the budget
    /// instead, ~150,000 slots were held back a 5 s line for a minute of the
    /// cutscene). Looked at twice a second.
    fn sweep_every_ms(&self) -> u64 {
        const PRESSED_MS: u64 = 1500;
        static EVERY: OnceLock<u64> = OnceLock::new();
        let every = *EVERY.get_or_init(|| {
            std::env::var("VICTORY_SWEEP_EVERY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(15_000)
        });
        if every <= PRESSED_MS {
            return every;
        }
        static LOOKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static PRESSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
        let now = now_ms();
        if now >= LOOKED.load(Ordering::Relaxed) + 500 {
            LOOKED.store(now, Ordering::Relaxed);
            crate::residency::refresh();
            // The card past the line textures are made up to: textures are
            // held back for room, and it is the sweep that lets idle ones go.
            // Asked as the texture pass asks it (`crate::resource::room`,
            // with what is kept for render targets and buffer copies): by
            // the card's use alone it said "not pressed" for seconds at a
            // time while every pass held new textures back (a cutscene:
            // thousands of slots a second held, served up to 32 s after
            // their write, sweeps every 15 s meanwhile).
            // `VICTORY_SWEEP_PRESS_BY_ROOM=0`: by the use alone, as before.
            static BY_ROOM: OnceLock<bool> = OnceLock::new();
            let by_room = *BY_ROOM.get_or_init(|| std::env::var_os("VICTORY_SWEEP_PRESS_BY_ROOM").is_none_or(|v| v != "0"));
            let memory = self.video_memory();
            let card = if by_room {
                !crate::resource::room(memory)
            } else {
                memory.is_none_or(|[budget, used, ..]| {
                    used.saturating_sub(crate::pool::texture_room()) >= crate::resource::room_line(budget)
                })
            };
            let pressed = crate::residency::pressured() || card;
            if PRESSED.swap(pressed, Ordering::Relaxed) != pressed {
                tracing::info!(pressed, every_ms = if pressed { PRESSED_MS } else { every }, "sweeps behind flights");
            }
        }
        if PRESSED.load(Ordering::Relaxed) { PRESSED_MS } else { every }
    }

    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in runs 179 to 185, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::info!(
                "the system changed the budget of the card's memory from {} MB to {} MB (frame {}); at the last look {} MB of the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        // (`VICTORY_VRAM_BUDGET_MB`: no more than that is taken as the budget)
        let budget = vram_budget_cap().map_or(own.Budget, |cap| own.Budget.min(cap));
        Some([budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [m.Budget, m.CurrentUsage, m.AvailableForReservation, m.CurrentReservation]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::info!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved (the layer reserves none)",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer to fetch `total` bytes into: the usual size (16 MiB steps)
    /// while the PC has room, smaller ones when host memory pressure
    /// is on or the system turns it down, and one more try of the
    /// least after a moment (the card retires what it holds meanwhile).
    /// `None` only when not even the least fits: the caller skips the fetch
    /// (`crate::fetchmem::skipped`). The buffer, its mapping and its size.
    fn fetch_buffer(&self, total: u64) -> Option<(ID3D12Resource, usize, u64)> {
        crate::fetchmem::buffer(
            total,
            crate::residency::pressured(),
            |size| self.shared_buffer(size),
            || std::thread::sleep(std::time::Duration::from_millis(5)),
        )
        .map(|((buffer, data), size)| (buffer, data as usize, size))
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // (one made ahead, if it is of that size and one is in store: `crate::ahead`)
        if size == crate::ahead::SIZE
            && let Some(made) = crate::ahead::shared()
        {
            return Some(made);
        }
        self.shared_buffer_now(size)
    }

    /// [`Host::shared_buffer`], made now.
    pub(crate) fn shared_buffer_now(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // (cut from a block, if it is small enough: `crate::pool::cpu_buffer`)
        if let Some(cut) = crate::pool::cpu_buffer(&self.device, crate::pool::CpuBuffer::Shared, size) {
            return Some(cut);
        }
        self.shared_buffer_own(size)
    }

    /// [`Host::shared_buffer_now`] as an allocation of its own. Not made above the
    /// ceiling of the PC's memory the card may use ([`over_the_ceiling`]); refused
    /// for want of memory (`0x8007000E`) it is asked again once after the spares are
    /// freed, as an upload buffer is ([`Host::upload_buffer`]).
    pub(crate) fn shared_buffer_own(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        if over_the_ceiling(size) {
            return None;
        }
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let (made, _) = make_or_free_and_retry(|| self.make_shared_buffer(size), free_all_spares);
        match made {
            Ok(made) => Some(made),
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }

    /// [`Host::shared_buffer_own`]'s one try.
    fn make_shared_buffer(&self, size: u64) -> windows::core::Result<(ID3D12Resource, *mut u8)> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    buffer_not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    buffer_resident(&self.device, b)?;
                    buffer_mapped(&self.device)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::book::made(b, || "a shared buffer".into());
        }
        made?;
        Ok((buffer.ok_or_else(windows::core::Error::empty)?, data.cast()))
    }

    /// Whether buffers can lie in the card's memory and be mapped by the CPU
    /// (`D3D12_HEAP_TYPE_GPU_UPLOAD`: a resizable BAR, and a system and driver
    /// that offer it); logged once.
    pub(crate) fn mapped_card_memory(&self) -> bool {
        static THERE: OnceLock<bool> = OnceLock::new();
        *THERE.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS16,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.GPUUploadHeapSupported.as_bool();
            tracing::info!(supported, "card memory the CPU maps");
            supported
        })
    }

    /// A buffer in the card's own memory that the CPU maps, shaders read and
    /// (with `written`) may write. The CPU should only write it: a read of the
    /// mapping crosses the bus a few bytes at a time.
    pub(crate) fn mapped_card_buffer(&self, size: u64, written: bool) -> Option<(ID3D12Resource, *mut u8)> {
        if !self.mapped_card_memory() {
            return None;
        }
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if written {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    buffer_not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    buffer_resident(&self.device, b)?;
                    hot(&self.device, b);
                    buffer_mapped(&self.device)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no buffer in card memory the CPU maps");
                None
            }
        }
    }

    /// Non-blocking check whether the main direct-queue fence has reached `value`.
    pub(crate) fn fence_reached(&self, value: u64) -> bool {
        if value == 0 {
            return true;
        }
        // SAFETY: `self.fence` lives as long as `Host`.
        let completed = unsafe { self.fence.GetCompletedValue() };
        completed != u64::MAX && completed >= value
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state.
    pub(crate) fn uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        // (one made ahead, if title buffers already want card copies and one is in store)
        if size == crate::ahead::SIZE
            && let Some(made) = crate::ahead::card_if_ready()
        {
            return Some(made);
        }
        self.uav_buffer_now(size)
    }

    /// [`Host::uav_buffer`], made now.
    pub(crate) fn uav_buffer_now(&self, size: u64) -> Option<ID3D12Resource> {
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                buffer_not_resident(),
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        #[cfg(feature = "diagnostics")]
        if let Some(b) = &buffer {
            crate::book::made(b, || "an unordered access buffer".into());
        }
        let made = made.and_then(|()| match &buffer {
            Some(b) if wait_resident_buffers() => resident_soon(&self.device, b, true),
            _ => buffer_mapped(&self.device),
        });
        if made.is_ok()
            && let Some(b) = &buffer
        {
            hot(&self.device, b);
        }
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "no unordered-access buffer");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `VICTORY_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = runs;
        String::new()
    }
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`: diagnostics builds with
/// device-removed data on).
/// For a list that stopped at command `done`: what the indirect executions
/// there ran, from the one before it to the next barrier (four at most), and
/// what the heap slots their user data names hold now.
#[cfg(feature = "diagnostics")]
fn indirects_around(history: &[D3D12_AUTO_BREADCRUMB_OP], done: usize, all: &indirects::Shared) -> String {
    let indirect = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT;
    let all = all.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    let mut shown = 0;
    let mesh = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH;
    for (at, op) in history.iter().enumerate().skip(done.saturating_sub(1)) {
        if shown == 4 || (at > done && *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER) {
            break;
        }
        if !indirect(op) && !mesh(op) {
            continue;
        }
        shown += 1;
        let direct = mesh(op);
        let nth = if direct { indirects::before(history, at, mesh) } else { indirects::before(history, at, indirect) };
        let Some((what, words)) = all.nth(nth, direct) else {
            continue;
        };
        text.push_str(&format!("; command {at} ran {what}"));
        for (word, slot, what) in crate::descriptor::host::describe_slots(words) {
            text.push_str(&format!(", word {word} slot {slot}: {what}"));
        }
    }
    text
}

fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th (run 41).
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

struct DefragCounter {
    gpu: ID3D12Resource,
    upload: ID3D12Resource,
    readback: ID3D12Resource,
    va: u64,
    /// The zeroing copy has been recorded on some list.
    armed: bool,
}

static DEFRAG_COUNTER: Mutex<Option<DefragCounter>> = Mutex::new(None);

fn defrag_buffer(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a 16-byte buffer. The caller keeps it.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 16,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            },
            state,
            None,
            &mut made,
        )?;
    }
    made.ok_or_else(windows::core::Error::empty)
}

/// 人脸重定位会合计数的 GPU 缓冲区；第一次绑定前先在当前列表里清零。
/// The face-relocation counter buffer. The first list to bind it copies zeros
/// in before the dispatch, on that same list.
pub(crate) fn bind_defrag_counter(list: &ID3D12GraphicsCommandList) -> Option<u64> {
    let host = host()?;
    let mut slot = DEFRAG_COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_none() {
        let gpu = defrag_buffer(
            &host.device,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .ok()?;
        let upload = defrag_buffer(
            &host.device,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .ok()?;
        let readback = defrag_buffer(
            &host.device,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .ok()?;
        // SAFETY: the upload mapping covers the 16 bytes just created.
        unsafe {
            let mut data = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut data)).ok()?;
            std::ptr::write_bytes(data, 0, 16);
            upload.Unmap(0, None);
        }
        let va = unsafe { gpu.GetGPUVirtualAddress() };
        *slot = Some(DefragCounter { gpu, upload, readback, va, armed: false });
    }
    let counter = slot.as_mut()?;
    if !counter.armed {
        // SAFETY: the list is open and records this before the dispatch that adds.
        unsafe {
            list.CopyBufferRegion(&counter.gpu, 0, &counter.upload, 0, 16);
            crate::barstat::rb(list, &[transition(
                &counter.gpu,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        counter.armed = true;
    }
    Some(counter.va)
}

/// Reads the face-relocation counters after the queue has finished what it
/// already submitted, and logs them with the host's dispatch counts.
pub fn log_defrag_counters() {
    let (dispatches, groups, indirect) = crate::draw::defrag_counts();
    let sites = victory_shader::emit::defrag_meet_sites();
    let (lds_reads, lds_writes) = victory_shader::emit::defrag_lds_sites();
    let Some(host) = host() else {
        tracing::info!(
            dispatches,
            groups,
            indirect,
            sites,
            lds_reads,
            lds_writes,
            "CS_DefragHeap_ComputeRelocations counters, no device to read the waits"
        );
        return;
    };
    let read = host.read_defrag_counters();
    let (meetings, polls, atomics) = read.unwrap_or((0, 0, 0));
    let per_group = if groups == 0 { 0.0 } else { meetings as f64 / groups as f64 };
    let per_meet = if meetings == 0 { 0.0 } else { polls as f64 / meetings as f64 };
    tracing::info!(
        dispatches,
        groups,
        indirect,
        sites,
        lds_reads,
        lds_writes,
        meetings,
        wait_iterations = polls,
        wait_atomics = atomics,
        meetings_per_group = format!("{per_group:.2}"),
        iterations_per_meeting = format!("{per_meet:.2}"),
        "CS_DefragHeap_ComputeRelocations counters"
    );
}

impl Host {
    fn read_defrag_counters(&self) -> Option<(u64, u64, u64)> {
        let slot = DEFRAG_COUNTER.lock().unwrap_or_else(|e| e.into_inner());
        let counter = slot.as_ref()?;
        if !counter.armed {
            return Some((0, 0, 0));
        }
        // SAFETY: objects this process owns. The fence waits for the copy.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .ok()?;
            let list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .ok()?;
            crate::barstat::rb(&list, &[transition(
                &counter.gpu,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyBufferRegion(&counter.readback, 0, &counter.gpu, 0, 16);
            list.Close().ok()?;
            self.queue.ExecuteCommandLists(&[Some(list.cast().ok()?)]);
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            self.queue.Signal(&fence, 1).ok()?;
            if fence.GetCompletedValue() < 1 {
                let event = CreateEventW(None, false, false, None).ok()?;
                fence.SetEventOnCompletion(1, event).ok()?;
                WaitForSingleObject(event, INFINITE);
            }
            let mut data = std::ptr::null_mut();
            counter.readback.Map(0, None, Some(&mut data)).ok()?;
            let words = std::slice::from_raw_parts(data as *const u32, 4);
            let out = (u64::from(words[0]), u64::from(words[1]), u64::from(words[2]));
            counter.readback.Unmap(0, None);
            Some(out)
        }
    }
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Every translated shader indexes the descriptor heaps directly (Shader
/// Model 6.6). Windows 10's own Direct3D 12 refuses those root signature
/// flags ("Unsupported bit-flag set (root signature flags c00)"): no pipeline
/// could be made, and the title failed a few seconds later with nothing said
/// of why (RTX 2080 Ti and RTX 2070 reports, Windows 10, 2026-11-27). Said
/// plainly here, and the process ends.
fn require_direct_heaps(device: &ID3D12Device) {
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
    // SAFETY: the feature query writes the structure of the given size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut model).cast(), size_of_val(&model) as u32)
    };
    let model_ok = asked.is_ok() && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
    let root_ok = root_with_direct_heaps(device);
    if model_ok && root_ok {
        return;
    }
    let text = format!(
        "Error: this PC's Direct3D 12 cannot run the translated shaders: they need Shader Model 6.6 with directly indexed descriptor heaps (highest shader model here {:#x}; such a root signature was {}). Windows 10's built-in Direct3D 12 does not have it, Windows 11 does; a current graphics driver is needed too.",
        model.HighestShaderModel.0,
        if root_ok { "made" } else { "refused" }
    );
    tracing::error!("{text}");
    println!("{text}");
    std::process::exit(3);
}

fn root_with_direct_heaps(device: &ID3D12Device) -> bool {
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                ..Default::default()
            },
        },
    };
    // SAFETY: the description lives through the calls; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        if D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).is_err() {
            return false;
        }
        let Some(blob) = blob else { return false };
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature::<ID3D12RootSignature>(0, bytes).is_ok()
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        // `VICTORY_WINDOW_OFFSCREEN=1` (background test runs): off every
        // screen, no taskbar button, never activated, as the title's window
        // (`victory_hle`'s lifecycle module).
        let off = std::env::var_os("VICTORY_WINDOW_OFFSCREEN").is_some_and(|v| v == "1");
        let (ex, at) = if off {
            (WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, -32000)
        } else {
            (WINDOW_EX_STYLE(0), CW_USEDEFAULT)
        };
        CreateWindowExW(
            ex,
            CLASS,
            w!("VIctory"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            at,
            at,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod frame_times {
    use super::FrameTimes;

    /// Each interval the meter measured adds a length in tenths of a millisecond (rounded up),
    /// and the cap counts what it leaves out.
    #[test]
    fn each_interval_adds_a_length() {
        let mut times = FrameTimes::default();
        times.add(&[]);
        assert!(times.each.is_empty());
        times.add(&[2.0, 16.65, 0.04]);
        assert_eq!(times.each, [20, 167, 1]);
        times.each.resize(FrameTimes::MAX, 1);
        times.add(&[3.0]);
        assert_eq!((times.each.len(), times.lost), (FrameTimes::MAX, 1));
    }
}

#[cfg(test)]
mod trail {
    /// The trail keeps the newest things, and the report made when the
    /// host device is removed says them and the pipeline library's state
    /// (no card is asked for any of it).
    #[test]
    fn the_removal_report_says_the_newest_things_done() {
        for n in 0..super::TRAIL_MOST + 5 {
            super::trail(|| format!("thing {n} done"));
        }
        let text = super::removal_context();
        assert!(text.contains("the submitting thread was"));
        assert!(text.contains("pipeline library: no call running"));
        assert!(text.contains(&format!("thing {} done", super::TRAIL_MOST + 4)));
        assert!(!text.contains("thing 4 done"), "the oldest entries are dropped");
    }
}

#[cfg(test)]
mod spare {
    use super::{Spare, make_or_free_and_retry};

    /// Refused for want of memory, a buffer is asked again once memory was
    /// given back; not when none was, nor after another refusal (#944).
    #[test]
    fn an_out_of_memory_refusal_is_tried_again_once_memory_is_given_back() {
        use std::cell::Cell;
        use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
        use windows::core::{Error, HRESULT};
        let tries = Cell::new(0);
        // Refused, then made once 4 MiB went.
        let refused_once = || {
            tries.set(tries.get() + 1);
            if tries.get() == 1 { Err(Error::from(E_OUTOFMEMORY)) } else { Ok(7) }
        };
        let (made, freed) = make_or_free_and_retry(refused_once, || 4 << 20);
        assert_eq!((made.ok(), freed, tries.get()), (Some(7), 4 << 20, 2));
        // Refused, with nothing to give back: tried once.
        let refused = |code: HRESULT| {
            tries.set(tries.get() + 1);
            Err::<u32, _>(Error::from(code))
        };
        tries.set(0);
        let (made, freed) = make_or_free_and_retry(|| refused(E_OUTOFMEMORY), || 0);
        assert_eq!((made.map_err(|e| e.code()), freed, tries.get()), (Err(E_OUTOFMEMORY), 0, 1));
        // Another refusal: nothing is freed for it, and it is tried once.
        let asked_to_free = Cell::new(false);
        tries.set(0);
        let (made, freed) = make_or_free_and_retry(
            || refused(E_INVALIDARG),
            || {
                asked_to_free.set(true);
                1
            },
        );
        assert_eq!((made.map_err(|e| e.code()), freed, tries.get()), (Err(E_INVALIDARG), 0, 1));
        assert!(!asked_to_free.get());
    }

    fn legacy<T>(pool: &mut super::Spare<T>, most: u64) -> Vec<(T, u64)> {
        let mut out = Vec::new();
        while pool.bytes > most {
            let entry = pool.kept.remove(0);
            pool.bytes -= entry.1;
            out.push(entry);
        }
        pool.old = pool.old.saturating_sub(out.len());
        out
    }

    #[test]
    fn pressure_trim_preserves_eviction_order_and_old_prefix() {
        for n in 0..24 {
            for most in 0..80 {
                let make = || {
                    let mut p = super::Spare::new();
                    for i in 0..n { p.give(i, 1 << (i % 4), u64::MAX, false); }
                    p.old = n as usize / 2;
                    p
                };
                let (mut a, mut b) = (make(), make());
                assert_eq!(legacy(&mut a, most), b.trim_to(most));
                assert_eq!((a.bytes, a.old, a.kept), (b.bytes, b.old, b.kept));
            }
        }
    }

    #[test]
    #[ignore = "timing comparison of pressure-sweep bookkeeping, not driver release"]
    fn time_pressure_sweep() {
        for n in [64, 1024, 8192] {
            for most in [0, (n/4) << 16] {
                for optimized in [false, true] {
                    let mut timings = Vec::new();
                    for _ in 0..17 {
                        let mut p = super::Spare::new();
                        for i in 0..n { p.give([i;2], 1<<16, u64::MAX, false); }
                        let now = std::time::Instant::now();
                        let freed = if optimized {p.trim_to(most)} else {legacy(&mut p,most)};
                        std::hint::black_box((&freed,&p));
                        timings.push(now.elapsed().as_nanos());
                    }
                    timings.sort_unstable();
                    eprintln!("n={n} keep={most} optimized={optimized} median_ns={}", timings[8]);
                }
            }
        }
    }


    /// What [`Spare::give`] did not keep, by thing.
    fn things(out: Vec<(u32, u64)>) -> Vec<u32> {
        out.into_iter().map(|(t, _)| t).collect()
    }

    /// Kept things come back by size, the last given first, and nothing is
    /// kept past the limit (`VICTORY_SPARE_EVICT=0`: the one given back).
    #[test]
    fn kept_things_come_back_by_size_within_the_limit() {
        let mut spare: Spare<u32> = Spare::new();
        assert_eq!(spare.take(4), None);
        assert!(spare.give(1, 4, 10, false).is_empty());
        assert!(spare.give(2, 1, 10, false).is_empty());
        assert!(spare.give(3, 4, 10, false).is_empty());
        assert_eq!(spare.bytes, 9);
        // Past the limit: handed back, nothing changes.
        assert_eq!(things(spare.give(4, 4, 10, false)), vec![4]);
        assert_eq!(spare.bytes, 9);
        assert_eq!(spare.take(2), None, "no thing of that size");
        assert_eq!(spare.take(4), Some(3));
        assert_eq!(spare.take(4), Some(1));
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.take(1), Some(2));
        assert_eq!(spare.bytes, 0);
        assert!(spare.kept.is_empty());
    }

    /// A trim frees only what stayed kept through the whole window since the
    /// last one (memory stack by skornuta, skornuta/victory-memory-stack
    /// 57fb136, GPL-3.0).
    #[test]
    fn a_trim_frees_only_what_was_never_asked_for_since_the_last() {
        let mut spare: Spare<u32> = Spare::new();
        for (thing, size) in [(1, 4), (2, 4), (3, 4)] {
            assert!(spare.give(thing, size, 100, true).is_empty());
        }
        // The first trim knows no window yet: nothing goes.
        assert!(spare.trim().is_empty());
        assert_eq!(spare.bytes, 12);
        // One taken and given back: 8 bytes stayed kept all the while.
        assert_eq!(spare.take(4), Some(3));
        assert!(spare.give(3, 4, 100, true).is_empty());
        let gone = spare.trim();
        assert_eq!(gone.iter().map(|g| g.1).sum::<u64>(), 8);
        assert_eq!(gone.iter().map(|g| g.0).collect::<Vec<_>>(), vec![1, 2], "the oldest go");
        assert_eq!(spare.bytes, 4);
        assert_eq!(spare.take(4), Some(3));
    }

    /// A full pool keeps what was just given back and frees the things kept
    /// longest to make room, and only as many as needed.
    #[test]
    fn a_full_pool_frees_its_oldest_to_keep_the_one_given_back() {
        let mut spare: Spare<u32> = Spare::new();
        for thing in 1..=5 {
            assert!(spare.give(thing, 2, 10, true).is_empty());
        }
        assert_eq!(spare.bytes, 10);
        // 3 bytes over: the two oldest (4 bytes) go.
        assert_eq!(things(spare.give(6, 3, 10, true)), vec![1, 2]);
        assert_eq!(spare.bytes, 9);
        assert_eq!(spare.take(3), Some(6), "the one given back is kept");
        // A thing taken and given back is the newest again.
        assert_eq!(spare.take(2), Some(5));
        assert!(spare.give(5, 2, 10, true).is_empty());
        assert_eq!(spare.kept.iter().map(|k| k.0).collect::<Vec<_>>(), vec![3, 4, 5]);
        // 1 byte over a lower limit: only the oldest goes.
        assert_eq!(things(spare.give(7, 2, 7, true)), vec![3]);
        assert_eq!(spare.kept.iter().map(|k| k.0).collect::<Vec<_>>(), vec![4, 5, 7]);
        // Larger than the limit alone: not kept, and nothing else goes.
        assert_eq!(things(spare.give(8, 11, 10, true)), vec![8]);
        assert_eq!(spare.bytes, 6);
    }

    /// A 128 MiB pool full of 256 KiB chunks, then 4 MiB ones taken and given
    /// back. As before, none of the big ones is ever kept; with eviction
    /// every take after the first finds one.
    #[test]
    fn chunks_of_a_new_size_are_reused_at_capacity() {
        const KIB: u64 = 1 << 10;
        let (most, small, big) = (128 << 20, 256 * KIB, 4 << 20);
        for evict in [false, true] {
            let mut spare: Spare<u32> = Spare::new();
            for thing in 0..512 {
                assert!(spare.give(thing, small, most, evict).is_empty());
            }
            assert!(spare.trim().is_empty());
            let (mut hits, mut made) = (0, 1000);
            for _ in 0..64 {
                let chunk = match spare.take(big) {
                    Some(chunk) => {
                        hits += 1;
                        chunk
                    }
                    None => {
                        made += 1;
                        made
                    }
                };
                drop(spare.give(chunk, big, most, evict));
            }
            assert_eq!(hits, if evict { 63 } else { 0 }, "evict={evict}");
            assert!(spare.bytes <= most);
        }
    }

    /// One 4 MiB chunk into a full pool of 512 chunks of 256 KiB: the 16
    /// oldest go, 128 MiB stay kept, and the next trim frees the other 496
    /// (they were kept all the window) and leaves the new one to take.
    #[test]
    fn one_big_chunk_into_a_full_pool_and_the_trim_after_it() {
        const KIB: u64 = 1 << 10;
        let (most, small, big) = (128 << 20, 256 * KIB, 4 << 20);
        let mut spare: Spare<u32> = Spare::new();
        for thing in 0..512 {
            assert!(spare.give(thing, small, most, true).is_empty());
        }
        assert!(spare.trim().is_empty());
        assert_eq!(things(spare.give(9999, big, most, true)), (0..16).collect::<Vec<_>>());
        assert_eq!(spare.bytes, most);
        let gone = spare.trim();
        assert_eq!(gone.len(), 496);
        assert_eq!(gone.iter().map(|g| g.1).sum::<u64>(), 124 << 20);
        assert_eq!(spare.take(big), Some(9999));
        assert_eq!(spare.bytes, 0);
    }

    /// A small chunk kept at a trim, then a full pool's worth of big ones
    /// given back, then a small one. With eviction the old small chunk and a
    /// big one went, so nothing was kept all the window: the next trim frees
    /// nothing, and the small chunk just given back is there to take. A
    /// count of bytes (what the trim went by before) still held one small
    /// chunk's worth, and the trim freed the new one.
    #[test]
    fn a_trim_never_frees_what_was_given_back_since_the_last() {
        const KIB: u64 = 1 << 10;
        let (small, big) = (256 * KIB, 4 << 20);
        for (most, bigs) in [(1u64 << 30, 256u32), (128 << 20, 32)] {
            for evict in [true, false] {
                let mut spare: Spare<u32> = Spare::new();
                assert!(spare.give(0, small, most, evict).is_empty());
                assert!(spare.trim().is_empty());
                for thing in 1..=bigs {
                    drop(spare.give(thing, big, most, evict));
                }
                let last = bigs + 1;
                drop(spare.give(last, small, most, evict));
                let gone = things(spare.trim());
                assert!(!gone.contains(&last), "most={most} evict={evict}: {gone:?}");
                // Without eviction the old small chunk stayed, and it goes.
                assert_eq!(gone, if evict { vec![] } else { vec![0] }, "most={most} evict={evict}");
                assert_eq!(spare.take(small), Some(last), "most={most} evict={evict}");
            }
        }
    }

    /// The old chunk taken, a new one of another size given back in the
    /// window: a count of bytes kept all the while (the new one's) would
    /// have freed the new one.
    #[test]
    fn a_trim_after_the_old_chunk_was_taken_keeps_the_new_one() {
        let mut spare: Spare<u32> = Spare::new();
        assert!(spare.give(1, 4, 100, false).is_empty());
        assert!(spare.trim().is_empty());
        assert!(spare.give(2, 1, 100, false).is_empty());
        assert_eq!(spare.take(4), Some(1));
        assert!(spare.trim().is_empty(), "nothing was kept all the window");
        assert_eq!(spare.take(1), Some(2));
    }

    /// A trim with a floor keeps that many bytes of the old things warm,
    /// the newest of them, and frees the oldest.
    #[test]
    fn a_trim_above_a_floor_keeps_the_newest_old_things_warm() {
        let mut spare: Spare<u32> = Spare::new();
        for thing in 1..=6 {
            assert!(spare.give(thing, 8, 100, true).is_empty());
        }
        assert!(spare.trim_above(16).is_empty());
        assert_eq!(spare.old, 6);
        // Given back since: not old, never freed by this trim.
        assert!(spare.give(7, 8, 100, true).is_empty());
        assert_eq!(things(spare.trim_above(16)), vec![1, 2, 3, 4]);
        assert_eq!(spare.bytes, 24);
        assert_eq!(spare.old, 3);
        // The floor above what is old: nothing goes.
        assert!(spare.trim_above(100).is_empty());
    }

    /// What does not fit the limit comes back, in order, and what fits is
    /// kept without freeing anything kept before.
    #[test]
    fn a_split_keeps_what_fits_and_hands_back_the_rest() {
        use super::spare_split;
        let mut spare: Spare<u32> = Spare::new();
        let rest = spare_split(&mut spare, vec![(1, 4), (2, 4), (3, 4), (4, 1), (5, 4)], 10);
        assert_eq!(things(rest), vec![3, 5]);
        assert_eq!(spare.bytes, 9);
        assert_eq!(spare.kept.iter().map(|k| k.0).collect::<Vec<_>>(), vec![1, 2, 4]);
        // A full pool: everything comes back, nothing kept is freed.
        let rest = spare_split(&mut spare, vec![(6, 2), (7, 2)], 10);
        assert_eq!(things(rest), vec![6, 7]);
        assert_eq!(spare.bytes, 9);
        // A limit below what is kept: nothing fits either.
        assert_eq!(things(spare_split(&mut spare, vec![(8, 1)], 5)), vec![8]);
    }

    /// A list's small first chunk takes a kept 4 MiB one of the same memory
    /// when none of its own size is kept (`VICTORY_SCRATCH_ANY_SIZE`), and
    /// says so by its size; a kept small one comes first, other sizes take
    /// only their own, and a chunk of the other memory is never taken.
    #[test]
    fn a_small_first_chunk_takes_a_kept_4_mib_one() {
        use super::{SCRATCH_CHUNK, SCRATCH_FIRST, take_kept};
        let any = |_: &u32| true;
        let mut spare: Spare<u32> = Spare::new();
        assert!(spare.give(1, SCRATCH_CHUNK, u64::MAX, false).is_empty());
        assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, false, any), None, "switched off: its own size only");
        assert_eq!(take_kept(&mut spare, 8 << 20, true, any), None, "only the small first chunk");
        assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, true, |&c| c != 1), None, "not a chunk of the other memory");
        assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, true, any), Some((1, SCRATCH_CHUNK)));
        assert_eq!(spare.bytes, 0);
        // A kept small one is taken before a 4 MiB one.
        assert!(spare.give(2, SCRATCH_CHUNK, u64::MAX, false).is_empty());
        assert!(spare.give(3, SCRATCH_FIRST, u64::MAX, false).is_empty());
        assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, true, any), Some((3, SCRATCH_FIRST)));
        assert_eq!(take_kept(&mut spare, SCRATCH_CHUNK, true, any), Some((2, SCRATCH_CHUNK)));
        assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, true, any), None);
    }
}

#[cfg(test)]
mod budget_packs_tests {
    use super::budget_packs;

    /// A list's mapped budget shares a buffer when the list has its card
    /// copy, or when no list has one; a list left without its card copy
    /// while the others have theirs keeps a buffer of its own (guard from
    /// Zeitad/VIctory-NVIDIA-MemoryStack 397e584).
    #[test]
    fn a_list_without_its_card_copy_among_lists_with_theirs_does_not_share() {
        // With its card copy: the slot is only a copy destination.
        assert!(budget_packs(true, true));
        // Card budgets off: every list's shaders write its slot.
        assert!(budget_packs(false, false));
        // (No list has a card copy with card budgets off; were there one,
        // its slot would still only be a copy destination.)
        assert!(budget_packs(true, false));
        // The card copy failed for this list alone: shader-written here,
        // a copy destination for the others.
        assert!(!budget_packs(false, true));
    }
}

#[cfg(test)]
mod longest_first_tests {
    use super::longest_first;

    #[test]
    fn the_longest_span_comes_first() {
        let mut spans = [("a", 0, 10), ("b", 100, 400), ("c", 50, 52), ("d", 8, 108)];
        longest_first(&mut spans);
        assert_eq!(spans.map(|s| s.0), ["b", "d", "a", "c"]);
    }

    #[test]
    fn spans_of_one_length_keep_their_order() {
        let mut spans = [("a", 0, 8), ("b", 40, 48), ("c", 16, 24), ("d", 0, 100), ("e", 90, 98)];
        longest_first(&mut spans);
        assert_eq!(spans.map(|s| s.0), ["d", "a", "b", "c", "e"]);
        // Nothing to order.
        let mut none: [(u8, usize, usize); 0] = [];
        longest_first(&mut none);
    }
}

#[cfg(test)]
mod refresh_tests {
    use super::{Batch, lean};
    use crate::shadow::Shadow;
    use std::sync::Arc;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RESERVE, MapViewOfFile, PAGE_READWRITE,
        VirtualAlloc,
    };

    const PAGE: usize = 64 << 10;
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// Title memory for the tests (never given back: copies of it stay in
    /// the guards): write-watched, or a view of a section.
    fn title(len: usize, view: bool) -> usize {
        // SAFETY: plain allocations.
        let at = unsafe {
            if view {
                let section =
                    CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, len as u32, std::ptr::null());
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize;
                // As the runtime tells of it.
                crate::title_memory_section(section as usize, len as u64, true);
                crate::title_memory_remapped(at, len);
                crate::title_memory_view(at, len, section as usize, 0);
                at
            } else {
                VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize
            }
        };
        assert_ne!(at, 0);
        at
    }

    /// Title memory of `blocks` pages in a placeholder, one view to a page,
    /// and every fourth page not there: as a title that streams has it.
    fn with_holes(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS,
            VirtualAlloc2, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a placeholder and a section of our own.
        unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(at, 0);
            let len = blocks * PAGE;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, (len >> 32) as u32, len as u32, std::ptr::null());
            for block in (0..blocks).filter(|b| b % 4 != 3) {
                let to = at + block * PAGE;
                VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                let view = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    to as *const _,
                    (block * PAGE) as u64,
                    PAGE,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert_eq!(view.Value as usize, to);
                crate::title_memory_remapped(to, PAGE);
            }
            at
        }
    }

    fn memory(len: usize) -> *mut u8 {
        // SAFETY: a plain allocation.
        unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast() }
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    /// One submission's asking at a time in this test process, as in the
    /// layer (one thread prepares them): taken by [`submission`] and by the
    /// tests that ask as a submission does themselves. (Without it, one
    /// test's asking ended another's while a third thread of that one was
    /// refreshing: 4 of 40 runs of these tests with `watch::`'s left a copy
    /// behind, with every hold of pages, 1 of 40 holding all memory; none
    /// in 60 of the test alone.)
    fn one_submission() -> std::sync::MutexGuard<'static, ()> {
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        ONE.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Prepares as a submission does: one asking for all the ranges, the
    /// refreshes in several flushes, the asking's end.
    fn submission(ranges: &[(Arc<Shadow>, usize, usize)], flushes: usize) {
        let _one = one_submission();
        let asked: Vec<(usize, usize)> = ranges.iter().filter(|r| !r.0.unwatched()).map(|r| (r.1, r.1 + r.2)).collect();
        crate::watch::ask_once(&asked);
        let mut batch = Batch::default();
        for part in ranges.chunks(ranges.len().div_ceil(flushes).max(1)) {
            for (shadow, at, len) in part {
                batch.add(shadow, *at, *len);
            }
            batch.flush(lean::Cause::End);
        }
        crate::watch::ask_once_end();
    }

    /// Whatever is written where, by the title or by us, and whichever
    /// copies (of both kinds of memory, over one another, none on a page
    /// line) are refreshed in which ranges: a refreshed range holds what
    /// title memory holds.
    #[test]
    fn refreshed_ranges_hold_title_memory() {
        // SAFETY (all blocks): title memory and copies of the test's own,
        // written by this thread and, in `Batch::flush`, by the threads that
        // refresh, which are done when it returns.
        let mut random = Random(0x1234_5678_9ABC_DEF1);
        const LEN: usize = 24 * PAGE;
        let regions = [title(LEN, false), title(LEN, true)];
        let mut copies = Vec::new();
        for &region in &regions {
            for (from, to) in [(0, LEN), (100, LEN - 5000), (3 * PAGE + 777, 9 * PAGE + 10), (8 * PAGE, 8 * PAGE + 300), (PAGE, 20 * PAGE)] {
                let data = memory(to - from);
                copies.push((Shadow::unbacked((region + from) as u64, data, (to - from) as u64, false), data));
            }
        }
        let byte = |at: usize| unsafe { (at as *const u8).read_volatile() };
        for round in 0..600 {
            for _ in 0..random.below(4) {
                let at = regions[random.below(2)] + random.below(LEN - 64);
                let n = 1 + random.below(60);
                if random.below(3) == 0 {
                    // What shaders wrote.
                    let was: Vec<u8> = (0..n).map(|i| byte(at + i)).collect();
                    let now: Vec<u8> = was.iter().map(|b| if random.below(2) == 0 { *b } else { random.below(256) as u8 }).collect();
                    Shadow::put(at, &was, &now);
                    assert!(now.iter().enumerate().all(|(i, &b)| byte(at + i) == b), "not put");
                    continue;
                }
                for i in 0..n {
                    unsafe { ((at + i) as *mut u8).write_volatile(random.below(256) as u8) };
                }
            }
            let mut ranges = Vec::new();
            for (shadow, _) in &copies {
                if random.below(3) == 0 {
                    continue;
                }
                let (start, len) = shadow.span();
                let (start, len) = (start as usize, len as usize);
                // Often the range of the time before, as a list's is.
                let from = if random.below(2) == 0 { 0 } else { random.below(len) };
                let n = if random.below(2) == 0 { len - from } else { 1 + random.below(len - from) };
                ranges.push((shadow.clone(), start + from, n));
            }
            if ranges.is_empty() {
                continue;
            }
            let flushes = 1 + random.below(3);
            submission(&ranges, flushes);
            for (shadow, at, n) in &ranges {
                let data = copies.iter().find(|c| Arc::ptr_eq(&c.0, shadow)).unwrap().1;
                let start = shadow.span().0 as usize;
                let same = unsafe {
                    std::slice::from_raw_parts(*at as *const u8, *n) == std::slice::from_raw_parts(data.add(at - start), *n)
                };
                assert!(same, "round {round}: {at:#x}+{n:#x} of a copy at {start:#x}; first byte {}", byte(*at));
            }
        }
    }

    /// A submission's asking beside other threads' askings, as the heaps'
    /// thread and the helpers' texture refreshes ask while one is prepared:
    /// copies of the same title memory refreshed by a submission on one
    /// thread and one range at a time on another, while a third asks about
    /// other memory without end. Whatever was written before a round, every
    /// copy holds what title memory holds after it (an asking that forgot
    /// pages another had not yet noted would leave one of them behind).
    #[test]
    fn askings_of_other_threads_beside_a_submission() {
        const LEN: usize = 32 * PAGE;
        let mut random = Random(0x2468_1357_ACE0_BDF9);
        let regions = [title(LEN, false), title(LEN, true)];
        let elsewhere = title(LEN, false);
        // SAFETY: the test's own memory.
        unsafe {
            for r in regions.into_iter().chain([elsewhere]) {
                std::ptr::write_bytes(r as *mut u8, 1, LEN);
            }
        }
        // The submission's copies, and the other thread's over the same
        // memory, cut elsewhere.
        let cut = |spans: &[(usize, usize)]| -> Vec<(Arc<Shadow>, *mut u8, usize, usize)> {
            regions
                .iter()
                .flat_map(|&region| {
                    spans.iter().map(move |&(from, to)| {
                        let data = memory(to - from);
                        (Shadow::unbacked((region + from) as u64, data, (to - from) as u64, false), data, region + from, to - from)
                    })
                })
                .collect()
        };
        let ours = cut(&(0..8).map(|i| (i * 4 * PAGE, (i + 1) * 4 * PAGE)).collect::<Vec<_>>());
        let theirs = cut(&[(100, 6 * PAGE + 9), (6 * PAGE + 9, 19 * PAGE), (19 * PAGE, LEN - 3), (3 * PAGE, 4 * PAGE + 1)]);
        let ranges: Vec<(Arc<Shadow>, usize, usize)> = ours.iter().map(|c| (c.0.clone(), c.2, c.3)).collect();
        let same = |c: &(Arc<Shadow>, *mut u8, usize, usize)| unsafe {
            std::slice::from_raw_parts(c.2 as *const u8, c.3) == std::slice::from_raw_parts(c.1, c.3)
        };
        let stop = std::sync::atomic::AtomicBool::new(false);
        // Told to stop however the rounds end (a failed one too: the scope
        // would wait for it without end).
        struct Stop<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        const ROUNDS: usize = 300;
        // (Raw pointers are the test's own memory, used by one thread at a time.)
        struct Sent<T>(T);
        unsafe impl<T> Send for Sent<T> {}
        unsafe impl<T> Sync for Sent<T> {}
        let theirs = Sent(theirs);
        std::thread::scope(|s| {
            // Without end, about memory no copy here holds.
            s.spawn(|| {
                let mut n = 0usize;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    let at = elsewhere + (n * 7 % 31) * PAGE;
                    // SAFETY: the test's own memory.
                    unsafe { (at as *mut u8).write_volatile(n as u8) };
                    let _ = crate::watch::writes(at, at + PAGE, false);
                    n += 1;
                }
            });
            let _stop = Stop(&stop);
            for round in 0..ROUNDS {
                for _ in 0..1 + random.below(8) {
                    let at = regions[random.below(2)] + random.below(LEN - 64);
                    for i in 0..1 + random.below(60) {
                        // SAFETY: the test's own memory.
                        unsafe { ((at + i) as *mut u8).write_volatile(random.below(256) as u8) };
                    }
                }
                // One range at a time on another thread, beside the submission.
                std::thread::scope(|s| {
                    let theirs = &theirs;
                    s.spawn(move || {
                        for c in &theirs.0 {
                            c.0.update(c.2, c.3);
                        }
                    });
                    submission(&ranges, 1 + random.below(3));
                });
                for c in &ours {
                    assert!(same(c), "round {round}: a copy the submission refreshed at {:#x}+{:#x} differs", c.2, c.3);
                }
                for c in &theirs.0 {
                    assert!(same(c), "round {round}: a copy refreshed beside it at {:#x}+{:#x} differs", c.2, c.3);
                }
            }
        });
    }

    /// A copy in the card's memory, with the card's side and the sends to it
    /// played by the test.
    struct Carded {
        shadow: Arc<Shadow>,
        data: usize,
        start: usize,
        len: usize,
        /// The last send, the last send every fetch to come is behind, and
        /// the card's bytes: the queue's order is the order it is locked in.
        card: std::sync::Mutex<(u64, u64, Vec<u8>)>,
        /// Whether a flight that writes it has not landed.
        flying: std::sync::atomic::AtomicBool,
        /// The dword of each eight its shaders write.
        class: usize,
    }

    impl Carded {
        fn new(start: usize, len: usize, class: usize) -> Carded {
            let data = memory(len);
            Carded {
                shadow: Shadow::unbacked(start as u64, data, len as u64, true),
                data: data as usize,
                start,
                len,
                card: std::sync::Mutex::new((0, 0, vec![0; len])),
                flying: std::sync::atomic::AtomicBool::new(false),
                class,
            }
        }

        /// What changed on the CPU's side goes up.
        fn send(&self) {
            let mut card = self.card.lock().unwrap();
            card.0 += 1;
            let (number, merged) = (card.0, card.1);
            for (a, b) in self.shadow.send_up(number, merged) {
                // SAFETY: the copy's bytes; nothing writes those that are to
                // go up.
                unsafe { std::ptr::copy_nonoverlapping((self.data + a) as *const u8, card.2[a..b].as_mut_ptr(), b - a) };
            }
        }
    }

    /// Everything at once: the title writes its memory on two threads, the
    /// submitting thread puts its bytes in under shader writes
    /// (`Shadow::merge_under_writes`), refreshes copies that overlap (two in
    /// the card's memory, one not), sends up what changed and declares what
    /// the next flight's shaders write, and what flights wrote is landed
    /// meanwhile (`crate::land`, beside the guards). When all of it stands
    /// still and the copies are refreshed once more, each of them, and the
    /// card's side of those that have one, hold what title memory holds, and
    /// title memory what was written last.
    ///
    /// Into the first copy shaders write besides through a view nobody
    /// declared, words the title does not write: nothing that goes up ever
    /// puts an older value over those.
    ///
    /// (It fails in the first rounds if `landed_beside` notes nothing, or
    /// only takes the block out of the guards' clean ones and leaves its bit,
    /// or if a fault leaves the bit; in some thousand rounds,
    /// `VICTORY_TEST_ROUNDS`, if what is landed is noted before it is in.)
    #[test]
    fn landings_title_writes_and_light_refreshes_at_once() {
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
        assert!(crate::safecopy::on());
        const LEN: usize = 24 * PAGE;
        let rounds: usize = std::env::var("VICTORY_TEST_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
        let region = title(LEN, true);
        let dword = |at: usize| unsafe { &*((region + at) as *const AtomicU32) };
        let carded = [Carded::new(region, LEN, 3), Carded::new(region + 4 * PAGE + 1000, LEN - 6 * PAGE - 4, 5)];
        let plain = {
            let (start, len) = (region + 700, LEN - 9000);
            let data = memory(len);
            (Shadow::unbacked(start as u64, data, len as u64, false), start, len, data as usize)
        };
        // What was last written so, by offset.
        let mut undeclared = std::collections::HashMap::new();
        let exact = std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0");
        let stop = AtomicBool::new(false);
        // Also when an assertion fails on one of the threads.
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        // Held shared by who writes title memory, alone while it is looked at.
        let still = std::sync::RwLock::new(());
        let (fly, flights) = std::sync::mpsc::channel::<(usize, Vec<(usize, usize)>, u32)>();
        std::thread::scope(|s| {
            for t in 0..2usize {
                let (stop, still) = (&stop, &still);
                s.spawn(move || {
                    let mut random = Random(0x7777_1234_0000_0001 + t as u64 * 0x1111);
                    let mut value = 0u32;
                    while !stop.load(Ordering::Relaxed) {
                        {
                            let _moving = still.read().unwrap();
                            for _ in 0..3 {
                                value += 1;
                                // Of each eight dwords, one a thread.
                                let at = random.below(LEN / 32) * 32 + 4 * (1 + t);
                                dword(at).store(value, Ordering::Relaxed);
                            }
                        }
                        std::thread::sleep(std::time::Duration::from_micros(20));
                    }
                });
            }
            // Lands flights.
            {
                let (carded, stop) = (&carded, &stop);
                s.spawn(move || {
                    let _stop = Stop(stop);
                    while let Ok((which, ranges, value)) = flights.recv() {
                        let c = &carded[which];
                        // Fetched: the card's bytes, behind every send so far.
                        let (after, now) = {
                            let card = c.card.lock().unwrap();
                            (card.0, card.2.clone())
                        };
                        // By piece: 64 KiB of title memory.
                        let mut pieces = Vec::new();
                        for &(from, to) in &ranges {
                            let mut at = from;
                            while at < to {
                                let next = ((c.start + at) / PAGE * PAGE + PAGE - c.start).min(to);
                                pieces.push((at, next, now.as_ptr() as usize + at));
                                at = next;
                            }
                        }
                        let parts: Vec<_> = pieces.chunks(3).collect();
                        crate::land::each(parts.len(), &|i| {
                            let mut notes = crate::land::Notes::default();
                            // SAFETY: the bytes of `now`; each piece once.
                            unsafe { c.shadow.land_card(parts[i], after, &mut notes) };
                            notes.flush();
                        });
                        for &(from, to) in &ranges {
                            for at in (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class) {
                                // (The next fetch may have brought more.)
                                assert!(dword(c.start - region + at).load(Ordering::Relaxed) >= value, "not landed");
                            }
                        }
                        let done: Vec<_> = ranges.iter().map(|&(a, b)| (c.start + a, c.start + b)).collect();
                        c.shadow.copy_back_done(&done);
                        c.card.lock().unwrap().1 = after;
                        c.flying.store(false, Ordering::Release);
                    }
                });
            }
            let _stop = Stop(&stop);
            let mut random = Random(0xABCD_EF01_2345_6789);
            let check = |round: usize, random: &mut Random, quiet: bool| {
                for c in &carded {
                    if c.shadow.writes_pending() {
                        let mut runs = usize::MAX;
                        assert!(!c.shadow.merge_under_writes(c.start, c.len, &mut runs), "round {round}");
                    }
                }
                let mut ranges = Vec::new();
                for (shadow, start, len) in
                    carded.iter().map(|c| (&c.shadow, c.start, c.len)).chain([(&plain.0, plain.1, plain.2)])
                {
                    // All of it, or a part; often the same part.
                    let (from, n) = match random.below(3) {
                        _ if quiet => (0, len),
                        0 => (0, len),
                        1 => (len / 3 / 4 * 4, len / 2 / 4 * 4),
                        _ => {
                            let from = random.below(len / 4) * 4;
                            (from, (4 + random.below((len - from) / 4) * 4).min(len - from))
                        }
                    };
                    ranges.push((shadow.clone(), start + from, n));
                }
                submission(&ranges, 1 + random.below(3));
                carded.iter().for_each(Carded::send);
            };
            let mut value = 1u32;
            for round in 0..rounds {
                check(round, &mut random, false);
                if exact {
                    let c = &carded[0];
                    let mut card = c.card.lock().unwrap();
                    for _ in 0..40 {
                        value += 1;
                        let at = random.below(LEN / 32) * 32 + 4 * 6;
                        card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                        undeclared.insert(at, value);
                    }
                }
                // The flight of this submission: its shaders' writes.
                for (which, c) in carded.iter().enumerate() {
                    if c.flying.swap(true, Ordering::Acquire) {
                        continue;
                    }
                    value += 1;
                    let mut ranges: Vec<(usize, usize)> = Vec::new();
                    let first = random.below(6) * PAGE / 2;
                    for k in 0..2 {
                        let from = first + k * 9 * PAGE + 4 * random.below(9000);
                        let to = (from + 4 * (1 + random.below(7 * PAGE / 4))).min(c.len);
                        if from < to {
                            ranges.push((from, to));
                        }
                    }
                    for &(from, to) in &ranges {
                        c.shadow.writing(c.start + from, to - from);
                    }
                    {
                        let mut card = c.card.lock().unwrap();
                        for &(from, to) in &ranges {
                            for at in (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class) {
                                card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                            }
                        }
                    }
                    fly.send((which, ranges, value)).unwrap();
                }
                if round % 20 != 19 {
                    continue;
                }
                // Still: no flight in the air, no title write.
                let _still = still.write().unwrap();
                while carded.iter().any(|c| c.flying.load(Ordering::Acquire)) {
                    assert!(!stop.load(Ordering::Relaxed), "the landing thread failed");
                    std::thread::yield_now();
                }
                check(round, &mut random, true);
                // SAFETY: the test's own memory, written by nobody now.
                let bytes = |at: usize, len: usize| unsafe { std::slice::from_raw_parts(at as *const u8, len) };
                let first = |a: &[u8], b: &[u8]| a.iter().zip(b).position(|(x, y)| x != y);
                for c in &carded {
                    let (held, there) = (bytes(c.data, c.len), bytes(c.start, c.len));
                    assert_eq!(first(held, there), None, "round {round}: a card copy's CPU side (class {})", c.class);
                    let card = c.card.lock().unwrap();
                    let mut side = card.2.clone();
                    if c.class == carded[0].class {
                        // (They may have been landed meanwhile, by a flight
                        // that declared their range, and may not.)
                        for (&at, &value) in &undeclared {
                            let on_card = u32::from_le_bytes(side[at..at + 4].try_into().unwrap());
                            assert_eq!(on_card, value, "round {round}: an older value at {at:#x}");
                            side[at..at + 4].copy_from_slice(&there[at..at + 4]);
                        }
                    }
                    assert_eq!(first(&side, there), None, "round {round}: a card copy's card side (class {})", c.class);
                }
                assert_eq!(first(bytes(plain.3, plain.2), bytes(plain.1, plain.2)), None, "round {round}: the other copy");
            }
            drop(fly);
        });
    }

    /// The title's bytes put in under shader writes, for a copy of 174 MB
    /// whose shader writes were declared as 40 ranges that overlap, with 12
    /// pages written since. Run with `--ignored --nocapture`, and with
    /// `VICTORY_LIGHT_REFRESH=0` for the way it was.
    #[test]
    #[ignore]
    fn bytes_under_overlapping_ranges() {
        const BIG: usize = 174 << 20;
        let big = title(BIG, true);
        // SAFETY (both): the test's own memory.
        unsafe { std::ptr::write_bytes(big as *mut u8, 1, BIG) };
        let copy = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
        copy.update(big, BIG);
        copy.take_dirty();
        for i in 0..40 {
            copy.writing(big + i * 5920, BIG - i * 5920);
        }
        let mut best = f64::MAX;
        for round in 0..30 {
            for i in 0..12 {
                unsafe { ((big + (i * 211 + round) % 2700 * PAGE + 64) as *mut u8).write_volatile(round as u8) };
            }
            let started = std::time::Instant::now();
            let mut runs = usize::MAX;
            assert!(!copy.merge_under_writes(big, BIG, &mut runs));
            best = best.min(started.elapsed().as_secs_f64() * 1e3);
            copy.take_dirty();
        }
        println!("VICTORY_LIGHT_REFRESH {}: best {best:.3} ms", crate::watch::light());
    }

    /// A range nothing wrote is known to be as it was, at its ends too, and
    /// is so no more once something wrote it.
    #[test]
    fn unchanged_ranges_are_known() {
        for view in [false, true] {
            let region = title(8 * PAGE, view);
            // (A page read for the first time counts as written.)
            // SAFETY: the test's own memory.
            unsafe { std::ptr::write_bytes(region as *mut u8, 1, 8 * PAGE) };
            let data = memory(8 * PAGE);
            let copy = Shadow::unbacked(region as u64, data, (8 * PAGE) as u64, false);
            // Ends in the middle of pages.
            let (at, len) = (region + 500, 5 * PAGE);
            let look = |expected: bool, what: &str| {
                let _one = one_submission();
                // The submission's one asking, which takes two ranges. (Again
                // if a submission of another test ended it.)
                let mut known = false;
                for _ in 0..100 {
                    crate::watch::ask_once(&[(at, at + len), (region + 7 * PAGE, region + 8 * PAGE)]);
                    known = copy.nothing_new(at, len);
                    if known || !expected {
                        break;
                    }
                }
                assert_eq!(known, expected, "view {view}: {what}");
                let copied = copy.update(at, len);
                crate::watch::ask_once_end();
                copied
            };
            assert_eq!(look(false, "never taken"), len);
            assert_eq!(look(true, "taken"), 0);
            assert_eq!(look(true, "taken"), 0);
            // SAFETY: the test's own memory.
            unsafe { ((region + 600) as *mut u8).write_volatile(1) };
            // (The kernel names the 4 KiB, the guards only the block.)
            assert_eq!(look(false, "written at its end"), if view { PAGE } else { 4096 } - 500);
            assert_eq!(look(true, "taken again"), 0);
            // Outside the range, on its last page.
            // SAFETY: as above.
            unsafe { ((region + 5 * PAGE + 600) as *mut u8).write_volatile(1) };
            assert_eq!(look(false, "written on its last page"), 500);
            // A longer range was never taken whole.
            assert!(!copy.nothing_new(region, 6 * PAGE));
        }
    }

    /// Of a copy in the card's memory only the dwords title memory changed go
    /// up, and none beside them, not even between two in 64 bytes; a page
    /// never taken goes up whole.
    #[test]
    fn only_what_differs_goes_up() {
        let region = title(4 * PAGE, true);
        let data = memory(4 * PAGE);
        let copy = Shadow::unbacked(region as u64, data, (4 * PAGE) as u64, true);
        copy.update(region, 4 * PAGE);
        assert_eq!(copy.take_dirty(), [(0, 4 * PAGE)], "all of it, though zeros are no change");
        // What the relay does: shader writes into title memory, and into the
        // CPU's side.
        crate::watch::landing(region + PAGE + 640, 64);
        // SAFETY: the test's own memory.
        unsafe {
            std::ptr::write_bytes((region + PAGE + 640) as *mut u8, 7, 64);
            std::ptr::write_bytes(data.add(PAGE + 640), 7, 64);
        }
        copy.update(region, 4 * PAGE);
        let again = copy.take_dirty();
        // SAFETY: as above.
        unsafe {
            ((region + 2 * PAGE + 129) as *mut u8).write_volatile(9);
            ((region + 2 * PAGE + 136) as *mut u32).write_volatile(9);
            ((region + 2 * PAGE + 140) as *mut u32).write_volatile(9);
            // The value that was there.
            ((region + 2 * PAGE + 132) as *mut u32).write_volatile(0);
        }
        copy.update(region, 4 * PAGE);
        let written = copy.take_dirty();
        if std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0") {
            assert_eq!(again, []);
            assert_eq!(written, [(2 * PAGE + 128, 2 * PAGE + 132), (2 * PAGE + 136, 2 * PAGE + 144)]);
        } else {
            assert_eq!(again, [(PAGE, 2 * PAGE)]);
            assert_eq!(written, [(2 * PAGE, 3 * PAGE)]);
        }
        // SAFETY: as above.
        assert_eq!(unsafe { data.add(2 * PAGE + 129).read() }, 9);
    }

    /// A copy by address of fresh memory of ours (`VICTORY_MEMORY_FRESH`):
    /// its first refresh takes the page written before it and nothing else,
    /// a range nothing wrote is known as it was, and a page written later is
    /// taken by the next refresh. Made without the switch, the first refresh
    /// sends all of it up.
    #[test]
    fn fresh_memory_goes_up_where_it_was_written() {
        const LEN: usize = 4 * PAGE;
        // An asking before the memory is made, as the title's memory has
        // been asked about long before an arena is: the copy's pages are
        // noted as taken at asking 1, and every write to the memory is noted
        // later than that.
        let before = title(PAGE, false);
        let _ = crate::watch::writes(before, before + PAGE, true);
        let region = title(LEN, false);
        // SAFETY (all blocks): the test's own memory.
        unsafe { ((region + PAGE + 8) as *mut u32).write_volatile(5) };
        let data = memory(LEN);
        let copy = Shadow::unbacked_by_address(region as u64, data, LEN as u64, true);
        copy.update(region, LEN);
        let first = copy.take_dirty();
        assert!(!first.is_empty(), "the page written before is taken");
        assert!(first.iter().all(|&(a, b)| a >= PAGE && b <= 2 * PAGE && a < b), "nothing beside it: {first:?}");
        assert!(first.iter().any(|&(a, b)| a <= PAGE + 8 && b >= PAGE + 12));
        assert_eq!(unsafe { (data.add(PAGE + 8) as *const u32).read() }, 5);
        // Nothing written since: known as it was, and nothing goes up.
        let mut known = false;
        for _ in 0..100 {
            crate::watch::ask_once(&[(region, region + LEN)]);
            known = copy.nothing_new(region, LEN);
            copy.update(region, LEN);
            crate::watch::ask_once_end();
            if known {
                break;
            }
        }
        assert!(known, "a range nothing wrote is known");
        assert_eq!(copy.take_dirty(), []);
        // Written later: taken by the next refresh.
        unsafe { ((region + 3 * PAGE + 64) as *mut u32).write_volatile(7) };
        copy.update(region, LEN);
        let later = copy.take_dirty();
        assert!(!later.is_empty() && later.iter().all(|&(a, b)| a >= 3 * PAGE && b <= LEN), "{later:?}");
        assert_eq!(unsafe { (data.add(3 * PAGE + 64) as *const u32).read() }, 7);
        // Without the switch: the first refresh sends all of it.
        let other = title(LEN, false);
        let side = memory(LEN);
        let plain = Shadow::unbacked_by_address(other as u64, side, LEN as u64, false);
        plain.update(other, LEN);
        assert_eq!(plain.take_dirty(), [(0, LEN)]);
    }

    /// The refreshes of a frame as run record-1 had them: 30 submissions, the
    /// first with a copy for each of 4,400 ranges, the others with 60 and a
    /// big copy that 55 landed pieces and 9 title writes opened, while a
    /// thread lands what shaders wrote. Run with `--ignored --nocapture`,
    /// and with `VICTORY_LIGHT_REFRESH=0` for the way it was.
    #[test]
    #[ignore]
    fn frame_of_refreshes() {
        let mut random = Random(0x9876_5432_1234_5671);
        const EACH: usize = 224 << 10;
        const BIG: usize = 174 << 20;
        let watched = title(3000 * EACH, false);
        // `VICTORY_BENCH_HOLES=0`: views without holes.
        let holes = std::env::var_os("VICTORY_BENCH_HOLES").is_none_or(|v| v != "0");
        let views = if holes { with_holes(1400 * EACH / PAGE) } else { title(1400 * EACH, true) };
        let there = |at: usize| !holes || (at - views) / PAGE % 4 != 3;
        let big = title(BIG, true);
        // SAFETY: the test's own memory.
        unsafe {
            std::ptr::write_bytes(watched as *mut u8, 1, 3000 * EACH);
            for at in (views..views + 1400 * EACH).step_by(PAGE).filter(|&at| there(at)) {
                std::ptr::write_bytes(at as *mut u8, 1, PAGE);
            }
            std::ptr::write_bytes(big as *mut u8, 1, BIG);
        }
        let mut small = Vec::new();
        for i in 0..4400 {
            let (start, at) = if i < 3000 { (watched, i * EACH) } else { (views, (i - 3000) * EACH) };
            let data = memory(EACH);
            // The range views read, not all of the copy.
            small.push((Shadow::unbacked((start + at) as u64, data, EACH as u64, false), start + at + 4000, EACH - 9000));
        }
        let heap = (Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true), big, BIG);
        // The same memory, as another copy: what is landed is landed through
        // it, and the refreshes are of the first.
        let lands = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
        let (mut best, mut asking) = ([f64::MAX; 2], [0f64; 2]);
        let (mut sum, mut landing) = (0.0, 0.0);
        const FRAMES: usize = 12;
        for frame in 0..FRAMES {
            let mut took = [0f64; 2];
            for i in 0..30 {
                // The title's writes, and the relay's beside the submission.
                for _ in 0..9 {
                    let at = views + random.below(1400 * EACH / 8) * 8;
                    if there(at) {
                        // SAFETY: the test's own memory.
                        unsafe { (at as *mut u64).write_volatile(frame as u64) };
                    }
                }
                for _ in 0..60 {
                    let at = watched + random.below(3000 * EACH / 8) * 8;
                    // SAFETY: the test's own memory.
                    unsafe { (at as *mut u64).write_volatile(frame as u64) };
                }
                let first = random.below(BIG / PAGE - 60);
                let lands = lands.clone();
                let land = std::thread::spawn(move || {
                    let now = vec![frame as u8 ^ i as u8 ^ 0x55; PAGE];
                    let started = std::time::Instant::now();
                    for pieces in (first..first + 55).collect::<Vec<_>>().chunks(4) {
                        let pieces: Vec<_> =
                            pieces.iter().map(|p| (p * PAGE + 8, (p + 1) * PAGE - 8, now.as_ptr() as usize)).collect();
                        let mut notes = crate::land::Notes::default();
                        // SAFETY: the bytes of `now`; nothing else lands here.
                        unsafe { lands.land_card(&pieces, 0, &mut notes) };
                        notes.flush();
                    }
                    started.elapsed().as_secs_f64() * 1e3
                });
                let ranges: Vec<(Arc<Shadow>, usize, usize)> = if i == 0 {
                    small.iter().cloned().chain([heap.clone()]).collect()
                } else {
                    (0..60).map(|_| small[random.below(4400)].clone()).chain([heap.clone()]).collect()
                };
                let started = std::time::Instant::now();
                submission(&ranges, 3);
                took[usize::from(i != 0)] += started.elapsed().as_secs_f64() * 1e3;
                let put = land.join().unwrap();
                if frame >= 2 {
                    landing += put;
                }
                heap.0.take_dirty();
            }
            if frame >= 2 {
                sum += took[0] + took[1];
                for k in 0..2 {
                    best[k] = best[k].min(took[k]);
                    asking[k] += took[k];
                }
            }
        }
        println!(
            "VICTORY_LIGHT_REFRESH {}: a frame's refreshes {:.2} ms in the mean; the submission of all copies {:.2} (best {:.2}), the 29 \
             others {:.2} (best {:.2}); the landing thread's puts {:.2}",
            crate::watch::light(),
            sum / (FRAMES - 2) as f64,
            asking[0] / (FRAMES - 2) as f64,
            best[0],
            asking[1] / (FRAMES - 2) as f64,
            best[1],
            landing / (FRAMES - 2) as f64,
        );
        #[cfg(feature = "diagnostics")]
        println!("per frame, as `crate::watch::asks`: {:?}", crate::watch::asks().map(|n| n / FRAMES as u64));
    }
}

#[cfg(test)]
mod batch {   // Batch::texture_due lives here; `mod tests` is already taken at the top of this file
    use super::{Batch, lean};
    use std::sync::Arc;

    #[test]
    fn a_texture_is_checked_once_per_submission() {
        let mut batch = Batch::default();
        let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
        // The first list sampling each texture checks it ...
        assert!(batch.texture_due(&a));
        assert!(batch.texture_due(&b));
        // ... later lists of the same submission do not.
        assert!(!batch.texture_due(&a));
        assert!(!batch.texture_due(&a.clone()));
        assert!(!batch.texture_due(&b));
    }

    #[test]
    fn title_writes_make_textures_due_again() {
        let mut batch = Batch::default();
        let a = Arc::new(1u32);
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A copy into title memory or work that may write it may have
        // changed the texture's memory.
        batch.title_written(lean::Cause::Run, None);
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A fresh submission starts over.
        let mut next = Batch::default();
        assert!(next.texture_due(&a));
    }

    /// The hashing a submission does for textures in physical-page memory,
    /// with every list checking the textures it samples (before) and with
    /// each checked once (after). Run with
    /// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
    #[test]
    #[ignore = "benchmark"]
    fn texture_checks_per_submission() {
        const TEXTURES: usize = 48;
        const SIZE: usize = 4 << 20;
        const LISTS: usize = 12;
        let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
            .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
            .collect();
        let submit = |dedupe: bool| {
            let mut batch = Batch::default();
            let mut hashed = 0usize;
            let started = std::time::Instant::now();
            for _ in 0..LISTS {
                for t in &textures {
                    if !dedupe || batch.texture_due(t) {
                        std::hint::black_box(blake3::hash(t));
                        hashed += 1;
                    }
                }
            }
            (started.elapsed(), hashed)
        };
        submit(false); // warm up
        let (before, n_before) = submit(false);
        let (after, n_after) = submit(true);
        assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
        println!(
            "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
             before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
            SIZE >> 20,
            before.as_secs_f64() / after.as_secs_f64()
        );
    }

    #[test]
    fn vram_idle_ms_scales_with_pressure() {
        let vram_idle_ms = |memory| super::vram_idle_for(memory, false);
        let keeps = |memory| super::vram_idle_for(memory, true);
        let gib = 1024 * 1024 * 1024;
        assert_eq!(keeps(Some([100, 67, 0, 0])), 600_000);
        assert_eq!(keeps(Some([100, 68, 0, 0])), 30_000);
        assert_eq!(keeps(Some([100, 75, 0, 0])), 2_500);
        assert_eq!(keeps(Some([100, 85, 0, 0])), 1_000);
        assert_eq!(keeps(None), 5_000);
        // Normal (< 75%)
        assert_eq!(vram_idle_ms(Some([10 * gib, 0, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 7 * gib, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([100, 74, 0, 0])), 5_000);
        // Moderate (75%..85%)
        assert_eq!(vram_idle_ms(Some([100, 75, 0, 0])), 2_500);
        assert_eq!(vram_idle_ms(Some([100, 84, 0, 0])), 2_500);
        // High (>= 85%, including over-budget)
        assert_eq!(vram_idle_ms(Some([100, 85, 0, 0])), 1_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 12 * gib, 0, 0])), 1_000);
        // Missing or zero budget falls back to normal
        assert_eq!(vram_idle_ms(None), 5_000);
        assert_eq!(vram_idle_ms(Some([0, 100, 0, 0])), 5_000);
    }

    #[test]
    fn textures_are_kept_while_the_card_has_room() {
        use super::vram_keep;
        let gib = 1 << 30;
        assert_eq!(vram_keep(100 * gib, 87 * gib).0, 600_000);
        // Past it: the longest idle ones, enough to come down to 85 %.
        let (ms, bytes) = vram_keep(100 * gib, 90 * gib);
        assert_eq!((ms, bytes), (5_000, 5 * gib));
        assert_eq!(vram_keep(100 * gib, 120 * gib), (1_500, 35 * gib));
        assert_eq!(vram_keep(0, 7).0, 5_000);
        // Around a line of 93 % instead: kept under 91 %, down to 88 %.
        use super::vram_keep_below;
        assert_eq!(vram_keep_below(100 * gib, 90 * gib, 93 * gib).0, 600_000);
        assert_eq!(vram_keep_below(100 * gib, 92 * gib, 93 * gib), (5_000, 4 * gib));
        assert_eq!(vram_keep_below(100 * gib, 99 * gib, 93 * gib), (1_500, 11 * gib));
    }

    #[test]
    fn ram_idle_ms_scales_with_pressure() {
        let ram_idle_ms = |avail| super::ram_idle_for(avail, false);
        assert_eq!(super::ram_idle_for(Some(12 << 30), true), 300_000);
        assert_eq!(super::ram_idle_for(Some((12 << 30) - 1), true), 10_000);
        assert_eq!(super::ram_idle_for(None, true), 10_000);
        let gib = 1024 * 1024 * 1024;
        // Normal (>= 4 GiB)
        assert_eq!(ram_idle_ms(Some(8 * gib)), 10_000);
        assert_eq!(ram_idle_ms(Some(4 * gib)), 10_000);
        // Moderate (2 GiB..4 GiB)
        assert_eq!(ram_idle_ms(Some(4 * gib - 1)), 5_000);
        assert_eq!(ram_idle_ms(Some(2 * gib)), 5_000);
        // High (< 2 GiB)
        assert_eq!(ram_idle_ms(Some(2 * gib - 1)), 2_000);
        assert_eq!(ram_idle_ms(Some(0)), 2_000);
        // Missing falls back to normal
        assert_eq!(ram_idle_ms(None), 10_000);
    }

    /// Part `N` writing a texture readback (`deferred.texture_backs`) over
    /// `[a, b)` cannot be joined with part `N+1` reading `[a, b)` on the CPU
    /// (`Step::Fill`), while non-overlapping ranges still join.
    #[test]
    fn joinable_waits_for_texture_backs_and_joins_disjoint_parts() {
        let Some(host) = super::host() else {
            return;
        };
        let ahead = host.new_list().unwrap();
        let (a, b) = (0x20_0000usize, 0x28_0000usize);
        ahead.deferred().texture_backs.push(crate::texback::Back::test_range(a, b));

        // Overlapping `Step::Fill` (> 64 KiB so `fill_is_titles` never masks it) is blocked.
        let next_overlap = host.new_list().unwrap();
        next_overlap.defer_fill(0x1000 as *mut u8, (a + 0x1_0000) as *const u8, 0x2_0000);
        assert!(!super::joinable(std::iter::once(&ahead), &[&next_overlap]));

        // Single-byte overlap at the start boundary `[a - 0x2_0000 + 1, a + 1)` is also blocked.
        let next_edge = host.new_list().unwrap();
        next_edge.defer_fill(0x1000 as *mut u8, (a - 0x2_0000 + 1) as *const u8, 0x2_0000);
        assert!(!super::joinable(std::iter::once(&ahead), &[&next_edge]));

        // Adjacent `[a - 0x2_0000, a)` and disjoint `[b, b + 0x2_0000)` ranges still join.
        let next_before = host.new_list().unwrap();
        next_before.defer_fill(0x1000 as *mut u8, (a - 0x2_0000) as *const u8, 0x2_0000);
        assert!(super::joinable(std::iter::once(&ahead), &[&next_before]));

        let next_after = host.new_list().unwrap();
        next_after.defer_fill(0x1000 as *mut u8, b as *const u8, 0x2_0000);
        assert!(super::joinable(std::iter::once(&ahead), &[&next_after]));

        for list in [&ahead, &next_overlap, &next_edge, &next_before, &next_after] {
            list.close();
            list.reset();
        }
    }

    #[test]
    fn joins_default_parts_raises_cap_under_vk_bypass_while_preserving_env() {
        assert_eq!(super::joins_default_parts(None, false), 1);
        assert_eq!(super::joins_default_parts(None, true), 16);
        assert_eq!(super::joins_default_parts(Some(8), true), 8);
        assert_eq!(super::joins_default_parts(Some(1), true), 1);
        assert_eq!(super::joins_default_parts(Some(24), true), 24);
        assert_eq!(super::joins_default_parts(Some(0), true), 1);
    }

    #[test]
    fn joinable_vk_joins_gpu_only_copies_and_splits_on_cpu_boundaries() {
        let Some(host) = super::host() else {
            return;
        };
        let ahead = host.new_list().unwrap();
        let next_copy = host.new_list().unwrap();
        next_copy.defer_copy(0x30_0000 as *mut u8, 0x40_0000 as *const u8, 0x1000);

        // GPU-only copy joins under Vulkan bypass, whereas CPU-executed copy still splits.
        assert!(super::joinable_vk(&[&ahead], &[&next_copy], |_, _, _| true));
        assert!(!super::joinable_vk(&[&ahead], &[&next_copy], |_, _, _| false));

        // Step::CopyMem joins when GPU-only, splits when CPU-executed, and blocks
        // subsequent CPU readers (`Step::Plane`/`Step::Host`) overlapping its `dst`.
        let next_copymem = host.new_list().unwrap();
        next_copymem.defer_copy_memory(0x31_0000, 0x41_0000, 0x1000);
        assert!(super::joinable_vk(&[&ahead], &[&next_copymem], |_, _, _| true));
        assert!(!super::joinable_vk(&[&ahead], &[&next_copymem], |_, _, _| false));

        // Opaque Step::Run(Closure) always splits.
        let next_run = host.new_list().unwrap();
        next_run.deferred().copies.push(super::Step::Run(super::RunStep::Closure(Box::new(|| {}))));
        assert!(!super::joinable_vk(&[&ahead], &[&next_run], |_, _, _| true));

        // Deferred CPU memory write (`WriteBufferImmediate`) overlapping copy src splits.
        ahead.deferred().writes.push((0x40_0000, crate::queue::Written::Value(1), 8));
        assert!(!super::joinable_vk(&[&ahead], &[&next_copy], |_, _, _| true));
        ahead.deferred().writes.clear();

        // Disjoint deferred CPU memory write still allows GPU-only copy to join.
        ahead.deferred().writes.push((0x50_0000, crate::queue::Written::Value(1), 8));
        assert!(super::joinable_vk(&[&ahead], &[&next_copy], |_, _, _| true));
        ahead.deferred().writes.clear();

        // Readback (`texture_backs`) in `ahead` forces split even for GPU-only copies.
        ahead.deferred().texture_backs.push(crate::texback::Back::test_range(0x60_0000, 0x61_0000));
        assert!(!super::joinable_vk(&[&ahead], &[&next_copy], |_, _, _| true));
        ahead.deferred().texture_backs.clear();

        // GPU-only `Step::Copy` in `ahead` writes `dst` on the GPU (Phase 2), so `next`
        // reading `dst` on the CPU (`Step::Plane` / `Step::Host`) must split, while another
        // GPU-only `Step::Copy` reading `dst` still joins in-order on the GPU queue.
        ahead.defer_copy(0x70_0000 as *mut u8, 0x80_0000 as *const u8, 0x2000);
        let next_plane = host.new_list().unwrap();
        next_plane.deferred().copies.push(super::Step::Plane((0x70_0800, 0x400), Box::new(|| {})));
        assert!(!super::joinable_vk(&[&ahead], &[&next_plane], |_, _, _| true));
        let next_host = host.new_list().unwrap();
        next_host.deferred().copies.push(super::Step::Host(Box::new(|| {}), (0x70_1000, 0x70_1800)));
        assert!(!super::joinable_vk(&[&ahead], &[&next_host], |_, _, _| true));
        let next_gpu_read = host.new_list().unwrap();
        next_gpu_read.defer_copy(0x90_0000 as *mut u8, 0x70_0000 as *const u8, 0x1000);
        assert!(super::joinable_vk(&[&ahead], &[&next_gpu_read], |_, _, _| true));

        // GPU-only `Step::CopyMem` in `ahead` also populates `all_raw` so CPU readers split.
        let ahead_cm = host.new_list().unwrap();
        ahead_cm.defer_copy_memory(0xa0_0000, 0xb0_0000, 0x2000);
        let next_cm_host = host.new_list().unwrap();
        next_cm_host.deferred().copies.push(super::Step::Host(Box::new(|| {}), (0xa0_0800, 0xa0_1000)));
        assert!(!super::joinable_vk(&[&ahead_cm], &[&next_cm_host], |_, _, _| true));
        assert!(super::joinable_vk(&[&ahead_cm], &[&next_gpu_read], |_, _, _| true));

        for list in [&ahead, &next_copy, &next_copymem, &next_run, &next_plane, &next_host, &next_gpu_read, &ahead_cm, &next_cm_host] {
            list.close();
            list.reset();
        }
    }

    #[test]
    fn spares_are_trimmed_to_a_hot_floor_while_memory_is_short() {
        use crate::host::{SPARE_FLOOR, SPARE_MOST, spare_trim_to};
        // Plenty free: the usual line.
        assert_eq!(spare_trim_to(true, false), SPARE_MOST);
        // Memory short, commit fine: the hot floor stays, so each second's
        // first copies reuse a chunk instead of allocating anew (on a 16 GB
        // PC the memory pressure never clears; wiping whole at 1 Hz, #1520).
        assert_eq!(spare_trim_to(false, false), SPARE_FLOOR);
        // Memory short and commit critical: everything goes, as before.
        assert_eq!(spare_trim_to(false, true), 0);
        // Commit critical wins over plenty free: it is the harder state.
        assert_eq!(spare_trim_to(true, true), SPARE_MOST);
    }
}

/// The image's hooks in the submit path (frame-build P8), on constructed
/// copies and lists. With `VICTORY_IMAGE` unset no copy is imaged, which is
/// what keeps these hooks out of the way of today's path.
#[cfg(test)]
mod image_wiring_tests {
    use super::{Batch, Step, place, steps_write_title_memory, writes_title_memory};
    use crate::shadow::Shadow;

    /// An imaged copy is never refreshed by the old path: `Batch::add` leaves
    /// it out and takes the others.
    #[test]
    fn the_old_refresh_leaves_an_imaged_copy_alone() {
        let imaged = Shadow::unbacked_imaged(0x10_0000, 0x1000);
        let old = Shadow::unbacked(0x20_0000, std::ptr::null_mut(), 0x1000, true);
        let mut batch = Batch::default();
        batch.add(&imaged, 0x10_0000, 64);
        assert!(batch.refreshes.is_empty());
        batch.add(&old, 0x20_0000, 64);
        batch.add(&imaged, 0x10_0040, 64);
        assert_eq!(batch.refreshes.len(), 1);
        assert!(std::sync::Arc::ptr_eq(&batch.refreshes[0].0, &old));
    }

    /// The test before a submission's steps that write title memory: a copy
    /// done on the CPU or work that may write anywhere is a title write;
    /// refreshes and fills are not; a placed copy is one unless it goes into an
    /// imaged copy. On steps alone, with no list (and no device).
    #[test]
    fn a_submission_that_writes_title_memory_waits_for_the_capture() {
        let imaged = Shadow::unbacked_imaged(0x10_0000, 0x1000);
        let old = Shadow::unbacked(0x20_0000, std::ptr::null_mut(), 0x1000, true);
        let placed = |dst: usize, shadow: &std::sync::Arc<Shadow>| Step::Placed(place::Placed::constructed(dst, 0x30_0000, 64, shadow.clone()));
        // Refreshes and fills only: nothing is written to title memory.
        let mut steps = vec![Step::Refresh(old.clone(), 0x20_0000, 64), Step::Fill(0x1000, 0x20_0000, 64, None)];
        assert!(!steps_write_title_memory(&steps));
        // A placed copy into an imaged copy writes nothing there either.
        steps.push(placed(0x10_0000, &imaged));
        assert!(!steps_write_title_memory(&steps));
        // Into a copy that is not imaged it does.
        steps.push(placed(0x20_0000, &old));
        assert!(steps_write_title_memory(&steps));
        // A copy on the CPU, and work that may write anywhere.
        assert!(steps_write_title_memory(&[Step::Copy(0x40_0000, 0x50_0000, 16)]));
        assert!(steps_write_title_memory(&[Step::Run(super::RunStep::CopyMem {
            dst: 0x40_0000,
            src: 0x50_0000,
            len: 16,
        })]));
        assert!(steps_write_title_memory(&[Step::Run(super::RunStep::Closure(Box::new(|| {})))]));
        assert!(!steps_write_title_memory(&[]));
        assert!(!writes_title_memory(&[]));
    }
}
