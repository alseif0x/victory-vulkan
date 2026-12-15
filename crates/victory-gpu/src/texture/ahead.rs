//! First uploads of textures picked by index on a copy queue of their own
//! (`VICTORY_UPLOAD_AHEAD`): read, detiled and copied by threads of ours as
//! soon as the texture pass has made them, and the slots that wait for them
//! shown when the copy has run. Recorded into the pass's list, as every other
//! upload is, the copy ran with the frame that needs it, so a slot that shows
//! its texture only after its upload ([`crate::descriptor::host::show_after`])
//! was black or grey in that frame, and in the next.
//!
//! Only a texture that no list has used is taken: made in the last second,
//! in the common state, and never asked for an upload before
//! ([`crate::resource::HostTexture::ahead`]). It stays in the common state
//! (a copy queue's copies leave it there), from which the card's shaders read
//! it as any texture.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::Staging;
use crate::object::This;
use crate::resource::HostTexture;

/// [`HostTexture::ahead`]: no upload was asked for yet; one is on its way
/// here; it has run; one was recorded into a list.
pub(crate) const NONE: u8 = 0;
const PENDING: u8 = 1;
const DONE: u8 = 2;
pub(crate) const LISTED: u8 = 3;

/// Bytes of title memory on their way at most: past it uploads go into the
/// lists, as before.
const MOST: u64 = 128 << 20;
/// In-flight byte cap on `<= 32 GiB` hosts (`limited_host_ram()`): 64 MiB
/// avoids cutscene queue spills onto the synchronous frame pass while bounding
/// transient staging RAM.
const MOST_LIMITED: u64 = 64 << 20;
/// Bytes and textures of one submission at most.
const BATCH: (u64, usize) = (16 << 20, 64);

fn in_flight_cap(limited_host_ram: bool) -> u64 {
    if limited_host_ram { MOST_LIMITED } else { MOST }
}

fn worker_count(logical_cpus: usize) -> usize {
    if logical_cpus >= 8 { 3 } else { 2 }
}

/// Whether it is on (`VICTORY_UPLOAD_AHEAD`; off).
pub(crate) fn on() -> bool {
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_UPLOAD_AHEAD") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UPLOAD_AHEAD").is_some_and(|v| v != "0"))
}

/// An upload on its way.
pub(crate) struct Job {
    resource: usize,
    staging: Arc<Staging>,
    copy: Arc<HostTexture>,
    asked: std::time::Instant,
    /// Set once `BYTES` has been decremented in `finish_inner` (or `Drop` if a job
    /// is abandoned before GPU completion), ensuring exact single release.
    bytes_released: std::sync::atomic::AtomicBool,
    /// What to do when it has run; `None`: it has.
    then: Mutex<Option<Vec<Box<dyn FnOnce() + Send>>>>,
}

impl Job {
    fn release_bytes(&self) {
        if !self
            .bytes_released
            .swap(true, std::sync::atomic::Ordering::AcqRel)
        {
            BYTES.fetch_sub(self.staging.read as u64, Relaxed);
        }
    }

    /// Calls `f` when the copy has run: now if it has.
    pub(crate) fn then(&self, f: impl FnOnce() + Send + 'static) {
        let mut then = self.then.lock().unwrap_or_else(|e| e.into_inner());
        match then.as_mut() {
            Some(then) => then.push(Box::new(f)),
            None => {
                drop(then);
                f();
            }
        }
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        self.release_bytes();
    }
}

/// What a texture asked for here gets.
pub(crate) enum Taken {
    /// A job of its own, to be [`send`] once what follows it is added.
    New(Arc<Job>),
    /// One already on its way, or that has run.
    Known(Arc<Job>),
}

static QUEUE: (Mutex<VecDeque<Arc<Job>>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());
/// Those on their way, by host copy ([`HostTexture::serial`]).
static ON_THEIR_WAY: Mutex<Vec<(u64, Arc<Job>)>> = Mutex::new(Vec::new());
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static WAITING_CALLERS: AtomicUsize = AtomicUsize::new(0);
static LANDED: Condvar = Condvar::new();
static BYTES: AtomicU64 = AtomicU64::new(0);
static FLIP_WAKE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

/// Schedules `descriptor::host::flip_now()` on a dedicated coalescing worker thread
/// so `CompletionHub` (`vk-complete`) NEVER executes descriptor builds, texture
/// materialization, or `self.made` / `watch` locks inline while holding `executing = true`.
fn schedule_flip_now() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    static THREAD_OK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STARTED.call_once(|| {
        let made = std::thread::Builder::new().name("vk-flip".into()).spawn(|| {
            crate::cores::keep_off_the_frames_cores("vk-flip");
            loop {
                {
                    let mut pending = FLIP_WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
                    while !*pending {
                        pending = FLIP_WAKE.1.wait(pending).unwrap_or_else(|e| e.into_inner());
                    }
                    *pending = false;
                }
                crate::descriptor::host::flip_now();
            }
        });
        THREAD_OK.store(made.is_ok(), std::sync::atomic::Ordering::Release);
    });
    if THREAD_OK.load(std::sync::atomic::Ordering::Acquire) {
        let mut pending = FLIP_WAKE.0.lock().unwrap_or_else(|e| e.into_inner());
        if !*pending {
            *pending = true;
            FLIP_WAKE.1.notify_one();
        }
    }
}

/// Signals `ahead` workers to skip opportunistic Vulkan batch coalescing and flush
/// immediately whenever `drain()` or `listed()` is waiting for in-flight jobs.
struct WaitingGuard;

impl WaitingGuard {
    fn enter() -> Self {
        WAITING_CALLERS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        {
            let _q = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
            QUEUE.1.notify_all();
        }
        // Flush any uploads deferred onto the next render batch so `drain()`/`listed()`
        // never wait on a render batch while blocking the submit thread.
        if crate::vulkan_bridge::bypass_d3d12() {
            crate::vulkan_bridge::flush_pending_uploads_fire_and_forget();
        }
        Self
    }
}

impl Drop for WaitingGuard {
    fn drop(&mut self) {
        WAITING_CALLERS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Uploads on their way on the copy queue now (zero unless `VICTORY_UPLOAD_AHEAD`
/// is on), for the lines under the frame rate (`crate::loading`).
pub(crate) fn in_flight() -> usize {
    // a display number only, so a relaxed load is enough
    IN_FLIGHT.load(Relaxed)
}
/// Since the start: uploads, bytes, microseconds from the asking until the
/// copy had run, the longest; askings turned down; waits of lists.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Takes the upload of `resource`'s levels from `first` on, `there` of whose
/// bytes are mapped (`u64::MAX`: not known). `allow_existing` is true under
/// Vulkan bypass for mip promotions (`shows_other`) and already-shown
/// `heap_textures` re-uploads where an existing `VulkanTexture` remains visible
/// until the new upload lands. `None`: the list's.
pub(crate) fn take(resource: This, first: u32, there: u64, allow_existing: bool) -> Option<Taken> {
    if on() { claim(resource, first, there, allow_existing) } else { None }
}

fn claim(resource: This, first: u32, there: u64, allow_existing: bool) -> Option<Taken> {
    workers()?;
    let turned_down = || {
        STATS[4].fetch_add(1, Relaxed);
        None
    };
    let copy = crate::resource::host_copy(resource)?;
    if copy.ahead.load(std::sync::atomic::Ordering::Acquire) == PENDING {
        let way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        return way
            .iter()
            .rev()
            .find(|(serial, _)| *serial == copy.serial)
            .and_then(|(_, job)| (job.staging.first <= first).then(|| Taken::Known(job.clone())))
            .or_else(turned_down);
    }
    let vk_bypass = crate::vulkan_bridge::bypass_d3d12();
    let most = in_flight_cap(crate::residency::limited_host_ram());
    if !crate::residency::allow_staging_growth(false)
        || BYTES.load(Relaxed) >= most
        || copy.flags() & 0x7 != 0
        || (!vk_bypass && copy.state.load(Relaxed) != 0)
        || (!vk_bypass && copy.grown.load(Relaxed))
        || copy.tiled.is_some()
        || (!(vk_bypass && allow_existing) && copy.holds.lock().unwrap_or_else(|e| e.into_inner()).is_some())
        || (!vk_bypass && !crate::pool::fresh(&copy.texture))
        || super::host_wrote(resource as usize)
        || crate::resource::is_aliased(resource)
    {
        return turned_down();
    }
    let prev_state = if vk_bypass {
        let mut cur = copy.ahead.load(std::sync::atomic::Ordering::Acquire);
        let mut acquired = false;
        while cur == NONE || cur == DONE || (allow_existing && cur == LISTED) {
            match copy.ahead.compare_exchange(
                cur,
                PENDING,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            ) {
                Ok(_) => {
                    acquired = true;
                    break;
                }
                Err(actual) => cur = actual,
            }
        }
        if !acquired {
            return turned_down();
        }
        cur
    } else {
        if copy
            .ahead
            .compare_exchange(
                NONE,
                PENDING,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .is_err()
        {
            return turned_down();
        }
        NONE
    };
    super::PICKING.set(Some(there));
    let staging = super::staging(resource, &copy, first);
    super::PICKING.set(None);
    let Some(staging) = staging.filter(|s| {
        !s.on_demand
            && !s.is_gpu()
            && !s.movie_plane()
            && (vk_bypass || s.first == s.level0)
            && !s.uploaded.load(Relaxed)
            && s.once.load(Relaxed)
    }) else {
        copy.ahead.store(
            if prev_state == DONE { DONE } else { LISTED },
            std::sync::atomic::Ordering::Release,
        );
        return turned_down();
    };
    if super::no_wait() && super::fill_unlocked() {
        staging.expected.store(if there == u64::MAX { super::mapped_bytes(staging.memory, staging.read) } else { there }, Relaxed);
    }
    BYTES.fetch_add(staging.read as u64, Relaxed);
    let job = Arc::new(Job {
        resource: resource as usize,
        staging,
        copy,
        asked: std::time::Instant::now(),
        bytes_released: std::sync::atomic::AtomicBool::new(false),
        then: Mutex::new(Some(Vec::new())),
    });
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        way.push((job.copy.serial, job.clone()));
        IN_FLIGHT.store(way.len(), std::sync::atomic::Ordering::Release);
    }
    Some(Taken::New(job))
}

/// Sends a job of [`take`] on its way.
pub(crate) fn send(job: &Arc<Job>) {
    QUEUE.0.lock().unwrap_or_else(|e| e.into_inner()).push_back(job.clone());
    QUEUE.1.notify_one();
}

/// Waits until every upload currently on its way here has finished copying
/// and run its completion callbacks (queuing slot flips into `FLIPS`).
/// Returns how many jobs were waited for.
pub(crate) fn drain() -> usize {
    if IN_FLIGHT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return 0;
    }
    let _waiting = WaitingGuard::enter();
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    let waiting = way.len();
    let started = std::time::Instant::now();
    while !way.is_empty() && started.elapsed().as_millis() < 2000 {
        way = LANDED
            .wait_timeout(way, std::time::Duration::from_millis(50))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    waiting
}

/// A list is about to record an upload into `copy`: one on its way here runs
/// first, and no other is taken after it.
pub(crate) fn listed(copy: &HostTexture) {
    if copy.ahead.compare_exchange(NONE, LISTED, Relaxed, Relaxed) != Err(PENDING) {
        return;
    }
    STATS[5].fetch_add(1, Relaxed);
    let _waiting = WaitingGuard::enter();
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    let started = std::time::Instant::now();
    while way.iter().any(|(serial, _)| *serial == copy.serial) && started.elapsed().as_millis() < 1000 {
        way = LANDED.wait_timeout(way, std::time::Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// The copy queue and its threads, made on first use.
fn workers() -> Option<&'static ID3D12CommandQueue> {
    /// Free-threaded.
    struct Queue(ID3D12CommandQueue);
    // SAFETY: a command queue is free-threaded.
    unsafe impl Send for Queue {}
    // SAFETY: as above.
    unsafe impl Sync for Queue {}
    static WORKERS: OnceLock<Option<Queue>> = OnceLock::new();
    WORKERS
        .get_or_init(|| {
            let host = crate::host::host()?;
            // SAFETY: plain object creation.
            let queue: ID3D12CommandQueue = unsafe {
                host.device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        ..Default::default()
                    })
                    .ok()?
            };
            let count = worker_count(
                std::thread::available_parallelism()
                    .map(std::num::NonZeroUsize::get)
                    .unwrap_or(2),
            );
            for n in 0..count {
                let worker = Worker::new(&host.device, queue.clone()).ok()?;
                std::thread::Builder::new()
                    .name(format!("uploads ahead {n}"))
                    .spawn(move || {
                        crate::cores::keep_off_the_frames_cores("uploads ahead");
                        worker.work()
                    })
                    .ok()?;
            }
            Some(Queue(queue))
        })
        .as_ref()
        .map(|q| &q.0)
}

struct Worker {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
}

// SAFETY: a worker's objects are its thread's own; the queue is free-threaded.
unsafe impl Send for Worker {}

impl Worker {
    fn new(device: &ID3D12Device, queue: ID3D12CommandQueue) -> windows::core::Result<Worker> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            Ok(Worker { queue, allocator, list, fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? })
        }
    }

    fn work(self) {
        crate::vulkan_bridge::mark_thread_ahead_worker();
        let mut value = 0;
        loop {
            let mut jobs = Vec::new();
            {
                let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                while queue.is_empty() {
                    queue = QUEUE.1.wait(queue).unwrap_or_else(|e| e.into_inner());
                }
                let mut bytes = 0;
                while bytes < BATCH.0 && jobs.len() < BATCH.1
                    && let Some(job) = queue.pop_front()
                {
                    bytes += job.staging.read as u64;
                    jobs.push(job);
                }
            }
            if crate::vulkan_bridge::bypass_d3d12() {
                const VK_COALESCE_MAX_JOBS: usize = BATCH.1;
                const VK_COALESCE_MAX_BYTES: u64 = BATCH.0;
                const VK_COALESCE_IDLE_WAIT: std::time::Duration =
                    std::time::Duration::from_millis(1);
                const VK_COALESCE_MAX_IDLE: std::time::Duration =
                    std::time::Duration::from_millis(4);
                let mut idle_waited = std::time::Duration::ZERO;
                let mut staged_bytes: u64 = jobs.iter().map(|j| j.staging.read as u64).sum();
                let mut next_idx = 0usize;
                loop {
                    for job in &jobs[next_idx..] {
                        job.staging.refresh();
                        // (A piece handed out without its zeros that the refresh did
                        // not detile whole: zeros before the copy reads it.)
                        job.staging.zero_if_unwritten();
                        if !(super::prelude_recheck() && super::is_host_written(job.resource)) {
                            job.staging.upload_to_vulkan(job.resource);
                        }
                        // Release the CPU detiled staging buffer immediately after copying
                        // into Vulkan `TexStagingChunk`, while keeping `BYTES` charged until
                        // GPU upload completion in `finish_inner` so `MOST = 128 MiB` bounds
                        // in-flight Vulkan staging chunks and prevents `shared` spikes.
                        job.staging.release_cpu_buf_if_exclusive();
                    }
                    next_idx = jobs.len();
                    if jobs.len() >= VK_COALESCE_MAX_JOBS
                        || staged_bytes >= VK_COALESCE_MAX_BYTES
                        || WAITING_CALLERS.load(std::sync::atomic::Ordering::Acquire) > 0
                    {
                        break;
                    }
                    let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                    if queue.is_empty()
                        && WAITING_CALLERS.load(std::sync::atomic::Ordering::Acquire) == 0
                        && idle_waited < VK_COALESCE_MAX_IDLE
                    {
                        let wait_for = VK_COALESCE_IDLE_WAIT.min(VK_COALESCE_MAX_IDLE - idle_waited);
                        let wt0 = std::time::Instant::now();
                        let (q2, _) = QUEUE
                            .1
                            .wait_timeout(queue, wait_for)
                            .unwrap_or_else(|e| e.into_inner());
                        idle_waited += wt0.elapsed();
                        queue = q2;
                    }
                    let mut pulled = false;
                    while staged_bytes < VK_COALESCE_MAX_BYTES
                        && jobs.len() < VK_COALESCE_MAX_JOBS
                        && let Some(job) = queue.pop_front()
                    {
                        staged_bytes += job.staging.read as u64;
                        jobs.push(job);
                        pulled = true;
                    }
                    drop(queue);
                    if !pulled {
                        break;
                    }
                }
                let flush_now = |jobs: Vec<Arc<Job>>| {
                    if let Some(seq) = crate::vulkan_bridge::flush_pending_uploads_async() {
                        crate::vulkan_bridge::defer_on_upload(
                            seq,
                            Box::new(move || finish_inner(jobs, true)),
                        );
                    } else {
                        finish_inner(jobs, true);
                    }
                };
                if WAITING_CALLERS.load(std::sync::atomic::Ordering::SeqCst) > 0 {
                    flush_now(jobs);
                } else {
                    let shared = Arc::new(Mutex::new(Some(jobs)));
                    let shared_cb = Arc::clone(&shared);
                    if crate::vulkan_bridge::defer_on_next_upload_submit(Box::new(move || {
                        let taken = shared_cb
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take();
                        if let Some(jobs) = taken {
                            finish_inner(jobs, true);
                        }
                    })) {
                        // Dekker check: if a `drain()`/`listed()` entered concurrently
                        // right before `defer_on_next_upload_submit` queued `cb`, flush now.
                        if WAITING_CALLERS.load(std::sync::atomic::Ordering::SeqCst) > 0 {
                            crate::vulkan_bridge::flush_pending_uploads_fire_and_forget();
                        }
                    } else {
                        let taken = shared.lock().unwrap_or_else(|e| e.into_inner()).take();
                        if let Some(jobs) = taken {
                            flush_now(jobs);
                        }
                    }
                }
                continue;
            }
            value += 1;
            if let Err(e) = self.copy(&jobs, value) {
                tracing::warn!(error = %e, "uploads ahead did not run");
            }
            finish(jobs);
        }
    }

    fn copy(&self, jobs: &[Arc<Job>], value: u64) -> windows::core::Result<()> {
        for job in jobs {
            job.staging.refresh();
            // (A piece handed out without its zeros that the refresh did
            // not detile whole: zeros before the copy reads it.)
            job.staging.zero_if_unwritten();
            if !(super::prelude_recheck() && super::is_host_written(job.resource)) {
                job.staging.upload_to_vulkan(job.resource);
            }
        }
        // SAFETY: this worker's allocator and list, whose last submission has
        // run; the jobs hold what the list names until after the wait.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            for job in jobs {
                job.record(&self.list);
            }
            self.list.Close()?;
            crate::host::before_send(&self.queue);
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            self.queue.Signal(&self.fence, value)?;
            // (Without an event: this waits.)
            self.fence.SetEventOnCompletion(value, windows::Win32::Foundation::HANDLE::default())?;
        }
        Ok(())
    }
}

impl Job {
    /// # Safety
    /// `list` is an open copy list, and the job lives until it has run.
    unsafe fn record(&self, list: &ID3D12GraphicsCommandList) {
        let (s, texture) = (&self.staging, &self.copy.texture);
        let Some(buf) = &s.buffer else {
            return;
        };
        for (i, footprint) in s.footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: s.first - s.level0 + i as u32 },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(buf) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: s.base + footprint.Offset, ..*footprint },
                },
            };
            // SAFETY: the caller's.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
}

/// The jobs' copies have run.
fn finish(jobs: Vec<Arc<Job>>) {
    finish_inner(jobs, false);
}

fn finish_inner(jobs: Vec<Arc<Job>>, defer_flip: bool) {
    for job in &jobs {
        job.staging.uploaded.store(true, Relaxed);
        job.staging.dirty.store(false, Relaxed);
        job.staging.note_held();
        job.copy.ahead.store(DONE, std::sync::atomic::Ordering::Release);
        job.release_bytes();
    }
    for job in &jobs {
        let us = job.asked.elapsed().as_micros() as u64;
        let n = STATS[0].fetch_add(1, Relaxed) + 1;
        let bytes = STATS[1].fetch_add(job.staging.read as u64, Relaxed) + job.staging.read as u64;
        let all = STATS[2].fetch_add(us, Relaxed) + us;
        let most = STATS[3].fetch_max(us, Relaxed).max(us);
        if n == 1 || n.is_multiple_of(5000) {
            tracing::info!(
                "textures uploaded ahead of the lists (VICTORY_UPLOAD_AHEAD=1), since the start: {n}, {} MB, {:.1} ms from the asking until they were there, the longest {:.0}; {} turned down, {} waited for by lists",
                bytes >> 20,
                all as f64 / n as f64 / 1e3,
                most as f64 / 1e3,
                STATS[4].load(Relaxed),
                STATS[5].load(Relaxed)
            );
        }
        let then = job.then.lock().unwrap_or_else(|e| e.into_inner()).take();
        for f in then.into_iter().flatten() {
            f();
        }
    }
    // Remove from `ON_THEIR_WAY` only after `job.then` callbacks have queued
    // their `FLIPS` entries so `drain()` observes every flip ready to apply.
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        way.retain(|(_, j)| !jobs.iter().any(|done| Arc::ptr_eq(j, done)));
        IN_FLIGHT.store(way.len(), std::sync::atomic::Ordering::Release);
        LANDED.notify_all();
    }
    if defer_flip {
        schedule_flip_now();
    } else {
        crate::descriptor::host::flip_now();
    }
}

/// Whether `resource`'s host copy was filled here: no list still brings what
/// it shows.
pub(crate) fn there(resource: This) -> bool {
    crate::resource::made_copy(resource).is_some_and(|copy| copy.ahead.load(Relaxed) == DONE)
}

/// Resets `DONE` -> `LISTED` when Vulkan LRU evicts a texture so future draws
/// re-upload it rather than assuming its ahead-upload is still resident.
pub(crate) fn mark_vk_evicted(copy: &HostTexture) {
    let _ = copy.ahead.compare_exchange(DONE, LISTED, Relaxed, Relaxed);
}

/// Whether a buffer staged for one upload of the texture pass is read by
/// threads of ours as soon as the pass lets go of it, not at the list's
/// submission (`VICTORY_TEXTURE_READ_AHEAD=1`, off by default; with it unset
/// nothing is queued and every such buffer is read at its submission, on
/// the wide threads, as before).
///
/// Where the bytes are: title memory -> the staging buffer (an upload
/// heap, detiled) -> the texture on the card. No hop is added or repeated:
/// the read into the staging buffer moves from the submission to here, and
/// the submission's refresh of a filled buffer returns at once. Only for a
/// buffer the pass took a fingerprint of for a later look (a write between
/// this read and the submission shows there), not one of a bake (exact)
/// nor one a table draw keeps watched. The saving is an upper bound of
/// 12-20 ms a frame of the wide threads' time in ray-traced streaming,
/// 1-5 ms without (bakes' uploads not counted), and it is the submit
/// thread's time, while that thread mostly stands waiting for translation:
/// not frame time. On the frame line "textures" rises by what moves here
/// (refreshes in front no longer subtract it); "copies" and the refreshes'
/// flushes fall; "a texture picked by index changed after its upload" and
/// "waiting for a texture another thread is refreshing" must not rise.
pub(crate) fn read_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_READ_AHEAD").is_some_and(|v| v == "1"))
}

/// Bytes of staging buffers queued for reading at most: past it a buffer
/// is read at its submission, as before.
const READ_MOST: u64 = 64 << 20;

/// The buffers to read and their bytes; the two threads wait on it.
static READS: (Mutex<(VecDeque<Arc<Staging>>, u64)>, Condvar) = (Mutex::new((VecDeque::new(), 0)), Condvar::new());
/// Since the last line: buffers queued, read here, their MB in bytes, filled
/// first by a submission, held back by the guards, turned away full.
static READ_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Queues `staging` for a read ahead of its submission ([`read_ahead`]),
/// on the pass's thread; never waits. Not queued when full, or when the
/// threads could not be started.
pub(crate) fn read_soon(staging: Arc<Staging>) {
    static STARTED: OnceLock<bool> = OnceLock::new();
    let started = *STARTED.get_or_init(|| {
        (0..2).fold(false, |any, n| {
            let spawned = std::thread::Builder::new().name(format!("textures read ahead {n}")).spawn(read_worker).is_ok();
            any | spawned
        })
    });
    if !started {
        return;
    }
    let bytes = staging.read as u64;
    {
        let mut reads = READS.0.lock().unwrap_or_else(|e| e.into_inner());
        if !fits(reads.1, bytes) {
            READ_STATS[5].fetch_add(1, Relaxed);
            return;
        }
        reads.1 += bytes;
        reads.0.push_back(staging);
    }
    READ_STATS[0].fetch_add(1, Relaxed);
    READS.1.notify_one();
}

/// Whether `bytes` more fit beside `queued` ([`READ_MOST`]).
fn fits(queued: u64, bytes: u64) -> bool {
    queued.saturating_add(bytes) <= READ_MOST
}

/// A thread of [`read_soon`]'s: reads one buffer at a time, under the
/// buffer's own lock, as the submission would.
fn read_worker() {
    loop {
        let staging = {
            let mut reads = READS.0.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(staging) = reads.0.pop_front() {
                    reads.1 = reads.1.saturating_sub(staging.read as u64);
                    break staging;
                }
                reads = READS.1.wait(reads).unwrap_or_else(|e| e.into_inner());
            }
        };
        match staging.refresh_soon() {
            Some(true) => {
                READ_STATS[1].fetch_add(1, Relaxed);
                READ_STATS[2].fetch_add(staging.read as u64, Relaxed);
            }
            Some(false) => {
                READ_STATS[3].fetch_add(1, Relaxed);
            }
            None => {
                READ_STATS[4].fetch_add(1, Relaxed);
            }
        }
    }
}

/// The read-ahead numbers since the last line, per frame, with the switch.
pub(crate) fn read_ahead_line(frames: f64) {
    if !read_ahead() || frames <= 0.0 {
        return;
    }
    let [queued, read, bytes, first, held, full] = [0, 1, 2, 3, 4, 5].map(|i| READ_STATS[i].swap(0, Relaxed) as f64 / frames);
    // like the lines next to it, say nothing in menus and quiet frames
    if queued + read + first + held + full == 0.0 {
        return;
    }
    tracing::info!(
        "texture uploads of the lists read ahead of their submission (VICTORY_TEXTURE_READ_AHEAD=1), per frame: {queued:.1} queued, \
         {read:.1} read ahead ({:.1} MB), {first:.1} the submission filled first, {held:.1} held back (read once no more, exact \
         or uploaded), {full:.1} left to the submission with the queue full",
        bytes / 1e6
    );
}

/// The state of [`HostTexture::ahead`] of a new host copy.
pub(crate) fn fresh() -> AtomicU8 {
    AtomicU8::new(NONE)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The queue for reads ahead holds at most its bytes; a buffer past
    /// them is left to its submission.
    #[test]
    fn reads_ahead_fit_their_bound() {
        assert!(fits(0, READ_MOST));
        assert!(fits(READ_MOST - 1, 1));
        assert!(!fits(READ_MOST, 1));
        assert!(!fits(1, u64::MAX));
    }

    #[test]
    fn in_flight_cap_and_worker_count_scale_for_streaming() {
        assert_eq!(in_flight_cap(true), 64 << 20);
        assert_eq!(in_flight_cap(false), 128 << 20);
        assert_eq!(worker_count(1), 2);
        assert_eq!(worker_count(4), 2);
        assert_eq!(worker_count(7), 2);
        assert_eq!(worker_count(8), 3);
        assert_eq!(worker_count(12), 3);
    }

    /// The texels of a placed texture arrive by the copy queue, all levels of
    /// them, and what waits for them is called then; a second asking finds the
    /// first on its way, and a later one is the list's.
    #[test]
    fn a_placed_texture_is_filled_ahead_of_the_lists() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(host) = crate::host::host() else { return };
        // 256x256 BC7, nine levels.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { (0..whole).for_each(|i| at.add(i).write((i * 13 + i / 509) as u8)) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        if !crate::pool::fresh(&copy.texture) {
            return;
        }
        assert!(!there(texture));
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX, false) else { panic!("not taken") };
        let (told, heard) = std::sync::mpsc::channel();
        let also = told.clone();
        let Some(Taken::Known(same)) = claim(texture, 0, u64::MAX, false) else { panic!("not known") };
        assert!(Arc::ptr_eq(&job, &same));
        job.then(move || told.send(1).unwrap());
        same.then(move || also.send(2).unwrap());
        send(&job);
        let wait = std::time::Duration::from_secs(20);
        assert_eq!((heard.recv_timeout(wait), heard.recv_timeout(wait)), (Ok(1), Ok(2)));
        assert!(there(texture) && claim(texture, 0, u64::MAX, false).is_none());
        // Level 0 as the card has it, and as the layout says.
        let layout = crate::resource::texture_memory(texture)
            .and_then(|(_, d)| crate::resource::texture_layout(&d).map(|t| t.planes[0].layout.clone()))
            .unwrap();
        let (pitch, rows) = (1024usize, 64usize);
        let mut expected = vec![0u8; pitch * rows];
        // SAFETY: the memory above.
        let tiled = unsafe { std::slice::from_raw_parts(at, whole) };
        layout.detile(tiled, 0, 0, &mut expected, pitch, pitch * rows).unwrap();
        let back = host.read_back_buffer((pitch * rows) as u64).unwrap();
        let list = host.new_list().unwrap();
        list.close();
        list.reset();
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(98),
                Width: 256,
                Height: 256,
                Depth: 1,
                RowPitch: pitch as u32,
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&back) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list, live resources; the mapping spans the buffer.
        unsafe {
            list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.close();
            host.execute(&[&list]);
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let seen = std::slice::from_raw_parts(data.cast::<u8>(), pitch * rows);
            assert!(seen == expected.as_slice(), "level 0's blocks");
            back.Unmap(0, None);
        }
    }

    #[test]
    fn drain_waits_until_then_callbacks_have_run() {
        use std::sync::atomic::AtomicBool;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(_host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 128, 0, 128, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays for the test.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(at, 0x5a, whole) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        if !crate::pool::fresh(&copy.texture) {
            return;
        }
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX, false) else { panic!("not taken") };
        let ran = Arc::new(AtomicBool::new(false));
        let flag = ran.clone();
        job.then(move || flag.store(true, std::sync::atomic::Ordering::Release));
        send(&job);
        assert!(drain() >= 1);
        assert!(ran.load(std::sync::atomic::Ordering::Acquire), "job.then callback must run before drain() returns");
        assert_eq!(drain(), 0);
    }
}
