//! Host-memory admission for speculative texture work and reusable upload storage.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
static PRESSURED: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

pub(crate) fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the API initializes the fields of a correctly sized structure.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

/// The PC's physical memory in bytes, all of it and what is free now; for
/// the log's line about the PC a run had. `None` when Windows does not say.
pub(crate) fn physical_memory() -> Option<(u64, u64)> {
    memory_status().map(|s| (s.ullTotalPhys, s.ullAvailPhys))
}

/// What is left to commit, as the layer's decisions count it: what is left
/// under the system's commit limit now, plus what its pagefiles may still
/// grow by ([`commit_growth`]).
fn available_commit(status: &MEMORYSTATUSEX) -> u64 {
    status.ullAvailPageFile.saturating_add(commit_growth(status))
}

/// How much more the system's commit limit can grow: Windows grows a
/// system-managed pagefile (the default) when commit reaches the limit, up to
/// three times the RAM (at least 4 GB) and an eighth of its volume, and a
/// custom one up to its maximum. Counting only the limit of the moment, the
/// layer declared "host memory pressure" with 0.9 GB left to commit while 23
/// GB of RAM was free (RTX 5070 Ti PC, 61.6 GB RAM, a 7.9 GB system-managed
/// pagefile that Windows grew to 13 GB in the same run), and then held
/// texture uploads to 16 MB a frame (textures late) and swept
/// every 1.5 s (stutter). What a pagefile can still grow by is also held to
/// the free space of its volume, less 8 GB. Read from `HKLM\SYSTEM\
/// CurrentControlSet\Control\Session Manager\Memory Management\PagingFiles`;
/// the free space is looked at again every 5 s.
/// `VICTORY_COMMIT_GROWTH=0`: the limit of the moment alone, as before.
pub(crate) fn commit_growth(status: &MEMORYSTATUSEX) -> u64 {
    static OFF: OnceLock<bool> = OnceLock::new();
    if *OFF.get_or_init(|| std::env::var_os("VICTORY_COMMIT_GROWTH").is_some_and(|v| v == "0")) {
        return 0;
    }
    static FILES: OnceLock<Vec<Pagefile>> = OnceLock::new();
    let files = FILES.get_or_init(|| {
        let files = pagefiles();
        let said: Vec<String> = files
            .iter()
            .map(|f| match f.max_mb {
                Some(mb) => format!("{} up to {mb} MB", f.root),
                None => format!("{} system-managed", f.root),
            })
            .collect();
        tracing::info!(
            pagefiles = ?said,
            commit_limit_mib = status.ullTotalPageFile >> 20,
            "pagefiles: commit can grow beyond the limit of the moment (VICTORY_COMMIT_GROWTH=0: not counted)"
        );
        files
    });
    if files.is_empty() {
        return 0;
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    // The ceilings are what the 5 s look caches; the growth is worked out
    // from the status of each call, so a pagefile Windows grew in between is
    // not counted twice (in the limit and in a stored difference).
    static MOST: AtomicU64 = AtomicU64::new(0);
    static ROOM: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::coarse_ms();
    let next = NEXT.load(Ordering::Relaxed);
    if now >= next && NEXT.compare_exchange(next, now.saturating_add(5000), Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        let mut most = 0u64;
        let mut room = 0u64;
        let mut roots: Vec<&str> = Vec::new();
        for file in files {
            let Some((total, free)) = volume_space(&file.root) else { continue };
            most += match file.max_mb {
                Some(mb) => mb * MIB,
                None => (3 * status.ullTotalPhys).max(4 * GIB).min(total / 8),
            };
            if !roots.contains(&file.root.as_str()) {
                roots.push(&file.root);
                room += free.saturating_sub(8 * GIB);
            }
        }
        MOST.store(most, Ordering::Relaxed);
        ROOM.store(room, Ordering::Relaxed);
    }
    growth_within(MOST.load(Ordering::Relaxed), ROOM.load(Ordering::Relaxed), status.ullTotalPageFile, status.ullTotalPhys)
}

/// What the pagefiles can still grow by: their largest sizes together
/// (`most`) less their size now (the commit limit less the RAM, near
/// enough), and no more than the free space of their volumes (`room`).
fn growth_within(most: u64, room: u64, total_page_file: u64, total_phys: u64) -> u64 {
    most.saturating_sub(total_page_file.saturating_sub(total_phys)).min(room)
}

/// A pagefile of the system's: its volume (`C:\`) and its largest size in MB
/// (`None`: system-managed).
struct Pagefile {
    root: String,
    max_mb: Option<u64>,
}

/// The system's pagefiles, from the registry (empty if it cannot be read).
fn pagefiles() -> Vec<Pagefile> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_MULTI_SZ, RegGetValueW};
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let key = wide(r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management");
    let value = wide("PagingFiles");
    let mut bytes = 0u32;
    // SAFETY: a size query, then the read into a buffer of that size.
    let sized = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_MULTI_SZ,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut bytes,
        )
    };
    if sized != 0 || bytes == 0 {
        return Vec::new();
    }
    let mut buffer = vec![0u16; (bytes as usize).div_ceil(2)];
    // SAFETY: as above; the buffer holds `bytes` bytes.
    let read = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_MULTI_SZ,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if read != 0 {
        return Vec::new();
    }
    let system_drive = std::env::var("SystemDrive").unwrap_or_else(|_| "C:".into());
    let len = (bytes as usize / 2).min(buffer.len());
    String::from_utf16_lossy(&buffer[..len]).split('\0').filter_map(|entry| parse_pagefile(entry, &system_drive)).collect()
}

/// One `PagingFiles` entry: `<path> [<initial MB> <max MB>]`. No sizes, or a
/// maximum of 0: system-managed; `?:\pagefile.sys`: managed automatically,
/// on the system drive.
fn parse_pagefile(entry: &str, system_drive: &str) -> Option<Pagefile> {
    let mut parts = entry.split_whitespace();
    let path = parts.next()?;
    let drive = path.get(..2).filter(|d| d.ends_with(':'))?;
    let drive = if drive.starts_with('?') { system_drive.get(..2)? } else { drive };
    let sizes: Vec<u64> = parts.filter_map(|p| p.parse().ok()).collect();
    let max_mb = match sizes.as_slice() {
        [_, max] if *max > 0 => Some(*max),
        _ => None,
    };
    Some(Pagefile { root: format!(r"{}\", drive.to_ascii_uppercase()), max_mb })
}

/// A volume's size and its free space, in bytes.
fn volume_space(root: &str) -> Option<(u64, u64)> {
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let wide: Vec<u16> = root.encode_utf16().chain([0]).collect();
    let (mut free, mut total, mut total_free) = (0u64, 0u64, 0u64);
    // SAFETY: a path and three out-values of ours.
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, &mut total, &mut total_free) } != 0;
    ok.then_some((total, free))
}

// The texture sweep may run for seconds inside a single submitted frame.
static NEXT_COMMIT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static AVAILABLE_PHYSICAL: AtomicU64 = AtomicU64::new(u64::MAX);
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        RETRY_UPLOAD_AT.fetch_max(crate::host::coarse_ms().saturating_add(500), Ordering::Relaxed);
    }
}

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn upload_refused() -> bool {
    crate::host::coarse_ms() < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
}

fn sample_memory(now: u64) -> (u64, u64) {
    let next = NEXT_COMMIT_SAMPLE.load(Ordering::Relaxed);
    if now >= next
        && NEXT_COMMIT_SAMPLE
            .compare_exchange(next, now.saturating_add(32), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        && let Some(status) = memory_status()
    {
        AVAILABLE_COMMIT.store(available_commit(&status), Ordering::Relaxed);
        AVAILABLE_PHYSICAL.store(status.ullAvailPhys, Ordering::Relaxed);
    }
    (AVAILABLE_PHYSICAL.load(Ordering::Relaxed), AVAILABLE_COMMIT.load(Ordering::Relaxed))
}

fn sample_commit(now: u64) -> u64 {
    sample_memory(now).1
}

/// Whether the shared GPU memory budget is under 10 GiB (7.2 GB on a
/// 16 GB PC) and card memory can be mapped by the CPU. Then windows and sends
/// default to card memory (`VICTORY_WINDOWS_BAR_MB=4096`, `VICTORY_SEND_BAR=1`).
pub(crate) fn shared_is_small() -> bool {
    static SMALL: OnceLock<bool> = OnceLock::new();
    *SMALL.get_or_init(|| {
        let Some(host) = crate::host::host() else { return false };
        let small = host.video_memory().is_some_and(|[_, _, budget, _]| small_budget(budget)) && host.mapped_card_memory();
        if small {
            tracing::info!("small shared GPU memory budget: windows and sends go to card memory (VICTORY_WINDOWS_BAR_MB=0, VICTORY_SEND_BAR=0 to opt out)");
        }
        small
    })
}

fn small_budget(budget: u64) -> bool {
    budget != 0 && budget < 10 * GIB
}

fn has_upload_reserve(commit: u64, bake: bool) -> bool {
    // Keep a protective floor against Rust/game OOM aborts without starving
    // bindless world textures or one-shot ped decoration bakes when steady-state
    // commit headroom sits in the 1-4 GiB range on 32 GiB hosts.
    commit >= if bake { 256 * MIB } else { 512 * MIB }
}

fn has_growth_reserve(commit: u64, bake: bool) -> bool {
    // Growing a fresh 64 MiB upload block for speculative bindless prefetch
    // requires more headroom than reusing slices already committed inside the
    // staging pool.
    commit >= if bake { 256 * MIB } else { 1024 * MIB }
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_upload_reserve(sample_commit(now), bake)
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    // A new block is more of the shared memory; a bake is let through as it is
    // for commit, as its textures cannot wait.
    if !bake && shared_room() == SharedRoom::Critical {
        return false;
    }
    has_growth_reserve(sample_commit(now), bake)
}

pub(crate) fn limited_host_ram() -> bool {
    static LIMITED: OnceLock<bool> = OnceLock::new();
    *LIMITED.get_or_init(|| memory_status().is_some_and(|s| s.ullTotalPhys <= 32 * GIB))
}

/// PCs with under 24 GiB of RAM. Windows lets a card share at most half the
/// RAM, and the L0 caches of ours — the pools of upload and shared buffers,
/// the submission send spares, the buffers made ahead — add up past what is
/// left over for the game there: a 16 GB PC reached the 8 GiB shared cap in
/// ~95 s of world load and died on a host command list (`0x8007000E`,
/// issue #1520; the launcher's auto cap for them, 85a529b, was lost when the
/// script became a shim). Every default sized by this keeps its switch, and
/// an explicit switch decides as before. RAM that cannot be read is not
/// small: nothing is scaled then, as the launcher did before.
pub(crate) fn small_host_ram() -> bool {
    static SMALL: OnceLock<bool> = OnceLock::new();
    *SMALL.get_or_init(|| memory_status().is_some_and(|s| s.ullTotalPhys < 24 * GIB))
}

/// The default of a switch whose size follows [`small_host_ram`]: the value
/// read decides when given, else the small host's value or the large one's.
pub(crate) fn scaled_default(found: Option<u64>, small: u64, large: u64) -> u64 {
    scaled_default_with(small_host_ram(), found, small, large)
}

/// [`scaled_default`] with the host size a parameter, so a test can replay it.
fn scaled_default_with(small_ram: bool, found: Option<u64>, small: u64, large: u64) -> u64 {
    found.unwrap_or(if small_ram { small } else { large })
}

fn next_pressure(was: bool, physical: u64, commit: u64) -> bool {
    if was {
        physical < 2560 * MIB || commit < 4096 * MIB
    } else {
        physical <= 1536 * MIB || commit <= 3072 * MIB
    }
}

fn is_hard_commit_pressure(physical: u64, commit: u64) -> bool {
    commit <= 4096 * MIB || physical <= 1024 * MIB
}

/// How full the PC's memory that the card may use is (the shared group of the
/// system's video memory budget). Windows lets a card take about half the RAM
/// there, upload and shared buffers, host command lists and their allocators
/// all count against it, and a call that finds it full answers
/// `E_OUTOFMEMORY` while commit and the pagefile still have room (a 16 GB PC
/// with an 8 GB card ran its shared use from 0.6 to 6.2 of 7.5 GB in a minute
/// and then could not make a command list). The order is the order of
/// severity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum SharedRoom {
    /// Room enough: nothing is held back.
    Plenty,
    /// From 80 % of the budget in use: pools shrink to one block, texture
    /// prefetch is limited, idle storage is let go sooner.
    Tight,
    /// From 92 % in use, or with the PC's own RAM nearly gone: pools are
    /// emptied and new storage waits.
    Critical,
}

impl SharedRoom {
    /// The word the log uses for the room.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Plenty => "plenty",
            Self::Tight => "tight",
            Self::Critical => "critical",
        }
    }

    fn from_u8(value: u8) -> Self {
        match value {
            0 => Self::Plenty,
            1 => Self::Tight,
            _ => Self::Critical,
        }
    }
}

/// The room from the shared group's budget and use and the PC's free RAM,
/// given the room it was in (so it does not flap at a line). A budget under
/// 1 GiB is not judged (an answer that small is not one we can hold a line
/// against). `Critical` begins at 92 % of the budget in use or under 512 MiB
/// of RAM free and ends at 88 % and 768 MiB; `Tight` begins at 80 % and ends
/// at 75 %, also when coming down from `Critical`.
fn shared_room_of(was: SharedRoom, budget: u64, used: u64, physical_free: u64) -> SharedRoom {
    if budget < GIB {
        return SharedRoom::Plenty;
    }
    // In 128 bits, so a use of any size cannot overflow the product.
    let at = |percent: u64| u128::from(used) * 100 >= u128::from(budget) * u128::from(percent);
    let critical = if was == SharedRoom::Critical {
        at(88) || physical_free < 768 * MIB
    } else {
        at(92) || physical_free < 512 * MIB
    };
    if critical {
        SharedRoom::Critical
    } else if if was >= SharedRoom::Tight { at(75) } else { at(80) } {
        SharedRoom::Tight
    } else {
        SharedRoom::Plenty
    }
}

/// Whether a buffer of `size` bytes fits under the ceiling: 96 % of the
/// shared budget, counting the use at the last look (`used`) and what was
/// admitted since (`since`). The 4 % left is for the driver's own
/// allocations, the command lists first. A budget under 1 GiB is not
/// judged.
fn shared_fits(budget: u64, used: u64, since: u64, size: u64) -> bool {
    budget < GIB || used.saturating_add(since).saturating_add(size) <= budget / 100 * 96
}

/// What the layer takes as the room left for new storage: the smaller of the
/// PC's free RAM and what is left to commit, and from `Tight` on also what is
/// left of the shared budget.
fn headroom_of(physical: u64, commit: u64, room: SharedRoom, shared_left: u64) -> u64 {
    let head = physical.min(commit);
    if room >= SharedRoom::Tight { head.min(shared_left) } else { head }
}

/// The shared group's budget, its use at the last look, and the bytes of
/// buffers admitted since that look ([`shared_admit`]).
static SHARED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// The room now, as [`SharedRoom`] in a byte.
static ROOM: AtomicU8 = AtomicU8::new(0);
/// What [`next_pressure`] said at the last look, apart from the shared room.
static PLAIN: AtomicBool = AtomicBool::new(false);
/// Buffers not made for the ceiling, and their bytes.
static SHARED_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The guard of the shared memory (`VICTORY_SHARED_GUARD=0` turns it off: the
/// room stays `Plenty` and every buffer is admitted, as before the guard).
/// Read once.
fn guard_on() -> bool {
    crate::toggled!("VICTORY_SHARED_GUARD")
}

/// The most the shared budget is taken as, in bytes (`VICTORY_SHARED_BUDGET_MB=<n>`,
/// 1024 at least; not given: what the system says). It lets the guard be
/// tried on a PC that has plenty of memory. Read once.
fn shared_budget_cap() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let mb = std::env::var("VICTORY_SHARED_BUDGET_MB").ok()?.trim().parse::<u64>().ok()?.max(1024);
        tracing::info!(mb, "the PC's memory the card may use: no more than this is taken as the budget (VICTORY_SHARED_BUDGET_MB)");
        Some(mb * MIB)
    })
}

/// Asks the system for the shared group's budget and use, keeps both and
/// starts the count of bytes admitted since. `None` when there is no host or
/// the system does not answer.
fn shared_look() -> Option<(u64, u64)> {
    let [_, _, budget, used] = crate::host::host_made()?.video_memory()?;
    let budget = shared_budget_cap().map_or(budget, |cap| budget.min(cap));
    SHARED[0].store(budget, Ordering::Relaxed);
    SHARED[1].store(used, Ordering::Relaxed);
    SHARED[2].store(0, Ordering::Relaxed);
    Some((budget, used))
}

/// The room at the last look ([`refresh`]).
pub(crate) fn shared_room() -> SharedRoom {
    SharedRoom::from_u8(ROOM.load(Ordering::Relaxed))
}

/// For the memory sample: the shared budget, its use at the last look, the
/// room (0 plenty, 1 tight, 2 critical), the buffers refused for the ceiling
/// and their bytes.
pub(crate) fn shared_figures() -> [u64; 5] {
    [
        SHARED[0].load(Ordering::Relaxed),
        SHARED[1].load(Ordering::Relaxed),
        u64::from(ROOM.load(Ordering::Relaxed)),
        SHARED_REFUSED[0].load(Ordering::Relaxed),
        SHARED_REFUSED[1].load(Ordering::Relaxed),
    ]
}

/// Whether a buffer of `size` bytes of the PC's memory the card may use can
/// be made (see [`shared_fits`]). Asked by the places that make upload and
/// shared buffers, from any thread. With the stored figures (the last look and
/// what was admitted since) it admits; if they say no it looks again, as they
/// may be old, and decides on that. No answer from the system admits. A
/// buffer admitted is added to the bytes since the look. A refusal is
/// counted by the caller that gives up ([`shared_refused`]).
pub(crate) fn shared_admit(size: u64) -> bool {
    if !guard_on() {
        return true;
    }
    let [budget, used, since] = [0, 1, 2].map(|i| SHARED[i].load(Ordering::Relaxed));
    if shared_fits(budget, used, since, size) {
        SHARED[2].fetch_add(size, Ordering::Relaxed);
        return true;
    }
    let Some((budget, used)) = shared_look() else { return true };
    if shared_fits(budget, used, 0, size) {
        SHARED[2].fetch_add(size, Ordering::Relaxed);
        return true;
    }
    false
}

/// A buffer of `size` bytes that is not made for the ceiling, counted once for
/// the memory sample ([`shared_figures`]). Kept apart from [`shared_admit`],
/// which one buffer asks more than once.
pub(crate) fn shared_refused(size: u64) {
    SHARED_REFUSED[0].fetch_add(1, Ordering::Relaxed);
    SHARED_REFUSED[1].fetch_add(size, Ordering::Relaxed);
}

/// Called by the once-per-second submission sweep. A failed sample keeps the last good state.
pub(crate) fn refresh() {
    let Some(status) = memory_status() else { return };
    let (physical, commit) = (status.ullAvailPhys, available_commit(&status));
    AVAILABLE_PHYSICAL.store(physical, Ordering::Relaxed);
    AVAILABLE_COMMIT.store(commit, Ordering::Relaxed);
    // The shared group: its budget and use now, and the room they put us in.
    // No answer from the system (or the guard off) leaves the room as it was.
    if guard_on()
        && let Some((budget, used)) = shared_look()
    {
        let was = shared_room();
        let room = shared_room_of(was, budget, used, physical);
        if room != was {
            ROOM.store(room as u8, Ordering::Relaxed);
            let [windows, window_bytes, copies, card_sides, window_card, private_cpu] = crate::shadow::shared_bytes();
            let (budget_mib, used_mib, physical_free_mib) = (budget >> 20, used >> 20, physical >> 20);
            if room > was {
                tracing::warn!(
                    room = room.name(),
                    was = was.name(),
                    budget_mib,
                    used_mib,
                    physical_free_mib,
                    windows,
                    window_mib = window_bytes >> 20,
                    copies_mib = copies >> 20,
                    card_copy_sides_mib = card_sides >> 20,
                    window_card_mib = window_card >> 20,
                    private_cpu_mib = private_cpu >> 20,
                    "the PC's memory the card may use is filling up"
                );
            } else {
                tracing::info!(
                    room = room.name(),
                    was = was.name(),
                    budget_mib,
                    used_mib,
                    physical_free_mib,
                    windows,
                    window_mib = window_bytes >> 20,
                    copies_mib = copies >> 20,
                    "the PC's memory the card may use has room again"
                );
            }
        }
    }
    let room = shared_room();
    let shared_left = SHARED[0].load(Ordering::Relaxed).saturating_sub(SHARED[1].load(Ordering::Relaxed));
    HEADROOM.store(headroom_of(physical, commit, room, shared_left), Ordering::Relaxed);
    // The pressure of free RAM and commit keeps its own memory of itself
    // ([`PLAIN`]), so the shared room cannot hold it on or off.
    let plain = next_pressure(PLAIN.load(Ordering::Relaxed), physical, commit);
    PLAIN.store(plain, Ordering::Relaxed);
    let pressure = plain || room >= SharedRoom::Tight;
    let was = pressured();
    if pressure != was {
        PRESSURED.store(pressure, Ordering::Relaxed);
        if pressure {
            tracing::warn!(
                pid = std::process::id(),
                frame = crate::frame::current(),
                physical_free_mib = physical >> 20,
                available_commit_mib = commit >> 20,
                buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
                texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
                spare_scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                game_filled_gpu_texture_mib = crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
                shared_room = room.name(),
                "host memory pressure: limiting texture prefetch and idle upload storage"
            );
        } else {
            tracing::info!(physical_free_mib = physical >> 20, available_commit_mib = commit >> 20, "host memory pressure cleared");
        }
    }
}

pub(crate) fn headroom() -> Option<u64> {
    let bytes = HEADROOM.load(Ordering::Relaxed);
    (bytes != u64::MAX).then_some(bytes)
}

/// The PC's memory free now, in bytes (0 if Windows does not say).
pub(crate) fn physical_free() -> u64 {
    memory_status().map_or(0, |s| s.ullAvailPhys)
}

pub(crate) fn pressured() -> bool {
    PRESSURED.load(Ordering::Relaxed)
}

/// How long host copies of placed textures whose title memory is no longer
/// mapped may stay cached, when the PC's own memory is tight: 5 s below a
/// quarter of RAM (at most 16 GiB left), 1 s below 8 GiB. `None`: enough
/// host memory, keep the card's 10-minute rule.
///
/// The card's rule ([`crate::host::vram_keep_below`]) only looks at VRAM;
/// on a 64 GB host with 14 GB left it kept 12.8 GB of host textures, 5.2 GB
/// of them for title memory that was unmapped. Only unmapped copies are
/// taken, so mapped, hot textures keep the full cache.
/// `VICTORY_HOST_TEXTURE_SWEEP=0` restores the card-only rule.
pub(crate) fn host_texture_idle_ms() -> Option<u64> {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_HOST_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return None;
    }
    host_texture_idle_for(headroom()?, total_physical())
}

pub(crate) fn host_room_low() -> bool {
    host_texture_idle_ms().is_some()
}

fn total_physical() -> u64 {
    static TOTAL: OnceLock<u64> = OnceLock::new();
    *TOTAL.get_or_init(|| memory_status().map_or(0, |s| s.ullTotalPhys))
}

fn host_texture_idle_for(head: u64, total: u64) -> Option<u64> {
    if total == 0 {
        return None;
    }
    let line = (total / 4).min(16 * GIB);
    if head < 8 * GIB {
        Some(1_000)
    } else if head < line {
        Some(5_000)
    } else {
        None
    }
}

/// True when OS commit headroom is critically low (< 1.5 GiB), an allocation
/// just failed with `E_OUTOFMEMORY`, or the PC's memory the card may use is
/// nearly full ([`SharedRoom::Critical`]), requiring emergency throttling.
pub(crate) fn critical_commit() -> bool {
    let now = crate::host::coarse_ms();
    now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || sample_commit(now) < 1536 * MIB || shared_room() == SharedRoom::Critical
}

/// True only when commit headroom (`<= 4096 MiB`) or physical free RAM
/// (`<= 1024 MiB`) is genuinely tight (or after a recent `E_OUTOFMEMORY` /
/// `SharedRoom::Critical`), keeping `VICTORY_TEXTURE_CATCHUP=1` alive on
/// 32 GiB hosts that still have > 4 GiB commit and > 1 GiB free physical RAM.
pub(crate) fn hard_commit_pressure() -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || shared_room() == SharedRoom::Critical {
        return true;
    }
    let (physical, commit) = sample_memory(now);
    is_hard_commit_pressure(physical, commit)
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
pub(crate) fn prefetch_limit(bytes: u64, pressure: bool, critical: bool, limited: bool, staging: u64) -> u64 {
    if critical {
        bytes.min(16 << 20)
    } else if pressure || (limited && staging >= GIB) {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pagefile_entries_say_their_volume_and_largest_size() {
        let f = parse_pagefile(r"?:\pagefile.sys", "C:").unwrap();
        assert_eq!((f.root.as_str(), f.max_mb), (r"C:\", None));
        let f = parse_pagefile(r"d:\pagefile.sys 0 0", "C:").unwrap();
        assert_eq!((f.root.as_str(), f.max_mb), (r"D:\", None));
        let f = parse_pagefile(r"C:\pagefile.sys 16384 49152", "C:").unwrap();
        assert_eq!((f.root.as_str(), f.max_mb), (r"C:\", Some(49152)));
        assert!(parse_pagefile("", "C:").is_none());
    }

    #[test]
    fn bake_and_lookahead_leave_room_for_live_game_allocations() {
        for (commit, bake, lookahead, growth) in [
            (128 * MIB, false, false, false),
            (256 * MIB, true, false, false),
            (512 * MIB, true, true, false),
            (768 * MIB, true, true, false),
            (1024 * MIB, true, true, true),
        ] {
            assert_eq!(has_upload_reserve(commit, true), bake);
            assert_eq!(has_upload_reserve(commit, false), lookahead);
            assert_eq!(has_growth_reserve(commit, false), growth);
        }
    }

    #[test]
    fn a_budget_of_a_16_gb_pc_is_small_and_one_of_32_is_not() {
        assert!(small_budget(7224 * MIB));
        assert!(!small_budget(16 * GIB));
        assert!(!small_budget(0), "no answer is not a small budget");
    }

    #[test]
    fn either_constraint_enters_pressure_and_both_must_recover() {
        // Enter at physical <= 1536 MiB OR commit <= 3072 MiB.
        assert!(next_pressure(false, 12 * GIB, 3072 * MIB));
        assert!(next_pressure(false, 1536 * MIB, 16 * GIB));
        // 32 GiB Wine host with 3047 MiB physical free and 10,620 MiB commit does NOT latch pressure.
        assert!(!next_pressure(false, 3047 * MIB, 10620 * MIB));
        assert!(!next_pressure(false, 1537 * MIB, 3073 * MIB));
        // Clear only once physical >= 2560 MiB AND commit >= 4096 MiB.
        assert!(next_pressure(true, 2559 * MIB, 7 * GIB));
        assert!(next_pressure(true, 6 * GIB, 4095 * MIB));
        assert!(!next_pressure(true, 2560 * MIB, 4096 * MIB));
    }

    #[test]
    fn hard_commit_pressure_thresholds_protect_catchup_without_oom() {
        assert!(!is_hard_commit_pressure(3047 * MIB, 10620 * MIB));
        assert!(!is_hard_commit_pressure(1025 * MIB, 4097 * MIB));
        assert!(is_hard_commit_pressure(1024 * MIB, 10620 * MIB));
        assert!(is_hard_commit_pressure(3047 * MIB, 4096 * MIB));
        assert!(is_hard_commit_pressure(983 * MIB, 10620 * MIB));
    }

    /// The room's lines on the budget of a 16 GB PC (7463 MiB), counted in
    /// MiB: in at 80 % and 92 %, out at 75 % and 88 %.
    #[test]
    fn the_shared_room_has_lines_in_and_lines_out() {
        use SharedRoom::{Critical, Plenty, Tight};
        let room = |was, used: u64| shared_room_of(was, 7463 * MIB, used * MIB, 16 * GIB);
        assert_eq!(room(Plenty, 5970), Plenty);
        assert_eq!(room(Plenty, 5971), Tight);
        assert_eq!(room(Plenty, 6865), Tight);
        assert_eq!(room(Plenty, 6866), Critical);
        // Down from critical: held to 88 %, then tight (not plenty).
        assert_eq!(room(Critical, 6568), Critical);
        assert_eq!(room(Critical, 6567), Tight);
        // Down from tight: held to 75 %.
        assert_eq!(room(Tight, 5598), Tight);
        assert_eq!(room(Tight, 5597), Plenty);
    }

    #[test]
    fn little_free_ram_is_critical_with_a_line_out_above_the_line_in() {
        use SharedRoom::{Critical, Plenty};
        let room = |was, free_mib: u64| shared_room_of(was, 16384 * MIB, 6000 * MIB, free_mib * MIB);
        assert_eq!(room(Plenty, 511), Critical);
        assert_eq!(room(Plenty, 512), Plenty);
        assert_eq!(room(Critical, 767), Critical);
        assert_eq!(room(Critical, 768), Plenty);
    }

    #[test]
    fn a_budget_that_is_unknown_or_small_is_not_judged() {
        for was in [SharedRoom::Plenty, SharedRoom::Tight, SharedRoom::Critical] {
            for budget in [0, 1023 * MIB] {
                assert_eq!(shared_room_of(was, budget, u64::MAX, 0), SharedRoom::Plenty);
            }
        }
        // A PC with plenty: a third of the budget, 3000 MiB of RAM free.
        assert_eq!(shared_room_of(SharedRoom::Plenty, 16000 * MIB, 5400 * MIB, 3000 * MIB), SharedRoom::Plenty);
    }

    #[test]
    fn buffers_stop_at_96_percent_of_the_shared_budget() {
        let fits = |used: u64, since: u64| shared_fits(7463 * MIB, used * MIB, since * MIB, 4 * MIB);
        assert!(fits(7160, 0));
        assert!(!fits(7161, 0));
        assert!(fits(7000, 160));
        assert!(!fits(7000, 161));
        assert!(shared_fits(0, u64::MAX, u64::MAX, u64::MAX), "no budget, no ceiling");
        assert!(!shared_fits(7463 * MIB, u64::MAX, 0, 4), "a use of any size does not overflow");
    }

    #[test]
    fn headroom_follows_the_shared_budget_from_tight_on() {
        assert_eq!(headroom_of(6 * GIB, 40 * GIB, SharedRoom::Plenty, GIB), 6 * GIB);
        assert_eq!(headroom_of(6 * GIB, 40 * GIB, SharedRoom::Tight, GIB), GIB);
        assert_eq!(headroom_of(6 * GIB, 40 * GIB, SharedRoom::Critical, 8 * GIB), 6 * GIB);
    }

    /// The memory guard and the pressure switch count commit alike: where
    /// the switch enters pressure on it, the guard is under its floor too.
    #[test]
    fn the_guard_is_under_its_floor_where_the_pressure_switch_enters() {
        for commit in [0, GIB, 3072 * MIB] {
            let f = crate::memguard::figures_of(64 * GIB, 64 * GIB, commit, 0);
            let floors = crate::memguard::floors_of(None, None, None);
            assert_ne!(crate::memguard::decide(0, 0, Some(f), floors), crate::memguard::Verdict::Allow);
            assert!(next_pressure(false, 64 * GIB, commit));
        }
    }

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB - 1), 512 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, false, 2 * GIB), 512 << 20);
        assert_eq!(prefetch_limit(0, true, true, false, 0), 0);
        assert_eq!(prefetch_limit(8 << 20, true, true, false, 0), 8 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, false, false, 0), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, true, false, 0), 16 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, false, false, 0), 192 << 20);
    }

    #[test]
    fn host_texture_idle_follows_host_commit_not_only_the_card() {
        assert_eq!(host_texture_idle_for(20 * GIB, 64 * GIB), None);
        assert_eq!(host_texture_idle_for(16 * GIB, 64 * GIB), None);
        assert_eq!(host_texture_idle_for(15 * GIB, 64 * GIB), Some(5_000));
        assert_eq!(host_texture_idle_for(8 * GIB, 64 * GIB), Some(5_000));
        assert_eq!(host_texture_idle_for(7 * GIB, 64 * GIB), Some(1_000));
        assert_eq!(host_texture_idle_for(9 * GIB, 32 * GIB), None);
        assert_eq!(host_texture_idle_for(7 * GIB, 32 * GIB), Some(1_000));
        assert_eq!(host_texture_idle_for(GIB, 0), None);
    }

    #[test]
    fn a_scaled_default_takes_the_switch_and_falls_back_by_host_size() {
        // An explicit value decides on any host, 0 included.
        assert_eq!(scaled_default_with(true, Some(0), 128, 1024), 0);
        assert_eq!(scaled_default_with(false, Some(7), 128, 1024), 7);
        // Unset: the small host's value under 24 GiB of RAM, the large one's on
        // bigger machines.
        assert_eq!(scaled_default_with(true, None, 128, 1024), 128);
        assert_eq!(scaled_default_with(false, None, 128, 1024), 1024);
    }
}

#[cfg(test)]
mod growth_tests {
    use super::*;

    #[test]
    fn growth_follows_the_commit_limit_of_each_call() {
        let (most, room) = (40 * GIB, 30 * GIB);
        // A pagefile of 8 GB under 16 GB of RAM: 32 GB to its largest size, held to the 30 GB of room.
        assert_eq!(growth_within(most, room, 24 * GIB, 16 * GIB), 30 * GIB);
        // Windows grew it by 4 GB: the growth left falls by as much, so the
        // limit and the growth never count that 4 GB twice.
        assert_eq!(growth_within(most, room, 28 * GIB, 16 * GIB), 28 * GIB);
        // The free space of the volumes caps it.
        assert_eq!(growth_within(most, 10 * GIB, 24 * GIB, 16 * GIB), 10 * GIB);
        // Past its largest size, nothing left.
        assert_eq!(growth_within(most, room, 60 * GIB, 16 * GIB), 0);
    }
}
