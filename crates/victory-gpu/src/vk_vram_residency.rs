//! Phase I2: 5-Class `DEVICE_LOCAL` VRAM Residency Manager (`regions` AliasPool,
//! `heapfeed`, `wcheap` + `bufobj` + `finals`, and explicit async GPU->CPU `copyback`).
//!
//! Moves GPU-hot UAVs, pass-lifetime render/compute buffers, the 174 MiB graphics heap,
//! WC/coherent buffer objects, and readback-ring buffers out of PCIe-bound host slabs
//! into discrete `DEVICE_LOCAL | SHADER_DEVICE_ADDRESS` VRAM while preserving visual
//! correctness through explicit one-way uploads and asynchronous GPU->CPU copyback.
//!
//! Every ownership class is independently toggleable via environment variables and falls
//! back cleanly to existing host slabs if hooks did not match or the hard VRAM budget
//! (`VICTORY_VRAM_BUDGET_MB`, default `5600` MiB) is reached.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

// ---------------------------------------------------------------------------
// Configuration & env toggles
// ---------------------------------------------------------------------------

/// Default `DEVICE_LOCAL` VRAM slab cap in MiB on >= 7 GiB GPUs (raised from 256 -> 1536).
pub const DEFAULT_VRAM_SLAB_MB: usize = 1536;
/// Default hard total VRAM budget in MiB (`vram_res_mb + vram_slab_mb + residency_mb`).
pub const DEFAULT_VRAM_BUDGET_MB: usize = 5600;
/// Default `DEVICE_LOCAL` chunk size in MiB (32..=64 MiB range).
pub const DEFAULT_VRAM_CHUNK_MB: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramResidencyConfig {
    pub slab_cap_bytes: usize,
    pub hard_budget_bytes: usize,
    pub chunk_bytes: usize,
    pub aliaspool_enabled: bool,
    pub heapfeed_enabled: bool,
    pub wcheap_enabled: bool,
    pub copyback_enabled: bool,
}

fn env_flag_default_on(name: &str) -> bool {
    std::env::var_os(name).is_none_or(|v| v != "0")
}

/// Reads the configured `VICTORY_VRAM_BUDGET_MB` (default `5600` MiB, clamped `2048..=32768`).
pub fn vram_budget_bytes() -> usize {
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let mb = std::env::var("VICTORY_VRAM_BUDGET_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_VRAM_BUDGET_MB)
            .clamp(2048, 32768);
        mb << 20
    })
}

/// Reads the configured `VICTORY_VK_VRAM_SLAB_MB` (default `1536` MiB on >= 7 GiB GPUs, else `0`),
/// less the pool of [`rt_card_pages_mb`]: that pool is card memory of the same budget, and
/// taken on top of the slabs it put an 8 GiB card past the line where no texture gets its
/// first upload (faces in black).
pub fn vram_slab_cap_mb(dev_local_bytes: u64) -> usize {
    let default_mb = if dev_local_bytes >= (7u64 << 30) {
        DEFAULT_VRAM_SLAB_MB
    } else {
        0
    };
    let asked = std::env::var("VICTORY_VK_VRAM_SLAB_MB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(default_mb)
        .min(4096);
    slab_cap_less_pool(asked, rt_card_pages_mb(dev_local_bytes))
}

/// The slab cap `asked` less the card pages' `pool`, never under half of what was asked (a
/// pool set larger than the slabs takes no more than that from them); nothing is taken
/// from no slabs.
fn slab_cap_less_pool(asked: usize, pool: usize) -> usize {
    asked.saturating_sub(pool).max(asked / 2)
}

/// Default pool, in MiB, for the pages of the ray-tracing structures the console's builder
/// updates in place (`vulkan_bridge::rt_card_pages`).
pub const DEFAULT_RT_CARD_PAGES_MB: usize = 192;

/// The card-memory pool for the pages of the structures updated in place, in MiB:
/// `VICTORY_VK_RT_CARD_PAGES` (0: none, the structures stay in the PC's memory as before;
/// at most 1024), by default [`DEFAULT_RT_CARD_PAGES_MB`] on a card of 7 GiB or more and
/// none on a smaller one.
pub fn rt_card_pages_mb(dev_local_bytes: u64) -> usize {
    let default_mb = if dev_local_bytes >= (7u64 << 30) { DEFAULT_RT_CARD_PAGES_MB } else { 0 };
    rt_card_pages_mb_of(std::env::var("VICTORY_VK_RT_CARD_PAGES").ok().as_deref(), default_mb)
}

fn rt_card_pages_mb_of(set: Option<&str>, default_mb: usize) -> usize {
    set.and_then(|s| s.trim().parse::<usize>().ok()).unwrap_or(default_mb).min(1024)
}

impl VramResidencyConfig {
    pub fn from_env(dev_local_bytes: u64) -> Self {
        let slab_mb = vram_slab_cap_mb(dev_local_bytes);
        let budget_bytes = vram_budget_bytes();
        let chunk_mb = std::env::var("VICTORY_VK_VRAM_CHUNK_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_VRAM_CHUNK_MB)
            .clamp(32, 128);
        Self {
            slab_cap_bytes: slab_mb << 20,
            hard_budget_bytes: budget_bytes,
            chunk_bytes: chunk_mb << 20,
            aliaspool_enabled: env_flag_default_on("VICTORY_VK_VRAM_ALIASPOOL"),
            // Kept opt-in (`1`/`true`, default off) for controlled A/B benchmarking of the
            // 174 MiB Class-2 `HeapFeed` VRAM promotion (`layer_wrote`, `fed_reads`, `cards_own`,
            // coalesced one-way staging, and `wsync` exclusion).
            heapfeed_enabled: std::env::var_os("VICTORY_VK_VRAM_HEAPFEED")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")),
            wcheap_enabled: env_flag_default_on("VICTORY_VK_VRAM_WCHEAP"),
            copyback_enabled: env_flag_default_on("VICTORY_VK_VRAM_COPYBACK"),
        }
    }
}

pub fn aliaspool_env_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_flag_default_on("VICTORY_VK_VRAM_ALIASPOOL"))
}

pub fn heapfeed_env_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_VK_VRAM_HEAPFEED")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

pub fn wcheap_env_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_flag_default_on("VICTORY_VK_VRAM_WCHEAP"))
}

pub fn copyback_env_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_flag_default_on("VICTORY_VK_VRAM_COPYBACK"))
}

// ---------------------------------------------------------------------------
// 5-Class Ownership Model
// ---------------------------------------------------------------------------

/// The 5 explicit VRAM residency classes (Classes 1..4 in `DEVICE_LOCAL` VRAM;
/// Class 5 is existing host-slab fallback handled outside this table).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ResidencyClass {
    /// Class 1 (`regions`): AliasPool pass-lifetime GPU-only RTs & UAVs.
    /// 100% `DEVICE_LOCAL`, 0 CPU refresh, 0 copyback.
    AliasPool = 0,
    /// Class 2 (`heapfeed`): 174 MiB graphics heap fed one-way from title hooks.
    HeapFeed = 1,
    /// Class 3a (`wcheap`): GPU-owned WC UAV (`0x80`) / copy-dst (`0x104`/`0x108`) buffers.
    WcHeap = 2,
    /// Class 3b (`bufobj` + `finals`): CPU-written, GPU-read-only WC/coherent buffer objects.
    BufObj = 3,
    /// Class 4 (`copyback`): Readback-flagged UAV buffers (`(mem_flags >> 3) & 2 != 0`)
    /// residing in `DEVICE_LOCAL` VRAM with async GPU->CPU copyback behind each submit.
    CopyBack = 4,
}

impl ResidencyClass {
    pub const COUNT: usize = 5;

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn short_name(self) -> &'static str {
        match self {
            Self::AliasPool => "ap",
            Self::HeapFeed => "hf",
            Self::WcHeap => "wc",
            Self::BufObj => "bo",
            Self::CopyBack => "cb",
        }
    }
}

/// Reason a `BufObj` leaves `DEVICE_LOCAL` read-only residency and falls back to host mirroring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BufObjLeave {
    ReadLock = 1,
    ShaderWrites = 2,
    CopyDest = 3,
    LayerWrite = 4,
}

/// Announcement categories from the title's graphics-heap hooks (`heapfeed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HeapFeedEvent {
    WriteBack = 0,
    Flip = 1,
    TransientRelease = 2,
    TransientKick = 3,
    TransientRetired = 4,
    Material = 5,
    RecordPool = 6,
    InstanceLists = 7,
    Layer = 8,
}

/// Buffer metadata read from the title's `rage_gpu_buffer` header by hooks.
#[derive(Clone, Copy, Debug, Default)]
pub struct TitleBufferInfo {
    pub mem_flags: u16,
    pub bind: u16,
    pub memory: usize,
    pub len: usize,
}

/// Lock metadata read from the title's `rage_tex_lock` struct by hooks.
#[derive(Clone, Copy, Debug, Default)]
pub struct TitleLockInfo {
    pub ptr: usize,
    pub size: usize,
    pub mode: u8,
    pub resource: Option<TitleBufferInfo>,
}

// ---------------------------------------------------------------------------
// Console XMemVirtualAlloc reservation classifier (`regions`)
// ---------------------------------------------------------------------------

/// `xmem_aliaspool_reserve_va`: `MEM_RESERVE | PAGES_64K` (`0x2040_2000`),
/// flags `0x23`, protect `0x2404` (WC + GPU RW).
pub const XMEM_ALIAS_POOL: (u32, u64, u32) = (0x2040_2000, 0x23, 0x2404);
/// `xmem_init_memtype_heaps` write-combined heap: `MEM_COMMIT | MEM_RESERVE | PAGES_2M`
/// (`0x2000_3000`), flags `0x283`, protect `0x2404`.
pub const XMEM_WC_HEAP: (u32, u64, u32) = (0x2000_3000, 0x283, 0x2404);
/// Demand-committed write-combined heap variant (`MEM_RESERVE | PAGES_2M`).
pub const XMEM_WC_HEAP_RESERVED: (u32, u64, u32) = (0x2000_2000, 0x283, 0x2404);
/// Console `PAGE_GRAPHICS_COHERENT` bit in `XMemVirtualAlloc` protection.
pub const XMEM_GPU_COHERENT_BIT: u32 = 0x2_0000;
/// Console `XMemVirtualAlloc` flags identifying the 174 MiB graphics heap.
pub const XMEM_GRAPHICS_HEAP_FLAGS: u64 = 0x27;

#[derive(Default)]
struct RangeList {
    ranges: Vec<(usize, usize)>,
}

impl RangeList {
    fn add(&mut self, start: usize, len: usize) -> bool {
        if len == 0 {
            return false;
        }
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        if self.contains(start, len) {
            return false;
        }
        self.ranges.push((start, end));
        self.ranges.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(self.ranges.len());
        for (a, b) in self.ranges.drain(..) {
            match merged.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => merged.push((a, b)),
            }
        }
        self.ranges = merged;
        true
    }

    fn remove_overlapping(&mut self, start: usize, len: usize) {
        if len == 0 || self.ranges.is_empty() {
            return;
        }
        let end = start.saturating_add(len);
        let mut next = Vec::with_capacity(self.ranges.len());
        for &(a, b) in &self.ranges {
            if b <= start || a >= end {
                next.push((a, b));
            } else {
                if a < start {
                    next.push((a, start));
                }
                if b > end {
                    next.push((end, b));
                }
            }
        }
        self.ranges = next;
    }

    #[inline]
    fn contains(&self, at: usize, len: usize) -> bool {
        if self.ranges.is_empty() {
            return false;
        }
        let end = if len == 0 {
            match at.checked_add(1) {
                Some(e) => e,
                None => return false,
            }
        } else {
            match at.checked_add(len) {
                Some(e) => e,
                None => return false,
            }
        };
        let idx = self.ranges.partition_point(|&(a, _)| a <= at);
        if idx == 0 {
            return false;
        }
        let (a, b) = self.ranges[idx - 1];
        a <= at && end <= b
    }

    #[inline]
    fn span_containing(&self, at: usize, len: usize) -> Option<(usize, usize)> {
        if self.ranges.is_empty() {
            return None;
        }
        let end = at.checked_add(len.max(1))?;
        let idx = self.ranges.partition_point(|&(a, _)| a <= at);
        if idx == 0 {
            return None;
        }
        let (a, b) = self.ranges[idx - 1];
        (a <= at && end <= b).then_some((a, b))
    }

    #[inline]
    fn overlaps(&self, lo: usize, hi: usize) -> bool {
        if hi <= lo || self.ranges.is_empty() {
            return false;
        }
        let idx = self.ranges.partition_point(|&(a, _)| a < hi);
        idx > 0 && self.ranges[idx - 1].1 > lo
    }
}

#[derive(Default)]
struct ReservationTable {
    alias_pools: RangeList,
    wc_heaps: RangeList,
    coherent_heaps: RangeList,
    graphics_heaps: RangeList,
}

static RESERVATIONS: RwLock<ReservationTable> = RwLock::new(ReservationTable {
    alias_pools: RangeList { ranges: Vec::new() },
    wc_heaps: RangeList { ranges: Vec::new() },
    coherent_heaps: RangeList { ranges: Vec::new() },
    graphics_heaps: RangeList { ranges: Vec::new() },
});

static HAS_ALIAS_POOL: AtomicBool = AtomicBool::new(false);
static HAS_GRAPHICS_HEAP: AtomicBool = AtomicBool::new(false);
static HAS_COPYBACK: AtomicBool = AtomicBool::new(false);
static COPYBACK_RANGES: RwLock<RangeList> = RwLock::new(RangeList { ranges: Vec::new() });
/// Canonical 174 MiB title graphics-heap buffer span `[start, end)` registered via
/// `CreatePlacedResourceX` (`on_buffer_registered`) or `port::place_for`.
static GRAPHICS_HEAP_BUF_START: AtomicUsize = AtomicUsize::new(0);
static GRAPHICS_HEAP_BUF_END: AtomicUsize = AtomicUsize::new(0);
/// Number of currently live entries in `VramResidencyManager::map` (lock-free fast check
/// so `wsync` takes zero locks when no `DEVICE_LOCAL` resident buffers exist).
static RESIDENT_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Monotonic generation bumped on every `VramResidencyManager::map` insert or removal
/// (`insert`, `leave_bufobj`, `release_exact`, `release_overlapping`) so BDA/descriptor
/// caches in `vulkan_bridge` immediately invalidate any retired or reused VRAM BDA.
static RESIDENCY_GEN: AtomicU64 = AtomicU64::new(1);

/// Returns true if at least one buffer/heap is currently resident in `DEVICE_LOCAL` VRAM.
#[inline]
pub fn any_resident() -> bool {
    RESIDENT_COUNT.load(Ordering::Acquire) > 0
}

/// Returns `true` if `[va, va + len)` overlaps any active `ResidencyClass::CopyBack`
/// GPU->CPU readback buffer range. Lock-free fast reject when no copyback buffers exist.
#[inline]
pub fn is_copyback_overlap(va: u64, len: u64) -> bool {
    if len == 0 || !HAS_COPYBACK.load(Ordering::Acquire) {
        return false;
    }
    let lo = va as usize;
    let hi = va.saturating_add(len).min(usize::MAX as u64) as usize;
    COPYBACK_RANGES.read().map_or(true, |r| r.overlaps(lo, hi))
}

#[cfg(any(test, all(windows, feature = "vulkan")))]
fn note_copyback_added(start: usize, len: usize) {
    let mut cb = COPYBACK_RANGES.write().unwrap_or_else(|e| e.into_inner());
    cb.add(start, len);
    HAS_COPYBACK.store(!cb.ranges.is_empty(), Ordering::Release);
}

#[cfg(any(test, all(windows, feature = "vulkan")))]
fn note_copyback_removed(start: usize, len: usize) {
    let mut cb = COPYBACK_RANGES.write().unwrap_or_else(|e| e.into_inner());
    cb.remove_overlapping(start, len);
    HAS_COPYBACK.store(!cb.ranges.is_empty(), Ordering::Release);
}

/// Lock-free check whether `[at, at + len)` is completely contained within the
/// single active Class-2 `HeapFeed` `DEVICE_LOCAL` buffer.
#[inline]
pub fn heapfeed_contains(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let Some(hi) = at.checked_add(len) else {
        return false;
    };
    let hf_end = HEAPFEED_END.load(Ordering::Acquire);
    if hf_end == 0 {
        return false;
    }
    let hf_start = HEAPFEED_START.load(Ordering::Acquire);
    hf_start != 0
        && hf_start <= at
        && hi <= hf_end
        && HEAPFEED_END.load(Ordering::Acquire) == hf_end
}

/// Returns `true` if `[va, va + len)` is completely contained inside a **single**
/// contiguous `DEVICE_LOCAL` resident buffer entry (any of the 5 residency classes).
/// Lock-free when empty or inside `HeapFeed`.
#[inline]
pub fn is_resident(va: u64, len: u64) -> bool {
    if len == 0 || !any_resident() {
        return false;
    }
    let (Ok(lo), Ok(req)) = (usize::try_from(va), usize::try_from(len)) else {
        return false;
    };
    if lo.checked_add(req).is_none() {
        return false;
    }
    if heapfeed_contains(lo, req) {
        return true;
    }
    #[cfg(all(windows, feature = "vulkan"))]
    {
        vk_impl::manager().is_some_and(|m| m.is_single_entry_resident(lo, req))
    }
    #[cfg(not(all(windows, feature = "vulkan")))]
    {
        false
    }
}

/// Returns `true` if `[va, va + len)` is completely contained inside a **single**
/// strictly GPU-owned `DEVICE_LOCAL` resident entry (`HeapFeed` or `AliasPool`).
/// Safe for default GPU-only buffer copies without CPU mirroring.
#[inline]
pub fn is_gpu_owned_resident(va: u64, len: u64) -> bool {
    if len == 0 || !any_resident() {
        return false;
    }
    let (Ok(lo), Ok(req)) = (usize::try_from(va), usize::try_from(len)) else {
        return false;
    };
    if lo.checked_add(req).is_none() {
        return false;
    }
    if heapfeed_contains(lo, req) {
        return true;
    }
    #[cfg(all(windows, feature = "vulkan"))]
    {
        vk_impl::manager().is_some_and(|m| m.is_single_gpu_owned_resident(lo, req))
    }
    #[cfg(not(all(windows, feature = "vulkan")))]
    {
        false
    }
}

/// Returns the current monotonic VRAM residency mutation generation (`>= 1`).
#[allow(dead_code)]
#[inline]
pub(crate) fn residency_gen() -> u64 {
    RESIDENCY_GEN.load(Ordering::Acquire)
}

/// Registers a 32-bit graphics-heap reservation stretch (e.g. from `port.rs::open_region`
/// or `inplace::native_stretch`) into the Class 2 `HeapFeed` table.
pub fn register_graphics_heap(base: usize, len: usize) {
    if base == 0 || len == 0 {
        return;
    }
    let mut tab = RESERVATIONS.write().unwrap_or_else(|e| e.into_inner());
    if tab.graphics_heaps.add(base, len) {
        HAS_GRAPHICS_HEAP.store(true, Ordering::Release);
        RESIDENCY_GEN.fetch_add(1, Ordering::AcqRel);
        tracing::info!(
            base = format_args!("{base:#x}"),
            mb = len >> 20,
            "[victory-vram] registered graphics heap stretch (Class 2)"
        );
    }
}

/// Registers the canonical large (174 MiB) title graphics-heap buffer (`[base, base + len)`)
/// discovered via `port::place_for` or `on_buffer_registered` and eagerly promotes it into
/// Class 2 `HeapFeed` VRAM when hooks and the Vulkan bridge are active.
pub fn register_graphics_heap_buffer(base: usize, len: usize) {
    if base == 0 || len < (64 << 20) {
        return;
    }
    let Some(end) = base.checked_add(len) else {
        return;
    };
    register_graphics_heap(base, len);
    // Record widest canonical 32-bit graphics heap buffer span.
    let prev_len = GRAPHICS_HEAP_BUF_END
        .load(Ordering::Acquire)
        .saturating_sub(GRAPHICS_HEAP_BUF_START.load(Ordering::Acquire));
    if len > prev_len {
        GRAPHICS_HEAP_BUF_START.store(base, Ordering::Release);
        GRAPHICS_HEAP_BUF_END.store(end, Ordering::Release);
    }
    #[cfg(all(windows, feature = "vulkan"))]
    if heapfeed_is_hooked()
        && let Some(mgr) = vk_impl::manager()
        && mgr.config().heapfeed_enabled
    {
        let _ = mgr.ensure_heapfeed_allocated(base, end);
    }
}

/// Returns the canonical registered 174 MiB graphics-heap buffer span if it contains `[at, at + len)`.
#[inline]
pub fn graphics_heap_buffer_span(at: usize, len: usize) -> Option<(usize, usize)> {
    let end = GRAPHICS_HEAP_BUF_END.load(Ordering::Acquire);
    if end == 0 {
        return None;
    }
    let start = GRAPHICS_HEAP_BUF_START.load(Ordering::Acquire);
    let req_end = at.checked_add(len.max(1))?;
    (start <= at && req_end <= end).then_some((start, end))
}

/// Records an `XMemVirtualAlloc` reservation with its original console `kind`, `flags`,
/// and `protect` bits before the HLE strips console-only flags.
pub fn on_xmem_virtual_alloc(base: usize, len: usize, kind: u32, flags: u64, protect: u32) {
    if base == 0 || len == 0 {
        return;
    }
    // 1-time startup diagnostic for large `MEM_RESERVE` (>= 16 MiB) allocations so we can
    // confirm the exact console `(alloc_type, protect, flags)` tuple for Class 1 `AliasPool`.
    static LARGE_RESERVE_LOGGED: AtomicUsize = AtomicUsize::new(0);
    const MEM_RESERVE_BIT: u32 = 0x2000;
    if (kind & MEM_RESERVE_BIT) != 0 && len >= (16 << 20) {
        if LARGE_RESERVE_LOGGED.load(Ordering::Relaxed) < 16
            && LARGE_RESERVE_LOGGED.fetch_add(1, Ordering::Relaxed) < 16
        {
            tracing::info!(
                va = format_args!("{base:#x}"),
                size = format_args!("{len:#x}"),
                mb = len >> 20,
                alloc_type = format_args!("{kind:#x}"),
                protect = format_args!("{protect:#x}"),
                flags = format_args!("{flags:#x}"),
                "[victory-vram] XMemVirtualAlloc MEM_RESERVE >=16MiB"
            );
        }
    }
    let is_alias = (kind, flags, protect) == XMEM_ALIAS_POOL;
    let is_wc = (kind, flags, protect) == XMEM_WC_HEAP
        || (kind, flags, protect) == XMEM_WC_HEAP_RESERVED;
    let is_coherent = protect & XMEM_GPU_COHERENT_BIT != 0;
    let is_gfx_heap = flags == XMEM_GRAPHICS_HEAP_FLAGS;
    if !is_alias && !is_wc && !is_coherent && !is_gfx_heap {
        return;
    }
    let mut tab = RESERVATIONS.write().unwrap_or_else(|e| e.into_inner());
    let mut bumped = false;
    if is_alias && tab.alias_pools.add(base, len) {
        HAS_ALIAS_POOL.store(true, Ordering::Release);
        bumped = true;
        tracing::info!(
            base = format_args!("{base:#x}"),
            mb = len >> 20,
            "[victory-vram] registered AliasPool reservation (Class 1)"
        );
    }
    if is_wc && tab.wc_heaps.add(base, len) {
        bumped = true;
        tracing::info!(
            base = format_args!("{base:#x}"),
            mb = len >> 20,
            "[victory-vram] registered WC heap reservation (Class 3)"
        );
    }
    if is_coherent && tab.coherent_heaps.add(base, len) {
        tracing::debug!(
            base = format_args!("{base:#x}"),
            mb = len >> 20,
            "[victory-vram] registered GPU-coherent heap reservation"
        );
    }
    if is_gfx_heap && tab.graphics_heaps.add(base, len) {
        HAS_GRAPHICS_HEAP.store(true, Ordering::Release);
        bumped = true;
        tracing::info!(
            base = format_args!("{base:#x}"),
            mb = len >> 20,
            "[victory-vram] registered graphics heap reservation (Class 2)"
        );
    }
    if bumped {
        RESIDENCY_GEN.fetch_add(1, Ordering::AcqRel);
    }
}

/// Removes reservation labels when title memory is freed.
pub fn on_xmem_free(base: usize, len: usize) {
    if base == 0 || len == 0 {
        return;
    }
    let end = base.saturating_add(len);
    let buf_end = GRAPHICS_HEAP_BUF_END.load(Ordering::Acquire);
    if buf_end != 0 {
        let buf_start = GRAPHICS_HEAP_BUF_START.load(Ordering::Acquire);
        if base < buf_end && end > buf_start {
            GRAPHICS_HEAP_BUF_END.store(0, Ordering::Release);
            GRAPHICS_HEAP_BUF_START.store(0, Ordering::Release);
        }
    }
    let mut tab = RESERVATIONS.write().unwrap_or_else(|e| e.into_inner());
    tab.alias_pools.remove_overlapping(base, len);
    tab.wc_heaps.remove_overlapping(base, len);
    tab.coherent_heaps.remove_overlapping(base, len);
    tab.graphics_heaps.remove_overlapping(base, len);
    HAS_ALIAS_POOL.store(!tab.alias_pools.ranges.is_empty(), Ordering::Release);
    HAS_GRAPHICS_HEAP.store(!tab.graphics_heaps.ranges.is_empty(), Ordering::Release);
}

#[inline]
pub fn in_alias_pool(at: usize, len: usize) -> bool {
    if !HAS_ALIAS_POOL.load(Ordering::Acquire) {
        return false;
    }
    RESERVATIONS
        .read()
        .map_or(false, |t| t.alias_pools.contains(at, len))
}

#[inline]
pub fn in_wc_heap(at: usize, len: usize) -> bool {
    RESERVATIONS
        .read()
        .map_or(false, |t| t.wc_heaps.contains(at, len))
}

#[inline]
pub fn in_coherent_heap(at: usize, len: usize) -> bool {
    RESERVATIONS
        .read()
        .map_or(false, |t| t.coherent_heaps.contains(at, len))
}

#[inline]
pub fn in_graphics_heap(at: usize, len: usize) -> bool {
    if !HAS_GRAPHICS_HEAP.load(Ordering::Acquire) {
        return false;
    }
    RESERVATIONS
        .read()
        .map_or(false, |t| t.graphics_heaps.contains(at, len))
}

#[inline]
pub fn graphics_heap_span(at: usize, len: usize) -> Option<(usize, usize)> {
    if !HAS_GRAPHICS_HEAP.load(Ordering::Acquire) {
        return None;
    }
    RESERVATIONS
        .read()
        .ok()
        .and_then(|t| t.graphics_heaps.span_containing(at, len))
}

#[inline]
fn overlaps_promotable_reservation_with(
    lo: usize,
    hi: usize,
    alias_enabled: bool,
    heapfeed_enabled: bool,
) -> bool {
    if hi <= lo {
        return false;
    }
    let check_alias = alias_enabled && HAS_ALIAS_POOL.load(Ordering::Acquire);
    let check_gfx = heapfeed_enabled && HAS_GRAPHICS_HEAP.load(Ordering::Acquire);
    if !check_alias && !check_gfx {
        return false;
    }
    RESERVATIONS.read().map_or(true, |t| {
        (check_alias && t.alias_pools.overlaps(lo, hi))
            || (check_gfx && t.graphics_heaps.overlaps(lo, hi))
    })
}

/// Returns true if `[lo, hi)` intersects any reservation table that `lookup_or_promote`
/// can promote on demand (`AliasPool` when enabled, or `HeapFeed` graphics heap when
/// enabled).
///
/// Note: `WcHeap` / `BufObj` / `CopyBack` (`wc_heaps` / `coherent_heaps`) are never
/// promoted on demand inside `lookup_or_promote`; they enter `VramResidencyManager::map`
/// explicitly via `promote_range` (which bumps `RESIDENCY_GEN` and is caught by
/// `VramResidencyManager::overlaps_any`).
#[inline]
pub fn overlaps_promotable_reservation(lo: usize, hi: usize) -> bool {
    overlaps_promotable_reservation_with(lo, hi, aliaspool_env_on(), heapfeed_env_on())
}

// ---------------------------------------------------------------------------
// Generic pure-Rust DEVICE_LOCAL BDA Suballocator (chunked + dedicated + budget guard)
// ---------------------------------------------------------------------------

/// A handle to a suballocation inside either a pooled chunk or a dedicated `DEVICE_LOCAL` buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Suballoc<H: Clone> {
    pub handle: H,
    /// `Some(chunk_id)` for pooled chunk suballocations, `None` for dedicated oversized buffers.
    pub chunk_id: Option<usize>,
    pub offset: usize,
    pub size: usize,
    pub bda: u64,
}

struct Chunk<H: Clone> {
    id: usize,
    handle: H,
    bda: u64,
    capacity: usize,
    /// Sorted, non-overlapping free `(offset, len)` spans within `[0, capacity)`.
    free: Vec<(usize, usize)>,
    used_bytes: usize,
}

impl<H: Clone> Chunk<H> {
    fn new(id: usize, handle: H, bda: u64, capacity: usize) -> Self {
        Self {
            id,
            handle,
            bda,
            capacity,
            free: vec![(0, capacity)],
            used_bytes: 0,
        }
    }

    fn alloc(&mut self, size: usize, align: usize) -> Option<usize> {
        let align = align.max(16).next_power_of_two();
        for idx in 0..self.free.len() {
            let (f_off, f_len) = self.free[idx];
            let aligned = f_off.checked_next_multiple_of(align)?;
            let pad = aligned.checked_sub(f_off)?;
            let need = pad.checked_add(size)?;
            if need <= f_len {
                let tail_off = aligned + size;
                let tail_len = (f_off + f_len) - tail_off;
                if pad > 0 && tail_len > 0 {
                    self.free[idx] = (f_off, pad);
                    self.free.insert(idx + 1, (tail_off, tail_len));
                } else if pad > 0 {
                    self.free[idx] = (f_off, pad);
                } else if tail_len > 0 {
                    self.free[idx] = (tail_off, tail_len);
                } else {
                    self.free.remove(idx);
                }
                self.used_bytes += size;
                return Some(aligned);
            }
        }
        None
    }

    fn free_range(&mut self, offset: usize, size: usize) {
        if size == 0 || offset.saturating_add(size) > self.capacity {
            return;
        }
        self.used_bytes = self.used_bytes.saturating_sub(size);
        let pos = self.free.partition_point(|&(o, _)| o < offset);
        self.free.insert(pos, (offset, size));
        // Coalesce with right neighbor
        if pos + 1 < self.free.len() {
            let (o0, l0) = self.free[pos];
            let (o1, l1) = self.free[pos + 1];
            if o0 + l0 == o1 {
                self.free[pos] = (o0, l0 + l1);
                self.free.remove(pos + 1);
            }
        }
        // Coalesce with left neighbor
        if pos > 0 {
            let (o0, l0) = self.free[pos - 1];
            let (o1, l1) = self.free[pos];
            if o0 + l0 == o1 {
                self.free[pos - 1] = (o0, l0 + l1);
                self.free.remove(pos);
            }
        }
    }
}

/// Pure-Rust `DEVICE_LOCAL` BDA suballocator with `32..=64 MiB` pooled chunks,
/// dedicated oversized allocations (e.g. 174 MiB graphics heap), timeline-fenced
/// retirement, and hard `VICTORY_VRAM_BUDGET_MB` enforcement.
pub struct VramSuballocator<H: Clone> {
    chunk_bytes: usize,
    slab_cap_bytes: usize,
    hard_budget_bytes: usize,
    next_chunk_id: usize,
    chunks: Vec<Chunk<H>>,
    chunk_vram_bytes: usize,
    dedicated_vram_bytes: usize,
    live_bytes: usize,
    retired: VecDeque<(u64, Suballoc<H>)>,
    budget_rejects: u64,
}

impl<H: Clone> VramSuballocator<H> {
    pub fn new(chunk_bytes: usize, slab_cap_bytes: usize, hard_budget_bytes: usize) -> Self {
        Self {
            chunk_bytes: chunk_bytes.max(1 << 20),
            slab_cap_bytes,
            hard_budget_bytes,
            next_chunk_id: 0,
            chunks: Vec::new(),
            chunk_vram_bytes: 0,
            dedicated_vram_bytes: 0,
            live_bytes: 0,
            retired: VecDeque::new(),
            budget_rejects: 0,
        }
    }

    #[inline]
    pub fn total_vram_bytes(&self) -> usize {
        self.chunk_vram_bytes.saturating_add(self.dedicated_vram_bytes)
    }

    #[inline]
    pub fn live_bytes(&self) -> usize {
        self.live_bytes
    }

    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    #[inline]
    pub fn budget_rejects(&self) -> u64 {
        self.budget_rejects
    }

    #[inline]
    pub fn retired_count(&self) -> usize {
        self.retired.len()
    }

    /// Checks whether allocating `extra_bytes` of fresh device-local VRAM stays within
    /// BOTH `slab_cap_bytes` (`VICTORY_VK_VRAM_SLAB_MB`) AND `hard_budget_bytes`
    /// (`VICTORY_VRAM_BUDGET_MB`) when combined with `external_vram_bytes`
    /// (`vram_res_mb + legacy_vram_slab_mb`).
    #[inline]
    pub fn can_grow(&self, extra_bytes: usize, external_vram_bytes: usize) -> bool {
        let new_self = match self.total_vram_bytes().checked_add(extra_bytes) {
            Some(v) => v,
            None => return false,
        };
        if new_self > self.slab_cap_bytes {
            return false;
        }
        let new_total = match external_vram_bytes.checked_add(new_self) {
            Some(v) => v,
            None => return false,
        };
        new_total <= self.hard_budget_bytes
    }

    /// Reclaims all deferred frees whose `retire_seq <= done_seq`.
    pub fn reclaim_retired(&mut self, done_seq: u64) -> usize {
        let mut reclaimed = 0usize;
        while let Some((seq, _)) = self.retired.front() {
            if *seq > done_seq {
                break;
            }
            let Some((_, sub)) = self.retired.pop_front() else {
                break;
            };
            self.live_bytes = self.live_bytes.saturating_sub(sub.size);
            if let Some(cid) = sub.chunk_id {
                if let Some(chunk) = self.chunks.iter_mut().find(|c| c.id == cid) {
                    chunk.free_range(sub.offset, sub.size);
                }
            } else {
                self.dedicated_vram_bytes = self.dedicated_vram_bytes.saturating_sub(sub.size);
            }
            reclaimed += 1;
        }
        reclaimed
    }

    /// Retires an allocation once the GPU timeline reaches `retire_seq`.
    pub fn retire(&mut self, alloc: Suballoc<H>, retire_seq: u64) {
        self.retired.push_back((retire_seq, alloc));
    }

    /// Allocates `size` bytes aligned to `align` from existing chunks or grows a new
    /// chunk / dedicated buffer via `make_buffer(bytes) -> Option<(H, bda)>`.
    pub fn allocate(
        &mut self,
        size: usize,
        align: usize,
        done_seq: u64,
        external_vram_bytes: usize,
        make_buffer: impl FnOnce(usize) -> Option<(H, u64)>,
    ) -> Option<Suballoc<H>> {
        if size == 0 {
            return None;
        }
        self.reclaim_retired(done_seq);
        let align = align.max(256).next_power_of_two();
        let alloc_size = size.checked_next_multiple_of(256)?;

        // Dedicated allocation for oversized buffers (> half chunk or > chunk_bytes)
        // such as the 174 MiB HeapFeed graphics heap.
        if alloc_size > self.chunk_bytes {
            let ded_bytes = alloc_size.checked_next_multiple_of(65_536)?;
            if !self.can_grow(ded_bytes, external_vram_bytes) {
                self.budget_rejects += 1;
                return None;
            }
            let (handle, bda) = make_buffer(ded_bytes)?;
            self.dedicated_vram_bytes += ded_bytes;
            self.live_bytes += ded_bytes;
            return Some(Suballoc {
                handle,
                chunk_id: None,
                offset: 0,
                size: ded_bytes,
                bda,
            });
        }

        // First try existing pooled chunks (newest first for cache locality, then older slack).
        for chunk in self.chunks.iter_mut().rev() {
            if let Some(off) = chunk.alloc(alloc_size, align) {
                self.live_bytes += alloc_size;
                return Some(Suballoc {
                    handle: chunk.handle.clone(),
                    chunk_id: Some(chunk.id),
                    offset: off,
                    size: alloc_size,
                    bda: chunk.bda + off as u64,
                });
            }
        }

        // Need a new pooled chunk: pick chunk_bytes capped to remaining budget/slab cap
        // (at least alloc_size rounded up to 1 MiB, up to chunk_bytes).
        let cap_rem = self.slab_cap_bytes.saturating_sub(self.total_vram_bytes());
        let budget_rem = self
            .hard_budget_bytes
            .saturating_sub(external_vram_bytes.saturating_add(self.total_vram_bytes()));
        let max_avail = cap_rem.min(budget_rem);
        let min_need = alloc_size.next_multiple_of(1 << 20);
        if max_avail < min_need {
            self.budget_rejects += 1;
            return None;
        }
        let new_cap = self.chunk_bytes.min(max_avail).max(min_need);
        if !self.can_grow(new_cap, external_vram_bytes) {
            self.budget_rejects += 1;
            return None;
        }
        let (handle, bda) = make_buffer(new_cap)?;
        let id = self.next_chunk_id;
        self.next_chunk_id += 1;
        let mut chunk = Chunk::new(id, handle, bda, new_cap);
        let off = chunk.alloc(alloc_size, align)?;
        let out = Suballoc {
            handle: chunk.handle.clone(),
            chunk_id: Some(id),
            offset: off,
            size: alloc_size,
            bda: chunk.bda + off as u64,
        };
        self.chunk_vram_bytes += new_cap;
        self.live_bytes += alloc_size;
        self.chunks.push(chunk);
        Some(out)
    }
}

// ---------------------------------------------------------------------------
// Range-overlap-safe Residency Map & Ownership Table
// ---------------------------------------------------------------------------

/// Entry inside the non-overlapping guest-VA -> `DEVICE_LOCAL` residency map.
#[derive(Clone)]
pub struct ResidencyEntry<H: Clone> {
    pub start: usize,
    pub end: usize,
    pub class: ResidencyClass,
    pub alloc: Suballoc<H>,
    /// Generation counter (`finals`) bumped on every write-lock close.
    pub generation: u64,
    /// Active CPU write locks on this buffer (`BufObj` open-lock tracking).
    pub open_locks: u32,
    /// Whether the object is a borrowed-memory `BufObj` (released via `gbuf_release`).
    pub borrowed: bool,
    /// Async readback state (populated only for `ResidencyClass::CopyBack`).
    pub copyback: Option<Arc<CopyBackState>>,
}

impl<H: Clone> ResidencyEntry<H> {
    #[inline]
    pub fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }
}

/// Non-overlapping guest-VA range table for all `DEVICE_LOCAL` resident buffers.
pub struct ResidencyMap<H: Clone> {
    entries: BTreeMap<usize, ResidencyEntry<H>>,
    class_counts: [usize; ResidencyClass::COUNT],
    class_bytes: [usize; ResidencyClass::COUNT],
}

impl<H: Clone> Default for ResidencyMap<H> {
    fn default() -> Self {
        Self::new()
    }
}

impl<H: Clone> ResidencyMap<H> {
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            class_counts: [0; ResidencyClass::COUNT],
            class_bytes: [0; ResidencyClass::COUNT],
        }
    }

    /// Returns true if any existing entry intersects `[start, end)`.
    pub fn overlaps(&self, start: usize, end: usize) -> bool {
        if start >= end {
            return false;
        }
        if let Some((&k, e)) = self.entries.range(..end).next_back() {
            if k < end && e.end > start {
                return true;
            }
        }
        false
    }

    /// Inserts `entry` only if `[entry.start, entry.end)` does not overlap any existing entry.
    pub fn insert(&mut self, entry: ResidencyEntry<H>) -> bool {
        if entry.start >= entry.end || self.overlaps(entry.start, entry.end) {
            return false;
        }
        let c = entry.class.index();
        let len = entry.len();
        self.class_counts[c] += 1;
        self.class_bytes[c] += len;
        self.entries.insert(entry.start, entry);
        true
    }

    /// Looks up the resident entry completely containing `[va, va + len)`.
    #[inline]
    pub fn lookup(&self, va: usize, len: usize) -> Option<&ResidencyEntry<H>> {
        let end = va.checked_add(len)?;
        let (&base, e) = self.entries.range(..=va).next_back()?;
        (base <= va && end <= e.end).then_some(e)
    }

    /// Mutable lookup of the resident entry completely containing `[va, va + len)`.
    #[inline]
    pub fn lookup_mut(&mut self, va: usize, len: usize) -> Option<&mut ResidencyEntry<H>> {
        let end = va.checked_add(len)?;
        let (&base, e) = self.entries.range_mut(..=va).next_back()?;
        (base <= va && end <= e.end).then_some(e)
    }

    /// Removes the exact entry starting at `start`, returning it.
    pub fn remove_exact(&mut self, start: usize) -> Option<ResidencyEntry<H>> {
        let e = self.entries.remove(&start)?;
        let c = e.class.index();
        self.class_counts[c] = self.class_counts[c].saturating_sub(1);
        self.class_bytes[c] = self.class_bytes[c].saturating_sub(e.len());
        Some(e)
    }

    /// Removes all entries intersecting `[start, start + len)`, returning them.
    pub fn remove_overlapping(&mut self, start: usize, len: usize) -> Vec<ResidencyEntry<H>> {
        let end = start.saturating_add(len);
        if start >= end || self.entries.is_empty() {
            return Vec::new();
        }
        let start_key = self
            .entries
            .range(..start)
            .next_back()
            .filter(|(_, e)| e.end > start)
            .map(|(&k, _)| k)
            .unwrap_or(start);
        let keys: Vec<usize> = self
            .entries
            .range(start_key..end)
            .filter_map(|(&k, e)| (k < end && e.end > start).then_some(k))
            .collect();
        let mut removed = Vec::with_capacity(keys.len());
        for k in keys {
            if let Some(e) = self.remove_exact(k) {
                removed.push(e);
            }
        }
        removed
    }

    /// Returns sorted, non-overlapping resident `[start, end)` intervals intersecting `[lo, hi)`,
    /// clipped to `[lo, hi)`. Used by `wsync` to skip pages owned by `vk_vram_residency`.
    pub fn ranges_overlapping(&self, lo: usize, hi: usize) -> Vec<(usize, usize)> {
        if lo >= hi || self.entries.is_empty() {
            return Vec::new();
        }
        let start_key = self
            .entries
            .range(..lo)
            .next_back()
            .filter(|(_, e)| e.end > lo)
            .map(|(&k, _)| k)
            .unwrap_or(lo);
        let mut out: Vec<(usize, usize)> = Vec::new();
        for (&k, e) in self.entries.range(start_key..hi) {
            if k >= hi {
                break;
            }
            if e.end <= lo {
                continue;
            }
            let a = k.max(lo);
            let b = e.end.min(hi);
            if a < b {
                match out.last_mut() {
                    Some(last) if a <= last.1 => last.1 = last.1.max(b),
                    _ => out.push((a, b)),
                }
            }
        }
        out
    }

    /// Returns true if a single resident entry (or contiguous resident entries) completely
    /// covers `[lo, hi)`.
    pub fn is_fully_covered(&self, lo: usize, hi: usize) -> bool {
        if lo >= hi || self.entries.is_empty() {
            return false;
        }
        if let Some((&base, e)) = self.entries.range(..=lo).next_back() {
            if base <= lo && hi <= e.end {
                return true;
            }
        }
        let ranges = self.ranges_overlapping(lo, hi);
        ranges.len() == 1 && ranges[0] == (lo, hi)
    }

    #[inline]
    pub fn class_counts(&self) -> [usize; ResidencyClass::COUNT] {
        self.class_counts
    }

    #[inline]
    pub fn class_bytes(&self) -> [usize; ResidencyClass::COUNT] {
        self.class_bytes
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

// ---------------------------------------------------------------------------
// HeapFeed pure range-subtraction helpers (`cards_own`: frame heaps 4 & 5)
// ---------------------------------------------------------------------------

/// Merges a slice of `[from, to)` intervals into sorted, disjoint intervals.
pub fn merge_intervals(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut sorted: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    sorted.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
    for (a, b) in sorted {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    merged
}

/// Returns the sub-ranges of `[from, to)` lying outside all sorted, disjoint `excluded` intervals.
pub fn subtract_intervals(
    from: usize,
    to: usize,
    excluded: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    if from >= to {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cur = from;
    for &(ea, eb) in excluded {
        if eb <= cur {
            continue;
        }
        if ea >= to {
            break;
        }
        if ea > cur {
            out.push((cur, ea));
        }
        cur = eb.max(cur);
        if cur >= to {
            break;
        }
    }
    if cur < to {
        out.push((cur, to));
    }
    out
}

// ---------------------------------------------------------------------------
// Phase I3: Bounded CPU Shadow-Mirror Cache for `DEVICE_LOCAL` `mapped_shadows`
// ---------------------------------------------------------------------------

/// Default bounded CPU mirror cache size in MiB for `DEVICE_LOCAL` VRAM slabs
/// (`slab.mapped.is_null()`). Controlled by `VICTORY_VK_VRAM_MIRROR_MB` (`0` disables).
/// 1536 MiB = 24576 × 64 KiB pages = 24 MiB/shard across 64 shards (host RAM only, 0 VRAM cost).
pub const DEFAULT_VRAM_MIRROR_MB: usize = 1536;

/// Reads `VICTORY_VK_VRAM_MIRROR_MB` (default `1536` MiB = 24576 × 64 KiB pages, max `2048` MiB).
pub fn vram_mirror_max_pages() -> usize {
    static PAGES: OnceLock<usize> = OnceLock::new();
    *PAGES.get_or_init(|| {
        let mb = std::env::var("VICTORY_VK_VRAM_MIRROR_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_VRAM_MIRROR_MB)
            .min(2048);
        (mb << 20) / 65_536
    })
}

/// Scalar fallback computing coalesced `(offset, len)` changed runs between `now` and `was`
/// where consecutive changed bytes separated by `<= gap` bytes are merged into one run.
fn changed_runs_scalar_into(now: &[u8], was: &[u8], gap: usize, out: &mut Vec<(usize, usize)>) {
    out.clear();
    let n = now.len().min(was.len());
    let mut i = 0usize;
    let mut run_start: Option<usize> = None;
    let mut run_end: usize = 0;

    while i < n {
        if now[i] != was[i] {
            let s = i;
            i += 1;
            while i < n && now[i] != was[i] {
                i += 1;
            }
            match run_start {
                Some(_) if s <= run_end.saturating_add(gap) => {
                    run_end = i;
                }
                Some(rs) => {
                    out.push((rs, run_end - rs));
                    run_start = Some(s);
                    run_end = i;
                }
                None => {
                    run_start = Some(s);
                    run_end = i;
                }
            }
        } else {
            i += 1;
        }
    }
    if let Some(rs) = run_start {
        out.push((rs, run_end - rs));
    }
}

/// AVX2 64B/iter diff loop computing bit-exact coalesced `(offset, len)` changed runs
/// between `now` and `was`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn changed_runs_avx2_inner(now: &[u8], was: &[u8], gap: usize, out: &mut Vec<(usize, usize)>) {
    use std::arch::x86_64::*;
    out.clear();
    let n = now.len().min(was.len());
    let ap = now.as_ptr();
    let bp = was.as_ptr();
    let mut i = 0usize;
    let mut run_start: Option<usize> = None;
    let mut run_end: usize = 0;

    #[inline(always)]
    fn push_diff(
        start: usize,
        end: usize,
        gap: usize,
        run_start: &mut Option<usize>,
        run_end: &mut usize,
        out: &mut Vec<(usize, usize)>,
    ) {
        match *run_start {
            Some(_) if start <= (*run_end).saturating_add(gap) => {
                *run_end = end;
            }
            Some(rs) => {
                out.push((rs, *run_end - rs));
                *run_start = Some(start);
                *run_end = end;
            }
            None => {
                *run_start = Some(start);
                *run_end = end;
            }
        }
    }

    while i + 64 <= n {
        // SAFETY: `i + 64 <= n <= now.len(), was.len()`.
        let a0 = unsafe { _mm256_loadu_si256(ap.add(i).cast()) };
        let b0 = unsafe { _mm256_loadu_si256(bp.add(i).cast()) };
        let a1 = unsafe { _mm256_loadu_si256(ap.add(i + 32).cast()) };
        let b1 = unsafe { _mm256_loadu_si256(bp.add(i + 32).cast()) };
        let eq0 = _mm256_cmpeq_epi8(a0, b0);
        let eq1 = _mm256_cmpeq_epi8(a1, b1);
        let both_eq = _mm256_and_si256(eq0, eq1);
        if _mm256_movemask_epi8(both_eq) == -1i32 {
            i += 64;
            continue;
        }
        let m0 = (!_mm256_movemask_epi8(eq0) as u32) as u64;
        let m1 = (!_mm256_movemask_epi8(eq1) as u32) as u64;
        let mut diff_mask = m0 | (m1 << 32);
        while diff_mask != 0 {
            let lo = diff_mask.trailing_zeros() as usize;
            let shifted = diff_mask >> lo;
            let run_len = (!shifted).trailing_zeros() as usize;
            push_diff(i + lo, i + lo + run_len, gap, &mut run_start, &mut run_end, out);
            if lo + run_len >= 64 {
                break;
            }
            diff_mask &= !(((1u64 << run_len) - 1) << lo);
        }
        i += 64;
    }

    while i < n {
        if now[i] != was[i] {
            let s = i;
            i += 1;
            while i < n && now[i] != was[i] {
                i += 1;
            }
            push_diff(s, i, gap, &mut run_start, &mut run_end, out);
        } else {
            i += 1;
        }
    }
    if let Some(rs) = run_start {
        out.push((rs, run_end - rs));
    }
}

/// Computes coalesced `(offset, len)` changed runs between `now` and `was`,
/// dispatching to AVX2 64B/iter on x86_64 when supported at runtime and falling
/// back to the bit-exact scalar implementation otherwise.
pub fn changed_runs_fast_into(now: &[u8], was: &[u8], gap: usize, out: &mut Vec<(usize, usize)>) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime feature check verified AVX2 support.
            unsafe { changed_runs_avx2_inner(now, was, gap, out) };
            return;
        }
    }
    changed_runs_scalar_into(now, was, gap, out);
}

/// Result of diffing a 64 KiB guest page against `VramSlabMirrorCache`.
#[derive(Debug, PartialEq, Eq)]
pub enum MirrorDiffResult {
    /// Page contents are byte-for-byte identical to the last staged copy (false-dirty: stage 0 B!).
    Unchanged,
    /// Only these `(offset, len)` byte runs changed; mirror updated in-place.
    ChangedRuns(Vec<(usize, usize)>),
    /// Cache miss, disabled, or size mismatch; caller must stage the full page (mirror now seeded).
    StageFull,
}

/// Zero-allocation status returned by [`VramSlabMirrorCache::diff_or_seed_into`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirrorDiffStatus {
    /// Page contents are byte-for-byte identical to the last staged copy (false-dirty: stage 0 B!).
    Unchanged,
    /// Changed `(offset, len)` byte runs were written into caller's `runs_out`; mirror updated in-place.
    Changed,
    /// Cache miss, disabled, or size mismatch; caller must stage the full page (mirror now seeded).
    StageFull,
}

/// Internal result of an unlocked guest-vs-mirror direct diff probe.
enum DirectDiffResult {
    /// Guest slice matched the mirror byte-for-byte; 0 bytes written to `now_buf`.
    Unchanged,
    /// Single-pass 64B-block mask diff: ONLY differing 64B blocks were written to `now_buf`.
    ChangedMask([u64; 16]),
    /// Prefix-skipping diff (non-64B-multiple tail slice): `now_buf[first_off..nbytes]` populated.
    ChangedFrom(usize),
}

#[inline]
fn mirror_runs_from_64b_mask(
    dirty_blocks: &[u64; 16],
    len: usize,
    out_runs: &mut Vec<(usize, usize)>,
) {
    #[cfg(windows)]
    {
        crate::safecopy::runs_from_64b_mask(dirty_blocks, len, 0, out_runs);
    }
    #[cfg(not(windows))]
    {
        out_runs.clear();
        let max_bytes = len.min(65_536);
        if max_bytes == 0 {
            return;
        }
        let total_blocks = max_bytes.div_ceil(64);
        let word_count = total_blocks.div_ceil(64);
        for (word_idx, &raw) in dirty_blocks.iter().enumerate().take(word_count) {
            let mut w = raw;
            if word_idx + 1 == word_count {
                let rem = total_blocks - word_idx * 64;
                if rem < 64 {
                    w &= (1u64 << rem) - 1;
                }
            }
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let ones = (w >> tz).trailing_ones() as usize;
                let run_start = (word_idx * 64 + tz) << 6;
                let run_end = ((word_idx * 64 + tz + ones) << 6).min(max_bytes);
                match out_runs.last_mut() {
                    Some(last) if run_start <= last.0.saturating_add(last.1) => {
                        last.1 = run_end - last.0;
                    }
                    _ => out_runs.push((run_start, run_end - run_start)),
                }
                let next_bit = tz + ones;
                if next_bit >= 64 {
                    break;
                }
                w &= !((1u64 << next_bit) - 1);
            }
        }
    }
}

const MIRROR_SHARDS: usize = 64;

#[inline]
fn mirror_shard_idx(slab_raw: u64, page_idx: usize) -> usize {
    ((slab_raw.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (page_idx as u64))
        & (MIRROR_SHARDS as u64 - 1)) as usize
}

/// Fast non-cryptographic hasher for internal `(slab_raw, dst_off)` mirror shard keys.
#[derive(Default)]
struct MirrorFxHasher {
    hash: u64,
}

impl std::hash::Hasher for MirrorFxHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.hash = self.hash.rotate_left(5) ^ (b as u64);
            self.hash = self.hash.wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

type MirrorIndexMap = HashMap<(u64, usize), usize, std::hash::BuildHasherDefault<MirrorFxHasher>>;

struct ClockEntry {
    key: (u64, usize),
    data: Arc<[u8]>,
    valid_len: usize,
    ref_bit: bool,
    version: u64,
}

struct MirrorShard {
    max_pages: usize,
    index: MirrorIndexMap,
    entries: Vec<Option<ClockEntry>>,
    free_slots: Vec<usize>,
    clock_hand: usize,
    free_bufs: Vec<Arc<[u8]>>,
    has_unaligned: bool,
    next_ver: u64,
    hits: u64,
    misses: u64,
    false_dirty: u64,
    evictions: u64,
    bytes_saved: u64,
}

impl MirrorShard {
    fn new(max_pages: usize) -> Self {
        Self {
            max_pages,
            index: MirrorIndexMap::with_capacity_and_hasher(
                max_pages.min(128),
                std::hash::BuildHasherDefault::default(),
            ),
            entries: Vec::with_capacity(max_pages.min(128)),
            free_slots: Vec::new(),
            clock_hand: 0,
            free_bufs: Vec::new(),
            has_unaligned: false,
            next_ver: 1,
            hits: 0,
            misses: 0,
            false_dirty: 0,
            evictions: 0,
            bytes_saved: 0,
        }
    }

    #[inline]
    fn bump_ver(&mut self) -> u64 {
        let v = self.next_ver;
        self.next_ver = self.next_ver.wrapping_add(1).max(1);
        v
    }

    #[inline]
    fn alloc_fresh_buf() -> Arc<[u8]> {
        // SAFETY: zero-initialized `[u8; 65_536]` has all bytes valid.
        unsafe { Arc::<[u8]>::new_zeroed_slice(65_536).assume_init() }
    }

    #[inline]
    fn try_pop_free_buf(&mut self) -> Option<Arc<[u8]>> {
        while let Some(buf) = self.free_bufs.pop() {
            if Arc::strong_count(&buf) == 1 {
                return Some(buf);
            }
        }
        None
    }

    fn alloc_buf_from(free_bufs: &mut Vec<Arc<[u8]>>) -> Arc<[u8]> {
        while let Some(buf) = free_bufs.pop() {
            if Arc::strong_count(&buf) == 1 {
                return buf;
            }
        }
        Self::alloc_fresh_buf()
    }

    fn alloc_buf(&mut self) -> Arc<[u8]> {
        Self::alloc_buf_from(&mut self.free_bufs)
    }

    const MAX_FREE_BUFS_PER_SHARD: usize = 32;

    #[inline]
    fn recycle_buf(free_bufs: &mut Vec<Arc<[u8]>>, buf: Arc<[u8]>) {
        if free_bufs.len() < Self::MAX_FREE_BUFS_PER_SHARD && Arc::strong_count(&buf) == 1 {
            free_bufs.push(buf);
        }
    }

    #[inline]
    fn make_slot_data_mut<'a>(
        free_bufs: &mut Vec<Arc<[u8]>>,
        data: &'a mut Arc<[u8]>,
        copy_len: usize,
    ) -> &'a mut [u8] {
        if Arc::strong_count(data) > 1 {
            let mut fresh = Self::alloc_buf_from(free_bufs);
            let dst = Arc::get_mut(&mut fresh).expect("fresh Arc has refcount 1");
            if copy_len > 0 {
                dst[..copy_len].copy_from_slice(&data[..copy_len]);
            }
            *data = fresh;
        }
        Arc::get_mut(data).expect("unique Arc under shard mutex")
    }

    fn evict_one(&mut self) -> Option<usize> {
        let n = self.entries.len();
        if n == 0 || self.index.is_empty() {
            return None;
        }
        // Two passes around the clock ring suffice: pass 1 clears `ref_bit` on hot
        // entries and evicts the first cold entry; pass 2 guarantees finding an entry.
        for _ in 0..(n * 2 + 1) {
            if self.clock_hand >= n {
                self.clock_hand = 0;
            }
            let idx = self.clock_hand;
            self.clock_hand += 1;
            if self.clock_hand >= n {
                self.clock_hand = 0;
            }
            let Some(slot) = self.entries[idx].as_mut() else {
                continue;
            };
            if slot.ref_bit {
                slot.ref_bit = false;
                continue;
            }
            let old = self.entries[idx].take().unwrap();
            self.index.remove(&old.key);
            self.evictions += 1;
            Self::recycle_buf(&mut self.free_bufs, old.data);
            return Some(idx);
        }
        None
    }

    fn insert_entry(&mut self, key: (u64, usize), data: Arc<[u8]>, valid_len: usize) {
        if (key.1 & 0xFFFF) != 0 {
            self.has_unaligned = true;
        }
        let slot_idx = if self.index.len() >= self.max_pages {
            self.evict_one().unwrap_or_else(|| {
                let idx = self.entries.len();
                self.entries.push(None);
                idx
            })
        } else if let Some(idx) = self.free_slots.pop() {
            idx
        } else {
            let idx = self.entries.len();
            self.entries.push(None);
            idx
        };
        let version = self.bump_ver();
        self.entries[slot_idx] = Some(ClockEntry {
            key,
            data,
            valid_len,
            ref_bit: false,
            version,
        });
        self.index.insert(key, slot_idx);
    }

    fn diff_or_seed<F>(
        &mut self,
        slab_raw: u64,
        dst_off: usize,
        now: &[u8],
        diff_fn: F,
    ) -> (MirrorDiffResult, bool)
    where
        F: FnOnce(&[u8], &[u8]) -> Vec<(usize, usize)>,
    {
        if self.max_pages == 0 {
            return (MirrorDiffResult::StageFull, false);
        }
        let key = (slab_raw, dst_off);
        if let Some(&idx) = self.index.get(&key)
            && self.entries[idx].is_some()
        {
            let valid_len = {
                let slot = self.entries[idx].as_mut().unwrap();
                slot.ref_bit = true;
                slot.valid_len
            };
            if valid_len == now.len() {
                self.hits += 1;
                let runs = {
                    let slot = self.entries[idx].as_ref().unwrap();
                    diff_fn(now, &slot.data[..now.len()])
                };
                if runs.is_empty() {
                    self.false_dirty += 1;
                    self.bytes_saved += now.len() as u64;
                    return (MirrorDiffResult::Unchanged, false);
                }
                let ver = self.bump_ver();
                let slot = self.entries[idx].as_mut().unwrap();
                let data_mut = Self::make_slot_data_mut(&mut self.free_bufs, &mut slot.data, now.len());
                let mut staged = 0usize;
                for &(off, len) in &runs {
                    data_mut[off..off + len].copy_from_slice(&now[off..off + len]);
                    staged += len;
                }
                slot.version = ver;
                self.bytes_saved += now.len().saturating_sub(staged) as u64;
                return (MirrorDiffResult::ChangedRuns(runs), true);
            }
            // Length changed (rare tail boundary): refresh whole page in-place.
            self.misses += 1;
            let ver = self.bump_ver();
            let slot = self.entries[idx].as_mut().unwrap();
            let data_mut = Self::make_slot_data_mut(&mut self.free_bufs, &mut slot.data, 0);
            data_mut[..now.len()].copy_from_slice(now);
            slot.valid_len = now.len();
            slot.version = ver;
            return (MirrorDiffResult::StageFull, true);
        }
        self.misses += 1;
        let mut buf = self.alloc_buf();
        Arc::get_mut(&mut buf).expect("fresh Arc")[..now.len()].copy_from_slice(now);
        self.insert_entry(key, buf, now.len());
        (MirrorDiffResult::StageFull, true)
    }

    fn seed_page(&mut self, slab_raw: u64, dst_off: usize, now: &[u8]) -> bool {
        if self.max_pages == 0 {
            return false;
        }
        let key = (slab_raw, dst_off);
        if let Some(&idx) = self.index.get(&key)
            && self.entries[idx].is_some()
        {
            let ver = self.bump_ver();
            let slot = self.entries[idx].as_mut().unwrap();
            slot.ref_bit = true;
            let data_mut = Self::make_slot_data_mut(&mut self.free_bufs, &mut slot.data, 0);
            data_mut[..now.len()].copy_from_slice(now);
            slot.valid_len = now.len();
            slot.version = ver;
            return true;
        }
        let mut buf = self.alloc_buf();
        Arc::get_mut(&mut buf).expect("fresh Arc")[..now.len()].copy_from_slice(now);
        self.insert_entry(key, buf, now.len());
        true
    }

    fn invalidate_exact_if_overlapping(
        &mut self,
        slab_raw: u64,
        dst_off: usize,
        off_lo: usize,
        off_hi: usize,
    ) -> bool {
        let key = (slab_raw, dst_off);
        let Some(&idx) = self.index.get(&key) else {
            return false;
        };
        let overlaps = self.entries[idx]
            .as_ref()
            .is_some_and(|slot| dst_off < off_hi && dst_off.saturating_add(slot.valid_len) > off_lo);
        if overlaps {
            self.index.remove(&key);
            if let Some(old) = self.entries[idx].take() {
                Self::recycle_buf(&mut self.free_bufs, old.data);
            }
            self.free_slots.push(idx);
            return true;
        }
        false
    }

    fn invalidate_range_retain(&mut self, slab_raw: u64, off_lo: usize, off_hi: usize) -> bool {
        if self.index.is_empty() {
            return false;
        }
        let mut removed = false;
        let entries = &mut self.entries;
        let free_slots = &mut self.free_slots;
        let free_bufs = &mut self.free_bufs;
        self.index.retain(|&(s_raw, dst_off), &mut idx| {
            let Some(slot) = entries[idx].as_ref() else {
                return false;
            };
            if s_raw == slab_raw
                && dst_off < off_hi
                && dst_off.saturating_add(slot.valid_len) > off_lo
            {
                if let Some(old) = entries[idx].take() {
                    Self::recycle_buf(free_bufs, old.data);
                }
                free_slots.push(idx);
                removed = true;
                false
            } else {
                true
            }
        });
        removed
    }
}

#[repr(align(64))]
struct MirrorShardSlot {
    mtx: Mutex<MirrorShard>,
    /// Incremented (`Release`) under `mtx` whenever any entry in this shard is mutated,
    /// inserted, evicted, or invalidated so lock-free `Unchanged` diffs detect races.
    mut_gen: AtomicU64,
    lf_hits: AtomicU64,
    lf_false_dirty: AtomicU64,
    lf_bytes_saved: AtomicU64,
}

impl MirrorShardSlot {
    fn new(max_pages: usize) -> Self {
        Self {
            mtx: Mutex::new(MirrorShard::new(max_pages)),
            mut_gen: AtomicU64::new(0),
            lf_hits: AtomicU64::new(0),
            lf_false_dirty: AtomicU64::new(0),
            lf_bytes_saved: AtomicU64::new(0),
        }
    }

    /// Bumps `mut_gen` while `self.mtx` is held: avoids an atomic RMW (`lock xadd`)
    /// because `self.mtx` strictly serializes all writers to `mut_gen`.
    #[inline]
    fn bump_mut_gen_locked(&self) {
        let next = self.mut_gen.load(Ordering::Relaxed).wrapping_add(1);
        self.mut_gen.store(next, Ordering::Release);
    }
}

/// Bounded 64-way sharded O(1) clock-hand 64 KiB page mirror cache enabling parallel
/// AVX2 sub-page diffing on `DEVICE_LOCAL` VRAM slabs (`slab.mapped.is_null()`) with
/// zero outer mutex contention, eliminating unconditional 64 KiB staging copies on
/// false-dirty pages without any `V0 -> V1 -> V0` GPU-in-flight race.
pub struct VramSlabMirrorCache {
    max_pages: usize,
    has_unaligned: AtomicBool,
    shards: [MirrorShardSlot; MIRROR_SHARDS],
}

impl VramSlabMirrorCache {
    pub fn new(max_pages: usize) -> Self {
        let per_shard = max_pages.div_ceil(MIRROR_SHARDS);
        Self {
            max_pages,
            has_unaligned: AtomicBool::new(false),
            shards: std::array::from_fn(|_| MirrorShardSlot::new(per_shard)),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.mtx.lock().unwrap_or_else(|e| e.into_inner()).index.len())
            .sum()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.shards
            .iter()
            .all(|s| s.mtx.lock().unwrap_or_else(|e| e.into_inner()).index.is_empty())
    }

    #[inline]
    pub fn max_pages(&self) -> usize {
        self.max_pages
    }

    pub fn hits(&self) -> u64 {
        self.shards
            .iter()
            .map(|s| {
                s.mtx.lock().unwrap_or_else(|e| e.into_inner()).hits
                    + s.lf_hits.load(Ordering::Relaxed)
            })
            .sum()
    }

    pub fn misses(&self) -> u64 {
        self.shards
            .iter()
            .map(|s| s.mtx.lock().unwrap_or_else(|e| e.into_inner()).misses)
            .sum()
    }

    pub fn false_dirty(&self) -> u64 {
        self.shards
            .iter()
            .map(|s| {
                s.mtx.lock().unwrap_or_else(|e| e.into_inner()).false_dirty
                    + s.lf_false_dirty.load(Ordering::Relaxed)
            })
            .sum()
    }

    pub fn evictions(&self) -> u64 {
        self.shards
            .iter()
            .map(|s| s.mtx.lock().unwrap_or_else(|e| e.into_inner()).evictions)
            .sum()
    }

    pub fn bytes_saved(&self) -> u64 {
        self.shards
            .iter()
            .map(|s| {
                s.mtx.lock().unwrap_or_else(|e| e.into_inner()).bytes_saved
                    + s.lf_bytes_saved.load(Ordering::Relaxed)
            })
            .sum()
    }

    /// Diffs `now` against the cached mirror for `(slab_raw, dst_off)` using the built-in
    /// AVX2 64B/iter diff loop (with scalar fallback, 64-byte coalescing gap), populating
    /// `out_runs` and updating the mirror in-place.
    pub fn diff_and_update(
        &self,
        slab_raw: u64,
        dst_off: usize,
        now: &[u8],
        out_runs: &mut Vec<(usize, usize)>,
    ) -> MirrorDiffResult {
        out_runs.clear();
        self.diff_or_seed(slab_raw, dst_off, now, |a, b| {
            changed_runs_fast_into(a, b, 64, out_runs);
            out_runs.clone()
        })
    }

    /// Diffs `now` against the cached mirror for `(slab_raw, dst_off)` using `diff_fn`
    /// (typically AVX2 `changed_runs` + `coalesce_changed_runs`), updating the mirror in-place.
    pub fn diff_or_seed<F>(
        &self,
        slab_raw: u64,
        dst_off: usize,
        now: &[u8],
        diff_fn: F,
    ) -> MirrorDiffResult
    where
        F: FnOnce(&[u8], &[u8]) -> Vec<(usize, usize)>,
    {
        if self.max_pages == 0 || now.is_empty() || now.len() > 65_536 {
            return MirrorDiffResult::StageFull;
        }
        if (dst_off & 0xFFFF) != 0 {
            self.has_unaligned.store(true, Ordering::Release);
        }
        let s_idx = mirror_shard_idx(slab_raw, dst_off >> 16);
        let shard_slot = &self.shards[s_idx];
        let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
        let (res, mutated) = shard.diff_or_seed(slab_raw, dst_off, now, diff_fn);
        if mutated {
            shard_slot.mut_gen.fetch_add(1, Ordering::Release);
        }
        res
    }

    /// Installs an already-populated `buf` (`buf[..valid_len] == now`) into `shard_slot` for
    /// `key` under a brief shard lock, updating an existing slot or inserting a new one.
    fn install_seed_buf(
        shard_slot: &MirrorShardSlot,
        key: (u64, usize),
        buf: Arc<[u8]>,
        valid_len: usize,
    ) {
        let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
        shard.misses += 1;
        if let Some(&idx) = shard.index.get(&key)
            && shard.entries[idx].is_some()
        {
            let ver = shard.bump_ver();
            let shard_ref = &mut *shard;
            let slot = shard_ref.entries[idx].as_mut().unwrap();
            let old = std::mem::replace(&mut slot.data, buf);
            slot.valid_len = valid_len;
            slot.ref_bit = true;
            slot.version = ver;
            MirrorShard::recycle_buf(&mut shard_ref.free_bufs, old);
        } else {
            shard.insert_entry(key, buf, valid_len);
        }
        shard_slot.bump_mut_gen_locked();
    }

    /// Copies `now` into `free_buf` (or a freshly allocated 64 KiB `Arc<[u8]>`) with ZERO locks
    /// held, then installs it into `shard_slot` under a brief O(1) lock.
    fn seed_unlocked(
        shard_slot: &MirrorShardSlot,
        key: (u64, usize),
        now: &[u8],
        free_buf: Option<Arc<[u8]>>,
    ) {
        let mut buf = free_buf.unwrap_or_else(MirrorShard::alloc_fresh_buf);
        Arc::get_mut(&mut buf).expect("unique mirror buf")[..now.len()].copy_from_slice(now);
        Self::install_seed_buf(shard_slot, key, buf, now.len());
    }

    /// Zero-allocation, unlocked-diff variant of [`Self::diff_or_seed`]: diffs `now` against
    /// the cached mirror for `(slab_raw, dst_off)` into caller-provided `runs_out` using
    /// `diff_fn(was, now, runs_out)`, WITHOUT holding `shard_slot.mtx` across `diff_fn` or
    /// full-page 64 KiB copies.
    ///
    /// Uses the same snapshot + monotonic `version` / `mut_gen` verification pattern as
    /// [`Self::diff_guest_or_seed_into`]:
    /// - Probe under a brief shard lock (~20 ns) clones `Arc<[u8]>` (`was_arc`) and records
    ///   `(ver0, mut_gen0)`, then drops the lock before running `diff_fn`.
    /// - `Unchanged`: fast-paths via `mut_gen.load(Acquire) == mut_gen0` with zero second lock;
    ///   if `mut_gen` advanced, re-checks `slot.version == ver0` under a brief lock.
    /// - `Changed`: tiny patches (`<= 4 KiB` with unique `Arc`) update in-place under a brief
    ///   version-checked lock; larger changes (or contended `Arc`) copy `now` into a recycled/new
    ///   `Arc<[u8]>` UNLOCKED and perform an O(1) pointer swap under a version-checked lock.
    /// - Any concurrent invalidation, eviction, or ABA version mismatch (`slot.version != ver0`)
    ///   clears `runs_out`, re-seeds the mirror unlocked with `now`, and returns
    ///   [`MirrorDiffStatus::StageFull`].
    pub fn diff_or_seed_into<F>(
        &self,
        slab_raw: u64,
        dst_off: usize,
        now: &[u8],
        runs_out: &mut Vec<(usize, usize)>,
        diff_fn: F,
    ) -> MirrorDiffStatus
    where
        F: FnOnce(&[u8], &[u8], &mut Vec<(usize, usize)>),
    {
        /// Maximum changed-byte count patched in-place under the shard lock (~100 ns);
        /// larger updates copy `now` unlocked and O(1)-swap the `Arc<[u8]>`.
        const INLINE_PATCH_MAX_BYTES: usize = 4096;

        runs_out.clear();
        if self.max_pages == 0 || now.is_empty() || now.len() > 65_536 {
            return MirrorDiffStatus::StageFull;
        }
        if (dst_off & 0xFFFF) != 0 {
            self.has_unaligned.store(true, Ordering::Release);
        }
        let s_idx = mirror_shard_idx(slab_raw, dst_off >> 16);
        let shard_slot = &self.shards[s_idx];
        let key = (slab_raw, dst_off);

        // Phase 1: brief shard lock to snapshot `(idx, Arc<[u8]>)` on hit, or pop a recycled buf on miss.
        let probe: Result<(usize, Arc<[u8]>, u64, u64), Option<Arc<[u8]>>> = {
            let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&idx) = shard.index.get(&key)
                && let Some(slot) = shard.entries[idx].as_mut()
                && slot.valid_len == now.len()
            {
                if !slot.ref_bit {
                    slot.ref_bit = true;
                }
                let mut_gen0 = shard_slot.mut_gen.load(Ordering::Relaxed);
                Ok((idx, Arc::clone(&slot.data), slot.version, mut_gen0))
            } else {
                Err(shard.try_pop_free_buf())
            }
        };

        let (idx, was_arc, ver0, mut_gen0) = match probe {
            Ok(hit) => hit,
            Err(free_buf) => {
                Self::seed_unlocked(shard_slot, key, now, free_buf);
                return MirrorDiffStatus::StageFull;
            }
        };

        // Phase 2: ZERO locks held across the 64 KiB AVX2 diff!
        diff_fn(&was_arc[..now.len()], now, runs_out);
        // Drop our `Arc` clone BEFORE re-locking so `strong_count` returns to 1 on uncontended hits.
        drop(was_arc);

        // Phase 3a: Unchanged fast path (lock-free when shard had no mutations).
        if runs_out.is_empty() {
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
            if shard_slot.mut_gen.load(Ordering::Acquire) == mut_gen0 {
                shard_slot.lf_hits.fetch_add(1, Ordering::Relaxed);
                shard_slot.lf_false_dirty.fetch_add(1, Ordering::Relaxed);
                shard_slot
                    .lf_bytes_saved
                    .fetch_add(now.len() as u64, Ordering::Relaxed);
                return MirrorDiffStatus::Unchanged;
            }
            let free_buf = {
                let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
                if shard
                    .entries
                    .get(idx)
                    .and_then(|e| e.as_ref())
                    .is_some_and(|s| s.key == key && s.version == ver0 && s.valid_len == now.len())
                {
                    shard.hits += 1;
                    shard.false_dirty += 1;
                    shard.bytes_saved += now.len() as u64;
                    return MirrorDiffStatus::Unchanged;
                }
                shard.try_pop_free_buf()
            };
            // Entry was invalidated, evicted, or updated concurrently: re-seed & StageFull!
            Self::seed_unlocked(shard_slot, key, now, free_buf);
            return MirrorDiffStatus::StageFull;
        }

        // Phase 3b: Changed path — compute staged bytes unlocked, then write back without ever
        // holding the shard lock across a 64 KiB copy.
        let staged: usize = runs_out.iter().map(|&(_, len)| len).sum();
        let free_buf: Option<Arc<[u8]>> = if staged <= INLINE_PATCH_MAX_BYTES {
            let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
            if shard
                .entries
                .get(idx)
                .and_then(|e| e.as_ref())
                .is_some_and(|s| s.key == key && s.version == ver0 && s.valid_len == now.len())
            {
                let ver = shard.bump_ver();
                let slot = shard.entries[idx].as_mut().unwrap();
                if let Some(data_mut) = Arc::get_mut(&mut slot.data) {
                    for &(off, len) in runs_out.iter() {
                        data_mut[off..off + len].copy_from_slice(&now[off..off + len]);
                    }
                    slot.version = ver;
                    shard_slot.bump_mut_gen_locked();
                    shard.hits += 1;
                    shard.bytes_saved += now.len().saturating_sub(staged) as u64;
                    return MirrorDiffStatus::Changed;
                }
                // Another reader concurrently holds a snapshot of this exact slot: fall through
                // to unlocked copy + O(1) swap so we don't COW-copy 64 KiB under the shard lock.
                shard.try_pop_free_buf()
            } else {
                // Concurrent invalidation/eviction/ABA version mismatch!
                let fb = shard.try_pop_free_buf();
                drop(shard);
                runs_out.clear();
                Self::seed_unlocked(shard_slot, key, now, fb);
                return MirrorDiffStatus::StageFull;
            }
        } else {
            let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
            let still_same = shard
                .entries
                .get(idx)
                .and_then(|e| e.as_ref())
                .is_some_and(|s| s.key == key && s.version == ver0 && s.valid_len == now.len());
            let fb = shard.try_pop_free_buf();
            drop(shard);
            if !still_same {
                runs_out.clear();
                Self::seed_unlocked(shard_slot, key, now, fb);
                return MirrorDiffStatus::StageFull;
            }
            fb
        };

        // Unlocked 64 KiB copy into recycled/fresh buffer, then O(1) version-checked swap!
        let mut buf = free_buf.unwrap_or_else(MirrorShard::alloc_fresh_buf);
        Arc::get_mut(&mut buf).expect("unique mirror buf")[..now.len()].copy_from_slice(now);
        let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
        if shard
            .entries
            .get(idx)
            .and_then(|e| e.as_ref())
            .is_some_and(|s| s.key == key && s.version == ver0 && s.valid_len == now.len())
        {
            let ver = shard.bump_ver();
            let shard_ref = &mut *shard;
            let slot = shard_ref.entries[idx].as_mut().unwrap();
            let old = std::mem::replace(&mut slot.data, buf);
            slot.version = ver;
            MirrorShard::recycle_buf(&mut shard_ref.free_bufs, old);
            shard_slot.bump_mut_gen_locked();
            shard_ref.hits += 1;
            shard_ref.bytes_saved += now.len().saturating_sub(staged) as u64;
            return MirrorDiffStatus::Changed;
        }
        // Raced during unlocked copy: install `buf` directly as a seed and report StageFull!
        runs_out.clear();
        shard.misses += 1;
        if let Some(&cur_idx) = shard.index.get(&key)
            && shard.entries[cur_idx].is_some()
        {
            let ver = shard.bump_ver();
            let shard_ref = &mut *shard;
            let slot = shard_ref.entries[cur_idx].as_mut().unwrap();
            let old = std::mem::replace(&mut slot.data, buf);
            slot.valid_len = now.len();
            slot.ref_bit = true;
            slot.version = ver;
            MirrorShard::recycle_buf(&mut shard_ref.free_bufs, old);
        } else {
            shard.insert_entry(key, buf, now.len());
        }
        shard_slot.bump_mut_gen_locked();
        MirrorDiffStatus::StageFull
    }

    /// Fused single-pass guest-vs-mirror diff for `DEVICE_LOCAL` VRAM slabs.
    ///
    /// When a live mirror entry exists with `valid_len == nbytes` and `can_direct_diff && safecopy_on`,
    /// clones the entry's `Arc<[u8]>` under the shard lock (~20 ns), RELEASES the shard lock BEFORE
    /// reading guest memory (eliminating any AB-BA deadlock with VEH / `xmem::PHYSICAL`), and runs
    /// `crate::safecopy::diff_against_mask_no_soft` (for 64B-multiple slices `<= 64 KiB`, eliminating
    /// both the per-page `LAZY.read()` soft check and the second 64 KiB diff pass!) or
    /// `crate::safecopy::diff_against_no_soft` (for non-64B-multiple slices):
    /// - Unchanged: returns `MirrorDiffStatus::Unchanged` with ZERO writes to `now_buf` or the
    ///   mirror after verifying no concurrent invalidation occurred.
    /// - Changed (64B mask fast path): converts `dirty_blocks` directly into contiguous `(off, len)`
    ///   runs (`gap_bytes = 0`, so every byte in every run was written to `now_buf`), updates only
    ///   those runs in the mirror, and returns `MirrorDiffStatus::Changed`.
    /// - Changed (non-64B-multiple path): computes exact coalesced runs over `[first_off..nbytes]`
    ///   via `diff_fn`, updates only changed runs in the mirror, and returns `MirrorDiffStatus::Changed`.
    /// - Otherwise (miss, size mismatch, fault/no-AVX2, `!can_direct_diff`, or concurrent
    ///   invalidation): calls `read_fallback(&mut now_buf[..nbytes])` with ZERO locks held and
    ///   falls back cleanly to [`Self::diff_or_seed_into`].
    ///
    /// # Safety
    /// `pg_lo` is a guest address that may fault (handled cleanly by `safecopy` VEH when
    /// `safecopy_on` is true); `can_direct_diff == true` asserts the caller has already verified
    /// `[pg_lo..pg_lo + nbytes)` contains no soft views; `now_buf.len() >= nbytes`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn diff_guest_or_seed_into<R, F>(
        &self,
        slab_raw: u64,
        dst_off: usize,
        pg_lo: usize,
        nbytes: usize,
        now_buf: &mut [u8],
        safecopy_on: bool,
        can_direct_diff: bool,
        runs_out: &mut Vec<(usize, usize)>,
        read_fallback: R,
        diff_fn: F,
    ) -> MirrorDiffStatus
    where
        R: FnMut(&mut [u8]),
        F: Fn(&[u8], &[u8], &mut Vec<(usize, usize)>),
    {
        self.diff_guest_or_seed_into_with(
            slab_raw,
            dst_off,
            nbytes,
            now_buf,
            can_direct_diff && safecopy_on,
            runs_out,
            |was, out| {
                #[cfg(windows)]
                {
                    // SAFETY: caller guarantees `pg_lo` is a guest address handled by VEH
                    // `safecopy`, `!page_has_soft` when `can_direct_diff`, and zero mirror
                    // shard locks are held here.
                    if was.len() <= 65_536 && (was.len() & 63) == 0 {
                        let mut dirty_blocks = [0u64; 16];
                        match unsafe {
                            crate::safecopy::diff_against_mask_no_soft(
                                pg_lo as *const u8,
                                was,
                                out,
                                &mut dirty_blocks,
                            )
                        } {
                            Some(false) => Some(DirectDiffResult::Unchanged),
                            Some(true) => Some(DirectDiffResult::ChangedMask(dirty_blocks)),
                            None => None,
                        }
                    } else {
                        match unsafe {
                            crate::safecopy::diff_against_no_soft(pg_lo as *const u8, was, out)
                        } {
                            Some(None) => Some(DirectDiffResult::Unchanged),
                            Some(Some(first_off)) => Some(DirectDiffResult::ChangedFrom(first_off)),
                            None => None,
                        }
                    }
                }
                #[cfg(not(windows))]
                {
                    let _ = (pg_lo, was, out);
                    None
                }
            },
            read_fallback,
            diff_fn,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn diff_guest_or_seed_into_with<D, R, F>(
        &self,
        slab_raw: u64,
        dst_off: usize,
        nbytes: usize,
        now_buf: &mut [u8],
        try_direct: bool,
        runs_out: &mut Vec<(usize, usize)>,
        mut direct_diff: D,
        mut read_fallback: R,
        diff_fn: F,
    ) -> MirrorDiffStatus
    where
        D: FnMut(&[u8], &mut [u8]) -> Option<DirectDiffResult>,
        R: FnMut(&mut [u8]),
        F: Fn(&[u8], &[u8], &mut Vec<(usize, usize)>),
    {
        runs_out.clear();
        if self.max_pages == 0 || nbytes == 0 || nbytes > 65_536 || now_buf.len() < nbytes {
            let take = nbytes.min(now_buf.len());
            if take > 0 {
                read_fallback(&mut now_buf[..take]);
            }
            return MirrorDiffStatus::StageFull;
        }
        if (dst_off & 0xFFFF) != 0 {
            self.has_unaligned.store(true, Ordering::Release);
        }
        let s_idx = mirror_shard_idx(slab_raw, dst_off >> 16);
        let shard_slot = &self.shards[s_idx];
        let key = (slab_raw, dst_off);

        if try_direct {
            let probe: Result<(usize, Arc<[u8]>, u64, u64), Option<Arc<[u8]>>> = {
                let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(&idx) = shard.index.get(&key)
                    && let Some(slot) = shard.entries[idx].as_mut()
                    && slot.valid_len == nbytes
                {
                    if !slot.ref_bit {
                        slot.ref_bit = true;
                    }
                    let mut_gen0 = shard_slot.mut_gen.load(Ordering::Relaxed);
                    Ok((idx, Arc::clone(&slot.data), slot.version, mut_gen0))
                } else {
                    Err(shard.try_pop_free_buf())
                }
            };
            match probe {
                Ok((idx, was_arc, ver0, mut_gen0)) => {
                    // ZERO locks held while touching guest memory!
                    let direct_outcome = match direct_diff(&was_arc[..nbytes], &mut now_buf[..nbytes]) {
                        Some(DirectDiffResult::Unchanged) => {
                            drop(was_arc);
                            Some(false)
                        }
                        Some(DirectDiffResult::ChangedMask(mask)) => {
                            // Single-pass AVX2 mask: `gap_bytes = 0` ensures EVERY byte in every
                            // emitted `(off, len)` run was freshly written into `now_buf` (zero
                            // unwritten gap blocks!).
                            mirror_runs_from_64b_mask(&mask, nbytes, runs_out);
                            drop(was_arc);
                            Some(!runs_out.is_empty())
                        }
                        Some(DirectDiffResult::ChangedFrom(first_off)) if first_off < nbytes => {
                            diff_fn(
                                &was_arc[first_off..nbytes],
                                &now_buf[first_off..nbytes],
                                runs_out,
                            );
                            if first_off > 0 {
                                for (off, _) in runs_out.iter_mut() {
                                    *off += first_off;
                                }
                            }
                            // Drop our `Arc` clone BEFORE re-locking so `strong_count` returns to 1.
                            drop(was_arc);
                            Some(!runs_out.is_empty())
                        }
                        Some(DirectDiffResult::ChangedFrom(_)) | None => {
                            drop(was_arc);
                            None
                        }
                    };
                    match direct_outcome {
                        Some(false) => {
                            // Lock-free Unchanged fast path when shard had no concurrent mutations.
                            std::sync::atomic::compiler_fence(Ordering::SeqCst);
                            if shard_slot.mut_gen.load(Ordering::Acquire) == mut_gen0 {
                                shard_slot.lf_hits.fetch_add(1, Ordering::Relaxed);
                                shard_slot.lf_false_dirty.fetch_add(1, Ordering::Relaxed);
                                shard_slot
                                    .lf_bytes_saved
                                    .fetch_add(nbytes as u64, Ordering::Relaxed);
                                return MirrorDiffStatus::Unchanged;
                            }
                            let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
                            if shard
                                .entries
                                .get(idx)
                                .and_then(|e| e.as_ref())
                                .is_some_and(|s| {
                                    s.key == key && s.version == ver0 && s.valid_len == nbytes
                                })
                            {
                                shard.hits += 1;
                                shard.false_dirty += 1;
                                shard.bytes_saved += nbytes as u64;
                                return MirrorDiffStatus::Unchanged;
                            }
                            // Entry was invalidated/evicted/re-seeded concurrently: fall back cleanly.
                        }
                        Some(true) => {
                            let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
                            if shard
                                .entries
                                .get(idx)
                                .and_then(|e| e.as_ref())
                                .is_some_and(|s| {
                                    s.key == key && s.version == ver0 && s.valid_len == nbytes
                                })
                            {
                                let ver = shard.bump_ver();
                                let shard_ref = &mut *shard;
                                let slot = shard_ref.entries[idx].as_mut().unwrap();
                                let data_mut = if let Some(m) = Arc::get_mut(&mut slot.data) {
                                    m
                                } else {
                                    MirrorShard::make_slot_data_mut(
                                        &mut shard_ref.free_bufs,
                                        &mut slot.data,
                                        nbytes,
                                    )
                                };
                                let mut staged = 0usize;
                                for &(off, len) in runs_out.iter() {
                                    data_mut[off..off + len]
                                        .copy_from_slice(&now_buf[off..off + len]);
                                    staged += len;
                                }
                                slot.version = ver;
                                shard_slot.bump_mut_gen_locked();
                                shard_ref.hits += 1;
                                shard_ref.bytes_saved += nbytes.saturating_sub(staged) as u64;
                                return MirrorDiffStatus::Changed;
                            }
                            // Entry changed while unlocked: drop lock, clear runs, fall back to full read.
                            drop(shard);
                            runs_out.clear();
                        }
                        None => {}
                    }
                }
                Err(free_buf) => {
                    // Cold miss / size mismatch: read guest unlocked and seed directly with
                    // `free_buf` (eliminates a redundant second shard lookup + lock cycle).
                    runs_out.clear();
                    read_fallback(&mut now_buf[..nbytes]);
                    Self::seed_unlocked(shard_slot, key, &now_buf[..nbytes], free_buf);
                    return MirrorDiffStatus::StageFull;
                }
            }
        }

        // Fallback path (miss, size mismatch, fault/no-AVX2, `!can_direct_diff`, or raced):
        // read full `[0..nbytes]` with ZERO locks held, then diff/seed into mirror.
        runs_out.clear();
        read_fallback(&mut now_buf[..nbytes]);
        self.diff_or_seed_into(slab_raw, dst_off, &now_buf[..nbytes], runs_out, diff_fn)
    }

    /// Overwrites an existing mirror entry (or seeds it) after an unconditional full-page stage
    /// (e.g. on a GPU-written page where the prior mirror was invalidated by GPU writes).
    pub fn seed_page(&self, slab_raw: u64, dst_off: usize, now: &[u8]) {
        if self.max_pages == 0 || now.is_empty() || now.len() > 65_536 {
            return;
        }
        if (dst_off & 0xFFFF) != 0 {
            self.has_unaligned.store(true, Ordering::Release);
        }
        let s_idx = mirror_shard_idx(slab_raw, dst_off >> 16);
        let shard_slot = &self.shards[s_idx];
        let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
        if shard.seed_page(slab_raw, dst_off, now) {
            shard_slot.mut_gen.fetch_add(1, Ordering::Release);
        }
    }

    /// Invalidates all cached pages intersecting `[off_lo, off_hi)` on `slab_raw`.
    ///
    /// Probes only the affected pages in `[off_lo >> 16 ..= (off_hi - 1) >> 16]` for
    /// spans `< 256` pages (locking each touched shard at most once), and locks each of
    /// the 64 shards once to retain for spans `>= 256` pages.
    pub fn invalidate_range(&self, slab_raw: u64, off_lo: usize, off_hi: usize) {
        if self.max_pages == 0 || off_lo >= off_hi {
            return;
        }
        let last_page = (off_hi - 1) >> 16;
        if !self.has_unaligned.load(Ordering::Acquire) {
            let first_page = off_lo >> 16;
            let page_span = last_page - first_page + 1;
            if page_span >= 256 {
                for shard_slot in &self.shards {
                    let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
                    if shard.invalidate_range_retain(slab_raw, off_lo, off_hi) {
                        shard_slot.mut_gen.fetch_add(1, Ordering::Release);
                    }
                }
            } else if page_span <= MIRROR_SHARDS {
                for page_idx in first_page..=last_page {
                    let s_idx = mirror_shard_idx(slab_raw, page_idx);
                    let shard_slot = &self.shards[s_idx];
                    let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
                    let removed = if shard.has_unaligned {
                        shard.invalidate_range_retain(slab_raw, off_lo, off_hi)
                    } else {
                        shard.invalidate_exact_if_overlapping(
                            slab_raw,
                            page_idx << 16,
                            off_lo,
                            off_hi,
                        )
                    };
                    if removed {
                        shard_slot.mut_gen.fetch_add(1, Ordering::Release);
                    }
                }
            } else {
                let h =
                    (slab_raw.wrapping_mul(0x9e37_79b9_7f4a_7c15) as usize) & (MIRROR_SHARDS - 1);
                for (s_idx, shard_slot) in self.shards.iter().enumerate() {
                    let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
                    if shard.index.is_empty() {
                        continue;
                    }
                    let removed = if shard.has_unaligned {
                        shard.invalidate_range_retain(slab_raw, off_lo, off_hi)
                    } else {
                        let want_mod = h ^ s_idx;
                        let delta = want_mod.wrapping_sub(first_page & (MIRROR_SHARDS - 1))
                            & (MIRROR_SHARDS - 1);
                        let mut page_idx = first_page + delta;
                        let mut any = false;
                        while page_idx <= last_page {
                            if shard.invalidate_exact_if_overlapping(
                                slab_raw,
                                page_idx << 16,
                                off_lo,
                                off_hi,
                            ) {
                                any = true;
                            }
                            page_idx += MIRROR_SHARDS;
                        }
                        any
                    };
                    if removed {
                        shard_slot.mut_gen.fetch_add(1, Ordering::Release);
                    }
                }
            }
            return;
        }

        // Unaligned entries exist: an entry starting in `(off_lo - 65_535) >> 16` can
        // extend past `off_lo`, so scan every affected shard in `[p_lo..=last_page]`.
        let p_lo = off_lo.saturating_sub(65_535) >> 16;
        if last_page - p_lo >= MIRROR_SHARDS - 1 {
            for shard_slot in &self.shards {
                let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
                if shard.invalidate_range_retain(slab_raw, off_lo, off_hi) {
                    shard_slot.mut_gen.fetch_add(1, Ordering::Release);
                }
            }
        } else {
            for page_idx in p_lo..=last_page {
                let s_idx = mirror_shard_idx(slab_raw, page_idx);
                let shard_slot = &self.shards[s_idx];
                let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
                if shard.invalidate_range_retain(slab_raw, off_lo, off_hi) {
                    shard_slot.mut_gen.fetch_add(1, Ordering::Release);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Class 4: Explicit Async GPU->CPU Readback State & Scheduler (`copyback`)
// ---------------------------------------------------------------------------

/// Per-object synchronization state for a `ResidencyClass::CopyBack` buffer.
///
/// Mirrors `larp-upstream/crates/larp-gpu/src/copyback/readbacks.rs`:
/// - `alive` serializes teardown (`gbuf_release_parts`) against async landing callbacks.
/// - `seq` is an even/odd seqlock protecting `last_hash` and title-RAM writes so
///   `tex_unlock` can detect CPU seed writes (e.g. VFX triangle collection) without
///   racing an in-flight landing.
pub struct CopyBackState {
    pub start: usize,
    pub len: usize,
    alive: Mutex<bool>,
    seq: AtomicU64,
    last_hash: Mutex<Option<[u8; 32]>>,
    pub copies_scheduled: AtomicU64,
    pub copies_landed: AtomicU64,
    pub bytes_landed: AtomicU64,
    pub cpu_seed_uploads: AtomicU64,
}

impl CopyBackState {
    pub fn new(start: usize, len: usize) -> Self {
        Self {
            start,
            len,
            alive: Mutex::new(true),
            seq: AtomicU64::new(0),
            last_hash: Mutex::new(None),
            copies_scheduled: AtomicU64::new(0),
            copies_landed: AtomicU64::new(0),
            bytes_landed: AtomicU64::new(0),
            cpu_seed_uploads: AtomicU64::new(0),
        }
    }

    /// Marks the object dead, blocking until any active async landing finishes.
    pub fn mark_dead(&self) {
        let mut alive = self.alive.lock().unwrap_or_else(|e| e.into_inner());
        *alive = false;
    }

    pub fn is_alive(&self) -> bool {
        *self.alive.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Records the hash of an initial or CPU-seed upload under the seqlock.
    pub fn note_uploaded_bytes(&self, bytes: &[u8]) {
        let hash = *blake3::hash(bytes).as_bytes();
        let mut slot = self.last_hash.lock().unwrap_or_else(|e| e.into_inner());
        *slot = Some(hash);
        self.seq.fetch_add(2, Ordering::Release);
    }

    /// Lands GPU-copied bytes into `dst_buf` (title RAM or test buffer) at `offset`,
    /// returning `true` if the object was still alive and bytes were landed.
    pub fn land_into_slice(&self, offset: usize, src: &[u8], dst_full: &mut [u8]) -> bool {
        let alive = self.alive.lock().unwrap_or_else(|e| e.into_inner());
        if !*alive {
            return false;
        }
        if offset.saturating_add(src.len()) > dst_full.len() {
            return false;
        }
        // Begin seqlock write (even -> odd).
        self.seq.fetch_add(1, Ordering::AcqRel);
        std::sync::atomic::fence(Ordering::Release);
        dst_full[offset..offset + src.len()].copy_from_slice(src);
        let hash = (dst_full.len() <= (16 << 20)).then(|| *blake3::hash(dst_full).as_bytes());
        {
            let mut slot = self.last_hash.lock().unwrap_or_else(|e| e.into_inner());
            *slot = hash;
            self.seq.fetch_add(1, Ordering::Release);
        }
        self.copies_landed.fetch_add(1, Ordering::Relaxed);
        self.bytes_landed.fetch_add(src.len() as u64, Ordering::Relaxed);
        true
    }

    /// Lands GPU-copied bytes directly into live title RAM `[self.start + offset, ...)`.
    ///
    /// # Safety
    /// Caller must ensure `[self.start, self.start + self.len)` is valid mapped title RAM
    /// while `self.alive` is `true` (enforced by `gbuf_release_parts` calling `mark_dead()`).
    #[cfg(windows)]
    pub unsafe fn land_into_title_ram(&self, offset: usize, src: &[u8]) -> bool {
        let alive = self.alive.lock().unwrap_or_else(|e| e.into_inner());
        if !*alive || src.is_empty() || offset.saturating_add(src.len()) > self.len {
            return false;
        }
        self.seq.fetch_add(1, Ordering::AcqRel);
        std::sync::atomic::fence(Ordering::Release);
        // SAFETY: `self.alive` held -> title has not released this buffer; copy into title RAM.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                (self.start + offset) as *mut u8,
                src.len(),
            );
        }
        let hash = if self.len <= (16 << 20) {
            let full = unsafe { std::slice::from_raw_parts(self.start as *const u8, self.len) };
            Some(*blake3::hash(full).as_bytes())
        } else {
            None
        };
        {
            let mut slot = self.last_hash.lock().unwrap_or_else(|e| e.into_inner());
            *slot = hash;
            self.seq.fetch_add(1, Ordering::Release);
        }
        self.copies_landed.fetch_add(1, Ordering::Relaxed);
        self.bytes_landed.fetch_add(src.len() as u64, Ordering::Relaxed);
        true
    }

    /// Checks on `tex_unlock` whether title RAM differs from the last landed/uploaded hash
    /// (detecting CPU seed writes such as the VFX triangle collection).
    pub fn needs_cpu_seed_upload(&self, current_full: &[u8]) -> bool {
        let seq = self.seq.load(Ordering::Acquire);
        if seq % 2 != 0 {
            return false;
        }
        let now = *blake3::hash(current_full).as_bytes();
        std::sync::atomic::fence(Ordering::Acquire);
        let slot = self.last_hash.lock().unwrap_or_else(|e| e.into_inner());
        if self.seq.load(Ordering::Acquire) != seq {
            return false;
        }
        match *slot {
            Some(prev) => prev != now,
            None => true,
        }
    }
}

/// Coalesced GPU-written range on a `CopyBack` object awaiting copyback behind a submit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledCopyBack {
    pub object_start: usize,
    pub offset: usize,
    pub len: usize,
}

/// Pure-Rust per-batch scheduler that collects and coalesces GPU-written sub-ranges
/// across `CopyBack` objects so behind-submit copies are minimal and overlap-free.
#[derive(Default)]
pub struct CopyBackScheduler {
    /// `object_start -> Vec<(offset, end_offset)>`
    dirty: BTreeMap<usize, Vec<(usize, usize)>>,
}

impl CopyBackScheduler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.dirty.is_empty()
    }

    /// Records a GPU write to `[offset, offset + len)` inside `object_start` (clamped to `obj_len`).
    pub fn record_write(&mut self, object_start: usize, obj_len: usize, offset: usize, len: usize) {
        if len == 0 || offset >= obj_len {
            return;
        }
        let end = offset.saturating_add(len).min(obj_len);
        if end <= offset {
            return;
        }
        self.dirty.entry(object_start).or_default().push((offset, end));
    }

    /// Drains and coalesces all dirty ranges into minimal sorted `ScheduledCopyBack` operations.
    pub fn drain_coalesced(&mut self) -> Vec<ScheduledCopyBack> {
        if self.dirty.is_empty() {
            return Vec::new();
        }
        let map = std::mem::take(&mut self.dirty);
        let mut out = Vec::new();
        for (object_start, ranges) in map {
            let merged = merge_intervals(&ranges);
            for (a, b) in merged {
                out.push(ScheduledCopyBack {
                    object_start,
                    offset: a,
                    len: b - a,
                });
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Buffer Classification Rules (exact port of larp-upstream wcheap + bufobj)
// ---------------------------------------------------------------------------

/// Decision for a buffer created inside `gbuf_create_resource`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferDecision {
    /// Class 4: Readback-flagged UAV buffer (`(mem_flags >> 3) & 2 != 0`).
    CopyBack,
    /// Class 3a: GPU-owned WC UAV (`0x80`) / copy-dst (`0x104` | `0x108`) buffer.
    WcHeap,
    /// Class 3b: CPU-written, GPU-read-only WC or coherent buffer object (`bufobj`).
    BufObj,
    /// Class 5: Leave on existing host slab / mirrored fallback.
    HostFallback,
}

#[derive(Clone, Copy, Debug)]
pub struct BufferCreationContext {
    pub bind: u16,
    pub mem_flags: u16,
    pub allocates: bool,
    pub initial_data: bool,
    pub ring: bool,
    pub taken_ring: bool,
    pub object_ring: bool,
    pub in_wc_heap: bool,
    pub in_coherent: bool,
    pub len: usize,
    pub wcheap_enabled: bool,
    pub copyback_enabled: bool,
    pub borrowed_releases_seen: bool,
}

#[inline]
fn is_gpu_write_bind(bind: u16) -> bool {
    bind & 0x80 != 0 || bind == 0x104 || bind == 0x108
}

#[inline]
fn effective_class_bind(bind: u16, object_ring: bool) -> u16 {
    if object_ring && bind & 0x80 == 0 {
        bind & !0x100
    } else {
        bind
    }
}

/// Pure classification function ported from `larp-upstream` `wcheap.rs` + `bufobj.rs`.
pub fn classify_buffer_creation(ctx: &BufferCreationContext) -> BufferDecision {
    if ctx.len == 0 {
        return BufferDecision::HostFallback;
    }
    // Exclude textures (`mem_flags & 0x1F80 == 0x980`).
    if ctx.mem_flags & 0x1F80 == 0x980 {
        return BufferDecision::HostFallback;
    }
    let is_readback = (ctx.mem_flags >> 3) & 2 != 0;
    let eff_bind = effective_class_bind(ctx.bind, ctx.object_ring);

    // 1. Class 4 — Explicit Async CopyBack: readback mark + UAV bind + allocated in WC/coherent.
    if ctx.allocates && ctx.bind & 0x80 != 0 && is_readback {
        if ctx.copyback_enabled && (ctx.in_coherent || ctx.in_wc_heap) {
            return BufferDecision::CopyBack;
        }
        return BufferDecision::HostFallback;
    }

    // Readback buffers without UAV bind stay safely on host slabs.
    if is_readback {
        return BufferDecision::HostFallback;
    }

    if !ctx.wcheap_enabled {
        return BufferDecision::HostFallback;
    }

    // 2. Class 3a — GPU-owned WC Heap UAV/copy-dst buffer (`wcheap`).
    if ctx.allocates
        && is_gpu_write_bind(eff_bind)
        && (ctx.mem_flags & 3) <= 1
        && ctx.in_wc_heap
    {
        if !ctx.ring || ctx.taken_ring {
            return BufferDecision::WcHeap;
        }
        return BufferDecision::HostFallback;
    }

    // 3. Class 3b — Read-only CPU-written buffer object (`bufobj`).
    let can_track_release = ctx.allocates || ctx.borrowed_releases_seen;
    if can_track_release
        && !is_gpu_write_bind(eff_bind)
        && (ctx.in_wc_heap || ctx.in_coherent)
    {
        return BufferDecision::BufObj;
    }

    BufferDecision::HostFallback
}

// ---------------------------------------------------------------------------
// Global Hook State & Telemetry Counters
// ---------------------------------------------------------------------------

static HEAPFEED_HOOKED: AtomicBool = AtomicBool::new(false);
static WCHEAP_HOOKED: AtomicBool = AtomicBool::new(false);
static BORROWED_RELEASES_SEEN: AtomicBool = AtomicBool::new(false);

/// Fast lock-free `[start, end)` bounds of the active (published) `HeapFeed` 174 MiB graphics heap.
static HEAPFEED_START: AtomicUsize = AtomicUsize::new(0);
static HEAPFEED_END: AtomicUsize = AtomicUsize::new(0);
/// Capture bounds published BEFORE the initial `HeapFeed` scan starts so concurrent title
/// announcements arriving during initial VRAM fill queue into `HeapFeedQueue` and drain
/// strictly after the initial upload without ever being dropped or reordered.
static HEAPFEED_CAPTURE_START: AtomicUsize = AtomicUsize::new(0);
static HEAPFEED_CAPTURE_END: AtomicUsize = AtomicUsize::new(0);
/// Monotonic lifetime epoch bumped on every `HeapFeed` activation and teardown so
/// `release_overlapping` (invoked under `xmem::PHYSICAL`) can invalidate `HeapFeed`
/// lock-free without ever waiting on `heapfeed_flush_lock` or `heapfeed_queue`.
static HEAPFEED_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Dedicated `DEVICE_LOCAL` VRAM bytes currently held by `HeapFeed` (deducted from legacy
/// `mapped_slab_alloc.vram_max_bytes` so total VRAM stays strictly net-zero on 8 GiB GPUs).
static HEAPFEED_VRAM_BYTES: AtomicUsize = AtomicUsize::new(0);
/// True whenever `HeapFeedQueue` holds queued writes not yet drained into `SlabUploadQueue`.
static HEAPFEED_PENDING: AtomicBool = AtomicBool::new(false);
/// Non-zero while a thread is draining/coalescing `HeapFeedQueue` into `SlabUploadQueue`,
/// closing any race where a concurrent submit thread could skip `flush_slab_uploads`.
static HEAPFEED_FLUSHING: AtomicUsize = AtomicUsize::new(0);

/// Auto-flush threshold (16 MiB) for `HeapFeedQueue` during long loading bursts between submits.
#[cfg(all(windows, feature = "vulkan"))]
const HEAPFEED_AUTO_FLUSH_BYTES: usize = 16 << 20;

/// Telemetry counters.
pub struct ResidencyTelemetry {
    pub class_counts: [usize; ResidencyClass::COUNT],
    pub class_bytes: [usize; ResidencyClass::COUNT],
    pub total_vram_mb: usize,
    pub live_vram_mb: usize,
    pub chunk_count: usize,
    pub uploads: u64,
    pub upload_kb: u64,
    pub cb_copies: u64,
    pub cb_landed: u64,
    pub cb_landed_kb: u64,
    pub bo_leaves: u64,
    pub budget_rejects: u64,
    pub heapfeed_hooked: bool,
    pub wcheap_hooked: bool,
    pub hf_events: u64,
    pub hf_layer_writes: u64,
    pub hf_flushes: u64,
    pub hf_coalesced_spans: u64,
    pub hf_fed_reads: u64,
}

impl ResidencyTelemetry {
    /// Formats the compact `vram_res_classes=ap/hf/wc/bo/cb` telemetry string.
    pub fn format_classes(&self) -> String {
        format!(
            "{}/{}/{}/{}/{}M({}/{}/{}/{}/{})",
            self.class_bytes[0] >> 20,
            self.class_bytes[1] >> 20,
            self.class_bytes[2] >> 20,
            self.class_bytes[3] >> 20,
            self.class_bytes[4] >> 20,
            self.class_counts[0],
            self.class_counts[1],
            self.class_counts[2],
            self.class_counts[3],
            self.class_counts[4],
        )
    }
}

struct GlobalMetrics {
    uploads: AtomicU64,
    upload_bytes: AtomicU64,
    cb_copies: AtomicU64,
    cb_landed: AtomicU64,
    cb_landed_bytes: AtomicU64,
    bo_leaves: AtomicU64,
    heapfeed_events: [AtomicU64; 9],
    hf_flushes: AtomicU64,
    hf_coalesced_spans: AtomicU64,
    hf_fed_reads: AtomicU64,
    hf_layer_writes: AtomicU64,
}

static METRICS: GlobalMetrics = GlobalMetrics {
    uploads: AtomicU64::new(0),
    upload_bytes: AtomicU64::new(0),
    cb_copies: AtomicU64::new(0),
    cb_landed: AtomicU64::new(0),
    cb_landed_bytes: AtomicU64::new(0),
    bo_leaves: AtomicU64::new(0),
    heapfeed_events: [const { AtomicU64::new(0) }; 9],
    hf_flushes: AtomicU64::new(0),
    hf_coalesced_spans: AtomicU64::new(0),
    hf_fed_reads: AtomicU64::new(0),
    hf_layer_writes: AtomicU64::new(0),
};

/// Marks that all retail `HeapEvents` hooks are verified and installed.
pub fn heapfeed_set_hooked(on: bool) {
    HEAPFEED_HOOKED.store(on, Ordering::Release);
}

#[inline]
pub fn heapfeed_is_hooked() -> bool {
    HEAPFEED_HOOKED.load(Ordering::Acquire) && heapfeed_env_on()
}

/// Returns the active (published) `[start, end)` guest-VA span of the Class-2 `HeapFeed`
/// graphics heap, or `None` if not resident. Lock-free.
#[inline]
pub fn heapfeed_span() -> Option<(usize, usize)> {
    let end = HEAPFEED_END.load(Ordering::Acquire);
    if end == 0 {
        return None;
    }
    let start = HEAPFEED_START.load(Ordering::Acquire);
    if start != 0 && start < end && HEAPFEED_END.load(Ordering::Acquire) == end {
        Some((start, end))
    } else {
        None
    }
}

/// Returns the `[start, end)` guest-VA span of Class-2 `HeapFeed` as soon as initial capture
/// begins (strictly BEFORE `stamp_mem_dir` and `HEAPFEED_END` publication), closing any window
/// where a concurrent legacy shadow stamp could overwrite `HeapFeed`'s `aux_memory_dir` pages.
/// Lock-free.
#[inline]
pub fn heapfeed_capture_span() -> Option<(usize, usize)> {
    let end = HEAPFEED_CAPTURE_END.load(Ordering::Acquire);
    if end == 0 {
        return None;
    }
    let start = HEAPFEED_CAPTURE_START.load(Ordering::Acquire);
    if start != 0 && start < end && HEAPFEED_CAPTURE_END.load(Ordering::Acquire) == end {
        Some((start, end))
    } else {
        None
    }
}

/// Returns `true` if `[at, at + len.max(1))` is completely contained inside the active
/// `HeapFeed` span (lock-free, equivalent to VODKA `heapfeed::holds`).
#[inline]
pub fn heapfeed_holds(at: usize, len: usize) -> bool {
    let Some((start, end)) = heapfeed_span() else {
        return false;
    };
    let Some(req_end) = at.checked_add(len.max(1)) else {
        return false;
    };
    start <= at && req_end <= end
}

/// Returns `true` if `len > 0` and `[at, at + len)` intersects the active `HeapFeed` span
/// (lock-free).
#[inline]
pub fn heapfeed_overlaps(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let Some((start, end)) = heapfeed_span() else {
        return false;
    };
    let req_end = at.saturating_add(len);
    at < end && req_end > start
}

/// Returns the dedicated `DEVICE_LOCAL` VRAM bytes currently reserved for `HeapFeed`
/// (`0` when `HeapFeed` is inactive).
#[inline]
pub fn heapfeed_vram_bytes() -> usize {
    HEAPFEED_VRAM_BYTES.load(Ordering::Acquire)
}

/// Computes the effective legacy VRAM slab cap after accounting for a dedicated `HeapFeed`
/// allocation so total VRAM stays strictly net-zero on 8 GiB GPUs.
#[inline]
pub const fn effective_legacy_vram_slab_cap(
    vram_max_bytes: usize,
    heapfeed_vram_bytes: usize,
) -> usize {
    vram_max_bytes.saturating_sub(heapfeed_vram_bytes)
}

/// Returns `true` if any `HeapFeed` writes are queued or currently being coalesced/staged
/// into `SlabUploadQueue`. Lock-free.
#[inline]
pub fn heapfeed_has_pending() -> bool {
    HEAPFEED_PENDING.load(Ordering::Acquire) || HEAPFEED_FLUSHING.load(Ordering::Acquire) != 0
}

/// Records a GPU read binding against the resident Class-2 `HeapFeed` buffer (`fed_reads`).
#[inline]
pub fn heapfeed_note_fed_read() {
    METRICS.hf_fed_reads.fetch_add(1, Ordering::Relaxed);
}

/// Marks that retail `WcHeap`/`BufObj` hooks are verified and installed.
pub fn wcheap_set_hooked(on: bool) {
    WCHEAP_HOOKED.store(on, Ordering::Release);
}

#[inline]
pub fn wcheap_is_hooked() -> bool {
    WCHEAP_HOOKED.load(Ordering::Acquire)
}

/// Marks that `gbuf_release` is hooked so borrowed-memory `BufObj` lifetimes are tracked.
pub fn wcheap_set_borrowed_releases_seen(on: bool) {
    BORROWED_RELEASES_SEEN.store(on, Ordering::Release);
}

#[inline]
pub fn borrowed_releases_seen() -> bool {
    BORROWED_RELEASES_SEEN.load(Ordering::Acquire)
}

/// Frame heaps 4 & 5 ranges announced at `frameheap_flip`.
/// - `heap4`: strictly GPU-only (excluded from ALL CPU->GPU uploads).
/// - `heap5`: strictly GPU-only for GPU passes (excluded from all non-`InstanceLists` uploads;
///   only explicit `Event::InstanceLists` ranges from `frameheap_view_finish_fill_items` upload).
#[derive(Default)]
struct HeapFeedCardsOwn {
    heap4: Vec<(usize, usize)>,
    heap4_and_5: Vec<(usize, usize)>,
}

static HEAPFEED_CARDS_OWN: RwLock<HeapFeedCardsOwn> = RwLock::new(HeapFeedCardsOwn {
    heap4: Vec::new(),
    heap4_and_5: Vec::new(),
});

/// Lock-free seqlock + bounding-box atomics mirroring `HEAPFEED_CARDS_OWN` so hot-path
/// `on_heapfeed_written` skips `HEAPFEED_CARDS_OWN.read()` completely (~2 ns, zero shared
/// cache-line writes across recording threads) whenever `[from, to)` is disjoint from the
/// active `heap4` / `heap4_and_5` bounding box.
static CARDS_OWN_SEQ: AtomicU64 = AtomicU64::new(0);
static CARDS_OWN_H4_LO: AtomicUsize = AtomicUsize::new(0);
static CARDS_OWN_H4_HI: AtomicUsize = AtomicUsize::new(0);
static CARDS_OWN_H45_LO: AtomicUsize = AtomicUsize::new(0);
static CARDS_OWN_H45_HI: AtomicUsize = AtomicUsize::new(0);

/// Updates the strictly GPU-only frame heap 4 & 5 ranges from `frameheap_flip`.
pub fn heapfeed_set_cards_own(heap4_ranges: &[(usize, usize)], heap5_ranges: &[(usize, usize)]) {
    let h4 = merge_intervals(heap4_ranges);
    let mut both = Vec::with_capacity(heap4_ranges.len() + heap5_ranges.len());
    both.extend_from_slice(heap4_ranges);
    both.extend_from_slice(heap5_ranges);
    let h45 = merge_intervals(&both);
    let (h4_lo, h4_hi) = h4
        .first()
        .zip(h4.last())
        .map_or((0, 0), |(&(lo, _), &(_, hi))| (lo, hi));
    let (h45_lo, h45_hi) = h45
        .first()
        .zip(h45.last())
        .map_or((0, 0), |(&(lo, _), &(_, hi))| (lo, hi));
    let mut guard = HEAPFEED_CARDS_OWN.write().unwrap_or_else(|e| e.into_inner());
    // Seqlock write begin (even -> odd).
    CARDS_OWN_SEQ.fetch_add(1, Ordering::AcqRel);
    std::sync::atomic::fence(Ordering::Release);
    guard.heap4 = h4;
    guard.heap4_and_5 = h45;
    CARDS_OWN_H4_LO.store(h4_lo, Ordering::Relaxed);
    CARDS_OWN_H4_HI.store(h4_hi, Ordering::Relaxed);
    CARDS_OWN_H45_LO.store(h45_lo, Ordering::Relaxed);
    CARDS_OWN_H45_HI.store(h45_hi, Ordering::Relaxed);
    // Seqlock write end (odd -> even).
    CARDS_OWN_SEQ.fetch_add(1, Ordering::Release);
}

/// Lock-free fast check returning `true` when `[from, to)` is provably disjoint from the
/// `cards_own` ranges applicable to `event` (avoiding `HEAPFEED_CARDS_OWN.read()` entirely).
/// Returns `false` if overlapping OR if a concurrent `frameheap_flip` update is in progress
/// (caller then falls back cleanly to `HEAPFEED_CARDS_OWN.read()`).
#[cfg(any(test, all(windows, feature = "vulkan")))]
#[inline]
fn cards_own_definitely_disjoint(from: usize, to: usize, event: HeapFeedEvent) -> bool {
    let seq1 = CARDS_OWN_SEQ.load(Ordering::Acquire);
    if (seq1 & 1) != 0 {
        return false;
    }
    let (lo, hi) = if event == HeapFeedEvent::InstanceLists {
        (
            CARDS_OWN_H4_LO.load(Ordering::Relaxed),
            CARDS_OWN_H4_HI.load(Ordering::Relaxed),
        )
    } else {
        (
            CARDS_OWN_H45_LO.load(Ordering::Relaxed),
            CARDS_OWN_H45_HI.load(Ordering::Relaxed),
        )
    };
    std::sync::atomic::fence(Ordering::Acquire);
    let seq2 = CARDS_OWN_SEQ.load(Ordering::Acquire);
    if seq1 != seq2 {
        return false;
    }
    hi == 0 || to <= lo || from >= hi
}

/// Zero-allocation result of filtering `[from, to)` against sorted, disjoint `excluded` ranges.
/// Keeps the 99%+ common cases (`Empty`, `Single`) completely on the stack without touching
/// the global allocator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FilteredPieces {
    Empty,
    Single([(usize, usize); 1]),
    Many(Vec<(usize, usize)>),
}

impl FilteredPieces {
    #[inline]
    pub fn as_slice(&self) -> &[(usize, usize)] {
        match self {
            Self::Empty => &[],
            Self::Single(pair) => pair.as_slice(),
            Self::Many(v) => v.as_slice(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }
}

/// Zero-allocation fast-path interval subtraction: returns `FilteredPieces::Single` on the
/// stack whenever `excluded` is empty, disjoint from `[from, to)`, or leaves a single
/// surviving sub-range, and `FilteredPieces::Empty` when completely excluded.
#[inline]
pub fn subtract_intervals_fast(
    from: usize,
    to: usize,
    excluded: &[(usize, usize)],
) -> FilteredPieces {
    if from >= to {
        return FilteredPieces::Empty;
    }
    if excluded.is_empty() {
        return FilteredPieces::Single([(from, to)]);
    }
    let idx = excluded.partition_point(|&(_, eb)| eb <= from);
    if idx >= excluded.len() || excluded[idx].0 >= to {
        return FilteredPieces::Single([(from, to)]);
    }
    let mut cur = from;
    let mut first: Option<(usize, usize)> = None;
    let mut many: Option<Vec<(usize, usize)>> = None;
    for &(ea, eb) in &excluded[idx..] {
        if ea >= to {
            break;
        }
        if ea > cur {
            let piece = (cur, ea);
            if let Some(ref mut v) = many {
                v.push(piece);
            } else if let Some(prev) = first.take() {
                many = Some(vec![prev, piece]);
            } else {
                first = Some(piece);
            }
        }
        cur = eb.max(cur);
        if cur >= to {
            break;
        }
    }
    if cur < to {
        let piece = (cur, to);
        if let Some(ref mut v) = many {
            v.push(piece);
        } else if let Some(prev) = first.take() {
            many = Some(vec![prev, piece]);
        } else {
            first = Some(piece);
        }
    }
    if let Some(v) = many {
        FilteredPieces::Many(v)
    } else if let Some(p) = first {
        FilteredPieces::Single([p])
    } else {
        FilteredPieces::Empty
    }
}

/// Zero-allocation variant of [`heapfeed_filter_pieces`] returning a stack-allocated
/// [`FilteredPieces`] on the 99%+ non-splitting fast path.
#[inline]
pub fn heapfeed_filter_pieces_fast(
    from: usize,
    to: usize,
    event: HeapFeedEvent,
    heap4: &[(usize, usize)],
    heap4_and_5: &[(usize, usize)],
) -> FilteredPieces {
    let excl = if event == HeapFeedEvent::InstanceLists {
        heap4
    } else {
        heap4_and_5
    };
    subtract_intervals_fast(from, to, excl)
}

/// Filters `[from, to)` against `cards_own` heap 4 / heap 5 intervals according to the
/// announcement `event`:
/// - `HeapFeedEvent::InstanceLists` subtracts only `heap4` (frame heap 5 receives explicit
///   instance lists from `frameheap_view_finish_fill_items`).
/// - All other events (including `WriteBack`, `Flip`, `Material`, `RecordPool`,
///   `TransientKick`, and `Layer` / `layer_wrote`) subtract both `heap4` and `heap5` so
///   GPU-written frame heaps are never clobbered by CPU RAM.
pub fn heapfeed_filter_pieces(
    from: usize,
    to: usize,
    event: HeapFeedEvent,
    heap4: &[(usize, usize)],
    heap4_and_5: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    heapfeed_filter_pieces_fast(from, to, event, heap4, heap4_and_5)
        .as_slice()
        .to_vec()
}

/// Removes the full 64 KiB pages strictly contained inside `span` from `[lo, hi)`.
/// Used by `wsync` Step 1 `watch` registration so pages owned by `HeapFeed` never receive
/// `PAGE_READONLY` guards, while preserving any partial leading/trailing boundary page
/// shared with an external neighbor buffer.
pub fn subtract_full_64k_pages_in_span(
    lo: usize,
    hi: usize,
    span: (usize, usize),
) -> Vec<(usize, usize)> {
    if hi <= lo {
        return Vec::new();
    }
    let pg_lo = span.0.next_multiple_of(65_536);
    let pg_hi = span.1 & !65_535;
    if pg_lo < pg_hi {
        subtract_intervals(lo, hi, &[(pg_lo, pg_hi)])
    } else {
        vec![(lo, hi)]
    }
}

/// Default max gap in bytes bridged during `HeapFeed` small-write coalescing (matches VODKA).
pub const HEAPFEED_DEFAULT_COALESCE_GAP: usize = 2048;
/// Maximum length of a single coalesced `HeapFeed` upload span (`256 KiB`, matches VODKA).
pub const HEAPFEED_MAX_SPAN_BYTES: usize = 256 << 10;
/// Maximum total bridged gap bytes across one `HeapFeed` flush (`1 MiB`, matches VODKA).
pub const HEAPFEED_MAX_BRIDGED_GAP_BYTES: usize = 1024 << 10;

/// Reads the configured `HeapFeed` small-gap coalescing threshold in bytes
/// (`VICTORY_HEAP_GAP` or `LARP_HEAP_GAP`, default `2048` B; `0` disables gap bridging).
pub fn heapfeed_coalesce_gap() -> usize {
    static GAP: OnceLock<usize> = OnceLock::new();
    *GAP.get_or_init(|| {
        std::env::var("VICTORY_HEAP_GAP")
            .or_else(|_| std::env::var("LARP_HEAP_GAP"))
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(HEAPFEED_DEFAULT_COALESCE_GAP)
    })
}

/// Returns whether `[from, to)` intersects any sorted, disjoint `[a, b)` range in `skip`.
#[inline]
fn intersects_sorted(from: usize, to: usize, skip: &[(usize, usize)]) -> bool {
    if from >= to || skip.is_empty() {
        return false;
    }
    let idx = skip.partition_point(|&(_, end)| end <= from);
    idx < skip.len() && skip[idx].0 < to
}

/// Single queued CPU->`HeapFeed` write captured atomically under `HeapFeedQueue`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapFeedWrite {
    /// Byte offset relative to the start of the `HeapFeed` graphics heap.
    pub offset: usize,
    /// Byte length of this write.
    pub len: usize,
    /// Start index of the snapshotted bytes in `HeapFeedQueue::data`.
    pub data_start: usize,
    /// Monotonic sequence number preserving strict last-writer-wins order on overlaps.
    pub seq: u64,
}

/// Strictly disjoint, coalesced byte span produced when flushing `HeapFeedQueue`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeapFeedCoalescedSpan {
    pub offset: usize,
    pub bytes: Vec<u8>,
}

/// Pure-Rust coalescing upload queue for Class-2 `HeapFeed` announcements.
///
/// Title threads snapshot live guest memory directly into `data` under this leaf mutex
/// and receive a monotonic `seq`, eliminating cross-thread stale overwrite races and
/// per-announcement `SlabUploadQueue` lock/allocation churn. At GPU flush time,
/// `swap_raw` double-buffers `(writes, data)` in O(1) without dropping capacity, and
/// `coalesce_raw_into` merges overlapping, touching, and safe non-`cards_own` small-gap
/// spans in chronological `seq` order (last-writer-wins) into a single flat scratch buffer
/// with zero per-span heap allocations.
#[derive(Default)]
pub struct HeapFeedQueue {
    writes: Vec<HeapFeedWrite>,
    data: Vec<u8>,
    next_seq: u64,
}

impl HeapFeedQueue {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.writes.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.writes.len()
    }

    #[inline]
    pub fn buffered_bytes(&self) -> usize {
        self.data.len()
    }

    /// Appends a pre-copied byte slice at heap-relative `offset`.
    pub fn push(&mut self, offset: usize, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let data_start = self.data.len();
        self.data.extend_from_slice(bytes);
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.writes.push(HeapFeedWrite {
            offset,
            len: bytes.len(),
            data_start,
            seq,
        });
    }

    /// Reserves `len` bytes inside `self.data`, invokes `read_into` to populate them
    /// atomically under the queue lock, and records the write on success (rolling back on
    /// unreadable guest pages).
    pub fn push_with_reader<F>(&mut self, offset: usize, len: usize, read_into: F) -> bool
    where
        F: FnOnce(&mut [u8]) -> bool,
    {
        if len == 0 {
            return false;
        }
        let data_start = self.data.len();
        self.data.resize(data_start + len, 0);
        if !read_into(&mut self.data[data_start..data_start + len]) {
            self.data.truncate(data_start);
            return false;
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        self.writes.push(HeapFeedWrite {
            offset,
            len,
            data_start,
            seq,
        });
        true
    }

    pub fn clear(&mut self) {
        self.writes.clear();
        self.data.clear();
    }

    /// Takes the raw queued writes and payload buffer, leaving the queue empty while
    /// preserving `next_seq` monotonicity.
    pub fn take_raw(&mut self) -> (Vec<HeapFeedWrite>, Vec<u8>) {
        (
            std::mem::take(&mut self.writes),
            std::mem::take(&mut self.data),
        )
    }

    /// Double-buffers the raw queued writes and payload buffer by clearing caller-owned
    /// scratch buffers and swapping them with `self.writes`/`self.data` in O(1), leaving
    /// the queue empty while preserving both sides' heap capacity and `next_seq` monotonicity.
    pub fn swap_raw(&mut self, writes_out: &mut Vec<HeapFeedWrite>, data_out: &mut Vec<u8>) {
        writes_out.clear();
        data_out.clear();
        std::mem::swap(&mut self.writes, writes_out);
        std::mem::swap(&mut self.data, data_out);
    }

    /// Zero-per-span-allocation coalescer writing strictly sorted, strictly disjoint
    /// `(heap_rel_off, flat_start, len)` spans into `spans_out` and their contiguous payload
    /// bytes into `flat_out`.
    ///
    /// - Strictly overlapping writes (`w.offset < comp_hi`) ALWAYS merge in chronological `seq`
    ///   order (last-writer-wins) so adjacent emitted spans never overlap.
    /// - Touching writes (`w.offset == comp_hi`) merge while the span stays `<= max_span`.
    /// - Small gaps `0 < gap <= max_gap` bridge ONLY when `max_gap > 0`, resulting span
    ///   `<= max_span`, cumulative bridged gap stays within `max_bridged_gap` (reserving 25%
    ///   for narrow `<= 64` B gaps, matching VODKA), guest-VA gap
    ///   `[heap_start + prev_hi, heap_start + next_lo)` does NOT intersect `cards_own_h45`
    ///   (frame heaps 4 & 5), AND `read_gap(prev_hi, gap_dst)` returns `true`; if `read_gap`
    ///   returns `false`, the gap bytes are rolled back and spans split cleanly.
    #[allow(clippy::too_many_arguments)]
    pub fn coalesce_raw_into<F>(
        writes: &mut [HeapFeedWrite],
        data: &[u8],
        heap_start: usize,
        cards_own_h45: &[(usize, usize)],
        max_gap: usize,
        max_span: usize,
        max_bridged_gap: usize,
        spans_out: &mut Vec<(usize, usize, usize)>,
        flat_out: &mut Vec<u8>,
        mut read_gap: F,
    ) where
        F: FnMut(usize, &mut [u8]) -> bool,
    {
        spans_out.clear();
        flat_out.clear();
        if writes.is_empty() {
            return;
        }
        writes.sort_unstable_by_key(|w| (w.offset, w.seq));
        if flat_out.capacity() < data.len() {
            flat_out.reserve(data.len() - flat_out.len());
        }
        let max_span = max_span.max(1);
        let large_gap_budget = (max_bridged_gap * 3) / 4;
        let mut bridged_gap_total: usize = 0;

        // Open output span state: `(span_lo, span_hi, flat_start)`.
        let mut open: Option<(usize, usize, usize)> = None;

        let n = writes.len();
        let mut i = 0usize;
        while i < n {
            let comp_start = i;
            let comp_lo = writes[i].offset;
            let mut comp_hi = comp_lo.saturating_add(writes[i].len);
            let mut has_overlap = false;
            i += 1;
            while i < n {
                let w = writes[i];
                let w_end = w.offset.saturating_add(w.len);
                if w.offset < comp_hi {
                    // Strictly overlapping: MUST remain in the same connected component so
                    // emitted spans never overlap and chronological last-writer-wins holds.
                    has_overlap = true;
                    if w_end > comp_hi {
                        comp_hi = w_end;
                    }
                    i += 1;
                } else if w.offset == comp_hi && w_end.saturating_sub(comp_lo) <= max_span {
                    comp_hi = w_end;
                    i += 1;
                } else {
                    break;
                }
            }
            let comp_len = comp_hi - comp_lo;

            // Decide whether this component extends `open` (touching or safe bridged gap) or
            // starts a brand-new disjoint span.
            let mut extended_open = false;
            if let Some((span_lo, span_hi, flat_start)) = open {
                debug_assert!(comp_lo >= span_hi);
                let gap = comp_lo - span_hi;
                if gap == 0 {
                    if comp_hi.saturating_sub(span_lo) <= max_span {
                        extended_open = true;
                    }
                } else if max_gap > 0
                    && gap <= max_gap
                    && comp_hi.saturating_sub(span_lo) <= max_span
                {
                    let gap_cap = if gap <= 64 {
                        max_bridged_gap
                    } else {
                        large_gap_budget
                    };
                    if bridged_gap_total.saturating_add(gap) <= gap_cap {
                        let gap_from = heap_start.saturating_add(span_hi);
                        let gap_to = heap_start.saturating_add(comp_lo);
                        if !intersects_sorted(gap_from, gap_to, cards_own_h45) {
                            let gap_flat_start = flat_out.len();
                            flat_out.resize(gap_flat_start + gap, 0);
                            if read_gap(
                                span_hi,
                                &mut flat_out[gap_flat_start..gap_flat_start + gap],
                            ) {
                                bridged_gap_total += gap;
                                extended_open = true;
                            } else {
                                // Unreadable gap: roll back cleanly and split spans.
                                flat_out.truncate(gap_flat_start);
                            }
                        }
                    }
                }
                if extended_open {
                    open = Some((span_lo, comp_hi, flat_start));
                } else {
                    spans_out.push((span_lo, flat_start, span_hi - span_lo));
                    open = Some((comp_lo, comp_hi, flat_out.len()));
                }
            } else {
                open = Some((comp_lo, comp_hi, flat_out.len()));
            }

            // Append component `[comp_lo, comp_hi)` directly into `flat_out`.
            if i == comp_start + 1 {
                let w = writes[comp_start];
                flat_out.extend_from_slice(&data[w.data_start..w.data_start + w.len]);
            } else if !has_overlap {
                // Strictly touching writes in ascending offset order: zero sort / zero memset!
                for w in &writes[comp_start..i] {
                    flat_out.extend_from_slice(&data[w.data_start..w.data_start + w.len]);
                }
            } else {
                // Overlapping component: replay in chronological `seq` order (last-writer-wins).
                let cluster = &mut writes[comp_start..i];
                cluster.sort_unstable_by_key(|w| w.seq);
                let dst_base = flat_out.len();
                flat_out.resize(dst_base + comp_len, 0);
                for w in cluster.iter() {
                    let dst = dst_base + (w.offset - comp_lo);
                    flat_out[dst..dst + w.len]
                        .copy_from_slice(&data[w.data_start..w.data_start + w.len]);
                }
            }
        }

        if let Some((span_lo, span_hi, flat_start)) = open {
            spans_out.push((span_lo, flat_start, span_hi - span_lo));
        }
    }

    /// Coalesces raw `(writes, data)` into strictly sorted, strictly disjoint spans,
    /// merging overlapping and touching ranges (`w.offset <= cluster_end`) in chronological
    /// `seq` order (last-writer-wins) without bridging any unannounced gap.
    pub fn coalesce_raw(
        mut writes: Vec<HeapFeedWrite>,
        data: Vec<u8>,
    ) -> Vec<HeapFeedCoalescedSpan> {
        let mut spans = Vec::new();
        let mut flat = Vec::new();
        Self::coalesce_raw_into(
            &mut writes,
            &data,
            0,
            &[],
            0,
            usize::MAX,
            0,
            &mut spans,
            &mut flat,
            |_, _| false,
        );
        spans
            .into_iter()
            .map(|(offset, flat_start, len)| HeapFeedCoalescedSpan {
                offset,
                bytes: flat[flat_start..flat_start + len].to_vec(),
            })
            .collect()
    }

    /// Drains and coalesces all pending writes into strictly disjoint spans.
    pub fn drain_coalesced(&mut self) -> Vec<HeapFeedCoalescedSpan> {
        let (writes, data) = self.take_raw();
        Self::coalesce_raw(writes, data)
    }
}

// ---------------------------------------------------------------------------
// Thread-local `gbuf_create_resource` & ring nesting state (`wcheap`/`bufobj`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct CreatingLocal {
    bind: u16,
    mem_flags: u16,
    allocates: bool,
    initial_data: bool,
    ring: bool,
    taken_ring: bool,
    object_ring: bool,
    registered: Option<(usize, usize, BufferDecision)>,
}

thread_local! {
    static TL_CREATING: Cell<Option<CreatingLocal>> = const { Cell::new(None) };
    static TL_RING_DEPTH: Cell<u32> = const { Cell::new(0) };
    static TL_TAKEN_RING_DEPTH: Cell<u32> = const { Cell::new(0) };
    static TL_OBJECT_RING_DEPTH: Cell<u32> = const { Cell::new(0) };
}

pub fn wcheap_ring_filling(entering: bool) {
    TL_RING_DEPTH.with(|d| {
        d.set(if entering {
            d.get() + 1
        } else {
            d.get().saturating_sub(1)
        })
    });
}

pub fn wcheap_taken_rings_making(entering: bool) {
    TL_TAKEN_RING_DEPTH.with(|d| {
        d.set(if entering {
            d.get() + 1
        } else {
            d.get().saturating_sub(1)
        })
    });
}

pub fn wcheap_object_rings_making(entering: bool) {
    TL_OBJECT_RING_DEPTH.with(|d| {
        d.set(if entering {
            d.get() + 1
        } else {
            d.get().saturating_sub(1)
        })
    });
}

/// Called on entry to `gbuf_create_resource`.
pub fn wcheap_creating(bind: u16, mem_flags: u16, allocates: bool, initial_data: bool) {
    let ring = TL_RING_DEPTH.with(Cell::get) > 0;
    let taken_ring = ring && TL_TAKEN_RING_DEPTH.with(Cell::get) > 0;
    let object_ring = ring && TL_OBJECT_RING_DEPTH.with(Cell::get) > 0;
    TL_CREATING.with(|c| {
        c.set(Some(CreatingLocal {
            bind,
            mem_flags,
            allocates,
            initial_data,
            ring,
            taken_ring,
            object_ring,
            registered: None,
        }));
    });
}

/// Called when `gbuf_create_resource` exits.
pub fn wcheap_create_ended(_ok: bool) {
    TL_CREATING.with(|c| c.set(None));
}

// ---------------------------------------------------------------------------
// Vulkan-backed Manager (`#[cfg(all(windows, feature = "vulkan"))]`)
// ---------------------------------------------------------------------------

#[cfg(all(windows, feature = "vulkan"))]
mod vk_impl {
    use super::*;
    use victory_vulkan::{VulkanDevice, vk};

    /// Owned `DEVICE_LOCAL | SHADER_DEVICE_ADDRESS` Vulkan buffer backing a chunk or
    /// dedicated allocation.
    pub struct VkDeviceLocalBuffer {
        dev: Arc<VulkanDevice>,
        pub buffer: vk::Buffer,
        pub memory: vk::DeviceMemory,
        pub bda: u64,
        pub capacity: usize,
        /// Optional `aux_memory_dir` copy_id assigned when first stamped for `SLOT_MEMORY`.
        pub mem_dir_copy_id: AtomicU64,
    }

    impl Drop for VkDeviceLocalBuffer {
        fn drop(&mut self) {
            victory_vulkan::addresses::gone(self.bda);
            unsafe {
                self.dev.device.destroy_buffer(self.buffer, None);
                self.dev.device.free_memory(self.memory, None);
            }
        }
    }

    fn alloc_device_local_buffer(
        dev: Arc<VulkanDevice>,
        capacity: usize,
    ) -> Option<Arc<VkDeviceLocalBuffer>> {
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        if dev.caps.has_acceleration_structure {
            usage |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        }
        let buf_info = vk::BufferCreateInfo::default()
            .size(capacity as u64)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { dev.device.create_buffer(&buf_info, None) }.ok()?;
        let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
        let count = dev.memory_properties.memory_type_count;
        let mem_type = (0..count).find(|&i| {
            let flags = dev.memory_properties.memory_types[i as usize].property_flags;
            (req.memory_type_bits & (1u32 << i)) != 0
                && flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                && !flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        })?;
        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type)
            .push_next(&mut flags_info);
        let memory = match unsafe { dev.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(_) => {
                unsafe { dev.device.destroy_buffer(buffer, None) };
                return None;
            }
        };
        if unsafe { dev.device.bind_buffer_memory(buffer, memory, 0) }.is_err() {
            unsafe {
                dev.device.destroy_buffer(buffer, None);
                dev.device.free_memory(memory, None);
            }
            return None;
        }
        let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let bda = unsafe { dev.device.get_buffer_device_address(&bda_info) };
        victory_vulkan::addresses::note(bda, capacity as u64, "title buffer kept on the card");
        Some(Arc::new(VkDeviceLocalBuffer {
            dev,
            buffer,
            memory,
            bda,
            capacity,
            mem_dir_copy_id: AtomicU64::new(0),
        }))
    }

    /// Persistently mapped `HOST_CACHED | HOST_COHERENT` buffer used for async GPU->CPU copyback.
    pub struct VkHostReadbackBuffer {
        dev: Arc<VulkanDevice>,
        pub buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        pub mapped: *mut u8,
        pub capacity: usize,
    }

    // SAFETY: `mapped` points to persistent HOST_COHERENT memory synchronized via Vulkan
    // timeline semaphores before CPU reads.
    unsafe impl Send for VkHostReadbackBuffer {}
    unsafe impl Sync for VkHostReadbackBuffer {}

    impl Drop for VkHostReadbackBuffer {
        fn drop(&mut self) {
            unsafe {
                self.dev.device.unmap_memory(self.memory);
                self.dev.device.destroy_buffer(self.buffer, None);
                self.dev.device.free_memory(self.memory, None);
            }
        }
    }

    fn alloc_host_cached_readback(
        dev: Arc<VulkanDevice>,
        capacity: usize,
    ) -> Option<Arc<VkHostReadbackBuffer>> {
        let buf_info = vk::BufferCreateInfo::default()
            .size(capacity as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { dev.device.create_buffer(&buf_info, None) }.ok()?;
        let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
        let mem_type = dev.find_host_visible_cached_coherent_memory_type(req.memory_type_bits)?;
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = match unsafe { dev.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(_) => {
                unsafe { dev.device.destroy_buffer(buffer, None) };
                return None;
            }
        };
        if unsafe { dev.device.bind_buffer_memory(buffer, memory, 0) }.is_err() {
            unsafe {
                dev.device.destroy_buffer(buffer, None);
                dev.device.free_memory(memory, None);
            }
            return None;
        }
        let mapped = match unsafe {
            dev.device
                .map_memory(memory, 0, capacity as u64, vk::MemoryMapFlags::empty())
        } {
            Ok(p) => p.cast::<u8>(),
            Err(_) => {
                unsafe {
                    dev.device.destroy_buffer(buffer, None);
                    dev.device.free_memory(memory, None);
                }
                return None;
            }
        };
        Some(Arc::new(VkHostReadbackBuffer {
            dev,
            buffer,
            memory,
            mapped,
            capacity,
        }))
    }

    /// Pool of `HOST_CACHED` readback chunks recycled by GPU timeline sequence.
    struct ReadbackStagingPool {
        active: Option<Arc<VkHostReadbackBuffer>>,
        cursor: usize,
        free: Vec<Arc<VkHostReadbackBuffer>>,
        in_flight: VecDeque<(u64, Arc<VkHostReadbackBuffer>)>,
    }

    impl ReadbackStagingPool {
        fn new() -> Self {
            Self {
                active: None,
                cursor: 0,
                free: Vec::new(),
                in_flight: VecDeque::new(),
            }
        }

        fn recycle(&mut self, done_seq: u64) {
            while let Some((seq, _)) = self.in_flight.front() {
                if *seq > done_seq {
                    break;
                }
                if let Some((_, buf)) = self.in_flight.pop_front() {
                    if Arc::strong_count(&buf) == 1 && self.free.len() < 16 {
                        self.free.push(buf);
                    }
                }
            }
        }

        fn reserve(
            &mut self,
            dev: &Arc<VulkanDevice>,
            bytes: usize,
            done_seq: u64,
        ) -> Option<(Arc<VkHostReadbackBuffer>, usize)> {
            const CHUNK: usize = 8 << 20;
            self.recycle(done_seq);
            let aligned_cur = self.cursor.next_multiple_of(64);
            if let Some(a) = self.active.as_ref()
                && aligned_cur.saturating_add(bytes) <= a.capacity
            {
                self.cursor = aligned_cur + bytes;
                return Some((Arc::clone(a), aligned_cur));
            }
            if let Some(old) = self.active.take() {
                self.cursor = 0;
                if Arc::strong_count(&old) == 1 && old.capacity >= CHUNK && self.free.len() < 16 {
                    self.free.push(old);
                }
            }
            if let Some(pos) = self.free.iter().rposition(|b| b.capacity >= bytes) {
                let buf = self.free.swap_remove(pos);
                let out = Arc::clone(&buf);
                self.active = Some(buf);
                self.cursor = bytes;
                return Some((out, 0));
            }
            let cap = bytes.next_multiple_of(65_536).max(CHUNK);
            let buf = alloc_host_cached_readback(Arc::clone(dev), cap)?;
            let out = Arc::clone(&buf);
            if cap <= (16 << 20) {
                self.active = Some(buf);
                self.cursor = bytes;
            }
            Some((out, 0))
        }

        fn track_submitted(&mut self, seq: u64, bufs: Vec<Arc<VkHostReadbackBuffer>>) {
            for b in bufs {
                self.in_flight.push_back((seq, b));
            }
        }
    }

    /// Callback hooks registered by `vulkan_bridge.rs` at bridge initialization so
    /// `vk_vram_residency` stays completely decoupled from `BridgeState` internals
    /// and never takes `BridgeState` locks in an unsafe order.
    pub struct BridgeCallbacks {
        pub stage_upload: fn(vk::Buffer, u64, &[u8]) -> bool,
        /// Batched staging callback for `HeapFeed`: packs all `(heap_rel_off, flat_start, len)`
        /// spans from `flat_data` into contiguous staging chunks and commits all `SlabHostCopy`
        /// entries under a single `slab_uploads` lock, returning `(staged_ops, staged_bytes)`.
        pub stage_upload_batch: fn(vk::Buffer, u64, &[(usize, usize, usize)], &[u8]) -> (u64, u64),
        pub stage_zero_fill: fn(vk::Buffer, u64, u64),
        pub external_vram_bytes: fn() -> usize,
        pub completed_seq: fn() -> u64,
        pub last_submit_seq: fn() -> u64,
        pub stamp_mem_dir: fn(usize, usize, &Arc<VkDeviceLocalBuffer>, usize),
        /// Called when a `BufObj` leaves `DEVICE_LOCAL` residency so any legacy
        /// `mapped_shadow` marks `[start, start + len)` dirty and refreshes `aux_memory_dir`.
        pub on_leave_bufobj: fn(usize, usize),
    }

    /// A recorded GPU->CPU copyback awaiting GPU timeline completion before landing in title RAM.
    pub struct InFlightCopyBack {
        pub state: Arc<CopyBackState>,
        pub rb_buf: Arc<VkHostReadbackBuffer>,
        pub rb_off: usize,
        pub obj_offset: usize,
        pub len: usize,
    }

    /// Information returned to `vulkan_bridge.rs` on a `DEVICE_LOCAL` residency hit.
    #[derive(Clone)]
    pub struct ResidentHit {
        pub class: ResidencyClass,
        pub buffer: vk::Buffer,
        pub offset: u64,
        pub bda: u64,
        /// Base BDA of the backing Vulkan buffer (`alloc.handle.bda`), for `VkCopyRef`.
        pub buf_bda: u64,
        /// Full byte capacity of the backing Vulkan buffer (`alloc.handle.capacity`), for `VkCopyRef`.
        pub buf_capacity: u64,
        pub entry_start: usize,
        pub entry_len: usize,
        pub open_locks: u32,
        pub copyback: Option<Arc<CopyBackState>>,
    }

    /// Reusable scratch buffers protected by `VramResidencyManager::heapfeed_flush_lock` so
    /// `HeapFeedQueue` double-buffering (`swap_raw`) and flat coalescing (`coalesce_raw_into`)
    /// preserve heap capacity across flushes with zero per-span `.to_vec()` allocations.
    #[derive(Default)]
    struct HeapFeedFlushScratch {
        writes: Vec<HeapFeedWrite>,
        data: Vec<u8>,
        spans: Vec<(usize, usize, usize)>,
        flat_data: Vec<u8>,
        cards_own_h45: Vec<(usize, usize)>,
    }

    pub struct VramResidencyManager {
        dev: Arc<VulkanDevice>,
        cfg: VramResidencyConfig,
        cb: BridgeCallbacks,
        suballoc: Mutex<VramSuballocator<Arc<VkDeviceLocalBuffer>>>,
        map: RwLock<ResidencyMap<Arc<VkDeviceLocalBuffer>>>,
        rb_pool: Mutex<ReadbackStagingPool>,
        pending_cb: Mutex<CopyBackScheduler>,
        /// By `WcHeap` entry (its start): the ranges of it that the card writes (views to
        /// write through them were made). What the title's memory holds there is not what
        /// the card wrote, so an upload of the whole entry at an unlock puts the card's own
        /// work back to what the title last wrote, or to zeros ([`Self::on_tex_unlocking`]).
        card_written: Mutex<BTreeMap<usize, Vec<(usize, usize)>>>,
        /// Dedicated fast-path reference to the active `HeapFeed` buffer once created:
        /// `(epoch, guest_start, guest_end, vram_chunk_offset, vram_chunk_buffer)`.
        heapfeed_buf: RwLock<Option<(u64, usize, usize, usize, Arc<VkDeviceLocalBuffer>)>>,
        /// Leaf mutex batching CPU->`HeapFeed` announcements before coalesced VRAM staging.
        heapfeed_queue: Mutex<HeapFeedQueue>,
        /// Serializes initial `HeapFeed` fill and queue flushes while owning reusable scratch.
        /// Lock order: ALWAYS `heapfeed_flush_lock` -> `heapfeed_queue` (never reversed).
        heapfeed_flush_lock: Mutex<HeapFeedFlushScratch>,
    }

    static MANAGER: OnceLock<VramResidencyManager> = OnceLock::new();

    /// Initializes the global `VramResidencyManager` once when the Vulkan bridge comes up.
    pub fn init(dev: Arc<VulkanDevice>, cfg: VramResidencyConfig, cb: BridgeCallbacks) {
        let suballoc = VramSuballocator::new(cfg.chunk_bytes, cfg.slab_cap_bytes, cfg.hard_budget_bytes);
        let mgr = VramResidencyManager {
            dev,
            cfg,
            cb,
            suballoc: Mutex::new(suballoc),
            map: RwLock::new(ResidencyMap::new()),
            rb_pool: Mutex::new(ReadbackStagingPool::new()),
            pending_cb: Mutex::new(CopyBackScheduler::new()),
            card_written: Mutex::new(BTreeMap::new()),
            heapfeed_buf: RwLock::new(None),
            heapfeed_queue: Mutex::new(HeapFeedQueue::new()),
            heapfeed_flush_lock: Mutex::new(HeapFeedFlushScratch::default()),
        };
        if MANAGER.set(mgr).is_ok() {
            tracing::info!(
                slab_cap_mb = cfg.slab_cap_bytes >> 20,
                budget_mb = cfg.hard_budget_bytes >> 20,
                chunk_mb = cfg.chunk_bytes >> 20,
                aliaspool = cfg.aliaspool_enabled,
                heapfeed = cfg.heapfeed_enabled,
                wcheap = cfg.wcheap_enabled,
                copyback = cfg.copyback_enabled,
                "[victory-vram] initialized 5-class DEVICE_LOCAL VRAM residency manager"
            );
        }
    }

    #[inline]
    pub fn manager() -> Option<&'static VramResidencyManager> {
        MANAGER.get()
    }

    /// Variant of [`copy_title_and_stage`] for buffers freshly cleared with `stage_zero_fill`:
    /// skips all-zero 64 KiB chunks so promoting large heaps (e.g. 174 MiB `HeapFeed`) never
    /// exhausts the 128 MiB `SlabUploadQueue` staging ring.
    fn copy_title_and_stage_nonzero(
        cb: &BridgeCallbacks,
        dst_buf: vk::Buffer,
        dst_off: u64,
        src_va: usize,
        len: usize,
    ) -> bool {
        if len == 0 {
            return true;
        }
        const CHUNK: usize = 64 << 10;
        let mut scratch = vec![0u8; len.min(CHUNK)];
        let mut done = 0usize;
        let mut ok = true;
        while done < len {
            let piece = (len - done).min(scratch.len());
            let slice = &mut scratch[..piece];
            if read_committed_no_fault(src_va + done, slice) && slice.iter().any(|&b| b != 0) {
                if !(cb.stage_upload)(dst_buf, dst_off + done as u64, slice) {
                    ok = false;
                    break;
                }
                METRICS.uploads.fetch_add(1, Ordering::Relaxed);
                METRICS.upload_bytes.fetch_add(piece as u64, Ordering::Relaxed);
            }
            done += piece;
        }
        ok
    }

    /// Reads live guest bytes safely (no locks held!) and submits them to `SlabUploadQueue`.
    fn copy_title_and_stage(
        cb: &BridgeCallbacks,
        dst_buf: vk::Buffer,
        dst_off: u64,
        src_va: usize,
        len: usize,
    ) -> bool {
        if len == 0 || src_va < 0x10000 {
            return false;
        }
        let mut done = 0usize;
        let mut ok = true;
        // Stack buffer for small writes (<= 4 KiB: 99% of material/record/drawpacket events)
        // to avoid heap churn on hot hook paths.
        if len <= 4096 {
            let mut stack_buf = [0u8; 4096];
            let slice = &mut stack_buf[..len];
            if read_title_safe(src_va, slice) {
                ok = (cb.stage_upload)(dst_buf, dst_off, slice);
                if ok {
                    METRICS.uploads.fetch_add(1, Ordering::Relaxed);
                    METRICS.upload_bytes.fetch_add(len as u64, Ordering::Relaxed);
                }
            }
            return ok;
        }
        let chunk_sz = len.min(4 << 20);
        let mut scratch = vec![0u8; chunk_sz];
        while done < len {
            let piece = (len - done).min(chunk_sz);
            let slice = &mut scratch[..piece];
            if read_title_safe(src_va + done, slice) {
                if !(cb.stage_upload)(dst_buf, dst_off + done as u64, slice) {
                    ok = false;
                    break;
                }
                METRICS.uploads.fetch_add(1, Ordering::Relaxed);
                METRICS.upload_bytes.fetch_add(piece as u64, Ordering::Relaxed);
            }
            done += piece;
        }
        ok
    }

    /// Reads committed guest memory via `VirtualQuery` BEFORE touching any address, skipping
    /// uncommitted / `PAGE_NOACCESS` / `PAGE_GUARD` holes without faulting and bypassing
    /// `safecopy::copy_title` (`xmem::soft_read` / `xmem::PHYSICAL`).
    fn read_committed_no_fault(src_va: usize, dst: &mut [u8]) -> bool {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
        };
        let safecopy_on = crate::safecopy::on();
        let mut off = 0usize;
        let mut any = false;
        while off < dst.len() {
            let cur = src_va + off;
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let q = unsafe {
                VirtualQuery(
                    cur as *const std::ffi::c_void,
                    &mut info,
                    std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
            if q == 0 {
                dst[off..].fill(0);
                break;
            }
            let reg_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
            let step = reg_end.saturating_sub(cur).min(dst.len() - off).max(1);
            let readable = info.State == MEM_COMMIT
                && (info.Protect & (PAGE_NOACCESS | PAGE_GUARD)) == 0;
            if readable {
                if safecopy_on {
                    if unsafe {
                        crate::safecopy::copy(
                            dst.as_mut_ptr().add(off),
                            cur as *const u8,
                            step,
                        )
                    } {
                        any = true;
                    } else {
                        dst[off..off + step].fill(0);
                    }
                } else {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            cur as *const u8,
                            dst.as_mut_ptr().add(off),
                            step,
                        );
                    }
                    any = true;
                }
            } else {
                dst[off..off + step].fill(0);
            }
            off += step;
        }
        any
    }

    /// Fast direct reader for committed graphics-heap bytes (`HeapFeed` announcements):
    /// uses `safecopy::copy` directly (bypassing `safecopy::copy_title` / `xmem::soft_read`
    /// so `xmem::PHYSICAL` is never acquired), falling back to `read_committed_no_fault`.
    fn read_committed_safe(src_va: usize, dst: &mut [u8]) -> bool {
        if crate::safecopy::on() {
            if unsafe { crate::safecopy::copy(dst.as_mut_ptr(), src_va as *const u8, dst.len()) } {
                return true;
            }
        }
        read_committed_no_fault(src_va, dst)
    }

    /// Strict exact-committed reader for `HeapFeed` small-gap bridging: bypasses
    /// `safecopy::copy_title` / `xmem::PHYSICAL` (zero deadlock risk) and returns `true`
    /// ONLY if EVERY byte of `[src_va, src_va + dst.len())` is committed and readable.
    /// On any uncommitted / guarded hole, returns `false` so the coalescer splits spans
    /// cleanly without zero-filling or synthesizing unbacked bytes.
    fn read_committed_gap_exact(src_va: usize, dst: &mut [u8]) -> bool {
        if dst.is_empty() {
            return true;
        }
        if crate::safecopy::on() {
            return unsafe {
                crate::safecopy::copy(dst.as_mut_ptr(), src_va as *const u8, dst.len())
            };
        }
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
        };
        let mut off = 0usize;
        while off < dst.len() {
            let cur = src_va.saturating_add(off);
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let q = unsafe {
                VirtualQuery(
                    cur as *const std::ffi::c_void,
                    &mut info,
                    std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            };
            if q == 0 {
                return false;
            }
            let readable =
                info.State == MEM_COMMIT && (info.Protect & (PAGE_NOACCESS | PAGE_GUARD)) == 0;
            if !readable {
                return false;
            }
            let reg_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
            let step = reg_end.saturating_sub(cur).min(dst.len() - off);
            if step == 0 {
                return false;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    cur as *const u8,
                    dst.as_mut_ptr().add(off),
                    step,
                );
            }
            off += step;
        }
        true
    }

    /// Safely copies `[src_va, src_va + dst.len())` into `dst`, zeroing unreadable pages.
    fn read_title_safe(src_va: usize, dst: &mut [u8]) -> bool {
        if crate::safecopy::on() {
            if unsafe { crate::safecopy::copy_title(dst.as_mut_ptr(), src_va as *const u8, dst.len()) } {
                return true;
            }
        }
        read_committed_no_fault(src_va, dst)
    }

    impl VramResidencyManager {
        #[inline]
        pub fn config(&self) -> VramResidencyConfig {
            self.cfg
        }

        /// Total `DEVICE_LOCAL` VRAM currently allocated by this manager (chunks + dedicated).
        pub fn allocated_vram_bytes(&self) -> usize {
            self.suballoc
                .lock()
                .map_or(0, |s| s.total_vram_bytes())
        }

        /// Allocates `size` bytes from the `DEVICE_LOCAL` suballocator under the hard budget guard.
        fn alloc_vram(
            &self,
            size: usize,
            align: usize,
        ) -> Option<Suballoc<Arc<VkDeviceLocalBuffer>>> {
            let done_seq = (self.cb.completed_seq)();
            let ext_bytes = (self.cb.external_vram_bytes)();
            let dev = Arc::clone(&self.dev);
            let mut sub = self.suballoc.lock().ok()?;
            sub.allocate(size, align, done_seq, ext_bytes, |bytes| {
                let buf = alloc_device_local_buffer(dev, bytes)?;
                let bda = buf.bda;
                Some((buf, bda))
            })
        }

        /// Fast lookup of `[va, va + len)` in the 5-class residency table.
        pub fn lookup(&self, va: usize, len: usize) -> Option<ResidentHit> {
            if !any_resident() {
                return None;
            }
            let map = self.map.read().ok()?;
            let e = map.lookup(va, len)?;
            let delta = va - e.start;
            Some(ResidentHit {
                class: e.class,
                buffer: e.alloc.handle.buffer,
                offset: (e.alloc.offset + delta) as u64,
                bda: e.alloc.bda + delta as u64,
                buf_bda: e.alloc.handle.bda,
                buf_capacity: e.alloc.handle.capacity as u64,
                entry_start: e.start,
                entry_len: e.len(),
                open_locks: e.open_locks,
                copyback: e.copyback.clone(),
            })
        }

        /// Returns true if any active `DEVICE_LOCAL` resident entry intersects `[lo, hi)`.
        #[inline]
        pub fn overlaps_any(&self, lo: usize, hi: usize) -> bool {
            if hi <= lo || !any_resident() {
                return false;
            }
            self.map.read().map_or(true, |m| m.overlaps(lo, hi))
        }

        /// Returns sorted, non-overlapping resident `[start, end)` intervals intersecting
        /// `[lo, hi)`, clipped to `[lo, hi)`. Used by `wsync` to skip pages owned by
        /// `AliasPool` / `HeapFeed` / `WcHeap` / `BufObj` / `CopyBack`.
        pub fn snapshot_resident_ranges(&self, lo: usize, hi: usize) -> Vec<(usize, usize)> {
            if lo >= hi || !any_resident() {
                return Vec::new();
            }
            self.map
                .read()
                .map_or_else(|_| Vec::new(), |m| m.ranges_overlapping(lo, hi))
        }

        /// Returns true if `[lo, hi)` is completely covered by active `DEVICE_LOCAL`
        /// resident entries (all 5 classes) so legacy `wsync` can skip the entire range.
        pub fn is_fully_resident(&self, lo: usize, hi: usize) -> bool {
            if lo >= hi || !any_resident() {
                return false;
            }
            // Lock-free fast path for the 174 MiB `HeapFeed` buffer.
            let hf_end = HEAPFEED_END.load(Ordering::Acquire);
            if hf_end != 0 {
                let hf_start = HEAPFEED_START.load(Ordering::Acquire);
                if hf_start != 0
                    && hf_start <= lo
                    && hi <= hf_end
                    && HEAPFEED_END.load(Ordering::Acquire) == hf_end
                {
                    return true;
                }
            }
            self.map
                .read()
                .map_or(false, |m| m.is_fully_covered(lo, hi))
        }

        /// Returns `true` iff `[va, va + len)` lies completely within one single
        /// contiguous `DEVICE_LOCAL` `ResidencyEntry` (guaranteeing one `vk::Buffer`).
        #[inline]
        pub fn is_single_entry_resident(&self, va: usize, len: usize) -> bool {
            if len == 0 || !any_resident() {
                return false;
            }
            if heapfeed_contains(va, len) {
                return true;
            }
            self.map
                .read()
                .map_or(false, |m| m.lookup(va, len).is_some())
        }

        /// Returns `true` iff `[va, va + len)` lies completely within one single
        /// strictly GPU-owned `ResidencyEntry` (`HeapFeed` or `AliasPool`).
        #[inline]
        pub fn is_single_gpu_owned_resident(&self, va: usize, len: usize) -> bool {
            if len == 0 || !any_resident() {
                return false;
            }
            if heapfeed_contains(va, len) {
                return true;
            }
            self.map.read().map_or(false, |m| {
                m.lookup(va, len).is_some_and(|e| {
                    matches!(e.class, ResidencyClass::HeapFeed | ResidencyClass::AliasPool)
                })
            })
        }

        /// Ensures `[va, va + len)` is promoted into `DEVICE_LOCAL` VRAM if it belongs to
        /// Class 1 (`AliasPool`) or Class 2 (`HeapFeed`), returning the hit if resident.
        pub fn lookup_or_promote(&self, va: usize, len: usize, is_uav: bool) -> Option<ResidentHit> {
            if let Some(hit) = self.lookup(va, len) {
                // Class 3b escape hatch: UAV bind on a read-only BufObj -> leave class cleanly!
                if is_uav && hit.class == ResidencyClass::BufObj {
                    self.leave_bufobj(hit.entry_start, BufObjLeave::ShaderWrites);
                    return None;
                }
                // Class 3b open-lock use: upload current title bytes ahead of this submit.
                if hit.class == ResidencyClass::BufObj && hit.open_locks > 0 {
                    copy_title_and_stage(
                        &self.cb,
                        hit.buffer,
                        hit.offset.saturating_sub((va - hit.entry_start) as u64),
                        hit.entry_start,
                        hit.entry_len,
                    );
                }
                if hit.class == ResidencyClass::HeapFeed && !is_uav {
                    heapfeed_note_fed_read();
                }
                return Some(hit);
            }

            // Class 2: HeapFeed (174 MiB graphics heap) — prefer the canonical 174 MiB title
            // graphics-heap buffer (`port::place_for` / `CreatePlacedResourceX` / `widest_extent`),
            // matching `larp-upstream/crates/larp-gpu/src/shadow.rs::heap_buffer`, so sibling
            // non-heap buffers in the surrounding 185 MiB reservation are never misclassified.
            if self.cfg.heapfeed_enabled && heapfeed_is_hooked() && HEAPFEED_END.load(Ordering::Acquire) == 0 {
                let target_span = graphics_heap_buffer_span(va, len).or_else(|| {
                    let (gh_start, gh_end) = graphics_heap_span(va, len)?;
                    if let Some((b_start, b_len)) = crate::shadow::widest_extent(va as u64) {
                        let b_s = b_start as usize;
                        let b_e = b_s.saturating_add(b_len as usize);
                        if b_len >= (64 << 20) && b_s >= gh_start && b_e <= gh_end && va >= b_s && va.saturating_add(len) <= b_e {
                            return Some((b_s, b_e));
                        }
                        // Smaller buffer outside the 174 MiB heap buffer: do not promote as HeapFeed.
                        if b_len < (64 << 20) {
                            return None;
                        }
                    }
                    (gh_end.saturating_sub(gh_start) >= (64 << 20)).then_some((gh_start, gh_end))
                });
                if let Some((hf_start, hf_end)) = target_span
                    && self.ensure_heapfeed_allocated(hf_start, hf_end)
                {
                    let hit = self.lookup(va, len);
                    if let Some(ref h) = hit
                        && h.class == ResidencyClass::HeapFeed
                        && !is_uav
                    {
                        heapfeed_note_fed_read();
                    }
                    return hit;
                }
            }

            // Class 1: AliasPool — promote buffer extent (64 KiB aligned) with 0 CPU refresh / 0 copyback.
            if self.cfg.aliaspool_enabled && in_alias_pool(va, len) {
                let (e_start, e_len) = crate::shadow::extent(va as u64)
                    .map(|(s, l)| (s as usize, l as usize))
                    .filter(|&(s, l)| s <= va && s.saturating_add(l) >= va.saturating_add(len))
                    .unwrap_or_else(|| {
                        let lo = va & !65_535;
                        let hi = va.saturating_add(len).next_multiple_of(65_536);
                        (lo, hi.saturating_sub(lo))
                    });
                if self.promote_range(
                    e_start,
                    e_len,
                    ResidencyClass::AliasPool,
                    false,
                    false,
                    true, // zero-fill initial VRAM
                ) {
                    return self.lookup(va, len);
                }
            }

            None
        }

        /// Promotes the entire 174 MiB graphics heap into one dedicated `DEVICE_LOCAL` buffer,
        /// uploading its initial contents once (excluding `cards_own` frame heaps 4 & 5, which
        /// are zero-filled).
        ///
        /// Publication ordering (race-free):
        /// 1. Hold `heapfeed_flush_lock` and allocate the dedicated VRAM buffer.
        /// 2. Publish `heapfeed_buf` and `HEAPFEED_CAPTURE_{START,END}` BEFORE the initial scan
        ///    so concurrent title announcements queue into `heapfeed_queue` instead of being lost.
        /// 3. Stage `stage_zero_fill` + `copy_title_and_stage_nonzero` (excluding `heap4_and_5`).
        /// 4. Drain any writes queued during the initial scan strictly AFTER the initial upload.
        /// 5. Insert into `self.map`, stamp `aux_memory_dir`, and publish `HEAPFEED_{START,END}`
        ///    and `HEAPFEED_VRAM_BYTES` so GPU lookups and `wsync` exclusion activate only after
        ///    the buffer is fully initialized and stamped.
        pub fn ensure_heapfeed_allocated(&self, start: usize, end: usize) -> bool {
            if HEAPFEED_END.load(Ordering::Acquire) != 0 {
                return true;
            }
            let len = end.saturating_sub(start);
            if len == 0 || len > (512 << 20) {
                return false;
            }
            let mut flush_guard = self.heapfeed_flush_lock.lock().unwrap_or_else(|e| e.into_inner());
            if HEAPFEED_END.load(Ordering::Acquire) != 0 {
                return true;
            }
            // Check if another entry already overlaps `[start, end)`.
            {
                let map = self.map.read().unwrap_or_else(|e| e.into_inner());
                if map.overlaps(start, end) {
                    return map.lookup(start, len).is_some_and(|e| e.class == ResidencyClass::HeapFeed);
                }
            }
            let Some(alloc) = self.alloc_vram(len, 65_536) else {
                tracing::warn!(
                    start = format_args!("{start:#x}"),
                    mb = len >> 20,
                    "[victory-vram] HeapFeed allocation refused by VRAM budget; falling back to host slab"
                );
                return false;
            };
            let buf_arc = Arc::clone(&alloc.handle);
            let buf_vk = buf_arc.buffer;
            let buf_off = alloc.offset;
            let alloc_vram_bytes = alloc.size;

            // Start capturing concurrent title announcements BEFORE scanning title RAM so
            // updates written during the initial 174 MiB scan queue cleanly and drain AFTER it.
            let my_epoch = HEAPFEED_EPOCH.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
            {
                let mut hf = self.heapfeed_buf.write().unwrap_or_else(|e| e.into_inner());
                *hf = Some((my_epoch, start, end, buf_off, Arc::clone(&buf_arc)));
            }
            if let Ok(mut q) = self.heapfeed_queue.lock() {
                q.clear();
            }
            HEAPFEED_PENDING.store(false, Ordering::Release);
            HEAPFEED_CAPTURE_START.store(start, Ordering::Release);
            HEAPFEED_CAPTURE_END.store(end, Ordering::Release);

            // Zero-fill entire buffer first, then upload initial non-zero, non-card-owned pages.
            (self.cb.stage_zero_fill)(buf_vk, buf_off as u64, len as u64);
            let excluded = HEAPFEED_CARDS_OWN
                .read()
                .map(|g| g.heap4_and_5.clone())
                .unwrap_or_default();
            for (a, b) in subtract_intervals(start, end, &excluded) {
                copy_title_and_stage_nonzero(
                    &self.cb,
                    buf_vk,
                    (buf_off + (a - start)) as u64,
                    a,
                    b - a,
                );
            }
            // Drain any announcements queued concurrently during the initial scan so they
            // land in `SlabUploadQueue` strictly AFTER the initial scan.
            let _ = self.flush_heapfeed_uploads_locked(&mut flush_guard);

            // Stamp `aux_memory_dir` BEFORE inserting into `ResidencyMap` (protected by
            // `HEAPFEED_CAPTURE_*` already published above), then publish `ResidencyMap` and
            // `HEAPFEED_{VRAM_BYTES,START,END}` atomically under `self.map.write()` so
            // `release_overlapping` (which also takes `self.map.write()`) is strictly ordered
            // either before (caught by `HEAPFEED_EPOCH`) or after publication.
            let still_live = HEAPFEED_EPOCH.load(Ordering::Acquire) == my_epoch;
            if still_live {
                (self.cb.stamp_mem_dir)(start, len, &buf_arc, buf_off);
            }
            let inserted = if still_live && HEAPFEED_EPOCH.load(Ordering::Acquire) == my_epoch {
                let mut map = self.map.write().unwrap_or_else(|e| e.into_inner());
                let ok = HEAPFEED_EPOCH.load(Ordering::Acquire) == my_epoch
                    && map.insert(ResidencyEntry {
                        start,
                        end,
                        class: ResidencyClass::HeapFeed,
                        alloc: alloc.clone(),
                        generation: 1,
                        open_locks: 0,
                        borrowed: false,
                        copyback: None,
                    });
                if ok {
                    HEAPFEED_VRAM_BYTES.store(alloc_vram_bytes, Ordering::Release);
                    HEAPFEED_START.store(start, Ordering::Release);
                    HEAPFEED_END.store(end, Ordering::Release);
                    RESIDENT_COUNT.store(map.len(), Ordering::Release);
                    RESIDENCY_GEN.fetch_add(1, Ordering::AcqRel);
                }
                ok
            } else {
                false
            };
            if !inserted {
                HEAPFEED_CAPTURE_END.store(0, Ordering::Release);
                HEAPFEED_CAPTURE_START.store(0, Ordering::Release);
                HEAPFEED_PENDING.store(false, Ordering::Release);
                if let Ok(mut q) = self.heapfeed_queue.lock() {
                    q.clear();
                }
                if let Ok(mut hf) = self.heapfeed_buf.write() {
                    *hf = None;
                }
                let retire_seq = (self.cb.last_submit_seq)();
                if let Ok(mut sub) = self.suballoc.lock() {
                    sub.retire(alloc, retire_seq);
                }
                return false;
            }
            tracing::info!(
                start = format_args!("{start:#x}"),
                mb = len >> 20,
                vram_mb = alloc_vram_bytes >> 20,
                bda = format_args!("{:#x}", alloc.bda),
                "[victory-vram] promoted graphics heap to DEVICE_LOCAL VRAM (Class 2 HeapFeed)"
            );
            true
        }

        /// Promotes `[start, start + len)` into `DEVICE_LOCAL` VRAM for the given class.
        pub fn promote_range(
            &self,
            start: usize,
            len: usize,
            class: ResidencyClass,
            upload_initial: bool,
            borrowed: bool,
            zero_fill: bool,
        ) -> bool {
            let Some(end) = start.checked_add(len) else {
                return false;
            };
            if len == 0 || start < 0x10000 {
                return false;
            }
            {
                let map = self.map.read().unwrap_or_else(|e| e.into_inner());
                if map.overlaps(start, end) {
                    return false;
                }
            }
            let align = if len >= 65_536 { 65_536 } else { 256 };
            let Some(alloc) = self.alloc_vram(len, align) else {
                return false;
            };
            let buf_arc = Arc::clone(&alloc.handle);
            let buf_vk = buf_arc.buffer;
            let buf_off = alloc.offset;
            let cb_state = (class == ResidencyClass::CopyBack)
                .then(|| Arc::new(CopyBackState::new(start, len)));

            let inserted = {
                let mut map = self.map.write().unwrap_or_else(|e| e.into_inner());
                let ok = map.insert(ResidencyEntry {
                    start,
                    end,
                    class,
                    alloc: alloc.clone(),
                    generation: 1,
                    open_locks: 0,
                    borrowed,
                    copyback: cb_state.clone(),
                });
                if ok {
                    if class == ResidencyClass::CopyBack {
                        note_copyback_added(start, len);
                    }
                    RESIDENT_COUNT.store(map.len(), Ordering::Release);
                    RESIDENCY_GEN.fetch_add(1, Ordering::AcqRel);
                }
                ok
            };
            if !inserted {
                let retire_seq = (self.cb.last_submit_seq)();
                if let Ok(mut sub) = self.suballoc.lock() {
                    sub.retire(alloc, retire_seq);
                }
                return false;
            }
            if zero_fill {
                (self.cb.stage_zero_fill)(buf_vk, buf_off as u64, alloc.size as u64);
            }
            if upload_initial {
                copy_title_and_stage(&self.cb, buf_vk, buf_off as u64, start, len);
                if let Some(ref cb) = cb_state
                    && len <= (16 << 20)
                {
                    let mut tmp = vec![0u8; len];
                    if read_title_safe(start, &mut tmp) {
                        cb.note_uploaded_bytes(&tmp);
                    }
                }
            }
            (self.cb.stamp_mem_dir)(start, len, &buf_arc, buf_off);
            true
        }

        /// Handles a `HeapFeed` announcement from a title hook or `layer_wrote` (`Step::Copy` /
        /// `MemoryWrite` / `ReadBack`), snapshotting title RAM atomically under `heapfeed_queue`
        /// so cross-thread writes preserve strict last-writer-wins order and coalesce into
        /// disjoint spans at GPU flush time.
        pub fn on_heapfeed_written(&self, address: usize, len: usize, event: HeapFeedEvent) {
            if len == 0 || !self.cfg.heapfeed_enabled {
                return;
            }
            let h_end = HEAPFEED_CAPTURE_END.load(Ordering::Acquire);
            if h_end == 0 {
                return;
            }
            let h_start = HEAPFEED_CAPTURE_START.load(Ordering::Acquire);
            if h_start == 0 || h_start >= h_end || HEAPFEED_CAPTURE_END.load(Ordering::Acquire) != h_end {
                return;
            }
            let end = address.saturating_add(len);
            if address >= h_end || end <= h_start {
                return;
            }
            let from = address.max(h_start);
            let to = end.min(h_end);
            if from >= to {
                return;
            }
            // Frame heap 4 is strictly GPU-only for ALL events; frame heap 5 is strictly
            // GPU-only for all events EXCEPT explicit `InstanceLists` from `view_finish`.
            // Fast path: lock-free seqlock bounding box skips `HEAPFEED_CARDS_OWN.read()`
            // and heap allocation completely on 99%+ of calls!
            let pieces = if cards_own_definitely_disjoint(from, to, event) {
                FilteredPieces::Single([(from, to)])
            } else {
                let own = HEAPFEED_CARDS_OWN.read().unwrap_or_else(|e| e.into_inner());
                heapfeed_filter_pieces_fast(from, to, event, &own.heap4, &own.heap4_and_5)
            };
            if pieces.is_empty() {
                return;
            }
            let mut queued_pieces = 0u64;
            let buffered_bytes = {
                let mut q = self.heapfeed_queue.lock().unwrap_or_else(|e| e.into_inner());
                for &(a, b) in pieces.as_slice() {
                    let piece_len = b - a;
                    let rel_off = a - h_start;
                    // Use direct committed-page reader (bypasses `copy_title` / `xmem::soft_read`)
                    // so `heapfeed_queue` never acquires `xmem::PHYSICAL`.
                    if q.push_with_reader(rel_off, piece_len, |dst| read_committed_safe(a, dst)) {
                        queued_pieces += 1;
                    }
                }
                if queued_pieces > 0 {
                    HEAPFEED_PENDING.store(true, Ordering::Release);
                }
                q.buffered_bytes()
            };
            if queued_pieces > 0 {
                METRICS.heapfeed_events[event as usize].fetch_add(queued_pieces, Ordering::Relaxed);
                if event == HeapFeedEvent::Layer {
                    METRICS.hf_layer_writes.fetch_add(queued_pieces, Ordering::Relaxed);
                }
                // Keep queue memory bounded during long loading bursts between GPU submits.
                // Skip auto-flush while initial fill is still running (`HEAPFEED_END == 0`).
                if buffered_bytes >= HEAPFEED_AUTO_FLUSH_BYTES
                    && HEAPFEED_END.load(Ordering::Acquire) != 0
                {
                    let _ = self.flush_heapfeed_uploads();
                }
            }
        }

        /// Fallback path for `VkCmd::CopyBuffer` when `dst_va` lies inside `HeapFeed` VRAM
        /// and `src_va` is unimported CPU RAM that did not translate to a Vulkan buffer:
        /// reads live guest bytes from `src_va` **before** acquiring `heapfeed_queue` (so a
        /// `src_va` in `xmem::LAZY` can safely acquire `xmem::PHYSICAL` without lock inversion)
        /// and stages them into `HeapFeed` at `dst_va` (respecting `cards_own` heap 4 & 5).
        pub fn on_heapfeed_copy_from_guest(&self, dst_va: usize, src_va: usize, len: usize) -> bool {
            if len == 0 || src_va < 0x10000 || !self.cfg.heapfeed_enabled {
                return false;
            }
            let Some((h_start, h_end)) = heapfeed_span() else {
                return false;
            };
            let dst_end = dst_va.saturating_add(len);
            if dst_va >= h_end || dst_end <= h_start {
                return false;
            }
            let from = dst_va.max(h_start);
            let to = dst_end.min(h_end);
            if from >= to {
                return false;
            }
            let pieces = if cards_own_definitely_disjoint(from, to, HeapFeedEvent::Layer) {
                FilteredPieces::Single([(from, to)])
            } else {
                let own = HEAPFEED_CARDS_OWN.read().unwrap_or_else(|e| e.into_inner());
                heapfeed_filter_pieces_fast(from, to, HeapFeedEvent::Layer, &own.heap4, &own.heap4_and_5)
            };
            if pieces.is_empty() {
                return false;
            }
            // Snapshot arbitrary guest `piece_src` bytes BEFORE locking `heapfeed_queue` so
            // `read_title_safe` -> `xmem::soft_read` / `LAZY` fault can never invert locks
            // with `xmem::PHYSICAL`.
            let piece_slice = pieces.as_slice();
            let mut snapshots: Vec<(usize, Vec<u8>)> = Vec::with_capacity(piece_slice.len());
            for &(a, b) in piece_slice {
                let piece_len = b - a;
                let rel_off = a - h_start;
                let piece_src = src_va.saturating_add(a - dst_va);
                let mut buf = vec![0u8; piece_len];
                if read_title_safe(piece_src, &mut buf) {
                    snapshots.push((rel_off, buf));
                }
            }
            if snapshots.is_empty() {
                return false;
            }
            let queued_pieces = snapshots.len() as u64;
            {
                let mut q = self.heapfeed_queue.lock().unwrap_or_else(|e| e.into_inner());
                for (rel_off, buf) in snapshots {
                    q.push(rel_off, &buf);
                }
                HEAPFEED_PENDING.store(true, Ordering::Release);
            }
            METRICS.heapfeed_events[HeapFeedEvent::Layer as usize]
                .fetch_add(queued_pieces, Ordering::Relaxed);
            METRICS.hf_layer_writes.fetch_add(queued_pieces, Ordering::Relaxed);
            true
        }

        /// Direct-stage variant of [`Self::on_heapfeed_copy_from_guest`] for Stage-B
        /// `victory-vk-rec` mid-batch `VkCmd::CopyBuffer` fallbacks: snapshots live guest bytes
        /// from `src_va` (respecting `cards_own` heap 4 & 5) and calls `(self.cb.stage_upload_batch)`
        /// directly (which routes into `victory-vk-rec`'s thread-local `INLINE_SLAB_UPLOADS`),
        /// NEVER touching `heapfeed_queue`, `HEAPFEED_PENDING`, or `heapfeed_flush_lock`
        /// (preventing AB-BA lock inversion with Stage A and Batch `K+1` -> Batch `K` bleed).
        pub fn stage_heapfeed_copy_from_guest_direct(
            &self,
            dst_va: usize,
            src_va: usize,
            len: usize,
        ) -> bool {
            if len == 0 || src_va < 0x10000 || !self.cfg.heapfeed_enabled {
                return false;
            }
            let Some((h_start, h_end)) = heapfeed_span() else {
                return false;
            };
            let dst_end = dst_va.saturating_add(len);
            if dst_va >= h_end || dst_end <= h_start {
                return false;
            }
            let from = dst_va.max(h_start);
            let to = dst_end.min(h_end);
            if from >= to {
                return false;
            }
            let pieces = if cards_own_definitely_disjoint(from, to, HeapFeedEvent::Layer) {
                FilteredPieces::Single([(from, to)])
            } else {
                let own = HEAPFEED_CARDS_OWN.read().unwrap_or_else(|e| e.into_inner());
                heapfeed_filter_pieces_fast(
                    from,
                    to,
                    HeapFeedEvent::Layer,
                    &own.heap4,
                    &own.heap4_and_5,
                )
            };
            if pieces.is_empty() {
                return false;
            }
            // Snapshot arbitrary guest `piece_src` bytes BEFORE touching any HeapFeed lock so
            // `read_title_safe` -> `xmem::soft_read` / `LAZY` fault can never invert locks.
            let piece_slice = pieces.as_slice();
            let total_cap: usize = piece_slice.iter().map(|&(a, b)| b - a).sum();
            let mut spans: Vec<(usize, usize, usize)> = Vec::with_capacity(piece_slice.len());
            let mut flat_data: Vec<u8> = Vec::with_capacity(total_cap);
            for &(a, b) in piece_slice {
                let piece_len = b - a;
                let rel_off = a - h_start;
                let piece_src = src_va.saturating_add(a - dst_va);
                let flat_start = flat_data.len();
                flat_data.resize(flat_start + piece_len, 0);
                if read_title_safe(piece_src, &mut flat_data[flat_start..flat_start + piece_len]) {
                    spans.push((rel_off, flat_start, piece_len));
                } else {
                    flat_data.truncate(flat_start);
                }
            }
            if spans.is_empty() {
                return false;
            }
            let (epoch, buf_off, buf_arc) = {
                let hf = self.heapfeed_buf.read().unwrap_or_else(|e| e.into_inner());
                let Some((ep, hf_start, hf_end, off, ref b)) = *hf else {
                    return false;
                };
                if hf_start != h_start || hf_end != h_end {
                    return false;
                }
                (ep, off, Arc::clone(b))
            };
            if HEAPFEED_EPOCH.load(Ordering::Acquire) != epoch {
                return false;
            }
            let staged_pieces = spans.len() as u64;
            let (staged_ops, staged_bytes) = (self.cb.stage_upload_batch)(
                buf_arc.buffer,
                buf_off as u64,
                &spans,
                &flat_data,
            );
            METRICS.heapfeed_events[HeapFeedEvent::Layer as usize]
                .fetch_add(staged_pieces, Ordering::Relaxed);
            METRICS
                .hf_layer_writes
                .fetch_add(staged_pieces, Ordering::Relaxed);
            if staged_ops > 0 {
                METRICS.uploads.fetch_add(staged_ops, Ordering::Relaxed);
                METRICS
                    .upload_bytes
                    .fetch_add(staged_bytes, Ordering::Relaxed);
                true
            } else {
                false
            }
        }

        /// Drains all queued `HeapFeed` announcements, coalesces overlapping/touching and
        /// safe non-`cards_own` small-gap spans in strict chronological last-writer-wins
        /// order into strictly disjoint regions using reusable scratch buffers, and batch-
        /// stages them into `SlabUploadQueue` ahead of GPU execution (`fed_reads`).
        pub fn flush_heapfeed_uploads(&self) -> bool {
            if !heapfeed_has_pending() {
                return false;
            }
            let mut scratch = self.heapfeed_flush_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.flush_heapfeed_uploads_locked(&mut scratch)
        }

        fn flush_heapfeed_uploads_locked(&self, scratch: &mut HeapFeedFlushScratch) -> bool {
            struct FlushGuard;
            impl Drop for FlushGuard {
                fn drop(&mut self) {
                    HEAPFEED_FLUSHING.fetch_sub(1, Ordering::SeqCst);
                }
            }
            HEAPFEED_FLUSHING.fetch_add(1, Ordering::SeqCst);
            let _in_flight = FlushGuard;

            {
                let mut q = self.heapfeed_queue.lock().unwrap_or_else(|e| e.into_inner());
                HEAPFEED_PENDING.store(false, Ordering::SeqCst);
                if q.is_empty() {
                    return false;
                }
                q.swap_raw(&mut scratch.writes, &mut scratch.data);
            }
            let (epoch, h_start, h_end, buf_off, buf_arc) = {
                let hf = self.heapfeed_buf.read().unwrap_or_else(|e| e.into_inner());
                let Some((ep, start, end, off, ref b)) = *hf else {
                    scratch.writes.clear();
                    scratch.data.clear();
                    return false;
                };
                (ep, start, end, off, Arc::clone(b))
            };
            if HEAPFEED_EPOCH.load(Ordering::Acquire) != epoch {
                scratch.writes.clear();
                scratch.data.clear();
                return false;
            }
            // Snapshot `cards_own.heap4_and_5` ONCE into reusable scratch before coalescing:
            // small-gap bridging MUST NEVER bridge across ANY frame heap 4 or 5 GPU-only range!
            scratch.cards_own_h45.clear();
            {
                let own = HEAPFEED_CARDS_OWN.read().unwrap_or_else(|e| e.into_inner());
                scratch.cards_own_h45.extend_from_slice(&own.heap4_and_5);
            }
            let h_len = h_end.saturating_sub(h_start);
            let max_gap = heapfeed_coalesce_gap();
            HeapFeedQueue::coalesce_raw_into(
                &mut scratch.writes,
                &scratch.data,
                h_start,
                &scratch.cards_own_h45,
                max_gap,
                HEAPFEED_MAX_SPAN_BYTES,
                HEAPFEED_MAX_BRIDGED_GAP_BYTES,
                &mut scratch.spans,
                &mut scratch.flat_data,
                |rel_off, dst| {
                    rel_off
                        .checked_add(dst.len())
                        .is_some_and(|e| e <= h_len)
                        && h_start
                            .checked_add(rel_off)
                            .is_some_and(|va| read_committed_gap_exact(va, dst))
                },
            );
            scratch.writes.clear();
            scratch.data.clear();
            if scratch.spans.is_empty() || HEAPFEED_EPOCH.load(Ordering::Acquire) != epoch {
                scratch.spans.clear();
                scratch.flat_data.clear();
                return false;
            }
            let buf_vk = buf_arc.buffer;
            let span_count = scratch.spans.len() as u64;
            let (staged_ops, staged_bytes) = (self.cb.stage_upload_batch)(
                buf_vk,
                buf_off as u64,
                &scratch.spans,
                &scratch.flat_data,
            );
            scratch.spans.clear();
            scratch.flat_data.clear();
            if staged_ops > 0 {
                METRICS.uploads.fetch_add(staged_ops, Ordering::Relaxed);
                METRICS.upload_bytes.fetch_add(staged_bytes, Ordering::Relaxed);
                METRICS.hf_flushes.fetch_add(1, Ordering::Relaxed);
                METRICS
                    .hf_coalesced_spans
                    .fetch_add(span_count, Ordering::Relaxed);
                true
            } else {
                false
            }
        }

        /// Removes a `BufObj` from `DEVICE_LOCAL` residency (falling back to mirrored host slab).
        pub fn leave_bufobj(&self, start: usize, _why: BufObjLeave) {
            let removed = {
                let mut map = self.map.write().unwrap_or_else(|e| e.into_inner());
                if map
                    .lookup(start, 1)
                    .is_some_and(|e| e.class == ResidencyClass::BufObj && e.start == start)
                {
                    let e = map.remove_exact(start);
                    if e.is_some() {
                        RESIDENT_COUNT.store(map.len(), Ordering::Release);
                        RESIDENCY_GEN.fetch_add(1, Ordering::AcqRel);
                    }
                    e
                } else {
                    None
                }
            };
            if let Some(entry) = removed {
                METRICS.bo_leaves.fetch_add(1, Ordering::Relaxed);
                let len = entry.len();
                let retire_seq = (self.cb.last_submit_seq)();
                if let Ok(mut sub) = self.suballoc.lock() {
                    sub.retire(entry.alloc, retire_seq);
                }
                // Mark any legacy `mapped_shadow` dirty and clear/refresh `aux_memory_dir`
                // so the fallback host slab sees up-to-date bytes immediately!
                (self.cb.on_leave_bufobj)(start, len);
            }
        }

        /// Removes a buffer entry on `gbuf_release_parts` / `gbuf_release` / `on_host_memory_freeing`.
        pub fn release_exact(&self, start: usize, borrowed_only: bool) {
            let removed = {
                let mut map = self.map.write().unwrap_or_else(|e| e.into_inner());
                let should_remove = map.lookup(start, 1).is_some_and(|e| {
                    e.start == start
                        && e.class != ResidencyClass::HeapFeed
                        && (!borrowed_only || e.borrowed)
                });
                if should_remove {
                    let e = map.remove_exact(start);
                    if let Some(ref entry) = e {
                        if entry.class == ResidencyClass::CopyBack {
                            note_copyback_removed(entry.start, entry.len());
                        }
                        RESIDENT_COUNT.store(map.len(), Ordering::Release);
                        RESIDENCY_GEN.fetch_add(1, Ordering::AcqRel);
                    }
                    e
                } else {
                    None
                }
            };
            if let Some(entry) = removed {
                if Self::spare_written() {
                    self.card_written.lock().unwrap_or_else(|e| e.into_inner()).remove(&entry.start);
                }
                if let Some(ref cb) = entry.copyback {
                    cb.mark_dead();
                }
                let retire_seq = (self.cb.last_submit_seq)();
                if let Ok(mut sub) = self.suballoc.lock() {
                    sub.retire(entry.alloc, retire_seq);
                }
            }
        }

        /// Removes any resident buffers intersecting `[at, at + len)` when title memory is freed/unmapped.
        pub fn release_overlapping(&self, at: usize, len: usize) {
            let removed = {
                let mut map = self.map.write().unwrap_or_else(|e| e.into_inner());
                let r = map.remove_overlapping(at, len);
                if !r.is_empty() {
                    for entry in &r {
                        if entry.class == ResidencyClass::CopyBack {
                            note_copyback_removed(entry.start, entry.len());
                        }
                    }
                    RESIDENT_COUNT.store(map.len(), Ordering::Release);
                    RESIDENCY_GEN.fetch_add(1, Ordering::AcqRel);
                }
                r
            };
            if removed.is_empty() {
                return;
            }
            let retire_seq = (self.cb.last_submit_seq)();
            for entry in removed {
                if Self::spare_written() {
                    self.card_written.lock().unwrap_or_else(|e| e.into_inner()).remove(&entry.start);
                }
                if entry.class == ResidencyClass::HeapFeed {
                    // Never acquire `heapfeed_flush_lock` or block on `heapfeed_queue` here:
                    // `release_overlapping` can be invoked under `xmem::PHYSICAL`, so teardown
                    // invalidates lock-free via `HEAPFEED_EPOCH` (any in-flight flush holds a
                    // cloned `Arc<VkDeviceLocalBuffer>` and discards stale-epoch writes).
                    HEAPFEED_EPOCH.fetch_add(1, Ordering::AcqRel);
                    HEAPFEED_END.store(0, Ordering::Release);
                    HEAPFEED_START.store(0, Ordering::Release);
                    HEAPFEED_CAPTURE_END.store(0, Ordering::Release);
                    HEAPFEED_CAPTURE_START.store(0, Ordering::Release);
                    HEAPFEED_VRAM_BYTES.store(0, Ordering::Release);
                    HEAPFEED_PENDING.store(false, Ordering::Release);
                    if let Ok(mut q) = self.heapfeed_queue.try_lock() {
                        q.clear();
                    }
                    if let Ok(mut hf) = self.heapfeed_buf.write() {
                        *hf = None;
                    }
                }
                if let Some(ref cb) = entry.copyback {
                    cb.mark_dead();
                }
                if let Ok(mut sub) = self.suballoc.lock() {
                    sub.retire(entry.alloc, retire_seq);
                }
            }
        }

        /// Notes a GPU write (UAV bind or `CopyBuffer` destination) to `[va, va + len)`
        /// using an already-resolved `(class, entry_start, entry_len)` without a second
        /// `self.lookup()` / `Arc::clone`.
        pub fn note_gpu_write_hit(&self, hit: &ResidentHit, va: usize, len: usize, is_copy_dest: bool) {
            self.note_gpu_write_inner(hit.class, hit.entry_start, hit.entry_len, va, len, is_copy_dest, None);
        }

        /// Variant of [`Self::note_gpu_write_hit`] routing `ResidencyClass::CopyBack` writes
        /// into caller-provided `inline_cb` when `Some` instead of locking `self.pending_cb`.
        pub fn note_gpu_write_hit_into(
            &self,
            hit: &ResidentHit,
            va: usize,
            len: usize,
            is_copy_dest: bool,
            inline_cb: Option<&mut CopyBackScheduler>,
        ) {
            self.note_gpu_write_inner(
                hit.class,
                hit.entry_start,
                hit.entry_len,
                va,
                len,
                is_copy_dest,
                inline_cb,
            );
        }

        /// Notes a GPU write (UAV bind or `CopyBuffer` destination) to `[va, va + len)`.
        /// - For `HeapFeed` / `AliasPool`: no-op (lock-free `HeapFeed` fast-path skips `self.map.read()`).
        /// - For `BufObj`: triggers `Leave` so host mirroring takes over safely.
        /// - For `CopyBack`: schedules the written sub-range for behind-submit async copyback.
        pub fn note_gpu_write(&self, va: usize, len: usize, is_copy_dest: bool) {
            self.note_gpu_write_into(va, len, is_copy_dest, None);
        }

        /// Variant of [`Self::note_gpu_write`] routing `ResidencyClass::CopyBack` writes into
        /// `inline_cb` when `Some` instead of locking `self.pending_cb` (for Stage-B
        /// `victory-vk-rec` batch-local isolation).
        pub fn note_gpu_write_into(
            &self,
            va: usize,
            len: usize,
            is_copy_dest: bool,
            inline_cb: Option<&mut CopyBackScheduler>,
        ) {
            if !any_resident() {
                return;
            }
            // Lock-free fast path for the 174 MiB `HeapFeed` buffer: GPU writes to HeapFeed
            // require no action, avoiding a redundant `self.map.read()` + `Arc::clone` after
            // `lookup_or_promote`.
            let hf_end = HEAPFEED_END.load(Ordering::Acquire);
            if hf_end != 0 {
                let hf_start = HEAPFEED_START.load(Ordering::Acquire);
                if hf_start != 0
                    && hf_start <= va
                    && va.saturating_add(len) <= hf_end
                    && HEAPFEED_END.load(Ordering::Acquire) == hf_end
                {
                    return;
                }
            }
            let found = {
                let Ok(map) = self.map.read() else {
                    return;
                };
                let Some(e) = map.lookup(va, len) else {
                    return;
                };
                (e.class, e.start, e.len())
            };
            self.note_gpu_write_inner(found.0, found.1, found.2, va, len, is_copy_dest, inline_cb);
        }

        fn note_gpu_write_inner(
            &self,
            class: ResidencyClass,
            entry_start: usize,
            entry_len: usize,
            va: usize,
            len: usize,
            is_copy_dest: bool,
            inline_cb: Option<&mut CopyBackScheduler>,
        ) {
            match class {
                ResidencyClass::BufObj => {
                    let why = if is_copy_dest {
                        BufObjLeave::CopyDest
                    } else {
                        BufObjLeave::ShaderWrites
                    };
                    self.leave_bufobj(entry_start, why);
                }
                ResidencyClass::CopyBack => {
                    let off = va.saturating_sub(entry_start);
                    if let Some(sched) = inline_cb {
                        sched.record_write(entry_start, entry_len, off, len);
                    } else if let Ok(mut sched) = self.pending_cb.lock() {
                        sched.record_write(entry_start, entry_len, off, len);
                    }
                }
                ResidencyClass::WcHeap if Self::spare_written() => {
                    let end = va.saturating_add(len).min(entry_start.saturating_add(entry_len));
                    let mut written = self.card_written.lock().unwrap_or_else(|e| e.into_inner());
                    let ranges = written.entry(entry_start).or_default();
                    if !ranges.iter().any(|&(a, b)| a <= va && end <= b) {
                        // Kept sorted and merged where ranges touch.
                        ranges.push((va, end));
                        ranges.sort_unstable();
                        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
                        for &(a, b) in ranges.iter() {
                            match merged.last_mut() {
                                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                                _ => merged.push((a, b)),
                            }
                        }
                        *ranges = merged;
                    }
                }
                _ => {}
            }
        }

        /// Whether an upload at an unlock leaves out what the card writes of the buffer
        /// (`VICTORY_VK_VRAM_SPARE_WRITTEN=1`; off: the whole buffer is uploaded, as before).
        fn spare_written() -> bool {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| std::env::var_os("VICTORY_VK_VRAM_SPARE_WRITTEN").is_some_and(|v| v == "1"))
        }

        /// Drains and coalesces all pending `CopyBack` ranges from `self.pending_cb`
        /// (for per-batch Stage-A -> Stage-B isolation).
        pub fn drain_pending_copybacks(&self) -> Vec<ScheduledCopyBack> {
            let Ok(mut sched) = self.pending_cb.lock() else {
                return Vec::new();
            };
            if sched.is_empty() {
                return Vec::new();
            }
            sched.drain_coalesced()
        }

        /// Records behind-submit `vkCmdCopyBuffer` commands for all dirty `CopyBack` ranges
        /// written in the current command submission. Returns the in-flight descriptors to
        /// hand to `CompletionHub` (or land synchronously on `need_wait`).
        pub fn record_behind_submit_copybacks(
            &self,
            cmd: vk::CommandBuffer,
            recorded_gpu_work: &mut bool,
        ) -> Vec<InFlightCopyBack> {
            let scheduled = self.drain_pending_copybacks();
            self.record_scheduled_copybacks(cmd, scheduled, recorded_gpu_work)
        }

        /// Records `vkCmdCopyBuffer` commands for pre-drained `scheduled` `CopyBack` ranges
        /// (used by Stage-B `victory-vk-rec` with batch-isolated `ScheduledCopyBack`s).
        pub fn record_scheduled_copybacks(
            &self,
            cmd: vk::CommandBuffer,
            scheduled: Vec<ScheduledCopyBack>,
            recorded_gpu_work: &mut bool,
        ) -> Vec<InFlightCopyBack> {
            if scheduled.is_empty() {
                return Vec::new();
            }
            let done_seq = (self.cb.completed_seq)();
            let mut ops: Vec<(
                vk::Buffer,
                u64,
                Arc<VkHostReadbackBuffer>,
                usize,
                Arc<CopyBackState>,
                usize,
                usize,
            )> = Vec::with_capacity(scheduled.len());
            {
                let map = self.map.read().unwrap_or_else(|e| e.into_inner());
                let mut pool = self.rb_pool.lock().unwrap_or_else(|e| e.into_inner());
                for sc in scheduled {
                    let Some(entry) = map.lookup(sc.object_start, 1) else {
                        continue;
                    };
                    if entry.start != sc.object_start || entry.class != ResidencyClass::CopyBack {
                        continue;
                    }
                    let Some(ref cb_state) = entry.copyback else {
                        continue;
                    };
                    if !cb_state.is_alive() {
                        continue;
                    }
                    let Some((rb_buf, rb_off)) = pool.reserve(&self.dev, sc.len, done_seq) else {
                        continue;
                    };
                    let src_off = (entry.alloc.offset + sc.offset) as u64;
                    ops.push((
                        entry.alloc.handle.buffer,
                        src_off,
                        rb_buf,
                        rb_off,
                        Arc::clone(cb_state),
                        sc.offset,
                        sc.len,
                    ));
                }
            }
            if ops.is_empty() {
                return Vec::new();
            }

            // Barrier: ALL_COMMANDS write -> TRANSFER read before copying to HOST_CACHED.
            let pre_bar = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            let pre_dep = vk::DependencyInfo::default().memory_barriers(&pre_bar);
            unsafe { self.dev.device.cmd_pipeline_barrier2(cmd, &pre_dep) };

            let mut in_flight = Vec::with_capacity(ops.len());
            for (src_buf, src_off, rb_buf, rb_off, state, obj_offset, len) in ops {
                let region = [vk::BufferCopy {
                    src_offset: src_off,
                    dst_offset: rb_off as u64,
                    size: len as u64,
                }];
                unsafe {
                    self.dev
                        .device
                        .cmd_copy_buffer(cmd, src_buf, rb_buf.buffer, &region);
                }
                state.copies_scheduled.fetch_add(1, Ordering::Relaxed);
                METRICS.cb_copies.fetch_add(1, Ordering::Relaxed);
                in_flight.push(InFlightCopyBack {
                    state,
                    rb_buf,
                    rb_off,
                    obj_offset,
                    len,
                });
            }

            // Barrier: TRANSFER write -> HOST read so `vk-complete` sees coherent data.
            let post_bar = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)];
            let post_dep = vk::DependencyInfo::default().memory_barriers(&post_bar);
            unsafe { self.dev.device.cmd_pipeline_barrier2(cmd, &post_dep) };

            *recorded_gpu_work = true;
            in_flight
        }

        /// Tracks submitted `HOST_CACHED` readback buffers for timeline recycling.
        pub fn on_copybacks_submitted(&self, seq: u64, items: &[InFlightCopyBack]) {
            if items.is_empty() {
                return;
            }
            let mut uniq: Vec<Arc<VkHostReadbackBuffer>> = Vec::with_capacity(items.len());
            for it in items {
                if !uniq.iter().any(|u| u.buffer == it.rb_buf.buffer) {
                    uniq.push(Arc::clone(&it.rb_buf));
                }
            }
            if let Ok(mut pool) = self.rb_pool.lock() {
                pool.track_submitted(seq, uniq);
            }
        }

        /// Lands a completed `InFlightCopyBack` into title RAM (called from `vk-complete` or sync wait).
        pub fn land_completed(item: &InFlightCopyBack) {
            if item.rb_off.saturating_add(item.len) > item.rb_buf.capacity {
                return;
            }
            // SAFETY: GPU timeline reached `seq`, `rb_buf` is HOST_CACHED | HOST_COHERENT,
            // and `land_into_title_ram` checks `state.alive` under lock before writing.
            unsafe {
                let src = std::slice::from_raw_parts(item.rb_buf.mapped.add(item.rb_off), item.len);
                if item.state.land_into_title_ram(item.obj_offset, src) {
                    METRICS.cb_landed.fetch_add(1, Ordering::Relaxed);
                    METRICS
                        .cb_landed_bytes
                        .fetch_add(item.len as u64, Ordering::Relaxed);
                }
            }
        }

        /// Handles `tex_lock` for `BufObj` open-lock tracking and read-lock escape hatch.
        pub fn on_tex_locked(&self, lock: TitleLockInfo) {
            let Some(res) = lock.resource else {
                return;
            };
            if res.memory == 0 || res.len == 0 {
                return;
            }
            const READ_MODE: u8 = 1;
            let mut leave_start: Option<usize> = None;
            {
                let mut map = self.map.write().unwrap_or_else(|e| e.into_inner());
                if let Some(entry) = map.lookup_mut(res.memory, 1) {
                    if entry.class == ResidencyClass::BufObj {
                        if lock.mode == READ_MODE {
                            leave_start = Some(entry.start);
                        } else {
                            entry.open_locks = entry.open_locks.saturating_add(1);
                        }
                    }
                }
            }
            if let Some(start) = leave_start {
                self.leave_bufobj(start, BufObjLeave::ReadLock);
            }
        }

        /// Handles `tex_unlock` for `WcHeap`, `BufObj` (`finals`), and `CopyBack` CPU seed writes.
        pub fn on_tex_unlocking(&self, lock: TitleLockInfo) {
            let Some(res) = lock.resource else {
                return;
            };
            if res.memory == 0 || res.len == 0 {
                return;
            }
            const READ_MODE: u8 = 1;
            let action: Option<(ResidencyClass, vk::Buffer, u64, usize, usize, Option<Arc<CopyBackState>>)> = {
                let mut map = self.map.write().unwrap_or_else(|e| e.into_inner());
                if let Some(entry) = map.lookup_mut(res.memory, 1) {
                    match entry.class {
                        ResidencyClass::WcHeap if lock.mode != READ_MODE => {
                            entry.generation = entry.generation.saturating_add(1);
                            Some((
                                entry.class,
                                entry.alloc.handle.buffer,
                                entry.alloc.offset as u64,
                                entry.start,
                                entry.len(),
                                None,
                            ))
                        }
                        ResidencyClass::BufObj if lock.mode != READ_MODE => {
                            entry.open_locks = entry.open_locks.saturating_sub(1);
                            entry.generation = entry.generation.saturating_add(1);
                            Some((
                                entry.class,
                                entry.alloc.handle.buffer,
                                entry.alloc.offset as u64,
                                entry.start,
                                entry.len(),
                                None,
                            ))
                        }
                        ResidencyClass::CopyBack => Some((
                            entry.class,
                            entry.alloc.handle.buffer,
                            entry.alloc.offset as u64,
                            entry.start,
                            entry.len(),
                            entry.copyback.clone(),
                        )),
                        _ => None,
                    }
                } else {
                    None
                }
            };
            let Some((class, dst_buf, dst_off, start, len, cb_opt)) = action else {
                return;
            };
            match class {
                ResidencyClass::WcHeap | ResidencyClass::BufObj => {
                    // The parts of the buffer the card writes: title memory does not hold what
                    // the card wrote there, so uploading them puts the card's work back.
                    if class == ResidencyClass::WcHeap && Self::spare_written() {
                        let written: Vec<(usize, usize)> = self
                            .card_written
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .get(&start)
                            .map(|r| {
                                r.iter()
                                    .copied()
                                    .filter(|&(a, b)| a < start + len && b > start)
                                    .collect()
                            })
                            .unwrap_or_default();
                        if written.is_empty() {
                            copy_title_and_stage(&self.cb, dst_buf, dst_off, start, len);
                        } else {
                            let mut at = start;
                            for &(a, b) in &written {
                                let a = a.max(start);
                                if a > at {
                                    copy_title_and_stage(
                                        &self.cb,
                                        dst_buf,
                                        dst_off + (at - start) as u64,
                                        at,
                                        a - at,
                                    );
                                }
                                at = at.max(b);
                            }
                            if at < start + len {
                                copy_title_and_stage(
                                    &self.cb,
                                    dst_buf,
                                    dst_off + (at - start) as u64,
                                    at,
                                    start + len - at,
                                );
                            }
                        }
                    } else {
                        copy_title_and_stage(&self.cb, dst_buf, dst_off, start, len);
                    }
                }
                ResidencyClass::CopyBack => {
                    if let Some(cb) = cb_opt
                        && len <= (16 << 20)
                    {
                        let mut tmp = vec![0u8; len];
                        if read_title_safe(start, &mut tmp) && cb.needs_cpu_seed_upload(&tmp) {
                            if (self.cb.stage_upload)(dst_buf, dst_off, &tmp) {
                                cb.note_uploaded_bytes(&tmp);
                                cb.cpu_seed_uploads.fetch_add(1, Ordering::Relaxed);
                                METRICS.uploads.fetch_add(1, Ordering::Relaxed);
                                METRICS.upload_bytes.fetch_add(len as u64, Ordering::Relaxed);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        /// Builds a live telemetry snapshot for `vulkan_bridge.rs`.
        pub fn telemetry(&self) -> ResidencyTelemetry {
            let (class_counts, class_bytes) = self
                .map
                .read()
                .map_or(([0; 5], [0; 5]), |m| (m.class_counts(), m.class_bytes()));
            let (total_vram_bytes, live_vram_bytes, chunk_count, budget_rejects) = self
                .suballoc
                .lock()
                .map_or((0, 0, 0, 0), |s| {
                    (
                        s.total_vram_bytes(),
                        s.live_bytes(),
                        s.chunk_count(),
                        s.budget_rejects(),
                    )
                });
            let hf_events: u64 = METRICS
                .heapfeed_events
                .iter()
                .map(|c| c.load(Ordering::Relaxed))
                .sum();
            ResidencyTelemetry {
                class_counts,
                class_bytes,
                total_vram_mb: total_vram_bytes >> 20,
                live_vram_mb: live_vram_bytes >> 20,
                chunk_count,
                uploads: METRICS.uploads.load(Ordering::Relaxed),
                upload_kb: METRICS.upload_bytes.load(Ordering::Relaxed) >> 10,
                cb_copies: METRICS.cb_copies.load(Ordering::Relaxed),
                cb_landed: METRICS.cb_landed.load(Ordering::Relaxed),
                cb_landed_kb: METRICS.cb_landed_bytes.load(Ordering::Relaxed) >> 10,
                bo_leaves: METRICS.bo_leaves.load(Ordering::Relaxed),
                budget_rejects,
                heapfeed_hooked: heapfeed_is_hooked(),
                wcheap_hooked: wcheap_is_hooked(),
                hf_events,
                hf_layer_writes: METRICS.hf_layer_writes.load(Ordering::Relaxed),
                hf_flushes: METRICS.hf_flushes.load(Ordering::Relaxed),
                hf_coalesced_spans: METRICS.hf_coalesced_spans.load(Ordering::Relaxed),
                hf_fed_reads: METRICS.hf_fed_reads.load(Ordering::Relaxed),
            }
        }
    }
}

#[cfg(all(windows, feature = "vulkan"))]
pub use vk_impl::{
    BridgeCallbacks, InFlightCopyBack, ResidentHit, VkDeviceLocalBuffer, VramResidencyManager,
    init, manager,
};

// ---------------------------------------------------------------------------
// Public Cross-Crate Event Entry Points (safe no-ops when Vulkan is inactive)
// ---------------------------------------------------------------------------

/// Announces a CPU-written graphics-heap range (`heapfeed` hooks).
pub fn heapfeed_written(address: usize, len: usize, event: HeapFeedEvent) {
    #[cfg(all(windows, feature = "vulkan"))]
    if let Some(mgr) = vk_impl::manager() {
        mgr.on_heapfeed_written(address, len, event);
    }
    #[cfg(not(all(windows, feature = "vulkan")))]
    let _ = (address, len, event);
}

/// Announces an emulation-layer write into title memory (`Step::Copy`, `Step::Placed`,
/// `VkCompletionAction::MemoryWrite`, `ReadBack`) so any slice overlapping the resident
/// Class-2 `HeapFeed` graphics heap is propagated into VRAM (excluding `cards_own`
/// frame heaps 4 & 5). Lock-free no-op when `HeapFeed` is inactive.
#[inline]
pub fn heapfeed_layer_wrote(address: usize, len: usize) {
    if len == 0 || HEAPFEED_CAPTURE_END.load(Ordering::Acquire) == 0 {
        return;
    }
    #[cfg(all(windows, feature = "vulkan"))]
    if let Some(mgr) = vk_impl::manager() {
        mgr.on_heapfeed_written(address, len, HeapFeedEvent::Layer);
    }
    #[cfg(not(all(windows, feature = "vulkan")))]
    let _ = address;
}

/// Called from `resource.rs` (`CreatePlacedResourceX` for `BUFFER`) so buffers created
/// inside `gbuf_create_resource` or inside `AliasPool` are classified immediately.
pub fn on_buffer_registered(start: usize, len: usize) {
    if start == 0 || len == 0 {
        return;
    }
    // Check if inside `gbuf_create_resource` on this thread first.
    let creating = TL_CREATING.with(Cell::get);
    if let Some(mut c) = creating
        && c.registered.is_none()
        && wcheap_is_hooked()
    {
        let decision = classify_buffer_creation(&BufferCreationContext {
            bind: c.bind,
            mem_flags: c.mem_flags,
            allocates: c.allocates,
            initial_data: c.initial_data,
            ring: c.ring,
            taken_ring: c.taken_ring,
            object_ring: c.object_ring,
            in_wc_heap: in_wc_heap(start, len),
            in_coherent: in_coherent_heap(start, len),
            len,
            wcheap_enabled: wcheap_env_on(),
            copyback_enabled: copyback_env_on(),
            borrowed_releases_seen: borrowed_releases_seen(),
        });
        c.registered = Some((start, len, decision));
        TL_CREATING.with(|cell| cell.set(Some(c)));
        #[cfg(all(windows, feature = "vulkan"))]
        if let Some(mgr) = vk_impl::manager() {
            match decision {
                BufferDecision::CopyBack => {
                    let _ = mgr.promote_range(
                        start,
                        len,
                        ResidencyClass::CopyBack,
                        true,
                        false,
                        true,
                    );
                }
                BufferDecision::WcHeap => {
                    let _ = mgr.promote_range(
                        start,
                        len,
                        ResidencyClass::WcHeap,
                        c.initial_data,
                        false,
                        !c.initial_data,
                    );
                }
                BufferDecision::BufObj => {
                    let _ = mgr.promote_range(
                        start,
                        len,
                        ResidencyClass::BufObj,
                        true,
                        !c.allocates,
                        false,
                    );
                }
                BufferDecision::HostFallback => {}
            }
        }
        return;
    }

    // Class 2: Large (>= 64 MiB) buffer placed inside the 32-bit graphics heap ->
    // record canonical 174 MiB HeapFeed buffer span and eagerly promote into VRAM before
    // any legacy `mapped_shadow` can claim it!
    let in_low_4g = (start as u64)
        .checked_add(len as u64)
        .is_some_and(|e| e <= (1u64 << 32));
    if len >= (64 << 20)
        && (in_graphics_heap(start, len)
            || (in_low_4g && !in_alias_pool(start, len) && !in_wc_heap(start, len)))
    {
        register_graphics_heap_buffer(start, len);
        return;
    }

    // Class 1: AliasPool placed buffer registration (`0` CPU refresh, `0` copyback).
    #[cfg(all(windows, feature = "vulkan"))]
    if aliaspool_env_on()
        && in_alias_pool(start, len)
        && let Some(mgr) = vk_impl::manager()
    {
        let _ = mgr.promote_range(start, len, ResidencyClass::AliasPool, false, false, true);
    }
}

/// Called on successful exit of `gbuf_create_resource` for buffers that did NOT create a
/// D3D12 resource inside the call (e.g., many `BufObj` & borrowed buffers).
pub fn wcheap_created(res: TitleBufferInfo, initial_data: bool, allocates: bool) {
    if res.memory == 0 || res.len == 0 || !wcheap_is_hooked() {
        return;
    }
    let Some(c) = TL_CREATING.with(Cell::get) else {
        return;
    };
    if c.registered.is_some() {
        return;
    }
    let decision = classify_buffer_creation(&BufferCreationContext {
        bind: res.bind,
        mem_flags: res.mem_flags,
        allocates,
        initial_data,
        ring: c.ring,
        taken_ring: c.taken_ring,
        object_ring: c.object_ring,
        in_wc_heap: in_wc_heap(res.memory, res.len),
        in_coherent: in_coherent_heap(res.memory, res.len),
        len: res.len,
        wcheap_enabled: wcheap_env_on(),
        copyback_enabled: copyback_env_on(),
        borrowed_releases_seen: borrowed_releases_seen(),
    });
    #[cfg(all(windows, feature = "vulkan"))]
    if let Some(mgr) = vk_impl::manager() {
        match decision {
            BufferDecision::CopyBack => {
                let _ = mgr.promote_range(
                    res.memory,
                    res.len,
                    ResidencyClass::CopyBack,
                    true,
                    false,
                    true,
                );
            }
            BufferDecision::WcHeap => {
                let _ = mgr.promote_range(
                    res.memory,
                    res.len,
                    ResidencyClass::WcHeap,
                    initial_data,
                    false,
                    !initial_data,
                );
            }
            BufferDecision::BufObj => {
                let _ = mgr.promote_range(
                    res.memory,
                    res.len,
                    ResidencyClass::BufObj,
                    true,
                    !allocates,
                    false,
                );
            }
            BufferDecision::HostFallback => {}
        }
    }
    #[cfg(not(all(windows, feature = "vulkan")))]
    let _ = decision;
}

/// Called from `tex_lock` detour when a lock succeeds.
pub fn wcheap_locked(lock: TitleLockInfo) {
    #[cfg(all(windows, feature = "vulkan"))]
    if let Some(mgr) = vk_impl::manager() {
        mgr.on_tex_locked(lock);
    }
    #[cfg(not(all(windows, feature = "vulkan")))]
    let _ = lock;
}

/// Called from `tex_unlock` detour on entry.
pub fn wcheap_unlocking(lock: TitleLockInfo) {
    #[cfg(all(windows, feature = "vulkan"))]
    if let Some(mgr) = vk_impl::manager() {
        mgr.on_tex_unlocking(lock);
    }
    #[cfg(not(all(windows, feature = "vulkan")))]
    let _ = lock;
}

/// Called from `gbuf_release_parts` detour on entry.
pub fn wcheap_released(memory: usize, _cpu_kind: u8) {
    if memory == 0 {
        return;
    }
    #[cfg(all(windows, feature = "vulkan"))]
    if let Some(mgr) = vk_impl::manager() {
        mgr.release_exact(memory, false);
    }
}

/// Called from `gbuf_release` detour on entry (catches borrowed-memory `BufObj` releases).
pub fn wcheap_buffer_releasing(res: TitleBufferInfo) {
    if res.memory == 0 {
        return;
    }
    #[cfg(all(windows, feature = "vulkan"))]
    if let Some(mgr) = vk_impl::manager() {
        mgr.release_exact(res.memory, true);
    }
}

/// Called from `Resource::drop` when a D3D12 buffer resource is released.
pub fn on_buffer_resource_dropped(start: usize) {
    if start == 0 {
        return;
    }
    #[cfg(all(windows, feature = "vulkan"))]
    if let Some(mgr) = vk_impl::manager()
        && let Some(hit) = mgr.lookup(start, 1)
        && hit.class == ResidencyClass::AliasPool
        && hit.entry_start == start
    {
        mgr.release_exact(start, false);
    }
}

/// Called from `vulkan_bridge::on_host_memory_freeing` when title pages are freed/unmapped.
pub fn on_host_memory_freeing(at: usize, len: usize) {
    if len > 0
        && let Some((c_start, c_end)) = heapfeed_capture_span()
        && at < c_end
        && at.saturating_add(len) > c_start
    {
        // Abort any in-progress `ensure_heapfeed_allocated` before it can publish into `map`.
        HEAPFEED_EPOCH.fetch_add(1, Ordering::AcqRel);
    }
    on_xmem_free(at, len);
    #[cfg(all(windows, feature = "vulkan"))]
    if let Some(mgr) = vk_impl::manager() {
        mgr.release_overlapping(at, len);
    }
}

/// Returns a telemetry snapshot (zeroed if Vulkan residency is not initialized).
pub fn telemetry_snapshot() -> ResidencyTelemetry {
    #[cfg(all(windows, feature = "vulkan"))]
    if let Some(mgr) = vk_impl::manager() {
        return mgr.telemetry();
    }
    let hf_events: u64 = METRICS
        .heapfeed_events
        .iter()
        .map(|c| c.load(Ordering::Relaxed))
        .sum();
    ResidencyTelemetry {
        class_counts: [0; ResidencyClass::COUNT],
        class_bytes: [0; ResidencyClass::COUNT],
        total_vram_mb: 0,
        live_vram_mb: 0,
        chunk_count: 0,
        uploads: METRICS.uploads.load(Ordering::Relaxed),
        upload_kb: METRICS.upload_bytes.load(Ordering::Relaxed) >> 10,
        cb_copies: METRICS.cb_copies.load(Ordering::Relaxed),
        cb_landed: METRICS.cb_landed.load(Ordering::Relaxed),
        cb_landed_kb: METRICS.cb_landed_bytes.load(Ordering::Relaxed) >> 10,
        bo_leaves: METRICS.bo_leaves.load(Ordering::Relaxed),
        budget_rejects: 0,
        heapfeed_hooked: heapfeed_is_hooked(),
        wcheap_hooked: wcheap_is_hooked(),
        hf_events,
        hf_layer_writes: METRICS.hf_layer_writes.load(Ordering::Relaxed),
        hf_flushes: METRICS.hf_flushes.load(Ordering::Relaxed),
        hf_coalesced_spans: METRICS.hf_coalesced_spans.load(Ordering::Relaxed),
        hf_fed_reads: METRICS.hf_fed_reads.load(Ordering::Relaxed),
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests (suballocator, range overlap, budget, copyback)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {

    #[test]
    fn the_card_pages_pool_comes_out_of_the_slabs_and_is_set_by_its_switch() {
        // The launcher's slabs with the default pool, and without one.
        assert_eq!(slab_cap_less_pool(1280, 192), 1088);
        assert_eq!(slab_cap_less_pool(1280, 0), 1280);
        // A pool larger than the slabs takes half of them at most; none from none.
        assert_eq!(slab_cap_less_pool(256, 1024), 128);
        assert_eq!(slab_cap_less_pool(0, 192), 0);
        // Unset: the default for the card; set: what it says, 0 for off, 1024 at most.
        assert_eq!(rt_card_pages_mb_of(None, 192), 192);
        assert_eq!(rt_card_pages_mb_of(None, 0), 0);
        assert_eq!(rt_card_pages_mb_of(Some("0"), 192), 0);
        assert_eq!(rt_card_pages_mb_of(Some(" 256 "), 192), 256);
        assert_eq!(rt_card_pages_mb_of(Some("4096"), 192), 1024);
        // (What does not read as a number is the default, not off.)
        assert_eq!(rt_card_pages_mb_of(Some("on"), 192), 192);
    }

    use super::*;

    #[test]
    fn suballocator_chunks_coalesce_and_reuse_after_timeline_retire() {
        let mut pool = VramSuballocator::<u32>::new(32 << 20, 128 << 20, 5600 << 20);
        let mut next_id = 1u32;
        let mut mk = |bytes: usize| -> Option<(u32, u64)> {
            let id = next_id;
            next_id += 1;
            let bda = (id as u64) << 32;
            let _ = bytes;
            Some((id, bda))
        };

        // Allocate three slices in chunk 1
        let a = pool.allocate(8 << 20, 65_536, 0, 0, &mut mk).unwrap();
        let b = pool.allocate(8 << 20, 65_536, 0, 0, &mut mk).unwrap();
        let c = pool.allocate(8 << 20, 65_536, 0, 0, &mut mk).unwrap();
        assert_eq!(pool.chunk_count(), 1);
        assert_eq!(a.chunk_id, Some(0));
        assert_eq!(b.chunk_id, Some(0));
        assert_eq!(c.chunk_id, Some(0));
        assert_eq!(a.offset, 0);
        assert_eq!(b.offset, 8 << 20);
        assert_eq!(c.offset, 16 << 20);
        assert_eq!(pool.live_bytes(), 24 << 20);

        // Retire a and b at seq 10 — not yet reclaimable at done_seq 9
        pool.retire(a, 10);
        pool.retire(b, 10);
        assert_eq!(pool.reclaim_retired(9), 0);
        assert_eq!(pool.live_bytes(), 24 << 20);

        // At done_seq 10, a+b coalesce into a single 16 MiB free range at offset 0!
        assert_eq!(pool.reclaim_retired(10), 2);
        assert_eq!(pool.live_bytes(), 8 << 20);

        let d = pool.allocate(16 << 20, 65_536, 10, 0, &mut mk).unwrap();
        assert_eq!(pool.chunk_count(), 1, "must reuse coalesced 16 MiB hole in chunk 0");
        assert_eq!(d.offset, 0);
        assert_eq!(d.bda, (1u64 << 32));
        assert_eq!(pool.live_bytes(), 24 << 20);
    }

    #[test]
    fn suballocator_enforces_hard_vram_budget_and_slab_cap() {
        // Slab cap 1536 MiB, hard budget 5600 MiB, external VRAM already at 5500 MiB -> only 100 MiB left.
        let mut pool = VramSuballocator::<u32>::new(64 << 20, 1536 << 20, 5600 << 20);
        let mut next_id = 1u32;
        let external = 5500 << 20;

        // First 64 MiB chunk fits (5500 + 64 = 5564 <= 5600)
        let a = pool
            .allocate(40 << 20, 65_536, 0, external, |_| {
                let id = next_id;
                next_id += 1;
                Some((id, (id as u64) << 32))
            })
            .expect("first 64 MiB chunk fits within 5600 MiB budget");
        assert_eq!(pool.total_vram_bytes(), 64 << 20);
        assert_eq!(a.size, 40 << 20);

        // Another 40 MiB needs a second chunk (min 40 MiB), but only 36 MiB remains in budget!
        let b = pool.allocate(40 << 20, 65_536, 0, external, |_| Some((99, 0)));
        assert!(b.is_none(), "must reject allocation exceeding 5600 MiB hard budget");
        assert_eq!(pool.budget_rejects(), 1);

        // Oversized dedicated 174 MiB HeapFeed buffer must also respect hard budget.
        let hf_fail = pool.allocate(174 << 20, 65_536, 0, external, |_| Some((100, 0)));
        assert!(hf_fail.is_none());
        assert_eq!(pool.budget_rejects(), 2);

        // When external VRAM drops to 4000 MiB, dedicated 174 MiB HeapFeed fits cleanly!
        let hf_ok = pool
            .allocate(174 << 20, 65_536, 0, 4000 << 20, |_| Some((101, 0x1_0000_0000)))
            .expect("174 MiB HeapFeed fits within budget when external=4000 MiB");
        assert!(hf_ok.chunk_id.is_none());
        assert_eq!(pool.total_vram_bytes(), (64 + 174) << 20);

        // Retiring the dedicated buffer returns its VRAM immediately upon reclaim.
        pool.retire(hf_ok, 5);
        pool.reclaim_retired(5);
        assert_eq!(pool.total_vram_bytes(), 64 << 20);
    }

    #[test]
    fn residency_map_rejects_overlaps_and_tracks_per_class_counts() {
        let mut map = ResidencyMap::<u32>::new();
        let mk_entry = |start: usize, len: usize, class: ResidencyClass| ResidencyEntry {
            start,
            end: start + len,
            class,
            alloc: Suballoc {
                handle: 1,
                chunk_id: Some(0),
                offset: 0,
                size: len,
                bda: 0x1000_0000,
            },
            generation: 1,
            open_locks: 0,
            borrowed: false,
            copyback: None,
        };

        assert!(map.insert(mk_entry(0x1000_0000, 0x10000, ResidencyClass::AliasPool)));
        assert!(map.insert(mk_entry(0x1001_0000, 0x20000, ResidencyClass::WcHeap)));
        // Exact overlap, partial left overlap, partial right overlap, enclosing overlap all rejected.
        assert!(!map.insert(mk_entry(0x1000_0000, 0x10000, ResidencyClass::BufObj)));
        assert!(!map.insert(mk_entry(0x1000_8000, 0x10000, ResidencyClass::BufObj)));
        assert!(!map.insert(mk_entry(0x0FFF_8000, 0x10000, ResidencyClass::BufObj)));
        assert!(!map.insert(mk_entry(0x0FFF_0000, 0x50000, ResidencyClass::BufObj)));

        // Lookup subrange succeeds; crossing entry boundary fails.
        assert_eq!(
            map.lookup(0x1000_4000, 0x4000).map(|e| e.class),
            Some(ResidencyClass::AliasPool)
        );
        assert!(map.lookup(0x1000_8000, 0x10000).is_none());

        assert_eq!(map.class_counts(), [1, 0, 1, 0, 0]);
        assert_eq!(map.class_bytes(), [0x10000, 0, 0x20000, 0, 0]);

        // Removing overlapping range removes both entries and zeroes counts.
        let removed = map.remove_overlapping(0x1000_8000, 0x10000);
        assert_eq!(removed.len(), 2);
        assert!(map.is_empty());
        assert_eq!(map.class_counts(), [0, 0, 0, 0, 0]);
        assert_eq!(map.class_bytes(), [0, 0, 0, 0, 0]);
    }

    #[test]
    fn interval_subtraction_keeps_frame_heaps_4_and_5_gpu_only() {
        let excluded = merge_intervals(&[(0x2000, 0x3000), (0x2800, 0x4000), (0x6000, 0x7000)]);
        assert_eq!(excluded, vec![(0x2000, 0x4000), (0x6000, 0x7000)]);
        assert_eq!(
            subtract_intervals(0x1000, 0x8000, &excluded),
            vec![(0x1000, 0x2000), (0x4000, 0x6000), (0x7000, 0x8000)]
        );
        assert_eq!(subtract_intervals(0x2200, 0x3800, &excluded), Vec::new());
    }

    #[test]
    fn copyback_scheduler_coalesces_ranges_and_state_detects_cpu_seed_writes() {
        let mut sched = CopyBackScheduler::new();
        sched.record_write(0x5000_0000, 4096, 128, 256);
        sched.record_write(0x5000_0000, 4096, 384, 128); // adjacent -> merges to 128..512
        sched.record_write(0x5000_0000, 4096, 200, 64); // contained -> merges
        sched.record_write(0x5000_0000, 4096, 2048, 4096); // clamped to 2048..4096
        sched.record_write(0x6000_0000, 1024, 0, 64);

        let ops = sched.drain_coalesced();
        assert!(sched.is_empty());
        assert_eq!(
            ops,
            vec![
                ScheduledCopyBack {
                    object_start: 0x5000_0000,
                    offset: 128,
                    len: 384,
                },
                ScheduledCopyBack {
                    object_start: 0x5000_0000,
                    offset: 2048,
                    len: 2048,
                },
                ScheduledCopyBack {
                    object_start: 0x6000_0000,
                    offset: 0,
                    len: 64,
                },
            ]
        );

        // CopyBackState landing & CPU seed write detection
        let st = CopyBackState::new(0x5000_0000, 16);
        let mut ram = [0u8; 16];
        assert!(st.land_into_slice(4, &[1, 2, 3, 4], &mut ram));
        assert_eq!(&ram[4..8], &[1, 2, 3, 4]);
        assert!(!st.needs_cpu_seed_upload(&ram));

        // Simulate CPU writing a seed (e.g. VFX triangle collection)
        ram[0] = 0xAB;
        assert!(st.needs_cpu_seed_upload(&ram));
        st.note_uploaded_bytes(&ram);
        assert!(!st.needs_cpu_seed_upload(&ram));

        // After mark_dead, async landing safely becomes a no-op
        st.mark_dead();
        assert!(!st.land_into_slice(0, &[9, 9], &mut ram));
    }

    #[test]
    fn buffer_classification_matches_5_class_rules() {
        let base = BufferCreationContext {
            bind: 0x88,
            mem_flags: 0x04, // cpu_kind=0, owned, not readback, not texture
            allocates: true,
            initial_data: false,
            ring: false,
            taken_ring: false,
            object_ring: false,
            in_wc_heap: true,
            in_coherent: false,
            len: 4096,
            wcheap_enabled: true,
            copyback_enabled: true,
            borrowed_releases_seen: true,
        };
        assert_eq!(classify_buffer_creation(&base), BufferDecision::WcHeap);

        // Non-taken ring member with UAV stays on host fallback.
        let ring_uav = BufferCreationContext { ring: true, ..base };
        assert_eq!(classify_buffer_creation(&ring_uav), BufferDecision::HostFallback);

        // Taken ring member with UAV promotes to WcHeap.
        let taken_uav = BufferCreationContext {
            ring: true,
            taken_ring: true,
            ..base
        };
        assert_eq!(classify_buffer_creation(&taken_uav), BufferDecision::WcHeap);

        // Readback UAV `(mem_flags >> 3) & 2 != 0` promotes to CopyBack when enabled, else HostFallback.
        let rb_uav = BufferCreationContext {
            mem_flags: 0x04 | 0x10,
            ..base
        };
        assert_eq!(classify_buffer_creation(&rb_uav), BufferDecision::CopyBack);
        let rb_off = BufferCreationContext {
            copyback_enabled: false,
            ..rb_uav
        };
        assert_eq!(classify_buffer_creation(&rb_off), BufferDecision::HostFallback);

        // Read-only SRV buffer promotes to BufObj.
        let srv_buf = BufferCreationContext {
            bind: 0x08,
            ..base
        };
        assert_eq!(classify_buffer_creation(&srv_buf), BufferDecision::BufObj);

        // rec64 object ring (`bind = 0x108`) promotes to BufObj when `object_ring = true`.
        let rec64 = BufferCreationContext {
            bind: 0x108,
            ring: true,
            object_ring: true,
            ..base
        };
        assert_eq!(classify_buffer_creation(&rec64), BufferDecision::BufObj);

        // Texture (`mem_flags & 0x1F80 == 0x980`) is never classified as a buffer.
        let tex = BufferCreationContext {
            mem_flags: 0x0980,
            ..base
        };
        assert_eq!(classify_buffer_creation(&tex), BufferDecision::HostFallback);
    }

    #[test]
    fn heapfeed_split_placeholders_and_174m_buffer_register_cleanly() {
        // Simulate GTA 6's 5 split `MEM_REPLACE_PLACEHOLDER` `flags == 0x27` calls
        // across 185 MiB (`0x0c9c_0000..0x182c_0000`) + 174 MiB buffer at `0x0d4c_0000`.
        let base = 0x0c9c_0000usize;
        let parts = [
            (base, 0x0040_0000),
            (base + 0x0040_0000, 0x0070_0000),
            (base + 0x00b0_0000, 182_452_224), // 174 MiB graphics heap buffer at 0x0d4c_0000
        ];
        for (p_base, p_len) in parts {
            on_xmem_virtual_alloc(p_base, p_len, 0x2040_6000, XMEM_GRAPHICS_HEAP_FLAGS, 0x2404);
        }
        let buf_start = base + 0x00b0_0000;
        let buf_len = 182_452_224usize;
        assert!(in_graphics_heap(buf_start, buf_len));
        let span = graphics_heap_span(buf_start + 4096, 4096).expect("merged graphics heap span");
        assert!(span.0 <= base && span.1 >= buf_start + buf_len);

        register_graphics_heap_buffer(buf_start, buf_len);
        assert_eq!(
            graphics_heap_buffer_span(buf_start + 0x10_0000, 0x1000),
            Some((buf_start, buf_start + buf_len))
        );
        // Outside the 174 MiB buffer (in the leading 11 MiB): not in canonical buffer span.
        assert_eq!(graphics_heap_buffer_span(base + 0x1000, 0x1000), None);

        // Clean up global static state so parallel tests remain isolated.
        on_xmem_free(base, 0x00b0_0000 + buf_len);
        assert!(!in_graphics_heap(buf_start, 4096));
        assert_eq!(graphics_heap_buffer_span(buf_start, 4096), None);
    }

    #[test]
    fn residency_map_wsync_exclusion_and_interval_subtraction() {
        let mut map = ResidencyMap::<u32>::new();
        let mk = |start: usize, len: usize, class: ResidencyClass| ResidencyEntry {
            start,
            end: start + len,
            class,
            alloc: Suballoc {
                handle: 1,
                chunk_id: Some(0),
                offset: 0,
                size: len,
                bda: 0x2000_0000,
            },
            generation: 1,
            open_locks: 0,
            borrowed: false,
            copyback: None,
        };
        assert!(map.insert(mk(0x9_0001_0000, 0x2_0000, ResidencyClass::WcHeap)));
        assert!(map.insert(mk(0x9_0004_0000, 0x1_0000, ResidencyClass::BufObj)));
        assert!(map.insert(mk(0x0_0d4c_0000, 0x0ae0_0000, ResidencyClass::HeapFeed)));

        assert!(map.is_fully_covered(0x0_0d4c_0000, 0x0_0d4c_0000 + 0x0ae0_0000));
        assert!(map.is_fully_covered(0x0_0d50_0000, 0x0_0d60_0000));
        assert!(!map.is_fully_covered(0x9_0000_0000, 0x9_0006_0000));

        let ov = map.ranges_overlapping(0x9_0000_0000, 0x9_0006_0000);
        assert_eq!(ov, vec![(0x9_0001_0000, 0x9_0003_0000), (0x9_0004_0000, 0x9_0005_0000)]);
        // Subtracting resident ranges leaves ONLY non-resident host-fallback spans!
        let uncovered = subtract_intervals(0x9_0000_0000, 0x9_0006_0000, &ov);
        assert_eq!(
            uncovered,
            vec![
                (0x9_0000_0000, 0x9_0001_0000),
                (0x9_0003_0000, 0x9_0004_0000),
                (0x9_0005_0000, 0x9_0006_0000),
            ]
        );
    }

    #[test]
    fn vram_slab_mirror_cache_diffs_false_dirty_and_evicts_lru() {
        assert_eq!(DEFAULT_VRAM_MIRROR_MB, 1536);
        // `MIRROR_SHARDS * 2` total pages across `MIRROR_SHARDS` (64) shards -> 2 pages per shard.
        // Pages 0, `MIRROR_SHARDS`, `MIRROR_SHARDS * 2` all hash to the exact same shard!
        let cache = VramSlabMirrorCache::new(MIRROR_SHARDS * 2);
        let simple_diff = |a: &[u8], b: &[u8]| -> Vec<(usize, usize)> {
            let mut runs = Vec::new();
            let mut i = 0;
            while i < a.len() {
                if a[i] != b[i] {
                    let s = i;
                    while i < a.len() && a[i] != b[i] {
                        i += 1;
                    }
                    runs.push((s, i - s));
                } else {
                    i += 1;
                }
            }
            runs
        };

        let mut p0 = vec![0x11u8; 65_536];
        let p1 = vec![0x22u8; 65_536];
        let p2 = vec![0x33u8; 65_536];
        let off0 = 0usize;
        let off1 = MIRROR_SHARDS << 16;
        let off2 = (MIRROR_SHARDS * 2) << 16;
        assert_eq!(mirror_shard_idx(1, off0 >> 16), mirror_shard_idx(1, off1 >> 16));
        assert_eq!(mirror_shard_idx(1, off0 >> 16), mirror_shard_idx(1, off2 >> 16));

        // 1. First touch of page 0 -> Miss -> StageFull + seed mirror
        assert_eq!(cache.diff_or_seed(1, off0, &p0, simple_diff), MirrorDiffResult::StageFull);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.misses(), 1);

        // 2. False-dirty repeat of page 0 -> Hit -> Unchanged (0 bytes staged!)
        assert_eq!(cache.diff_or_seed(1, off0, &p0, simple_diff), MirrorDiffResult::Unchanged);
        assert_eq!(cache.false_dirty(), 1);
        assert_eq!(cache.bytes_saved(), 65_536);

        // 3. Sub-page 16-byte modification -> Hit -> ChangedRuns([(1024, 16)])
        p0[1024..1040].fill(0xAA);
        assert_eq!(
            cache.diff_or_seed(1, off0, &p0, simple_diff),
            MirrorDiffResult::ChangedRuns(vec![(1024, 16)])
        );
        // Immediate repeat sees updated mirror -> Unchanged!
        assert_eq!(cache.diff_or_seed(1, off0, &p0, simple_diff), MirrorDiffResult::Unchanged);

        // 4. Insert page 16 (same shard), touch page 0 (hot), then insert page 32 -> evicts page 16!
        assert_eq!(cache.diff_or_seed(1, off1, &p1, simple_diff), MirrorDiffResult::StageFull);
        assert_eq!(cache.diff_or_seed(1, off0, &p0, simple_diff), MirrorDiffResult::Unchanged);
        assert_eq!(cache.diff_or_seed(1, off2, &p2, simple_diff), MirrorDiffResult::StageFull);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.evictions(), 1);
        // Page 0 is still hot (Unchanged), page 16 was evicted (StageFull)
        assert_eq!(cache.diff_or_seed(1, off0, &p0, simple_diff), MirrorDiffResult::Unchanged);
        assert_eq!(cache.diff_or_seed(1, off1, &p1, simple_diff), MirrorDiffResult::StageFull);

        // 5. Range invalidation clears page 0
        cache.invalidate_range(1, off0, off0 + 65_536);
        assert_eq!(cache.diff_or_seed(1, off0, &p0, simple_diff), MirrorDiffResult::StageFull);
    }

    #[test]
    fn vram_slab_mirror_cache_diff_or_seed_into_zero_alloc_contract() {
        let cache = VramSlabMirrorCache::new(32);
        let mut runs = vec![(999usize, 1usize)];
        let mut page = vec![0x42u8; 65_536];

        // 1. Cold miss -> StageFull, clears stale `runs`, seeds mirror.
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page, &mut runs, |was, now, out| {
                changed_runs_fast_into(now, was, 64, out);
            }),
            MirrorDiffStatus::StageFull
        );
        assert!(runs.is_empty());

        // 2. Identical repeat -> Unchanged.
        runs.push((123, 4));
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page, &mut runs, |was, now, out| {
                changed_runs_fast_into(now, was, 64, out);
            }),
            MirrorDiffStatus::Unchanged
        );
        assert!(runs.is_empty());
        assert_eq!(cache.false_dirty(), 1);

        // 3. Partial mutation -> Changed with exact runs and updated mirror.
        page[512..528].fill(0x99);
        page[65_520..65_536].fill(0x77);
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page, &mut runs, |was, now, out| {
                changed_runs_fast_into(now, was, 64, out);
            }),
            MirrorDiffStatus::Changed
        );
        assert_eq!(runs, vec![(512, 16), (65_520, 16)]);

        // 4. Repeat after update -> Unchanged.
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page, &mut runs, |was, now, out| {
                changed_runs_fast_into(now, was, 64, out);
            }),
            MirrorDiffStatus::Unchanged
        );
        assert!(runs.is_empty());

        // 5. Length mismatch -> StageFull & re-seeds.
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page[..4096], &mut runs, |was, now, out| {
                changed_runs_fast_into(now, was, 64, out);
            }),
            MirrorDiffStatus::StageFull
        );
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page[..4096], &mut runs, |was, now, out| {
                changed_runs_fast_into(now, was, 64, out);
            }),
            MirrorDiffStatus::Unchanged
        );
    }

    #[test]
    fn vram_slab_mirror_diff_or_seed_into_unlocked_aba_and_multithreaded() {
        use std::sync::{Arc, Barrier};

        let cache = Arc::new(VramSlabMirrorCache::new(MIRROR_SHARDS * 16));
        let mut runs = Vec::new();
        let mut page = vec![0x31u8; 65_536];
        let diff_fn = |was: &[u8], now: &[u8], out: &mut Vec<(usize, usize)>| {
            changed_runs_fast_into(now, was, 64, out);
        };

        // Seed key (7, 0).
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page, &mut runs, diff_fn),
            MirrorDiffStatus::StageFull
        );

        // 1. Re-entrant `invalidate_range` from INSIDE `diff_fn` on the same shard/key:
        //    proves `shard_slot.mtx` is NOT held during `diff_fn` (would deadlock otherwise!)
        //    and prevents a stale `Unchanged` result.
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page, &mut runs, |was, now, out| {
                cache.invalidate_range(7, 0, 65_536);
                diff_fn(was, now, out);
            }),
            MirrorDiffStatus::StageFull
        );
        assert!(runs.is_empty());
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page, &mut runs, diff_fn),
            MirrorDiffStatus::Unchanged
        );

        // 2. Classic ABA on the exact same slot index: invalidate + re-seed with different bytes
        //    inside `diff_fn` while `now == was` -> version mismatch forces `StageFull`.
        let other_bytes = vec![0xA5u8; 65_536];
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page, &mut runs, |was, now, out| {
                cache.invalidate_range(7, 0, 65_536);
                cache.seed_page(7, 0, &other_bytes);
                diff_fn(was, now, out);
            }),
            MirrorDiffStatus::StageFull
        );
        assert!(runs.is_empty());
        // Mirror was re-seeded to `page` (not `other_bytes`).
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page, &mut runs, diff_fn),
            MirrorDiffStatus::Unchanged
        );

        // 3. Small change (<= 4 KiB) raced by concurrent `seed_page` -> clears `runs`, `StageFull`.
        page[128..192].fill(0x7E);
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page, &mut runs, |was, now, out| {
                diff_fn(was, now, out);
                assert!(!out.is_empty());
                cache.seed_page(7, 0, &other_bytes);
            }),
            MirrorDiffStatus::StageFull
        );
        assert!(runs.is_empty());
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page, &mut runs, diff_fn),
            MirrorDiffStatus::Unchanged
        );

        // 4. Large change (> 4 KiB, unlocked 64 KiB copy + O(1) Arc swap): uncontended + raced.
        page[8192..24_576].fill(0x5C);
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page, &mut runs, diff_fn),
            MirrorDiffStatus::Changed
        );
        assert_eq!(runs, vec![(8192, 16_384)]);
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page, &mut runs, diff_fn),
            MirrorDiffStatus::Unchanged
        );

        page[32_768..49_152].fill(0x9D);
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page, &mut runs, |was, now, out| {
                diff_fn(was, now, out);
                assert_eq!(out.as_slice(), &[(32_768, 16_384)]);
                cache.seed_page(7, 0, &other_bytes);
            }),
            MirrorDiffStatus::StageFull
        );
        assert!(runs.is_empty());
        assert_eq!(
            cache.diff_or_seed_into(7, 0, &page, &mut runs, diff_fn),
            MirrorDiffStatus::Unchanged
        );

        // 5. Multi-threaded stress test: 8 threads all colliding on the EXACT SAME shard!
        //    - 4 workers own exclusive pages in shard `s0` and verify bit-exact GPU reconstruction
        //      across unchanged, small (<= 4 KiB), and large (> 4 KiB) diffs.
        //    - 4 workers concurrently hammer shared hot keys in `s0` with diff, seed, and invalidate.
        let s0 = mirror_shard_idx(42, 0);
        for k in 0..8usize {
            assert_eq!(mirror_shard_idx(42, k * MIRROR_SHARDS), s0);
        }
        let barrier = Arc::new(Barrier::new(8));
        std::thread::scope(|scope| {
            // 4 exclusive-page exact-diff workers
            for tid in 0..4usize {
                let cache = Arc::clone(&cache);
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    let dst_off = (tid * MIRROR_SHARDS) << 16;
                    let mut guest = vec![(tid as u8).wrapping_mul(37).wrapping_add(1); 65_536];
                    let mut gpu_sim = vec![0u8; 65_536];
                    let mut local_runs = Vec::new();
                    barrier.wait();
                    for round in 0..120usize {
                        match round % 4 {
                            0 => {
                                // Unchanged repeat (except round 0 cold miss).
                            }
                            1 => {
                                // Small mutation (<= 4 KiB): exercises fast inline patch.
                                let at = (round * 257 + tid * 64) % 65_000;
                                guest[at..at + 96].fill((round ^ tid) as u8);
                            }
                            2 => {
                                // Large mutation (> 4 KiB): exercises unlocked copy + O(1) swap.
                                let at = (round * 128) % 48_000;
                                guest[at..at + 12_288].fill((round.wrapping_mul(13) ^ tid) as u8);
                            }
                            _ => {
                                // Scattered sub-page mutations across cache lines.
                                for k in 0..8usize {
                                    let pos = (k * 8192 + round * 17 + tid) % 65_536;
                                    guest[pos] = guest[pos].wrapping_add(1);
                                }
                            }
                        }
                        let st = cache.diff_or_seed_into(
                            42,
                            dst_off,
                            &guest,
                            &mut local_runs,
                            diff_fn,
                        );
                        match st {
                            MirrorDiffStatus::StageFull => {
                                assert!(local_runs.is_empty());
                                gpu_sim.copy_from_slice(&guest);
                            }
                            MirrorDiffStatus::Changed => {
                                assert!(!local_runs.is_empty());
                                for &(off, len) in &local_runs {
                                    gpu_sim[off..off + len].copy_from_slice(&guest[off..off + len]);
                                }
                            }
                            MirrorDiffStatus::Unchanged => {
                                assert!(local_runs.is_empty());
                            }
                        }
                        assert_eq!(
                            gpu_sim, guest,
                            "tid={tid} round={round} status={st:?} gpu_sim diverged from guest"
                        );
                    }
                });
            }

            // 4 contended-key ABA / invalidation / concurrent-diff workers in the same shard
            for tid in 4..8usize {
                let cache = Arc::clone(&cache);
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    let hot_a = (4 * MIRROR_SHARDS) << 16;
                    let hot_b = (5 * MIRROR_SHARDS) << 16;
                    let mut buf = vec![0u8; 65_536];
                    let mut local_runs = Vec::new();
                    barrier.wait();
                    for round in 0..160usize {
                        let off = if (round + tid) % 2 == 0 { hot_a } else { hot_b };
                        match (round + tid) % 5 {
                            0 => {
                                cache.invalidate_range(42, off, off + 65_536);
                            }
                            1 => {
                                buf.fill((round ^ tid) as u8);
                                cache.seed_page(42, off, &buf);
                            }
                            2 => {
                                // Small change on shared key (triggers strong_count > 1 COW path too).
                                buf[0..128].fill((round.wrapping_mul(7) ^ tid) as u8);
                                let _ = cache.diff_or_seed_into(
                                    42,
                                    off,
                                    &buf,
                                    &mut local_runs,
                                    diff_fn,
                                );
                            }
                            _ => {
                                // Large change on shared key.
                                buf[4096..20_480].fill((round.wrapping_mul(11) ^ tid) as u8);
                                let _ = cache.diff_or_seed_into(
                                    42,
                                    off,
                                    &buf,
                                    &mut local_runs,
                                    diff_fn,
                                );
                            }
                        }
                    }
                });
            }
        });

        // After all threads join, hot keys converge cleanly to Unchanged on re-seed.
        let final_page = vec![0x6Au8; 65_536];
        for k in [4usize, 5usize] {
            let off = (k * MIRROR_SHARDS) << 16;
            cache.seed_page(42, off, &final_page);
            assert_eq!(
                cache.diff_or_seed_into(42, off, &final_page, &mut runs, diff_fn),
                MirrorDiffStatus::Unchanged
            );
        }
    }

    #[test]
    fn vram_slab_mirror_diff_guest_matches_diff_or_seed_bit_exact() {
        assert_eq!(MIRROR_SHARDS, 64);
        let ref_cache = VramSlabMirrorCache::new(256);
        let fused_cache = VramSlabMirrorCache::new(256);

        let mut guest: Vec<u8> = (0..65_536usize)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 5)) & 0xFF) as u8)
            .collect();
        let mut now_buf = vec![0xEEu8; 65_536];
        let mut ref_runs = Vec::new();
        let mut fused_runs = Vec::new();
        let mut fallback_calls = 0usize;

        let diff_fn = |was: &[u8], now: &[u8], out: &mut Vec<(usize, usize)>| {
            changed_runs_fast_into(now, was, 64, out);
        };
        let sim_direct_diff = |src: &[u8], was: &[u8], out: &mut [u8]| -> Option<DirectDiffResult> {
            assert_eq!(src.len(), was.len());
            assert_eq!(was.len(), out.len());
            let mut i = 0usize;
            while i + 64 <= src.len() {
                if src[i..i + 64] != was[i..i + 64] {
                    out[i..].copy_from_slice(&src[i..]);
                    return Some(DirectDiffResult::ChangedFrom(i));
                }
                i += 64;
            }
            while i < src.len() {
                if src[i] != was[i] {
                    out[i..].copy_from_slice(&src[i..]);
                    return Some(DirectDiffResult::ChangedFrom(i));
                }
                i += 1;
            }
            Some(DirectDiffResult::Unchanged)
        };

        // 1. Cold miss: falls back to `read_fallback` and seeds both caches identically.
        let s_ref = ref_cache.diff_or_seed_into(11, 0, &guest, &mut ref_runs, diff_fn);
        let s_fused = fused_cache.diff_guest_or_seed_into_with(
            11,
            0,
            guest.len(),
            &mut now_buf,
            true,
            &mut fused_runs,
            |was, out| sim_direct_diff(&guest, was, out),
            |dst| {
                fallback_calls += 1;
                dst.copy_from_slice(&guest);
            },
            diff_fn,
        );
        assert_eq!(s_ref, MirrorDiffStatus::StageFull);
        assert_eq!(s_fused, MirrorDiffStatus::StageFull);
        assert_eq!(fallback_calls, 1);
        assert_eq!(now_buf, guest);

        // 2. Unchanged page: 0 writes to `now_buf`, 0 fallback reads, lock-free Unchanged!
        now_buf.fill(0xCC);
        let s_ref = ref_cache.diff_or_seed_into(11, 0, &guest, &mut ref_runs, diff_fn);
        let s_fused = fused_cache.diff_guest_or_seed_into_with(
            11,
            0,
            guest.len(),
            &mut now_buf,
            true,
            &mut fused_runs,
            |was, out| sim_direct_diff(&guest, was, out),
            |dst| {
                fallback_calls += 1;
                dst.copy_from_slice(&guest);
            },
            diff_fn,
        );
        assert_eq!(s_ref, MirrorDiffStatus::Unchanged);
        assert_eq!(s_fused, MirrorDiffStatus::Unchanged);
        assert_eq!(fallback_calls, 1);
        assert!(now_buf.iter().all(|&b| b == 0xCC));
        assert_eq!(fused_cache.false_dirty(), ref_cache.false_dirty());
        assert_eq!(fused_cache.bytes_saved(), ref_cache.bytes_saved());

        // 3. Mutations across 64B boundaries, coalescing gaps, and tail bytes:
        //    bit-exact identical runs AND mirror contents!
        let cases: &[&[(usize, usize)]] = &[
            &[(0, 1)],
            &[(63, 2)],
            &[(64, 16), (96, 16)],          // gap 16 <= 64 -> coalesced into one run
            &[(4096, 32), (4224, 12)],      // gap 96 > 64 -> two separate runs
            &[(32_777, 1), (65_535, 1)],    // mid-page + last byte
            &[(65_472, 64)],                // last 64B block
        ];
        for (case_i, edits) in cases.iter().enumerate() {
            for &(off, len) in *edits {
                for b in &mut guest[off..off + len] {
                    *b = b.wrapping_add((case_i as u8).wrapping_mul(17).wrapping_add(1));
                }
            }
            now_buf.fill(0xAA);
            let s_ref = ref_cache.diff_or_seed_into(11, 0, &guest, &mut ref_runs, diff_fn);
            let s_fused = fused_cache.diff_guest_or_seed_into_with(
                11,
                0,
                guest.len(),
                &mut now_buf,
                true,
                &mut fused_runs,
                |was, out| sim_direct_diff(&guest, was, out),
                |dst| {
                    fallback_calls += 1;
                    dst.copy_from_slice(&guest);
                },
                diff_fn,
            );
            assert_eq!(s_fused, s_ref, "case {case_i} status mismatch");
            assert_eq!(s_fused, MirrorDiffStatus::Changed, "case {case_i}");
            assert_eq!(fused_runs, ref_runs, "case {case_i} runs mismatch");
            assert_eq!(fallback_calls, 1, "case {case_i} should not use fallback");
            for &(off, len) in &fused_runs {
                assert_eq!(
                    &now_buf[off..off + len],
                    &guest[off..off + len],
                    "case {case_i} now_buf run mismatch at {off}..{}",
                    off + len
                );
            }
            // Immediate verification: updated mirror matches `guest` byte-for-byte!
            let v_ref = ref_cache.diff_or_seed_into(11, 0, &guest, &mut ref_runs, diff_fn);
            let v_fused = fused_cache.diff_or_seed_into(11, 0, &guest, &mut fused_runs, diff_fn);
            assert_eq!(v_ref, MirrorDiffStatus::Unchanged);
            assert_eq!(v_fused, MirrorDiffStatus::Unchanged);
        }

        // 4. Fault / None from direct_diff falls back cleanly to `read_fallback` + `diff_or_seed_into`.
        guest[1024..1040].fill(0x5B);
        let s_ref = ref_cache.diff_or_seed_into(11, 0, &guest, &mut ref_runs, diff_fn);
        let s_fused = fused_cache.diff_guest_or_seed_into_with(
            11,
            0,
            guest.len(),
            &mut now_buf,
            true,
            &mut fused_runs,
            |_was, _out| None,
            |dst| {
                fallback_calls += 1;
                dst.copy_from_slice(&guest);
            },
            diff_fn,
        );
        assert_eq!(s_fused, s_ref);
        assert_eq!(fused_runs, ref_runs);
        assert_eq!(fallback_calls, 2);

        // 5. Concurrent invalidation during unlocked direct_diff triggers full fallback (no stale Unchanged!).
        let s_raced = fused_cache.diff_guest_or_seed_into_with(
            11,
            0,
            guest.len(),
            &mut now_buf,
            true,
            &mut fused_runs,
            |was, out| {
                fused_cache.invalidate_range(11, 0, 65_536);
                sim_direct_diff(&guest, was, out)
            },
            |dst| {
                fallback_calls += 1;
                dst.copy_from_slice(&guest);
            },
            diff_fn,
        );
        assert_eq!(s_raced, MirrorDiffStatus::StageFull);
        assert_eq!(fallback_calls, 3);

        // 6. Exercise live `diff_guest_or_seed_into` (including single-pass mask diff on Windows).
        let live_cache = VramSlabMirrorCache::new(256);
        let mut live_runs = Vec::new();
        let mut live_now = vec![0xDDu8; 65_536];
        // SAFETY: `guest` is a live 64 KiB heap buffer valid for the call duration.
        let live_st0 = unsafe {
            live_cache.diff_guest_or_seed_into(
                99,
                0,
                guest.as_ptr() as usize,
                guest.len(),
                &mut live_now,
                true,
                true,
                &mut live_runs,
                |dst| dst.copy_from_slice(&guest),
                diff_fn,
            )
        };
        assert_eq!(live_st0, MirrorDiffStatus::StageFull);
        let live_st1 = unsafe {
            live_cache.diff_guest_or_seed_into(
                99,
                0,
                guest.as_ptr() as usize,
                guest.len(),
                &mut live_now,
                true,
                true,
                &mut live_runs,
                |dst| dst.copy_from_slice(&guest),
                diff_fn,
            )
        };
        assert_eq!(live_st1, MirrorDiffStatus::Unchanged);
        guest[12_345..12_360].fill(0xEF);
        live_now.fill(0xDD);
        let live_st2 = unsafe {
            live_cache.diff_guest_or_seed_into(
                99,
                0,
                guest.as_ptr() as usize,
                guest.len(),
                &mut live_now,
                true,
                true,
                &mut live_runs,
                |dst| dst.copy_from_slice(&guest),
                diff_fn,
            )
        };
        assert_eq!(live_st2, MirrorDiffStatus::Changed);
        #[cfg(all(windows, target_arch = "x86_64"))]
        assert_eq!(live_runs, vec![(12_288, 128)]);
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        assert_eq!(live_runs, vec![(12_345, 15)]);
        for &(off, len) in &live_runs {
            assert_eq!(&live_now[off..off + len], &guest[off..off + len]);
        }
        // Mirror is now 100% synced with `guest`: immediate repeat is Unchanged.
        let live_st3 = unsafe {
            live_cache.diff_guest_or_seed_into(
                99,
                0,
                guest.as_ptr() as usize,
                guest.len(),
                &mut live_now,
                true,
                true,
                &mut live_runs,
                |dst| dst.copy_from_slice(&guest),
                diff_fn,
            )
        };
        assert_eq!(live_st3, MirrorDiffStatus::Unchanged);

        // 7. Single-pass `DirectDiffResult::ChangedMask` path: leaves equal 64B blocks unwritten,
        //    never bridges stale gap bytes, and keeps mirror 100% bit-exact.
        let mask_cache = VramSlabMirrorCache::new(256);
        let mut mask_now = vec![0x77u8; 65_536];
        let mut mask_runs = Vec::new();
        let sim_mask_diff = |src: &[u8], was: &[u8], out: &mut [u8]| -> Option<DirectDiffResult> {
            let mut m = [0u64; 16];
            let mut any = false;
            for blk in 0..(src.len() >> 6) {
                let lo = blk << 6;
                let hi = lo + 64;
                if src[lo..hi] != was[lo..hi] {
                    out[lo..hi].copy_from_slice(&src[lo..hi]);
                    m[blk >> 6] |= 1u64 << (blk & 63);
                    any = true;
                }
            }
            Some(if any {
                DirectDiffResult::ChangedMask(m)
            } else {
                DirectDiffResult::Unchanged
            })
        };
        assert_eq!(
            mask_cache.diff_guest_or_seed_into_with(
                77,
                0,
                guest.len(),
                &mut mask_now,
                true,
                &mut mask_runs,
                |was, out| sim_mask_diff(&guest, was, out),
                |dst| dst.copy_from_slice(&guest),
                diff_fn,
            ),
            MirrorDiffStatus::StageFull
        );
        // Mutate blocks 0 and 2 (leaving block 1 unchanged as a 64B gap!) + word-boundary 63, 64.
        guest[10] ^= 0x11;
        guest[130] ^= 0x22;
        guest[63 * 64 + 5] ^= 0x33;
        guest[64 * 64 + 7] ^= 0x44;
        mask_now.fill(0x99); // poison sentinel to catch any stale-gap copy!
        assert_eq!(
            mask_cache.diff_guest_or_seed_into_with(
                77,
                0,
                guest.len(),
                &mut mask_now,
                true,
                &mut mask_runs,
                |was, out| sim_mask_diff(&guest, was, out),
                |dst| dst.copy_from_slice(&guest),
                diff_fn,
            ),
            MirrorDiffStatus::Changed
        );
        assert_eq!(mask_runs, vec![(0, 64), (128, 64), (63 * 64, 128)]);
        // Block 1 (64..128) was never written and never staged, and mirror stays bit-exact!
        assert!(mask_now[64..128].iter().all(|&b| b == 0x99));
        for &(off, len) in &mask_runs {
            assert_eq!(&mask_now[off..off + len], &guest[off..off + len]);
        }
        assert_eq!(
            mask_cache.diff_or_seed_into(77, 0, &guest, &mut mask_runs, diff_fn),
            MirrorDiffStatus::Unchanged
        );
    }

    #[test]
    fn vram_slab_mirror_avx2_diff_matches_scalar_bit_exact() {
        let mut a = vec![0x5Au8; 65_536];
        let mut b = a.clone();
        let mut fast = Vec::new();
        let mut scalar = Vec::new();

        // Identical
        changed_runs_fast_into(&a, &b, 64, &mut fast);
        changed_runs_scalar_into(&a, &b, 64, &mut scalar);
        assert_eq!(fast, scalar);
        assert!(fast.is_empty());

        // Single bytes at 0, 31, 32, 63, 64, 65, 65535 and unaligned runs across 64B boundaries
        for &pos in &[0usize, 31, 32, 63, 64, 65, 191, 192, 1023, 1024, 1088, 65_535] {
            a[pos] ^= 0xFF;
        }
        a[4090..4170].fill(0xAA);
        a[8192..8256].fill(0xCC);
        for gap in [0usize, 1, 16, 64, 256] {
            changed_runs_fast_into(&a, &b, gap, &mut fast);
            changed_runs_scalar_into(&a, &b, gap, &mut scalar);
            assert_eq!(fast, scalar, "mismatch for gap={gap}");
        }

        // Tail length not a multiple of 64
        let a_tail = &a[..137];
        let b_tail = &b[..137];
        changed_runs_fast_into(a_tail, b_tail, 16, &mut fast);
        changed_runs_scalar_into(a_tail, b_tail, 16, &mut scalar);
        assert_eq!(fast, scalar);

        // Entire 64 KiB different
        b.fill(0x00);
        a.fill(0xFF);
        changed_runs_fast_into(&a, &b, 64, &mut fast);
        changed_runs_scalar_into(&a, &b, 64, &mut scalar);
        assert_eq!(fast, scalar);
        assert_eq!(fast, vec![(0, 65_536)]);

        // diff_and_update round-trip (&self, populating `out_runs`)
        let cache = VramSlabMirrorCache::new(64);
        let mut out_runs = Vec::new();
        assert_eq!(cache.diff_and_update(7, 0, &b, &mut out_runs), MirrorDiffResult::StageFull);
        assert!(out_runs.is_empty());
        assert_eq!(cache.diff_and_update(7, 0, &b, &mut out_runs), MirrorDiffResult::Unchanged);
        assert!(out_runs.is_empty());
        b[128..140].fill(0x77);
        assert_eq!(
            cache.diff_and_update(7, 0, &b, &mut out_runs),
            MirrorDiffResult::ChangedRuns(vec![(128, 12)])
        );
        assert_eq!(out_runs, vec![(128, 12)]);
        assert_eq!(cache.diff_and_update(7, 0, &b, &mut out_runs), MirrorDiffResult::Unchanged);
        assert!(out_runs.is_empty());
    }

    #[test]
    fn vram_slab_mirror_sharded_concurrent_and_range_invalidation() {
        let cache = Arc::new(VramSlabMirrorCache::new(512));
        // 4 threads concurrently seeding, diffing, and updating disjoint pages across all 16 shards
        std::thread::scope(|scope| {
            for t in 0..4usize {
                let c = Arc::clone(&cache);
                scope.spawn(move || {
                    let mut out_runs = Vec::new();
                    let mut buf = vec![(0x10 + t) as u8; 65_536];
                    for p in 0..32usize {
                        let off = (t * 32 + p) << 16;
                        assert_eq!(
                            c.diff_and_update(42, off, &buf, &mut out_runs),
                            MirrorDiffResult::StageFull
                        );
                        assert_eq!(
                            c.diff_and_update(42, off, &buf, &mut out_runs),
                            MirrorDiffResult::Unchanged
                        );
                        buf[64..80].fill(0xEE);
                        assert_eq!(
                            c.diff_and_update(42, off, &buf, &mut out_runs),
                            MirrorDiffResult::ChangedRuns(vec![(64, 16)])
                        );
                        buf[64..80].fill((0x10 + t) as u8);
                        c.seed_page(42, off, &buf);
                        assert_eq!(
                            c.diff_and_update(42, off, &buf, &mut out_runs),
                            MirrorDiffResult::Unchanged
                        );
                    }
                });
            }
        });
        assert_eq!(cache.len(), 128);

        // Medium-span aligned invalidation (16 < 24 < 256 pages) clears pages [10..34)
        cache.invalidate_range(42, 10 << 16, 34 << 16);
        assert_eq!(cache.len(), 128 - 24);
        let mut out_runs = Vec::new();
        let probe = vec![0x10u8; 65_536];
        assert_eq!(
            cache.diff_and_update(42, 9 << 16, &probe, &mut out_runs),
            MirrorDiffResult::Unchanged
        );
        assert_eq!(
            cache.diff_and_update(42, 10 << 16, &probe, &mut out_runs),
            MirrorDiffResult::StageFull
        );

        // Wide-span aligned invalidation (>= 256 pages) clears all remaining pages on slab 42
        cache.invalidate_range(42, 0, 300 << 16);
        assert!(cache.is_empty());

        // Unaligned entry crossing a 64 KiB page boundary is still invalidated by a range
        // hitting only its trailing half in the next 64 KiB page.
        let unaligned_off = 0xF000usize;
        cache.seed_page(99, unaligned_off, &probe);
        assert_eq!(cache.len(), 1);
        cache.invalidate_range(99, 0x12000, 0x13000);
        assert!(cache.is_empty());
    }

    #[test]
    fn residency_map_overlaps_and_split_brain_guard_cover_all_boundary_cases() {
        let mut map = ResidencyMap::<u32>::new();
        let mk = |start: usize, len: usize, class: ResidencyClass, bda: u64| ResidencyEntry {
            start,
            end: start + len,
            class,
            alloc: Suballoc {
                handle: 1,
                chunk_id: Some(0),
                offset: 0,
                size: len,
                bda,
            },
            generation: 1,
            open_locks: 0,
            borrowed: false,
            copyback: None,
        };

        // Empty map never overlaps.
        assert!(!map.overlaps(0x2000_0000, 0x3000_0000));

        // Insert a WcHeap entry [0x2010_0000, 0x2020_0000) and a BufObj entry [0x2040_0000, 0x2050_0000)
        // inside a simulated 16 MiB HostImportRegion [0x2000_0000, 0x2100_0000).
        let region_lo = 0x2000_0000usize;
        let region_hi = 0x2100_0000usize;
        let wc_lo = 0x2010_0000usize;
        let wc_len = 0x0010_0000usize;
        let wc_hi = wc_lo + wc_len;
        let bo_lo = 0x2040_0000usize;
        let bo_len = 0x0010_0000usize;
        let bo_hi = bo_lo + bo_len;
        assert!(map.insert(mk(wc_lo, wc_len, ResidencyClass::WcHeap, 0xA000_0000)));
        assert!(map.insert(mk(bo_lo, bo_len, ResidencyClass::BufObj, 0xB000_0000)));

        // Degenerate / empty ranges never overlap.
        assert!(!map.overlaps(wc_lo, wc_lo));
        assert!(!map.overlaps(wc_hi, wc_lo));

        // Disjoint left (including exact touching), disjoint gap, and disjoint right.
        assert!(!map.overlaps(region_lo, wc_lo));
        assert!(!map.overlaps(wc_hi, bo_lo));
        assert!(!map.overlaps(bo_hi, region_hi));

        // Partial left overlap, partial right overlap, exact, contained, enclosing, multi-entry.
        assert!(map.overlaps(wc_lo - 0x1000, wc_lo + 1));
        assert!(map.overlaps(wc_hi - 1, wc_hi + 0x1000));
        assert!(map.overlaps(wc_lo, wc_hi));
        assert!(map.overlaps(wc_lo + 0x1000, wc_hi - 0x1000));
        assert!(map.overlaps(region_lo, region_hi));
        assert!(map.overlaps(wc_lo + 0x1000, bo_lo + 0x1000));

        // Removing both entries restores non-overlapping state for the enclosing region.
        assert!(map.remove_exact(wc_lo).is_some());
        assert!(map.overlaps(region_lo, region_hi));
        assert!(map.remove_exact(bo_lo).is_some());
        assert!(!map.overlaps(region_lo, region_hi));
    }

    #[test]
    fn promotable_reservation_overlap_and_residency_gen_bumps() {
        // Use a dedicated disjoint address window so parallel tests remain isolated.
        let alias_base = 0x6000_0000_0000usize;
        let alias_len = 0x0100_0000usize;
        let alias_end = alias_base + alias_len;

        let gfx_base = 0x6002_0000_0000usize;
        let gfx_len = 0x0100_0000usize;
        let gfx_end = gfx_base + gfx_len;

        let wc_base = 0x6004_0000_0000usize;
        let wc_len = 0x0100_0000usize;

        // 1. AliasPool registration bumps RESIDENCY_GEN and reports overlap across all boundary cases.
        let gen0 = residency_gen();
        on_xmem_virtual_alloc(
            alias_base,
            alias_len,
            XMEM_ALIAS_POOL.0,
            XMEM_ALIAS_POOL.1,
            XMEM_ALIAS_POOL.2,
        );
        let gen1 = residency_gen();
        assert!(gen1 > gen0, "AliasPool registration must bump RESIDENCY_GEN");

        assert!(!overlaps_promotable_reservation_with(alias_base, alias_base, true, false));
        assert!(!overlaps_promotable_reservation_with(alias_base - 0x1000, alias_base, true, false));
        assert!(!overlaps_promotable_reservation_with(alias_end, alias_end + 0x1000, true, false));
        assert!(overlaps_promotable_reservation_with(alias_base - 0x1000, alias_base + 1, true, false));
        assert!(overlaps_promotable_reservation_with(alias_end - 1, alias_end + 0x1000, true, false));
        assert!(overlaps_promotable_reservation_with(alias_base + 0x1000, alias_end - 0x1000, true, false));
        assert!(overlaps_promotable_reservation_with(alias_base - 0x1000, alias_end + 0x1000, true, false));
        assert!(!overlaps_promotable_reservation_with(alias_base, alias_end, false, false));
        if aliaspool_env_on() {
            assert!(overlaps_promotable_reservation(alias_base - 0x1000, alias_end + 0x1000));
            assert!(!overlaps_promotable_reservation(alias_end, alias_end + 0x1000));
        }

        // 2. GraphicsHeap registration bumps RESIDENCY_GEN; only blocks TLS caching when HeapFeed is enabled.
        let gen2 = residency_gen();
        register_graphics_heap(gfx_base, gfx_len);
        let gen3 = residency_gen();
        assert!(gen3 > gen2, "register_graphics_heap must bump RESIDENCY_GEN");

        assert!(overlaps_promotable_reservation_with(gfx_base - 0x1000, gfx_base + 0x1000, false, true));
        assert!(overlaps_promotable_reservation_with(gfx_base + 0x1000, gfx_end - 0x1000, false, true));
        assert!(overlaps_promotable_reservation_with(gfx_base - 0x1000, gfx_end + 0x1000, false, true));
        assert!(!overlaps_promotable_reservation_with(gfx_end, gfx_end + 0x1000, false, true));
        // When HeapFeed is disabled, graphics_heaps must not disable TLS caching for the 174 MiB MappedShadow.
        assert!(!overlaps_promotable_reservation_with(gfx_base, gfx_end, true, false));

        // 3. WcHeap registration bumps RESIDENCY_GEN so any stale TLS span is invalidated.
        let gen4 = residency_gen();
        on_xmem_virtual_alloc(
            wc_base,
            wc_len,
            XMEM_WC_HEAP.0,
            XMEM_WC_HEAP.1,
            XMEM_WC_HEAP.2,
        );
        let gen5 = residency_gen();
        assert!(gen5 > gen4, "WcHeap registration must bump RESIDENCY_GEN");

        // Clean up global reservations so parallel tests remain isolated.
        on_xmem_free(alias_base, alias_len);
        on_xmem_free(gfx_base, gfx_len);
        on_xmem_free(wc_base, wc_len);
        assert!(!overlaps_promotable_reservation_with(alias_base, alias_end, true, true));
        assert!(!overlaps_promotable_reservation_with(gfx_base, gfx_end, true, true));
    }

    #[test]
    fn heapfeed_queue_coalesces_touching_and_overlapping_last_writer_wins() {
        let mut q = HeapFeedQueue::new();
        assert!(q.is_empty());
        assert_eq!(q.len(), 0);
        assert_eq!(q.buffered_bytes(), 0);
        assert!(q.drain_coalesced().is_empty());

        // Unreadable guest pages via `push_with_reader` must roll back cleanly.
        assert!(!q.push_with_reader(0x100, 64, |_| false));
        assert!(q.is_empty());
        assert_eq!(q.buffered_bytes(), 0);

        // Zero-length writes are ignored.
        q.push(0x100, &[]);
        assert!(!q.push_with_reader(0x100, 0, |_| true));
        assert!(q.is_empty());

        // Overlapping + out-of-order offset writes:
        // seq 0: [100..108) = [1, 1, 1, 1, 1, 1, 1, 1]
        // seq 1: [104..112) = [2, 2, 2, 2, 2, 2, 2, 2]
        // seq 2: [96..106)  = [3, 3, 3, 3, 3, 3, 3, 3, 3, 3]  (earlier offset, LATER seq!)
        // seq 3: [112..116) = [4, 4, 4, 4]                    (exact touching right neighbor)
        // seq 4: [117..121) = [5, 5, 5, 5]                    (1-byte gap at 116 -> MUST NOT bridge!)
        // seq 5: [200..204) = [6, 6, 6, 6]                    (isolated disjoint span)
        q.push(100, &[1u8; 8]);
        q.push(104, &[2u8; 8]);
        assert!(q.push_with_reader(96, 10, |dst| {
            dst.fill(3u8);
            true
        }));
        q.push(112, &[4u8; 4]);
        q.push(117, &[5u8; 4]);
        q.push(200, &[6u8; 4]);
        assert_eq!(q.len(), 6);
        assert_eq!(q.buffered_bytes(), 8 + 8 + 10 + 4 + 4 + 4);

        let spans = q.drain_coalesced();
        assert!(q.is_empty());
        assert_eq!(q.buffered_bytes(), 0);
        assert_eq!(spans.len(), 3, "1-byte gap at 116 must keep spans strictly disjoint");

        // Span 0: [96..116) = 10x(3) + 6x(2) + 4x(4).
        // Specifically:
        //   96..106 -> 3 (seq 2 overwrote seq 0 [100..106] and seq 1 [104..106]!)
        //  106..112 -> 2 (seq 1 overwrote seq 0 [106..108])
        //  112..116 -> 4 (seq 3 touched 112)
        assert_eq!(spans[0].offset, 96);
        let mut expected0 = Vec::new();
        expected0.extend_from_slice(&[3u8; 10]);
        expected0.extend_from_slice(&[2u8; 6]);
        expected0.extend_from_slice(&[4u8; 4]);
        assert_eq!(spans[0].bytes, expected0);

        // Span 1: [117..121) = [5; 4] (gap byte 116 untouched -> GPU writes in gaps preserved!).
        assert_eq!(spans[1].offset, 117);
        assert_eq!(spans[1].bytes, vec![5u8; 4]);

        // Span 2: [200..204) = [6; 4].
        assert_eq!(spans[2].offset, 200);
        assert_eq!(spans[2].bytes, vec![6u8; 4]);

        // Verify strictly sorted, strictly disjoint output invariant across all spans.
        for pair in spans.windows(2) {
            assert!(pair[0].offset + pair[0].bytes.len() < pair[1].offset);
        }

        // Subsequent pushes after drain retain monotonic `next_seq`.
        q.push(50, &[0xAA; 4]);
        q.push(52, &[0xBB; 4]);
        let spans2 = q.drain_coalesced();
        assert_eq!(spans2.len(), 1);
        assert_eq!(spans2[0].offset, 50);
        assert_eq!(spans2[0].bytes, vec![0xAA, 0xAA, 0xBB, 0xBB, 0xBB, 0xBB]);
    }

    #[test]
    fn heapfeed_cards_own_heap4_vs_heap5_and_layer_wrote_filtering() {
        // Simulate 174 MiB graphics heap [0x0d4c_0000, 0x182c_0000) with:
        //   Frame Heap 4 (strictly GPU-only for ALL events): [0x1000_0000, 0x1040_0000)
        //   Frame Heap 5 (GPU-only except explicit InstanceLists): [0x1040_0000, 0x1080_0000)
        let h4 = vec![(0x1000_0000usize, 0x1040_0000usize)];
        let h5 = vec![(0x1040_0000usize, 0x1080_0000usize)];
        let h45 = merge_intervals(&[h4[0], h5[0]]);
        assert_eq!(h45, vec![(0x1000_0000, 0x1080_0000)]);

        // A broad write spanning before heap4, across heap4 & heap5, and past heap5:
        let from = 0x0ff0_0000usize;
        let to = 0x1090_0000usize;

        // Every non-InstanceLists event (including WriteBack, Flip, Material, RecordPool,
        // TransientKick, and Layer / `layer_wrote`) MUST exclude BOTH heap4 and heap5!
        for event in [
            HeapFeedEvent::WriteBack,
            HeapFeedEvent::Flip,
            HeapFeedEvent::TransientRelease,
            HeapFeedEvent::TransientKick,
            HeapFeedEvent::TransientRetired,
            HeapFeedEvent::Material,
            HeapFeedEvent::RecordPool,
            HeapFeedEvent::Layer,
        ] {
            let pieces = heapfeed_filter_pieces(from, to, event, &h4, &h45);
            assert_eq!(
                pieces,
                vec![(0x0ff0_0000, 0x1000_0000), (0x1080_0000, 0x1090_0000)],
                "event {event:?} must exclude both heap4 and heap5"
            );
            // A `layer_wrote` or regular write completely inside heap5 produces 0 pieces.
            assert!(
                heapfeed_filter_pieces(0x1050_0000, 0x1060_0000, event, &h4, &h45).is_empty(),
                "event {event:?} inside heap5 must be dropped"
            );
            // Inside heap4 produces 0 pieces.
            assert!(
                heapfeed_filter_pieces(0x1010_0000, 0x1020_0000, event, &h4, &h45).is_empty(),
                "event {event:?} inside heap4 must be dropped"
            );
        }

        // `HeapFeedEvent::InstanceLists` from `frameheap_view_finish_fill_items` MUST upload
        // into heap5 while STILL excluding heap4!
        let il_broad = heapfeed_filter_pieces(from, to, HeapFeedEvent::InstanceLists, &h4, &h45);
        assert_eq!(
            il_broad,
            vec![(0x0ff0_0000, 0x1000_0000), (0x1040_0000, 0x1090_0000)]
        );
        let il_in_h5 = heapfeed_filter_pieces(
            0x1050_0000,
            0x1060_0000,
            HeapFeedEvent::InstanceLists,
            &h4,
            &h45,
        );
        assert_eq!(il_in_h5, vec![(0x1050_0000, 0x1060_0000)]);
        assert!(
            heapfeed_filter_pieces(0x1010_0000, 0x1020_0000, HeapFeedEvent::InstanceLists, &h4, &h45)
                .is_empty(),
            "InstanceLists must still never overwrite GPU-owned heap4"
        );

        // Verify `heapfeed_set_cards_own` merges unsorted/overlapping slices safely, then restore.
        let _cards_lock = CARDS_OWN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        heapfeed_set_cards_own(
            &[(0x1020_0000, 0x1040_0000), (0x1000_0000, 0x1025_0000)],
            &[(0x1040_0000, 0x1080_0000)],
        );
        {
            let guard = HEAPFEED_CARDS_OWN.read().unwrap();
            assert_eq!(guard.heap4, vec![(0x1000_0000, 0x1040_0000)]);
            assert_eq!(guard.heap4_and_5, vec![(0x1000_0000, 0x1080_0000)]);
        }
        heapfeed_set_cards_own(&[], &[]);
    }

    #[test]
    fn heapfeed_layer_wrote_and_fed_reads_ordering_contract() {
        // Guard restoring global HeapFeed test atomics even on assertion panic.
        struct ResetGuard;
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                HEAPFEED_END.store(0, Ordering::Release);
                HEAPFEED_START.store(0, Ordering::Release);
                HEAPFEED_CAPTURE_END.store(0, Ordering::Release);
                HEAPFEED_CAPTURE_START.store(0, Ordering::Release);
                HEAPFEED_VRAM_BYTES.store(0, Ordering::Release);
                HEAPFEED_PENDING.store(false, Ordering::Release);
                HEAPFEED_FLUSHING.store(0, Ordering::Release);
            }
        }
        let _guard = ResetGuard;

        let hf_start = 0x0d4c_0000usize;
        let hf_len = 174usize << 20;
        let hf_end = hf_start + hf_len; // 0x182c_0000

        // Inactive initially.
        HEAPFEED_END.store(0, Ordering::Release);
        HEAPFEED_START.store(0, Ordering::Release);
        HEAPFEED_CAPTURE_END.store(0, Ordering::Release);
        HEAPFEED_CAPTURE_START.store(0, Ordering::Release);
        assert_eq!(heapfeed_span(), None);
        assert_eq!(heapfeed_capture_span(), None);
        assert!(!heapfeed_holds(hf_start, 64));
        assert!(!heapfeed_overlaps(hf_start, 64));
        assert!(!heapfeed_has_pending());
        // Calling `heapfeed_layer_wrote` while inactive is a safe lock-free no-op.
        heapfeed_layer_wrote(hf_start, 4096);

        // Capture span is visible BEFORE active span (`aux_memory_dir` publish-window protection)
        // and bumps `HEAPFEED_EPOCH` if `on_host_memory_freeing` overlaps it mid-init.
        HEAPFEED_CAPTURE_START.store(hf_start, Ordering::Release);
        HEAPFEED_CAPTURE_END.store(hf_end, Ordering::Release);
        assert_eq!(heapfeed_capture_span(), Some((hf_start, hf_end)));
        assert_eq!(heapfeed_span(), None);
        let ep0 = HEAPFEED_EPOCH.load(Ordering::Acquire);
        on_host_memory_freeing(hf_start + 0x10_0000, 0x1000);
        assert_ne!(
            HEAPFEED_EPOCH.load(Ordering::Acquire),
            ep0,
            "overlapping free during HeapFeed capture must bump HEAPFEED_EPOCH"
        );

        // Publish active HeapFeed span and verify lock-free `holds` / `overlaps` boundaries.
        HEAPFEED_START.store(hf_start, Ordering::Release);
        HEAPFEED_END.store(hf_end, Ordering::Release);
        HEAPFEED_VRAM_BYTES.store(hf_len, Ordering::Release);
        assert_eq!(heapfeed_span(), Some((hf_start, hf_end)));
        assert_eq!(heapfeed_vram_bytes(), hf_len);

        assert!(heapfeed_holds(hf_start, hf_len));
        assert!(heapfeed_holds(hf_start + 0x1000, 4096));
        assert!(!heapfeed_holds(hf_start - 1, 2));
        assert!(!heapfeed_holds(hf_end - 1, 2));
        assert!(!heapfeed_holds(hf_end, 1));
        assert!(!heapfeed_holds(usize::MAX - 4, 16));

        assert!(!heapfeed_overlaps(hf_start, 0));
        assert!(!heapfeed_overlaps(hf_start - 0x1000, 0x1000));
        assert!(!heapfeed_overlaps(hf_end, 0x1000));
        assert!(heapfeed_overlaps(hf_start - 0x1000, 0x1001));
        assert!(heapfeed_overlaps(hf_end - 1, 0x1000));
        assert!(heapfeed_overlaps(hf_start - 0x10_0000, hf_len + 0x20_0000));

        // Verify `fed_reads` flush-ordering race closure:
        // When `HEAPFEED_PENDING` is cleared during a flush drain while `HEAPFEED_FLUSHING > 0`,
        // `heapfeed_has_pending()` MUST stay `true` until staging into `SlabUploadQueue` completes!
        HEAPFEED_PENDING.store(true, Ordering::Release);
        assert!(heapfeed_has_pending());
        HEAPFEED_FLUSHING.fetch_add(1, Ordering::SeqCst);
        HEAPFEED_PENDING.store(false, Ordering::SeqCst);
        assert!(
            heapfeed_has_pending(),
            "concurrent submit thread must still wait for in-flight HeapFeed flush before reading VRAM"
        );
        HEAPFEED_FLUSHING.fetch_sub(1, Ordering::SeqCst);
        assert!(!heapfeed_has_pending());

        // Verify `fed_reads` telemetry counter increments cleanly.
        let fr0 = telemetry_snapshot().hf_fed_reads;
        heapfeed_note_fed_read();
        heapfeed_note_fed_read();
        assert_eq!(telemetry_snapshot().hf_fed_reads, fr0 + 2);
    }

    #[test]
    fn heapfeed_wsync_exclusion_full_and_partial_overlap_with_budget_math() {
        // Exact GTA 6 geometry:
        //   185 MiB reservation: [0x0c9c_0000, 0x182c_0000)
        //   174 MiB HeapFeed:    [0x0d4c_0000, 0x182c_0000)
        //   11 MiB sibling head: [0x0c9c_0000, 0x0d4c_0000)
        let resv_lo = 0x0c9c_0000usize;
        let hf_lo = 0x0d4c_0000usize;
        let hf_len = 174usize << 20;
        let hf_hi = hf_lo + hf_len; // 0x182c_0000

        let mut map: ResidencyMap<u32> = ResidencyMap::new();
        assert!(map.insert(ResidencyEntry {
            start: hf_lo,
            end: hf_hi,
            class: ResidencyClass::HeapFeed,
            alloc: Suballoc {
                handle: 42,
                chunk_id: None,
                offset: 0,
                size: hf_len,
                bda: 0x4_0000_0000,
            },
            generation: 1,
            open_locks: 0,
            borrowed: false,
            copyback: None,
        }));

        // 1. Full containment inside HeapFeed -> 100% skipped by `wsync`.
        assert!(map.is_fully_covered(hf_lo, hf_hi));
        assert!(map.is_fully_covered(hf_lo + 0x10_0000, hf_lo + 0x20_0000));
        let ov_full = map.ranges_overlapping(hf_lo, hf_hi);
        assert!(subtract_intervals(hf_lo, hf_hi, &ov_full).is_empty());

        // 2. Partial overlap: 185 MiB enclosing shadow leaves ONLY the 11 MiB non-heap prefix!
        assert!(!map.is_fully_covered(resv_lo, hf_hi));
        let ov_resv = map.ranges_overlapping(resv_lo, hf_hi);
        assert_eq!(ov_resv, vec![(hf_lo, hf_hi)]);
        assert_eq!(
            subtract_intervals(resv_lo, hf_hi, &ov_resv),
            vec![(resv_lo, hf_lo)]
        );

        // 3. Partial overlap: 6 MiB WideShadow straddling HeapFeed start [0x0d40_0000, 0x0da0_0000).
        let ws_lo = 0x0d40_0000usize;
        let ws_hi = 0x0da0_0000usize;
        let ov_ws = map.ranges_overlapping(ws_lo, ws_hi);
        assert_eq!(ov_ws, vec![(hf_lo, ws_hi)]);
        assert_eq!(
            subtract_intervals(ws_lo, ws_hi, &ov_ws),
            vec![(ws_lo, hf_lo)]
        );

        // 4. Step 1 `watch` 64 KiB page clipping:
        //    - Aligned HeapFeed span clips all 2784 64 KiB pages out of the 185 MiB reservation.
        assert_eq!(
            subtract_full_64k_pages_in_span(resv_lo, hf_hi, (hf_lo, hf_hi)),
            vec![(resv_lo, hf_lo)]
        );
        //    - Unaligned span preserves partial leading/trailing boundary pages while stripping
        //      only full interior 64 KiB pages [0x0d4d_0000, 0x0d50_0000).
        assert_eq!(
            subtract_full_64k_pages_in_span(
                0x0d4c_0000,
                0x0d51_0000,
                (0x0d4c_1000, 0x0d50_2000),
            ),
            vec![(0x0d4c_0000, 0x0d4d_0000), (0x0d50_0000, 0x0d51_0000)]
        );

        // 5. 8 GiB RTX 3070 Ti memory budget safety:
        //    Launcher: VICTORY_VK_VRAM_SLAB_MB=1280, RT card pages=192 -> 1088 MiB slab cap,
        //    hard budget = 5600 MiB. Dedicated 174 MiB HeapFeed + 215 MiB WcHeap + 55 MiB BufObj
        //    + 1 MiB CopyBack + 3500 MiB textures must fit cleanly and keep legacy slabs net-zero!
        let launcher_slab_cap = (1280usize - 192) << 20; // 1088 MiB
        let hard_budget = DEFAULT_VRAM_BUDGET_MB << 20; // 5600 MiB
        let mut sub: VramSuballocator<u32> =
            VramSuballocator::new(DEFAULT_VRAM_CHUNK_MB << 20, launcher_slab_cap, hard_budget);
        let mut next_h = 1u32;
        let tex_and_legacy_vram = 3500usize << 20;

        // Allocate dedicated 174 MiB HeapFeed buffer.
        let hf_alloc = sub
            .allocate(hf_len, 65_536, 0, tex_and_legacy_vram, |bytes| {
                let h = next_h;
                next_h += 1;
                Some((h, 0x4_0000_0000 + (bytes as u64)))
            })
            .expect("174 MiB HeapFeed must fit within 8 GiB RTX 3070 Ti budget");
        assert!(hf_alloc.chunk_id.is_none(), "174 MiB HeapFeed uses dedicated buffer");
        assert_eq!(hf_alloc.size, hf_len);

        // Allocate 215 MiB WcHeap + 55 MiB BufObj + 1 MiB CopyBack alongside HeapFeed.
        for sz in [64 << 20, 64 << 20, 64 << 20, 23 << 20, 55 << 20, 1 << 20] {
            assert!(
                sub.allocate(sz, 65_536, 0, tex_and_legacy_vram, |_| {
                    let h = next_h;
                    next_h += 1;
                    Some((h, 0x5_0000_0000 + u64::from(h) * (64 << 20)))
                })
                .is_some(),
                "WcHeap/BufObj/CopyBack must fit alongside 174 MiB HeapFeed"
            );
        }
        assert!(sub.total_vram_bytes() <= launcher_slab_cap);
        assert!(tex_and_legacy_vram + sub.total_vram_bytes() <= hard_budget);
        assert_eq!(sub.budget_rejects(), 0);

        // Legacy VRAM slab cap drops by exact HeapFeed allocation (1088 -> 914 MiB), staying
        // net-zero when HeapFeed=1 and bit-for-bit identical (1088 MiB) when HeapFeed=0!
        assert_eq!(
            effective_legacy_vram_slab_cap(launcher_slab_cap, hf_alloc.size),
            914usize << 20
        );
        assert_eq!(
            effective_legacy_vram_slab_cap(launcher_slab_cap, 0),
            launcher_slab_cap
        );
    }

    static CARDS_OWN_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn heapfeed_gap_bridging_respects_cards_own_read_failure_budget_and_lww() {
        let heap_start = 0x0d4c_0000usize;
        // Simulated committed guest heap RAM (64 KiB) filled with deterministic pattern.
        let guest_ram: Vec<u8> = (0..65_536usize)
            .map(|i| ((i.wrapping_mul(29) ^ (i >> 3) ^ 0x5A) & 0xFF) as u8)
            .collect();

        // Strictly GPU-owned `cards_own.heap4_and_5` window at heap-rel [0x2000, 0x2400).
        // Gap bridging MUST NEVER touch or bridge ANY byte overlapping this window!
        let cards_own_h45 = vec![(heap_start + 0x2000, heap_start + 0x2400)];

        let mut q = HeapFeedQueue::new();
        // 1. Overlapping + out-of-order writes at [0x0100..0x0140) + 64B gap [0x0140..0x0180)
        //    + write at [0x0180..0x01C0) -> bridges into ONE span [0x0100..0x01C0) with exact
        //    last-writer-wins bytes and exact `guest_ram` gap bytes!
        q.push(0x0100, &[0x11u8; 48]);
        q.push(0x0120, &[0x22u8; 32]); // overlaps [0x0120..0x0130), extends to 0x0140
        q.push(0x0108, &[0x33u8; 16]); // later seq overwriting [0x0108..0x0118)
        q.push(0x0180, &[0x44u8; 64]); // 64B gap [0x0140..0x0180) -> MUST bridge!

        // 2. Gap overlapping `cards_own.heap4_and_5`:
        //    - Write right before heap4/5: [0x1FC0..0x2000)
        //    - Write right after  heap4/5: [0x2400..0x2440) (gap = 1024B <= 2048B, INSIDE cards_own!)
        //    - Write starting 1 byte into cards_own gap: [0x1F80..0x1FC0) vs [0x2000..0x2400)
        //      (actually [0x1FC0..0x2000) -> [0x2001..0x2041) has gap [0x2000..0x2001) overlapping cards_own!)
        q.push(0x1FC0, &[0x55u8; 64]);
        q.push(0x2400, &[0x66u8; 64]);

        // 3. Gap with unreadable guest page (`read_gap` returns `false`):
        //    [0x4000..0x4040) and [0x4080..0x40C0) (gap [0x4040..0x4080) fails read_gap -> split cleanly!)
        //    Followed by [0x4100..0x4140) (gap [0x40C0..0x4100) succeeds -> bridges with [0x4080..0x40C0)!)
        q.push(0x4000, &[0x77u8; 64]);
        q.push(0x4080, &[0x88u8; 64]);
        q.push(0x4100, &[0x99u8; 64]);

        // 4. Gap > max_gap (2049B > 2048B): [0x6000..0x6040) and [0x6841..0x6881) -> MUST NOT bridge!
        q.push(0x6000, &[0xAAu8; 64]);
        q.push(0x6841, &[0xBBu8; 64]);

        let mut writes = Vec::new();
        let mut data = Vec::new();
        let mut spans = Vec::new();
        let mut flat = Vec::new();
        q.swap_raw(&mut writes, &mut data);
        assert!(q.is_empty());

        let mut gap_reads: Vec<(usize, usize)> = Vec::new();
        HeapFeedQueue::coalesce_raw_into(
            &mut writes,
            &data,
            heap_start,
            &cards_own_h45,
            HEAPFEED_DEFAULT_COALESCE_GAP,
            HEAPFEED_MAX_SPAN_BYTES,
            HEAPFEED_MAX_BRIDGED_GAP_BYTES,
            &mut spans,
            &mut flat,
            |rel_off, dst| {
                // Assert `read_gap` is NEVER called for any byte inside `cards_own_h45`!
                assert!(
                    !intersects_sorted(
                        heap_start + rel_off,
                        heap_start + rel_off + dst.len(),
                        &cards_own_h45
                    ),
                    "coalesce_raw_into must NEVER attempt to read a cards_own gap ({rel_off:#x}..{:#x})",
                    rel_off + dst.len()
                );
                gap_reads.push((rel_off, dst.len()));
                // Simulate unreadable page at [0x4040..0x4080).
                if rel_off == 0x4040 {
                    dst.fill(0xFE); // dirty scratch to verify rollback!
                    return false;
                }
                dst.copy_from_slice(&guest_ram[rel_off..rel_off + dst.len()]);
                true
            },
        );

        // Expected 7 disjoint spans:
        //  0: [0x0100..0x01C0) len 0xC0 (merged overlaps + bridged 64B gap [0x0140..0x0180))
        //  1: [0x1FC0..0x2000) len 0x40 (stopped before cards_own!)
        //  2: [0x2400..0x2440) len 0x40 (NOT bridged across cards_own!)
        //  3: [0x4000..0x4040) len 0x40 (split cleanly on read_gap == false!)
        //  4: [0x4080..0x4140) len 0xC0 (bridged readable gap [0x40C0..0x4100)!)
        //  5: [0x6000..0x6040) len 0x40 (gap 2049B > 2048B -> not bridged)
        //  6: [0x6841..0x6881) len 0x40
        assert_eq!(spans.len(), 7, "unexpected spans: {spans:?}");
        assert_eq!(spans[0].0, 0x0100);
        assert_eq!(spans[0].2, 0x00C0);
        let s0 = &flat[spans[0].1..spans[0].1 + spans[0].2];
        assert_eq!(&s0[0x00..0x08], &[0x11u8; 8]);
        assert_eq!(&s0[0x08..0x18], &[0x33u8; 16]); // LWW: seq 2 overwrote seq 0!
        assert_eq!(&s0[0x18..0x20], &[0x11u8; 8]);
        assert_eq!(&s0[0x20..0x40], &[0x22u8; 32]); // LWW: seq 1 overwrote [0x20..0x30)
        assert_eq!(&s0[0x40..0x80], &guest_ram[0x0140..0x0180]); // exact bridged gap bytes
        assert_eq!(&s0[0x80..0xC0], &[0x44u8; 64]);

        assert_eq!((spans[1].0, spans[1].2), (0x1FC0, 64));
        assert_eq!(&flat[spans[1].1..spans[1].1 + 64], &[0x55u8; 64]);
        assert_eq!((spans[2].0, spans[2].2), (0x2400, 64));
        assert_eq!(&flat[spans[2].1..spans[2].1 + 64], &[0x66u8; 64]);

        // Unreadable gap at 0x4040 rolled back with zero corruption of span 3 or span 4.
        assert_eq!((spans[3].0, spans[3].2), (0x4000, 64));
        assert_eq!(&flat[spans[3].1..spans[3].1 + 64], &[0x77u8; 64]);
        assert_eq!((spans[4].0, spans[4].2), (0x4080, 0xC0));
        let s4 = &flat[spans[4].1..spans[4].1 + spans[4].2];
        assert_eq!(&s4[0x00..0x40], &[0x88u8; 64]);
        assert_eq!(&s4[0x40..0x80], &guest_ram[0x40C0..0x4100]);
        assert_eq!(&s4[0x80..0xC0], &[0x99u8; 64]);

        assert_eq!((spans[5].0, spans[5].2), (0x6000, 64));
        assert_eq!((spans[6].0, spans[6].2), (0x6841, 64));

        // Verify `max_span` cap and `max_bridged_gap` (75% large-gap cap + 25% <= 64B reserve):
        // max_bridged_gap = 400 -> large_gap_budget = 300, narrow <= 64B allowed up to 400!
        let mut q2 = HeapFeedQueue::new();
        q2.push(0, &[1u8; 32]);
        q2.push(32 + 200, &[2u8; 32]); // large gap 200 <= 300 -> bridged (total=200)
        q2.push(264 + 150, &[3u8; 32]); // large gap 150 -> 200+150=350 > 300 -> NOT bridged!
        q2.push(446 + 64, &[4u8; 32]); // narrow gap 64 -> 200+64=264 <= 400 -> bridged (total=264)
        q2.push(542 + 64, &[5u8; 32]); // narrow gap 64 -> 264+64=328 <= 400 -> bridged (total=328)
        q2.push(638 + 64, &[6u8; 32]); // narrow gap 64 -> 328+64=392 <= 400 -> bridged (total=392)
        q2.push(734 + 64, &[7u8; 32]); // narrow gap 64 -> 392+64=456 > 400 -> NOT bridged!
        q2.swap_raw(&mut writes, &mut data);
        HeapFeedQueue::coalesce_raw_into(
            &mut writes,
            &data,
            heap_start,
            &[],
            2048,
            4096,
            400,
            &mut spans,
            &mut flat,
            |rel_off, dst| {
                dst.copy_from_slice(&guest_ram[rel_off..rel_off + dst.len()]);
                true
            },
        );
        assert_eq!(spans.len(), 3, "expected 3 spans under 75%/25% bridged-gap budget: {spans:?}");
        assert_eq!((spans[0].0, spans[0].2), (0, 264)); // bridged 200B
        assert_eq!((spans[1].0, spans[1].2), (414, 734 - 414)); // bridged 3x64B narrow gaps (414..734)!
        assert_eq!((spans[2].0, spans[2].2), (798, 32)); // over 400B total cap -> split!

        // Verify `max_span` splits bridged/touching chains cleanly without breaking disjointness.
        let mut q3 = HeapFeedQueue::new();
        q3.push(0, &[1u8; 128]);
        q3.push(192, &[2u8; 128]); // 64B gap -> 0..320 > max_span(256) -> MUST NOT bridge!
        q3.push(320, &[3u8; 128]); // touching [192..320) -> 192..448 = 256 <= max_span(256) -> merge!
        q3.push(448, &[4u8; 64]); // touching [192..448) -> 192..512 = 320 > max_span(256) -> split!
        q3.swap_raw(&mut writes, &mut data);
        HeapFeedQueue::coalesce_raw_into(
            &mut writes,
            &data,
            heap_start,
            &[],
            2048,
            256,
            4096,
            &mut spans,
            &mut flat,
            |rel_off, dst| {
                dst.copy_from_slice(&guest_ram[rel_off..rel_off + dst.len()]);
                true
            },
        );
        assert_eq!(spans.len(), 3, "max_span=256 split mismatch: {spans:?}");
        assert_eq!((spans[0].0, spans[0].2), (0, 128));
        assert_eq!((spans[1].0, spans[1].2), (192, 256));
        assert_eq!((spans[2].0, spans[2].2), (448, 64));

        // Verify 1-byte overlap on left/right edge of `cards_own_h45` blocks bridging too!
        let mut q4 = HeapFeedQueue::new();
        q4.push(0x1F80, &[1u8; 64]); // ends at 0x1FC0
        q4.push(0x2001, &[2u8; 64]); // gap [0x1FC0..0x2001) overlaps cards_own [0x2000..0x2400) by 1B!
        q4.swap_raw(&mut writes, &mut data);
        HeapFeedQueue::coalesce_raw_into(
            &mut writes,
            &data,
            heap_start,
            &cards_own_h45,
            2048,
            HEAPFEED_MAX_SPAN_BYTES,
            HEAPFEED_MAX_BRIDGED_GAP_BYTES,
            &mut spans,
            &mut flat,
            |_, _| panic!("must never read gap overlapping cards_own by 1 byte"),
        );
        assert_eq!(spans.len(), 2);
    }

    #[test]
    fn heapfeed_zero_alloc_filter_and_seqlock_cards_own_fast_path() {
        let h4 = vec![(0x1000_0000usize, 0x1040_0000usize)];
        let h5 = vec![(0x1040_0000usize, 0x1080_0000usize)];
        let h45 = merge_intervals(&[h4[0], h5[0]]);

        // 1. Empty exclusions -> stack `Single` (zero Vec allocation).
        assert_eq!(
            subtract_intervals_fast(0x0d50_0000, 0x0d50_0040, &[]),
            FilteredPieces::Single([(0x0d50_0000, 0x0d50_0040)])
        );
        // 2. Non-overlapping -> stack `Single` (zero Vec allocation).
        assert_eq!(
            heapfeed_filter_pieces_fast(
                0x0d50_0000,
                0x0d50_0040,
                HeapFeedEvent::RecordPool,
                &h4,
                &h45,
            ),
            FilteredPieces::Single([(0x0d50_0000, 0x0d50_0040)])
        );
        // 3. Left-clipped or right-clipped yielding 1 piece -> stack `Single`!
        assert_eq!(
            heapfeed_filter_pieces_fast(
                0x0ff0_0000,
                0x1020_0000,
                HeapFeedEvent::WriteBack,
                &h4,
                &h45,
            ),
            FilteredPieces::Single([(0x0ff0_0000, 0x1000_0000)])
        );
        assert_eq!(
            heapfeed_filter_pieces_fast(
                0x1060_0000,
                0x1090_0000,
                HeapFeedEvent::WriteBack,
                &h4,
                &h45,
            ),
            FilteredPieces::Single([(0x1080_0000, 0x1090_0000)])
        );
        // 4. Fully covered -> stack `Empty`!
        assert_eq!(
            heapfeed_filter_pieces_fast(
                0x1050_0000,
                0x1060_0000,
                HeapFeedEvent::Layer,
                &h4,
                &h45,
            ),
            FilteredPieces::Empty
        );
        // 5. `InstanceLists` inside heap5 -> stack `Single` (disjoint from heap4)!
        assert_eq!(
            heapfeed_filter_pieces_fast(
                0x1050_0000,
                0x1060_0000,
                HeapFeedEvent::InstanceLists,
                &h4,
                &h45,
            ),
            FilteredPieces::Single([(0x1050_0000, 0x1060_0000)])
        );
        // 6. Split across excluded middle -> `Many(Vec)` matching `subtract_intervals`.
        assert_eq!(
            heapfeed_filter_pieces_fast(
                0x0ff0_0000,
                0x1090_0000,
                HeapFeedEvent::Material,
                &h4,
                &h45,
            ),
            FilteredPieces::Many(vec![(0x0ff0_0000, 0x1000_0000), (0x1080_0000, 0x1090_0000)])
        );

        // 7. Seqlock bounding-box lock-free fast path (`cards_own_definitely_disjoint`).
        let _cards_lock = CARDS_OWN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        struct CardsReset;
        impl Drop for CardsReset {
            fn drop(&mut self) {
                heapfeed_set_cards_own(&[], &[]);
            }
        }
        let _reset = CardsReset;

        heapfeed_set_cards_own(&[], &[]);
        assert!(cards_own_definitely_disjoint(
            0x1010_0000,
            0x1020_0000,
            HeapFeedEvent::WriteBack
        ));

        heapfeed_set_cards_own(&h4, &h5);
        // Outside [heap4..heap5]: disjoint for all events (skips RwLock::read()!).
        assert!(cards_own_definitely_disjoint(
            0x0d50_0000,
            0x0d50_0040,
            HeapFeedEvent::RecordPool
        ));
        assert!(cards_own_definitely_disjoint(
            0x1080_0000,
            0x1080_0040,
            HeapFeedEvent::Material
        ));
        // Inside heap5: NOT disjoint for non-InstanceLists, IS disjoint for InstanceLists!
        assert!(!cards_own_definitely_disjoint(
            0x1050_0000,
            0x1050_0040,
            HeapFeedEvent::WriteBack
        ));
        assert!(cards_own_definitely_disjoint(
            0x1050_0000,
            0x1050_0040,
            HeapFeedEvent::InstanceLists
        ));
        // Inside heap4: NOT disjoint even for InstanceLists!
        assert!(!cards_own_definitely_disjoint(
            0x1010_0000,
            0x1010_0040,
            HeapFeedEvent::InstanceLists
        ));
        // Odd seqlock (simulated concurrent `frameheap_flip`): conservatively returns `false`!
        CARDS_OWN_SEQ.fetch_add(1, Ordering::AcqRel);
        assert!(!cards_own_definitely_disjoint(
            0x0d50_0000,
            0x0d50_0040,
            HeapFeedEvent::RecordPool
        ));
        CARDS_OWN_SEQ.fetch_add(1, Ordering::Release);
        assert!(cards_own_definitely_disjoint(
            0x0d50_0000,
            0x0d50_0040,
            HeapFeedEvent::RecordPool
        ));
    }

    #[test]
    fn heapfeed_double_buffer_swap_and_scratch_preserve_capacity_across_flushes() {
        let mut q = HeapFeedQueue::new();
        let mut scratch_writes: Vec<HeapFeedWrite> = Vec::new();
        let mut scratch_data: Vec<u8> = Vec::new();
        let mut spans: Vec<(usize, usize, usize)> = Vec::new();
        let mut flat: Vec<u8> = Vec::new();

        // Warm up both sides of the double buffer (`q` and `scratch_*`) over 2 flushes.
        let mut steady_ptrs: Option<(
            *const HeapFeedWrite,
            *const HeapFeedWrite,
            *const u8,
            *const u8,
            *const (usize, usize, usize),
            *const u8,
        )> = None;
        for round in 0..4usize {
            for k in 0..64usize {
                let off = k * 128;
                q.push(off, &[(round as u8).wrapping_add(k as u8); 64]);
            }
            q.swap_raw(&mut scratch_writes, &mut scratch_data);
            assert!(q.is_empty());
            assert_eq!(scratch_writes.len(), 64);
            assert_eq!(scratch_data.len(), 64 * 64);

            HeapFeedQueue::coalesce_raw_into(
                &mut scratch_writes,
                &scratch_data,
                0x0d4c_0000,
                &[],
                2048,
                HEAPFEED_MAX_SPAN_BYTES,
                HEAPFEED_MAX_BRIDGED_GAP_BYTES,
                &mut spans,
                &mut flat,
                |_, dst| {
                    dst.fill(0xCC);
                    true
                },
            );
            // 64 writes spaced by 128B (64B gaps) all bridge into 1 single 8128B span!
            assert_eq!(spans.len(), 1);
            assert_eq!((spans[0].0, spans[0].2), (0, 63 * 128 + 64));

            if round == 1 {
                // After 2 swaps, BOTH sides of the double buffer + coalesced scratch are warm!
                assert!(q.writes.capacity() >= 64);
                assert!(q.data.capacity() >= 64 * 64);
                assert!(scratch_writes.capacity() >= 64);
                assert!(scratch_data.capacity() >= 64 * 64);
                assert!(spans.capacity() >= 1);
                assert!(flat.capacity() >= 63 * 128 + 64);
                steady_ptrs = Some((
                    q.writes.as_ptr(),
                    scratch_writes.as_ptr(),
                    q.data.as_ptr(),
                    scratch_data.as_ptr(),
                    spans.as_ptr(),
                    flat.as_ptr(),
                ));
            } else if let Some((w0, w1, d0, d1, sp_ptr, fl_ptr)) = steady_ptrs {
                // Zero reallocations across steady-state flushes: `q`/`scratch` ping-pong the
                // exact same 2 heap buffers while `spans`/`flat` retain their exact allocations!
                assert!(
                    (q.writes.as_ptr() == w0 && scratch_writes.as_ptr() == w1)
                        || (q.writes.as_ptr() == w1 && scratch_writes.as_ptr() == w0),
                    "double-buffered writes vecs must reuse allocations across flushes"
                );
                assert!(
                    (q.data.as_ptr() == d0 && scratch_data.as_ptr() == d1)
                        || (q.data.as_ptr() == d1 && scratch_data.as_ptr() == d0),
                    "double-buffered data vecs must reuse allocations across flushes"
                );
                assert_eq!(spans.as_ptr(), sp_ptr, "spans scratch must not reallocate");
                assert_eq!(flat.as_ptr(), fl_ptr, "flat_data scratch must not reallocate");
            }
            scratch_writes.clear();
            scratch_data.clear();
        }
        // Monotonic `next_seq` preserved across all 4 double-buffered swaps (4 * 64 = 256).
        assert_eq!(q.next_seq, 256);
    }

    #[test]
    fn is_copyback_overlap_tracks_added_and_removed_ranges() {
        let base = 0x7f00_1000_0000usize;
        let len = 0x20000usize;
        assert!(!is_copyback_overlap(base as u64, len as u64));
        note_copyback_added(base, len);
        assert!(is_copyback_overlap(base as u64, 64));
        assert!(is_copyback_overlap((base - 64) as u64, 128));
        assert!(is_copyback_overlap((base + len - 64) as u64, 128));
        assert!(!is_copyback_overlap((base - 64) as u64, 64));
        assert!(!is_copyback_overlap((base + len) as u64, 64));
        assert!(!is_copyback_overlap(base as u64, 0));
        note_copyback_removed(base, len);
        assert!(!is_copyback_overlap(base as u64, len as u64));
    }
}
