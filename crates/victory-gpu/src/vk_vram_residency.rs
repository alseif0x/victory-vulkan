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
            // Opt-in until `Step::Copy` / `Fill` (`layer_wrote`) and `fed_reads` are wired for
            // the 174 MiB graphics heap; prevents missing vertex/skinning updates when excluded from `wsync`.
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
/// 512 MiB = 8192 × 64 KiB pages = 32 MiB/shard across 16 shards.
pub const DEFAULT_VRAM_MIRROR_MB: usize = 512;

/// Reads `VICTORY_VK_VRAM_MIRROR_MB` (default `512` MiB = 8192 × 64 KiB pages, max `1024` MiB).
pub fn vram_mirror_max_pages() -> usize {
    static PAGES: OnceLock<usize> = OnceLock::new();
    *PAGES.get_or_init(|| {
        let mb = std::env::var("VICTORY_VK_VRAM_MIRROR_MB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_VRAM_MIRROR_MB)
            .min(1024);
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

const MIRROR_SHARDS: usize = 64;

#[inline]
fn mirror_shard_idx(slab_raw: u64, page_idx: usize) -> usize {
    ((slab_raw.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (page_idx as u64))
        & (MIRROR_SHARDS as u64 - 1)) as usize
}

struct ClockEntry {
    key: (u64, usize),
    data: Arc<[u8]>,
    valid_len: usize,
    ref_bit: bool,
    version: u64,
}

struct MirrorShard {
    max_pages: usize,
    index: HashMap<(u64, usize), usize>,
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
            index: HashMap::with_capacity(max_pages.min(128)),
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

    fn alloc_buf_from(free_bufs: &mut Vec<Arc<[u8]>>) -> Arc<[u8]> {
        while let Some(buf) = free_bufs.pop() {
            if Arc::strong_count(&buf) == 1 {
                return buf;
            }
        }
        // SAFETY: zero-initialized `[u8; 65_536]` has all bytes valid.
        unsafe { Arc::<[u8]>::new_zeroed_slice(65_536).assume_init() }
    }

    fn alloc_buf(&mut self) -> Arc<[u8]> {
        Self::alloc_buf_from(&mut self.free_bufs)
    }

    #[inline]
    fn recycle_buf(free_bufs: &mut Vec<Arc<[u8]>>, buf: Arc<[u8]>) {
        if free_bufs.len() < 4 && Arc::strong_count(&buf) == 1 {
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

    fn diff_or_seed_into<F>(
        &mut self,
        slab_raw: u64,
        dst_off: usize,
        now: &[u8],
        runs_out: &mut Vec<(usize, usize)>,
        diff_fn: F,
    ) -> (MirrorDiffStatus, bool)
    where
        F: FnOnce(&[u8], &[u8], &mut Vec<(usize, usize)>),
    {
        runs_out.clear();
        if self.max_pages == 0 {
            return (MirrorDiffStatus::StageFull, false);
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
                {
                    let slot = self.entries[idx].as_ref().unwrap();
                    diff_fn(&slot.data[..now.len()], now, runs_out);
                }
                if runs_out.is_empty() {
                    self.false_dirty += 1;
                    self.bytes_saved += now.len() as u64;
                    return (MirrorDiffStatus::Unchanged, false);
                }
                let ver = self.bump_ver();
                let slot = self.entries[idx].as_mut().unwrap();
                let data_mut = Self::make_slot_data_mut(&mut self.free_bufs, &mut slot.data, now.len());
                let mut staged = 0usize;
                for &(off, len) in runs_out.iter() {
                    data_mut[off..off + len].copy_from_slice(&now[off..off + len]);
                    staged += len;
                }
                slot.version = ver;
                self.bytes_saved += now.len().saturating_sub(staged) as u64;
                return (MirrorDiffStatus::Changed, true);
            }
            // Length changed (rare tail boundary): refresh whole page in-place.
            self.misses += 1;
            let ver = self.bump_ver();
            let slot = self.entries[idx].as_mut().unwrap();
            let data_mut = Self::make_slot_data_mut(&mut self.free_bufs, &mut slot.data, 0);
            data_mut[..now.len()].copy_from_slice(now);
            slot.valid_len = now.len();
            slot.version = ver;
            return (MirrorDiffStatus::StageFull, true);
        }
        self.misses += 1;
        let mut buf = self.alloc_buf();
        Arc::get_mut(&mut buf).expect("fresh Arc")[..now.len()].copy_from_slice(now);
        self.insert_entry(key, buf, now.len());
        (MirrorDiffStatus::StageFull, true)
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

    /// Zero-allocation variant of [`Self::diff_or_seed`]: diffs `now` against the cached mirror
    /// for `(slab_raw, dst_off)` into caller-provided `runs_out` using `diff_fn(was, now, runs_out)`,
    /// updating the mirror in-place.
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
        runs_out.clear();
        if self.max_pages == 0 || now.is_empty() || now.len() > 65_536 {
            return MirrorDiffStatus::StageFull;
        }
        if (dst_off & 0xFFFF) != 0 {
            self.has_unaligned.store(true, Ordering::Release);
        }
        let s_idx = mirror_shard_idx(slab_raw, dst_off >> 16);
        let shard_slot = &self.shards[s_idx];
        let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
        let (res, mutated) = shard.diff_or_seed_into(slab_raw, dst_off, now, runs_out, diff_fn);
        if mutated {
            shard_slot.mut_gen.fetch_add(1, Ordering::Release);
        }
        res
    }

    /// Fused single-pass guest-vs-mirror diff for `DEVICE_LOCAL` VRAM slabs.
    ///
    /// When a live mirror entry exists with `valid_len == nbytes` and `can_direct_diff && safecopy_on`,
    /// clones the entry's `Arc<[u8]>` under the shard lock (~20 ns), RELEASES the shard lock BEFORE
    /// reading guest memory (eliminating any AB-BA deadlock with VEH / `xmem::PHYSICAL`), and runs
    /// `crate::safecopy::diff_against` in a single AVX2 pass:
    /// - `Some(None)` (unchanged): returns `MirrorDiffStatus::Unchanged` with ZERO writes to `now_buf`
    ///   or the mirror after verifying no concurrent invalidation occurred.
    /// - `Some(Some(first_off))`: computes exact coalesced runs over `[first_off..nbytes]` offset by
    ///   `first_off` (matching `diff_or_seed_into` bit-for-bit), updates only changed runs in the
    ///   mirror, and returns `MirrorDiffStatus::Changed` (`now_buf[off..off+len]` holds guest bytes
    ///   for every `(off, len)` in `runs_out`).
    /// - Otherwise (miss, size mismatch, fault/no-AVX2, `!can_direct_diff`, or concurrent
    ///   invalidation): calls `read_fallback(&mut now_buf[..nbytes])` with ZERO locks held and
    ///   falls back cleanly to [`Self::diff_or_seed_into`].
    ///
    /// # Safety
    /// `pg_lo` is a guest address that may fault (handled cleanly by `safecopy::diff_against` when
    /// `safecopy_on` is true); `now_buf.len() >= nbytes`.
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
                    // `safecopy::diff_against`, and zero mirror shard locks are held here.
                    unsafe { crate::safecopy::diff_against(pg_lo as *const u8, was, out) }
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
        D: FnMut(&[u8], &mut [u8]) -> Option<Option<usize>>,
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
            let probe: Option<(Arc<[u8]>, u64, u64)> = {
                let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(&idx) = shard.index.get(&key)
                    && let Some(slot) = shard.entries[idx].as_mut()
                    && slot.valid_len == nbytes
                {
                    slot.ref_bit = true;
                    let mut_gen0 = shard_slot.mut_gen.load(Ordering::Relaxed);
                    Some((Arc::clone(&slot.data), slot.version, mut_gen0))
                } else {
                    None
                }
            };
            if let Some((was_arc, ver0, mut_gen0)) = probe {
                // ZERO locks held while touching guest memory!
                match direct_diff(&was_arc[..nbytes], &mut now_buf[..nbytes]) {
                    Some(None) => {
                        drop(was_arc);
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
                        if let Some(&idx) = shard.index.get(&key)
                            && let Some(slot) = shard.entries[idx].as_ref()
                            && slot.version == ver0
                            && slot.valid_len == nbytes
                        {
                            shard.hits += 1;
                            shard.false_dirty += 1;
                            shard.bytes_saved += nbytes as u64;
                            return MirrorDiffStatus::Unchanged;
                        }
                        // Entry was invalidated/evicted/re-seeded concurrently: fall back cleanly.
                    }
                    Some(Some(first_off)) if first_off < nbytes => {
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
                        let mut shard = shard_slot.mtx.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(&idx) = shard.index.get(&key)
                            && shard.entries[idx]
                                .as_ref()
                                .is_some_and(|s| s.version == ver0 && s.valid_len == nbytes)
                        {
                            if runs_out.is_empty() {
                                shard.hits += 1;
                                shard.false_dirty += 1;
                                shard.bytes_saved += nbytes as u64;
                                return MirrorDiffStatus::Unchanged;
                            }
                            let ver = shard.bump_ver();
                            let shard_ref = &mut *shard;
                            let slot = shard_ref.entries[idx].as_mut().unwrap();
                            let data_mut = MirrorShard::make_slot_data_mut(
                                &mut shard_ref.free_bufs,
                                &mut slot.data,
                                nbytes,
                            );
                            let mut staged = 0usize;
                            for &(off, len) in runs_out.iter() {
                                data_mut[off..off + len]
                                    .copy_from_slice(&now_buf[off..off + len]);
                                staged += len;
                            }
                            slot.version = ver;
                            shard_slot.mut_gen.fetch_add(1, Ordering::Release);
                            shard_ref.hits += 1;
                            shard_ref.bytes_saved += nbytes.saturating_sub(staged) as u64;
                            return MirrorDiffStatus::Changed;
                        }
                        // Entry changed while unlocked: drop lock, clear runs, fall back to full read.
                        drop(shard);
                        runs_out.clear();
                    }
                    Some(Some(_)) => {
                        drop(was_arc);
                    }
                    None => {
                        drop(was_arc);
                    }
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

/// Fast lock-free `[start, end)` bounds of the active `HeapFeed` 174 MiB graphics heap.
static HEAPFEED_START: AtomicUsize = AtomicUsize::new(0);
static HEAPFEED_END: AtomicUsize = AtomicUsize::new(0);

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
}

static METRICS: GlobalMetrics = GlobalMetrics {
    uploads: AtomicU64::new(0),
    upload_bytes: AtomicU64::new(0),
    cb_copies: AtomicU64::new(0),
    cb_landed: AtomicU64::new(0),
    cb_landed_bytes: AtomicU64::new(0),
    bo_leaves: AtomicU64::new(0),
    heapfeed_events: [const { AtomicU64::new(0) }; 9],
};

/// Marks that all retail `HeapEvents` hooks are verified and installed.
pub fn heapfeed_set_hooked(on: bool) {
    HEAPFEED_HOOKED.store(on, Ordering::Release);
}

#[inline]
pub fn heapfeed_is_hooked() -> bool {
    HEAPFEED_HOOKED.load(Ordering::Acquire) && heapfeed_env_on()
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

/// Updates the strictly GPU-only frame heap 4 & 5 ranges from `frameheap_flip`.
pub fn heapfeed_set_cards_own(heap4_ranges: &[(usize, usize)], heap5_ranges: &[(usize, usize)]) {
    let h4 = merge_intervals(heap4_ranges);
    let mut both = Vec::with_capacity(heap4_ranges.len() + heap5_ranges.len());
    both.extend_from_slice(heap4_ranges);
    both.extend_from_slice(heap5_ranges);
    let h45 = merge_intervals(&both);
    let mut guard = HEAPFEED_CARDS_OWN.write().unwrap_or_else(|e| e.into_inner());
    guard.heap4 = h4;
    guard.heap4_and_5 = h45;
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
        pub entry_start: usize,
        pub entry_len: usize,
        pub open_locks: u32,
        pub copyback: Option<Arc<CopyBackState>>,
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
        /// `(guest_start, guest_end, vram_chunk_offset, vram_chunk_buffer)`.
        heapfeed_buf: RwLock<Option<(usize, usize, usize, Arc<VkDeviceLocalBuffer>)>>,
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
            if read_title_safe(src_va + done, slice) && slice.iter().any(|&b| b != 0) {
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

    /// Safely copies `[src_va, src_va + dst.len())` into `dst`, zeroing unreadable pages.
    fn read_title_safe(src_va: usize, dst: &mut [u8]) -> bool {
        if crate::safecopy::on() {
            if unsafe { crate::safecopy::copy_title(dst.as_mut_ptr(), src_va as *const u8, dst.len()) } {
                return true;
            }
        }
        // Page-by-page VirtualQuery fallback so uncommitted pages never fault.
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
        };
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
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        cur as *const u8,
                        dst.as_mut_ptr().add(off),
                        step,
                    );
                }
                any = true;
            } else {
                dst[off..off + step].fill(0);
            }
            off += step;
        }
        any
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
                    return self.lookup(va, len);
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
        pub fn ensure_heapfeed_allocated(&self, start: usize, end: usize) -> bool {
            if HEAPFEED_END.load(Ordering::Acquire) != 0 {
                return true;
            }
            let len = end.saturating_sub(start);
            if len == 0 || len > (512 << 20) {
                return false;
            }
            // Check under write lock if another thread already promoted or if overlapped.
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
            let inserted = {
                let mut map = self.map.write().unwrap_or_else(|e| e.into_inner());
                let ok = map.insert(ResidencyEntry {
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
            // Stamp `aux_memory_dir` for `SLOT_MEMORY` shaders.
            (self.cb.stamp_mem_dir)(start, len, &buf_arc, buf_off);
            {
                let mut hf = self.heapfeed_buf.write().unwrap_or_else(|e| e.into_inner());
                *hf = Some((start, end, buf_off, buf_arc));
            }
            HEAPFEED_START.store(start, Ordering::Release);
            HEAPFEED_END.store(end, Ordering::Release);
            tracing::info!(
                start = format_args!("{start:#x}"),
                mb = len >> 20,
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

        /// Handles a `HeapFeed` announcement from a title hook, copying title RAM immediately
        /// on the calling thread and enqueueing a one-way `SlabUploadQueue` copy.
        pub fn on_heapfeed_written(&self, address: usize, len: usize, event: HeapFeedEvent) {
            if len == 0 || !self.cfg.heapfeed_enabled {
                return;
            }
            let h_start = HEAPFEED_START.load(Ordering::Acquire);
            let h_end = HEAPFEED_END.load(Ordering::Acquire);
            if h_end == 0 {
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
            let (buf_vk, buf_off) = {
                let hf = self.heapfeed_buf.read().unwrap_or_else(|e| e.into_inner());
                let Some((s, _, off, ref b)) = *hf else {
                    return;
                };
                if s != h_start {
                    return;
                }
                (b.buffer, off)
            };
            // Frame heap 4 is strictly GPU-only for ALL events; frame heap 5 is strictly
            // GPU-only for all events EXCEPT explicit `InstanceLists` from `view_finish`.
            let pieces = {
                let own = HEAPFEED_CARDS_OWN.read().unwrap_or_else(|e| e.into_inner());
                let excl = if event == HeapFeedEvent::InstanceLists {
                    &own.heap4
                } else {
                    &own.heap4_and_5
                };
                subtract_intervals(from, to, excl)
            };
            for (a, b) in pieces {
                if copy_title_and_stage(
                    &self.cb,
                    buf_vk,
                    (buf_off + (a - h_start)) as u64,
                    a,
                    b - a,
                ) {
                    METRICS.heapfeed_events[event as usize].fetch_add(1, Ordering::Relaxed);
                }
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
                    HEAPFEED_END.store(0, Ordering::Release);
                    HEAPFEED_START.store(0, Ordering::Release);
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
            self.note_gpu_write_inner(hit.class, hit.entry_start, hit.entry_len, va, len, is_copy_dest);
        }

        /// Notes a GPU write (UAV bind or `CopyBuffer` destination) to `[va, va + len)`.
        /// - For `HeapFeed` / `AliasPool`: no-op (lock-free `HeapFeed` fast-path skips `self.map.read()`).
        /// - For `BufObj`: triggers `Leave` so host mirroring takes over safely.
        /// - For `CopyBack`: schedules the written sub-range for behind-submit async copyback.
        pub fn note_gpu_write(&self, va: usize, len: usize, is_copy_dest: bool) {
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
            self.note_gpu_write_inner(found.0, found.1, found.2, va, len, is_copy_dest);
        }

        fn note_gpu_write_inner(
            &self,
            class: ResidencyClass,
            entry_start: usize,
            entry_len: usize,
            va: usize,
            len: usize,
            is_copy_dest: bool,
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
                    if let Ok(mut sched) = self.pending_cb.lock() {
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

        /// Records behind-submit `vkCmdCopyBuffer` commands for all dirty `CopyBack` ranges
        /// written in the current command submission. Returns the in-flight descriptors to
        /// hand to `CompletionHub` (or land synchronously on `need_wait`).
        pub fn record_behind_submit_copybacks(
            &self,
            cmd: vk::CommandBuffer,
            recorded_gpu_work: &mut bool,
        ) -> Vec<InFlightCopyBack> {
            let scheduled = {
                let Ok(mut sched) = self.pending_cb.lock() else {
                    return Vec::new();
                };
                if sched.is_empty() {
                    return Vec::new();
                }
                sched.drain_coalesced()
            };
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
    if len >= (64 << 20) && (in_graphics_heap(start, len) || in_low_4g) {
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
        assert_eq!(DEFAULT_VRAM_MIRROR_MB, 512);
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
        let sim_direct_diff = |src: &[u8], was: &[u8], out: &mut [u8]| -> Option<Option<usize>> {
            assert_eq!(src.len(), was.len());
            assert_eq!(was.len(), out.len());
            let mut i = 0usize;
            while i + 64 <= src.len() {
                if src[i..i + 64] != was[i..i + 64] {
                    out[i..].copy_from_slice(&src[i..]);
                    return Some(Some(i));
                }
                i += 64;
            }
            while i < src.len() {
                if src[i] != was[i] {
                    out[i..].copy_from_slice(&src[i..]);
                    return Some(Some(i));
                }
                i += 1;
            }
            Some(None)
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

        // 6. Exercise live `diff_guest_or_seed_into` (including `safecopy::diff_against` on Windows).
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
        assert_eq!(live_runs, vec![(12_345, 15)]);
        assert_eq!(&live_now[12_345..12_360], &guest[12_345..12_360]);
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
}
