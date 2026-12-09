//! Phase I2: Verified retail (`RETAIL_BUILD` 1.0.2.1) title hooks feeding the
//! 5-class `DEVICE_LOCAL` VRAM residency manager (`victory_hle::vk_vram_residency`).
//!
//! Every single RVA and displaced prologue below has been audited byte-for-byte
//! against `game_scarlett_master.exe` (BLAKE3 `b99f876b74d4a77f...`) and is patched
//! exclusively via `victory_loader::detour::detour`, which verifies the exact
//! displaced prologue bytes before writing and fails soft cleanly on any mismatch:
//!
//! - **Class 2 (`HeapFeed`)**: 16 detours + `frameheap_view_finish_fill_items`
//!   (`+0x3_1890`, chained cleanly from `stability_hooks.rs` with zero double-hooking).
//!   Feeds the 174 MiB graphics heap one-way while keeping frame heaps 4 & 5 GPU-only.
//! - **Classes 3 & 4 (`WcHeap` + `BufObj` + `CopyBack`)**: 11 detours covering
//!   `gbuf_create_resource`, `tex_lock`, `tex_unlock`, `gbuf_release_parts`,
//!   `gbuf_release`, `gbuf_ring_fill`, 4 taken-ring factories, and 1 rec64 object-ring
//!   factory.

#[cfg(windows)]
use std::cell::Cell;
#[cfg(windows)]
use std::collections::BTreeMap;
#[cfg(windows)]
use std::sync::atomic::{AtomicUsize, Ordering, fence};
#[cfg(windows)]
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};

#[cfg(windows)]
use victory_hle::vk_vram_residency::{
    self as vr, HeapFeedEvent, TitleBufferInfo, TitleLockInfo,
};

/// Descriptor for one verified retail detour site.
#[derive(Clone, Copy, Debug)]
pub(super) struct DetourSpec {
    pub name: &'static str,
    pub rva: usize,
    pub entry: &'static [u8],
    pub rip_relative: &'static [usize],
}

// ---------------------------------------------------------------------------
// Verified Retail RVAs & Displaced Prologues (1.0.2.1, BLAKE3 b99f876b...)
// ---------------------------------------------------------------------------

// Group A: HeapFeed (Class 2) — 16 detours + view_finish (+0x3_1890) in stability_hooks.rs
const SPEC_ENQUEUE_LISTS: DetourSpec = DetourSpec {
    name: "frame_gpuqueue_enqueue_lists",
    rva: 0x02A_42D0,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
    rip_relative: &[],
};
const SPEC_ENQUEUE_BATCH: DetourSpec = DetourSpec {
    name: "frame_gpuqueue_enqueue_batch",
    rva: 0x060_7530,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
    rip_relative: &[],
};
const SPEC_DISCARD_BATCH: DetourSpec = DetourSpec {
    name: "frame_gpuqueue_discard_batch_items_q",
    rva: 0x01F_6130,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
    rip_relative: &[],
};
const SPEC_KICK: DetourSpec = DetourSpec {
    name: "gctx_kick_q",
    rva: 0x005_7300,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x56],
    rip_relative: &[],
};
const SPEC_END_PHASE_SUBMIT: DetourSpec = DetourSpec {
    name: "gctx_end_phase_submit",
    rva: 0x006_0780,
    entry: &[0x56, 0x53, 0x48, 0x83, 0xEC, 0x28],
    rip_relative: &[],
};
const SPEC_KICK_ASYNC: DetourSpec = DetourSpec {
    name: "cctx_kick_async_q",
    rva: 0x009_4460,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x56],
    rip_relative: &[],
};
const SPEC_FLIP: DetourSpec = DetourSpec {
    name: "frameheap_flip",
    rva: 0x267_84B0,
    // movzx eax, byte ptr [rip+0x5135e4d]
    entry: &[0x0F, 0xB6, 0x05, 0x4D, 0x5E, 0x13, 0x05],
    rip_relative: &[3],
};
const SPEC_WRITEBACK: DetourSpec = DetourSpec {
    name: "xmem_cache_writeback_range",
    rva: 0x4E4_B670,
    // lea rax, [rdx+rcx-1]
    entry: &[0x48, 0x8D, 0x44, 0x0A, 0xFF],
    rip_relative: &[],
};
const SPEC_MATERIAL_CREATE: DetourSpec = DetourSpec {
    name: "gbuf_material_cb_instances_create_q",
    rva: 0x4F9_66A0,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
    rip_relative: &[],
};
const SPEC_MATERIAL_SET_PARAM: DetourSpec = DetourSpec {
    name: "gbuf_material_set_cb_param_q",
    rva: 0x4F9_6890,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
    rip_relative: &[],
};
const SPEC_MATERIAL_COPY_PARAM: DetourSpec = DetourSpec {
    name: "gbuf_material_copy_param_q",
    rva: 0x128_08C0,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54],
    rip_relative: &[],
};
const SPEC_MATERIAL_SET_TEXTURE: DetourSpec = DetourSpec {
    name: "gbuf_material_set_texture_index_q",
    rva: 0x4F6_69B0,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54],
    rip_relative: &[],
};
const SPEC_MATERIAL_REBUILD_TEXTURES: DetourSpec = DetourSpec {
    name: "gbuf_material_rebuild_texture_indices_q",
    rva: 0x249_A790,
    entry: &[0x55, 0x41, 0x57, 0x41, 0x56],
    rip_relative: &[],
};
const SPEC_MATERIAL_BIND: DetourSpec = DetourSpec {
    name: "gbuf_material_bind_instances_q",
    rva: 0x4DA_8BD0,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
    rip_relative: &[],
};
const SPEC_RECORD_REBUILD: DetourSpec = DetourSpec {
    name: "gpupool_record48_rebuild_q",
    rva: 0x4F3_F640,
    entry: &[0x41, 0x56, 0x56, 0x57, 0x53],
    rip_relative: &[],
};
const SPEC_DRAWPACKET_BUILD: DetourSpec = DetourSpec {
    name: "drawpacket_build",
    rva: 0x35A_3B80,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
    rip_relative: &[],
};

// Group B: WcHeap + BufObj + CopyBack (Classes 3 & 4) — 11 detours
const SPEC_RELEASE_PARTS: DetourSpec = DetourSpec {
    name: "gbuf_release_parts",
    rva: 0x4FA_FE10,
    entry: &[0x56, 0x48, 0x83, 0xEC, 0x20],
    rip_relative: &[],
};
const SPEC_TEX_UNLOCK: DetourSpec = DetourSpec {
    name: "tex_unlock",
    rva: 0x4E8_ABE0,
    entry: &[0x49, 0x89, 0xC8, 0x48, 0x8B, 0x49, 0x10],
    rip_relative: &[],
};
const SPEC_RING_FILL: DetourSpec = DetourSpec {
    name: "gbuf_ring_fill",
    rva: 0x249_59D0,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54],
    rip_relative: &[],
};
const SPEC_CREATE_RESOURCE: DetourSpec = DetourSpec {
    name: "gbuf_create_resource",
    rva: 0x006_DC20,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x56],
    rip_relative: &[],
};
const SPEC_TEX_LOCK: DetourSpec = DetourSpec {
    name: "tex_lock",
    rva: 0x512_1690,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
    rip_relative: &[],
};
const SPEC_TAKEN_RING_0: DetourSpec = DetourSpec {
    name: "taken_ring_shallow_water",
    rva: 0x5D1_58A0,
    entry: &[0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00],
    rip_relative: &[],
};
const SPEC_TAKEN_RING_1: DetourSpec = DetourSpec {
    name: "taken_ring_rtobj_instances",
    rva: 0x022_C990,
    entry: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54],
    rip_relative: &[],
};
const SPEC_TAKEN_RING_2: DetourSpec = DetourSpec {
    name: "taken_ring_rw_uav3",
    rva: 0x15E_1170,
    entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x60],
    rip_relative: &[],
};
const SPEC_TAKEN_RING_3: DetourSpec = DetourSpec {
    name: "taken_ring_1498FB580",
    rva: 0x0CB_C970,
    entry: &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x50],
    rip_relative: &[],
};
const SPEC_OBJECT_RING_0: DetourSpec = DetourSpec {
    name: "object_ring_rec64",
    rva: 0x0CB_BFE0,
    entry: &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x58],
    rip_relative: &[],
};
const SPEC_BUFFER_RELEASE: DetourSpec = DetourSpec {
    name: "gbuf_release",
    rva: 0x4FA_FDB0,
    entry: &[0x56, 0x48, 0x83, 0xEC, 0x40],
    rip_relative: &[],
};

#[cfg(test)]
const ALL_DETOUR_SPECS: &[DetourSpec] = &[
    SPEC_ENQUEUE_LISTS,
    SPEC_ENQUEUE_BATCH,
    SPEC_DISCARD_BATCH,
    SPEC_KICK,
    SPEC_END_PHASE_SUBMIT,
    SPEC_KICK_ASYNC,
    SPEC_FLIP,
    SPEC_WRITEBACK,
    SPEC_MATERIAL_CREATE,
    SPEC_MATERIAL_SET_PARAM,
    SPEC_MATERIAL_COPY_PARAM,
    SPEC_MATERIAL_SET_TEXTURE,
    SPEC_MATERIAL_REBUILD_TEXTURES,
    SPEC_MATERIAL_BIND,
    SPEC_RECORD_REBUILD,
    SPEC_DRAWPACKET_BUILD,
    SPEC_RELEASE_PARTS,
    SPEC_TEX_UNLOCK,
    SPEC_RING_FILL,
    SPEC_CREATE_RESOURCE,
    SPEC_TEX_LOCK,
    SPEC_TAKEN_RING_0,
    SPEC_TAKEN_RING_1,
    SPEC_TAKEN_RING_2,
    SPEC_TAKEN_RING_3,
    SPEC_OBJECT_RING_0,
    SPEC_BUFFER_RELEASE,
];

// ---------------------------------------------------------------------------
// Retail 1.0.2.1 Global & Struct Offsets (verified against larp-upstream)
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod offsets {
    // FrameHeapGlobals
    pub const FH_BASE: usize = 0x77A_E310;
    pub const FH_STATE: usize = 0x77A_E340;
    pub const FH_BUFFERS: usize = 0x77A_E1D0;
    pub const FH_BUFFER_STRIDE: usize = 0x18;
    pub const FH_BUFFER_SLOTS: usize = 3;
    pub const FH_SIZES: usize = 0x77A_E260;
    pub const FH_COUNTS: usize = 0x77A_E280;
    pub const FH_WRITTEN_BACK: [usize; 3] = [1, 2, 3];

    // TransientPages
    pub const TP_POOL_BASE: usize = 0x75D_F1B8;
    pub const TP_PAGE_COUNT: usize = 0x75D_F1C8;
    pub const TP_PAGE_SIZE: usize = 0x75D_F1CC;
    pub const TP_BATCH_ENTRIES_AT: usize = 0x58;
    pub const TP_ENTRY_NEXT_AT: usize = 0x70;
    pub const TP_ENTRY_FREED_AT: usize = 0x68;
    pub const TP_PAGE_NEXT_AT: usize = 0x38;
    pub const TP_PAGE_MEMORY_AT: usize = 0x10;
    pub const TP_ENTRY_TAKEN_AT: usize = 0x60;
    pub const TP_PAGE_NEXT_TAKEN_AT: usize = 0x30;
    pub const TP_PAGE_AT: usize = 0x88;
    pub const TP_CURSOR_AT: usize = 0x90;
    pub const TP_LEFT_AT: usize = 0x98;
    pub const TP_TRIM: usize = 0x80;
    pub const TP_CONTEXT_CMDBUF_AT: usize = 0x1_2780;
    pub const TP_SUBMIT_FLAG_AT: usize = 0xC;
    pub const TP_SUBMIT_FLAG: u8 = 1;

    // MaterialInstances
    pub const MAT_HANDLES_AT: usize = 0x30;
    pub const MAT_HANDLE: usize = 16;
    pub const MAT_STAMP_AT: usize = 8;
    pub const MAT_BLOCK_COUNT_AT: usize = 0;
    pub const MAT_BLOCK_SIZES_AT: usize = 24;
    pub const MAT_PARAMS_AT: usize = 80;
    pub const MAT_PARAM_STRIDE: usize = 16;
    pub const MAT_PARAM_BLOCK_AT: usize = 8;
    pub const MAT_PARAM_KIND_AT: usize = 12;
    pub const MAT_PARAM_CONSTANT: u8 = 3;
    pub const MAT_TABLE_SLOTS_AT: usize = 3325;
    pub const MAT_TABLE_SLOT: usize = 4;
    pub const MAT_BIND_ROOT_AT: usize = 0;
    pub const MAT_BIND_VIEW_AT: usize = 1;
    pub const MAT_BIND_TEXTURES_AT: usize = 2;
    pub const MAT_NO_ROOT_CONSTANT: u8 = 0xFF;

    // RecordPool
    pub const REC_REBUILD_AT: usize = 16;
    pub const REC_INDEX_MASK: u64 = 0x3F_FFFF;
    pub const REC_POOL: usize = 0x8F2_37C8;
    pub const REC_RECORDS_AT: usize = 16;
    pub const REC_STRIDE_AT: usize = 32;
    pub const REC_SIZE: usize = 48;

    // DrawPacket & ViewItems
    pub const DRAW_RECORD_AT: usize = 0x60;
    pub const DRAW_RECORD_LEN: usize = 92;
    pub const VIEW_AT: usize = 0x184;
    pub const VIEW_LISTS: usize = 0x856_3F08;
    pub const VIEW_LIST_STRIDE: usize = 16;
    pub const VIEW_COUNT_AT: usize = 4;
    pub const VIEW_ENTRIES_AT: usize = 8;
    pub const VIEW_ENTRY_BYTES: usize = 24;
    pub const VIEW_ENTRY_ENTITY_AT: usize = 8;
    pub const VIEW_SKIP_AT: usize = 0x33C;
    pub const VIEW_SKIP_BIT: u8 = 4;
    pub const VIEW_ITEM_COUNT_AT: usize = 0x2B0;
    pub const VIEW_ITEMS_AT: usize = 0x160;
    pub const VIEW_ITEMS_MOST: usize = 23;
    pub const VIEW_ITEM_KEY_AT: usize = 0xA0;
    pub const VIEW_SHIFT: u32 = 25;
    pub const VIEW_SUB_SHIFT: u32 = 23;
    pub const VIEW_SUB_MASK: u32 = 3;
    pub const VIEW_LOD_LISTS_AT: usize = 0x28;
    pub const VIEW_LODS: usize = 4;
    pub const VIEW_LIST_ENTRY: usize = 4;
    pub const VIEW_RECORD_COUNT_AT: usize = 32;
    pub const WALK_GUARD: usize = 1 << 16;
}

// ---------------------------------------------------------------------------
// Windows Detour Handlers
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod imp {
    use super::offsets::*;
    use super::*;

    static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

    // Group A originals
    static HF_ORIG: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];
    const O_WRITEBACK: usize = 0;
    const O_FLIP: usize = 1;
    const O_ENQUEUE_LISTS: usize = 2;
    const O_ENQUEUE_BATCH: usize = 3;
    const O_DISCARD_BATCH: usize = 4;
    const O_KICK: usize = 5;
    const O_KICK_ASYNC: usize = 6;
    const O_END_PHASE_SUBMIT: usize = 7;
    const O_MATERIAL_CREATE: usize = 8;
    const O_MATERIAL_SET_PARAM: usize = 9;
    const O_MATERIAL_COPY_PARAM: usize = 10;
    const O_MATERIAL_SET_TEXTURE: usize = 11;
    const O_MATERIAL_REBUILD_TEXTURES: usize = 12;
    const O_MATERIAL_BIND: usize = 13;
    const O_RECORD_REBUILD: usize = 14;
    const O_DRAWPACKET_BUILD: usize = 15;

    // Group B originals
    static WC_RELEASE_PARTS: AtomicUsize = AtomicUsize::new(0);
    static WC_TEX_UNLOCK: AtomicUsize = AtomicUsize::new(0);
    static WC_RING_FILL: AtomicUsize = AtomicUsize::new(0);
    static WC_CREATE_RES: AtomicUsize = AtomicUsize::new(0);
    static WC_TEX_LOCK: AtomicUsize = AtomicUsize::new(0);
    static WC_TAKEN_RINGS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
    static WC_OBJECT_RINGS: [AtomicUsize; 1] = [const { AtomicUsize::new(0) }; 1];
    static WC_BUFFER_RELEASE: AtomicUsize = AtomicUsize::new(0);

    #[inline]
    unsafe fn orig_hf<F: Copy>(row: usize) -> F {
        let at = HF_ORIG[row].load(Ordering::Acquire);
        unsafe { std::mem::transmute_copy(&at) }
    }

    #[inline]
    unsafe fn load<T: Copy>(addr: usize) -> T {
        unsafe { (addr as *const T).read_unaligned() }
    }

    #[inline]
    unsafe fn global<T: Copy>(addr: usize) -> T {
        unsafe { (addr as *const T).read_volatile() }
    }

    // ---- HeapFeed transient pool & frame-heap writeback marks ----

    struct TransientPoolMarks {
        base: usize,
        page: usize,
        marks: Box<[AtomicUsize]>,
    }

    impl TransientPoolMarks {
        fn mark(&self, memory: usize) -> Option<&AtomicUsize> {
            let off = memory.wrapping_sub(self.base);
            if self.page == 0 || off % self.page != 0 {
                return None;
            }
            self.marks.get(off / self.page)
        }
    }

    struct HeapMarks {
        heaps: Mutex<[(usize, usize); 3]>,
        pool: OnceLock<TransientPoolMarks>,
    }

    static HEAP_MARKS: HeapMarks = HeapMarks {
        heaps: Mutex::new([(0, 0); 3]),
        pool: OnceLock::new(),
    };

    impl HeapMarks {
        fn job_wrote(&self, i: usize, base: usize, end: usize) {
            self.heaps.lock().unwrap_or_else(PoisonError::into_inner)[i] = (base, end);
        }

        fn job_end(&self, i: usize, base: usize) -> Option<usize> {
            let (of, end) =
                std::mem::take(&mut self.heaps.lock().unwrap_or_else(PoisonError::into_inner)[i]);
            (of == base && base != 0).then_some(end)
        }

        fn pool(&self, image: usize) -> Option<&TransientPoolMarks> {
            if let Some(p) = self.pool.get() {
                return Some(p);
            }
            let (base, page, count) = unsafe {
                (
                    global::<usize>(image + TP_POOL_BASE),
                    global::<u32>(image + TP_PAGE_SIZE) as usize,
                    global::<u32>(image + TP_PAGE_COUNT) as usize,
                )
            };
            if base == 0 || page == 0 || count == 0 {
                return None;
            }
            let marks = (0..count).map(|_| AtomicUsize::new(0)).collect();
            let _ = self.pool.set(TransientPoolMarks { base, page, marks });
            self.pool.get()
        }
    }

    extern "system" fn hf_writeback(address: usize, len: usize) -> u64 {
        let original: extern "system" fn(usize, usize) -> u64 = unsafe { orig_hf(O_WRITEBACK) };
        if !vr::heapfeed_is_hooked() {
            return original(address, len);
        }
        let image = IMAGE_BASE.load(Ordering::Acquire);
        if image != 0 {
            if len > 0 {
                vr::heapfeed_written(address, len, HeapFeedEvent::WriteBack);
            }
            for (i, &heap) in FH_WRITTEN_BACK.iter().enumerate() {
                let base: usize = unsafe { global(image + FH_BASE + size_of::<u64>() * heap) };
                if base != 0 && base == address {
                    HEAP_MARKS.job_wrote(i, base, address.saturating_add(len));
                }
            }
        }
        original(address, len)
    }

    extern "system" fn hf_flip() -> u64 {
        let original: extern "system" fn() -> u64 = unsafe { orig_hf(O_FLIP) };
        if !vr::heapfeed_is_hooked() {
            return original();
        }
        let image = IMAGE_BASE.load(Ordering::Acquire);
        if image != 0 {
            unsafe {
                // Announce bottom-up tail of heaps 1..3 not covered by writeback job.
                for (i, &heap) in FH_WRITTEN_BACK.iter().enumerate() {
                    let base: usize = global(image + FH_BASE + size_of::<u64>() * heap);
                    let state: u64 = global(image + FH_STATE + size_of::<u64>() * heap);
                    let start = HEAP_MARKS.job_end(i, base).unwrap_or(base);
                    let end = base.saturating_add((state as u32) as usize);
                    if base != 0 && end > start {
                        vr::heapfeed_written(start, end - start, HeapFeedEvent::Flip);
                    }
                }
                // Collect strictly GPU-only frame heap 4 and frame heap 5 buffer spans.
                let mut heap4 = Vec::with_capacity(FH_BUFFER_SLOTS);
                let mut heap5 = Vec::with_capacity(FH_BUFFER_SLOTS);
                for (heap, dst) in [(4usize, &mut heap4), (5usize, &mut heap5)] {
                    let count = (global::<u32>(image + FH_COUNTS + size_of::<u32>() * heap)
                        as usize)
                        .min(FH_BUFFER_SLOTS);
                    let size = global::<u32>(image + FH_SIZES + size_of::<u32>() * heap) as usize;
                    for slot in 0..count {
                        let buf: usize = global(
                            image + FH_BUFFERS + FH_BUFFER_STRIDE * heap + size_of::<u64>() * slot,
                        );
                        if buf != 0 && size != 0 {
                            dst.push((buf, buf.saturating_add(size)));
                        }
                    }
                }
                vr::heapfeed_set_cards_own(&heap4, &heap5);
            }
        }
        original()
    }

    #[derive(Clone, Copy)]
    struct PageState {
        record: usize,
        memory: usize,
        cursor: usize,
        left: usize,
    }

    unsafe fn page_state(cmdbuf: usize) -> PageState {
        unsafe {
            let record: usize = load(cmdbuf + TP_PAGE_AT);
            PageState {
                record,
                memory: if record == 0 {
                    0
                } else {
                    load(record + TP_PAGE_MEMORY_AT)
                },
                cursor: load(cmdbuf + TP_CURSOR_AT),
                left: load::<u32>(cmdbuf + TP_LEFT_AT) as usize,
            }
        }
    }

    fn trimmed(state: PageState) -> usize {
        state.cursor - (state.cursor % TP_TRIM).min(state.left)
    }

    unsafe fn walk_pages(
        image: usize,
        batch: usize,
        head_at: usize,
        next_at: usize,
        mut each: impl FnMut(Option<&TransientPoolMarks>, usize, usize),
    ) {
        let pool = HEAP_MARKS.pool(image);
        let page = pool.map_or_else(
            || unsafe { global::<u32>(image + TP_PAGE_SIZE) } as usize,
            |p| p.page,
        );
        if batch == 0 || page == 0 {
            return;
        }
        let most = pool.map_or(WALK_GUARD, |p| p.marks.len());
        let (mut entries, mut pages) = (0usize, 0usize);
        unsafe {
            let mut entry: usize = load(batch + TP_BATCH_ENTRIES_AT);
            while entry != 0 {
                entries += 1;
                if entries > WALK_GUARD {
                    return;
                }
                let mut record: usize = load(entry + head_at);
                while record != 0 {
                    pages += 1;
                    if pages > most {
                        return;
                    }
                    each(pool, load(record + TP_PAGE_MEMORY_AT), page);
                    record = load(record + next_at);
                }
                entry = load(entry + TP_ENTRY_NEXT_AT);
            }
        }
    }

    fn release_page(pool: Option<&TransientPoolMarks>, memory: usize, page: usize) {
        if memory == 0 {
            return;
        }
        let end = memory.saturating_add(page);
        let mark = pool
            .and_then(|p| p.mark(memory))
            .map_or(0, |m| m.swap(0, Ordering::AcqRel));
        let top = match mark {
            0 => end,
            m if (memory..=end).contains(&m) => m,
            _ => end,
        };
        if top > memory {
            vr::heapfeed_written(memory, top - memory, HeapFeedEvent::TransientRelease);
        }
    }

    unsafe fn kept(image: usize, cmdbuf: usize) -> Option<PageState> {
        let state = unsafe { page_state(cmdbuf) };
        if state.record == 0 {
            return None;
        }
        let pool = HEAP_MARKS.pool(image)?;
        let end = state.memory.saturating_add(pool.page);
        if state.memory == 0 || !(state.memory..=end).contains(&state.cursor) {
            return None;
        }
        let prev = pool
            .mark(state.memory)
            .map_or(0, |m| m.swap(state.cursor, Ordering::AcqRel));
        let top = match prev {
            0 => end,
            m if (state.cursor..=end).contains(&m) => m,
            _ => end,
        };
        if top > state.cursor {
            vr::heapfeed_written(state.cursor, top - state.cursor, HeapFeedEvent::TransientKick);
        }
        Some(state)
    }

    #[derive(Clone, Copy, Default)]
    struct Held {
        kept: usize,
        left: Option<(usize, usize)>,
    }

    static LAST_KEPT: Mutex<BTreeMap<usize, (usize, usize)>> = Mutex::new(BTreeMap::new());

    #[derive(Clone, Copy)]
    struct Keeping {
        cmdbuf: usize,
    }

    thread_local! {
        static KEEPING: Cell<Option<Keeping>> = const { Cell::new(None) };
    }

    struct KeepNote(Option<Keeping>);
    impl KeepNote {
        fn new(k: Keeping) -> Self {
            Self(KEEPING.replace(Some(k)))
        }
    }
    impl Drop for KeepNote {
        fn drop(&mut self) {
            KEEPING.set(self.0);
        }
    }

    unsafe fn kept_at_enqueue(image: usize, keeping: Keeping) -> Held {
        let now = unsafe { kept(image, keeping.cmdbuf) };
        let mut last = LAST_KEPT.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(now) = now else {
            last.remove(&keeping.cmdbuf);
            return Held::default();
        };
        let before = last.insert(keeping.cmdbuf, (now.memory, now.cursor));
        drop(last);
        Held {
            kept: now.memory,
            left: before.filter(|b| b.0 != now.memory),
        }
    }

    extern "system" fn hf_enqueue_lists(batch: usize, b: usize, c: usize) -> u64 {
        let original: extern "system" fn(usize, usize, usize) -> u64 =
            unsafe { orig_hf(O_ENQUEUE_LISTS) };
        if !vr::heapfeed_is_hooked() {
            return original(batch, b, c);
        }
        let image = IMAGE_BASE.load(Ordering::Acquire);
        if image != 0 {
            let held = KEEPING
                .take()
                .map_or_else(Held::default, |k| unsafe { kept_at_enqueue(image, k) });
            let mut freed = Vec::new();
            unsafe {
                walk_pages(image, batch, TP_ENTRY_FREED_AT, TP_PAGE_NEXT_AT, |pool, mem, pg| {
                    freed.push(mem);
                    release_page(pool, mem, pg);
                });
                walk_pages(
                    image,
                    batch,
                    TP_ENTRY_TAKEN_AT,
                    TP_PAGE_NEXT_TAKEN_AT,
                    |_, mem, pg| {
                        if mem != 0 && mem != held.kept && !freed.contains(&mem) {
                            vr::heapfeed_written(mem, pg, HeapFeedEvent::TransientRetired);
                        }
                    },
                );
            }
            if let Some((mem, cursor)) = held.left
                && cursor > mem
                && let Some(mark) = HEAP_MARKS.pool(image).and_then(|p| p.mark(mem))
                && mark.load(Ordering::Acquire) == cursor
            {
                vr::heapfeed_written(mem, cursor - mem, HeapFeedEvent::TransientRetired);
            }
        }
        original(batch, b, c)
    }

    extern "system" fn hf_enqueue_batch(queue: usize, batch: usize, c: usize) -> u64 {
        let original: extern "system" fn(usize, usize, usize) -> u64 =
            unsafe { orig_hf(O_ENQUEUE_BATCH) };
        if !vr::heapfeed_is_hooked() {
            return original(queue, batch, c);
        }
        let image = IMAGE_BASE.load(Ordering::Acquire);
        if image != 0 {
            unsafe {
                walk_pages(image, batch, TP_ENTRY_FREED_AT, TP_PAGE_NEXT_AT, release_page);
            }
        }
        original(queue, batch, c)
    }

    extern "system" fn hf_discard_batch(queue: usize, batch: usize) -> u64 {
        let original: extern "system" fn(usize, usize) -> u64 =
            unsafe { orig_hf(O_DISCARD_BATCH) };
        if !vr::heapfeed_is_hooked() {
            return original(queue, batch);
        }
        let image = IMAGE_BASE.load(Ordering::Acquire);
        if image != 0 {
            unsafe {
                walk_pages(image, batch, TP_ENTRY_FREED_AT, TP_PAGE_NEXT_AT, |pool, mem, _| {
                    if let Some(mark) = pool.and_then(|p| p.mark(mem)) {
                        mark.store(0, Ordering::Release);
                    }
                });
            }
        }
        original(queue, batch)
    }

    extern "system" fn hf_kick(cmdbuf: usize, token: usize, ctx: usize) -> u64 {
        let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { orig_hf(O_KICK) };
        if !vr::heapfeed_is_hooked() {
            return original(cmdbuf, token, ctx);
        }
        let _note = KeepNote::new(Keeping { cmdbuf });
        original(cmdbuf, token, ctx)
    }

    extern "system" fn hf_end_phase_submit(ctx: usize) -> u64 {
        let original: extern "system" fn(usize) -> u64 = unsafe { orig_hf(O_END_PHASE_SUBMIT) };
        if !vr::heapfeed_is_hooked() || ctx == 0 {
            return original(ctx);
        }
        let _note = unsafe {
            (load::<u8>(ctx + TP_SUBMIT_FLAG_AT) == TP_SUBMIT_FLAG)
                .then(|| KeepNote::new(Keeping { cmdbuf: ctx + TP_CONTEXT_CMDBUF_AT }))
        };
        original(ctx)
    }

    extern "system" fn hf_kick_async(cmdbuf: usize, token: usize, cctx: usize) -> u64 {
        let original: extern "system" fn(usize, usize, usize) -> u64 =
            unsafe { orig_hf(O_KICK_ASYNC) };
        if !vr::heapfeed_is_hooked() {
            return original(cmdbuf, token, cctx);
        }
        let image = IMAGE_BASE.load(Ordering::Acquire);
        let entry = if image != 0 {
            unsafe { kept(image, cmdbuf) }
        } else {
            None
        };
        let res = original(cmdbuf, token, cctx);
        if let Some(entry) = entry {
            let now = unsafe { page_state(cmdbuf) };
            let expected = trimmed(entry);
            if now.record == entry.record && now.cursor < expected {
                vr::heapfeed_written(
                    now.cursor,
                    entry.cursor.saturating_sub(now.cursor),
                    HeapFeedEvent::TransientKick,
                );
                if let Some(mark) = HEAP_MARKS.pool(image).and_then(|p| p.mark(entry.memory)) {
                    mark.store(now.cursor, Ordering::Release);
                }
            }
        }
        res
    }

    // ---- Material constants & texture-index tables (matcb pool) ----

    struct MatInstances {
        shader: usize,
        handles: usize,
        blocks: usize,
        slots: usize,
    }

    unsafe fn mat_instances(material: usize) -> Option<MatInstances> {
        if material == 0 {
            return None;
        }
        unsafe {
            let p: usize = load(material);
            if p == 0 {
                return None;
            }
            let shader: usize = load(p);
            if shader == 0 {
                return None;
            }
            Some(MatInstances {
                shader,
                handles: load(material + MAT_HANDLES_AT),
                blocks: usize::from(load::<u8>(shader + MAT_BLOCK_COUNT_AT)),
                slots: usize::from(load::<u8>(p + MAT_TABLE_SLOTS_AT)),
            })
        }
    }

    #[inline]
    fn mat_handle(of: &MatInstances, i: usize) -> usize {
        of.handles + MAT_HANDLE * i
    }

    unsafe fn mat_block_written(of: &MatInstances, k: usize) {
        if k >= of.blocks {
            return;
        }
        unsafe {
            let sizes: usize = load(of.shader + MAT_BLOCK_SIZES_AT);
            if sizes == 0 {
                return;
            }
            let size = usize::from(load::<u16>(sizes + size_of::<u16>() * k));
            let ptr: usize = load(mat_handle(of, k));
            if ptr != 0 && size != 0 {
                vr::heapfeed_written(ptr, size, HeapFeedEvent::Material);
            }
        }
    }

    unsafe fn mat_table_written(of: &MatInstances) {
        if of.slots == 0 {
            return;
        }
        let ptr: usize = unsafe { load(mat_handle(of, of.blocks)) };
        if ptr != 0 {
            vr::heapfeed_written(ptr, MAT_TABLE_SLOT * of.slots, HeapFeedEvent::Material);
        }
    }

    struct MatSetters {
        materials: Mutex<Vec<usize>>,
        done: Condvar,
    }
    static MAT_SETTERS: MatSetters = MatSetters {
        materials: Mutex::new(Vec::new()),
        done: Condvar::new(),
    };
    static MAT_SETTING: AtomicUsize = AtomicUsize::new(0);

    struct SettingGuard(usize);
    impl SettingGuard {
        fn new(material: usize) -> Self {
            let mut m = MAT_SETTERS
                .materials
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            m.push(material);
            MAT_SETTING.fetch_add(1, Ordering::SeqCst);
            Self(material)
        }
    }
    impl Drop for SettingGuard {
        fn drop(&mut self) {
            let mut m = MAT_SETTERS
                .materials
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(i) = m.iter().position(|&x| x == self.0) {
                m.swap_remove(i);
            }
            MAT_SETTING.fetch_sub(1, Ordering::SeqCst);
            drop(m);
            MAT_SETTERS.done.notify_all();
        }
    }

    fn wait_mat_setters(material: usize) {
        let mut m = MAT_SETTERS
            .materials
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while m.contains(&material) {
            m = MAT_SETTERS
                .done
                .wait(m)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn mat_written(material: usize, blocks: bool, table: bool) {
        unsafe {
            let Some(of) = mat_instances(material).filter(|of| of.handles != 0) else {
                return;
            };
            if blocks {
                for k in 0..of.blocks {
                    mat_block_written(&of, k);
                }
            }
            if table {
                mat_table_written(&of);
            }
        }
    }

    extern "system" fn hf_material_create(material: usize) -> u64 {
        let original: extern "system" fn(usize) -> u64 = unsafe { orig_hf(O_MATERIAL_CREATE) };
        if !vr::heapfeed_is_hooked() {
            return original(material);
        }
        let res = original(material);
        mat_written(material, true, true);
        res
    }

    extern "system" fn hf_material_set_param(
        material: usize,
        param: usize,
        source: usize,
        size: usize,
    ) -> u64 {
        let original: extern "system" fn(usize, usize, usize, usize) -> u64 =
            unsafe { orig_hf(O_MATERIAL_SET_PARAM) };
        if !vr::heapfeed_is_hooked() {
            return original(material, param, source, size);
        }
        let _guard = SettingGuard::new(material);
        let res = original(material, param, source, size);
        let param = param & 0xFF;
        if param != 0 {
            unsafe {
                if let Some(of) = mat_instances(material).filter(|of| of.handles != 0) {
                    let params: usize = load(of.shader + MAT_PARAMS_AT);
                    if params != 0 {
                        let k =
                            load::<u16>(params + MAT_PARAM_STRIDE * (param - 1) + MAT_PARAM_BLOCK_AT);
                        mat_block_written(&of, usize::from(k));
                    }
                }
            }
        }
        res
    }

    extern "system" fn hf_material_copy_param(
        material: usize,
        param: usize,
        source: usize,
        source_param: usize,
    ) -> u64 {
        let original: extern "system" fn(usize, usize, usize, usize) -> u64 =
            unsafe { orig_hf(O_MATERIAL_COPY_PARAM) };
        if !vr::heapfeed_is_hooked() {
            return original(material, param, source, source_param);
        }
        let res = original(material, param, source, source_param);
        let param = param & 0xFF;
        if param != 0 {
            unsafe {
                if let Some(of) = mat_instances(material).filter(|of| of.handles != 0) {
                    let params: usize = load(of.shader + MAT_PARAMS_AT);
                    if params != 0 {
                        let rec = params + MAT_PARAM_STRIDE * (param - 1);
                        if load::<u8>(rec + MAT_PARAM_KIND_AT) == MAT_PARAM_CONSTANT {
                            let k = load::<u16>(rec + MAT_PARAM_BLOCK_AT);
                            mat_block_written(&of, usize::from(k));
                        }
                    }
                }
            }
        }
        res
    }

    extern "system" fn hf_material_set_texture(material: usize, slot: usize) -> u64 {
        let original: extern "system" fn(usize, usize) -> u64 =
            unsafe { orig_hf(O_MATERIAL_SET_TEXTURE) };
        if !vr::heapfeed_is_hooked() {
            return original(material, slot);
        }
        let guard = SettingGuard::new(material);
        let res = original(material, slot);
        mat_written(material, false, true);
        drop(guard);
        res
    }

    extern "system" fn hf_material_rebuild_textures(material: usize) -> u64 {
        let original: extern "system" fn(usize) -> u64 =
            unsafe { orig_hf(O_MATERIAL_REBUILD_TEXTURES) };
        if !vr::heapfeed_is_hooked() {
            return original(material);
        }
        let guard = SettingGuard::new(material);
        let res = original(material);
        mat_written(material, false, true);
        drop(guard);
        res
    }

    extern "system" fn hf_material_bind(material: usize, ctx: usize, descriptor: usize) -> u64 {
        let original: extern "system" fn(usize, usize, usize) -> u64 =
            unsafe { orig_hf(O_MATERIAL_BIND) };
        if !vr::heapfeed_is_hooked() || descriptor == 0 {
            return original(material, ctx, descriptor);
        }
        unsafe {
            if let Some(of) = mat_instances(material).filter(|of| of.handles != 0) {
                let root: u8 = load(descriptor + MAT_BIND_ROOT_AT);
                let view: u8 = load(descriptor + MAT_BIND_VIEW_AT);
                if (root != MAT_NO_ROOT_CONSTANT || view != 0)
                    && of.slots != 0
                    && load::<u64>(mat_handle(&of, of.blocks) + MAT_STAMP_AT) == 0
                {
                    mat_table_written(&of);
                }
                let textures = usize::from(load::<u8>(descriptor + MAT_BIND_TEXTURES_AT));
                let blocks_at = descriptor + MAT_BIND_TEXTURES_AT + 1 + textures;
                let named = usize::from(load::<u8>(blocks_at));
                for j in 0..named {
                    let k = usize::from(load::<u8>(blocks_at + 1 + j));
                    if k < of.blocks && load::<u64>(mat_handle(&of, k) + MAT_STAMP_AT) == 0 {
                        mat_block_written(&of, k);
                    }
                }
            }
        }
        let res = original(material, ctx, descriptor);
        fence(Ordering::SeqCst);
        if MAT_SETTING.load(Ordering::Relaxed) != 0 {
            wait_mat_setters(material);
        }
        res
    }

    extern "system" fn hf_record_rebuild(set: usize) -> u64 {
        let original: extern "system" fn(usize) -> u64 = unsafe { orig_hf(O_RECORD_REBUILD) };
        if !vr::heapfeed_is_hooked() {
            return original(set);
        }
        let writes = set != 0 && unsafe { load::<i64>(set + REC_REBUILD_AT) } < 0;
        let res = original(set);
        let image = IMAGE_BASE.load(Ordering::Acquire);
        if writes && image != 0 {
            unsafe {
                let pool: usize = global(image + REC_POOL);
                if pool != 0 {
                    let records: usize = load(pool + REC_RECORDS_AT);
                    let stride = load::<u32>(pool + REC_STRIDE_AT) as usize;
                    let idx = (res & REC_INDEX_MASK) as usize;
                    if records != 0 {
                        vr::heapfeed_written(
                            records + idx * stride,
                            REC_SIZE,
                            HeapFeedEvent::RecordPool,
                        );
                    }
                }
            }
        }
        res
    }

    extern "system" fn hf_drawpacket_build(
        item: usize,
        model: usize,
        a: u64,
        b: u64,
        e: u64,
    ) -> u64 {
        let original: extern "system" fn(usize, usize, u64, u64, u64) -> u64 =
            unsafe { orig_hf(O_DRAWPACKET_BUILD) };
        if !vr::heapfeed_is_hooked() {
            return original(item, model, a, b, e);
        }
        let res = original(item, model, a, b, e);
        if item != 0 {
            let record: usize = unsafe { load(item + DRAW_RECORD_AT) };
            if record != 0 {
                vr::heapfeed_written(record, DRAW_RECORD_LEN, HeapFeedEvent::WriteBack);
            }
        }
        res
    }

    /// Chained from `stability_hooks::on_view_finish_leave` so `+0x3_1890` is never double-hooked.
    pub unsafe fn on_view_finish_returned(image: usize, vis: usize) {
        if !vr::heapfeed_is_hooked() || image == 0 || vis == 0 {
            return;
        }
        unsafe {
            let view = load::<i32>(vis + VIEW_AT);
            if view < 0 {
                return;
            }
            let list = image + VIEW_LISTS + VIEW_LIST_STRIDE * view as usize;
            let count = global::<u32>(list + VIEW_COUNT_AT) as usize;
            let entries: usize = global(list + VIEW_ENTRIES_AT);
            if entries == 0 {
                return;
            }
            let (mut last, mut told) = (0usize, 0usize);
            for i in 0..count.min(WALK_GUARD) {
                let entity: usize = load(entries + VIEW_ENTRY_BYTES * i + VIEW_ENTRY_ENTITY_AT);
                if entity == 0
                    || entity == last
                    || load::<u8>(entity + VIEW_SKIP_AT) & VIEW_SKIP_BIT != 0
                {
                    continue;
                }
                last = entity;
                let item_count =
                    (load::<u32>(entity + VIEW_ITEM_COUNT_AT) as usize).min(VIEW_ITEMS_MOST);
                let mut item = 0usize;
                for j in 0..item_count {
                    let cand: usize = load(entity + VIEW_ITEMS_AT + size_of::<u64>() * j);
                    if cand == 0 {
                        continue;
                    }
                    let key: u32 = load(cand + VIEW_ITEM_KEY_AT);
                    if key >> VIEW_SHIFT == view as u32
                        && (key >> VIEW_SUB_SHIFT) & VIEW_SUB_MASK == 0
                    {
                        item = cand;
                        break;
                    }
                }
                if item == 0 || item == told {
                    continue;
                }
                told = item;
                let record: usize = load(item + DRAW_RECORD_AT);
                if record == 0 {
                    continue;
                }
                let bytes = load::<u32>(record + VIEW_RECORD_COUNT_AT) as usize * VIEW_LIST_ENTRY;
                if bytes == 0 {
                    continue;
                }
                for lod in 0..VIEW_LODS {
                    let lod_list: usize = load(item + VIEW_LOD_LISTS_AT + size_of::<u64>() * lod);
                    if lod_list != 0 {
                        vr::heapfeed_written(lod_list, bytes, HeapFeedEvent::InstanceLists);
                    }
                }
            }
        }
    }

    // ---- WcHeap + BufObj + CopyBack detours ----

    unsafe fn read_resource_info(res: *const u8) -> TitleBufferInfo {
        unsafe {
            let count = res.add(8).cast::<u32>().read_unaligned() as usize;
            let stride = (res.add(0xC).cast::<u16>().read_unaligned() & 0xFFF) as usize;
            TitleBufferInfo {
                bind: res.add(0xE).cast::<u16>().read_unaligned(),
                mem_flags: res.add(0x10).cast::<u16>().read_unaligned(),
                memory: res.add(0x18).cast::<u64>().read_unaligned() as usize,
                len: count.saturating_mul(stride),
            }
        }
    }

    unsafe fn read_lock_info(lock: *const u8) -> TitleLockInfo {
        unsafe {
            let res = lock.add(0x30).cast::<u64>().read_unaligned() as *const u8;
            TitleLockInfo {
                ptr: lock.cast::<u64>().read_unaligned() as usize,
                size: lock.add(0x18).cast::<u32>().read_unaligned() as usize,
                mode: lock.add(0x3C).read(),
                resource: (!res.is_null()).then(|| read_resource_info(res)),
            }
        }
    }

    extern "system" fn wc_create_resource(buf: *mut u8, init: *const u8) -> u64 {
        let original: extern "system" fn(*mut u8, *const u8) -> u64 =
            unsafe { std::mem::transmute(WC_CREATE_RES.load(Ordering::Acquire)) };
        if !vr::wcheap_is_hooked() || buf.is_null() {
            return original(buf, init);
        }
        let (allocates, initial_data) = if init.is_null() {
            (true, false)
        } else {
            unsafe {
                (
                    init.add(0x10).cast::<u64>().read_unaligned() == 0,
                    init.cast::<u64>().read_unaligned() != 0,
                )
            }
        };
        let before = unsafe { read_resource_info(buf) };
        vr::wcheap_creating(before.bind, before.mem_flags, allocates, initial_data);
        let result = original(buf, init);
        let ok = (result & 0xFF) != 0;
        if ok {
            let after = unsafe { read_resource_info(buf) };
            vr::wcheap_created(after, initial_data, allocates);
        }
        vr::wcheap_create_ended(ok);
        result
    }

    extern "system" fn wc_tex_lock(lock: *mut u8) -> u64 {
        let original: extern "system" fn(*mut u8) -> u64 =
            unsafe { std::mem::transmute(WC_TEX_LOCK.load(Ordering::Acquire)) };
        let result = original(lock);
        if (result & 0xFF) != 0 && vr::wcheap_is_hooked() && !lock.is_null() {
            vr::wcheap_locked(unsafe { read_lock_info(lock) });
        }
        result
    }

    extern "system" fn wc_tex_unlock(lock: *mut u8) -> u64 {
        let original: extern "system" fn(*mut u8) -> u64 =
            unsafe { std::mem::transmute(WC_TEX_UNLOCK.load(Ordering::Acquire)) };
        if vr::wcheap_is_hooked() && !lock.is_null() {
            vr::wcheap_unlocking(unsafe { read_lock_info(lock) });
        }
        original(lock)
    }

    extern "system" fn wc_release_parts(parts: *const u8) -> u64 {
        let original: extern "system" fn(*const u8) -> u64 =
            unsafe { std::mem::transmute(WC_RELEASE_PARTS.load(Ordering::Acquire)) };
        if !parts.is_null() {
            let (memory, cpu_kind) = unsafe {
                (
                    parts.add(0x18).cast::<u64>().read_unaligned() as usize,
                    parts.add(0x10).read(),
                )
            };
            vr::wcheap_released(memory, cpu_kind);
        }
        original(parts)
    }

    extern "system" fn wc_buffer_release(buf: *const u8) -> u64 {
        let original: extern "system" fn(*const u8) -> u64 =
            unsafe { std::mem::transmute(WC_BUFFER_RELEASE.load(Ordering::Acquire)) };
        if !buf.is_null() {
            vr::wcheap_buffer_releasing(unsafe { read_resource_info(buf) });
        }
        original(buf)
    }

    extern "system" fn wc_ring_fill(ring: *mut u8, flags: u32, factory: *const u8) -> u64 {
        let original: extern "system" fn(*mut u8, u32, *const u8) -> u64 =
            unsafe { std::mem::transmute(WC_RING_FILL.load(Ordering::Acquire)) };
        vr::wcheap_ring_filling(true);
        let res = original(ring, flags, factory);
        vr::wcheap_ring_filling(false);
        res
    }

    extern "system" fn wc_taken_ring<const N: usize>(a: u64, b: u64, c: u64, d: u64) -> u64 {
        let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(WC_TAKEN_RINGS[N].load(Ordering::Acquire)) };
        vr::wcheap_taken_rings_making(true);
        let res = original(a, b, c, d);
        vr::wcheap_taken_rings_making(false);
        res
    }

    extern "system" fn wc_object_ring<const N: usize>(a: u64, b: u64, c: u64, d: u64) -> u64 {
        let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(WC_OBJECT_RINGS[N].load(Ordering::Acquire)) };
        vr::wcheap_object_rings_making(true);
        let res = original(a, b, c, d);
        vr::wcheap_object_rings_making(false);
        res
    }

    /// Installs verified `HeapFeed` and `WcHeap`/`BufObj`/`CopyBack` detours on `RETAIL_BUILD`.
    /// Fails soft per class if any prologue byte mismatches or env toggle is `0`.
    pub unsafe fn install(image_base: usize, view_finish_hooked: bool) {
        IMAGE_BASE.store(image_base, Ordering::Release);

        // 1. Class 2: HeapFeed (requires all 16 detours + view_finish from stability_hooks).
        if vr::heapfeed_env_on() && view_finish_hooked {
            let hf_detours: [(DetourSpec, usize, usize); 16] = [
                (SPEC_ENQUEUE_LISTS, hf_enqueue_lists as *const () as usize, O_ENQUEUE_LISTS),
                (SPEC_ENQUEUE_BATCH, hf_enqueue_batch as *const () as usize, O_ENQUEUE_BATCH),
                (SPEC_DISCARD_BATCH, hf_discard_batch as *const () as usize, O_DISCARD_BATCH),
                (SPEC_KICK, hf_kick as *const () as usize, O_KICK),
                (SPEC_END_PHASE_SUBMIT, hf_end_phase_submit as *const () as usize, O_END_PHASE_SUBMIT),
                (SPEC_KICK_ASYNC, hf_kick_async as *const () as usize, O_KICK_ASYNC),
                (SPEC_FLIP, hf_flip as *const () as usize, O_FLIP),
                (SPEC_WRITEBACK, hf_writeback as *const () as usize, O_WRITEBACK),
                (SPEC_MATERIAL_CREATE, hf_material_create as *const () as usize, O_MATERIAL_CREATE),
                (SPEC_MATERIAL_SET_PARAM, hf_material_set_param as *const () as usize, O_MATERIAL_SET_PARAM),
                (SPEC_MATERIAL_COPY_PARAM, hf_material_copy_param as *const () as usize, O_MATERIAL_COPY_PARAM),
                (SPEC_MATERIAL_SET_TEXTURE, hf_material_set_texture as *const () as usize, O_MATERIAL_SET_TEXTURE),
                (
                    SPEC_MATERIAL_REBUILD_TEXTURES,
                    hf_material_rebuild_textures as *const () as usize,
                    O_MATERIAL_REBUILD_TEXTURES,
                ),
                (SPEC_MATERIAL_BIND, hf_material_bind as *const () as usize, O_MATERIAL_BIND),
                (SPEC_RECORD_REBUILD, hf_record_rebuild as *const () as usize, O_RECORD_REBUILD),
                (SPEC_DRAWPACKET_BUILD, hf_drawpacket_build as *const () as usize, O_DRAWPACKET_BUILD),
            ];
            let mut all_ok = true;
            for (spec, hook, row) in hf_detours {
                match unsafe {
                    victory_loader::detour::detour(
                        image_base + spec.rva,
                        spec.entry,
                        spec.rip_relative,
                        hook,
                        &HF_ORIG[row],
                    )
                } {
                    Ok(()) => {}
                    Err(e) => {
                        eprintln!(
                            "vram_hooks: heapfeed detour {} at +{:#x} refused ({e}); HeapFeed disabled (fallback to host slab)",
                            spec.name, spec.rva
                        );
                        all_ok = false;
                        break;
                    }
                }
            }
            if all_ok {
                vr::heapfeed_set_hooked(true);
                println!("vram hooks     HeapFeed armed (17 verified hooks; frame heaps 4 & 5 GPU-only)");
            }
        } else if !vr::heapfeed_env_on() {
            println!("vram hooks     HeapFeed disabled (VICTORY_VK_VRAM_HEAPFEED=0)");
        }

        // 2. Classes 3 & 4: WcHeap + BufObj + CopyBack
        if vr::wcheap_env_on() || vr::copyback_env_on() {
            let core: [(DetourSpec, usize, &AtomicUsize); 5] = [
                (SPEC_RELEASE_PARTS, wc_release_parts as *const () as usize, &WC_RELEASE_PARTS),
                (SPEC_TEX_UNLOCK, wc_tex_unlock as *const () as usize, &WC_TEX_UNLOCK),
                (SPEC_RING_FILL, wc_ring_fill as *const () as usize, &WC_RING_FILL),
                (SPEC_CREATE_RESOURCE, wc_create_resource as *const () as usize, &WC_CREATE_RES),
                (SPEC_TEX_LOCK, wc_tex_lock as *const () as usize, &WC_TEX_LOCK),
            ];
            let mut core_ok = true;
            for (spec, hook, slot) in core {
                match unsafe {
                    victory_loader::detour::detour(
                        image_base + spec.rva,
                        spec.entry,
                        spec.rip_relative,
                        hook,
                        slot,
                    )
                } {
                    Ok(()) => {}
                    Err(e) => {
                        eprintln!(
                            "vram_hooks: core wcheap detour {} at +{:#x} refused ({e}); WcHeap/BufObj/CopyBack disabled",
                            spec.name, spec.rva
                        );
                        core_ok = false;
                        break;
                    }
                }
            }
            if core_ok {
                let taken = [
                    (SPEC_TAKEN_RING_0, wc_taken_ring::<0> as *const () as usize, &WC_TAKEN_RINGS[0]),
                    (SPEC_TAKEN_RING_1, wc_taken_ring::<1> as *const () as usize, &WC_TAKEN_RINGS[1]),
                    (SPEC_TAKEN_RING_2, wc_taken_ring::<2> as *const () as usize, &WC_TAKEN_RINGS[2]),
                    (SPEC_TAKEN_RING_3, wc_taken_ring::<3> as *const () as usize, &WC_TAKEN_RINGS[3]),
                ];
                let mut extra_ok = 0usize;
                for (spec, hook, slot) in taken {
                    if unsafe {
                        victory_loader::detour::detour(
                            image_base + spec.rva,
                            spec.entry,
                            spec.rip_relative,
                            hook,
                            slot,
                        )
                    }
                    .is_ok()
                    {
                        extra_ok += 1;
                    }
                }
                if unsafe {
                    victory_loader::detour::detour(
                        image_base + SPEC_OBJECT_RING_0.rva,
                        SPEC_OBJECT_RING_0.entry,
                        SPEC_OBJECT_RING_0.rip_relative,
                        wc_object_ring::<0> as *const () as usize,
                        &WC_OBJECT_RINGS[0],
                    )
                }
                .is_ok()
                {
                    extra_ok += 1;
                }
                if unsafe {
                    victory_loader::detour::detour(
                        image_base + SPEC_BUFFER_RELEASE.rva,
                        SPEC_BUFFER_RELEASE.entry,
                        SPEC_BUFFER_RELEASE.rip_relative,
                        wc_buffer_release as *const () as usize,
                        &WC_BUFFER_RELEASE,
                    )
                }
                .is_ok()
                {
                    vr::wcheap_set_borrowed_releases_seen(true);
                    extra_ok += 1;
                }
                vr::wcheap_set_hooked(true);
                println!(
                    "vram hooks     WcHeap/BufObj/CopyBack armed (5 core + {extra_ok}/6 ring/release hooks)"
                );
            }
        } else {
            println!(
                "vram hooks     WcHeap/BufObj/CopyBack disabled (VICTORY_VK_VRAM_WCHEAP=0, VICTORY_VK_VRAM_COPYBACK=0)"
            );
        }
    }
}

#[cfg(windows)]
pub(super) use imp::{install, on_view_finish_returned};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_retail_vram_detour_prologues_satisfy_detour_invariants() {
        assert_eq!(ALL_DETOUR_SPECS.len(), 27);
        let mut seen_rvas = std::collections::HashSet::new();
        for spec in ALL_DETOUR_SPECS {
            assert!(
                seen_rvas.insert(spec.rva),
                "duplicate RVA {:#x} for {}",
                spec.rva,
                spec.name
            );
            victory_loader::detour::validate_displaced(spec.entry, spec.rip_relative)
                .unwrap_or_else(|e| panic!("invalid detour spec {}: {e}", spec.name));
        }
        // `frameheap_flip` must relocate its RIP-relative operand at byte offset 3.
        assert_eq!(SPEC_FLIP.rva, 0x267_84B0);
        assert_eq!(SPEC_FLIP.rip_relative, &[3]);
        let layout = victory_loader::detour::build_trampoline(
            0x1_4267_84B0,
            0x1_4000_1000,
            SPEC_FLIP.entry,
            SPEC_FLIP.rip_relative,
            0x7FF0_0000_0000,
        )
        .expect("frameheap_flip trampoline relocation must succeed");
        assert_eq!(layout.entry_patch.len(), SPEC_FLIP.entry.len());
        assert_eq!(layout.entry_patch[0], 0xE9);
    }
}
